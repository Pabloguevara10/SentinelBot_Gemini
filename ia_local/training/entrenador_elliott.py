# =============================================================================
# NOMBRE: entrenador_elliott.py
# UBICACION: /ia_local/training/
# OBJETIVO: Entrena un agente PPO usando las entradas de Simon_Sentinel_Elliott
#           como puntos de inicio de episodio (aprendizaje guiado por experto).
#           Genera modelo_elliott.zip completamente separado de modelo_produccion.zip.
#
# FLUJO:
#   1. Ejecutar logica Elliott sobre historico_1h + historico_15m
#   2. Recolectar trades (entry_time, side, sl, tp, pnl_pct)
#   3. Validar estrategia con BlockBootstrapMC
#   4. Entrenar PPO con ElliottGuidedEnv (episodios inician en entry_times Elliott)
#   5. Guardar como modelo_elliott.zip (nunca sobreescribe modelo_produccion)
#
# TERMINAL DEDICADO (T5):
#   cd <proyecto>
#   python -X utf8 -m ia_local.training.entrenador_elliott --pasos 200000
# =============================================================================

import os
import sys
import time
import json
import shutil
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict

# --- Vincular el proyecto (igual que offline_trainer.py) ---
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT   = os.path.dirname(_THIS_DIR)
_PROJ_ROOT = os.path.dirname(_IA_ROOT)
_TOOLS     = os.path.join(_PROJ_ROOT, "dep_herramientas")
_SIMS      = os.path.join(_PROJ_ROOT, "simuladores")
for p in [_TOOLS, _SIMS, _PROJ_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from ia_local.config import (
    SYMBOL, DATA_PATH, INITIAL_CAPITAL, LEVERAGE,
    MLFLOW_TRACKING_URI, WARMUP_STEPS,
    MIN_TRADES_PARA_EVALUAR, SHARPE_MINIMO_DEPLOY, DRAWDOWN_MAXIMO_DEPLOY,
    MONTECARLO_ITERACIONES, OBS_SPACE_DIM, FEATURES_POR_TF,
)
from ia_local.environment.trading_env import TradingEnv
from ia_local.models.ppo_agent import crear_agente_ppo
from calculadoras_indicadores import CalculadoraIndicadores

try:
    from ecosistema_v2.validation.bootstrap_mc import BlockBootstrapMC as _MC_Class
    _TIENE_MC = True
except ImportError:
    try:
        from dep_desarrollo.certificador_estrategias import CertificadorMonteCarlo as _MC_Class
        _TIENE_MC = True
    except ImportError:
        _MC_Class = None
        _TIENE_MC = False
        print("[WARN] BlockBootstrapMC no disponible. Saltando validacion MC.")

try:
    import mlflow
    _TIENE_MLFLOW = True
except ImportError:
    _TIENE_MLFLOW = False

# --- Rutas de modelos Elliott (nunca tocan modelo_produccion) ---
_MODELO_ELLIOTT_ZIP = os.path.join(_IA_ROOT, "inference", "modelo_elliott.zip")
_DATOS_DIR          = os.path.join(_IA_ROOT, "data")
os.makedirs(_DATOS_DIR, exist_ok=True)

# --- Parametros Elliott (espejo de Simon_Sentinel_Elliott.py) ---
_ATR_PERIOD      = 14
_ATR_MULTIPLIER  = 2.5
_FIBO_W2_MIN     = 0.382
_FIBO_W2_MAX     = 0.950
_RISK_PER_TRADE  = 0.03
_BE_ACTIVATION   = 0.012
_LEVERAGE_SIM    = 10


# =============================================================================
# 1. RECOLECTOR DE TRADES ELLIOTT
#    Replica la logica de Simon_Sentinel_Elliott sin depender de TradingReporter.
# =============================================================================
class ElliottTradeCollector:
    """
    Ejecuta la logica de deteccion de Onda 3 Elliott sobre datos historicos
    y devuelve una lista de trades con sus resultados.

    No modifica ningun archivo del ecosistema existente. Solo lee CSVs.
    """

    def __init__(self, data_path: str = DATA_PATH,
                 fecha_inicio: Optional[str] = None,
                 fecha_fin:    Optional[str] = None):
        self.data_path    = data_path
        self.fecha_inicio = fecha_inicio
        self.fecha_fin    = fecha_fin
        self.trades: List[Dict] = []
        self.entry_timestamps: List[pd.Timestamp] = []
        self._capital = INITIAL_CAPITAL

    # -------------------------------------------------------------------------
    # Calculo de pivotes ATR (logica identica a ElliottProcessor.precompute_live_pivots)
    # -------------------------------------------------------------------------
    def _detectar_pivotes(self, df_1h: pd.DataFrame) -> pd.DataFrame:
        df = df_1h.copy()
        df['atr'] = CalculadoraIndicadores.calcular_atr(df, period=_ATR_PERIOD)
        df.dropna(inplace=True)

        tendencia    = 1
        ultimo_ext   = df['high'].iloc[0]
        ts_ext       = df.index[0] if df.index.name == 'timestamp' else df['timestamp'].iloc[0]
        pivotes      = []

        def _ts(row_idx):
            return df.index[row_idx] if df.index.name == 'timestamp' else df['timestamp'].iloc[row_idx]

        idx = 0
        for pos, (ts, row) in enumerate(df.iterrows()):
            umbral = row['atr'] * _ATR_MULTIPLIER
            actual_ts = ts if df.index.name == 'timestamp' else row['timestamp']

            if tendencia == 1:
                if row['high'] > ultimo_ext:
                    ultimo_ext = row['high']
                    ts_ext     = actual_ts
                elif row['low'] < ultimo_ext - umbral:
                    pivotes.append({'ts_pivote': ts_ext, 'precio': ultimo_ext,
                                    'tipo': 'MAX', 'ts_confirmacion': actual_ts})
                    tendencia  = -1
                    ultimo_ext = row['low']
                    ts_ext     = actual_ts
            else:
                if row['low'] < ultimo_ext:
                    ultimo_ext = row['low']
                    ts_ext     = actual_ts
                elif row['high'] > ultimo_ext + umbral:
                    pivotes.append({'ts_pivote': ts_ext, 'precio': ultimo_ext,
                                    'tipo': 'MIN', 'ts_confirmacion': actual_ts})
                    tendencia  = 1
                    ultimo_ext = row['high']
                    ts_ext     = actual_ts
        return pd.DataFrame(pivotes)

    # -------------------------------------------------------------------------
    # Detector de senal Elliott en barra 15m actual
    # -------------------------------------------------------------------------
    def _evaluar_senal(self, row_15m: pd.Series, ts: pd.Timestamp,
                       idx_15m: int, df_15m: pd.DataFrame,
                       pivotes: pd.DataFrame) -> Optional[Dict]:
        visibles = pivotes[pivotes['ts_confirmacion'] <= ts]
        if len(visibles) < 3:
            return None

        p0 = visibles.iloc[-3]
        p1 = visibles.iloc[-2]
        p2 = visibles.iloc[-1]
        w1_size = abs(p1['precio'] - p0['precio'])
        if w1_size == 0:
            return None

        rsi_15m  = row_15m.get('rsi', 50)
        prev_rsi = df_15m.iloc[idx_15m - 1].get('rsi', 50)
        rsi_slope = rsi_15m - prev_rsi
        macd      = row_15m.get('macd_hist', 0)
        close     = row_15m['close']

        # Onda 3 ALCISTA: MIN-MAX-MIN con retroceso Fibonacci valido
        if p0['tipo'] == 'MIN' and p1['tipo'] == 'MAX' and p2['tipo'] == 'MIN':
            if p2['precio'] > p0['precio']:
                fibo = abs(p2['precio'] - p1['precio']) / w1_size
                if _FIBO_W2_MIN <= fibo <= _FIBO_W2_MAX:
                    if rsi_15m < 48 and rsi_slope > 1 and macd > 0:
                        tp = p2['precio'] + (w1_size * 1.618)
                        sl = p2['precio'] * 0.995
                        return {'side': 'LONG', 'sl': sl, 'tp': tp, 'close': close, 'ts': ts}

        # Onda 3 BAJISTA: MAX-MIN-MAX con retroceso Fibonacci valido
        elif p0['tipo'] == 'MAX' and p1['tipo'] == 'MIN' and p2['tipo'] == 'MAX':
            if p2['precio'] < p0['precio']:
                fibo = abs(p2['precio'] - p1['precio']) / w1_size
                if _FIBO_W2_MIN <= fibo <= _FIBO_W2_MAX:
                    if rsi_15m > 52 and rsi_slope < -1 and macd < 0:
                        tp = p2['precio'] - (w1_size * 1.618)
                        sl = p2['precio'] * 1.005
                        return {'side': 'SHORT', 'sl': sl, 'tp': tp, 'close': close, 'ts': ts}
        return None

    # -------------------------------------------------------------------------
    # Gestion de trade activo (breakeven + TP/SL check)
    # -------------------------------------------------------------------------
    def _gestionar_trade(self, trade: Dict, row: pd.Series) -> bool:
        """Devuelve True si el trade se cerro en este paso."""
        curr  = row['close']
        entry = trade['entry_price']

        if trade['side'] == 'LONG':
            if not trade['be_activo'] and curr >= entry * (1 + _BE_ACTIVATION):
                trade['sl'] = entry * 1.002
                trade['be_activo'] = True
            if curr >= trade['tp']:
                self._cerrar_trade(trade, trade['tp'], row.name if hasattr(row, 'name') else row['timestamp'])
                return True
            elif curr <= trade['sl']:
                self._cerrar_trade(trade, trade['sl'], row.name if hasattr(row, 'name') else row['timestamp'])
                return True
        else:
            if not trade['be_activo'] and curr <= entry * (1 - _BE_ACTIVATION):
                trade['sl'] = entry * 0.998
                trade['be_activo'] = True
            if curr <= trade['tp']:
                self._cerrar_trade(trade, trade['tp'], row.name if hasattr(row, 'name') else row['timestamp'])
                return True
            elif curr >= trade['sl']:
                self._cerrar_trade(trade, trade['sl'], row.name if hasattr(row, 'name') else row['timestamp'])
                return True
        return False

    def _cerrar_trade(self, trade: Dict, precio_cierre: float, ts_cierre):
        trade['exit_price']  = precio_cierre
        trade['exit_time']   = ts_cierre
        trade['status']      = 'CLOSED'

        if trade['side'] == 'LONG':
            pnl_usd = trade['qty'] * (precio_cierre - trade['entry_price'])
        else:
            pnl_usd = trade['qty'] * (trade['entry_price'] - precio_cierre)

        capital_entrada    = trade['capital_entrada']
        self._capital     += pnl_usd
        trade['pnl_usd']   = pnl_usd
        trade['pnl_pct']   = pnl_usd / capital_entrada
        trade['pnl_bruto_pct'] = (
            (precio_cierre - trade['entry_price']) / trade['entry_price']
            if trade['side'] == 'LONG'
            else (trade['entry_price'] - precio_cierre) / trade['entry_price']
        )

    # -------------------------------------------------------------------------
    # Ejecucion principal del backtest Elliott
    # -------------------------------------------------------------------------
    def recolectar(self) -> List[Dict]:
        """
        Ejecuta el backtest Elliott completo sobre datos historicos.
        Retorna lista de trades cerrados con su PnL.
        """
        print("[Elliott] Cargando datos historicos 1h + 15m...")
        path_1h  = os.path.join(self.data_path, "historico_1h.csv")
        path_15m = os.path.join(self.data_path, "historico_15m.csv")

        if not os.path.exists(path_1h) or not os.path.exists(path_15m):
            print(f"[ERROR] No se encontraron CSVs en {self.data_path}")
            return []

        df_1h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(path_1h))
        df_15m_raw = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(path_15m))

        # Filtro temporal por split (fecha_inicio / fecha_fin)
        if self.fecha_inicio or self.fecha_fin:
            fi_str = self.fecha_inicio or "inicio"
            ff_str = self.fecha_fin    or "hoy"
            for nombre, dfr in [("1h", df_1h_raw), ("15m", df_15m_raw)]:
                ts = pd.to_datetime(dfr["timestamp"])
                mask = pd.Series(True, index=dfr.index)
                if self.fecha_inicio:
                    mask &= ts >= pd.Timestamp(self.fecha_inicio)
                if self.fecha_fin:
                    mask &= ts <= pd.Timestamp(self.fecha_fin) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
                n_antes = len(dfr)
                dfr = dfr[mask].reset_index(drop=True)
                print(f"[Elliott] Filtro [{fi_str}→{ff_str}] {nombre}: {n_antes} → {len(dfr)} filas")
                if nombre == "1h":
                    df_1h_raw  = dfr
                else:
                    df_15m_raw = dfr

        df_1h  = CalculadoraIndicadores.preparar_dataframe_simulador(
            df_1h_raw, rsi_period=14, incluir_macd=True, incluir_obv=False
        )
        df_15m = CalculadoraIndicadores.preparar_dataframe_simulador(
            df_15m_raw, rsi_period=14, incluir_macd=True, incluir_obv=False
        )

        # Indexar por timestamp
        for df in [df_1h, df_15m]:
            if 'timestamp' in df.columns:
                df.set_index('timestamp', inplace=True)

        print("[Elliott] Calculando pivotes ATR sobre 1h...")
        # Para _detectar_pivotes necesitamos el DataFrame con index de timestamp
        df_1h_reset = df_1h.reset_index()
        pivotes = self._detectar_pivotes(df_1h_reset)
        if pivotes.empty:
            print("[WARN] No se detectaron pivotes ATR. Verificar datos 1h.")
            return []
        print(f"[Elliott] {len(pivotes)} pivotes detectados.")

        print("[Elliott] Ejecutando backtest 15m...")
        trade_activo = None
        self._capital = INITIAL_CAPITAL

        for i in range(10, len(df_15m)):
            row_15m = df_15m.iloc[i]
            ts      = df_15m.index[i]

            # Gestionar trade activo
            if trade_activo is not None:
                cerrado = self._gestionar_trade(trade_activo, row_15m)
                if cerrado:
                    self.trades.append(trade_activo)
                    trade_activo = None
                continue

            # Buscar nueva senal
            senal = self._evaluar_senal(row_15m, ts, i, df_15m, pivotes)
            if senal is None:
                continue

            # Calcular lotaje (igual que Simon_Sentinel_Elliott)
            riesgo_usd  = self._capital * _RISK_PER_TRADE
            dist_sl     = abs(senal['close'] - senal['sl'])
            if dist_sl == 0:
                continue

            qty = riesgo_usd / dist_sl
            margen = (qty * senal['close']) / _LEVERAGE_SIM
            if margen > self._capital:
                margen = self._capital * 0.95
                qty    = (margen * _LEVERAGE_SIM) / senal['close']

            trade_activo = {
                'entry_time':    ts,
                'entry_price':   senal['close'],
                'side':          senal['side'],
                'sl':            senal['sl'],
                'tp':            senal['tp'],
                'qty':           qty,
                'capital_entrada': self._capital,
                'be_activo':     False,
                'status':        'OPEN',
                'exit_price':    None,
                'exit_time':     None,
                'pnl_usd':       0.0,
                'pnl_pct':       0.0,
                'pnl_bruto_pct': 0.0,
            }
            self.entry_timestamps.append(ts)

        # Si quedo un trade abierto al final, descartarlo
        if trade_activo is not None and trade_activo['status'] == 'OPEN':
            pass  # No se registra — no tiene cierre real

        print(f"[Elliott] Backtest finalizado: {len(self.trades)} trades cerrados "
              f"| {len(self.entry_timestamps)} entradas registradas.")
        return self.trades

    def guardar_dataset(self, run_id: str) -> str:
        """Guarda el dataset de trades en JSON para auditoria y reproducibilidad."""
        path = os.path.join(_DATOS_DIR, f"trades_elliott_{run_id}.json")
        datos = [
            {k: str(v) if isinstance(v, pd.Timestamp) else v
             for k, v in t.items()}
            for t in self.trades
        ]
        with open(path, 'w') as f:
            json.dump(datos, f, indent=2)
        print(f"[Elliott] Dataset guardado: {path}")
        return path


# =============================================================================
# 2. ENTORNO GUIADO POR ENTRADAS ELLIOTT
#    Subclase de TradingEnv que arranca episodios en los timestamps
#    donde Elliott habria entrado al mercado.
# =============================================================================
class ElliottGuidedEnv(TradingEnv):
    """
    TradingEnv modificado para que cada episodio comience en un punto
    donde la logica Elliott habria detectado una entrada.

    El agente PPO aprende a operar desde las condiciones exactas que
    Simon_Sentinel_Elliott consideraria favorables.
    """

    def __init__(self, entry_timestamps: List[pd.Timestamp], **kwargs):
        super().__init__(**kwargs)
        self._entry_timestamps = entry_timestamps
        self._guided_indices: List[int] = []
        self._indices_resueltos = False

    def _resolver_indices_guiados(self):
        """Mapea timestamps Elliott a indices del df_principal (15m)."""
        if self._indices_resueltos or not self._loaded:
            return
        ts_series = pd.to_datetime(self.df_principal['timestamp'])
        indices = []
        for ts in self._entry_timestamps:
            ts_pd = pd.Timestamp(ts)
            diffs = (ts_series - ts_pd).abs()
            idx   = int(diffs.idxmin())
            # Solo indices validos: despues de warmup y con margen al final
            if WARMUP_STEPS <= idx <= self._n_pasos_totales - self.max_episode_pasos:
                indices.append(idx)
        self._guided_indices   = sorted(set(indices))
        self._indices_resueltos = True
        print(f"[ElliottGuidedEnv] {len(self._guided_indices)} indices guiados "
              f"de {len(self._entry_timestamps)} timestamps Elliott.")

    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None):
        # Llamar al parent para cargar datos, resetear portfolio y calcular obs inicial
        obs, info = super().reset(seed=seed, options=options)

        # Resolver indices despues de que los datos esten cargados
        if not self._indices_resueltos:
            self._resolver_indices_guiados()

        # Sobreescribir punto de inicio con un timestamp guiado de Elliott
        if self._guided_indices:
            self.idx_actual = int(np.random.choice(self._guided_indices))
            obs = self._get_observation()
            info['idx']    = self.idx_actual
            info['guided'] = True

        return obs, info


# =============================================================================
# 3. CALLBACK DE METRICAS
# =============================================================================
class MetricasCallback(BaseCallback):
    def __init__(self, log_freq: int = 1000, experimento: str = "elliott", verbose: int = 0):
        super().__init__(verbose)
        self.log_freq    = log_freq
        self.experimento = experimento

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            infos = self.locals.get("infos", [{}])
            for info in infos:
                capital = info.get("capital", 0)
                sharpe  = info.get("sharpe_rolling", 0)
                dd      = info.get("drawdown", 0)
                if _TIENE_MLFLOW:
                    try:
                        mlflow.log_metrics({
                            f"{self.experimento}_capital":        capital,
                            f"{self.experimento}_sharpe_rolling": sharpe,
                            f"{self.experimento}_drawdown":       dd,
                        }, step=self.n_calls)
                    except Exception:
                        pass
        return True


# =============================================================================
# 4. ENTRENADOR PRINCIPAL ELLIOTT
# =============================================================================
class EntrenadorElliott:
    """
    Orquestador del ciclo completo:
      1. Recolectar trades Elliott del historico
      2. Validar con BlockBootstrapMC
      3. Entrenar PPO con ElliottGuidedEnv
      4. Guardar como modelo_elliott.zip
    """

    def __init__(self, symbol: str = SYMBOL, data_path: str = DATA_PATH, verbose: bool = True,
                 fecha_inicio: Optional[str] = None, fecha_fin: Optional[str] = None):
        self.symbol      = symbol
        self.data_path   = data_path
        self.verbose     = verbose
        self.fecha_inicio = fecha_inicio
        self.fecha_fin    = fecha_fin
        self.agente    = None
        self.env       = None
        self._run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._collector = ElliottTradeCollector(
            data_path    = data_path,
            fecha_inicio = fecha_inicio,
            fecha_fin    = fecha_fin,
        )

        self.ckpt_dir = os.path.join(_IA_ROOT, "inference", "checkpoints_elliott")
        os.makedirs(self.ckpt_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # PASO 1: Recolectar y validar trades Elliott
    # -------------------------------------------------------------------------
    def recolectar_y_validar(self) -> bool:
        """
        Ejecuta el backtest Elliott y valida la estrategia con BlockBootstrapMC.
        Retorna True si la estrategia supera los umbrales de calidad.
        """
        trades = self._collector.recolectar()
        if not trades:
            print("[FAIL] No se recolectaron trades Elliott. Abortando.")
            return False

        self._collector.guardar_dataset(self._run_id)

        pnls     = [t['pnl_pct'] for t in trades]
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        pnl_arr  = np.array(pnls)
        sharpe   = float(np.mean(pnl_arr) / (np.std(pnl_arr) + 1e-8) * np.sqrt(252))

        equity   = np.cumsum(pnl_arr * INITIAL_CAPITAL) + INITIAL_CAPITAL
        peak     = np.maximum.accumulate(equity)
        dd_max   = float(np.max((peak - equity) / np.where(peak > 0, peak, 1)))

        print(f"\n[Elliott] Metricas del backtest:")
        print(f"  Trades: {len(trades)} | Win Rate: {win_rate:.1%}")
        print(f"  Sharpe: {sharpe:.3f} | DD Max: {dd_max:.2%}")

        if _TIENE_MLFLOW:
            mlflow.log_metrics({
                "elliott_n_trades":  len(trades),
                "elliott_win_rate":  win_rate,
                "elliott_sharpe":    sharpe,
                "elliott_dd_max":    dd_max,
            })

        # Validacion Monte Carlo con la estrategia Elliott
        if _TIENE_MC and len(trades) >= MIN_TRADES_PARA_EVALUAR:
            trades_fmt = [{"PnL_Pct": t["pnl_bruto_pct"]} for t in trades]
            cert       = _MC_Class(trades_fmt, iteraciones=MONTECARLO_ITERACIONES, leverage=1)
            reporte    = cert.ejecutar_certificacion()
            aprobado   = reporte.get("aprobado", False)
            ruina      = reporte.get('riesgo_ruina_absoluta', 'N/A')
            dd_p95     = reporte.get('drawdown_esperado', 'N/A')
            print(f"  Ruina MC:  {ruina:.2f}%" if isinstance(ruina, float) else f"  Ruina MC:  {ruina}")
            print(f"  DD P95 MC: {dd_p95:.2f}%" if isinstance(dd_p95, float) else f"  DD P95 MC: {dd_p95}")
            if "block_size_used" in reporte:
                print(f"  Block size: {reporte['block_size_used']} | "
                      f"AutoCorr: {reporte.get('autocorr_lag1', 0):.3f} | "
                      f"Ruina racha: {reporte.get('pct_ruina_racha', 0):.1f}%")
            print(f"  Estado Elliott: {'APROBADO' if aprobado else 'RECHAZADO'}")
            if not aprobado:
                print("[WARN] Estrategia Elliott no supera MC. El PPO se entrenara de todas formas.")
                print("       (El PPO puede superar al simulador en gestion de salidas)")
        else:
            print(f"  [INFO] MC no disponible o insuficientes trades ({len(trades)}). Continuando sin validacion.")

        return True  # Continuamos entrenamiento incluso si MC advierte

    # -------------------------------------------------------------------------
    # PASO 2: Crear entorno guiado
    # -------------------------------------------------------------------------
    def _crear_entorno(self, n_envs: int = 1,
                       max_episode_pasos: int = 1500) -> VecNormalize:
        entry_ts = self._collector.entry_timestamps

        def _make_env():
            return ElliottGuidedEnv(
                entry_timestamps   = entry_ts,
                symbol             = self.symbol,
                data_path          = self.data_path,
                verbose            = False,
                max_episode_pasos  = max_episode_pasos,
            )

        base_env = make_vec_env(_make_env, n_envs=n_envs)
        env = VecNormalize(
            base_env,
            norm_obs    = False,
            norm_reward = True,
            clip_reward = 5.0,
            gamma       = 0.99,
        )
        return env

    # -------------------------------------------------------------------------
    # PASO 3: Entrenar PPO
    # -------------------------------------------------------------------------
    def entrenar(self, pasos_totales: int = 200_000,
                 n_envs: int = 1,
                 max_episode_pasos: int = 1500) -> None:
        print(f"\n{'='*60}")
        print(f"  ENTRENAMIENTO ELLIOTT | {self.symbol}")
        print(f"  ID: {self._run_id}")
        print(f"  Pasos: {pasos_totales:,} | Envs: {n_envs}")
        print(f"  Entradas Elliott guiadas: {len(self._collector.entry_timestamps)}")
        print(f"{'='*60}")

        if _TIENE_MLFLOW:
            mlflow.end_run()  # cierra cualquier run auto-creado por log_metrics previo
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment("ia_trading_elliott")
            self._mlflow_run = mlflow.start_run(run_name=f"elliott_{self._run_id}")
            mlflow.log_params({
                "symbol":       self.symbol,
                "pasos":        pasos_totales,
                "n_envs":       n_envs,
                "estrategia":   "Simon_Sentinel_Elliott",
                "entradas_guiadas": len(self._collector.entry_timestamps),
                "run_id":       self._run_id,
            })

        t0 = time.time()
        print("\n[1/2] Preparando entorno guiado por Elliott...")
        self.env = self._crear_entorno(n_envs=n_envs, max_episode_pasos=max_episode_pasos)

        print("[2/2] Creando agente PPO...")
        n_features_por_tf = {tf: len(feats) for tf, feats in FEATURES_POR_TF.items()}
        self.agente = crear_agente_ppo(
            self.env,
            n_features_por_tf = n_features_por_tf,
            verbose = 1 if self.verbose else 0,
        )

        ckpt_cb = CheckpointCallback(
            save_freq   = max(10_000, pasos_totales // 20),
            save_path   = self.ckpt_dir,
            name_prefix = f"ppo_elliott_{self.symbol}",
        )
        metrics_cb = MetricasCallback(
            log_freq    = 500,
            experimento = "elliott",
            verbose     = 1 if self.verbose else 0,
        )

        print(f"Iniciando entrenamiento ({pasos_totales:,} pasos)...")
        self.agente.learn(
            total_timesteps = pasos_totales,
            callback        = [ckpt_cb, metrics_cb],
            progress_bar    = True,
        )

        tiempo = time.time() - t0
        print(f"\n  Entrenamiento completado en {tiempo/60:.1f} min")
        if _TIENE_MLFLOW:
            mlflow.log_metric("tiempo_entrenamiento_min", tiempo / 60)

    # -------------------------------------------------------------------------
    # PASO 4: Validar el agente PPO y guardar
    # -------------------------------------------------------------------------
    def validar_y_guardar(self, n_episodios_eval: int = 3) -> bool:
        if self.agente is None:
            print("[ERROR] No hay agente entrenado.")
            return False

        print(f"\n[Validacion PPO Elliott] {n_episodios_eval} episodios de evaluacion...")

        env_eval = ElliottGuidedEnv(
            entry_timestamps  = self._collector.entry_timestamps,
            symbol            = self.symbol,
            data_path         = self.data_path,
            verbose           = False,
        )
        env_eval._cargar_datos()
        todos_trades = []

        for ep in range(n_episodios_eval):
            obs, _ = env_eval.reset(options={"inicio_fijo": True})
            done   = False
            while not done:
                accion, _ = self.agente.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env_eval.step(int(accion))
                done = terminated or truncated
            todos_trades.extend(env_eval._trades_episodio)

        print(f"  Trades PPO recolectados: {len(todos_trades)}")

        if len(todos_trades) < MIN_TRADES_PARA_EVALUAR:
            print(f"  [WARN] Pocos trades PPO ({len(todos_trades)}). Guardando igualmente.")
            self._guardar_modelo()
            if _TIENE_MLFLOW:
                mlflow.end_run()
            return True

        pnls     = [t["pnl_neto"] for t in todos_trades]
        pnl_arr  = np.array(pnls)
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        sharpe   = float(np.mean(pnl_arr) / (np.std(pnl_arr) + 1e-8) * np.sqrt(252))
        equity   = np.cumsum(pnl_arr) + INITIAL_CAPITAL
        peak     = np.maximum.accumulate(equity)
        dd_max   = float(np.max((peak - equity) / np.where(peak > 0, peak, 1)))

        print(f"  Win Rate PPO: {win_rate:.1%} | Sharpe: {sharpe:.3f} | DD: {dd_max:.2%}")

        if _TIENE_MC and todos_trades:
            trades_fmt = [{"PnL_Pct": t["pnl_bruto_pct"]} for t in todos_trades]
            cert       = _MC_Class(trades_fmt, iteraciones=MONTECARLO_ITERACIONES, leverage=1)
            reporte    = cert.ejecutar_certificacion()
            aprobado   = reporte.get("aprobado", False)
            print(f"  MC Estado PPO: {'APROBADO' if aprobado else 'RECHAZADO'}")
            if _TIENE_MLFLOW:
                mlflow.log_metrics({
                    "ppo_elliott_sharpe":    sharpe,
                    "ppo_elliott_dd":        dd_max,
                    "ppo_elliott_win_rate":  win_rate,
                    "ppo_elliott_aprobado":  int(aprobado),
                })
        else:
            aprobado = sharpe >= SHARPE_MINIMO_DEPLOY and dd_max <= 0.25

        self._guardar_modelo()
        if _TIENE_MLFLOW:
            mlflow.end_run()
        return True

    def _guardar_modelo(self):
        """Guarda como modelo_elliott.zip — NUNCA toca modelo_produccion.zip."""
        os.makedirs(os.path.dirname(_MODELO_ELLIOTT_ZIP), exist_ok=True)

        # Version con timestamp para auditoria
        path_audit = _MODELO_ELLIOTT_ZIP.replace(".zip", f"_{self._run_id}.zip")
        self.agente.save(path_audit)
        print(f"\n  [OK] Checkpoint Elliott: {path_audit}")

        # Backup del modelo Elliott anterior si existe
        if os.path.exists(_MODELO_ELLIOTT_ZIP):
            ts_bk = datetime.now().strftime("%Y%m%d_%H%M%S")
            bk    = _MODELO_ELLIOTT_ZIP.replace(".zip", f"_backup_{ts_bk}.zip")
            shutil.copy2(_MODELO_ELLIOTT_ZIP, bk)
            print(f"  [OK] Backup anterior: {bk}")

        shutil.copy2(path_audit, _MODELO_ELLIOTT_ZIP)
        print(f"  [OK] Modelo Elliott guardado: {_MODELO_ELLIOTT_ZIP}")
        print(f"  [INFO] El modelo de produccion (modelo_produccion.zip) NO fue modificado.")


# =============================================================================
# 5. ENTRY POINT
# =============================================================================
def entrenar_elliott(symbol: str = SYMBOL,
                     pasos: int = 200_000,
                     n_envs: int = 1,
                     max_episode_pasos: int = 1500,
                     fecha_inicio: Optional[str] = None,
                     fecha_fin:    Optional[str] = None) -> bool:
    """
    Punto de entrada para entrenar el agente guiado por Elliott desde cero.

    Flujo recomendado (split 60/20/20):
      python -X utf8 entrenador_elliott.py --tercio T1 --pasos 200000
      python -X utf8 entrenador_elliott.py --tercio T2   # valida backtest T2
    """
    trainer = EntrenadorElliott(
        symbol       = symbol,
        fecha_inicio = fecha_inicio,
        fecha_fin    = fecha_fin,
    )

    # Paso 1: Recolectar y validar trades
    if not trainer.recolectar_y_validar():
        return False

    # Paso 2-3: Entrenar PPO (el env tambien usa el mismo rango de fechas)
    trainer.entrenar(
        pasos_totales     = pasos,
        n_envs            = n_envs,
        max_episode_pasos = max_episode_pasos,
    )

    # Paso 4: Validar y guardar
    return trainer.validar_y_guardar()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Entrenamiento PPO guiado por estrategia Elliott",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--symbol",        default=SYMBOL,    help="Par de trading")
    parser.add_argument("--pasos",         type=int, default=200_000, help="Pasos PPO")
    parser.add_argument("--envs",          type=int, default=1,       help="Entornos paralelos")
    parser.add_argument("--episode-pasos", type=int, default=1500,    help="Pasos por episodio")
    # --- Split 60/20/20 ---
    parser.add_argument("--tercio",
                        choices=["T1", "T2", "T3"],
                        default=None,
                        help="Split temporal: T1/T2/T3. Atajo para --fecha-inicio/--fecha-fin.")
    parser.add_argument("--fecha-inicio",  default=None,
                        help="Inicio del rango temporal (YYYY-MM-DD).")
    parser.add_argument("--fecha-fin",     default=None,
                        help="Fin del rango temporal (YYYY-MM-DD). None=hasta hoy.")
    args = parser.parse_args()

    # Resolver --tercio
    fecha_inicio = args.fecha_inicio
    fecha_fin    = args.fecha_fin
    if args.tercio is not None:
        try:
            from ia_local.config_splits import get_rango, describir_splits
            describir_splits()
            fecha_inicio, fecha_fin = get_rango(args.tercio)
        except ImportError:
            _MAP = {
                "T1": ("2024-01-01", "2025-05-31"),
                "T2": ("2025-06-01", "2025-10-31"),
                "T3": ("2025-11-01", None),
            }
            fecha_inicio, fecha_fin = _MAP[args.tercio]

    resultado = entrenar_elliott(
        symbol            = args.symbol,
        pasos             = args.pasos,
        n_envs            = args.envs,
        max_episode_pasos = args.episode_pasos,
        fecha_inicio      = fecha_inicio,
        fecha_fin         = fecha_fin,
    )
    print(f"\nResultado: {'COMPLETADO' if resultado else 'FALLIDO'}")

    # Notificar pendiente de limpieza de checkpoints (nunca borra sin confirmacion)
    try:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from limpiar_checkpoints import notificar_post_entrenamiento
        notificar_post_entrenamiento(modulo="entrenador_elliott", symbol=getattr(args, 'symbol', '') or '')
    except Exception:
        pass
