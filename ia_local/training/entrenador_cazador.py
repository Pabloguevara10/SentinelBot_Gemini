# =============================================================================
# NOMBRE: entrenador_cazador.py
# UBICACION: /ia_local/training/
# OBJETIVO: Entrena un agente PPO usando las entradas del simulador_master_cazador
#           (Bollinger Band pyramid) como puntos de inicio de episodio.
#           Genera modelo_cazador.zip completamente separado de modelo_produccion.zip.
#
# DISENO (Opcion A — episodios independientes):
#   Cada apertura de LONG o SHORT del cazador es un episodio independiente.
#   El agente PPO aprende la logica de entrada BB y optimiza la gestion de salida.
#   No se modela cobertura simultanea LONG+SHORT (queda para futura Opcion B).
#
# FLUJO:
#   1. Ejecutar logica BB pyramid sobre historico 1m/5m/15m/1h
#   2. Recolectar eventos de entrada y trades cerrados
#   3. Validar con BlockBootstrapMC
#   4. Entrenar PPO con CazadorGuidedEnv (episodios en timestamps de entrada)
#   5. Guardar como modelo_cazador.zip (nunca sobreescribe modelo_produccion)
#
# TERMINAL DEDICADO (T6):
#   cd <proyecto>
#   python -X utf8 -m ia_local.training.entrenador_cazador --pasos 200000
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
for p in [_TOOLS, _PROJ_ROOT]:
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

# --- Rutas de modelos Cazador (nunca tocan modelo_produccion) ---
_MODELO_CAZADOR_ZIP = os.path.join(_IA_ROOT, "inference", "modelo_cazador.zip")
_DATOS_DIR          = os.path.join(_IA_ROOT, "data")
os.makedirs(_DATOS_DIR, exist_ok=True)


# =============================================================================
# 1. RECOLECTOR DE TRADES CAZADOR
#    Replica la logica de simulador_master_cazador sin depender de nada externo
#    al ecosistema. Usa merge_asof (O(N)) para sincronizacion MTF.
# =============================================================================
class CazadorTradeCollector:
    """
    Ejecuta la logica BB pyramid sobre datos historicos 1m/5m/15m/1h.
    Registra tanto los eventos de apertura (para guiar el env)
    como los cierres parciales (para validacion MC).

    Opcion A: Trata cada LONG y SHORT como episodios independientes.
    """

    def __init__(self, data_path: str = DATA_PATH,
                 fecha_inicio: Optional[str] = None,
                 fecha_fin:    Optional[str] = None):
        self.data_path    = data_path
        self.fecha_inicio = fecha_inicio
        self.fecha_fin    = fecha_fin
        self.trades: List[Dict] = []            # Cierres parciales con pnl_pct
        self.entry_timestamps: List[pd.Timestamp] = []  # Momentos de apertura

        # Estado interno del inventario (espejo de SimuladorPiramideMaster)
        self._lotes_long      = 0.0
        self._lotes_short     = 0.0
        self._precio_prom_long  = 0.0
        self._precio_prom_short = 0.0

    # -------------------------------------------------------------------------
    # Carga de un CSV normalizado y enriquecido con CalculadoraIndicadores
    # -------------------------------------------------------------------------
    def _cargar_df(self, tf: str, enriquecer: bool = True) -> Optional[pd.DataFrame]:
        path = os.path.join(self.data_path, f"historico_{tf}.csv")
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        df = CalculadoraIndicadores.normalizar_timestamp(df)
        df = df.sort_values('timestamp').reset_index(drop=True)
        if enriquecer:
            df = CalculadoraIndicadores.preparar_dataframe_mtf(df)
        return df

    @staticmethod
    def _merge_asof_prefijado(df_base: pd.DataFrame, df_ctx: Optional[pd.DataFrame],
                               prefijo: str, columnas: List[str]) -> pd.DataFrame:
        """Sincroniza contexto de TF mayor al DF base via merge_asof O(N+M)."""
        if df_ctx is None or df_ctx.empty:
            return df_base
        ctx = df_ctx[['timestamp'] + columnas].rename(
            columns={c: f"{prefijo}_{c}" for c in columnas}
        )
        return pd.merge_asof(
            df_base.sort_values('timestamp'),
            ctx.sort_values('timestamp'),
            on        = 'timestamp',
            direction = 'backward',
        )

    # -------------------------------------------------------------------------
    # Gestion de inventario (espejo de SimuladorPiramideMaster)
    # -------------------------------------------------------------------------
    def _abrir_o_rebalancear(self, lado: str, cantidad: float,
                              precio: float, ts: pd.Timestamp, motivo: str):
        if lado == 'LONG':
            total = self._lotes_long + cantidad
            self._precio_prom_long = (
                (self._lotes_long * self._precio_prom_long) + (cantidad * precio)
            ) / total
            self._lotes_long = total
        else:
            total = self._lotes_short + cantidad
            self._precio_prom_short = (
                (self._lotes_short * self._precio_prom_short) + (cantidad * precio)
            ) / total
            self._lotes_short = total

        # Registrar timestamp de apertura para guiar el env
        self.entry_timestamps.append(ts)

    def _cerrar_parcial(self, lado: str, cantidad: float,
                         precio: float, ts: pd.Timestamp, motivo: str):
        if lado == 'LONG' and self._lotes_long > 0:
            cant = min(cantidad, self._lotes_long)
            if self._precio_prom_long > 0:
                pnl_pct = (precio - self._precio_prom_long) / self._precio_prom_long
            else:
                pnl_pct = 0.0
            self._lotes_long -= cant
            self.trades.append({
                "ts":           ts,
                "clase":        "LONG_PARTIAL",
                "pnl_pct":      pnl_pct,
                "pnl_bruto_pct": pnl_pct,   # Para BlockBootstrapMC
                "cantidad":     cant,
                "precio":       precio,
                "motivo":       motivo,
            })

        elif lado == 'SHORT' and self._lotes_short > 0:
            cant = min(cantidad, self._lotes_short)
            if self._precio_prom_short > 0:
                pnl_pct = (self._precio_prom_short - precio) / self._precio_prom_short
            else:
                pnl_pct = 0.0
            self._lotes_short -= cant
            self.trades.append({
                "ts":           ts,
                "clase":        "SHORT_PARTIAL",
                "pnl_pct":      pnl_pct,
                "pnl_bruto_pct": pnl_pct,
                "cantidad":     cant,
                "precio":       precio,
                "motivo":       motivo,
            })

    # -------------------------------------------------------------------------
    # Ejecucion principal del backtest BB pyramid
    # -------------------------------------------------------------------------
    def recolectar(self) -> List[Dict]:
        """
        Ejecuta el backtest BB pyramid completo sobre datos historicos.
        Retorna lista de cierres parciales con su PnL.
        """
        print("[Cazador] Cargando ecosistema MTF (1m/5m/15m/1h)...")
        df_1m  = self._cargar_df("1m",  enriquecer=False)
        df_5m  = self._cargar_df("5m",  enriquecer=True)
        df_15m = self._cargar_df("15m", enriquecer=True)
        df_1h  = self._cargar_df("1h",  enriquecer=True)

        if df_1m is None or df_5m is None or df_15m is None or df_1h is None:
            print("[ERROR] No se pudieron cargar todos los CSVs (1m/5m/15m/1h).")
            return []

        # Filtro temporal por split (fecha_inicio / fecha_fin)
        if self.fecha_inicio or self.fecha_fin:
            fi_str = self.fecha_inicio or "inicio"
            ff_str = self.fecha_fin    or "hoy"
            for nombre, df in [("1m", df_1m), ("5m", df_5m), ("15m", df_15m), ("1h", df_1h)]:
                ts   = pd.to_datetime(df["timestamp"])
                mask = pd.Series(True, index=df.index)
                if self.fecha_inicio:
                    mask &= ts >= pd.Timestamp(self.fecha_inicio)
                if self.fecha_fin:
                    mask &= ts <= pd.Timestamp(self.fecha_fin) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
                n_antes = len(df)
                df_f = df[mask].reset_index(drop=True)
                print(f"[Cazador] Filtro [{fi_str}→{ff_str}] {nombre}: {n_antes} → {len(df_f)} filas")
                if nombre == "1m":  df_1m  = df_f
                elif nombre == "5m":  df_5m  = df_f
                elif nombre == "15m": df_15m = df_f
                else:                 df_1h  = df_f

        print("[Cazador] Sincronizando contextos MTF via merge_asof...")
        cols_bb = ['bb_upper', 'bb_mid', 'bb_lower']
        df_sync = df_1m.copy()
        df_sync = self._merge_asof_prefijado(df_sync, df_5m,  'ctx5m',  cols_bb)
        df_sync = self._merge_asof_prefijado(df_sync, df_15m, 'ctx15m', cols_bb)
        df_sync = self._merge_asof_prefijado(df_sync, df_1h,  'ctx1h',  cols_bb)

        req_cols = [
            'ctx5m_bb_upper',  'ctx5m_bb_lower',
            'ctx15m_bb_upper', 'ctx15m_bb_lower',
            'ctx1h_bb_mid',
        ]
        df_sync = df_sync.dropna(subset=req_cols).reset_index(drop=True)
        print(f"[Cazador] {len(df_sync):,} velas 1m sincronizadas. Ejecutando logica BB...")

        # Vectorizar acceso (igual que simulador_master_cazador para velocidad)
        ts_arr    = df_sync['timestamp'].values
        open_arr  = df_sync['open'].values
        close_arr = df_sync['close'].values
        up5_arr   = df_sync['ctx5m_bb_upper'].values
        lo5_arr   = df_sync['ctx5m_bb_lower'].values
        up15_arr  = df_sync['ctx15m_bb_upper'].values
        lo15_arr  = df_sync['ctx15m_bb_lower'].values
        mid1h_arr = df_sync['ctx1h_bb_mid'].values

        for i in range(len(df_sync)):
            ts = ts_arr[i]
            p  = close_arr[i]
            o  = open_arr[i]

            sesgo = "ALCISTA" if p > mid1h_arr[i] else "BAJISTA"

            # Banda Superior: rechazo short
            if p >= up15_arr[i] or p >= up5_arr[i]:
                if p < o:  # vela bajista
                    if self._lotes_long > 0:
                        self._cerrar_parcial('LONG', 0.5, p, ts, "Rebalanceo Techo")
                    self._abrir_o_rebalancear('SHORT', 1.0, p, ts, "Apertura Short")

            # Banda Inferior: rechazo long
            elif p <= lo15_arr[i] or p <= lo5_arr[i]:
                if p > o:  # vela alcista
                    if self._lotes_short > 0:
                        self._cerrar_parcial('SHORT', self._lotes_short * 0.5, p, ts, "Rebalanceo Suelo")
                    cant_long = 1.5 if sesgo == "ALCISTA" else 1.0
                    self._abrir_o_rebalancear('LONG', cant_long, p, ts, f"Apertura Long ({sesgo})")

            # La Ola: stop por ruptura al 2%
            if self._lotes_short > 0 and self._precio_prom_short > 0:
                if p >= self._precio_prom_short * 1.02:
                    self._cerrar_parcial('SHORT', self._lotes_short, p, ts, "OLA ALCISTA (SL Short)")
            if self._lotes_long > 0 and self._precio_prom_long > 0:
                if p <= self._precio_prom_long * 0.98:
                    self._cerrar_parcial('LONG', self._lotes_long, p, ts, "OLA BAJISTA (SL Long)")

        # Deduplicar timestamps de entrada (la misma vela puede generar LONG y SHORT)
        seen = set()
        dedup_ts = []
        for ts in self.entry_timestamps:
            ts_key = str(ts)
            if ts_key not in seen:
                seen.add(ts_key)
                dedup_ts.append(ts)
        self.entry_timestamps = dedup_ts

        print(f"[Cazador] Backtest finalizado: {len(self.trades)} cierres parciales "
              f"| {len(self.entry_timestamps)} aperturas registradas.")
        return self.trades

    def guardar_dataset(self, run_id: str) -> str:
        """Guarda el dataset en JSON para auditoria."""
        path = os.path.join(_DATOS_DIR, f"trades_cazador_{run_id}.json")
        datos = [
            {k: str(v) if isinstance(v, (pd.Timestamp, np.datetime64)) else
             float(v) if isinstance(v, (np.floating, np.integer)) else v
             for k, v in t.items()}
            for t in self.trades
        ]
        with open(path, 'w') as f:
            json.dump(datos, f, indent=2)
        print(f"[Cazador] Dataset guardado: {path}")
        return path


# =============================================================================
# 2. ENTORNO GUIADO POR ENTRADAS CAZADOR
#    Subclase de TradingEnv que arranca episodios en timestamps BB de entrada.
# =============================================================================
class CazadorGuidedEnv(TradingEnv):
    """
    TradingEnv que inicia episodios en los momentos donde la logica BB pyramid
    habria abierto una posicion LONG o SHORT (toques de banda + vela confirmatoria).

    El agente PPO aprende a identificar condiciones BB favorables y a gestionar
    la posicion (cuando escalar, cuando cerrar, cuando usar La Ola como stop).
    """

    def __init__(self, entry_timestamps: List, **kwargs):
        super().__init__(**kwargs)
        self._entry_timestamps  = entry_timestamps
        self._guided_indices: List[int] = []
        self._indices_resueltos = False

    def _resolver_indices_guiados(self):
        """Mapea timestamps BB a indices del df_principal (15m)."""
        if self._indices_resueltos or not self._loaded:
            return
        ts_series = pd.to_datetime(self.df_principal['timestamp'])
        indices   = []
        for ts in self._entry_timestamps:
            ts_pd = pd.Timestamp(ts)
            diffs = (ts_series - ts_pd).abs()
            idx   = int(diffs.idxmin())
            if WARMUP_STEPS <= idx <= self._n_pasos_totales - self.max_episode_pasos:
                indices.append(idx)
        self._guided_indices    = sorted(set(indices))
        self._indices_resueltos = True
        print(f"[CazadorGuidedEnv] {len(self._guided_indices)} indices guiados "
              f"de {len(self._entry_timestamps)} timestamps Cazador.")

    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)

        if not self._indices_resueltos:
            self._resolver_indices_guiados()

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
    def __init__(self, log_freq: int = 1000, experimento: str = "cazador", verbose: int = 0):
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
# 4. ENTRENADOR PRINCIPAL CAZADOR
# =============================================================================
class EntrenadorCazador:
    """
    Orquestador del ciclo completo para el agente guiado por BB pyramid:
      1. Recolectar trades Cazador del historico
      2. Validar con BlockBootstrapMC
      3. Entrenar PPO con CazadorGuidedEnv
      4. Guardar como modelo_cazador.zip
    """

    def __init__(self, symbol: str = SYMBOL, data_path: str = DATA_PATH, verbose: bool = True,
                 fecha_inicio: Optional[str] = None, fecha_fin: Optional[str] = None):
        self.symbol       = symbol
        self.data_path    = data_path
        self.verbose      = verbose
        self.fecha_inicio = fecha_inicio
        self.fecha_fin    = fecha_fin
        self.agente    = None
        self.env       = None
        self._run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._collector = CazadorTradeCollector(
            data_path    = data_path,
            fecha_inicio = fecha_inicio,
            fecha_fin    = fecha_fin,
        )

        self.ckpt_dir = os.path.join(_IA_ROOT, "inference", "checkpoints_cazador")
        os.makedirs(self.ckpt_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # PASO 1: Recolectar y validar trades
    # -------------------------------------------------------------------------
    def recolectar_y_validar(self) -> bool:
        trades = self._collector.recolectar()
        if not trades:
            print("[FAIL] No se recolectaron trades Cazador. Abortando.")
            return False

        self._collector.guardar_dataset(self._run_id)

        pnls     = [t['pnl_pct'] for t in trades]
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        pnl_arr  = np.array(pnls)
        sharpe   = float(np.mean(pnl_arr) / (np.std(pnl_arr) + 1e-8) * np.sqrt(252))
        equity   = np.cumsum(pnl_arr * INITIAL_CAPITAL) + INITIAL_CAPITAL
        peak     = np.maximum.accumulate(equity)
        dd_max   = float(np.max((peak - equity) / np.where(peak > 0, peak, 1)))

        print(f"\n[Cazador] Metricas del backtest BB pyramid:")
        print(f"  Cierres parciales: {len(trades)} | Win Rate: {win_rate:.1%}")
        print(f"  Sharpe: {sharpe:.3f} | DD Max: {dd_max:.2%}")
        print(f"  [Nota] PnL por cierre parcial, no por trade completo (piramide)")

        if _TIENE_MLFLOW:
            mlflow.log_metrics({
                "cazador_n_trades":  len(trades),
                "cazador_win_rate":  win_rate,
                "cazador_sharpe":    sharpe,
                "cazador_dd_max":    dd_max,
            })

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
            print(f"  Estado Cazador: {'APROBADO' if aprobado else 'RECHAZADO'}")
            if not aprobado:
                print("[WARN] Estrategia Cazador no supera MC. El PPO se entrenara de todas formas.")
        else:
            print(f"  [INFO] MC no disponible o insuficientes trades. Continuando.")

        return True

    # -------------------------------------------------------------------------
    # PASO 2: Crear entorno guiado
    # -------------------------------------------------------------------------
    def _crear_entorno(self, n_envs: int = 1,
                       max_episode_pasos: int = 1500) -> VecNormalize:
        entry_ts = self._collector.entry_timestamps

        def _make_env():
            return CazadorGuidedEnv(
                entry_timestamps  = entry_ts,
                symbol            = self.symbol,
                data_path         = self.data_path,
                verbose           = False,
                max_episode_pasos = max_episode_pasos,
                fecha_inicio      = self.fecha_inicio,
                fecha_fin         = self.fecha_fin,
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
        print(f"  ENTRENAMIENTO CAZADOR | {self.symbol}")
        print(f"  ID: {self._run_id}")
        print(f"  Pasos: {pasos_totales:,} | Envs: {n_envs}")
        print(f"  Entradas BB guiadas: {len(self._collector.entry_timestamps)}")
        print(f"{'='*60}")

        if _TIENE_MLFLOW:
            mlflow.end_run()  # cierra cualquier run auto-creado por log_metrics previo
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment("ia_trading_cazador")
            self._mlflow_run = mlflow.start_run(run_name=f"cazador_{self._run_id}")
            mlflow.log_params({
                "symbol":         self.symbol,
                "pasos":          pasos_totales,
                "n_envs":         n_envs,
                "estrategia":     "simulador_master_cazador_BB",
                "entradas_guiadas": len(self._collector.entry_timestamps),
                "run_id":         self._run_id,
            })

        t0 = time.time()
        print("\n[1/2] Preparando entorno guiado por BB Cazador...")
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
            name_prefix = f"ppo_cazador_{self.symbol}",
        )
        metrics_cb = MetricasCallback(
            log_freq    = 500,
            experimento = "cazador",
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

        print(f"\n[Validacion PPO Cazador] {n_episodios_eval} episodios de evaluacion...")

        env_eval = CazadorGuidedEnv(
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
                    "ppo_cazador_sharpe":   sharpe,
                    "ppo_cazador_dd":       dd_max,
                    "ppo_cazador_win_rate": win_rate,
                    "ppo_cazador_aprobado": int(aprobado),
                })
        else:
            aprobado = sharpe >= SHARPE_MINIMO_DEPLOY and dd_max <= 0.25

        self._guardar_modelo()
        if _TIENE_MLFLOW:
            mlflow.end_run()
        return True

    def _guardar_modelo(self):
        """Guarda como modelo_cazador.zip — NUNCA toca modelo_produccion.zip."""
        os.makedirs(os.path.dirname(_MODELO_CAZADOR_ZIP), exist_ok=True)

        path_audit = _MODELO_CAZADOR_ZIP.replace(".zip", f"_{self._run_id}.zip")
        self.agente.save(path_audit)
        print(f"\n  [OK] Checkpoint Cazador: {path_audit}")

        if os.path.exists(_MODELO_CAZADOR_ZIP):
            ts_bk = datetime.now().strftime("%Y%m%d_%H%M%S")
            bk    = _MODELO_CAZADOR_ZIP.replace(".zip", f"_backup_{ts_bk}.zip")
            shutil.copy2(_MODELO_CAZADOR_ZIP, bk)
            print(f"  [OK] Backup anterior: {bk}")

        shutil.copy2(path_audit, _MODELO_CAZADOR_ZIP)
        print(f"  [OK] Modelo Cazador guardado: {_MODELO_CAZADOR_ZIP}")
        print(f"  [INFO] El modelo de produccion (modelo_produccion.zip) NO fue modificado.")


# =============================================================================
# 5. ENTRY POINT
# =============================================================================
def entrenar_cazador(symbol: str = SYMBOL,
                     pasos: int = 200_000,
                     n_envs: int = 1,
                     max_episode_pasos: int = 1500,
                     fecha_inicio: Optional[str] = None,
                     fecha_fin:    Optional[str] = None) -> bool:
    """
    Punto de entrada para entrenar el agente guiado por BB pyramid desde cero.

    Flujo recomendado (split 60/20/20):
      python -X utf8 entrenador_cazador.py --tercio T1 --pasos 200000
    """
    trainer = EntrenadorCazador(
        symbol       = symbol,
        fecha_inicio = fecha_inicio,
        fecha_fin    = fecha_fin,
    )

    if not trainer.recolectar_y_validar():
        return False

    trainer.entrenar(
        pasos_totales     = pasos,
        n_envs            = n_envs,
        max_episode_pasos = max_episode_pasos,
    )

    return trainer.validar_y_guardar()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Entrenamiento PPO guiado por estrategia BB Cazador",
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

    resultado = entrenar_cazador(
        symbol            = args.symbol,
        pasos             = args.pasos,
        n_envs            = args.envs,
        fecha_inicio      = fecha_inicio,
        fecha_fin         = fecha_fin,
        max_episode_pasos = args.episode_pasos,
    )
    print(f"\nResultado: {'COMPLETADO' if resultado else 'FALLIDO'}")

    # Notificar pendiente de limpieza de checkpoints (nunca borra sin confirmacion)
    try:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from limpiar_checkpoints import notificar_post_entrenamiento
        notificar_post_entrenamiento(modulo="entrenador_cazador", symbol=getattr(args, 'symbol', '') or '')
    except Exception:
        pass
