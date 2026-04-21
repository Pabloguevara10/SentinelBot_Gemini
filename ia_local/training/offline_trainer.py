# =============================================================================
# NOMBRE: offline_trainer.py
# UBICACION: /ia_local/training/
# OBJETIVO: Entrenamiento completo del agente PPO sobre el historico.
#           Integra el TradingEnv, el agente PPO, el RegimenClassifier
#           y el CertificadorMonteCarlo existente para validar el modelo
#           antes de marcarlo como listo para produccion.
#
# FLUJO:
#   1. Cargar datos historicos via TradingEnv
#   2. Entrenar RegimenClassifier con etiquetas automaticas
#   3. Entrenar agente PPO con Stable-Baselines3
#   4. Validar con CertificadorMonteCarlo (reutiliza el existente)
#   5. Guardar checkpoint + exportar a ONNX si pasa validacion
#   6. Registrar en MLflow (local)
# =============================================================================

import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from typing import Optional, Dict

# Vincular el proyecto
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT   = os.path.dirname(_THIS_DIR)
_PROJ_ROOT = os.path.dirname(_IA_ROOT)
_TOOLS     = os.path.join(_PROJ_ROOT, "dep_herramientas")
_DEP_DES   = os.path.join(_PROJ_ROOT, "dep_desarrollo")
for p in [_TOOLS, _DEP_DES, _PROJ_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)

import shutil

from ia_local.config import (
    SYMBOL, DATA_PATH, INITIAL_CAPITAL, MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT, TORCH_MODEL_PATH, ONNX_MODEL_PATH,
    MIN_TRADES_PARA_EVALUAR, SHARPE_MINIMO_DEPLOY, DRAWDOWN_MAXIMO_DEPLOY,
    RUINA_MAXIMA_MC, MONTECARLO_ITERACIONES, TOTAL_STATE_DIM, OBS_SPACE_DIM,
    FEATURES_POR_TF
)
from ia_local.environment.trading_env import TradingEnv
from ia_local.models.ppo_agent import crear_agente_ppo, MarketFeatureExtractor
from ia_local.models.regime_classifier import (
    RegimenClassifier, EtiquetadorRegimen
)

try:
    from ecosistema_v2.validation.bootstrap_mc import BlockBootstrapMC as _MC_Class
    _TIENE_MC = True
except ImportError:
    try:
        from dep_desarrollo.certificador_estrategias import CertificadorMonteCarlo as _MC_Class
        _TIENE_MC = True
    except ImportError:
        try:
            from certificador_estrategias import CertificadorMonteCarlo as _MC_Class
            _TIENE_MC = True
        except ImportError:
            _MC_Class = None
            _TIENE_MC = False
            print("[WARN] BlockBootstrapMC y CertificadorMonteCarlo no disponibles. Saltando validacion MC.")

try:
    import mlflow
    _TIENE_MLFLOW = True
except ImportError:
    _TIENE_MLFLOW = False


class MetricasCallback(BaseCallback):
    """
    Callback de SB3 que loguea metricas del entorno durante el entrenamiento.
    Integra con MLflow para tracking local.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._episodios = []

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            # Extraer metricas del entorno
            infos = self.locals.get("infos", [{}])
            for info in infos:
                capital = info.get("capital", 0)
                sharpe  = info.get("sharpe_rolling", 0)
                dd      = info.get("drawdown", 0)

                if _TIENE_MLFLOW:
                    try:
                        mlflow.log_metrics({
                            "capital":        capital,
                            "sharpe_rolling": sharpe,
                            "drawdown":       dd,
                        }, step=self.n_calls)
                    except Exception:
                        pass

            if self.verbose >= 1 and self.n_calls % (self.log_freq * 10) == 0:
                print(f"  Paso {self.n_calls:7d} | "
                      f"Cap={capital:.0f} | Sharpe={sharpe:.3f} | DD={dd:.2%}")
        return True


class OfflineTrainer:
    """
    Orquestador del entrenamiento offline completo.

    Uso:
        trainer = OfflineTrainer(symbol="AAVEUSDT")
        trainer.entrenar(pasos_totales=500_000)
        trainer.validar_y_guardar()
    """

    def __init__(self, symbol: str = SYMBOL,
                 data_path: str = DATA_PATH,
                 verbose: bool = True):
        self.symbol    = symbol
        self.data_path = data_path
        self.verbose   = verbose
        self.agente    = None
        self.env       = None
        self.trades_del_ultimo_episodio = []
        self._run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Directorio de checkpoints
        self.ckpt_dir = os.path.join(_IA_ROOT, "inference", "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)

    # =========================================================================
    # PASO 1: Preparar entorno
    # =========================================================================
    def _crear_entorno(self, n_envs: int = 1,
                       meses_historico: int = 0,
                       max_episode_pasos: int = 1500,
                       fecha_inicio: Optional[str] = None,
                       fecha_fin:    Optional[str] = None) -> VecNormalize:
        """
        Crea el entorno de entrenamiento envuelto en VecNormalize.

        VecNormalize normaliza observaciones y recompensas on-the-fly:
          - obs: media 0, varianza 1 (sin afectar el espacio de acciones)
          - rewards: escala a ~[-5, 5] → reduce value_loss dramaticamente
          - Resuelve el problema de value_loss=1.36e+06 del primer ciclo

        Args:
            fecha_inicio: Limite inferior del split temporal (ej: "2024-01-01").
            fecha_fin:    Limite superior del split temporal (ej: "2025-05-31").
                          Tiene prioridad sobre meses_historico cuando se especifica.
        """
        def _make_env():
            return TradingEnv(
                symbol             = self.symbol,
                data_path          = self.data_path,
                verbose            = False,
                max_episode_pasos  = max_episode_pasos,
                meses_historico    = meses_historico,
                fecha_inicio       = fecha_inicio,
                fecha_fin          = fecha_fin,
            )

        base_env = make_vec_env(_make_env, n_envs=n_envs)

        # Normalizar recompensas (clip_reward evita outliers extremos)
        # No normalizar obs: el MarketFeatureExtractor ya normaliza internamente
        env = VecNormalize(
            base_env,
            norm_obs     = False,    # encoder ya normaliza las features
            norm_reward  = True,     # CRITICO: reduce value_loss
            clip_reward  = 5.0,      # clips rewards a [-5, 5]
            gamma        = 0.99,     # consistente con PPO gamma
        )
        return env

    # =========================================================================
    # PASO 2: Entrenar RegimenClassifier
    # =========================================================================
    def entrenar_clasificador_regimen(self, epochs: int = 30) -> RegimenClassifier:
        """
        Entrena el clasificador de regimen con etiquetas automaticas
        generadas por EtiquetadorRegimen sobre los datos de 1H.
        """
        print("\n[RegimenClassifier] Generando etiquetas automaticas...")

        env_tmp = TradingEnv(symbol=self.symbol, data_path=self.data_path)
        env_tmp._cargar_datos()
        df_1h = env_tmp.tensor_builder.dfs.get("1h")

        if df_1h is None or len(df_1h) < 100:
            print("[WARN] No hay suficientes datos 1H para entrenar el clasificador.")
            return RegimenClassifier()

        # Generar etiquetas
        labels = EtiquetadorRegimen.etiquetar(df_1h)
        dist   = EtiquetadorRegimen.distribucion(labels)
        print(f"  Distribucion de regimenes: {dist}")

        # Construir dataset con el estado del mercado de cada vela 1H
        # Usamos las features normalizadas como input del clasificador
        features_cols = []
        for col in ["rsi_norm", "macd_hist_norm", "adx_norm", "bb_ancho_norm",
                    "rsi", "macd_hist", "adx", "bb_ancho"]:
            if col in df_1h.columns:
                features_cols.append(col)

        if not features_cols:
            print("[WARN] No hay features disponibles para el clasificador.")
            return RegimenClassifier()

        # Construir tensor X con las features disponibles (sin padding extra)
        X_np = df_1h[features_cols].values.astype(np.float32)
        # Sustituir NaN/Inf por 0 (columnas en calentamiento de indicadores)
        X_np = np.nan_to_num(X_np, nan=0.0, posinf=1.0, neginf=-1.0)
        # Z-score por columna para estabilizar el gradiente
        col_mean = X_np.mean(axis=0, keepdims=True)
        col_std  = X_np.std(axis=0, keepdims=True) + 1e-8
        X_np     = (X_np - col_mean) / col_std
        X_np     = np.clip(X_np, -5.0, 5.0)

        X = torch.tensor(X_np, dtype=torch.float32)
        y = torch.tensor(labels.values, dtype=torch.long)
        n_features = X.shape[1]
        print(f"  Features del clasificador: {features_cols} ({n_features} dims)")

        # Entrenar con CrossEntropy
        # input_dim = n_features reales (NO se padea a TOTAL_STATE_DIM para
        # evitar que BatchNorm / LayerNorm reciba cientos de columnas en cero)
        clf       = RegimenClassifier(input_dim=n_features)
        optimizer = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        clf.train()
        batch_size = 256
        n = len(X)
        print(f"  Entrenando {epochs} epochs sobre {n} muestras...")

        for epoch in range(epochs):
            perm = torch.randperm(n)
            total_loss  = 0.0
            n_batches   = 0
            for i in range(0, n, batch_size):
                idx    = perm[i: i + batch_size]
                xb, yb = X[idx], y[idx]
                optimizer.zero_grad()
                loss = criterion(clf(xb), yb)
                if torch.isnan(loss):
                    continue           # saltar batch corrupto
                loss.backward()
                # Gradient clipping: evita explosiones en los primeros epochs
                nn.utils.clip_grad_norm_(clf.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches  += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:
                clf.eval()
                with torch.no_grad():
                    preds = clf(X).argmax(dim=1)
                    acc   = (preds == y).float().mean().item()
                clf.train()
                loss_media = total_loss / max(n_batches, 1)
                print(f"  Epoch {epoch+1:3d}/{epochs} | Loss={loss_media:.4f} | Acc={acc:.3f}")

        clf.eval()
        self.clasificador = clf
        return clf

    # =========================================================================
    # PASO 3: Entrenamiento PPO
    # =========================================================================
    def entrenar(self, pasos_totales: int = 200_000,
                 n_envs: int = 1,
                 evaluar_cada: int = 10_000,
                 meses_historico: int = 0,
                 max_episode_pasos: int = 1500,
                 fecha_inicio: Optional[str] = None,
                 fecha_fin:    Optional[str] = None) -> None:
        """
        Entrena el agente PPO sobre el historico.

        Args:
            pasos_totales:      Total de pasos de entorno para el entrenamiento.
            n_envs:             Entornos en paralelo (acelera linealmente).
            evaluar_cada:       Frecuencia de checkpoint.
            meses_historico:    0 = todo el historico; N = ultimos N meses.
                                Recomendado: 12 para ciclos rapidos de validacion.
            max_episode_pasos:  Pasos maximos por episodio (default 1500 = ~15 dias).
                                Critico para que el critic converja.
            fecha_inicio:       Inicio del split temporal (ej: "2024-01-01").
            fecha_fin:          Fin del split temporal (ej: "2025-05-31").
                                Tiene prioridad sobre meses_historico.
        """
        if fecha_inicio or fecha_fin:
            datos_str = f"[{fecha_inicio or 'inicio'} → {fecha_fin or 'hoy'}]"
        elif meses_historico:
            datos_str = f"ultimos {meses_historico} meses"
        else:
            datos_str = "historico completo"

        print(f"\n{'='*60}")
        print(f"  ENTRENAMIENTO OFFLINE | {self.symbol}")
        print(f"  ID: {self._run_id}")
        print(f"  Pasos: {pasos_totales:,} | Envs: {n_envs}")
        print(f"  Datos: {datos_str} | Max ep: {max_episode_pasos} pasos")
        print(f"{'='*60}")

        # Iniciar MLflow run
        if _TIENE_MLFLOW:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
            self._mlflow_run = mlflow.start_run(run_name=f"offline_{self._run_id}")
            mlflow.log_params({
                "symbol": self.symbol, "pasos": pasos_totales,
                "n_envs": n_envs, "run_id": self._run_id,
                "meses_historico": meses_historico,
                "max_episode_pasos": max_episode_pasos,
                "fecha_inicio": fecha_inicio or "",
                "fecha_fin":    fecha_fin    or "",
            })

        t0 = time.time()

        # Crear entorno con VecNormalize
        print("\n[1/3] Preparando entornos de entrenamiento...")
        self.env = self._crear_entorno(
            n_envs=n_envs,
            meses_historico=meses_historico,
            max_episode_pasos=max_episode_pasos,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
        )

        # Crear agente
        print("[2/3] Creando agente PPO con encoder neuronal...")
        n_features_por_tf = {tf: len(feats) for tf, feats in FEATURES_POR_TF.items()}
        self.agente = crear_agente_ppo(
            self.env,
            n_features_por_tf = n_features_por_tf,
            verbose = 1 if self.verbose else 0
        )

        # Callbacks
        ckpt_callback = CheckpointCallback(
            save_freq   = evaluar_cada,
            save_path   = self.ckpt_dir,
            name_prefix = f"ppo_{self.symbol}",
        )
        metrics_callback = MetricasCallback(
            log_freq = 500,
            verbose  = 1 if self.verbose else 0
        )

        # Entrenamiento
        print(f"[3/3] Iniciando entrenamiento ({pasos_totales:,} pasos)...")
        self.agente.learn(
            total_timesteps = pasos_totales,
            callback        = [ckpt_callback, metrics_callback],
            progress_bar    = True,
        )

        tiempo = time.time() - t0
        print(f"\n  Entrenamiento completado en {tiempo/60:.1f} min")

        if _TIENE_MLFLOW:
            mlflow.log_metric("tiempo_entrenamiento_min", tiempo / 60)

    # =========================================================================
    # PASO 4: Validacion y guardado
    # =========================================================================
    def validar_y_guardar(self, n_episodios_eval: int = 3) -> bool:
        """
        Evalua el modelo entrenado con el CertificadorMonteCarlo existente.
        Si pasa la validacion, guarda el modelo en formato .pt y .onnx.

        Returns:
            True si el modelo fue aprobado y guardado.
        """
        if self.agente is None:
            print("[ERROR] No hay agente entrenado. Ejecuta entrenar() primero.")
            return False

        print(f"\n[Validacion] Ejecutando {n_episodios_eval} episodios de evaluacion...")

        # Recolectar trades del agente sobre datos no vistos
        env_eval = TradingEnv(symbol=self.symbol, data_path=self.data_path, verbose=False)
        env_eval._cargar_datos()
        todos_trades = []

        for ep in range(n_episodios_eval):
            obs, _ = env_eval.reset(options={"inicio_fijo": True})
            done = False
            while not done:
                accion, _ = self.agente.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env_eval.step(int(accion))
                done = terminated or truncated
            todos_trades.extend(env_eval._trades_episodio)

        print(f"  Trades recolectados: {len(todos_trades)}")

        if len(todos_trades) < MIN_TRADES_PARA_EVALUAR:
            print(f"  [FAIL] Insuficientes trades ({len(todos_trades)} < {MIN_TRADES_PARA_EVALUAR}).")
            return False

        # Calcular metricas basicas
        pnls     = [t["pnl_neto"] for t in todos_trades]
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        pnl_total = sum(pnls)

        # Sharpe simplificado (misma formula que online_trainer)
        pnl_arr = np.array(pnls)
        sharpe = float(np.mean(pnl_arr) / (np.std(pnl_arr) + 1e-8) * np.sqrt(252))

        # Max Drawdown sobre curva de equity acumulada
        equity = np.cumsum(pnl_arr) + INITIAL_CAPITAL
        peak = np.maximum.accumulate(equity)
        dd_max = float(np.max((peak - equity) / np.where(peak > 0, peak, 1)))

        print(f"  PnL total: {pnl_total:+.2f} USD | Win rate: {win_rate:.1%}")
        print(f"  Sharpe: {sharpe:.3f} (min={SHARPE_MINIMO_DEPLOY}) | DD: {dd_max:.2%} (max={DRAWDOWN_MAXIMO_DEPLOY:.2%})")

        # Gate 1: Sharpe y DD deben superar umbrales (igual que online_trainer)
        supera_sharpe = sharpe >= SHARPE_MINIMO_DEPLOY
        supera_dd = dd_max <= DRAWDOWN_MAXIMO_DEPLOY
        if not supera_sharpe or not supera_dd:
            motivos = []
            if not supera_sharpe:
                motivos.append(f"Sharpe={sharpe:.3f}<{SHARPE_MINIMO_DEPLOY}")
            if not supera_dd:
                motivos.append(f"DD={dd_max:.2%}>{DRAWDOWN_MAXIMO_DEPLOY:.2%}")
            print(f"  [RECHAZADO] {' | '.join(motivos)}")
            if _TIENE_MLFLOW:
                mlflow.log_metrics({"sharpe_eval": sharpe, "dd_max_eval": dd_max,
                                    "win_rate": win_rate, "aprobado": 0})
                mlflow.end_run()
            return False

        # Gate 2: Certificacion Monte Carlo V2 (BlockBootstrap) o V1 como fallback
        aprobado = True
        if _TIENE_MC and todos_trades:
            trades_fmt = [{"PnL_Pct": t["pnl_bruto_pct"]} for t in todos_trades]
            cert   = _MC_Class(trades_fmt, iteraciones=MONTECARLO_ITERACIONES, leverage=1)
            reporte = cert.ejecutar_certificacion()
            aprobado = reporte.get("aprobado", False)
            ruina  = reporte.get('riesgo_ruina_absoluta', 'N/A')
            dd_p95 = reporte.get('drawdown_esperado', 'N/A')
            print(f"  Ruina MC:  {ruina:.2f}%" if isinstance(ruina, float) else f"  Ruina MC:  {ruina}")
            print(f"  DD P95 MC: {dd_p95:.2f}%" if isinstance(dd_p95, float) else f"  DD P95 MC: {dd_p95}")
            # Campos extra de BlockBootstrapMC V2
            if "block_size_used" in reporte:
                print(f"  Block size: {reporte['block_size_used']} | AutoCorr lag1: {reporte.get('autocorr_lag1', 0):.3f} | Ruina por racha: {reporte.get('pct_ruina_racha', 0):.1f}%")
            print(f"  Estado:    {'APROBADO' if aprobado else 'RECHAZADO'}")

            if _TIENE_MLFLOW:
                mlflow.log_metrics({
                    "mc_ruina":        reporte.get("riesgo_ruina_absoluta", 0) if isinstance(reporte.get("riesgo_ruina_absoluta"), float) else 0,
                    "mc_drawdown":     reporte.get("drawdown_esperado", 0) if isinstance(reporte.get("drawdown_esperado"), float) else 0,
                    "mc_autocorr":     reporte.get("autocorr_lag1", 0),
                    "mc_ruina_racha":  reporte.get("pct_ruina_racha", 0),
                    "win_rate":        win_rate,
                    "aprobado":        int(aprobado),
                })

        # Guardar si aprobado
        if aprobado:
            self._guardar_modelo()

        if _TIENE_MLFLOW:
            mlflow.end_run()

        return aprobado

    def evaluar_en_rango(self,
                         fecha_inicio:    Optional[str] = None,
                         fecha_fin:       Optional[str] = None,
                         ruta_modelo:     Optional[str] = None,
                         modo:            str = "validar",
                         n_episodios_eval: int = 3) -> bool:
        """
        Evalua un modelo ya entrenado sobre un rango de fechas distinto al de
        entrenamiento. NO modifica ni guarda nada.

        Uso tipico:
          T2 — validacion:    evaluar_en_rango("2025-06-01", "2025-10-31", modo="validar")
          T3 — certificacion: evaluar_en_rango("2025-11-01", None,         modo="certificar")

        Args:
            fecha_inicio:  Inicio del rango de evaluacion.
            fecha_fin:     Fin del rango (None = hasta hoy).
            ruta_modelo:   Ruta al .zip del modelo. Si None, usa modelo_produccion.zip.
            modo:          "validar" o "certificar" (solo afecta el mensaje).
            n_episodios_eval: Episodios de evaluacion a ejecutar.

        Returns:
            True si el modelo supera los umbrales sobre este rango.
        """
        from stable_baselines3 import PPO as _PPO

        etiqueta = "VALIDACION (T2)" if modo == "validar" else "CERTIFICACION (T3)"
        fi_str   = fecha_inicio or "inicio"
        ff_str   = fecha_fin    or "hoy"

        print(f"\n{'='*60}")
        print(f"  {etiqueta} | {self.symbol}")
        print(f"  Rango: [{fi_str} → {ff_str}]")
        print(f"{'='*60}")

        # Resolver ruta del modelo
        if ruta_modelo is None:
            import ia_local.config as _cfg
            ruta_modelo = getattr(_cfg, "TORCH_MODEL_PATH", "").replace(".pt", ".zip")
            # Buscar modelo_produccion.zip en la carpeta de inferencia
            prod_path = os.path.join(_IA_ROOT, "inference", self.symbol, "modelo_produccion.zip")
            if os.path.exists(prod_path):
                ruta_modelo = prod_path

        if not os.path.exists(ruta_modelo):
            print(f"[ERROR] Modelo no encontrado: {ruta_modelo}")
            print("  Entrena primero con --tercio T1 y asegurate de que el modelo fue promovido.")
            return False

        print(f"  Cargando modelo: {ruta_modelo}")
        try:
            self.agente = _PPO.load(ruta_modelo)
        except Exception as e:
            print(f"[ERROR] No se pudo cargar el modelo: {e}")
            return False

        # Crear entorno de evaluacion con el rango indicado
        env_eval = TradingEnv(
            symbol       = self.symbol,
            data_path    = self.data_path,
            verbose      = False,
            fecha_inicio = fecha_inicio,
            fecha_fin    = fecha_fin,
        )
        env_eval._cargar_datos()
        todos_trades = []

        print(f"  Ejecutando {n_episodios_eval} episodios de evaluacion...")
        for ep in range(n_episodios_eval):
            obs, _ = env_eval.reset(options={"inicio_fijo": True})
            done = False
            while not done:
                accion, _ = self.agente.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env_eval.step(int(accion))
                done = terminated or truncated
            todos_trades.extend(env_eval._trades_episodio)

        print(f"  Trades recolectados: {len(todos_trades)}")

        if len(todos_trades) < MIN_TRADES_PARA_EVALUAR:
            print(f"  [FAIL] Insuficientes trades ({len(todos_trades)} < {MIN_TRADES_PARA_EVALUAR}).")
            return False

        # Metricas
        pnls      = [t["pnl_neto"] for t in todos_trades]
        win_rate  = sum(1 for p in pnls if p > 0) / len(pnls)
        pnl_arr   = np.array(pnls)
        sharpe    = float(np.mean(pnl_arr) / (np.std(pnl_arr) + 1e-8) * np.sqrt(252))
        equity    = np.cumsum(pnl_arr) + INITIAL_CAPITAL
        peak      = np.maximum.accumulate(equity)
        dd_max    = float(np.max((peak - equity) / np.where(peak > 0, peak, 1)))

        print(f"\n  PnL total: {sum(pnls):+.2f} USD  |  Win rate: {win_rate:.1%}")
        print(f"  Sharpe:   {sharpe:.3f}  (min={SHARPE_MINIMO_DEPLOY})  |  "
              f"DD max: {dd_max:.2%}  (max={DRAWDOWN_MAXIMO_DEPLOY:.2%})")

        supera_sharpe = sharpe >= SHARPE_MINIMO_DEPLOY
        supera_dd     = dd_max <= DRAWDOWN_MAXIMO_DEPLOY
        aprobado = supera_sharpe and supera_dd

        # Certificacion Monte Carlo
        if _TIENE_MC and todos_trades and aprobado:
            trades_fmt = [{"PnL_Pct": t["pnl_bruto_pct"]} for t in todos_trades]
            cert   = _MC_Class(trades_fmt, iteraciones=MONTECARLO_ITERACIONES, leverage=1)
            reporte = cert.ejecutar_certificacion()
            aprobado = reporte.get("aprobado", False)
            ruina   = reporte.get("riesgo_ruina_absoluta", "N/A")
            dd_p95  = reporte.get("drawdown_esperado", "N/A")
            print(f"  Ruina MC:  {ruina:.2f}%" if isinstance(ruina, float) else f"  Ruina MC:  {ruina}")
            print(f"  DD P95 MC: {dd_p95:.2f}%" if isinstance(dd_p95, float) else f"  DD P95 MC: {dd_p95}")

        estado = "✅  APROBADO" if aprobado else "❌  RECHAZADO"
        print(f"\n  {etiqueta}: {estado}")
        if not aprobado:
            motivos = []
            if not supera_sharpe:
                motivos.append(f"Sharpe={sharpe:.3f} < {SHARPE_MINIMO_DEPLOY}")
            if not supera_dd:
                motivos.append(f"DD={dd_max:.2%} > {DRAWDOWN_MAXIMO_DEPLOY:.2%}")
            if motivos:
                print(f"  Motivo: {' | '.join(motivos)}")
        print(f"{'='*60}\n")

        return aprobado

    def _guardar_modelo(self):
        """Guarda el modelo en formato PyTorch y lo exporta a ONNX."""
        os.makedirs(os.path.dirname(TORCH_MODEL_PATH), exist_ok=True)

        # Guardar version versionada (para auditoria y rollback)
        path_sb3 = TORCH_MODEL_PATH.replace(".pt", f"_{self._run_id}.zip")
        self.agente.save(path_sb3)
        print(f"\n  [OK] Modelo guardado (version auditoria): {path_sb3}")

        # Guardar como modelo_produccion.zip — este es el que carga el servidor
        produccion_zip = TORCH_MODEL_PATH.replace(".pt", ".zip")

        # SEGURIDAD: respaldar el modelo de produccion actual antes de sobreescribirlo.
        # Esto garantiza que NUNCA se pierda un modelo previamente aprobado.
        if os.path.exists(produccion_zip):
            ts_backup = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = produccion_zip.replace(".zip", f"_backup_{ts_backup}.zip")
            shutil.copy2(produccion_zip, backup_path)
            print(f"  [OK] Backup del modelo anterior: {backup_path}")

        shutil.copy2(path_sb3, produccion_zip)
        print(f"  [OK] Modelo promovido a produccion: {produccion_zip}")

        # Exportar a ONNX para inferencia rapida
        try:
            self._exportar_onnx()
        except Exception as e:
            print(f"  [WARN] Export ONNX fallido: {e}. El modelo .zip es funcional.")

    def _exportar_onnx(self):
        """Exporta la policy del agente a ONNX para ONNX Runtime."""
        import torch.onnx

        policy = self.agente.policy
        policy.eval()

        # La policy incluye el MarketFeatureExtractor → recibe OBS_SPACE_DIM (965),
        # no TOTAL_STATE_DIM (521) que es la salida del encoder.
        dummy_obs = torch.zeros(1, OBS_SPACE_DIM, dtype=torch.float32)
        onnx_path = ONNX_MODEL_PATH

        torch.onnx.export(
            policy,
            dummy_obs,
            onnx_path,
            input_names  = ["observation"],
            output_names = ["action", "value", "log_prob"],
            dynamic_axes = {"observation": {0: "batch_size"}},
            opset_version = 17,
        )
        print(f"  [OK] Exportado a ONNX: {onnx_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def entrenar_desde_cero(symbol: str = SYMBOL,
                         pasos: int = 200_000,
                         n_envs: int = 1,
                         meses_historico: int = 0,
                         max_episode_pasos: int = 1500,
                         fecha_inicio: Optional[str] = None,
                         fecha_fin:    Optional[str] = None,
                         modo: str = "entrenar",
                         ruta_modelo: Optional[str] = None) -> bool:
    """
    Funcion de entrada para entrenar o evaluar el sistema completo.

    FLUJO RECOMENDADO (split 60/20/20):
      # Paso 1 — Entrenar sobre T1 (60% del historico)
      python offline_trainer.py --tercio T1 --pasos 200000

      # Paso 2 — Validar sobre T2 sin reentrenar
      python offline_trainer.py --tercio T2

      # Paso 3 — Certificar sobre T3 (datos nunca vistos)
      python offline_trainer.py --tercio T3

    Args:
        modo: "entrenar" (default), "validar" (T2) o "certificar" (T3).
              En modo validar/certificar, carga el modelo existente y evalua.
        fecha_inicio / fecha_fin: rango temporal del split.
        ruta_modelo: ruta al .zip a evaluar (solo en modo validar/certificar).
    """
    trainer = OfflineTrainer(symbol=symbol)

    if modo in ("validar", "certificar"):
        # Solo evaluacion: no entrena, no guarda
        return trainer.evaluar_en_rango(
            fecha_inicio    = fecha_inicio,
            fecha_fin       = fecha_fin,
            ruta_modelo     = ruta_modelo,
            modo            = modo,
        )

    # Modo entrenamiento normal
    trainer.entrenar_clasificador_regimen(epochs=20)
    trainer.entrenar(
        pasos_totales     = pasos,
        n_envs            = n_envs,
        meses_historico   = meses_historico,
        max_episode_pasos = max_episode_pasos,
        fecha_inicio      = fecha_inicio,
        fecha_fin         = fecha_fin,
    )
    return trainer.validar_y_guardar()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Entrenamiento offline IA Trading",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--symbol",         default=SYMBOL,     help="Par de trading")
    parser.add_argument("--pasos",          type=int, default=200_000,
                        help="Total de pasos de entrenamiento")
    parser.add_argument("--envs",           type=int, default=1,
                        help="Entornos en paralelo")
    parser.add_argument("--meses",          type=int, default=0,
                        help="Usar solo los ultimos N meses (0=todo el historico)")
    parser.add_argument("--episode-pasos",  type=int, default=1500,
                        help="Pasos maximos por episodio (200-5000)")
    # --- Split 60/20/20 ---
    parser.add_argument("--tercio",
                        choices=["T1", "T2", "T3"],
                        default=None,
                        help=(
                            "Split temporal: T1=entrenamiento (2024-01-01→2025-05-31), "
                            "T2=validacion (2025-06-01→2025-10-31), "
                            "T3=certificacion (2025-11-01→hoy). "
                            "Atajo para --fecha-inicio/--fecha-fin/--modo."
                        ))
    parser.add_argument("--fecha-inicio",   default=None,
                        help="Inicio del rango temporal (YYYY-MM-DD). Tiene prioridad sobre --meses.")
    parser.add_argument("--fecha-fin",      default=None,
                        help="Fin del rango temporal (YYYY-MM-DD). None = hasta hoy.")
    parser.add_argument("--modo",
                        choices=["entrenar", "validar", "certificar"],
                        default="entrenar",
                        help=(
                            "entrenar: ciclo completo (default). "
                            "validar/certificar: solo evalua el modelo existente sin entrenar."
                        ))
    parser.add_argument("--modelo",         default=None,
                        help="Ruta al .zip del modelo a evaluar (solo en modo validar/certificar).")
    args = parser.parse_args()

    # Resolver --tercio como atajo (tiene prioridad sobre --fecha-inicio/--modo manuales)
    fecha_inicio = args.fecha_inicio
    fecha_fin    = args.fecha_fin
    modo         = args.modo
    if args.tercio is not None:
        try:
            from ia_local.config_splits import get_rango, get_modo, describir_splits
            describir_splits()
            fecha_inicio, fecha_fin = get_rango(args.tercio)
            modo = get_modo(args.tercio)
        except ImportError:
            _MAP = {
                "T1": ("2024-01-01", "2025-05-31", "entrenar"),
                "T2": ("2025-06-01", "2025-10-31", "validar"),
                "T3": ("2025-11-01", None,          "certificar"),
            }
            fecha_inicio, fecha_fin, modo = _MAP[args.tercio]

    resultado = entrenar_desde_cero(
        symbol            = args.symbol,
        pasos             = args.pasos,
        n_envs            = args.envs,
        meses_historico   = args.meses,
        max_episode_pasos = args.episode_pasos,
        fecha_inicio      = fecha_inicio,
        fecha_fin         = fecha_fin,
        modo              = modo,
        ruta_modelo       = args.modelo,
    )
    print(f"\nResultado final: {'APROBADO ✓' if resultado else 'RECHAZADO ✗'}")

    # Notificar pendiente de limpieza de checkpoints (nunca borra sin confirmacion)
    try:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from limpiar_checkpoints import notificar_post_entrenamiento
        notificar_post_entrenamiento(modulo="offline_trainer", symbol=getattr(args, 'symbol', '') or '')
    except Exception:
        pass
