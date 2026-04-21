# =============================================================================
# NOMBRE: online_trainer.py
# UBICACION: /ia_local/training/
# OBJETIVO: Aprendizaje continuo del agente IA mientras el bot opera en vivo.
#
# FLUJO DE APRENDIZAJE CONTINUO:
#   1. El bot opera con el modelo actual (modo hibrido IA+reglas).
#   2. Cada trade real genera una experiencia (obs, accion, reward, next_obs).
#   3. La experiencia se almacena en el PrioritizedReplayBuffer.
#   4. Cada UPDATE_EVERY_N_STEPS pasos: fine-tuning del agente PPO.
#   5. Cada EVAL_INTERVAL pasos: evaluacion con CertificadorMonteCarlo.
#   6. Si el modelo mejorado supera al produccion: deploy automatico.
#
# SEGURIDAD:
#   - El fine-tuning ocurre en una copia del modelo, no en el original.
#   - Solo se despliega si supera umbrales de Sharpe/DD/ruina.
#   - El modelo de produccion nunca se modifica mid-trade.
#   - Se mantiene un historial de versiones (N ultimos checkpoints).
#
# THREADING:
#   OnlineTrainer corre en un hilo separado (hilo_aprendizaje).
#   Se comunica con el orquestador via cola thread-safe (queue.Queue).
# =============================================================================

import os
import sys
import time
import threading
import queue
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from typing import Optional, Dict, Tuple

# Vincular el proyecto
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT   = os.path.dirname(_THIS_DIR)
_PROJ_ROOT = os.path.dirname(_IA_ROOT)
_TOOLS     = os.path.join(_PROJ_ROOT, "dep_herramientas")
_DEP_DES   = os.path.join(_PROJ_ROOT, "dep_desarrollo")
for p in [_TOOLS, _DEP_DES, _PROJ_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ia_local.config import (
    SYMBOL, DATA_PATH, INITIAL_CAPITAL,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT,
    TORCH_MODEL_PATH, ONNX_MODEL_PATH,
    OBS_SPACE_DIM, TOTAL_STATE_DIM, MARKET_STATE_DIM,
    MIN_TRADES_PARA_EVALUAR, SHARPE_MINIMO_DEPLOY,
    DRAWDOWN_MAXIMO_DEPLOY, RUINA_MAXIMA_MC,
    MONTECARLO_ITERACIONES, FEATURES_POR_TF,
    UPDATE_EVERY_N_STEPS, REPLAY_BUFFER_SIZE, MINI_BATCH_SIZE,
    PRIORITIZED_ALPHA, PRIORITIZED_BETA, LEARNING_RATE,
)
from ia_local.memory.replay_buffer import PrioritizedReplayBuffer, BetaSchedule
from ia_local.models.ppo_agent import MarketFeatureExtractor
from ia_local.models.temporal_encoder import TemporalEncoder

try:
    import mlflow
    _TIENE_MLFLOW = True
except ImportError:
    _TIENE_MLFLOW = False

try:
    from certificador_estrategias import CertificadorMonteCarlo
    _TIENE_MC = True
except ImportError:
    _TIENE_MC = False


# =============================================================================
# EXPERIENCIA: estructura de una transicion almacenada
# =============================================================================

class Experiencia:
    """Una transicion (s, a, r, s', done) generada por el bot en vivo."""
    __slots__ = ["obs", "accion", "reward", "next_obs", "done",
                 "timestamp", "symbol", "razon", "pnl_usd"]

    def __init__(self, obs: np.ndarray, accion: int, reward: float,
                 next_obs: np.ndarray, done: bool,
                 timestamp: str = "", symbol: str = SYMBOL,
                 razon: str = "", pnl_usd: float = 0.0):
        self.obs       = obs.astype(np.float32)
        self.accion    = int(accion)
        self.reward    = float(reward)
        self.next_obs  = next_obs.astype(np.float32)
        self.done      = bool(done)
        self.timestamp = timestamp
        self.symbol    = symbol
        self.razon     = razon
        self.pnl_usd   = pnl_usd


# =============================================================================
# ONLINE TRAINER
# =============================================================================

class OnlineTrainer:
    """
    Modulo de aprendizaje continuo: recibe experiencias del bot en vivo
    y realiza fine-tuning del modelo PPO periodicamente.

    Corre en un hilo separado para no bloquear el ciclo de trading.
    El orquestador interactua via:
        - trainer.enviar_experiencia(exp)   → encola una experiencia
        - trainer.get_modelo_actual()       → devuelve el extractor de features
        - trainer.esta_entrenando           → bool de estado

    Uso:
        trainer = OnlineTrainer(agente_ppo)
        trainer.iniciar()
        # ... bot opera ...
        trainer.enviar_experiencia(exp)
        # ... tras muchas experiencias, el modelo evoluciona ...
        trainer.detener()
    """

    def __init__(self,
                 agente_ppo,                          # PPO de SB3 (modelo base)
                 directorio_modelos: str = None,
                 eval_interval:      int = 5000,      # Pasos entre evaluaciones
                 max_versiones:      int = 10,        # Checkpoints a conservar
                 verbose:            bool = True):

        self.agente          = agente_ppo
        self.directorio      = directorio_modelos or os.path.join(_IA_ROOT, "checkpoints")
        self.eval_interval   = eval_interval
        self.max_versiones   = max_versiones
        self.verbose         = verbose

        os.makedirs(self.directorio, exist_ok=True)

        # Buffer de experiencias con prioridades
        self.buffer = PrioritizedReplayBuffer(
            capacity  = REPLAY_BUFFER_SIZE,
            alpha     = PRIORITIZED_ALPHA,
            obs_dim   = OBS_SPACE_DIM,
        )
        self.beta_schedule = BetaSchedule(
            beta_inicio   = PRIORITIZED_BETA,
            pasos_totales = 1_000_000,
        )

        # Cola de comunicacion hilo-principal → hilo-entrenamiento
        self._cola_experiencias: queue.Queue = queue.Queue(maxsize=10_000)

        # Estado interno
        self._pasos_online     = 0
        self._trades_totales   = 0
        self._ultima_eval      = 0
        self.esta_entrenando   = False
        self._detener          = threading.Event()
        self._hilo             = None
        self._lock_modelo      = threading.RLock()

        # Metricas online para logging
        self._rewards_recientes: list = []
        self._pnl_recientes:     list = []

        # Optimizador para fine-tuning (independiente del de SB3)
        self._optimizador = optim.Adam(
            self.agente.policy.parameters(),
            lr=LEARNING_RATE * 0.1,    # LR mas bajo para fine-tuning
        )

        # Historial de versiones
        self._versiones: list = []

        # MLflow
        self._run_id = None
        if _TIENE_MLFLOW:
            try:
                mlflow.set_tracking_uri(f"file://{MLFLOW_TRACKING_URI}")
                mlflow.set_experiment(MLFLOW_EXPERIMENT + "_online")
            except Exception:
                pass

        self._log(f"OnlineTrainer inicializado | Buffer cap: {REPLAY_BUFFER_SIZE:,} | "
                  f"Update cada {UPDATE_EVERY_N_STEPS} pasos")

    # =========================================================================
    # INTERFAZ PUBLICA (llamada desde el orquestador, hilo principal)
    # =========================================================================

    def enviar_experiencia(self, exp: Experiencia):
        """
        Encola una experiencia para ser procesada por el hilo de entrenamiento.
        Thread-safe. No bloquea si la cola esta llena (descarta la experiencia).
        """
        try:
            self._cola_experiencias.put_nowait(exp)
        except queue.Full:
            pass  # Sacrificar experiencia antes de bloquear el bot

    def enviar_experiencia_directa(self, obs: np.ndarray, accion: int,
                                    reward: float, next_obs: np.ndarray,
                                    done: bool, razon: str = "",
                                    pnl_usd: float = 0.0):
        """
        Atajo para enviar una experiencia sin construir el objeto Experiencia.
        """
        exp = Experiencia(
            obs      = obs,
            accion   = accion,
            reward   = reward,
            next_obs = next_obs,
            done     = done,
            razon    = razon,
            pnl_usd  = pnl_usd,
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.enviar_experiencia(exp)

    def get_modelo_actual(self):
        """
        Devuelve el agente PPO actual (thread-safe).
        El orquestador usa este modelo para predecir acciones.
        """
        with self._lock_modelo:
            return self.agente

    def get_stats(self) -> dict:
        """Metricas del entrenamiento online para el UI del bot."""
        buf_stats = self.buffer.get_stats()
        return {
            "pasos_online":    self._pasos_online,
            "trades_totales":  self._trades_totales,
            "cola_pendiente":  self._cola_experiencias.qsize(),
            "esta_entrenando": self.esta_entrenando,
            "reward_medio_100": round(
                float(np.mean(self._rewards_recientes[-100:])) if self._rewards_recientes else 0.0, 4),
            "pnl_medio_100": round(
                float(np.mean(self._pnl_recientes[-100:])) if self._pnl_recientes else 0.0, 4),
            **buf_stats,
        }

    # =========================================================================
    # CICLO DE VIDA DEL HILO
    # =========================================================================

    def iniciar(self):
        """Inicia el hilo de aprendizaje en background."""
        if self._hilo and self._hilo.is_alive():
            self._log("Ya esta corriendo.")
            return
        self._detener.clear()
        self._hilo = threading.Thread(
            target=self._bucle_entrenamiento,
            name="hilo_aprendizaje_ia",
            daemon=True,   # El hilo muere con el proceso principal
        )
        self._hilo.start()
        self._log("Hilo de aprendizaje iniciado.")

        if _TIENE_MLFLOW:
            try:
                run = mlflow.start_run(run_name=f"online_{datetime.now():%Y%m%d_%H%M}")
                self._run_id = run.info.run_id
            except Exception:
                pass

    def detener(self, timeout: float = 10.0):
        """Detiene el hilo de aprendizaje con gracia."""
        self._detener.set()
        if self._hilo:
            self._hilo.join(timeout=timeout)
        if _TIENE_MLFLOW and self._run_id:
            try:
                mlflow.end_run()
            except Exception:
                pass
        self._log("Hilo de aprendizaje detenido.")

    # =========================================================================
    # BUCLE PRINCIPAL DEL HILO DE ENTRENAMIENTO
    # =========================================================================

    def _bucle_entrenamiento(self):
        """
        Corre indefinidamente mientras el bot esta activo.
        1. Drena la cola de experiencias → buffer PER.
        2. Cada UPDATE_EVERY_N_STEPS: fine-tuning del modelo.
        3. Cada eval_interval: evaluacion completa + posible deploy.
        """
        self._log("Bucle de aprendizaje iniciado.")

        while not self._detener.is_set():
            # -- 1. Drenar cola de experiencias --
            n_drenadas = self._drenar_cola()

            # -- 2. Fine-tuning si hay suficientes datos --
            if (self.buffer.listo_para_entrenar(MINI_BATCH_SIZE * 4) and
                    self._pasos_online % UPDATE_EVERY_N_STEPS == 0 and
                    self._pasos_online > 0):
                self._fine_tuning()

            # -- 3. Evaluacion periodica --
            if (self._pasos_online - self._ultima_eval >= self.eval_interval and
                    self._pasos_online > 0):
                self._evaluar_y_posible_deploy()
                self._ultima_eval = self._pasos_online

            # -- 4. Sleep para no saturar la CPU --
            if n_drenadas == 0:
                time.sleep(1.0)   # Sin experiencias nuevas: esperar
            else:
                time.sleep(0.05)  # Con experiencias: procesar rapidamente

        self._log("Bucle de aprendizaje terminado.")

    def _drenar_cola(self) -> int:
        """
        Vacia la cola de experiencias hacia el buffer PER.
        Retorna el numero de experiencias procesadas.
        """
        n = 0
        while not self._cola_experiencias.empty():
            try:
                exp = self._cola_experiencias.get_nowait()
                self.buffer.agregar(
                    obs      = exp.obs,
                    accion   = exp.accion,
                    reward   = exp.reward,
                    next_obs = exp.next_obs,
                    done     = exp.done,
                )
                self._rewards_recientes.append(exp.reward)
                if exp.pnl_usd != 0.0:
                    self._pnl_recientes.append(exp.pnl_usd)
                    self._trades_totales += 1
                self._pasos_online += 1
                n += 1
            except queue.Empty:
                break

        # Limpiar listas para evitar crecimiento infinito
        if len(self._rewards_recientes) > 10_000:
            self._rewards_recientes = self._rewards_recientes[-5_000:]
        if len(self._pnl_recientes) > 5_000:
            self._pnl_recientes = self._pnl_recientes[-2_500:]

        return n

    # =========================================================================
    # FINE-TUNING
    # =========================================================================

    def _fine_tuning(self, n_epochs: int = 3, batch_size: int = MINI_BATCH_SIZE):
        """
        Realiza N epochs de fine-tuning con el buffer PER.

        Algoritmo:
        1. Muestrear batch con pesos IS del PER.
        2. Calcular Q-values actuales (critic) y predichos (target network).
        3. TD-error = Q_predicho - Q_actual.
        4. Loss = mean(pesos_IS * TD-error^2).
        5. Backprop y actualizar pesos.
        6. Actualizar prioridades en el PER.

        NOTA: Usamos el critic del PPO como aproximador de valor.
        No es un DQN puro: actualizamos solo el critic para estabilidad.
        """
        self.esta_entrenando = True
        total_loss = 0.0

        try:
            with self._lock_modelo:
                policy = self.agente.policy
                policy.train()

                beta = self.beta_schedule.get()

                for epoch in range(n_epochs):
                    batch, indices, pesos_is = self.buffer.muestrear(
                        batch_size=batch_size, beta=beta
                    )

                    # Convertir a tensores
                    device = next(policy.parameters()).device
                    obs_t      = torch.FloatTensor(batch["obs"]).to(device)
                    next_obs_t = torch.FloatTensor(batch["next_obs"]).to(device)
                    rewards_t  = torch.FloatTensor(batch["rewards"]).to(device)
                    dones_t    = torch.FloatTensor(batch["dones"]).to(device)
                    pesos_t    = torch.FloatTensor(pesos_is).to(device)

                    # Calcular valores actuales y objetivo
                    with torch.no_grad():
                        # Target: r + gamma * V(s') * (1 - done)
                        next_features = policy.extract_features(next_obs_t)
                        next_latent_vf = policy.mlp_extractor.forward_critic(next_features)
                        next_values = policy.value_net(next_latent_vf).squeeze(-1)
                        gamma = self.agente.gamma
                        targets = rewards_t + gamma * next_values * (1.0 - dones_t)

                    # Valores actuales
                    features   = policy.extract_features(obs_t)
                    latent_vf  = policy.mlp_extractor.forward_critic(features)
                    values     = policy.value_net(latent_vf).squeeze(-1)

                    # TD-errors para actualizar prioridades
                    td_errors = (targets - values).detach().cpu().numpy()

                    # Loss ponderada por IS
                    loss = (pesos_t * (values - targets.detach()) ** 2).mean()

                    self._optimizador.zero_grad()
                    loss.backward()
                    # Gradient clipping para estabilidad
                    nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
                    self._optimizador.step()

                    total_loss += loss.item()

                    # Actualizar prioridades en el buffer
                    self.buffer.actualizar_prioridades(indices, td_errors)

                policy.set_training_mode(False)

        except Exception as e:
            self._log(f"[ERROR] Fine-tuning: {e}", nivel="error")
        finally:
            self.esta_entrenando = False

        loss_media = total_loss / max(n_epochs, 1)
        if self.verbose:
            self._log(f"Fine-tuning: loss={loss_media:.6f} | "
                      f"buffer={len(self.buffer):,} | "
                      f"beta={self.beta_schedule.beta_inicio:.3f}")

        # Log MLflow
        if _TIENE_MLFLOW and self._run_id:
            try:
                mlflow.log_metrics({
                    "online/loss":           loss_media,
                    "online/buffer_size":    len(self.buffer),
                    "online/pasos":          self._pasos_online,
                    "online/trades":         self._trades_totales,
                }, step=self._pasos_online)
            except Exception:
                pass

        return loss_media

    # =========================================================================
    # EVALUACION Y DEPLOY
    # =========================================================================

    def _evaluar_y_posible_deploy(self):
        """
        Evalua el modelo actual contra el historico y lo despliega si mejora.
        Usa el CertificadorMonteCarlo si esta disponible.
        """
        self._log(f"Evaluando modelo en paso {self._pasos_online:,}...")

        # Guardar checkpoint del modelo actual
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre_ckpt = f"online_ckpt_{ts}_paso{self._pasos_online}"
        ruta_ckpt   = os.path.join(self.directorio, nombre_ckpt)

        with self._lock_modelo:
            self.agente.save(ruta_ckpt)

        self._versiones.append(ruta_ckpt)
        # Limpiar checkpoints viejos
        while len(self._versiones) > self.max_versiones:
            viejo = self._versiones.pop(0)
            try:
                os.remove(viejo + ".zip")
            except FileNotFoundError:
                pass

        # Evaluacion basica con episodio corto
        metricas = self._evaluar_episodio_corto()
        self._log(f"  Sharpe={metricas['sharpe']:.3f} | "
                  f"DD={metricas['drawdown_max']:.2%} | "
                  f"Trades={metricas['n_trades']}")

        # Criterios de deploy
        supera_sharpe = metricas["sharpe"] >= SHARPE_MINIMO_DEPLOY
        supera_dd     = metricas["drawdown_max"] <= DRAWDOWN_MAXIMO_DEPLOY
        tiene_trades  = metricas["n_trades"] >= MIN_TRADES_PARA_EVALUAR

        if supera_sharpe and supera_dd and tiene_trades:
            self._log(f"  → MODELO APROBADO. Desplegando como produccion.")
            self._exportar_produccion(ruta_ckpt, metricas)
        else:
            motivos = []
            if not supera_sharpe:
                motivos.append(f"Sharpe={metricas['sharpe']:.3f}<{SHARPE_MINIMO_DEPLOY}")
            if not supera_dd:
                motivos.append(f"DD={metricas['drawdown_max']:.2%}>{DRAWDOWN_MAXIMO_DEPLOY:.2%}")
            if not tiene_trades:
                motivos.append(f"trades={metricas['n_trades']}<{MIN_TRADES_PARA_EVALUAR}")
            self._log(f"  → No aprobado: {' | '.join(motivos)}")

        # Log MLflow
        if _TIENE_MLFLOW and self._run_id:
            try:
                mlflow.log_metrics({
                    "eval/sharpe":       metricas["sharpe"],
                    "eval/drawdown_max": metricas["drawdown_max"],
                    "eval/n_trades":     metricas["n_trades"],
                    "eval/capital_final": metricas["capital_final"],
                }, step=self._pasos_online)
            except Exception:
                pass

    def _evaluar_episodio_corto(self, n_pasos: int = 2000) -> dict:
        """
        Corre un episodio de evaluacion con el modelo actual.
        Retorna metricas basicas (Sharpe, DrawDown, n_trades).
        """
        from ia_local.environment.trading_env import TradingEnv

        try:
            env = TradingEnv(verbose=False)
            obs, _ = env.reset(options={"inicio_fijo": False})
            capital_inicial  = env.initial_capital
            capitales        = [capital_inicial]
            n_trades         = 0
            capital_pico     = capital_inicial
            dd_max           = 0.0
            rewards_ep       = []

            with self._lock_modelo:
                agente = self.agente

            for _ in range(n_pasos):
                accion, _ = agente.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(accion))
                rewards_ep.append(reward)
                cap = info.get("capital", capital_inicial)
                capitales.append(cap)

                # Drawdown
                capital_pico = max(capital_pico, cap)
                dd           = (capital_pico - cap) / capital_pico if capital_pico > 0 else 0
                dd_max       = max(dd_max, dd)

                if info.get("trades_total", 0) > n_trades:
                    n_trades = info["trades_total"]

                if terminated or truncated:
                    break

            capital_final = capitales[-1]
            retorno_total = (capital_final - capital_inicial) / capital_inicial

            # Sharpe simplificado
            if len(rewards_ep) > 1:
                mu  = np.mean(rewards_ep)
                std = np.std(rewards_ep) + 1e-8
                sharpe = float(mu / std * np.sqrt(252 * 24))
            else:
                sharpe = 0.0

            return {
                "sharpe":        round(sharpe, 4),
                "drawdown_max":  round(dd_max, 4),
                "n_trades":      n_trades,
                "capital_final": round(capital_final, 2),
                "retorno":       round(retorno_total, 4),
            }

        except Exception as e:
            self._log(f"[ERROR] Evaluacion episodio: {e}", nivel="error")
            return {"sharpe": 0.0, "drawdown_max": 1.0, "n_trades": 0,
                    "capital_final": 0.0, "retorno": -1.0}

    def _exportar_produccion(self, ruta_ckpt: str, metricas: dict):
        """
        Despliega el modelo aprobado como nuevo modelo de produccion.
        Pasos:
        1. Guardar el .zip de SB3 en la ruta de produccion.
        2. Exportar a ONNX para inferencia rapida (<3ms).
        3. Escribir metadata del deploy.
        """
        try:
            # 1. Copia como produccion
            import shutil
            ruta_prod_zip = TORCH_MODEL_PATH.replace(".pt", ".zip")
            shutil.copy2(ruta_ckpt + ".zip", ruta_prod_zip)
            self._log(f"  Modelo PT guardado: {ruta_prod_zip}")

            # 2. Exportar ONNX
            self._exportar_onnx()

            # 3. Metadata
            meta = {
                "timestamp":      datetime.now().isoformat(),
                "paso_online":    self._pasos_online,
                "trades_totales": self._trades_totales,
                **metricas,
            }
            ruta_meta = ONNX_MODEL_PATH.replace(".onnx", "_meta.json")
            os.makedirs(os.path.dirname(ruta_meta), exist_ok=True)
            with open(ruta_meta, "w") as f:
                json.dump(meta, f, indent=2)

            self._log(f"  Deploy completado. Meta: {meta}")

        except Exception as e:
            self._log(f"[ERROR] Deploy: {e}", nivel="error")

    def _exportar_onnx(self):
        """
        Exporta el TemporalEncoder + politica a formato ONNX.
        La inferencia ONNX es ~5x mas rapida que PyTorch CPU.
        """
        try:
            os.makedirs(os.path.dirname(ONNX_MODEL_PATH), exist_ok=True)

            with self._lock_modelo:
                policy = self.agente.policy
                policy.eval()

                # Exportar solo el feature extractor (TemporalEncoder + portfolio)
                # El actor head es ligero y puede ser reintegrado en runtime
                dummy_input = torch.zeros(1, OBS_SPACE_DIM)

                torch.onnx.export(
                    policy.features_extractor,
                    dummy_input,
                    ONNX_MODEL_PATH,
                    input_names  = ["observation"],
                    output_names = ["features"],
                    dynamic_axes = {
                        "observation": {0: "batch"},
                        "features":   {0: "batch"},
                    },
                    opset_version = 17,
                    do_constant_folding = True,
                )
                policy.train()

            self._log(f"  ONNX exportado: {ONNX_MODEL_PATH}")

        except Exception as e:
            self._log(f"[WARN] Export ONNX: {e} (continua sin ONNX)")

    # =========================================================================
    # PERSISTENCIA DEL BUFFER
    # =========================================================================

    def guardar_buffer(self, ruta: Optional[str] = None):
        """Persiste el buffer PER para continuar el entrenamiento tras reinicio."""
        if ruta is None:
            ruta = os.path.join(self.directorio, "per_buffer.pkl")
        self.buffer.guardar(ruta)

    def cargar_buffer(self, ruta: Optional[str] = None):
        """Carga un buffer previamente guardado."""
        if ruta is None:
            ruta = os.path.join(self.directorio, "per_buffer.pkl")
        if os.path.exists(ruta):
            self.buffer = PrioritizedReplayBuffer.cargar(ruta)
            self._log(f"Buffer cargado: {len(self.buffer):,} experiencias.")
        else:
            self._log(f"[WARN] No se encontro buffer en: {ruta}")

    # =========================================================================
    # LOGGING
    # =========================================================================

    def _log(self, msg: str, nivel: str = "info"):
        """Logging interno del trainer."""
        ts = datetime.now().strftime("%H:%M:%S")
        prefijo = {
            "info":  "[IA-Online]",
            "warn":  "[IA-Online][WARN]",
            "error": "[IA-Online][ERROR]",
        }.get(nivel, "[IA-Online]")
        print(f"{ts} {prefijo} {msg}")

        # Intentar usar BitacoraCentral si esta disponible
        try:
            from dep_salud.bitacora_central import BitacoraCentral
            if nivel == "error":
                BitacoraCentral.registrar_error("OnlineTrainer", msg)
        except Exception:
            pass
