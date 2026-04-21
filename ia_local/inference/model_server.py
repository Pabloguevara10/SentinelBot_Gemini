# =============================================================================
# NOMBRE: model_server.py
# UBICACION: /ia_local/inference/
# OBJETIVO: Servidor FastAPI local de inferencia IA.
#           Expone endpoints REST para que main_orquestador.py consulte
#           la IA sin bloquear su ciclo principal.
#
# ARQUITECTURA:
#   - Carga el modelo ONNX (inferencia <3ms) al arrancar.
#   - Fallback a PyTorch (SB3) si ONNX no esta disponible.
#   - Un endpoint principal: POST /predecir
#   - Endpoints de estado: GET /estado, GET /metricas
#
# ENDPOINTS:
#   POST /predecir
#     Input:  { "obs": [float x OBS_SPACE_DIM], "deterministic": bool }
#     Output: { "accion": int, "confianza": float, "regimen": str,
#               "latencia_ms": float }
#
#   GET /estado
#     Output: { "modelo_cargado": bool, "tipo": "onnx"|"pytorch",
#               "version": str, "pasos_online": int }
#
#   GET /metricas
#     Output: { metricas del online trainer }
#
#   POST /experiencia
#     Input:  { experiencia del trade } → OnlineTrainer.enviar_experiencia
#
# USO:
#   python -m ia_local.inference.model_server
#   → escucha en http://127.0.0.1:8080
# =============================================================================

import os
import sys
import time
import json
import numpy as np
from datetime import datetime
from typing import Optional, List

# Vincular el proyecto
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT   = os.path.dirname(_THIS_DIR)
_PROJ_ROOT = os.path.dirname(_IA_ROOT)
for p in [_PROJ_ROOT, os.path.join(_PROJ_ROOT, "dep_herramientas")]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from contextlib import asynccontextmanager
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
    import uvicorn
    _TIENE_FASTAPI = True
except ImportError:
    _TIENE_FASTAPI = False
    print("[ModelServer] FastAPI no disponible. Instala: pip install fastapi uvicorn")

try:
    import onnxruntime as ort
    _TIENE_ONNX = True
except ImportError:
    _TIENE_ONNX = False

import torch

from ia_local.config import (
    OBS_SPACE_DIM, TOTAL_STATE_DIM, N_ACCIONES,
    IA_SERVER_HOST, IA_SERVER_PORT,
    ONNX_MODEL_PATH, TORCH_MODEL_PATH,
    SYMBOL, FEATURES_POR_TF,
    CONFIANZA_MINIMA_REGIMEN,
)
from ia_local.models.regime_classifier import RegimenClassifier

# =============================================================================
# SCHEMAS PYDANTIC
# =============================================================================

if _TIENE_FASTAPI:
    class PredecirRequest(BaseModel):
        obs:           List[float] = Field(..., description=f"Vector de observacion ({OBS_SPACE_DIM} dims)")
        deterministic: bool        = Field(True, description="True=greedy, False=exploracion")
        incluir_regimen: bool      = Field(True, description="Incluir deteccion de regimen")

    class PredecirResponse(BaseModel):
        accion:      int
        confianza:   float
        probs:       Optional[List[float]] = None
        regimen:     Optional[str]         = None
        regimen_conf: Optional[float]      = None
        latencia_ms: float
        modelo_tipo: str

    class ExperienciaRequest(BaseModel):
        obs:      List[float]
        accion:   int
        reward:   float
        next_obs: List[float]
        done:     bool
        razon:    str  = ""
        pnl_usd:  float = 0.0

    class EstadoResponse(BaseModel):
        modelo_cargado: bool
        tipo:           str
        version:        str
        pasos_online:   int
        timestamp:      str


# =============================================================================
# MOTOR DE INFERENCIA
# =============================================================================

class MotorInferencia:
    """
    Encapsula la carga y ejecucion del modelo de inferencia.
    Intenta cargar ONNX primero (mas rapido), con fallback a PyTorch.
    """

    def __init__(self):
        self.tipo          = "ninguno"
        self.sesion_onnx   = None
        self.agente_sb3    = None
        self.clasificador  = None
        self.version       = "sin_modelo"
        self._cargado      = False
        self._n_inferencias = 0
        self._latencias    = []

    def cargar(self) -> bool:
        """Intenta cargar ONNX → PyTorch. Retorna True si tuvo exito."""
        # 1. Intentar ONNX
        if _TIENE_ONNX and os.path.exists(ONNX_MODEL_PATH):
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.sesion_onnx = ort.InferenceSession(
                    ONNX_MODEL_PATH,
                    sess_options   = opts,
                    providers      = ["CPUExecutionProvider"],
                )
                self.tipo    = "onnx"
                self.version = self._leer_version()
                self._cargado = True
                print(f"[MotorInferencia] ONNX cargado: {ONNX_MODEL_PATH}")
                print(f"[MotorInferencia] Providers: {self.sesion_onnx.get_providers()}")
            except Exception as e:
                print(f"[MotorInferencia] ONNX fallo: {e}. Intentando PyTorch...")

        # 2. Fallback: PyTorch (SB3)
        if not self._cargado:
            ruta_zip = TORCH_MODEL_PATH.replace(".pt", ".zip")
            if os.path.exists(ruta_zip):
                try:
                    from stable_baselines3 import PPO
                    self.agente_sb3 = PPO.load(ruta_zip, device="cpu")
                    self.tipo     = "pytorch"
                    self.version  = self._leer_version()
                    self._cargado = True
                    print(f"[MotorInferencia] PyTorch cargado: {ruta_zip}")
                except Exception as e:
                    print(f"[MotorInferencia] PyTorch fallo: {e}")

        # 3. Cargar clasificador de regimen (opcional)
        self._cargar_clasificador()

        return self._cargado

    def _leer_version(self) -> str:
        ruta_meta = ONNX_MODEL_PATH.replace(".onnx", "_meta.json")
        if os.path.exists(ruta_meta):
            try:
                with open(ruta_meta) as f:
                    meta = json.load(f)
                return meta.get("timestamp", "desconocida")
            except Exception:
                pass
        return datetime.now().strftime("%Y%m%d")

    def _cargar_clasificador(self):
        """Carga el clasificador de regimen si existe checkpoint guardado."""
        ruta_clf = os.path.join(os.path.dirname(ONNX_MODEL_PATH),
                                "regime_classifier.pt")
        if os.path.exists(ruta_clf):
            try:
                self.clasificador = RegimenClassifier()
                self.clasificador.load_state_dict(
                    torch.load(ruta_clf, map_location="cpu", weights_only=True)
                )
                self.clasificador.eval()
                print(f"[MotorInferencia] Clasificador de regimen cargado.")
            except Exception as e:
                print(f"[MotorInferencia] Clasificador no cargado: {e}")

    def predecir(self, obs: np.ndarray,
                 deterministic: bool = True) -> dict:
        """
        Ejecuta la inferencia sobre un vector de observacion.

        Args:
            obs:          np.ndarray (OBS_SPACE_DIM,) o (1, OBS_SPACE_DIM)
            deterministic: True = accion con mayor probabilidad

        Returns:
            dict con: accion, confianza, probs (si onnx), latencia_ms
        """
        if not self._cargado:
            return {"accion": 0, "confianza": 0.0, "probs": None,
                    "latencia_ms": 0.0, "modelo_tipo": "ninguno"}

        t0 = time.perf_counter()
        obs_flat = obs.flatten().astype(np.float32)

        if self.tipo == "onnx" and self.sesion_onnx is not None:
            resultado = self._predecir_onnx(obs_flat, deterministic)
        elif self.tipo == "pytorch" and self.agente_sb3 is not None:
            resultado = self._predecir_pytorch(obs_flat, deterministic)
        else:
            resultado = {"accion": 0, "confianza": 0.0, "probs": None}

        latencia_ms = (time.perf_counter() - t0) * 1000
        resultado["latencia_ms"] = round(latencia_ms, 3)
        resultado["modelo_tipo"] = self.tipo

        self._n_inferencias += 1
        self._latencias.append(latencia_ms)
        if len(self._latencias) > 1000:
            self._latencias = self._latencias[-500:]

        return resultado

    def _detectar_modo_onnx(self) -> str:
        """
        Inspecciona el modelo ONNX cargado para determinar que tipo de export es:
          'full'    — politica completa: outputs ["action", "value", "log_prob"]
          'encoder' — solo encoder: outputs ["features"]
          'unknown' — no reconocido
        """
        if self.sesion_onnx is None:
            return "unknown"
        nombres = [o.name for o in self.sesion_onnx.get_outputs()]
        if "action" in nombres:
            return "full"
        if "features" in nombres:
            return "encoder"
        return "unknown"

    def _predecir_onnx(self, obs: np.ndarray, deterministic: bool) -> dict:
        """
        Inferencia via ONNX.

        Soporta dos tipos de export:
          FULL    (offline_trainer): policy completa → outputs ["action", "value", "log_prob"]
                  La accion viene directamente del modelo. Confianza = exp(log_prob).
          ENCODER (online_trainer):  solo el encoder  → outputs ["features"]
                  Requiere el actor head de PyTorch para obtener la accion.

        El tipo se detecta automaticamente inspeccionando el modelo en disco.
        """
        try:
            obs_batch = obs[np.newaxis, :].astype(np.float32)  # (1, OBS_SPACE_DIM)
            modo      = self._detectar_modo_onnx()

            # ------------------------------------------------------------------
            # MODO FULL: politica completa exportada por offline_trainer
            # ------------------------------------------------------------------
            if modo == "full":
                salidas    = self.sesion_onnx.run(
                    ["action", "log_prob"],
                    {"observation": obs_batch}
                )
                accion_arr, log_prob_arr = salidas
                accion_int = int(accion_arr.flatten()[0])
                # confianza = probabilidad de la accion seleccionada
                confianza  = float(np.clip(np.exp(log_prob_arr.flatten()[0]), 0.0, 1.0))

                # Si tenemos PyTorch disponible, calcular probs completas
                probs = None
                if self.agente_sb3 is not None:
                    try:
                        obs_t = torch.FloatTensor(obs_batch)
                        with torch.no_grad():
                            policy = self.agente_sb3.policy
                            policy.eval()
                            feats     = policy.extract_features(obs_t)
                            latent_pi = policy.mlp_extractor.forward_actor(feats)
                            dist      = policy._get_action_dist_from_latent(latent_pi)
                            probs_t   = torch.softmax(dist.distribution.logits, dim=-1)
                            probs     = probs_t[0].tolist()
                            if deterministic:
                                accion_int = int(torch.argmax(probs_t[0]).item())
                                confianza  = float(probs_t[0, accion_int].item())
                    except Exception:
                        pass  # usar la accion ONNX sin probs

                return {
                    "accion":    accion_int,
                    "confianza": round(confianza, 4),
                    "probs":     probs,
                }

            # ------------------------------------------------------------------
            # MODO ENCODER: solo el encoder, necesitamos actor head PyTorch
            # ------------------------------------------------------------------
            elif modo == "encoder":
                features = self.sesion_onnx.run(
                    ["features"],
                    {"observation": obs_batch}
                )[0]   # (1, TOTAL_STATE_DIM)

                if self.agente_sb3 is not None:
                    features_t = torch.FloatTensor(features)
                    with torch.no_grad():
                        policy    = self.agente_sb3.policy
                        policy.eval()
                        latent_pi = policy.mlp_extractor.forward_actor(features_t)
                        dist      = policy._get_action_dist_from_latent(latent_pi)
                        probs_t   = torch.softmax(dist.distribution.logits, dim=-1)
                        accion    = dist.mode() if deterministic else dist.sample()
                        accion_int = int(accion.item())
                        confianza  = float(probs_t[0, accion_int].item())
                    return {
                        "accion":    accion_int,
                        "confianza": round(confianza, 4),
                        "probs":     probs_t[0].tolist(),
                    }
                else:
                    accion = int(np.argmax(features[0, :N_ACCIONES]))
                    return {"accion": accion, "confianza": 0.5, "probs": None}

            # ------------------------------------------------------------------
            # MODO DESCONOCIDO: fallback a PyTorch
            # ------------------------------------------------------------------
            else:
                nombres = [o.name for o in self.sesion_onnx.get_outputs()]
                print(f"[MotorInferencia] ONNX outputs desconocidos: {nombres} — usando PyTorch")
                return self._predecir_pytorch(obs, deterministic)

        except Exception as e:
            print(f"[MotorInferencia] Error ONNX: {e}")
            if self.agente_sb3 is not None:
                return self._predecir_pytorch(obs, deterministic)
            return {"accion": 0, "confianza": 0.0, "probs": None}

    def _predecir_pytorch(self, obs: np.ndarray, deterministic: bool) -> dict:
        """Inferencia directa con modelo PyTorch (SB3)."""
        try:
            accion, _states = self.agente_sb3.predict(
                obs, deterministic=deterministic
            )
            # Obtener probabilidades
            obs_t = torch.FloatTensor(obs[np.newaxis, :])
            with torch.no_grad():
                policy = self.agente_sb3.policy
                policy.eval()
                features  = policy.extract_features(obs_t)
                latent_pi = policy.mlp_extractor.forward_actor(features)
                dist      = policy._get_action_dist_from_latent(latent_pi)
                probs     = torch.softmax(dist.distribution.logits, dim=-1)
                accion_int = int(accion) if not hasattr(accion, "item") else int(accion.item())
                confianza  = float(probs[0, accion_int].item())

            return {
                "accion":    accion_int,
                "confianza": round(confianza, 4),
                "probs":     probs[0].tolist(),
            }
        except Exception as e:
            print(f"[MotorInferencia] Error PyTorch: {e}")
            return {"accion": 0, "confianza": 0.0, "probs": None}

    def predecir_regimen(self, obs: np.ndarray) -> Optional[dict]:
        """Clasifica el regimen de mercado a partir del estado de mercado."""
        if self.clasificador is None:
            return None
        try:
            # Usar solo la parte de mercado del obs (primeros MARKET_STATE_DIM dims
            # tras pasar por el encoder — aqui usamos un proxy: las primeras 512 dims)
            market_part = obs[:512]
            estado_t = torch.FloatTensor(market_part).unsqueeze(0)
            idx, conf, nombre = self.clasificador.predecir(estado_t)
            return {"regimen": nombre, "confianza": round(conf, 4)}
        except Exception:
            return None

    def get_stats(self) -> dict:
        lats = self._latencias
        return {
            "n_inferencias":   self._n_inferencias,
            "latencia_media":  round(float(np.mean(lats)) if lats else 0.0, 3),
            "latencia_p95":    round(float(np.percentile(lats, 95)) if len(lats)>5 else 0.0, 3),
            "latencia_max":    round(float(np.max(lats)) if lats else 0.0, 3),
        }


# =============================================================================
# APLICACION FASTAPI
# =============================================================================

def crear_app(motor: MotorInferencia,
              online_trainer=None) -> "FastAPI":
    """
    Fabrica la aplicacion FastAPI con el motor y trainer inyectados.
    Permite tests unitarios sin levantar un servidor real.
    """
    if not _TIENE_FASTAPI:
        raise ImportError("fastapi no instalado. pip install fastapi uvicorn")

    # -----------------------------------------------------------------
    # Lifespan: patron moderno de FastAPI >= 0.93 (eventos startup/shutdown)
    # -----------------------------------------------------------------
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # --- STARTUP ---
        ok = motor.cargar()
        if ok:
            print(f"[ModelServer] Modelo cargado ({motor.tipo}) | "
                  f"Version: {motor.version}")
        else:
            ruta_zip = TORCH_MODEL_PATH.replace(".pt", ".zip")
            print(
                "\n[ModelServer] Sin modelo cargado — modo FALLBACK activo.\n"
                "  /predecir retornara siempre accion=0 (HOLD).\n"
                "  Para cargar un modelo real ejecuta primero el entrenador:\n"
                f"    python -m ia_local.training.offline_trainer\n"
                f"  El modelo se guardara en:\n"
                f"    {ruta_zip}\n"
                "  Luego reinicia este servidor.\n"
            )

        if online_trainer is not None:
            online_trainer.iniciar()
            print("[ModelServer] OnlineTrainer iniciado (aprendizaje continuo activo).")

        yield   # <-- el servidor sirve peticiones aqui

        # --- SHUTDOWN ---
        if online_trainer is not None:
            online_trainer.guardar_buffer()
            online_trainer.detener()
            print("[ModelServer] OnlineTrainer detenido — buffer guardado.")

    # -----------------------------------------------------------------
    app = FastAPI(
        title       = "IA Trading — Servidor de Inferencia Local",
        description = "Endpoint de inferencia neural para el bot de trading.",
        version     = "1.0.0",
        lifespan    = lifespan,      # <-- nuevo patron, sin deprecation
    )
    app.state.motor          = motor
    app.state.online_trainer = online_trainer
    app.state.pasos_online   = 0

    # -----------------------------------------------------------------
    @app.get("/estado")
    async def estado():
        return {
            "modelo_cargado": motor._cargado,
            "tipo":           motor.tipo,
            "version":        motor.version,
            "pasos_online":   online_trainer._pasos_online if online_trainer else 0,
            "timestamp":      datetime.now().isoformat(),
            "obs_space_dim":  OBS_SPACE_DIM,
            "n_acciones":     N_ACCIONES,
        }

    # -----------------------------------------------------------------
    @app.get("/metricas")
    async def metricas():
        inf_stats   = motor.get_stats()
        train_stats = online_trainer.get_stats() if online_trainer else {}
        return {**inf_stats, **train_stats}

    # -----------------------------------------------------------------
    @app.post("/predecir")
    async def predecir(req: PredecirRequest):
        if len(req.obs) != OBS_SPACE_DIM:
            raise HTTPException(
                status_code=422,
                detail=f"obs debe tener {OBS_SPACE_DIM} dims, recibido: {len(req.obs)}"
            )

        obs = np.array(req.obs, dtype=np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

        resultado = motor.predecir(obs, deterministic=req.deterministic)

        # Deteccion de regimen (opcional)
        regimen_info = None
        if req.incluir_regimen:
            regimen_info = motor.predecir_regimen(obs)

        return {
            "accion":       resultado["accion"],
            "confianza":    resultado["confianza"],
            "probs":        resultado.get("probs"),
            "regimen":      regimen_info["regimen"] if regimen_info else None,
            "regimen_conf": regimen_info["confianza"] if regimen_info else None,
            "latencia_ms":  resultado["latencia_ms"],
            "modelo_tipo":  resultado["modelo_tipo"],
        }

    # -----------------------------------------------------------------
    @app.post("/experiencia")
    async def recibir_experiencia(req: ExperienciaRequest,
                                   background_tasks: BackgroundTasks):
        """Recibe una experiencia del bot y la encola en el OnlineTrainer."""
        if online_trainer is None:
            return {"ok": False, "msg": "OnlineTrainer no activo"}

        if len(req.obs) != OBS_SPACE_DIM or len(req.next_obs) != OBS_SPACE_DIM:
            raise HTTPException(
                status_code=422,
                detail=f"obs y next_obs deben tener {OBS_SPACE_DIM} dims"
            )

        # Encolar en background para no bloquear la respuesta
        def _encolar():
            online_trainer.enviar_experiencia_directa(
                obs      = np.array(req.obs,      dtype=np.float32),
                accion   = req.accion,
                reward   = req.reward,
                next_obs = np.array(req.next_obs, dtype=np.float32),
                done     = req.done,
                razon    = req.razon,
                pnl_usd  = req.pnl_usd,
            )

        background_tasks.add_task(_encolar)
        return {"ok": True, "buffer_size": len(online_trainer.buffer)}

    # -----------------------------------------------------------------
    @app.post("/guardar_buffer")
    async def guardar_buffer():
        """Persiste el PER buffer a disco."""
        if online_trainer is None:
            return {"ok": False}
        online_trainer.guardar_buffer()
        return {"ok": True, "size": len(online_trainer.buffer)}

    return app


# =============================================================================
# CLIENTE HTTP (para main_orquestador.py)
# =============================================================================

class IAClient:
    """
    Cliente HTTP ligero para que main_orquestador.py consulte el servidor IA.
    Evita importar FastAPI/PyTorch en el proceso del bot.

    Uso:
        cliente = IAClient()
        resultado = cliente.predecir(obs_vector)
        accion = resultado["accion"]
    """

    def __init__(self, url: str = None, timeout: float = 0.5):
        from ia_local.config import IA_SERVER_URL
        self.url     = url or IA_SERVER_URL
        self.timeout = timeout
        self._activo = False
        self._intentar_conectar()

    def _intentar_conectar(self):
        try:
            import urllib.request
            urllib.request.urlopen(f"{self.url}/estado", timeout=1)
            self._activo = True
            print(f"[IAClient] Conectado a {self.url}")
        except Exception:
            self._activo = False
            print(f"[IAClient] Servidor IA no disponible en {self.url}. "
                  "El bot operara en modo reglas clasicas.")

    def predecir(self, obs: np.ndarray,
                 deterministic: bool = True) -> Optional[dict]:
        """
        Consulta al servidor IA. Retorna None si el servidor no esta disponible.
        El orquestador debe manejar None como "usar reglas clasicas".

        Returns:
            dict: {"accion": int, "confianza": float, "regimen": str, ...}
            None: si el servidor no responde en timeout
        """
        if not self._activo:
            return None
        try:
            import urllib.request
            import urllib.error
            payload = json.dumps({
                "obs":           obs.tolist(),
                "deterministic": deterministic,
                "incluir_regimen": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.url}/predecir",
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except Exception:
            # Timeout o error: el bot sigue con reglas clasicas
            self._activo = False
            return None

    def enviar_experiencia(self, obs: np.ndarray, accion: int,
                           reward: float, next_obs: np.ndarray,
                           done: bool, razon: str = "",
                           pnl_usd: float = 0.0) -> bool:
        """Envia una experiencia al servidor para aprendizaje online."""
        if not self._activo:
            return False
        try:
            import urllib.request
            payload = json.dumps({
                "obs":      obs.tolist(),
                "accion":   accion,
                "reward":   reward,
                "next_obs": next_obs.tolist(),
                "done":     done,
                "razon":    razon,
                "pnl_usd":  pnl_usd,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.url}/experiencia",
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read()).get("ok", False)
        except Exception:
            return False

    def get_estado(self) -> Optional[dict]:
        try:
            import urllib.request
            with urllib.request.urlopen(f"{self.url}/estado", timeout=1) as resp:
                data = json.loads(resp.read())
                self._activo = True
                return data
        except Exception:
            self._activo = False
            return None

    @property
    def disponible(self) -> bool:
        return self._activo


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Lanza el servidor de inferencia. Llamado con: python -m ia_local.inference.model_server"""
    import argparse as _ap
    parser = _ap.ArgumentParser(description="Servidor de inferencia IA")
    parser.add_argument("--symbol", default=None,
                        help="Simbolo a usar (ej: XRPUSDT). Sobreescribe simbolo_activo.json.")
    args, _ = parser.parse_known_args()

    # Aplicar simbolo si se paso por CLI (antes de que config calcule rutas)
    if args.symbol:
        try:
            from dep_herramientas.gestor_simbolos import GestorSimbolos
            GestorSimbolos().activar(args.symbol)
            # Recargar config para que use el nuevo simbolo
            import importlib
            import ia_local.config as _cfg
            importlib.reload(_cfg)
            from ia_local.config import (
                OBS_SPACE_DIM as OBS_SPACE_DIM_,
                ONNX_MODEL_PATH as ONNX_MODEL_PATH_,
                TORCH_MODEL_PATH as TORCH_MODEL_PATH_,
                SYMBOL as SYMBOL_,
            )
            # Reasignar en modulo actual (afecta a esta funcion)
            globals().update({
                "OBS_SPACE_DIM": OBS_SPACE_DIM_,
                "ONNX_MODEL_PATH": ONNX_MODEL_PATH_,
                "TORCH_MODEL_PATH": TORCH_MODEL_PATH_,
                "SYMBOL": SYMBOL_,
            })
        except Exception as e:
            print(f"WARN: No se pudo aplicar --symbol {args.symbol}: {e}")

    if not _TIENE_FASTAPI:
        print("ERROR: fastapi/uvicorn no instalados.")
        print("Ejecuta: pip install fastapi uvicorn")
        sys.exit(1)

    print("=" * 60)
    print("IA Trading — Servidor de Inferencia")
    print(f"  Simbolo activo: {SYMBOL}")
    print(f"  Host: {IA_SERVER_HOST}:{IA_SERVER_PORT}")
    print(f"  OBS_SPACE_DIM: {OBS_SPACE_DIM}")
    print(f"  ONNX: {ONNX_MODEL_PATH}")
    print("=" * 60)

    # Construir motor e iniciar trainer online
    motor = MotorInferencia()

    # OnlineTrainer: se instancia solo si hay un modelo base cargado
    online_trainer = None
    ruta_zip = TORCH_MODEL_PATH.replace(".pt", ".zip")
    if os.path.exists(ruta_zip):
        from stable_baselines3 import PPO
        agente_base = PPO.load(ruta_zip, device="cpu")
        from ia_local.training.online_trainer import OnlineTrainer
        online_trainer = OnlineTrainer(agente_base, verbose=True)

        # Intentar cargar buffer previo
        online_trainer.cargar_buffer()

    app = crear_app(motor, online_trainer)

    uvicorn.run(
        app,
        host     = IA_SERVER_HOST,
        port     = IA_SERVER_PORT,
        log_level = "warning",   # Silenciar logs de acceso en produccion
    )


if __name__ == "__main__":
    main()
