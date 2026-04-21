# =============================================================================
# NOMBRE: recomendador_gestion.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Fase 4 — Recomendador de gestion de posicion en tiempo real.
#           Carga modelo_gestion.zip (SB3 PPO entrenado en Fase 3) y genera
#           recomendaciones de accion a partir del estado actual de la posicion.
#
# ARQUITECTURA:
#   - NO usa IAClient ni el model_server HTTP (inferencia directa en proceso ~1ms)
#   - Completamente opcional: si no existe modelo_gestion.zip retorna HOLD
#   - Thread-safe: Lock para el acceso al modelo SB3 / torch
#   - Normalizacion via VecNormalize stats guardadas en _vecnorm.pkl (Fase 3)
#
# UMBRALES DE CONFIANZA (por accion):
#   HOLD           → cualquier confianza (nunca actua por si mismo)
#   BE_CONSERVADOR → >= 0.60
#   BE_AGRESIVO    → >= 0.65
#   TRAILING       → >= 0.60
#   REDUCIR        → >= 0.75 (mas conservador: cierra parcialmente la posicion)
#
# CICLO DE VIDA:
#   1. Acumular sesiones (monitor_pasivo.py, T7, dias/semanas)
#   2. Etiquetar (etiquetador_retrospectivo.py)
#   3. Entrenar (entrenador_gestion.py — genera modelo_gestion.zip + _vecnorm.pkl)
#   4. Cargar aqui automaticamente — bot ya usa recomendaciones en el proximo reinicio
#
# USO:
#   from dep_gestion_posicion.recomendador_gestion import RecomendadorGestion
#   rec = RecomendadorGestion()
#   if rec.disponible:
#       r = rec.recomendar(snapshot_dict)
#       # r = {"accion": 3, "accion_nombre": "TRAILING",
#       #       "confianza": 0.72, "actuar": True}
#       if r["actuar"]:
#           ... aplicar accion r["accion_nombre"] ...
#
# FORMATO DEL SNAPSHOT (dict con columnas de gestion_snapshots):
#   pnl_pct, pnl_maximo_hasta_ahora, pnl_minimo_hasta_ahora,
#   tiempo_en_trade_seg, rsi_1m, macd_hist_1m, atr_norm_1m, volumen_relativo_1m,
#   rsi_5m, macd_hist_5m, atr_norm_5m, distancia_sl_pct,
#   be_activado, trailing_activado
# =============================================================================

import os
import sys
import time
import pickle
import threading
import traceback
import numpy as np
from typing import Optional, Dict, Any

# --- Resolver ruta al directorio de modelos ---
_THIS  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_THIS)
_IA    = os.path.join(_ROOT, "ia_local")

# Rutas del modelo (deben coincidir con entrenador_gestion.py)
_MODELO_ZIP   = os.path.join(_IA, "inference", "modelo_gestion.zip")
_VECNORM_PKL  = os.path.join(_IA, "inference", "modelo_gestion_vecnorm.pkl")

# Importar constantes del entorno de entrenamiento
try:
    # Añadir root para que 'dep_gestion_posicion' sea encontrado
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from dep_gestion_posicion.gestor_posicion_env import (
        snapshot_a_observacion,
        NOMBRE_ACCIONES,
        ACCION_HOLD, ACCION_BE_CONSERVADOR, ACCION_BE_AGRESIVO,
        ACCION_TRAILING, ACCION_REDUCIR,
        OBS_DIM,
    )
    _ENV_OK = True
except ImportError:
    _ENV_OK = False
    # Fallback si gestor_posicion_env no esta disponible
    NOMBRE_ACCIONES = {0: "HOLD", 1: "BE_CONSERVADOR", 2: "BE_AGRESIVO",
                       3: "TRAILING", 4: "REDUCIR"}
    ACCION_HOLD           = 0
    ACCION_BE_CONSERVADOR = 1
    ACCION_BE_AGRESIVO    = 2
    ACCION_TRAILING       = 3
    ACCION_REDUCIR        = 4
    OBS_DIM = 14

    def snapshot_a_observacion(snap: dict) -> np.ndarray:
        """Fallback minimalista si gestor_posicion_env no esta disponible."""
        def _f(v, d=0.0):
            try:
                x = float(v) if v is not None else d
                return d if (x != x or abs(x) == float("inf")) else x
            except (TypeError, ValueError):
                return d
        t = min(1.0, _f(snap.get("tiempo_en_trade_seg")) / 14400.0)
        return np.array([
            _f(snap.get("pnl_pct")),
            _f(snap.get("pnl_maximo_hasta_ahora")),
            _f(snap.get("pnl_minimo_hasta_ahora")),
            t,
            _f(snap.get("rsi_1m"), 50.0) / 100.0,
            _f(snap.get("macd_hist_1m")),
            _f(snap.get("atr_norm_1m")),
            _f(snap.get("volumen_relativo_1m"), 1.0),
            _f(snap.get("rsi_5m"), 50.0) / 100.0,
            _f(snap.get("macd_hist_5m")),
            _f(snap.get("atr_norm_5m")),
            _f(snap.get("distancia_sl_pct")),
            float(bool(snap.get("be_activado"))),
            float(bool(snap.get("trailing_activado"))),
        ], dtype=np.float32)


# =============================================================================
# RECOMENDADOR PRINCIPAL
# =============================================================================

class RecomendadorGestion:
    """
    Inferencia en tiempo real del modelo PPO de gestion de posicion.

    Thread-safe. Falla silenciosamente si el modelo no existe (retorna HOLD).
    Recarga automatica posible via recargar().
    """

    # Confianza minima para actuar (por tipo de accion)
    CONFIANZA_MIN: Dict[int, float] = {
        ACCION_HOLD:           0.00,   # nunca actua directamente
        ACCION_BE_CONSERVADOR: 0.60,
        ACCION_BE_AGRESIVO:    0.65,
        ACCION_TRAILING:       0.60,
        ACCION_REDUCIR:        0.75,   # mas conservador: cierra parcialmente
    }

    # Intervalo minimo entre recomendaciones para la misma posicion (seg)
    COOLDOWN_SEG: int = 30

    def __init__(self, directorio_modelos: Optional[str] = None):
        self._dir = directorio_modelos or os.path.dirname(_MODELO_ZIP)
        self._ruta_zip    = os.path.join(self._dir, "modelo_gestion.zip")
        self._ruta_vecnorm = os.path.join(self._dir, "modelo_gestion_vecnorm.pkl")

        self._modelo        = None          # PPO object
        self._vn_mean       = None          # np.ndarray (OBS_DIM,)
        self._vn_var        = None          # np.ndarray (OBS_DIM,)
        self._vn_eps        = 1e-8
        self._vn_clip       = 10.0
        self._disponible    = False
        self._error_carga   = ""
        self._ts_carga      = 0.0

        self._lock = threading.Lock()
        # Cooldown: evita recomendar la misma accion repetidamente
        self._ultima_rec: Dict[int, Dict] = {}  # id_posicion_local → rec + ts

        self._intentar_carga()

    # -------------------------------------------------------------------------
    # CARGA DEL MODELO
    # -------------------------------------------------------------------------

    def _intentar_carga(self):
        """Carga modelo_gestion.zip + vecnorm stats. Silencioso si no existe."""
        if not os.path.exists(self._ruta_zip):
            return  # Normal: modelo no entrenado todavia

        try:
            from stable_baselines3 import PPO
        except ImportError:
            self._error_carga = "stable-baselines3 no instalado"
            return

        try:
            modelo = PPO.load(self._ruta_zip, device="cpu")
        except Exception as e:
            self._error_carga = f"PPO.load fallo: {e}"
            return

        # Cargar estadisticas de VecNormalize
        vn_mean = np.zeros(OBS_DIM, dtype=np.float32)
        vn_var  = np.ones(OBS_DIM,  dtype=np.float32)
        if os.path.exists(self._ruta_vecnorm):
            try:
                with open(self._ruta_vecnorm, "rb") as f:
                    vn = pickle.load(f)
                vn_mean = np.array(vn.obs_rms.mean, dtype=np.float32)
                vn_var  = np.array(vn.obs_rms.var,  dtype=np.float32)
                self._vn_eps  = float(getattr(vn, "epsilon",  1e-8))
                self._vn_clip = float(getattr(vn, "clip_obs", 10.0))
            except Exception as e:
                # Sin vecnorm las obs no estaran normalizadas — el modelo
                # funcionara pero con menor precision.
                print(f"[RecomendadorGestion] WARN: vecnorm no cargado ({e}). "
                      "Usando identidad.")

        self._modelo     = modelo
        self._vn_mean    = vn_mean
        self._vn_var     = vn_var
        self._disponible = True
        self._ts_carga   = time.time()
        print(f"[RecomendadorGestion] Modelo cargado: {self._ruta_zip}")

    def recargar(self):
        """Recarga el modelo desde disco (util tras actualizar modelo_gestion.zip)."""
        with self._lock:
            self._disponible = False
            self._modelo     = None
        self._intentar_carga()

    @property
    def disponible(self) -> bool:
        return self._disponible

    @property
    def info(self) -> str:
        if self._disponible:
            ts_str = time.strftime("%H:%M:%S", time.localtime(self._ts_carga))
            return f"Activo (cargado {ts_str})"
        if self._error_carga:
            return f"Error: {self._error_carga}"
        return "Sin modelo (esperando entrenamiento)"

    # -------------------------------------------------------------------------
    # NORMALIZACION
    # -------------------------------------------------------------------------

    def _normalizar(self, obs: np.ndarray) -> np.ndarray:
        """Aplica la normalizacion VecNormalize de forma manual."""
        if self._vn_mean is None or self._vn_var is None:
            return obs.astype(np.float32)
        normalized = (obs - self._vn_mean) / np.sqrt(self._vn_var + self._vn_eps)
        return np.clip(normalized, -self._vn_clip, self._vn_clip).astype(np.float32)

    # -------------------------------------------------------------------------
    # INFERENCIA
    # -------------------------------------------------------------------------

    def recomendar(self, snapshot: dict,
                   id_posicion_local: Optional[int] = None) -> Dict[str, Any]:
        """
        Genera una recomendacion de accion para el snapshot actual.

        Args:
            snapshot: dict con columnas de gestion_snapshots (ver header del modulo).
            id_posicion_local: si se proporciona, aplica cooldown por posicion.

        Returns:
            dict con:
              accion        (int 0-4)
              accion_nombre (str)
              confianza     (float 0-1)
              actuar        (bool)  — True si confianza >= umbral de esa accion
              probabilities (list)  — probs para las 5 acciones (si disponible)
        """
        vacio = {
            "accion": ACCION_HOLD, "accion_nombre": "HOLD",
            "confianza": 0.0, "actuar": False, "probabilities": [1.0, 0, 0, 0, 0],
        }

        if not self._disponible:
            return vacio

        # Cooldown: si la ultima recomendacion fue muy reciente, reutilizar
        if id_posicion_local is not None:
            ult = self._ultima_rec.get(id_posicion_local, {})
            if ult and (time.time() - ult.get("ts", 0)) < self.COOLDOWN_SEG:
                return ult["rec"]

        try:
            obs      = snapshot_a_observacion(snapshot)
            obs_norm = self._normalizar(obs)
            obs_2d   = obs_norm[np.newaxis, :]   # shape (1, OBS_DIM)

            with self._lock:
                accion_arr, _ = self._modelo.predict(obs_2d, deterministic=True)
                accion        = int(accion_arr[0]) if hasattr(accion_arr, "__len__") else int(accion_arr)
                probs         = self._calcular_probs(obs_2d)

        except Exception as e:
            print(f"[RecomendadorGestion] Error en predict: {e}")
            return vacio

        confianza = float(probs[accion]) if probs else 0.5
        umbral    = self.CONFIANZA_MIN.get(accion, 0.60)
        actuar    = (accion != ACCION_HOLD) and (confianza >= umbral)

        rec = {
            "accion":        accion,
            "accion_nombre": NOMBRE_ACCIONES.get(accion, "HOLD"),
            "confianza":     confianza,
            "actuar":        actuar,
            "probabilities": probs or [],
        }

        # Guardar en cooldown
        if id_posicion_local is not None:
            self._ultima_rec[id_posicion_local] = {"rec": rec, "ts": time.time()}

        return rec

    def _calcular_probs(self, obs_2d: np.ndarray) -> list:
        """Retorna probabilidades de cada accion [p0,p1,p2,p3,p4]."""
        try:
            import torch
            obs_t = torch.FloatTensor(obs_2d).to(self._modelo.device)
            with torch.no_grad():
                dist  = self._modelo.policy.get_distribution(obs_t)
                probs = dist.distribution.probs.cpu().numpy()[0]
            return [float(p) for p in probs]
        except Exception:
            return []

    def limpiar_cooldown(self, id_posicion_local: Optional[int] = None):
        """Limpia el cooldown de una posicion (o todos si None)."""
        if id_posicion_local is None:
            self._ultima_rec.clear()
        else:
            self._ultima_rec.pop(id_posicion_local, None)


# =============================================================================
# HELPER: construir snapshot en tiempo real desde datos del orquestador
# =============================================================================

def construir_snapshot_realtime(
    pnl_pct: float,
    pnl_max: float,
    pnl_min: float,
    tiempo_seg: int,
    precio_actual: float,
    sl_actual: float,
    be_activado: bool,
    trailing_activado: bool,
    ind_1m: Optional[dict] = None,
    ind_5m: Optional[dict] = None,
) -> dict:
    """
    Construye un dict de snapshot compatible con snapshot_a_observacion()
    a partir de datos disponibles en tiempo real en el orquestador.

    Permite usar el recomendador sin necesidad de leer la DB.
    Las keys usan los nombres de columna de gestion_snapshots.
    """
    ind_1m = ind_1m or {}
    ind_5m = ind_5m or {}

    dist_sl_pct = None
    if sl_actual and sl_actual > 0 and precio_actual > 0:
        dist_sl_pct = abs(precio_actual - sl_actual) / precio_actual

    return {
        "pnl_pct":                 pnl_pct,
        "pnl_maximo_hasta_ahora":  pnl_max,
        "pnl_minimo_hasta_ahora":  pnl_min,
        "tiempo_en_trade_seg":     tiempo_seg,

        "rsi_1m":               ind_1m.get("rsi"),
        "macd_hist_1m":         ind_1m.get("macd_hist"),
        "atr_norm_1m":          ind_1m.get("atr_norm"),
        "volumen_relativo_1m":  ind_1m.get("vol_rel"),

        "rsi_5m":               ind_5m.get("rsi"),
        "macd_hist_5m":         ind_5m.get("macd_hist"),
        "atr_norm_5m":          ind_5m.get("atr_norm"),

        "distancia_sl_pct": dist_sl_pct,
        "be_activado":      int(be_activado),
        "trailing_activado": int(trailing_activado),
    }
