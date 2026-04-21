# =============================================================================
# NOMBRE: gestor_posicion_env.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Fase 3 — Entorno Gymnasium para el agente PPO de gestion de posicion.
#           Usa los snapshots etiquetados (Fase 2) como dataset de entrenamiento.
#
# DIFERENCIAS con TradingEnv (ia_local/environment/trading_env.py):
#   - Estado: 14 features compactas por snapshot (no 956 dims raw MTF)
#   - Acciones: 5 discretas de gestion (HOLD/BE_CONSERVADOR/BE_AGRESIVO/TRAILING/REDUCIR)
#   - Reward: reward_retrospectivo pre-calculado (supervisado + RL hibrido)
#   - Episodio: una sesion cerrada = desde apertura hasta cierre del trade
#   - No requiere CSVs historicos, no usa TemporalEncoder, no requiere PyTorch
#     para el env (solo SB3 necesita torch al entrenar)
#
# OBSERVATION SPACE (14 dims — Box float32):
#   [0]  pnl_pct               — PnL actual en %
#   [1]  pnl_max               — MFE acumulado (mejor PnL visto)
#   [2]  pnl_min               — MAE acumulado (peor PnL visto)
#   [3]  tiempo_norm           — Tiempo en trade (0..1, normalizado a max sesion)
#   [4]  rsi_1m_norm           — RSI 1m (0..1 desde 0..100)
#   [5]  macd_hist_1m          — MACD histogram 1m (sin normalizar, centrado en 0)
#   [6]  atr_norm_1m           — ATR relativo 1m (% del precio)
#   [7]  vol_rel_1m            — Volumen relativo 1m (ratio vs promedio 20)
#   [8]  rsi_5m_norm           — RSI 5m (0..1)
#   [9]  macd_hist_5m          — MACD histogram 5m
#   [10] atr_norm_5m           — ATR relativo 5m
#   [11] distancia_sl          — Distancia al SL actual (% del precio)
#   [12] be_activado           — 0/1 flag BE activo
#   [13] trailing_activado     — 0/1 flag trailing activo
#
# ACTION SPACE (Discrete(5)):
#   0 = HOLD
#   1 = BE_CONSERVADOR
#   2 = BE_AGRESIVO
#   3 = TRAILING
#   4 = REDUCIR
#
# REWARD:
#   Reward principal = reward_retrospectivo del snapshot etiquetado.
#   Penalizacion por accion incorrecta: -0.002 si accion != accion_optima.
#   Bonus por accion perfecta: +0.001 por alineacion exacta con la optima.
#   Esto crea un gradiente que empuja hacia la accion optima sin ser
#   puramente supervisado (el agente puede descubrir mejoras sobre el etiquetador).
# =============================================================================

import os
import sqlite3
import random
import numpy as np
from typing import Optional, List, Dict, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_OK = True
except ImportError:
    _GYM_OK = False

# Mapeo de acciones
ACCION_HOLD            = 0
ACCION_BE_CONSERVADOR  = 1
ACCION_BE_AGRESIVO     = 2
ACCION_TRAILING        = 3
ACCION_REDUCIR         = 4

NOMBRE_ACCIONES = {
    ACCION_HOLD:           "HOLD",
    ACCION_BE_CONSERVADOR: "BE_CONSERVADOR",
    ACCION_BE_AGRESIVO:    "BE_AGRESIVO",
    ACCION_TRAILING:       "TRAILING",
    ACCION_REDUCIR:        "REDUCIR",
}

ACCION_INVERSA = {v: k for k, v in NOMBRE_ACCIONES.items()}

# Dimension del espacio de observacion
OBS_DIM = 14
N_ACCIONES = 5

# Reward escalonado por rareza de clase
# -----------------------------------------------------------------------
# PROBLEMA ANTERIOR: reward binario ±1 con datos 82.7% HOLD daba
#   E[siempre-HOLD] = 0.827×(+1) + 0.173×(−1) = +0.654   ← atajo facil
# El agente colapsaba a HOLD-100% en ~100k pasos sin aprender nada.
#
# SOLUCION: Escalar el reward de HOLD correcto por la frecuencia de minoria:
#   REWARD_HOLD_CORRECTO  = freq_no_hold / freq_hold ≈ 0.173/0.827 ≈ 0.21
#   REWARD_NO_HOLD_CORRECTO = +1.0
#   REWARD_INCORRECTO       = -1.0
#
# Con esto:
#   E[siempre-HOLD]   = 0.827×0.21 + 0.173×(−1) = 0.174 − 0.173 ≈ 0  ✓
#   E[modelo-perfecto] = 0.827×0.21 + 0.173×1.0  = 0.174 + 0.173 ≈ +0.35 ✓
# No hay atajo: la unica manera de superar 0 es aprender las clases raras.
FREQ_HOLD             = 0.827   # frecuencia empirica en el dataset actual
REWARD_HOLD_CORRECTO  = round((1.0 - FREQ_HOLD) / FREQ_HOLD, 3)  # ≈ 0.21
REWARD_NO_HOLD_OK     = +1.0    # accion no-HOLD predicha correctamente
REWARD_INCORRECTO     = -1.0    # cualquier prediccion erronea
# Alias para compatibilidad con codigo de validacion externo
REWARD_CORRECTO       = REWARD_NO_HOLD_OK
MAX_TIEMPO_SESION_SEG = 4 * 3600   # 4 horas como maximo esperado para normalizar


# =============================================================================
# CARGA DE DATOS DESDE SQLITE
# =============================================================================

def cargar_sesiones_entrenamiento(ruta_db: str,
                                  min_snapshots: int = 5,
                                  split_test: float = 0.2,
                                  semilla: int = 42,
                                  fecha_inicio: Optional[str] = None,
                                  fecha_fin:    Optional[str] = None,
                                  ) -> Tuple[List[List[dict]], List[List[dict]]]:
    """
    Lee sesiones cerradas y etiquetadas de la DB.
    Retorna (sesiones_train, sesiones_test) como listas de listas de dicts.

    Filtra sesiones sin etiquetas o con muy pocos snapshots.
    Shuffle con semilla fija para reproducibilidad.

    Args:
        fecha_inicio: Solo incluir sesiones cuyo timestamp_cierre >= este valor (YYYY-MM-DD).
        fecha_fin:    Solo incluir sesiones cuyo timestamp_cierre <= este valor (YYYY-MM-DD).
                      None = sin limite superior.
    """
    if not os.path.exists(ruta_db):
        raise FileNotFoundError(f"DB no encontrada: {ruta_db}")

    conn = sqlite3.connect(ruta_db, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Construir filtro de fechas sobre timestamp_cierre
    filtros_fecha = []
    params_fecha  = []
    if fecha_inicio:
        filtros_fecha.append("gs.timestamp_cierre >= ?")
        params_fecha.append(fecha_inicio)
    if fecha_fin:
        # Incluir todo el dia indicado
        import datetime as _dt
        fin_dt = _dt.datetime.strptime(fecha_fin, "%Y-%m-%d") + _dt.timedelta(days=1)
        filtros_fecha.append("gs.timestamp_cierre < ?")
        params_fecha.append(fin_dt.strftime("%Y-%m-%d"))

    where_fecha = (" AND " + " AND ".join(filtros_fecha)) if filtros_fecha else ""

    # Sesiones cerradas con al menos 1 snapshot etiquetado
    sesiones_ids = [
        r["id"] for r in conn.execute(
            f"""SELECT DISTINCT gs.id
               FROM gestion_sesiones gs
               JOIN gestion_snapshots sn ON sn.id_sesion = gs.id
               WHERE gs.timestamp_cierre IS NOT NULL
                 AND sn.accion_optima IS NOT NULL
                 {where_fecha}
               ORDER BY gs.id ASC""",
            params_fecha
        ).fetchall()
    ]

    sesiones: List[List[dict]] = []
    for sid in sesiones_ids:
        snaps = [
            dict(r) for r in conn.execute(
                """SELECT * FROM gestion_snapshots
                   WHERE id_sesion = ? AND accion_optima IS NOT NULL
                   ORDER BY id ASC""",
                (sid,)
            ).fetchall()
        ]
        if len(snaps) >= min_snapshots:
            sesiones.append(snaps)

    conn.close()

    if not sesiones:
        return [], []

    # Shuffle reproducible
    rng = random.Random(semilla)
    rng.shuffle(sesiones)

    n_test = max(1, int(len(sesiones) * split_test))
    return sesiones[n_test:], sesiones[:n_test]


def snapshot_a_observacion(snap: dict) -> np.ndarray:
    """
    Convierte un row de gestion_snapshots en el vector de observacion (14,).
    Maneja None/NaN con cero (el agente aprende a ignorar features ausentes).
    """
    def _f(val, default: float = 0.0) -> float:
        if val is None:
            return default
        try:
            v = float(val)
            return 0.0 if (v != v or abs(v) == float("inf")) else v  # NaN/Inf check
        except (TypeError, ValueError):
            return default

    pnl     = _f(snap.get("pnl_pct"))
    pnl_max = _f(snap.get("pnl_maximo_hasta_ahora"))
    pnl_min = _f(snap.get("pnl_minimo_hasta_ahora"))
    tiempo  = _f(snap.get("tiempo_en_trade_seg"))
    tiempo_norm = min(1.0, tiempo / MAX_TIEMPO_SESION_SEG)

    obs = np.array([
        pnl,                                        # [0]
        pnl_max,                                    # [1]
        pnl_min,                                    # [2]
        tiempo_norm,                                # [3]
        _f(snap.get("rsi_1m"), 50.0) / 100.0,     # [4] RSI normalizado
        _f(snap.get("macd_hist_1m")),               # [5]
        _f(snap.get("atr_norm_1m")),                # [6]
        _f(snap.get("volumen_relativo_1m"), 1.0),  # [7]
        _f(snap.get("rsi_5m"), 50.0) / 100.0,     # [8]
        _f(snap.get("macd_hist_5m")),               # [9]
        _f(snap.get("atr_norm_5m")),                # [10]
        _f(snap.get("distancia_sl_pct")),           # [11]
        float(bool(snap.get("be_activado"))),       # [12]
        float(bool(snap.get("trailing_activado"))), # [13]
    ], dtype=np.float32)

    return obs


# =============================================================================
# ENTORNO GYMNASIUM
# =============================================================================

class GestorPosicionEnv(gym.Env if _GYM_OK else object):
    """
    Entorno de aprendizaje por refuerzo para gestion de posiciones abiertas.

    Cada episodio = una sesion cerrada del DB (un trade real o simulado).
    El agente aprende a tomar la accion optima en cada snapshot.

    Compatible con Stable-Baselines3 (requiere gymnasium instalado).
    """

    metadata = {"render_modes": ["human", "none"]}

    def __init__(self,
                 sesiones: List[List[dict]],
                 render_mode: str = "none",
                 verbose: bool = False):
        """
        Args:
            sesiones:    Lista de sesiones; cada sesion es lista de snapshots.
            render_mode: "human" para prints, "none" para entrenamiento.
            verbose:     Debug detallado.
        """
        if not _GYM_OK:
            raise ImportError("gymnasium no instalado. pip install gymnasium")

        super().__init__()

        self.sesiones     = sesiones
        self.render_mode  = render_mode
        self.verbose      = verbose

        # Espacios
        self.observation_space = spaces.Box(
            low  = -np.inf,
            high = np.inf,
            shape = (OBS_DIM,),
            dtype = np.float32,
        )
        self.action_space = spaces.Discrete(N_ACCIONES)

        # Estado del episodio
        self._sesion_actual:   List[dict] = []
        self._idx_snapshot:    int = 0
        self._sesion_idx_pool: int = 0
        self._n_episodios:     int = 0

        # Metricas
        self._reward_total:   float = 0.0
        self._acciones_correctas: int = 0
        self._trades_episodio: List[dict] = []

        # Pesos de muestreo por sesion (calculados una vez en __init__).
        # Sesiones con mas acciones no-HOLD se muestrean mas seguido para
        # contrarrestar el desequilibrio de clases (84% HOLD en datos reales).
        # Floor de 0.10 para que todas las sesiones tengan probabilidad minima.
        self._pesos_muestreo: List[float] = self._calcular_pesos_muestreo()

    def _calcular_pesos_muestreo(self) -> List[float]:
        """Peso de cada sesion proporcional a su fraccion de acciones no-HOLD."""
        FLOOR = 0.02  # peso minimo bajo: sesiones sin acciones de gestion raramente muestreadas
        pesos = []
        for sesion in self.sesiones:
            n_total   = len(sesion)
            n_no_hold = sum(
                1 for s in sesion
                if (s.get("accion_optima") or "HOLD") != "HOLD"
            )
            fraccion = (n_no_hold / n_total) if n_total > 0 else 0.0
            pesos.append(FLOOR + fraccion)
        total = sum(pesos) or 1.0
        return [p / total for p in pesos]

    # =========================================================================
    # RESET
    # =========================================================================
    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """Inicia un nuevo episodio con una sesion aleatoria."""
        super().reset(seed=seed)

        if not self.sesiones:
            raise RuntimeError("No hay sesiones de entrenamiento cargadas")

        # Elegir sesion: ponderada por densidad de acciones no-HOLD (o por indice forzado)
        if options and "sesion_idx" in options:
            idx = options["sesion_idx"] % len(self.sesiones)
        else:
            idx = int(self.np_random.choice(
                len(self.sesiones),
                p=self._pesos_muestreo,
            ))

        self._sesion_actual = self.sesiones[int(idx)]
        self._idx_snapshot  = 0
        self._n_episodios  += 1
        self._reward_total  = 0.0
        self._acciones_correctas = 0
        self._trades_episodio = []

        obs  = self._get_obs()
        info = self._get_info(0.0, -1)
        return obs, info

    # =========================================================================
    # STEP
    # =========================================================================
    def step(self, accion: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Avanza un snapshot y calcula el reward.

        La penalizacion/bonus se suma al reward_retrospectivo para crear
        el gradiente que aleja al agente de acciones suboptimas.
        """
        snap = self._sesion_actual[self._idx_snapshot]

        # --- Accion optima de referencia ---
        accion_optima_str = snap.get("accion_optima") or "HOLD"
        accion_optima_int = ACCION_INVERSA.get(accion_optima_str, ACCION_HOLD)

        # --- Reward escalonado por rareza de clase ---
        # HOLD correcto vale poco (clase dominante 82.7%).
        # No-HOLD correcto vale mucho (clases raras 17.3%).
        # E[siempre-HOLD] ≈ 0 → no hay atajo; el agente debe aprender las clases raras.
        if accion == accion_optima_int:
            if accion_optima_int == ACCION_HOLD:
                reward = REWARD_HOLD_CORRECTO   # ≈ +0.21
            else:
                reward = REWARD_NO_HOLD_OK      # +1.0
            self._acciones_correctas += 1
        else:
            reward = REWARD_INCORRECTO          # -1.0

        self._reward_total += reward
        self._trades_episodio.append({
            "accion":         accion,
            "accion_optima":  accion_optima_int,
            "reward":         reward,
            "pnl":            float(snap.get("pnl_pct") or 0.0),
        })

        if self.verbose:
            print(
                f"  snap[{self._idx_snapshot}] "
                f"pnl={float(snap.get('pnl_pct') or 0)*100:+.3f}%  "
                f"accion={NOMBRE_ACCIONES.get(accion,'?')}  "
                f"optima={accion_optima_str}  "
                f"r={reward:.4f}"
            )

        # --- Avanzar ---
        self._idx_snapshot += 1
        terminado = (self._idx_snapshot >= len(self._sesion_actual))
        truncado  = False  # No hay limite de pasos por episodio (sesion finita)

        obs  = self._get_obs() if not terminado else np.zeros(OBS_DIM, dtype=np.float32)
        info = self._get_info(reward, accion)
        return obs, float(reward), terminado, truncado, info

    # =========================================================================
    # OBSERVACION E INFO
    # =========================================================================
    def _get_obs(self) -> np.ndarray:
        snap = self._sesion_actual[self._idx_snapshot]
        return snapshot_a_observacion(snap)

    def _get_info(self, reward: float, accion: int) -> dict:
        n = len(self._trades_episodio)
        acc_rate = self._acciones_correctas / n if n > 0 else 0.0
        return {
            "n_episodios":      self._n_episodios,
            "n_sesiones":       len(self.sesiones),
            "idx_snapshot":     self._idx_snapshot,
            "reward_total":     self._reward_total,
            "accuracy":         acc_rate,
            "accion":           accion,
            "reward_paso":      reward,
        }

    def render(self):
        if self.render_mode == "human":
            n   = len(self._trades_episodio)
            acc = self._acciones_correctas / n if n > 0 else 0.0
            print(
                f"[Ep {self._n_episodios}] "
                f"snap={self._idx_snapshot}/{len(self._sesion_actual)}  "
                f"reward={self._reward_total:.4f}  "
                f"acc={acc:.1%}"
            )

    def close(self):
        pass

    # =========================================================================
    # UTILIDAD: metricas de evaluacion
    # =========================================================================
    def evaluar_accuracy(self, n_episodios: int = 10) -> dict:
        """
        Ejecuta N episodios con politica aleatoria para establecer baseline.
        Util para comparar contra el agente entrenado.
        """
        total_correctas = 0
        total_pasos     = 0
        total_reward    = 0.0

        obs, _ = self.reset()
        for ep in range(n_episodios):
            done = False
            while not done:
                accion = self.action_space.sample()
                obs, r, term, trunc, info = self.step(accion)
                total_reward    += r
                total_pasos     += 1
                total_correctas += (
                    1 if self._trades_episodio and
                    self._trades_episodio[-1]["accion"] ==
                    self._trades_episodio[-1]["accion_optima"] else 0
                )
                done = term or trunc
            if ep < n_episodios - 1:
                obs, _ = self.reset()

        return {
            "accuracy_random":  total_correctas / max(1, total_pasos),
            "reward_random":    total_reward / max(1, n_episodios),
            "pasos_promedio":   total_pasos / max(1, n_episodios),
        }
