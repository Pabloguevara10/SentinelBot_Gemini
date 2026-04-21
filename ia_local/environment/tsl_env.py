# =============================================================================
# NOMBRE: tsl_env.py
# UBICACION: /ia_local/environment/
# OBJETIVO: Entorno Gymnasium especializado en gestion activa de posicion:
#           Trailing Stop Loss (TSL) + Cierres Parciales.
#
# DIFERENCIA CON trading_env.py:
#   - trading_env.py decide CUANDO entrar/salir del mercado.
#   - tsl_env.py decide COMO gestionar la posicion una vez abierta.
#   Son complementarios: trading_env abre, tsl_env gestiona.
#
# ESPACIO DE ACCIONES: MultiDiscrete([3, 4])
#   Dimension 0 — Decision TSL:
#     0 = MANTENER    (TSL queda a distancia actual)
#     1 = ACERCAR_SUAVE    (TSL se mueve a 1.5×ATR del precio actual)
#     2 = ACERCAR_AGRESIVO (TSL se mueve a 0.8×ATR — casi breakeven)
#
#   Dimension 1 — Cierre Parcial:
#     0 = 0%   (no cerrar nada)
#     1 = 25%  (cerrar un cuarto de la posicion)
#     2 = 50%  (cerrar la mitad)
#     3 = 100% (cerrar todo — salida completa)
#
# OBSERVACION: vector de (OBS_SPACE_DIM,) identico al TradingEnv
#   El mismo encoder procesa el estado del mercado. El agente TSL ve el
#   mercado con las mismas 9 dims de portfolio (incluyendo incertidumbre).
#
# EPISODIO:
#   Un episodio = una posicion abierta, desde la apertura hasta el cierre.
#   El agente decide en cada vela de la temporalidad principal (15m).
#   El episodio termina cuando: TP, SL, cierre manual, o fin de datos.
#
# ENTRENAMIENTO:
#   Se entrena sobre el historico con posiciones simuladas. En cada episodio:
#   1. Se abre una posicion simulada aleatoria (LONG o SHORT).
#   2. El agente gestiona el TSL y los cierres parciales.
#   3. Se comparan los resultados contra el benchmark (mantener sin gestion).
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict

_THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT    = os.path.dirname(_THIS_DIR)
_PROJ_ROOT  = os.path.dirname(_IA_ROOT)
for p in [_PROJ_ROOT, os.path.join(_PROJ_ROOT, "dep_herramientas")]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    raise ImportError("Instala gymnasium: pip install gymnasium")

from ia_local.config import (
    N_REGIMENES, OBS_SPACE_DIM, MARKET_RAW_DIM, PORTFOLIO_STATE_DIM,
    TOTAL_STATE_DIM, TIMEFRAMES, WINDOW_SIZES, FEATURES_POR_TF,
    SYMBOL, DATA_PATH, INITIAL_CAPITAL, LEVERAGE, WARMUP_STEPS,
    SL_PCT_DEFECTO, TP_PCT_DEFECTO, MAKER_FEE, TAKER_FEE, SLIPPAGE_ESTIMADO,
    TSL_ACCIONES_TSL, TSL_ACCIONES_CIERRE,
    TSL_MANTENER, TSL_ACERCAR_SUAVE, TSL_ACERCAR_AGRESIVO,
    TSL_ATR_NORMAL, TSL_ATR_SUAVE, TSL_ATR_AGRESIVO,
    CIERRE_0PCT, CIERRE_25PCT, CIERRE_50PCT, CIERRE_100PCT,
    INCERTIDUMBRE_ALTA, INCERTIDUMBRE_BAJA,
)
from ia_local.feature_factory.mtf_tensor_builder import MTFTensorBuilder
from ia_local.feature_factory.portfolio_state import EstadoPortafolio, PortfolioStateEncoder
from ia_local.environment.reward_calculator import RewardCalculator


class TSLEnv(gym.Env):
    """
    Entorno de Gymnasium para entrenar el agente de gestion TSL/parcial.

    observation_space: Box(OBS_SPACE_DIM,) — identico al TradingEnv
    action_space:      MultiDiscrete([3, 4]) — [TSL_decision, Cierre_%]
    """

    metadata = {"render_modes": ["human", "none"]}

    def __init__(self,
                 symbol:          str   = SYMBOL,
                 data_path:       str   = DATA_PATH,
                 tf_principal:    str   = "15m",
                 initial_capital: float = INITIAL_CAPITAL,
                 leverage:        float = LEVERAGE,
                 render_mode:     str   = "none",
                 verbose:         bool  = False):
        super().__init__()

        self.symbol          = symbol
        self.data_path       = data_path
        self.tf_principal    = tf_principal
        self.initial_capital = initial_capital
        self.leverage        = leverage
        self.render_mode     = render_mode
        self.verbose         = verbose

        # Espacio de observacion: igual que TradingEnv (OBS_SPACE_DIM = 965)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(OBS_SPACE_DIM,),
            dtype=np.float32
        )
        # Espacio de acciones bidimensional: [TSL_decision, Cierre_%]
        self.action_space = spaces.MultiDiscrete([
            TSL_ACCIONES_TSL,    # 3: MANTENER / ACERCAR_SUAVE / ACERCAR_AGRESIVO
            TSL_ACCIONES_CIERRE, # 4: 0% / 25% / 50% / 100%
        ])

        # Submodulos (compartidos con TradingEnv: mismos datos)
        self.tensor_builder    = MTFTensorBuilder(symbol=symbol, data_path=data_path)
        self.portfolio_encoder = PortfolioStateEncoder(initial_capital, leverage)
        self.reward_calc       = RewardCalculator()

        # Estado interno
        self.portfolio:        Optional[EstadoPortafolio] = None
        self.idx_actual:       int = 0
        self.df_principal:     Optional[pd.DataFrame] = None
        self._loaded:          bool = False
        self._n_pasos_totales: int = 0

        # Datos de la posicion simulada del episodio
        self._precio_apertura:  float = 0.0
        self._side_episodio:    str   = "LONG"
        self._atr_apertura:     float = 0.0
        self._pnl_flotante_pre: float = 0.0  # PnL flotante antes de la ultima accion
        self._pasos_en_posicion: int  = 0

        # Metricas del episodio
        self._trades_episodio: list = []
        self._total_steps:     int  = 0

    # =========================================================================
    # CARGA DE DATOS
    # =========================================================================
    def _cargar_datos(self):
        if self._loaded:
            return
        self.tensor_builder.cargar_historico()
        self.df_principal = self.tensor_builder.dfs[self.tf_principal]
        self._n_pasos_totales = len(self.df_principal) - 1
        self._loaded = True
        print(f"[TSLEnv] Cargado: {self._n_pasos_totales} pasos en {self.tf_principal}")

    # =========================================================================
    # RESET: abrir una posicion simulada aleatoria
    # =========================================================================
    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._cargar_datos()

        # Elegir un punto de entrada aleatorio con suficiente historia
        max_inicio = max(WARMUP_STEPS, self._n_pasos_totales - 500)
        self.idx_actual = int(self.np_random.integers(WARMUP_STEPS, max_inicio))

        # Abrir posicion simulada (LONG o SHORT aleatoria)
        self._side_episodio = "LONG" if self.np_random.random() > 0.5 else "SHORT"
        precio_apertura = float(self.df_principal["close"].iloc[self.idx_actual])
        atr_col = "atr_norm" if "atr_norm" in self.df_principal.columns else None
        self._atr_apertura = float(
            self.df_principal[atr_col].iloc[self.idx_actual]
            if atr_col else precio_apertura * 0.005  # 0.5% como fallback
        )

        # Calcular SL y TP iniciales
        distancia_sl = precio_apertura * SL_PCT_DEFECTO
        if self._side_episodio == "LONG":
            sl_precio = precio_apertura - distancia_sl
            tp_precio = precio_apertura * (1 + TP_PCT_DEFECTO)
        else:
            sl_precio = precio_apertura + distancia_sl
            tp_precio = precio_apertura * (1 - TP_PCT_DEFECTO)

        # Sizing: 1% del capital en riesgo
        riesgo_usd = self.initial_capital * 0.01
        cantidad   = (riesgo_usd / distancia_sl) * self.leverage
        margen     = (cantidad * precio_apertura) / self.leverage
        if margen > self.initial_capital * 0.95:
            margen   = self.initial_capital * 0.95
            cantidad = (margen * self.leverage) / precio_apertura

        # Inicializar portfolio con la posicion abierta
        self.portfolio = EstadoPortafolio(
            capital_inicial  = self.initial_capital,
            capital_actual   = self.initial_capital,
            capital_pico     = self.initial_capital,
            leverage         = self.leverage,
        )
        self.portfolio.registrar_apertura(
            self._side_episodio, precio_apertura, sl_precio, tp_precio, cantidad
        )
        self._precio_apertura   = precio_apertura
        self._pnl_flotante_pre  = 0.0
        self._pasos_en_posicion = 0

        self.reward_calc.reset()
        self._trades_episodio.clear()

        obs  = self._get_observation()
        info = {
            "idx":      self.idx_actual,
            "side":     self._side_episodio,
            "precio":   precio_apertura,
            "capital":  self.initial_capital,
        }
        return obs, info

    # =========================================================================
    # STEP: agente decide TSL y cierre parcial
    # =========================================================================
    def step(self, accion: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Args:
            accion: np.ndarray shape (2,) — [accion_tsl, accion_cierre]
        """
        self._total_steps      += 1
        self._pasos_en_posicion += 1
        accion_tsl    = int(accion[0])
        accion_cierre = int(accion[1])

        precio_actual = float(self.df_principal["close"].iloc[self.idx_actual])
        incertidumbre = float(self.portfolio.incertidumbre)

        # Guardar PnL flotante antes de la accion (para calcular costo de oportunidad)
        self.portfolio.actualizar_pnl(precio_actual)
        pnl_flotante_pre = float(self.portfolio.pnl_abierto_pct)

        reward          = 0.0
        terminado_trade = False
        razon_cierre    = ""

        # ------------------------------------------------------------------
        # A. EJECUTAR CIERRE PARCIAL (si la accion lo indica)
        # ------------------------------------------------------------------
        if accion_cierre != CIERRE_0PCT and self.portfolio.posicion_activa != "NONE":
            fraccion = {CIERRE_25PCT: 0.25, CIERRE_50PCT: 0.5, CIERRE_100PCT: 1.0}[accion_cierre]
            reward_parcial, terminado_trade = self._ejecutar_cierre_parcial(
                precio_actual, fraccion
            )
            reward += reward_parcial
            if terminado_trade:
                razon_cierre = "MANUAL_TOTAL"

        # ------------------------------------------------------------------
        # B. AJUSTAR TSL (si sigue habiendo posicion activa)
        # ------------------------------------------------------------------
        if self.portfolio.posicion_activa != "NONE":
            self._ejecutar_ajuste_tsl(accion_tsl, precio_actual)

        # ------------------------------------------------------------------
        # C. VERIFICAR TP/SL/TSL DEL PRECIO ACTUAL
        # ------------------------------------------------------------------
        if self.portfolio.posicion_activa != "NONE" and not terminado_trade:
            razon, precio_exit = self._verificar_salidas(precio_actual)
            if razon:
                reward_exit = self._cerrar_posicion(precio_exit, razon)
                reward += reward_exit
                terminado_trade = True
                razon_cierre = razon

        # ------------------------------------------------------------------
        # D. RECOMPENSA TSL CALIBRADA (al cerrar el trade)
        # ------------------------------------------------------------------
        if terminado_trade:
            pnl_resultado = self.portfolio.pnl_abierto_pct  # ultimo valor registrado
            reward_tsl = self.reward_calc.calcular_reward_tsl(
                accion_tsl       = accion_tsl,
                accion_cierre    = accion_cierre,
                incertidumbre    = incertidumbre,
                pnl_resultado    = self.portfolio.capital_actual / self.initial_capital - 1.0,
                pnl_flotante_pre = pnl_flotante_pre,
                razon_cierre     = razon_cierre,
            )
            reward += reward_tsl

        # ------------------------------------------------------------------
        # E. PENALIZACION POR INACCION PROLONGADA SIN GESTION
        # ------------------------------------------------------------------
        if (accion_tsl == TSL_MANTENER and accion_cierre == CIERRE_0PCT
                and incertidumbre > INCERTIDUMBRE_ALTA
                and self._pasos_en_posicion > 5):
            reward -= 0.05  # Penalizacion suave por ignorar señales de peligro

        # ------------------------------------------------------------------
        # F. AVANZAR TIEMPO
        # ------------------------------------------------------------------
        self.idx_actual += 1

        # ------------------------------------------------------------------
        # G. CONDICIONES DE TERMINACION
        # ------------------------------------------------------------------
        terminated = terminado_trade
        truncated  = False

        if self.portfolio.capital_actual < self.initial_capital * 0.50:
            terminated = True
            reward -= 3.0

        elif self.idx_actual >= self._n_pasos_totales:
            terminated = True

        elif self._pasos_en_posicion > 200:
            # Episodio maximo: 200 velas sin cerrar = forzar cierre
            truncated = True

        obs  = self._get_observation() if not terminated else np.zeros(OBS_SPACE_DIM, dtype=np.float32)
        info = {
            "idx":               self.idx_actual,
            "precio":            round(precio_actual, 4),
            "capital":           round(self.portfolio.capital_actual, 2),
            "posicion":          self.portfolio.posicion_activa,
            "incertidumbre":     round(incertidumbre, 3),
            "ratio_posicion":    round(self.portfolio.ratio_posicion_restante, 3),
            "tsl_precio":        round(self.portfolio.tsl_precio_actual, 4),
            "accion_tsl":        accion_tsl,
            "accion_cierre":     accion_cierre,
            "reward":            round(reward, 4),
            "pasos_posicion":    self._pasos_en_posicion,
        }

        return obs, float(reward), terminated, truncated, info

    # =========================================================================
    # EJECUCION DE ACCIONES
    # =========================================================================
    def _ejecutar_ajuste_tsl(self, accion_tsl: int, precio_actual: float):
        """
        Mueve el TSL segun la decision del agente.
        El TSL solo puede moverse en la direccion favorable (efecto ratchet).
        """
        atr = self._atr_apertura  # ATR al momento de apertura (referencia estable)

        if accion_tsl == TSL_MANTENER:
            nueva_dist_atr = TSL_ATR_NORMAL
        elif accion_tsl == TSL_ACERCAR_SUAVE:
            nueva_dist_atr = TSL_ATR_SUAVE
        else:  # ACERCAR_AGRESIVO
            nueva_dist_atr = TSL_ATR_AGRESIVO

        distancia_precio = atr * nueva_dist_atr * precio_actual  # distancia en USD

        if self.portfolio.posicion_activa == "LONG":
            nuevo_sl = precio_actual - distancia_precio
        else:  # SHORT
            nuevo_sl = precio_actual + distancia_precio

        self.portfolio.actualizar_tsl(nuevo_sl, nueva_dist_atr)

    def _ejecutar_cierre_parcial(self, precio: float,
                                  fraccion: float) -> Tuple[float, bool]:
        """
        Cierra una fraccion de la posicion a precio de mercado.
        Retorna (reward_inmediato, trade_terminado).
        """
        p        = self.portfolio
        cantidad = p.cantidad_activa * fraccion

        if p.posicion_activa == "LONG":
            pnl_bruto = cantidad * (precio - p.precio_entrada)
        else:
            pnl_bruto = cantidad * (p.precio_entrada - precio)

        # Fees
        notional   = cantidad * p.precio_entrada
        costo_fees = notional * (TAKER_FEE + SLIPPAGE_ESTIMADO)
        pnl_neto   = pnl_bruto - costo_fees

        p.cierre_parcial(fraccion, pnl_neto)

        terminado = (p.posicion_activa == "NONE")

        if self.verbose:
            print(f"  [CIERRE {fraccion:.0%}] PnL={pnl_neto:+.2f} | "
                  f"Restante={p.ratio_posicion_restante:.0%}")

        return 0.0, terminado  # reward diferido a calcular_reward_tsl

    def _verificar_salidas(self, precio: float) -> Tuple[str, float]:
        """
        Verifica si el precio toco el TSL o el TP.
        Retorna ("TP"|"TSL"|"SL"|"", precio_salida).
        """
        p = self.portfolio

        # Referencia de stop: TSL si esta activo, SL si no
        sl_ref = p.tsl_precio_actual if p.tsl_precio_actual > 0 else p.sl_activo
        razon  = "TSL" if p.tsl_precio_actual > 0 else "SL"

        if p.posicion_activa == "LONG":
            if precio >= p.tp_activo:
                return "TP", p.tp_activo
            elif precio <= sl_ref:
                return razon, sl_ref
        else:  # SHORT
            if precio <= p.tp_activo:
                return "TP", p.tp_activo
            elif precio >= sl_ref:
                return razon, sl_ref

        return "", 0.0

    def _cerrar_posicion(self, precio: float, razon: str) -> float:
        """Cierra la posicion completa y calcula reward base."""
        p      = self.portfolio
        side   = p.posicion_activa
        cantidad = p.cantidad_activa

        if side == "LONG":
            pnl_bruto = cantidad * (precio - p.precio_entrada)
        else:
            pnl_bruto = cantidad * (p.precio_entrada - precio)

        notional  = cantidad * p.precio_entrada
        costo     = notional * (TAKER_FEE * 2 + SLIPPAGE_ESTIMADO * 2)
        pnl_neto  = pnl_bruto - costo

        p.registrar_cierre(pnl_neto)
        self._trades_episodio.append({"razon": razon, "pnl_neto": pnl_neto})

        if self.verbose:
            print(f"  [{razon}] {side} | PnL={pnl_neto:+.2f} | Cap={p.capital_actual:.2f}")

        return 0.0  # Reward principal calculado en calcular_reward_tsl

    # =========================================================================
    # OBSERVACION
    # =========================================================================
    def _get_observation(self) -> np.ndarray:
        """Construye el vector de observacion (identico a TradingEnv)."""
        precio_actual = float(self.df_principal["close"].iloc[self.idx_actual])

        # Estado del mercado (MARKET_RAW_DIM dims)
        try:
            tensor_dict, _ = self.tensor_builder.get_tensor_en_idx(
                self.tf_principal, self.idx_actual
            )
            partes = [arr.flatten() for arr in tensor_dict.values() if arr is not None]
            if partes:
                market_raw = np.concatenate(partes)
                if len(market_raw) >= MARKET_RAW_DIM:
                    market_vec = market_raw[:MARKET_RAW_DIM]
                else:
                    market_vec = np.pad(market_raw, (0, MARKET_RAW_DIM - len(market_raw)))
            else:
                market_vec = np.zeros(MARKET_RAW_DIM, dtype=np.float32)
        except Exception:
            market_vec = np.zeros(MARKET_RAW_DIM, dtype=np.float32)

        # Estado del portfolio (9 dims incluyendo TSL + incertidumbre)
        portfolio_vec = self.portfolio_encoder.encode(self.portfolio, precio_actual)

        obs = np.concatenate([market_vec.astype(np.float32), portfolio_vec.astype(np.float32)])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def render(self):
        if self.render_mode == "human":
            p = self.portfolio
            print(f"[paso {self.idx_actual:6d}] "
                  f"Cap={p.capital_actual:8.2f} | "
                  f"Side={p.posicion_activa:5s} | "
                  f"TSL={p.tsl_precio_actual:.2f} | "
                  f"Pos={p.ratio_posicion_restante:.0%} | "
                  f"Incert={p.incertidumbre:.2f}")

    def close(self):
        pass
