# =============================================================================
# NOMBRE: trading_env.py
# UBICACION: /ia_local/3_environment/
# OBJETIVO: Entorno Gymnasium que envuelve el ecosistema de simulacion
#           existente para que el agente PPO pueda entrenarse sobre el.
#
# DISENO:
#   - Hereda de gymnasium.Env (estandar de la industria para RL).
#   - Reutiliza MTFTensorBuilder para el estado del mercado.
#   - Reutiliza EstadoPortafolio / PortfolioStateEncoder para el estado interno.
#   - Reutiliza RewardCalculator para la funcion de recompensa.
#   - Carga data historica desde data_historica/SYMBOL/ (mismos CSVs del bot).
#   - Simula fees y slippage con los valores de config.py.
#
# INTERFAZ (estandar Gymnasium):
#   env = TradingEnv()
#   obs, info = env.reset()
#   obs, reward, terminated, truncated, info = env.step(accion)
#
# NOTA SOBRE LOOKAHEAD BIAS:
#   El entorno itera de menor a mayor indice de tiempo. En cada paso,
#   MTFTensorBuilder.get_tensor_en_idx() garantiza que solo se usan datos
#   hasta el timestamp actual. El precio de la vela siguiente solo se revela
#   DESPUES de que el agente tomo su decision.
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, Any

# Vincular el proyecto
_THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT    = os.path.dirname(_THIS_DIR)
_PROJ_ROOT  = os.path.dirname(_IA_ROOT)
_TOOLS_PATH = os.path.join(_PROJ_ROOT, "dep_herramientas")
if _TOOLS_PATH not in sys.path:
    sys.path.insert(0, _TOOLS_PATH)

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    raise ImportError(
        "gymnasium no esta instalado. Ejecuta: pip install gymnasium"
    )

from ia_local.config import (
    N_ACCIONES, TOTAL_STATE_DIM, MARKET_STATE_DIM, MARKET_RAW_DIM,
    OBS_SPACE_DIM, PORTFOLIO_STATE_DIM,
    INITIAL_CAPITAL, LEVERAGE, SL_PCT_DEFECTO, TP_PCT_DEFECTO,
    MAKER_FEE, TAKER_FEE, SLIPPAGE_ESTIMADO, WARMUP_STEPS,
    CAPITAL_PCT_POR_ACCION,
    ACCION_HOLD, ACCION_LONG_SMALL, ACCION_LONG_NORMAL, ACCION_LONG_GRANDE,
    ACCION_SHORT_SMALL, ACCION_SHORT_NORMAL, ACCION_SHORT_GRANDE,
    ACCION_CLOSE, ACCION_PIR_LONG, ACCION_PIR_SHORT,
    SYMBOL, DATA_PATH, TIMEFRAMES,
)
from ia_local.feature_factory.mtf_tensor_builder import MTFTensorBuilder
from ia_local.feature_factory.portfolio_state import (
    EstadoPortafolio, PortfolioStateEncoder
)
try:
    from ecosistema_v2.reward.calmar_reward import CalmarRewardCalculator as RewardCalculator
except ImportError:
    from ia_local.environment.reward_calculator import RewardCalculator


class TradingEnv(gym.Env):
    """
    Entorno de trading multi-temporal para entrenamiento por refuerzo.

    observation_space: Box (OBS_SPACE_DIM,) en float32
        [market_raw_flat (MARKET_RAW_DIM=956) | portfolio_state (6)]
        El MarketFeatureExtractor codifica este vector a TOTAL_STATE_DIM (518).

    action_space: Discrete(10)
        0=HOLD, 1-3=LONG, 4-6=SHORT, 7=CLOSE, 8-9=PIRAMIDE
    """

    metadata = {"render_modes": ["human", "none"]}

    def __init__(self,
                 symbol:              str   = SYMBOL,
                 data_path:           str   = DATA_PATH,
                 tf_principal:        str   = "15m",
                 initial_capital:     float = INITIAL_CAPITAL,
                 leverage:            float = LEVERAGE,
                 render_mode:         str   = "none",
                 verbose:             bool  = False,
                 max_episode_pasos:   int   = 1500,
                 meses_historico:     int   = 0,
                 fecha_inicio:        Optional[str] = None,
                 fecha_fin:           Optional[str] = None):
        """
        Args:
            symbol:          Simbolo de trading (ej: "AAVEUSDT").
            data_path:       Ruta a la carpeta con los CSVs historicos.
            tf_principal:    Temporalidad principal que marca el avance del tiempo.
            initial_capital: Capital inicial para la simulacion.
            leverage:        Apalancamiento.
            render_mode:     "human" para logs, "none" para entrenamiento silencioso.
            verbose:         Logs adicionales de depuracion.
        """
        super().__init__()

        self.symbol              = symbol
        self.data_path           = data_path
        self.tf_principal        = tf_principal
        self.initial_capital     = initial_capital
        self.leverage            = leverage
        self.render_mode         = render_mode
        self.verbose             = verbose
        # max_episode_pasos: cuantos pasos (velas 15m) dura un episodio como maximo.
        # 1500 pasos x 15m = 375 horas = ~15 dias de mercado 24h.
        # Esto le da al agente un horizonte manejable y permite que PPO
        # vea cientos de episodios en un solo entrenamiento.
        self.max_episode_pasos   = max(200, max_episode_pasos)
        # meses_historico: si > 0, solo usa los ultimos N meses de datos.
        # 0 = usar todo el historico disponible.
        self.meses_historico     = meses_historico
        # fecha_inicio / fecha_fin: rango temporal explicito (split 60/20/20).
        # Tienen prioridad sobre meses_historico cuando se especifican.
        # fecha_fin=None significa "hasta el ultimo dato disponible".
        self.fecha_inicio        = fecha_inicio
        self.fecha_fin           = fecha_fin

        # --- Espacios de observacion y accion (requerido por Gymnasium) ---
        # OBS_SPACE_DIM = MARKET_RAW_DIM + PORTFOLIO_STATE_DIM = 962
        # El MarketFeatureExtractor (ppo_agent.py) codifica los 956 raw dims
        # al vector de 512 del encoder antes de pasarlos al ActorCriticHead.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(OBS_SPACE_DIM,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACCIONES)

        # --- Submodulos ---
        self.tensor_builder   = MTFTensorBuilder(symbol=symbol, data_path=data_path)
        self.portfolio_encoder = PortfolioStateEncoder(
            capital_inicial=initial_capital, leverage=leverage
        )
        self.reward_calc      = RewardCalculator()

        # --- Estado del entorno (se inicializa en reset()) ---
        self.portfolio:  Optional[EstadoPortafolio] = None
        self.idx_actual: int = 0
        self.df_principal: Optional[pd.DataFrame] = None
        self._loaded = False

        # --- Metricas del episodio ---
        self._trades_episodio  = []
        self._total_steps      = 0   # acumulado de vida del entorno
        self._steps_episodio   = 0   # contador por episodio (se reinicia en reset)

    # =========================================================================
    # CARGA DE DATOS (una sola vez, antes del primer reset)
    # =========================================================================
    def _cargar_datos(self):
        """Carga todos los historicos. Llamado una sola vez."""
        if self._loaded:
            return
        self.tensor_builder.cargar_historico()

        # Filtro temporal: rango explicito tiene prioridad sobre meses_historico
        if self.fecha_inicio or self.fecha_fin:
            self._aplicar_filtro_fechas(self.fecha_inicio, self.fecha_fin)
        elif self.meses_historico > 0:
            self._aplicar_filtro_temporal(self.meses_historico)

        self.df_principal = self.tensor_builder.dfs[self.tf_principal]
        self._n_pasos_totales = len(self.df_principal) - 1
        self._loaded = True
        if self.fecha_inicio or self.fecha_fin:
            fi = self.fecha_inicio or "inicio"
            ff = self.fecha_fin or "hoy"
            rango_str = f" [{fi} → {ff}]"
        elif self.meses_historico > 0:
            rango_str = f" (ultimos {self.meses_historico} meses)"
        else:
            rango_str = ""
        print(f"[TradingEnv] Cargado: {self._n_pasos_totales} pasos en {self.tf_principal}{rango_str}")

    def _aplicar_filtro_temporal(self, meses: int):
        """Recorta cada DataFrame del tensor_builder a los ultimos N meses."""
        fecha_corte = pd.Timestamp.now() - pd.DateOffset(months=meses)
        for tf in list(self.tensor_builder.dfs.keys()):
            df = self.tensor_builder.dfs[tf]
            mask = pd.to_datetime(df["timestamp"]) >= fecha_corte
            df_filtrado = df[mask].reset_index(drop=True)
            if len(df_filtrado) < 500:
                # Si el filtro deja muy pocos datos, usar todo
                continue
            self.tensor_builder.dfs[tf] = df_filtrado
            # Reconstruir cache numpy para este TF
            from ia_local.config import FEATURES_POR_TF
            features = FEATURES_POR_TF.get(tf, [])
            cols = [f"{c}_norm" if f"{c}_norm" in df_filtrado.columns else c
                    for c in features
                    if c in df_filtrado.columns or f"{c}_norm" in df_filtrado.columns]
            if cols:
                self.tensor_builder._arrays_cache[tf] = df_filtrado[cols].values.astype("float32")
                self.tensor_builder._ts_arrays[tf] = (
                    pd.to_datetime(df_filtrado["timestamp"]).values
                    .astype("datetime64[ns]").view("int64")
                )
            print(f"  [Filtro {meses}m] {tf}: {len(df_filtrado)} filas desde {fecha_corte.date()}")

    def _aplicar_filtro_fechas(self, fecha_inicio: Optional[str], fecha_fin: Optional[str]):
        """
        Recorta cada DataFrame del tensor_builder a un rango de fechas explicito.
        Usado por el split 60/20/20 (T1/T2/T3).

        Args:
            fecha_inicio: "YYYY-MM-DD" o None (sin limite inferior).
            fecha_fin:    "YYYY-MM-DD" o None (sin limite superior = hasta hoy).
        """
        from ia_local.config import FEATURES_POR_TF
        fi_str = fecha_inicio or "inicio"
        ff_str = fecha_fin    or "hoy"

        for tf in list(self.tensor_builder.dfs.keys()):
            df = self.tensor_builder.dfs[tf]
            ts = pd.to_datetime(df["timestamp"])

            mask = pd.Series(True, index=df.index)
            if fecha_inicio:
                mask &= ts >= pd.Timestamp(fecha_inicio)
            if fecha_fin:
                # Incluir todo el dia indicado
                mask &= ts <= pd.Timestamp(fecha_fin) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

            df_filtrado = df[mask].reset_index(drop=True)

            if len(df_filtrado) < 500:
                print(f"  [Filtro fechas] {tf}: solo {len(df_filtrado)} filas en "
                      f"[{fi_str} → {ff_str}] — usando historico completo")
                continue

            self.tensor_builder.dfs[tf] = df_filtrado

            # Reconstruir cache numpy para este TF
            features = FEATURES_POR_TF.get(tf, [])
            cols = [
                f"{c}_norm" if f"{c}_norm" in df_filtrado.columns else c
                for c in features
                if c in df_filtrado.columns or f"{c}_norm" in df_filtrado.columns
            ]
            if cols:
                self.tensor_builder._arrays_cache[tf] = (
                    df_filtrado[cols].values.astype("float32")
                )
                self.tensor_builder._ts_arrays[tf] = (
                    pd.to_datetime(df_filtrado["timestamp"]).values
                    .astype("datetime64[ns]").view("int64")
                )
            print(f"  [Filtro {fi_str}→{ff_str}] {tf}: {len(df_filtrado)} filas")

    # =========================================================================
    # RESET: inicio de un nuevo episodio
    # =========================================================================
    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Reinicia el entorno para un nuevo episodio.
        Puede iniciar en un punto aleatorio del historico para que el agente
        vea distintas condiciones de mercado en cada episodio.
        """
        super().reset(seed=seed)
        self._cargar_datos()

        # Punto de inicio: aleatorio o desde el principio
        if options and options.get("inicio_fijo", False):
            self.idx_actual = WARMUP_STEPS
        else:
            max_inicio = max(WARMUP_STEPS, self._n_pasos_totales - 500)
            self.idx_actual = int(self.np_random.integers(WARMUP_STEPS, max_inicio))

        # Reiniciar portfolio
        self.portfolio = EstadoPortafolio(
            capital_inicial=self.initial_capital,
            capital_actual=self.initial_capital,
            capital_pico=self.initial_capital,
            leverage=self.leverage,
        )

        # Reiniciar calculador de recompensa y contadores de episodio
        self.reward_calc.reset()
        self._trades_episodio.clear()
        self._steps_episodio = 0   # CRITICO: reiniciar por episodio

        obs = self._get_observation()
        info = {"idx": self.idx_actual, "capital": self.initial_capital}
        return obs, info

    # =========================================================================
    # STEP: el agente toma una accion
    # =========================================================================
    def step(self, accion: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Avanza el entorno un paso.

        Args:
            accion: int en [0, N_ACCIONES-1]

        Returns:
            observation: np.ndarray (TOTAL_STATE_DIM,)
            reward:      float
            terminated:  bool (episodio termino por ruina o fin de datos)
            truncated:   bool (episodio cortado por limite de pasos)
            info:        dict con metricas del paso
        """
        self._total_steps    += 1
        self._steps_episodio += 1
        precio_actual = float(self.df_principal["close"].iloc[self.idx_actual])
        ts_actual     = self.df_principal["timestamp"].iloc[self.idx_actual]
        volatilidad   = float(self.df_principal.get("atr_norm", pd.Series([0.003])).iloc[self.idx_actual]
                               if "atr_norm" in self.df_principal.columns else 0.003)

        reward      = 0.0
        razon_cierre = None

        # ------------------------------------------------------------------
        # A. GESTIONAR POSICION ACTIVA (antes de ejecutar nueva accion)
        # ------------------------------------------------------------------
        if self.portfolio.posicion_activa != "NONE":
            resultado_gestion = self._gestionar_posicion_activa(precio_actual, ts_actual)
            if resultado_gestion:
                reward += resultado_gestion["reward"]
                razon_cierre = resultado_gestion["razon"]

        # ------------------------------------------------------------------
        # B. EJECUTAR ACCION (si no hubo cierre en A)
        # ------------------------------------------------------------------
        if self.portfolio.posicion_activa == "NONE" or accion in (ACCION_CLOSE,
                                                                    ACCION_PIR_LONG,
                                                                    ACCION_PIR_SHORT):
            reward_accion = self._ejecutar_accion(accion, precio_actual, ts_actual)
            reward += reward_accion

        # ------------------------------------------------------------------
        # C. RECOMPENSA DE PASO (drawdown, sobreoperacion, inaccion)
        # ------------------------------------------------------------------
        reward_paso = self.reward_calc.calcular_reward_paso(
            pnl_paso        = self.portfolio.pnl_abierto_pct,
            drawdown_actual = self.portfolio.drawdown_actual,
            trades_hoy      = self.portfolio.trades_hoy,
            tiene_posicion  = (self.portfolio.posicion_activa != "NONE"),
            volatilidad_1h  = volatilidad,
            accion          = accion,
        )
        reward += reward_paso

        # ------------------------------------------------------------------
        # D. AVANZAR TIEMPO
        # ------------------------------------------------------------------
        self.idx_actual += 1

        # ------------------------------------------------------------------
        # E. CONDICIONES DE TERMINACION
        # ------------------------------------------------------------------
        terminated = False
        truncated  = False

        # Ruina: capital cae al 10% del inicial
        if self.portfolio.capital_actual < self.initial_capital * 0.10:
            terminated = True
            reward -= 5.0  # Penalizacion severa por ruina
            if self.verbose:
                print(f"[RUINA] Capital: {self.portfolio.capital_actual:.2f}")

        # Fin del historico disponible
        elif self.idx_actual >= self._n_pasos_totales:
            terminated = True

        # Limite de pasos por episodio — CRITICO para convergencia PPO.
        # Se usa _steps_episodio (reiniciado en reset) no _total_steps (acumulado).
        # 1500 pasos x 15m = ~15 dias de mercado. Horizonte manejable para el critic.
        elif self._steps_episodio >= self.max_episode_pasos:
            truncated = True

        obs  = self._get_observation() if not terminated else np.zeros(OBS_SPACE_DIM, dtype=np.float32)
        info = self._get_info(precio_actual, reward, accion)

        return obs, float(reward), terminated, truncated, info

    # =========================================================================
    # GESTION DE POSICION ACTIVA (TP / SL)
    # =========================================================================
    def _gestionar_posicion_activa(self, precio: float,
                                    ts: pd.Timestamp) -> Optional[dict]:
        """
        Revisa si el precio ha tocado el TP o SL de la posicion activa.
        Retorna un dict con reward si hubo cierre, None si no.
        """
        p = self.portfolio
        if p.posicion_activa == "NONE":
            return None

        razon = None
        precio_cierre = None

        if p.posicion_activa == "LONG":
            if precio >= p.tp_activo:
                razon, precio_cierre = "TP", p.tp_activo
            elif precio <= p.sl_activo:
                razon, precio_cierre = "SL", p.sl_activo
        else:  # SHORT
            if precio <= p.tp_activo:
                razon, precio_cierre = "TP", p.tp_activo
            elif precio >= p.sl_activo:
                razon, precio_cierre = "SL", p.sl_activo

        if razon is None:
            # Actualizar PnL no realizado
            p.actualizar_pnl(precio)
            return None

        # Cerrar la posicion
        return self._cerrar_posicion(precio_cierre, razon)

    def _cerrar_posicion(self, precio_cierre: float, razon: str) -> dict:
        """Ejecuta el cierre y calcula el reward correspondiente."""
        p = self.portfolio
        precio_entrada = p.precio_entrada
        cantidad       = p.cantidad_activa
        side           = p.posicion_activa

        if side == "LONG":
            pnl_bruto_pct = (precio_cierre - precio_entrada) / precio_entrada
            pnl_usd_bruto = cantidad * (precio_cierre - precio_entrada)
        else:
            pnl_bruto_pct = (precio_entrada - precio_cierre) / precio_entrada
            pnl_usd_bruto = cantidad * (precio_entrada - precio_cierre)

        # Descontar fees y slippage
        notional   = cantidad * precio_entrada
        costo_fees = notional * (MAKER_FEE + TAKER_FEE + SLIPPAGE_ESTIMADO * 2)
        pnl_neto   = pnl_usd_bruto - costo_fees

        p.registrar_cierre(pnl_neto)

        self._trades_episodio.append({
            "side": side, "razon": razon,
            "pnl_neto": pnl_neto, "pnl_bruto_pct": pnl_bruto_pct,
        })

        reward = self.reward_calc.calcular_reward_cierre(
            pnl_bruto_pct   = pnl_bruto_pct,
            precio_entrada  = precio_entrada,
            precio_salida   = precio_cierre,
            cantidad        = cantidad,
            razon_cierre    = razon,
            capital_entrada = p.capital_entrada if hasattr(p, "capital_entrada") else self.initial_capital,
            drawdown_actual = p.drawdown_actual,
            trades_hoy      = p.trades_hoy,
        )

        if self.verbose:
            print(f"  [{razon}] {side} | PnL neto: {pnl_neto:+.2f} USD | "
                  f"Cap: {p.capital_actual:.2f}")
        return {"reward": reward, "razon": razon}

    # =========================================================================
    # EJECUCION DE ACCIONES
    # =========================================================================
    def _ejecutar_accion(self, accion: int, precio: float,
                          ts: pd.Timestamp) -> float:
        """
        Traduce el entero de accion en operaciones reales del portafolio.
        Retorna el reward inmediato de la accion (generalmente 0 al abrir).
        """
        p = self.portfolio

        # HOLD: no hacer nada
        if accion == ACCION_HOLD:
            return 0.0

        # CLOSE: cerrar posicion activa manualmente
        if accion == ACCION_CLOSE and p.posicion_activa != "NONE":
            resultado = self._cerrar_posicion(precio, "MANUAL")
            return resultado["reward"]

        # PIRAMIDACION: agregar a posicion existente
        if accion == ACCION_PIR_LONG and p.posicion_activa == "LONG":
            return self._piramidacion("LONG", precio)
        if accion == ACCION_PIR_SHORT and p.posicion_activa == "SHORT":
            return self._piramidacion("SHORT", precio)

        # ABRIR NUEVA POSICION (solo si no hay una activa)
        if p.posicion_activa != "NONE":
            return -0.05  # Pequeña penalizacion por intentar abrir sobre posicion

        if accion in (ACCION_LONG_SMALL, ACCION_LONG_NORMAL, ACCION_LONG_GRANDE):
            return self._abrir_posicion("LONG", accion, precio)

        if accion in (ACCION_SHORT_SMALL, ACCION_SHORT_NORMAL, ACCION_SHORT_GRANDE):
            return self._abrir_posicion("SHORT", accion, precio)

        return 0.0

    def _abrir_posicion(self, side: str, accion: int, precio: float) -> float:
        """Abre una nueva posicion con el sizing definido por la accion."""
        p = self.portfolio
        capital_pct = CAPITAL_PCT_POR_ACCION.get(accion, 0.01)
        riesgo_usd  = p.capital_actual * capital_pct

        # Sizing basado en riesgo: cuantas monedas podemos comprar dado el SL
        distancia_sl = precio * SL_PCT_DEFECTO
        if distancia_sl == 0:
            return 0.0

        cantidad = (riesgo_usd / distancia_sl) * self.leverage
        margen   = (cantidad * precio) / self.leverage

        # Limitar el margen al 95% del capital disponible
        if margen > p.capital_actual * 0.95:
            margen   = p.capital_actual * 0.95
            cantidad = (margen * self.leverage) / precio

        if side == "LONG":
            sl = precio * (1 - SL_PCT_DEFECTO)
            tp = precio * (1 + TP_PCT_DEFECTO)
        else:
            sl = precio * (1 + SL_PCT_DEFECTO)
            tp = precio * (1 - TP_PCT_DEFECTO)

        # Guardar capital_entrada para el reward de cierre
        p.capital_entrada = p.capital_actual  # type: ignore[attr-defined]
        p.registrar_apertura(side, precio, sl, tp, cantidad)

        if self.verbose:
            print(f"  [OPEN {side}] precio={precio:.2f} | "
                  f"qty={cantidad:.3f} | SL={sl:.2f} | TP={tp:.2f}")

        # Fee de entrada
        notional  = cantidad * precio
        fee_entry = notional * TAKER_FEE
        p.capital_actual -= fee_entry

        return 0.0  # Sin recompensa inmediata al abrir (se evalua al cerrar)

    def _piramidacion(self, side: str, precio: float) -> float:
        """Agrega una fraccion a la posicion existente (piramidacion)."""
        p = self.portfolio
        capital_pct = 0.005  # 0.5% del capital por cada piramidacion
        cantidad_extra = (p.capital_actual * capital_pct * self.leverage) / precio

        # Recalcular precio promedio ponderado
        total_cant = p.cantidad_activa + cantidad_extra
        p.precio_entrada = (
            (p.cantidad_activa * p.precio_entrada + cantidad_extra * precio)
            / total_cant
        )
        p.cantidad_activa = total_cant

        if self.verbose:
            print(f"  [PIR {side}] +{cantidad_extra:.3f} | "
                  f"Precio prom={p.precio_entrada:.2f}")
        return 0.0

    # =========================================================================
    # OBSERVACION
    # =========================================================================
    def _get_observation(self) -> np.ndarray:
        """
        Construye el vector de observacion completo para el agente.
        [market_state (512 zeros por ahora) | portfolio_state (6)]

        NOTA: En la Fase 2 se implementa el TemporalEncoder real.
        En esta fase, el market_state son los features raw del tensor MTF
        aplanados (para que el entorno funcione sin PyTorch instalado).
        """
        precio_actual = float(self.df_principal["close"].iloc[self.idx_actual])

        # --- Estado del mercado: tensor MTF aplanado (MARKET_RAW_DIM = 956) ---
        # El MarketFeatureExtractor (ppo_agent.py) toma este vector raw y lo
        # codifica a 512 dims via el TemporalEncoder antes de pasarlo al PPO.
        try:
            tensor_dict, _ = self.tensor_builder.get_tensor_en_idx(
                self.tf_principal, self.idx_actual
            )
            # Aplanar respetando el orden de TIMEFRAMES para que el extractor
            # pueda reconstruir los slices correctamente con sus offsets.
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

        # --- Estado del portafolio ---
        portfolio_vec = self.portfolio_encoder.encode(self.portfolio, precio_actual)

        # --- Concatenar ---
        obs = np.concatenate([market_vec.astype(np.float32),
                               portfolio_vec.astype(np.float32)])
        # Limpiar NaN/Inf que pueden venir de indicadores en calentamiento
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return obs.astype(np.float32)

    # =========================================================================
    # INFO
    # =========================================================================
    def _get_info(self, precio: float, reward: float, accion: int) -> dict:
        """Devuelve el dict 'info' del step para logging y debug."""
        metricas_reward = self.reward_calc.get_metricas()
        return {
            "idx":            self.idx_actual,
            "precio":         round(precio, 4),
            "capital":        round(self.portfolio.capital_actual, 2),
            "posicion":       self.portfolio.posicion_activa,
            "drawdown":       round(self.portfolio.drawdown_actual, 4),
            "trades_total":   len(self._trades_episodio),
            "accion":         accion,
            "reward_paso":    round(reward, 4),
            **metricas_reward,
        }

    def render(self):
        if self.render_mode == "human":
            p = self.portfolio
            print(f"[paso {self.idx_actual:6d}] "
                  f"Cap={p.capital_actual:8.2f} | "
                  f"Pos={p.posicion_activa:5s} | "
                  f"DD={p.drawdown_actual:.2%} | "
                  f"Trades={len(self._trades_episodio)}")

    def close(self):
        pass
