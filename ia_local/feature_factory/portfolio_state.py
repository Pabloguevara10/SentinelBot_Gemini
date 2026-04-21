# =============================================================================
# NOMBRE: portfolio_state.py
# UBICACION: /ia_local/1_feature_factory/
# OBJETIVO: Codifica el estado actual del portafolio como un vector numerico
#           que el agente PPO recibe junto con el estado del mercado.
#
# POR QUE ESTO ES NECESARIO:
#   Una red que solo ve el mercado no sabe si ya tiene una posicion abierta,
#   si esta en drawdown, o si ha operado demasiado hoy. Sin esta informacion,
#   el agente podria abrir posiciones encima de posiciones o ignorar el riesgo
#   acumulado. El estado del portafolio le da conciencia de si mismo.
# =============================================================================

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EstadoPortafolio:
    """
    Representacion del estado instantaneo del portafolio.
    Diseñado para ser serializable (usado en el Replay Buffer).
    """
    capital_inicial:       float = 2000.0
    capital_actual:        float = 2000.0
    posicion_activa:       str   = "NONE"   # "LONG", "SHORT", "NONE"
    precio_entrada:        float = 0.0
    pnl_abierto_pct:       float = 0.0      # PnL no realizado de posicion activa
    drawdown_actual:       float = 0.0      # Drawdown desde el pico de capital
    capital_pico:          float = 2000.0   # El maximo capital alcanzado
    trades_hoy:            int   = 0        # Operaciones del dia actual
    sl_activo:             float = 0.0      # Precio del SL actual
    tp_activo:             float = 0.0      # Precio del TP actual
    leverage:              float = 10.0
    cantidad_activa:       float = 0.0      # Qty en monedas de la posicion activa
    # --- CAMPOS TSL / GESTION ACTIVA ---
    cantidad_original:     float = 0.0      # Qty original al abrir (antes de cierres parciales)
    tsl_distancia_atr:     float = 2.0      # Multiplicador ATR actual del TSL (ajustable por IA)
    tsl_precio_actual:     float = 0.0      # Precio actual del TSL dinamico
    incertidumbre:         float = 0.0      # Indice de incertidumbre [0,1] del mercado actual

    def actualizar_pnl(self, precio_actual: float):
        """Recalcula el PnL no realizado de la posicion activa."""
        if self.posicion_activa == "NONE" or self.precio_entrada == 0.0:
            self.pnl_abierto_pct = 0.0
            return
        if self.posicion_activa == "LONG":
            self.pnl_abierto_pct = (precio_actual - self.precio_entrada) / self.precio_entrada
        else:
            self.pnl_abierto_pct = (self.precio_entrada - precio_actual) / self.precio_entrada

    def actualizar_drawdown(self):
        """Recalcula el drawdown actual desde el pico."""
        if self.capital_actual > self.capital_pico:
            self.capital_pico = self.capital_actual
        if self.capital_pico > 0:
            self.drawdown_actual = (self.capital_pico - self.capital_actual) / self.capital_pico
        else:
            self.drawdown_actual = 0.0

    def registrar_cierre(self, pnl_usd: float):
        """Actualiza el capital tras cerrar una posicion."""
        self.capital_actual    += pnl_usd
        self.posicion_activa    = "NONE"
        self.precio_entrada     = 0.0
        self.pnl_abierto_pct    = 0.0
        self.sl_activo          = 0.0
        self.tp_activo          = 0.0
        self.cantidad_activa    = 0.0
        self.trades_hoy        += 1
        self.actualizar_drawdown()

    def registrar_apertura(self, side: str, precio: float,
                           sl: float, tp: float, cantidad: float):
        """Actualiza el estado al abrir una posicion."""
        self.posicion_activa    = side
        self.precio_entrada     = precio
        self.sl_activo          = sl
        self.tp_activo          = tp
        self.cantidad_activa    = cantidad
        self.cantidad_original  = cantidad   # Guardar cantidad original para TSL
        self.tsl_precio_actual  = sl         # TSL empieza en el SL original
        self.pnl_abierto_pct    = 0.0

    def cierre_parcial(self, fraccion: float, pnl_parcial_usd: float):
        """
        Reduce la posicion por una fraccion (ej: 0.25 = cerrar el 25%).
        Actualiza cantidad_activa y registra el PnL parcial.

        Args:
            fraccion:        Fraccion a cerrar [0.25, 0.50, 1.0]
            pnl_parcial_usd: PnL realizado de la fraccion cerrada (puede ser negativo)
        """
        cantidad_cerrada     = self.cantidad_activa * fraccion
        self.cantidad_activa = self.cantidad_activa - cantidad_cerrada
        self.capital_actual += pnl_parcial_usd
        self.actualizar_drawdown()
        if self.cantidad_activa <= 0:
            # Si se cerro todo, limpiar estado
            self.registrar_cierre(0.0)

    def actualizar_tsl(self, nuevo_precio_sl: float, nueva_distancia_atr: float):
        """
        Mueve el TSL a un nuevo nivel. Solo se mueve en la direccion favorable.
        - LONG: el TSL solo sube (nunca baja)
        - SHORT: el TSL solo baja (nunca sube)
        """
        if self.posicion_activa == "LONG":
            self.tsl_precio_actual  = max(self.tsl_precio_actual, nuevo_precio_sl)
        elif self.posicion_activa == "SHORT":
            if self.tsl_precio_actual == 0.0:
                self.tsl_precio_actual = nuevo_precio_sl
            else:
                self.tsl_precio_actual = min(self.tsl_precio_actual, nuevo_precio_sl)
        self.tsl_distancia_atr = nueva_distancia_atr

    @property
    def ratio_posicion_restante(self) -> float:
        """Fraccion de la posicion original que queda abierta [0, 1]."""
        if self.cantidad_original <= 0:
            return 0.0
        return float(self.cantidad_activa / self.cantidad_original)

    def reset_diario(self):
        """Reinicia contadores diarios (llamar al inicio de cada dia)."""
        self.trades_hoy = 0


class PortfolioStateEncoder:
    """
    Convierte un EstadoPortafolio en un vector numpy normalizado
    listo para concatenar con el estado del mercado y alimentar al agente.

    Dimensiones: PORTFOLIO_STATE_DIM = 9
      [0] capital_ratio        [0, 2]
      [1] posicion_cod         {-1, 0, 1}
      [2] pnl_abierto_norm     [-1, 1]
      [3] drawdown_norm        [0, 1]
      [4] overtrade_pressure   [0, 1.5]
      [5] dist_sl_norm         [0, 1]
      --- NUEVAS DIMS TSL ---
      [6] ratio_posicion_rest  [0, 1]   fraccion de posicion original aun abierta
      [7] tsl_distancia_norm   [0, 1]   multiplicador ATR del TSL normalizado
      [8] incertidumbre        [0, 1]   indice de divergencia entre temporalidades
    """

    def __init__(self, capital_inicial: float = 2000.0, leverage: float = 10.0):
        self.capital_inicial = capital_inicial
        self.leverage = leverage

    def encode(self, estado: EstadoPortafolio,
               precio_actual: Optional[float] = None) -> np.ndarray:
        """
        Codifica el estado del portafolio en un vector de 9 dimensiones,
        todas normalizadas al rango [-1, 1] o [0, 1].

        Retorna: np.ndarray shape (9,)
        """
        if precio_actual is not None:
            estado.actualizar_pnl(precio_actual)
            estado.actualizar_drawdown()

        # 1. Capital ratio
        capital_ratio = np.clip(estado.capital_actual / max(self.capital_inicial, 1.0), 0.0, 2.0)

        # 2. Posicion activa
        posicion_cod = {"LONG": 1.0, "SHORT": -1.0, "NONE": 0.0}.get(
            estado.posicion_activa, 0.0
        )

        # 3. PnL abierto normalizado
        pnl_abierto_norm = np.clip(
            estado.pnl_abierto_pct * self.leverage / 0.25, -1.0, 1.0
        )

        # 4. Drawdown
        drawdown_norm = np.clip(estado.drawdown_actual / 0.20, 0.0, 1.0)

        # 5. Presion de sobreoperacion
        from ia_local.config import MAX_TRADES_DIA
        overtrade_pressure = np.clip(estado.trades_hoy / MAX_TRADES_DIA, 0.0, 1.5)

        # 6. Distancia al SL (o TSL si esta activo)
        sl_ref = estado.tsl_precio_actual if estado.tsl_precio_actual > 0 else estado.sl_activo
        if estado.posicion_activa != "NONE" and estado.precio_entrada > 0 and precio_actual:
            dist_sl = abs(precio_actual - sl_ref) / max(estado.precio_entrada, 1e-8)
            dist_sl_norm = np.clip(dist_sl / 0.05, 0.0, 1.0)
        else:
            dist_sl_norm = 0.0

        # 7. Fraccion de posicion restante [0, 1]
        ratio_pos = np.clip(estado.ratio_posicion_restante, 0.0, 1.0)

        # 8. Distancia TSL en ATR normalizada [0, 1]
        #    Un multiplicador de 2.0 ATR = punto de referencia medio
        tsl_dist_norm = np.clip(estado.tsl_distancia_atr / 4.0, 0.0, 1.0)

        # 9. Indice de incertidumbre [0, 1] (calculado externamente, almacenado en estado)
        incertidumbre = np.clip(estado.incertidumbre, 0.0, 1.0)

        vector = np.array([
            capital_ratio,
            posicion_cod,
            pnl_abierto_norm,
            drawdown_norm,
            overtrade_pressure,
            dist_sl_norm,
            ratio_pos,
            tsl_dist_norm,
            incertidumbre,
        ], dtype=np.float32)

        return vector

    def decode_info(self, vector: np.ndarray) -> dict:
        """Debug: convierte el vector de vuelta a un dict legible."""
        labels = [
            "capital_ratio", "posicion", "pnl_abierto_norm",
            "drawdown_norm", "overtrade_pressure", "dist_sl_norm",
            "ratio_posicion_rest", "tsl_distancia_norm", "incertidumbre",
        ]
        return {k: round(float(v), 4) for k, v in zip(labels, vector)}
