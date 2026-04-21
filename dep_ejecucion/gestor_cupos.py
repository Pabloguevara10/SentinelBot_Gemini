# =============================================================================
# UBICACIÓN: /dep_ejecucion/gestor_cupos.py
# OBJETIVO: Control de tráfico dual (Core-Satellite) para estrategias concurrentes.
# Aislamiento de margen y fraccionamiento de riesgo institucional.
# =============================================================================

import logging

try:
    from ecosistema_v2.sizing.kelly_sizer import KellySizer
    from ecosistema_v2.regime.volatility_regime import VolatilityRegime
    _TIENE_KELLY = True
except ImportError:
    _TIENE_KELLY = False

class GestorCupos:
    def __init__(self, capital_total=1500.0, max_operaciones_light=2, max_operaciones_vip=1):
        self.capital_total = capital_total

        # 🚦 Configuración de Slots (Semáforo Dual)
        self.max_light = max_operaciones_light  # Espacios para el Motor MTF
        self.max_vip = max_operaciones_vip      # Espacio exclusivo para Francotirador Elliott

        # ⚖️ Partición de Riesgo Institucional (fallback fijo si Kelly no disponible)
        self.riesgo_light = 0.015  # 1.5% de riesgo por trade para MTF
        self.riesgo_vip = 0.030    # 3.0% de riesgo por trade para Elliott (Asimetría alta)

        # 📈 V2: KellySizer — sizing adaptativo por historial de trades
        if _TIENE_KELLY:
            self.kelly_sizer = KellySizer(
                min_risk=0.005,
                max_risk=0.030,
                kelly_fraction=0.5,
                warmup_trades=20,
                fallback_risk=0.015,  # Mismo que riesgo_light durante warmup
            )
            self._tipo_por_trade: dict = {}  # trade_id → tipo para registrar resultado
        else:
            self.kelly_sizer = None

        # 📦 Control de Estado Interno
        self.operaciones_activas = {
            'LIGHT': [],
            'VIP': []
        }

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger("GestorCupos")

    @property
    def posiciones_activas(self):
        """Lista plana de todas las operaciones activas (LIGHT + VIP)."""
        return self.operaciones_activas.get('LIGHT', []) + self.operaciones_activas.get('VIP', [])

    def actualizar_capital(self, nuevo_capital):
        """Actualiza el capital vivo tras cada operación cerrada para aplicar interés compuesto."""
        self.capital_total = nuevo_capital

    def registrar_apertura(self, trade_id, tipo_estrategia):
        """Bloquea un slot formalmente tras la confirmación de Binance."""
        if tipo_estrategia == 'LIGHT':
            self.operaciones_activas['LIGHT'].append(trade_id)
        elif tipo_estrategia == 'VIP':
            self.operaciones_activas['VIP'].append(trade_id)
        # V2: guardar tipo para poder actualizar Kelly en el cierre
        if self.kelly_sizer is not None:
            self._tipo_por_trade[trade_id] = tipo_estrategia
        self.logger.info(f"🟢 Slot Ocupado [{tipo_estrategia}]: {trade_id}")

    def registrar_cierre(self, trade_id, pnl_pct=None):
        """
        Libera el slot cuando el Monitor de Posiciones detecta cierre por SL/TP.

        Args:
            trade_id: ID interno del trade.
            pnl_pct:  PnL neto como fracción del capital (ej: 0.015 = +1.5%).
                      Si se provee, actualiza el KellySizer para sizing dinámico.
        """
        tipo = None
        if trade_id in self.operaciones_activas['LIGHT']:
            self.operaciones_activas['LIGHT'].remove(trade_id)
            tipo = 'LIGHT'
            self.logger.info(f"🔴 Slot Liberado [LIGHT]: {trade_id}")
        elif trade_id in self.operaciones_activas['VIP']:
            self.operaciones_activas['VIP'].remove(trade_id)
            tipo = 'VIP'
            self.logger.info(f"🔴 Slot Liberado [VIP]: {trade_id}")

        # V2: actualizar KellySizer con el resultado del trade
        if self.kelly_sizer is not None and pnl_pct is not None:
            tipo_kelly = self._tipo_por_trade.pop(trade_id, None) or tipo or 'LIGHT'
            self.kelly_sizer.update(float(pnl_pct), tipo_kelly)

    def notificar_resultado_trade(self, trade_id, pnl_pct, tipo_estrategia=None):
        """
        Actualiza el KellySizer con el resultado de un trade cerrado.
        Llamar desde el monitor de posiciones cuando se conoce el PnL final.
        """
        if self.kelly_sizer is None:
            return
        tipo = tipo_estrategia or self._tipo_por_trade.get(trade_id, 'LIGHT')
        self.kelly_sizer.update(float(pnl_pct), tipo)

    def limpiar_slots_todos(self):
        """
        Fix 3: Reinicia TODOS los slots al detectar positionAmt == 0.
        Se invoca desde _detectar_y_procesar_cierres() del orquestador.
        Evita el arrastre de trade_ids fantasma de operaciones anteriores.
        """
        limpiados = len(self.operaciones_activas['LIGHT']) + len(self.operaciones_activas['VIP'])
        self.operaciones_activas['LIGHT'].clear()
        self.operaciones_activas['VIP'].clear()
        if self.kelly_sizer is not None:
            self._tipo_por_trade.clear()
        if limpiados > 0:
            self.logger.info(f"🧹 {limpiados} slots limpiados (posicion cerrada en Binance)")

    def solicitar_cupo(self, tipo_estrategia, precio_referencia=None) -> bool:
        """
        Verificación rápida de slot disponible sin cálculo de lotaje.
        Usado por ciclo_ejecucion VIP para validar cupo antes de calcular riesgo.

        Returns:
            True si hay cupo disponible, False si está agotado.
        """
        tipo = tipo_estrategia if tipo_estrategia in ('LIGHT', 'VIP') else 'VIP'
        if tipo == 'LIGHT':
            disponible = len(self.operaciones_activas['LIGHT']) < self.max_light
        else:
            disponible = len(self.operaciones_activas['VIP']) < self.max_vip
        if not disponible:
            self.logger.info(f"Cupo {tipo} agotado: {len(self.operaciones_activas[tipo])}/{self.max_light if tipo == 'LIGHT' else self.max_vip}")
        return disponible

    def solicitar_autorizacion(self, tipo_estrategia, precio_entrada, precio_sl,
                               leverage=10, regime=None):
        """
        Evalúa el tráfico y calcula el lotaje milimétrico.
        Retorna: (Autorizado: bool, Cantidad_Monedas: float, Mensaje: str)

        Args:
            regime: VolatilityRegime.REGIME_LOW/MEDIUM/HIGH (V2).
                    Si None, usa MEDIUM (comportamiento original).
        """
        # 1. Verificación de Semáforo (Aislamiento de Estrategias)
        if tipo_estrategia == 'LIGHT':
            if len(self.operaciones_activas['LIGHT']) >= self.max_light:
                return False, 0.0, "Rechazado: Cupos LIGHT agotados"
            riesgo_fijo = self.riesgo_light
        elif tipo_estrategia == 'VIP':
            if len(self.operaciones_activas['VIP']) >= self.max_vip:
                return False, 0.0, "Rechazado: Cupo VIP (Elliott) agotado"
            riesgo_fijo = self.riesgo_vip
        else:
            return False, 0.0, "Rechazado: Clasificación de estrategia desconocida"

        # V2: Kelly dinámico si disponible, con fallback al riesgo fijo
        if self.kelly_sizer is not None:
            if _TIENE_KELLY:
                reg = regime if regime is not None else VolatilityRegime.REGIME_MEDIUM
            else:
                reg = 1  # MEDIUM por defecto
            riesgo_aplicar = self.kelly_sizer.get_risk_pct(tipo_estrategia, regime=reg)
            # Para VIP mantenemos un mínimo del riesgo fijo (asimetría alta intencional)
            if tipo_estrategia == 'VIP':
                riesgo_aplicar = max(riesgo_aplicar, riesgo_fijo * 0.5)
        else:
            riesgo_aplicar = riesgo_fijo

        # 2. Cálculo de Riesgo Fraccionado (Positon Sizing)
        distancia_sl_abs = abs(precio_entrada - precio_sl)
        if distancia_sl_abs == 0:
            return False, 0.0, "Rechazado: Distancia de Stop Loss inválida (0)"
            
        riesgo_usd = self.capital_total * riesgo_aplicar
        cantidad_monedas = riesgo_usd / distancia_sl_abs
        
        # 3. Filtro de Protección de Margen (Margin Call Prevention)
        margen_requerido = (cantidad_monedas * precio_entrada) / leverage
        
        # El bot no permitirá que ninguna operación inmovilice más del 30% de la cuenta
        if margen_requerido > (self.capital_total * 0.30): 
            self.logger.warning(f"⚠️ Operación {tipo_estrategia} rechazada: Requiere inmovilizar {margen_requerido:.2f} USD de margen.")
            return False, 0.0, "Rechazado: Exposición de margen excesiva"

        regime_label = ""
        if self.kelly_sizer is not None and _TIENE_KELLY:
            stats = self.kelly_sizer.get_stats(tipo_estrategia)
            regime_label = f" | Kelly={riesgo_aplicar:.1%} | Trades={stats['n_trades']}"
        self.logger.info(f"✅ Autorizado [{tipo_estrategia}]: {cantidad_monedas:.3f} | Riesgo: {riesgo_usd:.2f} USD{regime_label}")
        return True, cantidad_monedas, "Autorizado"