# =============================================================================
# UBICACIÓN: /dep_ejecucion/evaluador_entradas.py
# OBJETIVO: "La Aduana". Intercepta las señales duales, calcula precios de salida
# y solicita presupuesto al Gestor de Cupos antes de aprobar el disparo.
# =============================================================================

import logging

try:
    from ecosistema_v2.regime.volatility_regime import VolatilityRegime
    _TIENE_VOL_REGIME = True
except ImportError:
    _TIENE_VOL_REGIME = False

class EvaluadorEntradas:
    def __init__(self, gestor_cupos, leverage=10):
        self.gestor = gestor_cupos
        self.leverage = leverage

        # ⚙️ Parámetros por defecto para el Motor LIGHT (Intradiario)
        # La estrategia VIP (Elliott) ya trae sus SL/TP dinámicos desde el análisis
        self.sl_light_pct = 0.015  # Riesgo de 1.5% del precio
        self.tp_light_pct = 0.030  # Beneficio de 3.0% del precio

        # 📊 V2: Clasificador de régimen de volatilidad
        if _TIENE_VOL_REGIME:
            self._vol_regime = VolatilityRegime()
            self._regime_actual = VolatilityRegime.REGIME_MEDIUM  # default neutro
            self._regime_fitted = False
        else:
            self._vol_regime = None
            self._regime_actual = 1  # MEDIUM

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger("EvaluadorEntradas")

    def actualizar_regime(self, ohlcv_df):
        """
        Actualiza el régimen de volatilidad con datos OHLCV recientes.
        Llamar periódicamente desde el orquestador (ej: cada cierre de vela 15m).

        Args:
            ohlcv_df: DataFrame con columnas [open, high, low, close, volume]
                      y al menos 50 barras para el cálculo de percentiles ATR.
        """
        if self._vol_regime is None or ohlcv_df is None or len(ohlcv_df) < 50:
            return

        if not self._regime_fitted:
            self._vol_regime.fit(ohlcv_df)
            self._regime_fitted = True
        else:
            # Re-fit periódico para adaptar percentiles a nuevas condiciones
            if len(ohlcv_df) % 100 == 0:
                self._vol_regime.fit(ohlcv_df)

        nuevo_regime = self._vol_regime.classify_last(ohlcv_df)
        if nuevo_regime != self._regime_actual:
            nombres = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
            self.logger.info(
                f"[V2] Régimen cambiado: {nombres.get(self._regime_actual)} → "
                f"{nombres.get(nuevo_regime)} | mult={self._vol_regime.size_multiplier(nuevo_regime):.2f}"
            )
        self._regime_actual = nuevo_regime

    def validar_viabilidad(self, paquete_senal, precio_mercado) -> bool:
        """
        Filtro de viabilidad básico para señales VIP antes de calcular lotaje.
        Verifica que los parámetros mínimos de la señal sean válidos.
        """
        if not paquete_senal:
            return False
        sl_pct = paquete_senal.get('sl_pct', 0)
        if sl_pct <= 0:
            self.logger.warning("Viabilidad rechazada: sl_pct inválido.")
            return False
        distancia_sl = precio_mercado * sl_pct
        if distancia_sl <= 0:
            self.logger.warning("Viabilidad rechazada: distancia SL = 0.")
            return False
        return True

    def procesar_senal(self, paquete_analisis, precio_actual):
        """
        Toma la señal en crudo, define el riesgo y solicita el lotaje.
        """
        if not paquete_analisis:
            return None

        estrategia = paquete_analisis.get('estrategia')
        senal = paquete_analisis.get('senal')
        
        # 1. Definición de Precios de Salida (Stop Loss y Take Profit)
        precio_sl = paquete_analisis.get('sl_dinamico')
        precio_tp = paquete_analisis.get('tp_dinamico')

        # Si es una señal LIGHT, o por algún error el VIP no calculó el SL, usamos la matemática fija
        if estrategia == 'LIGHT' or not precio_sl:
            if senal == 'LONG':
                precio_sl = precio_actual * (1 - self.sl_light_pct)
                precio_tp = precio_actual * (1 + self.tp_light_pct)
            else:
                precio_sl = precio_actual * (1 + self.sl_light_pct)
                precio_tp = precio_actual * (1 - self.tp_light_pct)

        self.logger.info(f"🚦 Recibida señal {estrategia} {senal} a {precio_actual} USDT")

        # 2. Solicitar Presupuesto Institucional al Gestor de Cupos (V2: pasa régimen)
        autorizado, cantidad_monedas, msj = self.gestor.solicitar_autorizacion(
            tipo_estrategia=estrategia,
            precio_entrada=precio_actual,
            precio_sl=precio_sl,
            leverage=self.leverage,
            regime=self._regime_actual,
        )

        # 3. Emitir el Veredicto Final para el Disparador de Binance
        if autorizado:
            self.logger.info(f"🟢 Vía libre. Presupuesto asignado: {cantidad_monedas:.3f} AAVE.")
            return {
                'ejecutar': True,
                'estrategia': estrategia,
                'senal': senal,
                'precio_entrada': precio_actual,
                'sl': round(precio_sl, 4),
                'tp': round(precio_tp, 4),
                'cantidad': round(cantidad_monedas, 3) # Precisión requerida por Binance
            }
        else:
            self.logger.warning(f"🔴 Orden {estrategia} {senal} Abortada: {msj}")
            return {
                'ejecutar': False,
                'motivo': msj
            }