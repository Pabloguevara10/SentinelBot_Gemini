# =============================================================================
# NOMBRE: cazador_caidas.py
# UBICACION: /dep_spot/
# OBJETIVO: Detecta caidas de mercado aprovechables para compra spot y evalua
#           si las condiciones de coordinacion con futuros estan satisfechas.
#
# LOGICA DE DETECCION:
#   1. Calcula el maximo precio de las ultimas VENTANA_HIGH_HORAS horas
#   2. Mide la caida actual desde ese maximo
#   3. Confirma con RSI 1h y 4h que hay sobrevendida (no downtrend)
#   4. Verifica el score de coordinacion con futuros (min 2/3 criterios)
#   5. Determina a que tramo corresponde la caida (1, 2 o 3)
#
# COORDINACION CON FUTUROS (modo coordinado acordado):
#   Criterio A: RSI 4h entre 30-50 (caida en mercado no en colapso macro)
#   Criterio B: RSI 1h < umbral del tramo (sobrevendida tactica a corto plazo)
#   Criterio C: Futuros tiene posicion LONG activa O senales MTF 4h alcistas
#
# RESULTADO:
#   La funcion evaluar() retorna un dict con la decision y el detalle completo.
# =============================================================================

from datetime import datetime
from typing import Optional, Dict, Any

from dep_spot.config_spot import (
    VENTANA_HIGH_HORAS,
    CAIDA_TRAMO,
    RSI_1H_MAX_TRAMO, RSI_4H_MAX, RSI_1D_MIN,
    SCORE_MINIMO_COORDINACION,
    PCTS_POR_TRAMO,
)


class CazadorCaidas:
    """
    Analiza las condiciones de mercado y decide si hay una caida comprable.

    Recibe el cache de datos MTF del orquestador principal (comparte analisis
    sin descarga adicional de datos).
    """

    def __init__(self, bitacora=None):
        self.bitacora = bitacora

    # -------------------------------------------------------------------------
    # EVALUACION PRINCIPAL
    # -------------------------------------------------------------------------

    def evaluar(self,
                cache_mtf: dict,
                estado_mtf_ui: dict,
                posiciones_futuros: list,
                tramos_activos: int,
                ultimo_precio: float) -> Dict[str, Any]:
        """
        Evalua si hay condiciones para una compra spot.

        Args:
            cache_mtf          : Dict TF→DataFrame con velas e indicadores
            estado_mtf_ui      : Dict con valores RSI/MACD/etc del dashboard
            posiciones_futuros : Lista de posiciones abiertas en futuros
            tramos_activos     : Tramos spot ya abiertos (0, 1 o 2)
            ultimo_precio      : Precio spot actual del activo

        Returns:
            dict con:
              'comprar'       : bool
              'tramo'         : int (1-3) o None
              'usdt_pct'      : porcentaje del capital a usar
              'caida_pct'     : float — caida detectada
              'maximo_72h'    : float — precio de referencia
              'score_coord'   : int — criterios de coordinacion cumplidos
              'detalle_coord' : list — descripcion de cada criterio
              'razon_no'      : str — motivo si comprar=False
        """
        resultado_base = {
            'comprar':        False,
            'tramo':          None,
            'usdt_pct':       0.0,
            'caida_pct':      0.0,
            'maximo_72h':     0.0,
            'score_coord':    0,
            'detalle_coord':  [],
            'razon_no':       '',
        }

        # ---- Validar disponibilidad de datos ----
        df_1h = cache_mtf.get('1h')
        if df_1h is None or len(df_1h) < 24:
            resultado_base['razon_no'] = "Datos 1h insuficientes"
            return resultado_base

        # ---- 1. Maximo de las ultimas VENTANA_HIGH_HORAS horas ----
        ventana = min(VENTANA_HIGH_HORAS, len(df_1h))
        df_ventana = df_1h.tail(ventana)
        maximo_72h = float(df_ventana['high'].max())
        resultado_base['maximo_72h'] = round(maximo_72h, 8)

        if maximo_72h <= 0 or ultimo_precio <= 0:
            resultado_base['razon_no'] = "Precio o maximo invalido"
            return resultado_base

        caida_pct = (maximo_72h - ultimo_precio) / maximo_72h
        resultado_base['caida_pct'] = round(caida_pct * 100, 3)

        # ---- 2. Determinar tramo ----
        tramo_detectado = self._detectar_tramo(caida_pct, tramos_activos)
        if tramo_detectado is None:
            if caida_pct < CAIDA_TRAMO[0]:
                resultado_base['razon_no'] = (
                    f"Caida {caida_pct*100:.2f}% < umbral minimo "
                    f"{CAIDA_TRAMO[0]*100:.1f}%"
                )
            elif tramos_activos >= len(CAIDA_TRAMO):
                resultado_base['razon_no'] = f"Max tramos activos ({tramos_activos}) ya alcanzado"
            else:
                resultado_base['razon_no'] = "Tramo ya activado"
            return resultado_base

        resultado_base['tramo'] = tramo_detectado

        # ---- 3. Filtros RSI ----
        rsi_1h = self._leer_rsi(estado_mtf_ui, '1h')
        rsi_4h = self._leer_rsi(estado_mtf_ui, '4h')
        rsi_1d = self._leer_rsi(estado_mtf_ui, '1d')

        umbral_rsi_1h = RSI_1H_MAX_TRAMO[tramo_detectado - 1]

        if rsi_1h > 0 and rsi_1h > umbral_rsi_1h:
            resultado_base['razon_no'] = (
                f"RSI 1h {rsi_1h:.1f} > umbral {umbral_rsi_1h} para tramo {tramo_detectado}"
            )
            return resultado_base

        if rsi_4h > 0 and rsi_4h > RSI_4H_MAX:
            resultado_base['razon_no'] = (
                f"RSI 4h {rsi_4h:.1f} > {RSI_4H_MAX} (mercado no en sobrevendida macro)"
            )
            return resultado_base

        if rsi_1d > 0 and rsi_1d < RSI_1D_MIN:
            resultado_base['razon_no'] = (
                f"RSI 1d {rsi_1d:.1f} < {RSI_1D_MIN} (posible downtrend severo — evitar)"
            )
            return resultado_base

        # ---- 4. Coordinacion con futuros ----
        score, detalle = self._evaluar_coordinacion(
            rsi_4h, rsi_1h, umbral_rsi_1h, posiciones_futuros, estado_mtf_ui
        )
        resultado_base['score_coord']   = score
        resultado_base['detalle_coord'] = detalle

        if score < SCORE_MINIMO_COORDINACION:
            resultado_base['razon_no'] = (
                f"Score coordinacion {score}/{SCORE_MINIMO_COORDINACION} insuficiente: "
                + " | ".join(detalle)
            )
            return resultado_base

        # ---- 5. Decision de compra ----
        resultado_base['comprar']   = True
        resultado_base['usdt_pct']  = PCTS_POR_TRAMO[tramo_detectado - 1]
        resultado_base['razon_no']  = ''
        return resultado_base

    # -------------------------------------------------------------------------
    # LOGICA DE OBJETIVOS (para el coordinador)
    # -------------------------------------------------------------------------

    def evaluar_salidas(self, resumen: dict, precio_actual: float) -> Dict[str, Any]:
        """
        Evalua si se deben ejecutar TP1, TP2 o SL sobre la posicion abierta.

        Args:
            resumen      : dict de GestorCarteraSpot.obtener_resumen_posicion()
            precio_actual: precio spot actual

        Returns:
            dict con 'accion': 'TP1' | 'TP2' | 'SL' | 'TRAILING_BE' | None
        """
        if not resumen.get('abierta'):
            return {'accion': None}

        precio_prom = resumen['precio_prom']
        tp1_ok      = resumen['tp1_ok']
        tp2_ok      = resumen['tp2_ok']
        precio_sl   = resumen['precio_sl']
        precio_tp1  = resumen['precio_tp1']
        precio_tp2  = resumen['precio_tp2']

        # Stop loss duro (prioridad maxima)
        if precio_actual <= precio_sl:
            return {
                'accion':       'SL',
                'precio':       precio_actual,
                'cantidad_pct': 1.0,   # Vender todo
                'detalle':      f"SL activado: {precio_actual:.4f} <= {precio_sl:.4f}",
            }

        # TP2 (40% de la posicion)
        if not tp2_ok and precio_actual >= precio_tp2:
            return {
                'accion':       'TP2',
                'precio':       precio_actual,
                'cantidad_pct': 0.40,
                'detalle':      f"TP2 alcanzado: {precio_actual:.4f} >= {precio_tp2:.4f}",
            }

        # TP1 (40% de la posicion)
        if not tp1_ok and precio_actual >= precio_tp1:
            return {
                'accion':       'TP1',
                'precio':       precio_actual,
                'cantidad_pct': 0.40,
                'detalle':      f"TP1 alcanzado: {precio_actual:.4f} >= {precio_tp1:.4f}",
            }

        # Trailing breakeven: si TP2 ya ejecutado y precio cae de vuelta al prom
        if tp2_ok and precio_actual <= precio_prom:
            return {
                'accion':       'TRAILING_BE',
                'precio':       precio_actual,
                'cantidad_pct': 1.0,
                'detalle':      f"Trailing BE: precio {precio_actual:.4f} volvio a entrada {precio_prom:.4f}",
            }

        return {'accion': None}

    # -------------------------------------------------------------------------
    # HELPERS INTERNOS
    # -------------------------------------------------------------------------

    def _detectar_tramo(self, caida_pct: float, tramos_activos: int) -> Optional[int]:
        """
        Determina a que tramo corresponde la caida actual.
        Solo activa el siguiente tramo no activado.
        Retorna None si no hay tramo aplicable.
        """
        tramo_siguiente = tramos_activos + 1   # El proximo tramo a activar

        if tramo_siguiente > len(CAIDA_TRAMO):
            return None  # Ya tenemos todos los tramos activados

        # La caida debe superar el umbral del tramo esperado
        umbral = CAIDA_TRAMO[tramo_siguiente - 1]
        if caida_pct >= umbral:
            return tramo_siguiente

        return None

    def _leer_rsi(self, estado_mtf_ui: dict, tf: str) -> float:
        """Lee el RSI actual de un timeframe desde el estado_ui del orquestador."""
        try:
            return float(estado_mtf_ui.get(tf, {}).get('rsi', [0, 0])[1])
        except Exception:
            return 0.0

    def _evaluar_coordinacion(self, rsi_4h: float, rsi_1h: float,
                               umbral_1h: float, posiciones_futuros: list,
                               estado_mtf_ui: dict):
        """
        Evalua los 3 criterios de coordinacion con futuros.

        Criterio A: RSI 4h en rango de caida tolerable (30-50)
        Criterio B: RSI 1h en sobrevendida tactica (< umbral del tramo)
        Criterio C: Futuros tiene posicion LONG activa O MTF 4h/1h alcista

        Returns:
            (score: int, detalle: list[str])
        """
        score = 0
        detalle = []

        # Criterio A: RSI 4h entre 28 y 50 (mercado en pullback, no en colapso)
        if 28 <= rsi_4h <= RSI_4H_MAX:
            score += 1
            detalle.append(f"A✔ RSI 4h={rsi_4h:.1f} en zona pullback (28-50)")
        else:
            detalle.append(f"A✘ RSI 4h={rsi_4h:.1f} fuera de zona (28-50)")

        # Criterio B: RSI 1h por debajo del umbral del tramo
        if rsi_1h > 0 and rsi_1h <= umbral_1h:
            score += 1
            detalle.append(f"B✔ RSI 1h={rsi_1h:.1f} <= umbral {umbral_1h}")
        else:
            detalle.append(f"B✘ RSI 1h={rsi_1h:.1f} > umbral {umbral_1h}")

        # Criterio C: Futuros LONG activo O tendencia alcista en 4h
        tiene_futuros_long = any(
            p.get('lado', '').upper() in ('LONG', 'BUY', 'COMPRA')
            for p in (posiciones_futuros or [])
        )
        tendencia_4h = estado_mtf_ui.get('4h', {}).get('trend', '')
        es_alcista_4h = 'Alcista' in str(tendencia_4h) or 'alcista' in str(tendencia_4h)

        if tiene_futuros_long:
            score += 1
            detalle.append("C✔ Futuros tiene posicion LONG activa")
        elif es_alcista_4h:
            score += 1
            detalle.append("C✔ MTF 4h con tendencia alcista")
        else:
            detalle.append("C✘ Sin confirmacion de futuros ni tendencia 4h alcista")

        return score, detalle

    # -------------------------------------------------------------------------
    # REPORTE DE ESTADO
    # -------------------------------------------------------------------------

    def generar_reporte(self, eval_result: dict, resumen_cartera: dict) -> str:
        """Genera texto de log/Telegram con el estado del cazador."""
        lineas = [f"🎯 CazadorCaidas — {datetime.now().strftime('%H:%M:%S')}"]

        if resumen_cartera.get('abierta'):
            r = resumen_cartera
            lineas.append(
                f"📦 Posicion: {r['n_tramos']} tramo(s) | "
                f"Prom {r['precio_prom']:.4f} | "
                f"P&L {r['pnl_pct']:+.2f}%"
            )

        caida = eval_result.get('caida_pct', 0)
        maximo = eval_result.get('maximo_72h', 0)
        lineas.append(f"📉 Caida actual: {caida:.2f}% desde max 72h ({maximo:.4f})")

        if eval_result.get('comprar'):
            lineas.append(f"✅ COMPRAR — Tramo {eval_result['tramo']} | Score {eval_result['score_coord']}/3")
        else:
            lineas.append(f"⏳ En espera: {eval_result.get('razon_no', '')}")

        for d in eval_result.get('detalle_coord', []):
            lineas.append(f"   {d}")

        return "\n".join(lineas)
