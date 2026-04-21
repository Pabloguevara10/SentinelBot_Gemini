# =============================================================================
# NOMBRE: ejecutor_spot.py
# UBICACION: /dep_spot/
# OBJETIVO: Ejecuta ordenes en el mercado SPOT de Binance.
#           Encapsula toda la comunicacion con la API spot para que el resto
#           del departamento no dependa de los detalles del exchange.
#
# ORDENES SOPORTADAS:
#   - Compra a mercado (entrada al precio actual)
#   - Venta limit (toma de ganancia parcial)
#   - OCO sell (Stop-Loss + Take-Profit en una sola orden combinada)
#   - Cancelacion de ordenes abiertas
#
# DRY-RUN:
#   Cuando dry_run=True las ordenes se simulan localmente sin enviarlas.
#   Util para testnet de futuros (que no admite endpoints spot) y para
#   validar la logica antes de activar capital real.
# =============================================================================

import time
import math
import random
from datetime import datetime
from typing import Optional

from dep_spot.config_spot import TIMEOUT_ORDEN_SEG, DRY_RUN_DEFECTO


class EjecutorSpot:
    """
    Interfaz unica para ejecutar ordenes en el mercado spot de Binance.

    Args:
        client   : Instancia de binance.Client (la misma que usa futuros)
        bitacora : BitacoraCentral para registro de eventos
        dry_run  : Si True, simula ordenes sin enviarlas al exchange
    """

    def __init__(self, client, bitacora=None, dry_run: bool = DRY_RUN_DEFECTO):
        self.client   = client
        self.bitacora = bitacora
        self.dry_run  = dry_run
        self._contador_dry = 1000000  # IDs simulados para dry-run

        modo = "DRY-RUN (simulacion)" if dry_run else "REAL (spot Binance)"
        self._log(f"EjecutorSpot iniciado en modo {modo}")

    # -------------------------------------------------------------------------
    # INFORMACION DE MERCADO
    # -------------------------------------------------------------------------

    def obtener_precio_actual(self, symbol: str) -> float:
        """Precio spot actual del par (bid/ask medio)."""
        try:
            ticker = self.client.get_symbol_ticker(symbol=symbol)
            return float(ticker['price'])
        except Exception as e:
            self._log(f"ERROR obteniendo precio spot {symbol}: {e}", error=True)
            return 0.0

    def obtener_info_simbolo(self, symbol: str) -> dict:
        """
        Retorna filtros del simbolo spot: step_size (precision cantidad),
        min_qty, min_notional (valor minimo en USDT).
        """
        try:
            info = self.client.get_symbol_info(symbol)
            filtros = {f['filterType']: f for f in info['filters']}
            step   = float(filtros['LOT_SIZE']['stepSize'])
            minqty = float(filtros['LOT_SIZE']['minQty'])
            minval = float(filtros.get('MIN_NOTIONAL', {}).get('minNotional', 10.0))
            tick   = float(filtros['PRICE_FILTER']['tickSize'])
            return {
                'step_size':    step,
                'min_qty':      minqty,
                'min_notional': minval,
                'tick_size':    tick,
                'base_asset':   info['baseAsset'],
                'quote_asset':  info['quoteAsset'],
            }
        except Exception as e:
            self._log(f"ERROR obteniendo info simbolo {symbol}: {e}", error=True)
            return {'step_size': 0.001, 'min_qty': 0.001,
                    'min_notional': 10.0, 'tick_size': 0.0001,
                    'base_asset': symbol[:-4], 'quote_asset': 'USDT'}

    def ajustar_cantidad(self, cantidad: float, step_size: float) -> float:
        """Redondea la cantidad al step_size valido del par."""
        if step_size <= 0:
            return cantidad
        precision = max(0, -int(math.floor(math.log10(step_size))))
        factor = 10 ** precision
        return math.floor(cantidad * factor) / factor

    def ajustar_precio(self, precio: float, tick_size: float) -> float:
        """Redondea el precio al tick_size valido del par."""
        if tick_size <= 0:
            return round(precio, 8)
        precision = max(0, -int(math.floor(math.log10(tick_size))))
        factor = 10 ** precision
        return round(round(precio / tick_size) * tick_size, precision)

    # -------------------------------------------------------------------------
    # COMPRA A MERCADO
    # -------------------------------------------------------------------------

    def comprar_mercado(self, symbol: str, usdt_a_gastar: float) -> Optional[dict]:
        """
        Compra a mercado gastando `usdt_a_gastar` USDT.
        Calcula la cantidad base automaticamente a partir del precio actual.

        Returns:
            dict con {orden_id, cantidad, precio_promedio, usdt_gastado, timestamp}
            None si falla o DRY-RUN
        """
        precio = self.obtener_precio_actual(symbol)
        if precio <= 0:
            self._log(f"ERROR: precio spot {symbol} invalido ({precio})", error=True)
            return None

        info     = self.obtener_info_simbolo(symbol)
        cantidad = self.ajustar_cantidad(usdt_a_gastar / precio, info['step_size'])

        if cantidad < info['min_qty']:
            self._log(f"WARN: cantidad {cantidad} < min_qty {info['min_qty']} para {symbol}")
            return None

        if cantidad * precio < info['min_notional']:
            self._log(f"WARN: notional {cantidad*precio:.2f} < min {info['min_notional']} USDT")
            return None

        if self.dry_run:
            return self._simular_compra(symbol, cantidad, precio, usdt_a_gastar)

        try:
            orden = self.client.create_order(
                symbol    = symbol,
                side      = 'BUY',
                type      = 'MARKET',
                quantity  = cantidad,
            )
            precio_prom = float(orden.get('cummulativeQuoteQty', usdt_a_gastar)) / float(orden.get('executedQty', cantidad))
            resultado = {
                'orden_id':       str(orden['orderId']),
                'cantidad':       float(orden.get('executedQty', cantidad)),
                'precio_promedio': round(precio_prom, 8),
                'usdt_gastado':   float(orden.get('cummulativeQuoteQty', usdt_a_gastar)),
                'timestamp':      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'estado':         orden.get('status', 'FILLED'),
            }
            self._log(f"COMPRA SPOT {symbol}: {resultado['cantidad']:.4f} @ {resultado['precio_promedio']:.4f} USDT")
            return resultado

        except Exception as e:
            self._log(f"ERROR comprando {symbol}: {e}", error=True)
            return None

    # -------------------------------------------------------------------------
    # VENTA PARCIAL LIMIT
    # -------------------------------------------------------------------------

    def vender_limit(self, symbol: str, cantidad: float, precio_objetivo: float) -> Optional[dict]:
        """
        Coloca una orden de venta limit para tomar ganancia parcial.
        Usada para TP1 y TP2.
        """
        info     = self.obtener_info_simbolo(symbol)
        cantidad = self.ajustar_cantidad(cantidad, info['step_size'])
        precio   = self.ajustar_precio(precio_objetivo, info['tick_size'])

        if cantidad < info['min_qty']:
            self._log(f"WARN: cantidad venta {cantidad} < min_qty {info['min_qty']}")
            return None

        if self.dry_run:
            return self._simular_venta(symbol, cantidad, precio, 'LIMIT')

        try:
            orden = self.client.create_order(
                symbol    = symbol,
                side      = 'SELL',
                type      = 'LIMIT',
                timeInForce = 'GTC',
                quantity  = cantidad,
                price     = str(precio),
            )
            self._log(f"VENTA LIMIT {symbol}: {cantidad:.4f} @ {precio:.4f} USDT")
            return {
                'orden_id':  str(orden['orderId']),
                'cantidad':  cantidad,
                'precio':    precio,
                'tipo':      'LIMIT',
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            self._log(f"ERROR venta limit {symbol}: {e}", error=True)
            return None

    # -------------------------------------------------------------------------
    # VENTA A MERCADO (stop loss o cierre manual)
    # -------------------------------------------------------------------------

    def vender_mercado(self, symbol: str, cantidad: float, razon: str = "SL") -> Optional[dict]:
        """
        Vende a mercado. Usado para stop-loss y cierre manual.
        """
        info     = self.obtener_info_simbolo(symbol)
        cantidad = self.ajustar_cantidad(cantidad, info['step_size'])

        if cantidad < info['min_qty']:
            self._log(f"WARN: cantidad SL {cantidad} < min_qty {info['min_qty']}")
            return None

        if self.dry_run:
            precio = self.obtener_precio_actual(symbol)
            return self._simular_venta(symbol, cantidad, precio, razon)

        try:
            orden = self.client.create_order(
                symbol   = symbol,
                side     = 'SELL',
                type     = 'MARKET',
                quantity = cantidad,
            )
            precio_prom = float(orden.get('cummulativeQuoteQty', 0)) / max(float(orden.get('executedQty', cantidad)), 1e-9)
            self._log(f"VENTA MERCADO {symbol} [{razon}]: {cantidad:.4f} @ {precio_prom:.4f}")
            return {
                'orden_id':       str(orden['orderId']),
                'cantidad':       float(orden.get('executedQty', cantidad)),
                'precio_promedio': round(precio_prom, 8),
                'usdt_recibidos': float(orden.get('cummulativeQuoteQty', 0)),
                'razon':          razon,
                'timestamp':      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            self._log(f"ERROR venta mercado {symbol} [{razon}]: {e}", error=True)
            return None

    # -------------------------------------------------------------------------
    # CANCELAR ORDEN
    # -------------------------------------------------------------------------

    def cancelar_orden(self, symbol: str, orden_id: str) -> bool:
        """Cancela una orden spot abierta. Retorna True si tuvo exito."""
        if self.dry_run:
            self._log(f"[DRY-RUN] Cancelar orden {orden_id}")
            return True
        try:
            self.client.cancel_order(symbol=symbol, orderId=int(orden_id))
            self._log(f"Orden {orden_id} cancelada ({symbol})")
            return True
        except Exception as e:
            self._log(f"ERROR cancelando orden {orden_id}: {e}", error=True)
            return False

    def cancelar_todas_ordenes(self, symbol: str) -> int:
        """Cancela todas las ordenes spot abiertas del simbolo. Retorna cantidad cancelada."""
        if self.dry_run:
            return 0
        try:
            abiertas = self.client.get_open_orders(symbol=symbol)
            canceladas = 0
            for o in abiertas:
                if self.cancelar_orden(symbol, str(o['orderId'])):
                    canceladas += 1
                time.sleep(0.2)
            return canceladas
        except Exception as e:
            self._log(f"ERROR cancelando ordenes {symbol}: {e}", error=True)
            return 0

    # -------------------------------------------------------------------------
    # VERIFICAR ESTADO DE ORDEN
    # -------------------------------------------------------------------------

    def verificar_orden(self, symbol: str, orden_id: str) -> Optional[str]:
        """
        Retorna el estado de la orden: 'FILLED', 'PARTIALLY_FILLED',
        'CANCELED', 'NEW', None si no se pudo consultar.
        """
        if self.dry_run:
            return 'FILLED'
        try:
            orden = self.client.get_order(symbol=symbol, orderId=int(orden_id))
            return orden.get('status')
        except Exception as e:
            self._log(f"ERROR verificando orden {orden_id}: {e}", error=True)
            return None

    # -------------------------------------------------------------------------
    # SIMULACION DRY-RUN
    # -------------------------------------------------------------------------

    def _simular_compra(self, symbol, cantidad, precio, usdt) -> dict:
        oid = str(self._contador_dry)
        self._contador_dry += 1
        self._log(f"[DRY-RUN] COMPRA {symbol}: {cantidad:.4f} @ {precio:.4f} ({usdt:.2f} USDT)")
        return {
            'orden_id':       oid,
            'cantidad':       cantidad,
            'precio_promedio': precio,
            'usdt_gastado':   usdt,
            'timestamp':      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'estado':         'FILLED_SIMULADO',
            'dry_run':        True,
        }

    def _simular_venta(self, symbol, cantidad, precio, tipo) -> dict:
        oid = str(self._contador_dry)
        self._contador_dry += 1
        usdt = cantidad * precio
        self._log(f"[DRY-RUN] VENTA {tipo} {symbol}: {cantidad:.4f} @ {precio:.4f} ({usdt:.2f} USDT)")
        return {
            'orden_id':        oid,
            'cantidad':        cantidad,
            'precio':          precio,
            'precio_promedio': precio,
            'usdt_recibidos':  usdt,
            'tipo':            tipo,
            'timestamp':       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'dry_run':         True,
        }

    # -------------------------------------------------------------------------
    # LOGGING
    # -------------------------------------------------------------------------

    def _log(self, msg: str, error: bool = False):
        hora = datetime.now().strftime("%H:%M:%S")
        prefijo = "[EjecutorSpot]"
        print(f"[{hora}] {prefijo} {msg}")
        if self.bitacora:
            try:
                if error:
                    self.bitacora.registrar_error("EjecutorSpot", msg)
                else:
                    self.bitacora.registrar_actividad("EjecutorSpot", msg)
            except Exception:
                pass
