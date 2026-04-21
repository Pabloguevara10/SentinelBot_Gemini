# Modulo: trailing_stop_dinamico.py - Pertenece a dep_control
# Refactor Pilar 1+3:
#   - Lee posiciones desde el registro SQLite local (no consulta Binance cada ciclo)
#   - Modifica SL via ModificadorOrdenesSeguro (nuevo SL ANTES de cancelar viejo)
#   - Usa API de algo orders para SL/TP (post 2025-12 Binance migration)

from dep_herramientas.binance_ordenes_helper import (
    obtener_ordenes_proteccion,
    cancelar_orden_proteccion,
)


class ControladorDinamico:
    def __init__(self, conexion_exchange, disparador, gestor_cupos,
                 gestor_registro=None, modificador_seguro=None, bitacora=None):
        self.conexion = conexion_exchange
        self.client = self.conexion.client
        self.disparador = disparador
        self.gestor_cupos = gestor_cupos
        self.registro = gestor_registro
        self.modificador = modificador_seguro
        self.bitacora = bitacora

        # Parametros dinamicos extraidos de la logica de Sentinel_Pro
        self.be_activation_pct = 0.015  # Activa Break Even al 1.5% de ganancia
        self.be_profit_pct = 0.005      # Asegura un 0.5% minimo
        self.trailing_dist_pct = 0.01   # Persigue el precio a un 1% de distancia

        # Estado de trailing por posicion: evita re-colocar SL identicos cada ciclo.
        # Clave: (symbol, side) → dict con info del ultimo SL colocado.
        self._estado_trailing = {}

    def auditar_posiciones(self, symbol="AAVEUSDT", price_precision=3, mark_price=None):
        """
        Revisa todas las posiciones abiertas y ajusta los Stop Loss si el precio avanza a favor.
        Lee del registro SQLite local cuando esta disponible (Pilar 1).
        Fix 3: Valida cantidad contra Binance para evitar lotes fantasma.
        """
        try:
            posiciones = self._obtener_posiciones(symbol)
            if mark_price is None:
                ticker = self.client.futures_symbol_ticker(symbol=symbol)
                mark_price = float(ticker["price"])

            # Fix 3: Obtener cantidades reales desde Binance para validar
            # contra SQLite y evitar lotes fantasma (stale quantities).
            cantidades_reales = {}
            try:
                pos_binance = self.client.futures_position_information(symbol=symbol)
                for pb in pos_binance:
                    amt = float(pb.get("positionAmt", 0))
                    if amt != 0:
                        ps = "LONG" if amt > 0 else "SHORT"
                        cantidades_reales[ps] = abs(amt)
            except Exception:
                pass  # Si falla, se usa la cantidad de SQLite como fallback

            # Detectar posiciones activas para limpiar estado de las cerradas
            posiciones_vivas = set()

            for pos in posiciones:
                cantidad_abierta = pos["cantidad"] if isinstance(pos, dict) else float(pos.get("positionAmt", 0))
                if cantidad_abierta == 0:
                    continue

                entry_price = pos["precio_entrada"] if "precio_entrada" in pos else float(pos.get("entryPrice", 0))
                side = pos.get("direccion") or ("LONG" if cantidad_abierta > 0 else "SHORT")

                # Fix 3: Usar cantidad REAL de Binance si disponible.
                # Evita lotes fantasma arrastrados de posiciones anteriores en SQLite.
                if side in cantidades_reales:
                    cantidad_abierta = cantidades_reales[side]
                elif side not in cantidades_reales and cantidades_reales:
                    # Binance dice que no hay posicion en esta direccion → skip
                    continue

                pos_key = (symbol, side)
                posiciones_vivas.add(pos_key)

                if entry_price == 0:
                    continue

                # Calcular rentabilidad actual
                if side == "LONG":
                    pnl_pct = (mark_price - entry_price) / entry_price
                else:
                    pnl_pct = (entry_price - mark_price) / entry_price

                estado = self._estado_trailing.get(pos_key, {})

                # 1. Logica de Break Even
                if pnl_pct >= self.be_activation_pct:
                    if not estado.get("be_activado"):
                        nuevo_sl = entry_price * (1 + self.be_profit_pct) if side == "LONG" else entry_price * (1 - self.be_profit_pct)
                        # Fix 2: Marcar ANTES de ejecutar. Si _actualizar_stop_loss falla,
                        # la posicion sigue protegida por el SL original. Marcar despues
                        # causaba un loop infinito de reintentos cada 5s.
                        self._estado_trailing[pos_key] = {
                            "be_activado": True,
                            "ultimo_sl": round(nuevo_sl, price_precision),
                        }
                        self._actualizar_stop_loss(symbol, side, abs(cantidad_abierta), nuevo_sl,
                                                    price_precision, "BREAK EVEN", pos)
                        self._marcar_orden_protegida(entry_price)

                # 2. Logica de Trailing Stop (solo si ya paso BE)
                if pnl_pct > (self.be_activation_pct + 0.01) and estado.get("be_activado"):
                    if side == "LONG":
                        trailing_sl = mark_price * (1 - self.trailing_dist_pct)
                    else:
                        trailing_sl = mark_price * (1 + self.trailing_dist_pct)

                    trailing_sl_rounded = round(trailing_sl, price_precision)
                    ultimo_sl = estado.get("ultimo_sl", 0)

                    # Solo actualizar si el nuevo SL es MEJOR que el anterior
                    # LONG: nuevo SL debe ser mayor (subir el piso)
                    # SHORT: nuevo SL debe ser menor (bajar el techo)
                    sl_mejora = (side == "LONG" and trailing_sl_rounded > ultimo_sl) or \
                                (side == "SHORT" and trailing_sl_rounded < ultimo_sl)

                    if sl_mejora:
                        # Fix 2: Marcar ANTES para evitar spam si falla la llamada
                        self._estado_trailing[pos_key]["ultimo_sl"] = trailing_sl_rounded
                        self._actualizar_stop_loss(symbol, side, abs(cantidad_abierta), trailing_sl,
                                                    price_precision, "TRAILING STOP", pos)

            # Limpiar estado de posiciones que ya cerraron
            for key in list(self._estado_trailing.keys()):
                if key not in posiciones_vivas:
                    del self._estado_trailing[key]

        except Exception as e:
            if self.bitacora:
                self.bitacora.registrar_error("Control_Trailing", f"Error auditando posiciones: {e}")

    def _obtener_posiciones(self, symbol):
        """Pilar 1: lee del registro SQLite si esta disponible. Fallback a Binance."""
        if self.registro is not None:
            return self.registro.obtener_posiciones_abiertas(symbol)
        return self.client.futures_position_information(symbol=symbol)

    def _actualizar_stop_loss(self, symbol, side_posicion, cantidad, nuevo_precio_sl,
                              precision, tipo, pos):
        """
        PILAR 3: Coloca el nuevo SL ANTES de cancelar el anterior.
        Si esta disponible el ModificadorOrdenesSeguro, delega ahi (con reintentos).
        """
        sl_redondeado = self.disparador.redondear_precision(nuevo_precio_sl, precision)
        side_orden = "SELL" if side_posicion == "LONG" else "BUY"
        position_side = "LONG" if side_posicion == "LONG" else "SHORT"

        # Buscar TODAS las ordenes SL anteriores en Binance para cancelarlas
        # despues de colocar la nueva (Pilar 3: nunca desproteger).
        # NOTA: Desde 2025-12, SL/TP son algo orders con algoId (no orderId).
        ids_sl_a_cancelar = []
        id_orden_anterior_binance = None
        id_orden_anterior_local = None
        id_posicion_local = pos.get("id_local") if isinstance(pos, dict) else None

        # Consultar ordenes condicionales/algo (fuente de verdad para SL/TP)
        try:
            ordenes_abiertas = obtener_ordenes_proteccion(self.client, symbol)
            for o in ordenes_abiertas:
                if (str(o.get("type", "")).upper() == "STOP_MARKET" and
                        str(o.get("positionSide", "")).upper() == position_side.upper() and
                        str(o.get("side", "")).upper() == side_orden.upper()):
                    ids_sl_a_cancelar.append(str(o["orderId"]))
            if ids_sl_a_cancelar:
                id_orden_anterior_binance = ids_sl_a_cancelar[-1]
                if self.bitacora:
                    self.bitacora.registrar_diagnostico(
                        "Control_Trailing",
                        f"SL existentes en Binance (algo): {len(ids_sl_a_cancelar)} ordenes"
                    )
        except Exception as e:
            if self.bitacora:
                self.bitacora.registrar_error(
                    "Control_Trailing",
                    f"No se pudieron leer ordenes abiertas: {e}"
                )

        # Si no tenemos modificador seguro, no podemos respetar el Pilar 3.
        if self.modificador is None:
            if self.bitacora:
                self.bitacora.registrar_error(
                    "Control_Trailing",
                    "ModificadorOrdenesSeguro no inyectado. Omitiendo actualizacion "
                    "de SL para no exponer la posicion."
                )
            return

        # Colocar la nueva orden via modificador (solo pasa 1 id_anterior; el
        # modificador cancela esa). Las demas las limpiamos nosotros despues.
        resultado = self.modificador.reemplazar_orden_proteccion(
            symbol=symbol,
            position_side=position_side,
            side_orden=side_orden,
            tipo_orden="STOP_MARKET",
            nuevo_stop_price=sl_redondeado,
            cantidad=cantidad,
            id_orden_anterior_binance=id_orden_anterior_binance,
            id_orden_anterior_local=id_orden_anterior_local,
            id_posicion_local=id_posicion_local,
            descripcion=tipo,
        )

        if resultado["ok"]:
            if self.bitacora:
                self.bitacora.registrar_operacion(
                    "ACTIVAR_TRAILING" if "TRAILING" in tipo else "ACTIVAR_BE",
                    symbol, side_orden, cantidad, sl_redondeado, tipo
                )

            # Limpiar TODAS las ordenes SL viejas que no son la nueva
            id_nueva = resultado.get("id_nueva_binance")
            ids_a_limpiar = [oid for oid in ids_sl_a_cancelar if oid != id_nueva and oid != id_orden_anterior_binance]
            if ids_a_limpiar:
                if self.bitacora:
                    self.bitacora.registrar_diagnostico(
                        "Control_Trailing",
                        f"Limpiando {len(ids_a_limpiar)} ordenes SL huerfanas (algo)"
                    )
                for oid in ids_a_limpiar:
                    try:
                        cancelar_orden_proteccion(self.client, symbol, oid)
                    except Exception:
                        pass  # No critico: la posicion ya tiene su nuevo SL

            if resultado.get("limpieza_pendiente") and self.bitacora:
                self.bitacora.registrar_diagnostico(
                    "Control_Trailing",
                    "Posicion protegida por DOS SL temporalmente; limpieza pendiente."
                )

    def _marcar_orden_protegida(self, entry_price):
        for orden in self.gestor_cupos.posiciones_activas:
            if abs(orden['entry_price'] - entry_price) < 0.001 and not orden.get('protegida'):
                orden['protegida'] = True
                if self.bitacora:
                    self.bitacora.registrar_actividad(
                        "Control_Trailing",
                        "Riesgo liberado. El Gestor de Cupos permite nueva entrada."
                    )
