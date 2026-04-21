# =============================================================================
# NOMBRE: binance_ordenes_helper.py
# UBICACION: /dep_herramientas/
# OBJETIVO: Normalizar las diferencias entre el API regular de ordenes y el
#           API de algo/conditional orders de Binance Futures.
#
# CONTEXTO: Desde 2025-12-09 la libreria python-binance ruta automaticamente
# las ordenes condicionales (STOP_MARKET, TAKE_PROFIT_MARKET, etc.) al
# endpoint /fapi/v1/algoOrder. La respuesta usa campos diferentes:
#   - algoId        en vez de orderId
#   - triggerPrice  en vez de stopPrice
#   - totalQty      en vez de origQty
#   - algoStatus    en vez de status
#
# Este modulo expone funciones que normalizan los campos para que el
# resto del codigo pueda seguir usando los nombres clasicos.
# =============================================================================


def obtener_ordenes_proteccion(client, symbol):
    """
    Obtiene las ordenes de proteccion (SL/TP) abiertas para un symbol.
    Usa el endpoint de algo orders (conditional=True).

    Retorna: lista de dicts con campos normalizados:
        orderId, algoId, symbol, type, side, positionSide,
        stopPrice, origQty, price, status, _es_algo
    """
    try:
        raw = client.futures_get_open_orders(symbol=symbol, conditional=True)
    except Exception:
        return []

    # El endpoint puede devolver {"orders": [...]} o una lista directa
    if isinstance(raw, dict):
        raw = raw.get("orders", [])
    if not isinstance(raw, list):
        return []

    resultado = []
    for o in raw:
        algo_id = o.get("algoId")
        norm = {
            "orderId": algo_id or o.get("orderId"),
            "algoId": algo_id,
            "symbol": o.get("symbol", ""),
            "type": o.get("type") or o.get("orderType") or "",
            "side": o.get("side", ""),
            "positionSide": o.get("positionSide", ""),
            "stopPrice": str(o.get("triggerPrice") or o.get("stopPrice") or "0"),
            "origQty": str(
                o.get("totalQty") or o.get("origQty") or o.get("quantity") or "0"
            ),
            "price": str(o.get("price", "0")),
            "status": o.get("algoStatus") or o.get("status") or "",
            "_es_algo": True,
        }
        resultado.append(norm)
    return resultado


def cancelar_orden_proteccion(client, symbol, order_id):
    """
    Cancela una orden de proteccion (algo order) usando algoId.
    Tambien acepta un dict normalizado con key 'orderId' o 'algoId'.
    """
    if isinstance(order_id, dict):
        oid = order_id.get("algoId") or order_id.get("orderId")
    else:
        oid = order_id
    return client.futures_cancel_order(symbol=symbol, algoId=oid)


def extraer_id_orden_respuesta(respuesta):
    """
    Extrae el ID de la orden de la respuesta de futures_create_order.
    Para ordenes regulares devuelve orderId.
    Para algo orders (STOP_MARKET, TAKE_PROFIT_MARKET) devuelve algoId.
    """
    if not respuesta:
        return None
    return respuesta.get("algoId") or respuesta.get("orderId")


def obtener_todas_ordenes(client, symbol):
    """
    Obtiene TODAS las ordenes abiertas (regulares + condicionales).
    Util para scripts de gestion que necesitan ver todo el libro.

    Las ordenes condicionales se normalizan con los campos clasicos.
    Las regulares se devuelven tal cual.
    """
    regulares = []
    try:
        regulares = client.futures_get_open_orders(symbol=symbol)
        if not isinstance(regulares, list):
            regulares = []
        for o in regulares:
            o["_es_algo"] = False
    except Exception:
        pass

    condicionales = obtener_ordenes_proteccion(client, symbol)

    return regulares + condicionales
