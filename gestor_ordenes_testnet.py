# =============================================================================
# NOMBRE: gestor_ordenes_testnet.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: Escanear, listar y eliminar selectivamente ordenes abiertas
#           en Binance Testnet sin interferir con el bot en produccion.
#
# TERMINAL DEDICADO (T6):
#   cd <worktree>
#   python -X utf8 gestor_ordenes_testnet.py
#
# COMANDOS DISPONIBLES:
#   l          — Listar todas las ordenes abiertas con su ID
#   l AAVE     — Listar solo las de ese simbolo
#   l pos      — Listar posiciones abiertas
#   d <ID>     — Eliminar una orden por ID (ej: d 123456)
#   d <ID> <ID> — Eliminar multiples (ej: d 111 222 333)
#   D <SYM>    — Eliminar TODAS las ordenes de un simbolo (pide confirmacion)
#   DD         — Eliminar ABSOLUTAMENTE TODAS (pide doble confirmacion)
#   q          — Salir
# =============================================================================

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Buscar .env subiendo desde el directorio actual
_buscar = _THIS_DIR
for _ in range(6):
    _env_path = os.path.join(_buscar, ".env")
    if os.path.isfile(_env_path):
        from dotenv import load_dotenv
        load_dotenv(_env_path)
        break
    _buscar = os.path.dirname(_buscar)

def _limpiar(val):
    return val.strip().strip("'\"").strip() if val else ""

API_KEY    = _limpiar(os.getenv("BINANCE_API_KEY_TESTNET"))
API_SECRET = _limpiar(os.getenv("BINANCE_API_SECRET_TESTNET"))

if not API_KEY or not API_SECRET:
    print("ERROR: No se encontraron BINANCE_API_KEY_TESTNET / BINANCE_API_SECRET_TESTNET en .env")
    sys.exit(1)

from binance.client import Client
from dep_herramientas.binance_ordenes_helper import (
    obtener_ordenes_proteccion,
    cancelar_orden_proteccion,
    obtener_todas_ordenes,
)

client = Client(API_KEY, API_SECRET, testnet=True)

# =============================================================================
# COLORES ANSI (sin dependencias externas)
# =============================================================================
R  = "\033[91m"   # rojo
G  = "\033[92m"   # verde
Y  = "\033[93m"   # amarillo
B  = "\033[94m"   # azul
M  = "\033[95m"   # magenta
C  = "\033[96m"   # cyan
W  = "\033[97m"   # blanco
DIM = "\033[2m"
RST = "\033[0m"
BOLD = "\033[1m"

TIPO_COLOR = {
    "STOP_MARKET":        R,
    "TAKE_PROFIT_MARKET": G,
    "LIMIT":              Y,
    "MARKET":             C,
    "TRAILING_STOP_MARKET": M,
}

LADO_COLOR = {"BUY": G, "SELL": R}

# Simbolos que el bot opera (el testnet no soporta listar sin symbol)
SIMBOLOS_ACTIVOS = ["AAVEUSDT", "BTCUSDT", "ETHUSDT"]

# =============================================================================
# FUNCIONES DE CONSULTA
# =============================================================================
def obtener_ordenes(symbol=None):
    """
    Devuelve lista de ordenes abiertas (regulares + condicionales/algo).
    Desde 2025-12 Binance ruta SL/TP al API de algo orders, por lo que
    se consultan AMBOS endpoints y se normalizan los campos.
    """
    try:
        if symbol:
            return obtener_todas_ordenes(client, symbol.upper())
        else:
            ordenes = []
            simbolos_a_consultar = set(SIMBOLOS_ACTIVOS)

            try:
                for p in client.futures_position_information():
                    sym = p.get("symbol", "")
                    if sym:
                        simbolos_a_consultar.add(sym)
            except Exception as e:
                print(f"{R}Error al consultar posiciones de la red: {e}{RST}")

            for sym in simbolos_a_consultar:
                try:
                    ordenes.extend(obtener_todas_ordenes(client, sym))
                except Exception as e:
                    print(f"{Y}Advertencia: No se pudieron obtener ordenes para {sym} -> {e}{RST}")

            def _sort_key(o):
                oid = o.get("orderId") or o.get("algoId") or 0
                try:
                    oid = int(oid)
                except (ValueError, TypeError):
                    oid = 0
                return (o.get("symbol", ""), oid)

            return sorted(ordenes, key=_sort_key)
    except Exception as e:
        print(f"{R}Error fatal al obtener ordenes: {e}{RST}")
        return []

def obtener_posiciones():
    """Devuelve posiciones con cantidad != 0."""
    try:
        datos = client.futures_position_information()
        return [p for p in datos if float(p.get("positionAmt", 0)) != 0]
    except Exception as e:
        print(f"{R}Error al obtener posiciones: {e}{RST}")
        return []

# =============================================================================
# FUNCIONES DE DISPLAY
# =============================================================================
def listar_ordenes(symbol=None):
    ordenes = obtener_ordenes(symbol)
    if not ordenes:
        print(f"{Y}No hay ordenes abiertas{' para ' + symbol.upper() if symbol else ''}.{RST}")
        return

    print(f"\n{BOLD}{C}{'─'*100}{RST}")
    print(f"{BOLD}{C}  {'#':>3}  {'ID Orden':>12}  {'Simbolo':<12}  {'Tipo':<22}  {'Lado':<5}  {'PosSide':<6}  {'Cantidad':>10}  {'Stop/Precio':>12}  {'API':<4}{RST}")
    print(f"{BOLD}{C}{'─'*100}{RST}")

    for i, o in enumerate(ordenes, 1):
        oid     = str(o.get("orderId") or o.get("algoId") or "?")
        sym     = o.get("symbol", "?")
        tipo    = o.get("type", "?") or "?"
        lado    = o.get("side", "?")
        ps      = o.get("positionSide", "BOTH")
        qty     = o.get("origQty") or o.get("quantity") or "?"
        stop    = o.get("stopPrice", "0")
        precio  = o.get("price", "0")
        es_algo = "ALGO" if o.get("_es_algo") else "REG"

        try:
            precio_display = stop if float(stop) > 0 else precio
        except (ValueError, TypeError):
            precio_display = "0"

        tc = TIPO_COLOR.get(tipo, W)
        lc = LADO_COLOR.get(lado, W)

        print(
            f"  {DIM}{i:>3}{RST}  "
            f"{BOLD}{Y}{oid:>12}{RST}  "
            f"{W}{sym:<12}{RST}  "
            f"{tc}{tipo:<22}{RST}  "
            f"{lc}{lado:<5}{RST}  "
            f"{M}{ps:<6}{RST}  "
            f"{W}{qty:>10}{RST}  "
            f"{C}{float(precio_display):>12.4f}{RST}  "
            f"{DIM}{es_algo:<4}{RST}"
        )

    print(f"{BOLD}{C}{'─'*100}{RST}")
    n_algo = sum(1 for o in ordenes if o.get("_es_algo"))
    n_reg  = len(ordenes) - n_algo
    print(f"{DIM}  Total: {len(ordenes)} ordenes ({n_algo} condicionales/algo + {n_reg} regulares){RST}\n")

def listar_posiciones():
    posiciones = obtener_posiciones()
    if not posiciones:
        print(f"{Y}No hay posiciones abiertas.{RST}")
        return

    print(f"\n{BOLD}{G}{'─'*90}{RST}")
    print(f"{BOLD}{G}  {'Simbolo':<12}  {'Direccion':<8}  {'Cantidad':>12}  {'Entry Price':>12}  {'PnL USDT':>12}  {'Liq Price':>12}{RST}")
    print(f"{BOLD}{G}{'─'*90}{RST}")

    for p in posiciones:
        sym   = p.get("symbol", "?")
        amt   = float(p.get("positionAmt", 0))
        entry = float(p.get("entryPrice", 0))
        pnl   = float(p.get("unRealizedProfit", 0))
        liq   = float(p.get("liquidationPrice", 0))
        side  = "LONG" if amt > 0 else "SHORT"
        sc    = G if side == "LONG" else R
        pc    = G if pnl >= 0 else R

        print(
            f"  {W}{sym:<12}{RST}  "
            f"{sc}{side:<8}{RST}  "
            f"{W}{abs(amt):>12.4f}{RST}  "
            f"{W}{entry:>12.4f}{RST}  "
            f"{pc}{pnl:>+12.4f}{RST}  "
            f"{Y}{liq:>12.4f}{RST}"
        )

    print(f"{BOLD}{G}{'─'*90}{RST}")
    print(f"{DIM}  Total: {len(posiciones)} posiciones abiertas{RST}\n")

# =============================================================================
# FUNCIONES DE CANCELACION
# =============================================================================
def cancelar_orden(order_id_str, symbol=None):
    """Cancela una orden por ID. Busca en ordenes regulares y condicionales."""
    oid = int(order_id_str)

    # Buscar la orden para saber su symbol y si es algo order
    sym = symbol
    es_algo = False
    if not sym:
        ordenes = obtener_ordenes()
        for o in ordenes:
            o_id = o.get("orderId") or o.get("algoId") or 0
            try:
                o_id = int(o_id)
            except (ValueError, TypeError):
                continue
            if o_id == oid:
                sym = o.get("symbol")
                es_algo = o.get("_es_algo", False)
                break
        if not sym:
            print(f"{R}ID {oid} no encontrado en ordenes abiertas.{RST}")
            return False

    try:
        if es_algo:
            result = cancelar_orden_proteccion(client, sym.upper(), oid)
        else:
            # Intentar primero como orden regular
            try:
                result = client.futures_cancel_order(symbol=sym.upper(), orderId=oid)
            except Exception:
                # Fallback: intentar como algo order
                result = cancelar_orden_proteccion(client, sym.upper(), oid)

        tipo = result.get("type") or result.get("algoType") or "?"
        stop = result.get("stopPrice") or result.get("triggerPrice") or "?"
        print(f"{G}✓ Orden {oid} ({sym}) cancelada. Tipo: {tipo} | Stop: {stop}{RST}")
        return True
    except Exception as e:
        print(f"{R}✗ Error cancelando {oid}: {e}{RST}")
        return False

def cancelar_todas_symbol(symbol):
    """Cancela TODAS las ordenes de un simbolo (regulares + condicionales)."""
    ordenes = obtener_ordenes(symbol)
    if not ordenes:
        print(f"{Y}No hay ordenes abiertas para {symbol.upper()}.{RST}")
        return

    listar_ordenes(symbol)
    confirm = input(f"{R}CONFIRMAR: Cancelar {len(ordenes)} ordenes de {symbol.upper()}? (escribe SI): {RST}").strip()
    if confirm != "SI":
        print(f"{Y}Cancelacion abortada.{RST}")
        return

    ok = err = 0
    # Cancelar ordenes regulares con endpoint masivo
    try:
        client.futures_cancel_all_open_orders(symbol=symbol.upper())
        print(f"  {G}✓ Ordenes regulares canceladas{RST}")
    except Exception as e:
        print(f"  {Y}(Sin ordenes regulares o error: {e}){RST}")

    # Cancelar ordenes condicionales/algo con endpoint masivo
    try:
        client.futures_cancel_all_open_orders(symbol=symbol.upper(), conditional=True)
        print(f"  {G}✓ Ordenes condicionales/algo canceladas{RST}")
    except Exception as e:
        print(f"  {Y}(Sin ordenes condicionales o error: {e}){RST}")

    # Verificar que quedo limpio
    restantes = obtener_ordenes(symbol)
    if not restantes:
        print(f"\n{G}✓ Todas las ordenes de {symbol.upper()} eliminadas exitosamente.{RST}\n")
    else:
        print(f"\n{Y}Quedan {len(restantes)} ordenes. Intentando cancelacion individual...{RST}")
        for o in restantes:
            oid = o.get("orderId") or o.get("algoId")
            try:
                if o.get("_es_algo"):
                    cancelar_orden_proteccion(client, symbol.upper(), oid)
                else:
                    client.futures_cancel_order(symbol=symbol.upper(), orderId=oid)
                print(f"  {G}✓ {oid} cancelada{RST}")
                ok += 1
            except Exception as e:
                print(f"  {R}✗ {oid}: {e}{RST}")
                err += 1
        if ok or err:
            print(f"\n{G}{ok} canceladas{RST} | {R}{err} errores{RST}\n")

def cancelar_absolutamente_todo():
    """Cancela TODAS las ordenes de TODOS los simbolos. Doble confirmacion."""
    ordenes = obtener_ordenes()
    if not ordenes:
        print(f"{Y}No hay ordenes abiertas.{RST}")
        return

    symbols = sorted(set(o.get("symbol", "") for o in ordenes if o.get("symbol")))
    print(f"\n{R}{BOLD}ATENCION: Se cancelaran TODAS las ordenes de {len(symbols)} simbolos:{RST}")
    print(f"  {', '.join(symbols)}")
    c1 = input(f"{R}Primera confirmacion (escribe BORRAR): {RST}").strip()
    if c1 != "BORRAR":
        print(f"{Y}Abortado.{RST}")
        return
    c2 = input(f"{R}Segunda confirmacion (escribe CONFIRMO): {RST}").strip()
    if c2 != "CONFIRMO":
        print(f"{Y}Abortado.{RST}")
        return

    ok = err = 0
    for sym in symbols:
        # Cancelar regulares
        try:
            client.futures_cancel_all_open_orders(symbol=sym)
            print(f"  {G}✓ Ordenes regulares de {sym} eliminadas{RST}")
            ok += 1
        except Exception as e:
            print(f"  {Y}(Regulares {sym}: {e}){RST}")
        # Cancelar condicionales/algo
        try:
            client.futures_cancel_all_open_orders(symbol=sym, conditional=True)
            print(f"  {G}✓ Ordenes condicionales de {sym} eliminadas{RST}")
            ok += 1
        except Exception as e:
            print(f"  {Y}(Condicionales {sym}: {e}){RST}")

    print(f"\n{G}{ok} lotes cancelados{RST} | {R}{err} errores{RST}\n")

# =============================================================================
# AYUDA
# =============================================================================
AYUDA = f"""
{BOLD}{C}═══════════════════════════════════════════════════════════════════════{RST}
{BOLD}  GESTOR DE ORDENES — BINANCE TESTNET{RST}
{BOLD}{C}═══════════════════════════════════════════════════════════════════════{RST}
  {Y}l{RST}             Listar todas las ordenes abiertas
  {Y}l AAVE{RST}        Listar ordenes de AAVEUSDT (o cualquier simbolo)
  {Y}l pos{RST}         Listar posiciones abiertas con PnL
  {Y}d 123456{RST}      Cancelar orden con ID 123456
  {Y}d 111 222 333{RST} Cancelar multiples IDs en un comando
  {Y}D AAVEUSDT{RST}    Cancelar TODAS las ordenes de un simbolo (confirmacion)
  {Y}DD{RST}            Cancelar ABSOLUTAMENTE TODAS las ordenes (doble confirm)
  {Y}h{RST}             Mostrar esta ayuda
  {Y}q{RST}             Salir
{BOLD}{C}═══════════════════════════════════════════════════════════════════════{RST}
"""

# =============================================================================
# BUCLE PRINCIPAL INTERACTIVO
# =============================================================================
def main():
    print(f"\n{BOLD}{C}Gestor de Ordenes Testnet — Conectando...{RST}")
    try:
        ping = client.futures_ping()
        print(f"{G}✓ Conexion a Binance Testnet OK{RST}")
    except Exception as e:
        print(f"{R}✗ No se pudo conectar: {e}{RST}")
        sys.exit(1)

    print(AYUDA)
    listar_ordenes()  # Mostrar automaticamente al arrancar

    while True:
        try:
            cmd = input(f"{BOLD}{B}> {RST}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Y}Saliendo...{RST}")
            break

        if not cmd:
            continue

        partes = cmd.split()
        accion = partes[0].lower()

        # --- Listar ---
        if accion == "l":
            if len(partes) > 1:
                arg = partes[1].lower()
                if arg == "pos":
                    listar_posiciones()
                else:
                    # Completar simbolo si no tiene USDT
                    sym = partes[1].upper()
                    if not sym.endswith("USDT") and not sym.endswith("BTC") and not sym.endswith("BUSD"):
                        sym += "USDT"
                    listar_ordenes(sym)
            else:
                listar_ordenes()

        # --- Cancelar selectivo (minuscula d) ---
        elif accion == "d":
            if len(partes) < 2:
                print(f"{Y}Uso: d <ID> [ID2 ID3 ...]{RST}")
            else:
                ids = partes[1:]
                for id_str in ids:
                    if not id_str.isdigit():
                        print(f"{Y}ID invalido: {id_str} — debe ser numerico{RST}")
                        continue
                    cancelar_orden(id_str)
                # Refrescar lista tras cancelar
                listar_ordenes()

        # --- Cancelar todas de un simbolo (mayuscula D) ---
        elif partes[0] == "D":
            if len(partes) < 2:
                print(f"{Y}Uso: D <SIMBOLO>  (ej: D AAVEUSDT){RST}")
            else:
                sym = partes[1].upper()
                if not sym.endswith("USDT"):
                    sym += "USDT"
                cancelar_todas_symbol(sym)

        # --- Cancelar todo (DD) ---
        elif partes[0] == "DD":
            cancelar_absolutamente_todo()

        # --- Ayuda ---
        elif accion in ("h", "help", "?", "ayuda"):
            print(AYUDA)

        # --- Salir ---
        elif accion in ("q", "quit", "exit", "salir"):
            print(f"{Y}Saliendo...{RST}")
            break

        else:
            print(f"{Y}Comando no reconocido: '{cmd}'. Escribe h para ayuda.{RST}")

if __name__ == "__main__":
    main()