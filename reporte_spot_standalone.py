#!/usr/bin/env python3
# =============================================================================
# NOMBRE: reporte_spot_standalone.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: Monitor de solo-lectura para el departamento spot.
#           Lee directamente de la SQLite de dep_spot (sin llamadas a Binance).
#           Se ejecuta en T8 para dar visibilidad del estado spot en tiempo real.
#
# USO:
#   python -X utf8 reporte_spot_standalone.py
#   python -X utf8 reporte_spot_standalone.py --symbol XRPUSDT
#   python -X utf8 reporte_spot_standalone.py --intervalo 15
# =============================================================================

import os
import sys
import time
import argparse
import sqlite3
from datetime import datetime
from glob import glob

# --- Resolver raiz del proyecto ---
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
for dep in ["dep_herramientas", "dep_spot"]:
    p = os.path.join(ROOT, dep)
    if os.path.exists(p):
        sys.path.insert(0, p)

# --- Colores ANSI ---
os.system("")   # Activa ANSI en Windows 10+
G = "\033[92m"; Y = "\033[93m"; C = "\033[96m"; R = "\033[91m"
W = "\033[97m"; DIM = "\033[2m"; RST = "\033[0m"; BOLD = "\033[1m"


def _resolver_simbolo(symbol_arg: str) -> str:
    if symbol_arg:
        return symbol_arg
    try:
        from dep_herramientas.gestor_simbolos import GestorSimbolos
        return GestorSimbolos().simbolo
    except Exception:
        return "AAVEUSDT"


def _encontrar_db(symbol: str) -> str:
    """Busca la DB spot mas reciente del simbolo."""
    # Buscar en registro/SYMBOL/ y en registro/ (legacy)
    for patron in [
        os.path.join(ROOT, "registro", symbol, "spot_*.db"),
        os.path.join(ROOT, "registro", "spot_*.db"),
    ]:
        dbs = sorted(glob(patron), reverse=True)
        if dbs:
            return dbs[0]
    return ""


def _leer_posiciones(db_path: str) -> list:
    try:
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        rows = con.execute("""
            SELECT * FROM posiciones_spot
            WHERE estado IN ('ABIERTA','PARCIAL')
            ORDER BY timestamp_entrada
        """).fetchall()
        con.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def _leer_eventos(db_path: str, n: int = 10) -> list:
    try:
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        rows = con.execute("""
            SELECT * FROM eventos_spot
            ORDER BY id DESC LIMIT ?
        """, (n,)).fetchall()
        con.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def _leer_pnl_mes(db_path: str) -> float:
    try:
        con = sqlite3.connect(db_path)
        row = con.execute("""
            SELECT COALESCE(SUM(CASE WHEN tipo LIKE 'VENTA%' OR tipo LIKE 'CIERRE%'
                                THEN usdt ELSE -usdt END), 0)
            FROM eventos_spot
        """).fetchone()
        con.close()
        return round(row[0], 4) if row else 0.0
    except Exception:
        return 0.0


def _imprimir_estado(symbol: str, db_path: str, intervalo: int):
    os.system("cls" if sys.platform == "win32" else "clear")

    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{BOLD}{C}{'═'*66}{RST}")
    print(f"{BOLD}  SPOT MONITOR — {symbol}{RST}  {DIM}{ahora}{RST}")
    print(f"{BOLD}{C}{'═'*66}{RST}")

    if not db_path or not os.path.exists(db_path):
        print(f"\n  {Y}Sin base de datos spot encontrada para {symbol}.{RST}")
        print(f"  {DIM}El departamento spot arranca automaticamente con el bot (T3).{RST}\n")
        return

    db_size = os.path.getsize(db_path) / 1024
    db_nombre = os.path.basename(db_path)
    print(f"  {DIM}DB: {db_nombre}  ({db_size:.1f} KB)  Refresco: {intervalo}s{RST}\n")

    # ---- Posiciones abiertas ----
    posiciones = _leer_posiciones(db_path)
    if not posiciones:
        print(f"  {W}Posiciones:{RST}  {DIM}Sin posicion activa.{RST}")
    else:
        total_usdt = sum(p['usdt_invertido'] for p in posiciones)
        total_qty  = sum(p['cantidad'] for p in posiciones)
        precio_prom = total_usdt / total_qty if total_qty > 0 else 0.0
        precio_actual = posiciones[-1].get('precio_actual', 0.0)
        pnl_pct = ((precio_actual - precio_prom) / precio_prom * 100) if precio_prom > 0 else 0.0
        pnl_color = G if pnl_pct >= 0 else R

        print(f"  {W}{BOLD}POSICION ABIERTA — {len(posiciones)} tramo(s){RST}")
        print(f"  {'─'*60}")

        from dep_spot.config_spot import TP1_PCT, TP2_PCT, SL_PCT
        tp1 = precio_prom * (1 + TP1_PCT)
        tp2 = precio_prom * (1 + TP2_PCT)
        sl  = precio_prom * (1 - SL_PCT)

        print(f"  Precio prom entrada : {W}{precio_prom:.6f}{RST}")
        print(f"  Precio actual       : {W}{precio_actual:.6f}{RST}")
        print(f"  P&L no realizado    : {pnl_color}{BOLD}{pnl_pct:+.3f}%{RST}")
        print(f"  Cantidad total      : {total_qty:.6f}")
        print(f"  USDT invertido      : {total_usdt:.2f}")
        print(f"  TP1 (+{TP1_PCT*100:.1f}%)        : {G}{tp1:.6f}{RST}")
        print(f"  TP2 (+{TP2_PCT*100:.1f}%)        : {G}{tp2:.6f}{RST}")
        print(f"  SL  (-{SL_PCT*100:.1f}%)        : {R}{sl:.6f}{RST}")

        print(f"\n  Detalle por tramo:")
        for p in posiciones:
            tp1_ok = "[TP1✔]" if p.get('tp1_ejecutado') else "      "
            tp2_ok = "[TP2✔]" if p.get('tp2_ejecutado') else "      "
            estado = p.get('estado', '?')
            print(
                f"    Tramo {p['tramo']}: {p['precio_entrada']:.6f}  "
                f"{p['cantidad']:.5f} u  {estado}  {tp1_ok}{tp2_ok}"
            )

    # ---- P&L realizado del mes ----
    pnl_mes = _leer_pnl_mes(db_path)
    pnl_mes_color = G if pnl_mes >= 0 else R
    print(f"\n  P&L realizado (mes) : {pnl_mes_color}{BOLD}{pnl_mes:+.2f} USDT{RST}")

    # ---- Ultimos eventos ----
    eventos = _leer_eventos(db_path, 8)
    if eventos:
        print(f"\n  {W}Ultimos eventos:{RST}")
        print(f"  {'─'*60}")
        for ev in eventos:
            ts    = str(ev.get('timestamp', ''))[-8:]
            tipo  = str(ev.get('tipo', '?'))
            precio = float(ev.get('precio', 0))
            usdt  = float(ev.get('usdt', 0))
            if 'COMPRA' in tipo:
                color = C
            elif 'VENTA' in tipo or 'CIERRE' in tipo:
                color = G if 'TP' in tipo else Y
            else:
                color = DIM
            print(f"  [{ts}] {color}{tipo:<20}{RST}  "
                  f"Precio: {precio:.4f}  USDT: {usdt:.2f}")

    print(f"\n{BOLD}{C}{'═'*66}{RST}")
    print(f"  {DIM}Ctrl+C para salir | Refresco cada {intervalo}s{RST}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Monitor de solo-lectura para el departamento spot"
    )
    parser.add_argument("--symbol",   default=None, help="Par de trading (ej: XRPUSDT)")
    parser.add_argument("--intervalo", type=int, default=10, help="Segundos entre refrescos")
    args = parser.parse_args()

    symbol    = _resolver_simbolo(args.symbol)
    intervalo = max(5, args.intervalo)
    db_path   = _encontrar_db(symbol)

    print(f"\n{BOLD}{C}Spot Monitor — {symbol}{RST}")
    print(f"{DIM}Buscando DB: {db_path or '(no encontrada aun)'}{RST}")
    time.sleep(1)

    try:
        while True:
            # Re-buscar la DB en cada ciclo (puede aparecer despues de la primera compra)
            db_path = _encontrar_db(symbol)
            _imprimir_estado(symbol, db_path, intervalo)
            time.sleep(intervalo)
    except KeyboardInterrupt:
        print(f"\n{Y}Monitor detenido.{RST}\n")


if __name__ == "__main__":
    main()
