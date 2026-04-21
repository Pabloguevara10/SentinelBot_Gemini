# =============================================================================
# NOMBRE: activar_simbolo.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: CLI para que el usuario active el simbolo con el que va a operar.
#           Crea la estructura de directorios, muestra el estado de todos los
#           simbolos y (opcionalmente) descarga el historico si no existe.
#
# USO:
#   python activar_simbolo.py XRPUSDT
#   python activar_simbolo.py SOLUSDT --descargar
#   python activar_simbolo.py --estado                 # muestra todos sin activar
#   python activar_simbolo.py COMPUSDT --desde 2024-01-01 --descargar
# =============================================================================

import os
import sys
import argparse
from datetime import datetime

# ---------------------------------------------------------------------------
# Colores ANSI
# ---------------------------------------------------------------------------
G    = "\033[92m"
Y    = "\033[93m"
C    = "\033[96m"
R    = "\033[91m"
W    = "\033[97m"
DIM  = "\033[2m"
RST  = "\033[0m"
BOLD = "\033[1m"

# ---------------------------------------------------------------------------
# Asegurar que la raiz del proyecto esta en sys.path
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# =============================================================================
# TABLA DE ESTADO
# =============================================================================

def _barra(ok: bool) -> str:
    return f"{G}✔{RST}" if ok else f"{DIM}✘{RST}"


def mostrar_estado(gs):
    """Imprime una tabla con el estado de todos los simbolos conocidos."""
    estados = gs.estado_todos()

    if not estados:
        print(f"  {DIM}No se encontraron directorios de simbolos en data_historica/.{RST}")
        print(f"  Usa: {W}python activar_simbolo.py XRPUSDT{RST} para crear uno.")
        return

    print(f"\n{BOLD}{'SÍMBOLO':<14} {'1m':>6} {'VELAS':>9} {'RANGO':^27} {'SESIONES':>9} "
          f"{'PROD':^5} {'GESTION':^8} {'ELLIOTT':^8} {'ACTIVO':^7}{RST}")
    print("─" * 100)

    for e in estados:
        activo_mark = f"{G}◀ ACTIVO{RST}" if e["activo"] else ""
        print(
            f"  {W if e['activo'] else ''}{e['simbolo']:<14}{RST}"
            f" {_barra(e['datos_1m']):>6}"
            f" {e['n_velas_1m']:>9,}"
            f"  {e['rango']:^27}"
            f" {e['n_sesiones']:>9,}"
            f"  {_barra(e['modelo_produccion']):^5}"
            f"  {_barra(e['modelo_gestion']):^8}"
            f"  {_barra(e['modelo_elliott']):^8}"
            f"  {activo_mark}"
        )
    print()


# =============================================================================
# DESCARGA DE HISTORICO
# =============================================================================

def descargar_si_falta(symbol: str, ruta_data: str,
                        desde: datetime | None, testnet: bool):
    """Descarga 1m y resamplea si no existe historico_1m.csv."""
    ruta_1m = os.path.join(ruta_data, "historico_1m.csv")

    if os.path.exists(ruta_1m):
        # Actualizar incrementalmente
        print(f"\n  {C}historico_1m.csv ya existe — actualizando incrementalmente...{RST}")
    else:
        print(f"\n  {Y}historico_1m.csv no encontrado — descargando desde Binance...{RST}")

    try:
        from dep_herramientas.descargador_historico import descargar_historico
    except ImportError as e:
        print(f"\n  {R}ERROR: No se pudo importar descargador_historico: {e}{RST}")
        print(f"  Ejecuta manualmente:")
        print(f"    {W}python dep_herramientas/descargador_historico.py {symbol}{RST}")
        return

    try:
        resultado = descargar_historico(
            symbol      = symbol,
            testnet     = testnet,
            desde       = desde,
            forzar      = False,
        )
        print(f"\n  {G}{BOLD}✓ Descarga completada:{RST}")
        for tf, ruta in sorted(resultado.items()):
            print(f"    {DIM}{tf:>4}{RST}  {ruta}")
    except Exception as e:
        print(f"\n  {R}ERROR durante la descarga: {e}{RST}")
        import traceback
        traceback.print_exc()


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Activa el simbolo con el que operara el ecosistema."
    )
    parser.add_argument(
        "simbolo", nargs="?", default=None,
        help="Par a activar (ej: XRPUSDT). Omite para solo ver el estado."
    )
    parser.add_argument(
        "--estado", action="store_true",
        help="Muestra el estado de todos los simbolos sin cambiar el activo."
    )
    parser.add_argument(
        "--descargar", action="store_true",
        help="Descarga/actualiza el historico 1m desde Binance tras activar."
    )
    parser.add_argument(
        "--desde", default=None,
        help="Fecha inicio de la descarga YYYY-MM-DD (defecto: 2 anos atras)."
    )
    parser.add_argument(
        "--testnet", action="store_true", default=True,
        help="Usar endpoint testnet de Binance (defecto: True)."
    )
    args = parser.parse_args()

    # ---- Importar GestorSimbolos ----
    try:
        from dep_herramientas.gestor_simbolos import GestorSimbolos
    except ImportError as e:
        print(f"{R}ERROR: No se pudo importar GestorSimbolos: {e}{RST}")
        sys.exit(1)

    gs = GestorSimbolos()

    print(f"\n{BOLD}{'='*60}{RST}")
    print(f"  {W}Ecosistema Evolutivo — Gestión de Símbolos{RST}")
    print(f"{'='*60}{RST}")

    # ---- Solo mostrar estado ----
    if args.estado or args.simbolo is None:
        print(f"\n  Símbolo activo actual: {G}{BOLD}{gs.simbolo}{RST}")
        mostrar_estado(gs)
        if args.simbolo is None and not args.estado:
            print(f"  Usa {W}python activar_simbolo.py XRPUSDT{RST} para activar un par.\n")
        return

    # ---- Normalizar simbolo ----
    sym = args.simbolo.upper().strip()
    if not sym.endswith("USDT"):
        sym += "USDT"

    # ---- Activar ----
    try:
        sym = gs.activar(sym)
        print(f"\n  {G}{BOLD}✓ Símbolo activado: {sym}{RST}")
    except ValueError as e:
        print(f"\n  {R}ERROR: {e}{RST}")
        sys.exit(1)

    # ---- Crear estructura de directorios ----
    gs.crear_estructura(sym)
    rutas = gs.get_rutas(sym)
    print(f"\n  {DIM}Directorios creados/verificados:{RST}")
    print(f"    data      → {rutas['data']}")
    print(f"    registro  → {rutas['registro']}")
    print(f"    inference → {rutas['inference']}")

    # ---- Mostrar estado actualizado ----
    print()
    mostrar_estado(gs)

    # ---- Descarga opcional ----
    if args.descargar:
        desde_dt = None
        if args.desde:
            try:
                desde_dt = datetime.strptime(args.desde, "%Y-%m-%d")
            except ValueError:
                print(f"  {R}ERROR: Formato de fecha invalido. Usa YYYY-MM-DD{RST}")
                sys.exit(1)
        descargar_si_falta(sym, rutas["data"], desde_dt, args.testnet)
    else:
        ruta_1m = os.path.join(rutas["data"], "historico_1m.csv")
        if not os.path.exists(ruta_1m):
            print(f"  {Y}AVISO:{RST} No hay datos historicos para {sym}.")
            print(f"  Descarga con:")
            print(f"    {W}python activar_simbolo.py {sym} --descargar{RST}")
            print(f"  O directamente:")
            print(f"    {W}python dep_herramientas/descargador_historico.py {sym}{RST}\n")

    print(f"\n{BOLD}{'='*60}{RST}")
    print(f"  {G}El ecosistema operará con: {BOLD}{sym}{RST}")
    print(f"{BOLD}{'='*60}{RST}\n")


if __name__ == "__main__":
    main()
