# =============================================================================
# NOMBRE: monitor_gestion_standalone.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: Ejecutar el Monitor Pasivo de forma independiente, SIN iniciar
#           el bot principal. Util para:
#             - Probar que el monitor funciona correctamente
#             - Acumular datos de posiciones en curso mientras el bot corre
#             - Ejecutar en terminal dedicado (T7) durante sesiones de trading
#
# USO:
#   cd <worktree>
#   python -X utf8 monitor_gestion_standalone.py
#   python -X utf8 monitor_gestion_standalone.py --symbol BTCUSDT
#   python -X utf8 monitor_gestion_standalone.py --estado    (muestra resumen DB)
#
# NOTA: No modifica ninguna orden. Es un observador puro.
# =============================================================================

import os
import sys
import time
import argparse
from datetime import datetime

# ---- Resolver rutas igual que main_orquestador.py ----
_THIS = os.path.dirname(os.path.abspath(__file__))
for _carpeta in ["dep_herramientas", "dep_ejecucion", "dep_salud",
                 "dep_control", "dep_registro", "dep_gestion_posicion"]:
    _ruta = os.path.join(_THIS, _carpeta)
    if os.path.exists(_ruta):
        sys.path.append(_ruta)

# ---- Cargar .env subiendo desde el directorio actual ----
_buscar = _THIS
for _ in range(6):
    _env = os.path.join(_buscar, ".env")
    if os.path.isfile(_env):
        try:
            from dotenv import load_dotenv
            load_dotenv(_env)
        except ImportError:
            pass
        break
    _buscar = os.path.dirname(_buscar)


def _limpiar(val):
    return val.strip().strip("'\"").strip() if val else ""


# ---- Credenciales ----
API_KEY    = _limpiar(os.getenv("BINANCE_API_KEY_TESTNET", ""))
API_SECRET = _limpiar(os.getenv("BINANCE_API_SECRET_TESTNET", ""))
TESTNET    = True  # Cambiar a False para Mainnet

# Colores ANSI
G   = "\033[92m"; Y = "\033[93m"; C = "\033[96m"
R   = "\033[91m"; W = "\033[97m"; DIM = "\033[2m"
RST = "\033[0m";  BOLD = "\033[1m"


def main():
    parser = argparse.ArgumentParser(
        description="Monitor Pasivo de Gestion de Posiciones — Fase 1"
    )
    parser.add_argument("--symbol", default="AAVEUSDT",
                        help="Par a monitorear (default: AAVEUSDT)")
    parser.add_argument("--estado", action="store_true",
                        help="Mostrar resumen de la DB y salir")
    parser.add_argument("--intervalo", type=int, default=15,
                        help="Segundos entre snapshots (default: 15)")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    if not symbol.endswith("USDT"):
        symbol += "USDT"

    # ---- Verificar credenciales ----
    if not API_KEY or not API_SECRET:
        print(f"{R}ERROR: No se encontraron credenciales Binance en .env{RST}")
        print("  Necesitas: BINANCE_API_KEY_TESTNET y BINANCE_API_SECRET_TESTNET")
        sys.exit(1)

    # ---- Importaciones del ecosistema ----
    try:
        from binance.client import Client
        from dep_registro import GestorRegistro
        from dep_gestion_posicion.monitor_pasivo import MonitorPasivo
        from dep_gestion_posicion.gestor_snapshots import GestorSnapshots
    except ImportError as e:
        print(f"{R}ERROR de importacion: {e}{RST}")
        print("  Ejecuta desde el directorio raiz del worktree.")
        sys.exit(1)

    # ---- Conectar ----
    print(f"\n{BOLD}{C}Monitor de Gestion Pasivo — Conectando...{RST}")
    try:
        client = Client(API_KEY, API_SECRET, testnet=TESTNET)
        client.futures_ping()
        print(f"{G}✓ Conexion a Binance {'TESTNET' if TESTNET else 'MAINNET'} OK{RST}")
    except Exception as e:
        print(f"{R}✗ No se pudo conectar: {e}{RST}")
        sys.exit(1)

    # ---- Modo --estado: mostrar resumen DB y salir ----
    if args.estado:
        gs = GestorSnapshots()
        resumen = gs.resumen_estadistico()
        sesiones_cerradas = gs.obtener_sesiones_cerradas(limit=10)
        print(f"\n{BOLD}{C}{'═'*60}{RST}")
        print(f"{BOLD}  RESUMEN DB GESTION — {datetime.now().strftime('%Y-%m-%d')}{RST}")
        print(f"{BOLD}{C}{'═'*60}{RST}")
        print(f"  Total sesiones:    {W}{resumen.get('total_sesiones', 0)}{RST}")
        print(f"  Sesiones cerradas: {W}{resumen.get('cerradas', 0)}{RST}")
        print(f"  Total snapshots:   {W}{resumen.get('total_snapshots', 0)}{RST}")
        if resumen.get("pnl_promedio") is not None:
            pnl_c = G if resumen["pnl_promedio"] >= 0 else R
            print(f"  PnL promedio:      {pnl_c}{resumen['pnl_promedio']*100:.3f}%{RST}")
        if resumen.get("mfe_promedio") is not None:
            print(f"  MFE promedio:      {G}{resumen['mfe_promedio']*100:.3f}%{RST}")
        if resumen.get("eficiencia_promedio") is not None:
            ef = resumen["eficiencia_promedio"]
            ef_c = G if ef and ef >= 0.6 else Y
            print(f"  Eficiencia salida: {ef_c}{ef*100:.1f}%{RST}" if ef else f"  Eficiencia salida: {DIM}N/A{RST}")

        if sesiones_cerradas:
            print(f"\n{BOLD}  Ultimas {len(sesiones_cerradas)} sesiones cerradas:{RST}")
            print(f"  {'ID':>4}  {'Simbolo':<10}  {'Dir':<5}  {'PnL':>8}  {'MFE':>8}  {'Efic':>6}  {'Snaps':>5}")
            print(f"  {'─'*55}")
            for s in sesiones_cerradas:
                pnl   = s.get("pnl_pct_final", 0) or 0
                mfe   = s.get("mfe_pct", 0) or 0
                ef    = s.get("eficiencia_salida") or 0
                nsnap = s.get("n_snapshots", 0)
                pc    = G if pnl >= 0 else R
                print(
                    f"  {DIM}{s['id']:>4}{RST}  "
                    f"{W}{s['symbol']:<10}{RST}  "
                    f"{G if s['direccion']=='LONG' else R}{s['direccion']:<5}{RST}  "
                    f"{pc}{pnl*100:>+7.3f}%{RST}  "
                    f"{G}{mfe*100:>7.3f}%{RST}  "
                    f"{Y}{ef*100:>5.1f}%{RST}  "
                    f"{DIM}{nsnap:>5}{RST}"
                )
        print(f"{BOLD}{C}{'═'*60}{RST}\n")
        return

    # ---- Instanciar registro y monitor ----
    try:
        registro = GestorRegistro()
    except Exception as e:
        print(f"{R}ERROR iniciando GestorRegistro: {e}{RST}")
        sys.exit(1)

    monitor = MonitorPasivo(
        client=client,
        gestor_registro=registro,
        symbol=symbol,
        intervalo_seg_override=args.intervalo,
    )

    print(f"\n{BOLD}{C}{'═'*60}{RST}")
    print(f"{BOLD}  MONITOR PASIVO — {symbol}{RST}")
    print(f"{BOLD}{C}{'═'*60}{RST}")
    print(f"  Intervalo snapshots: {W}{args.intervalo}s{RST}")
    print(f"  Base de datos:       {W}registro/gestion_*.db{RST}")
    print(f"  Modo:                {G}SOLO LECTURA — sin ordenes{RST}")
    print(f"\n  {DIM}Ctrl+C para detener{RST}\n")

    monitor.iniciar()
    print(f"{G}✓ Monitor iniciado.{RST}")

    try:
        ciclo = 0
        while True:
            time.sleep(args.intervalo)
            ciclo += 1

            # Mostrar estado cada 4 ciclos (~1 min)
            if ciclo % 4 == 0:
                estado = monitor.obtener_estado()
                sesiones = estado.get("sesiones", [])
                ts = datetime.now().strftime("%H:%M:%S")

                print(f"\n{DIM}[{ts}] Ciclo {ciclo} — {len(sesiones)} posicion(es) en monitoreo{RST}")
                for s in sesiones:
                    dir_c  = G if s["direccion"] == "LONG" else R
                    pnl_c  = G if s["pnl_max"] >= 0 else R
                    be_txt = f"{G}BE✓{RST}" if s["be_activado"] else f"{DIM}BE-{RST}"
                    tr_txt = f"{C}TR✓{RST}" if s["trailing_activado"] else f"{DIM}TR-{RST}"
                    print(
                        f"  {dir_c}{s['direccion']:<5}{RST}  "
                        f"MFE:{pnl_c}{s['pnl_max']:>+7.3f}%{RST}  "
                        f"MAE:{R}{s['pnl_min']:>+7.3f}%{RST}  "
                        f"Snaps:{W}{s['n_snapshots']:>4}{RST}  "
                        f"{be_txt} {tr_txt}"
                    )
                if not sesiones:
                    print(f"  {DIM}Sin posiciones abiertas — esperando...{RST}")

    except KeyboardInterrupt:
        print(f"\n{Y}Deteniendo monitor...{RST}")
    finally:
        monitor.detener()
        resumen = monitor.obtener_estado().get("resumen_db", {})
        total = resumen.get("total_snapshots", 0)
        print(f"{G}Monitor detenido. Total snapshots grabados este mes: {total}{RST}\n")


if __name__ == "__main__":
    main()
