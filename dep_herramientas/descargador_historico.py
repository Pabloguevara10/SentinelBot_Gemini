# =============================================================================
# NOMBRE: descargador_historico.py
# UBICACION: /dep_herramientas/
# OBJETIVO: Descarga datos historicos de 1m desde Binance Futures y genera
#           las demas temporalidades por resampleo local.
#
# PROTECCION DE IP:
#   - Max 50 requests/minuto (Binance Futures: 1200 peso/min)
#   - Delay aleatorio entre requests (300-600ms)
#   - Pausa de 5s cada 40 requests
#   - Reintento con backoff exponencial ante errores HTTP
#
# RESAMPLEO LOCAL:
#   1m descargado → 5m, 15m, 1h, 4h, 1d generados localmente con pandas
#   Sin llamadas adicionales a Binance = 0 riesgo de baneo por TF
#
# USO DIRECTO:
#   python -X utf8 dep_herramientas/descargador_historico.py XRPUSDT
#   python -X utf8 dep_herramientas/descargador_historico.py SOLUSDT --desde 2024-01-01
#   python -X utf8 dep_herramientas/descargador_historico.py COMPUSDT --solo-resamplear
#
# USO PROGRAMATICO:
#   from dep_herramientas.descargador_historico import descargar_historico
#   descargar_historico("XRPUSDT")
# =============================================================================

import os
import sys
import time
import random
import argparse
from datetime import datetime, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# Deps opcionales
# ---------------------------------------------------------------------------
try:
    import pandas as pd
    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False

try:
    from binance.client import Client
    _BINANCE_OK = True
except ImportError:
    _BINANCE_OK = False

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Colores ANSI
G   = "\033[92m"; Y = "\033[93m"; C = "\033[96m"
R   = "\033[91m"; W = "\033[97m"; DIM = "\033[2m"
RST = "\033[0m";  BOLD = "\033[1m"

# ---------------------------------------------------------------------------
# Configuracion de descarga
# ---------------------------------------------------------------------------
DELAY_MIN_MS      = 300    # Delay minimo entre requests (ms)
DELAY_MAX_MS      = 600    # Delay maximo entre requests (ms)
PAUSA_CADA_N      = 40     # Pausa larga cada N requests
PAUSA_LARGA_SEG   = 6      # Duracion de la pausa larga
MAX_REINTENTOS    = 5      # Reintentos ante fallo HTTP
KLINES_POR_REQ    = 1000   # Maximo por request de Binance
DIAS_HISTORICO    = 730    # 2 años de datos por defecto
TIMEFRAMES_RESAMP = ["5m", "15m", "1h", "4h", "1d"]

# Mapeo de pandas resample freq
_FREQ_MAP = {
    "5m":  "5min",
    "15m": "15min",
    "1h":  "1h",
    "4h":  "4h",
    "1d":  "1D",
}


# =============================================================================
# DESCARGA DE 1M
# =============================================================================

def _ts_ms(dt: datetime) -> int:
    """Convierte datetime a timestamp en milisegundos."""
    return int(dt.timestamp() * 1000)

def _fetch_chunk(client: "Client", symbol: str, desde_ms: int, hasta_ms: int,
                 intento: int = 0) -> list:
    """Pide un chunk de max 1000 klines. Reintenta con backoff exponencial."""
    try:
        return client.futures_klines(
            symbol   = symbol,
            interval = Client.KLINE_INTERVAL_1MINUTE,
            startTime = desde_ms,
            endTime   = hasta_ms,
            limit     = KLINES_POR_REQ,
        )
    except Exception as e:
        if intento >= MAX_REINTENTOS:
            raise
        espera = (2 ** intento) + random.uniform(0, 1)
        print(f"{Y}  WARN: Error en request ({e}). Reintento {intento+1} en {espera:.1f}s...{RST}")
        time.sleep(espera)
        return _fetch_chunk(client, symbol, desde_ms, hasta_ms, intento + 1)


def descargar_1m(symbol: str,
                 client: "Client",
                 ruta_destino: str,
                 desde: Optional[datetime] = None,
                 hasta: Optional[datetime] = None,
                 forzar: bool = False) -> str:
    """
    Descarga klines de 1m de Binance Futures para el simbolo dado.
    Si el CSV ya existe, descarga solo la parte faltante (incremental).

    Args:
        symbol       : Ej "XRPUSDT"
        client       : Instancia de binance.Client
        ruta_destino : Directorio donde guardar historico_1m.csv
        desde        : Inicio del rango (defecto: 2 anos atras)
        hasta        : Fin del rango (defecto: ahora)
        forzar       : Si True, re-descarga todo aunque el CSV exista

    Returns:
        Ruta al archivo historico_1m.csv generado.
    """
    if not _PANDAS_OK:
        raise ImportError("pandas requerido: pip install pandas")
    if not _BINANCE_OK:
        raise ImportError("python-binance requerido: pip install python-binance")

    os.makedirs(ruta_destino, exist_ok=True)
    ruta_csv = os.path.join(ruta_destino, "historico_1m.csv")

    # Detectar desde donde arrancar (incremental si existe CSV)
    df_existente = None
    if os.path.exists(ruta_csv) and not forzar:
        try:
            df_existente = pd.read_csv(ruta_csv, parse_dates=["timestamp"])
            ultima_ts = df_existente["timestamp"].max()
            # Arrancar desde la ultima vela conocida + 1 minuto
            desde_efectivo = ultima_ts + timedelta(minutes=1)
            print(f"  {DIM}CSV existente: {len(df_existente):,} velas hasta {ultima_ts}{RST}")
            print(f"  {DIM}Descargando incrementalmente desde {desde_efectivo.date()}{RST}")
        except Exception:
            desde_efectivo = desde
    else:
        desde_efectivo = desde

    if desde_efectivo is None:
        desde_efectivo = datetime.utcnow() - timedelta(days=DIAS_HISTORICO)
    if hasta is None:
        hasta = datetime.utcnow()

    if desde_efectivo >= hasta:
        print(f"  {G}Datos ya al dia para {symbol}.{RST}")
        return ruta_csv

    # ---- Loop de descarga por chunks de 1000 velas ----
    desde_ms   = _ts_ms(desde_efectivo)
    hasta_ms   = _ts_ms(hasta)
    chunk_ms   = KLINES_POR_REQ * 60 * 1000  # 1000 velas de 1m en ms
    total_min  = int((hasta - desde_efectivo).total_seconds() / 60)
    filas_nuevas = []
    req_count  = 0

    print(f"\n{BOLD}Descargando {symbol} 1m — {total_min:,} velas estimadas{RST}")

    cursor = desde_ms
    while cursor < hasta_ms:
        fin_chunk = min(cursor + chunk_ms, hasta_ms)

        raw = _fetch_chunk(client, symbol, cursor, fin_chunk)
        if not raw:
            break

        for k in raw:
            ts  = datetime.utcfromtimestamp(k[0] / 1000)
            filas_nuevas.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "open":      float(k[1]),
                "high":      float(k[2]),
                "low":       float(k[3]),
                "close":     float(k[4]),
                "volume":    float(k[5]),
            })

        cursor = raw[-1][0] + 60_000  # avanzar al siguiente minuto
        req_count += 1

        # Progreso
        descargados = len(filas_nuevas)
        pct = min(100, int(descargados / max(total_min, 1) * 100))
        barra = "█" * (pct // 4) + "░" * (25 - pct // 4)
        print(f"  [{barra}] {pct:3d}%  {descargados:>8,} velas", end="\r")

        # Delay anti-ban
        delay = random.randint(DELAY_MIN_MS, DELAY_MAX_MS) / 1000
        time.sleep(delay)

        if req_count % PAUSA_CADA_N == 0:
            print(f"\n  {DIM}Pausa de proteccion ({PAUSA_LARGA_SEG}s)...{RST}")
            time.sleep(PAUSA_LARGA_SEG)

    print()  # nueva linea tras el progreso

    if not filas_nuevas:
        print(f"{Y}  Sin datos nuevos para {symbol}.{RST}")
        return ruta_csv

    # ---- Combinar con existente (si habia) y guardar ----
    df_nuevo = pd.DataFrame(filas_nuevas)
    df_nuevo["timestamp"] = pd.to_datetime(df_nuevo["timestamp"])

    if df_existente is not None:
        df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
    else:
        df_final = df_nuevo

    df_final = (df_final
                .sort_values("timestamp")
                .drop_duplicates(subset="timestamp")
                .reset_index(drop=True))

    df_final["timestamp"] = df_final["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_final.to_csv(ruta_csv, index=False)

    print(f"  {G}historico_1m.csv: {len(df_final):,} velas guardadas{RST}")
    return ruta_csv


# =============================================================================
# RESAMPLEO LOCAL
# =============================================================================

def resamplear_desde_1m(ruta_destino: str,
                        timeframes: Optional[list] = None) -> dict:
    """
    Genera historico_5m, 15m, 1h, 4h, 1d desde historico_1m.csv por resampleo.
    No hace ninguna llamada a Binance.

    Args:
        ruta_destino : Directorio con historico_1m.csv y donde guardar los otros.
        timeframes   : Lista de TF a generar (defecto: todos excepto 1m)

    Returns:
        Dict TF → ruta del CSV generado.
    """
    if not _PANDAS_OK:
        raise ImportError("pandas requerido: pip install pandas")

    ruta_1m = os.path.join(ruta_destino, "historico_1m.csv")
    if not os.path.exists(ruta_1m):
        raise FileNotFoundError(f"No existe {ruta_1m}. Descarga 1m primero.")

    print(f"\n{BOLD}Resampleando desde historico_1m.csv...{RST}")

    df = pd.read_csv(ruta_1m, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()

    generados = {}
    tfs = timeframes or TIMEFRAMES_RESAMP

    for tf in tfs:
        freq = _FREQ_MAP.get(tf)
        if freq is None:
            print(f"  {Y}WARN: TF '{tf}' no reconocido, ignorando.{RST}")
            continue

        df_tf = df.resample(freq).agg({
            "open":   "first",
            "high":   "max",
            "low":    "min",
            "close":  "last",
            "volume": "sum",
        }).dropna()

        df_tf = df_tf.reset_index()
        df_tf["timestamp"] = df_tf["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

        ruta_tf = os.path.join(ruta_destino, f"historico_{tf}.csv")
        df_tf.to_csv(ruta_tf, index=False)
        generados[tf] = ruta_tf
        print(f"  {G}historico_{tf}.csv{RST}: {len(df_tf):,} velas")

    return generados


# =============================================================================
# FUNCION PRINCIPAL (uso programatico)
# =============================================================================

def descargar_historico(symbol: str,
                        api_key:    str  = "",
                        api_secret: str  = "",
                        testnet:    bool = False,
                        desde:      Optional[datetime] = None,
                        solo_resamplear: bool = False,
                        forzar:     bool = False) -> dict:
    """
    Descarga historico_1m y genera todas las temporalidades para un simbolo.

    Si api_key/api_secret estan vacios los intenta leer del .env del proyecto.

    Returns:
        Dict con rutas de todos los CSVs generados.
    """
    # Resolver rutas del simbolo
    sys.path.insert(0, _ROOT)
    from dep_herramientas.gestor_simbolos import GestorSimbolos
    gs = GestorSimbolos()
    gs.crear_estructura(symbol)
    rutas = gs.get_rutas(symbol)
    ruta_data = rutas["data"]

    # Credenciales
    if not api_key or not api_secret:
        _cargar_env()
        def _limpiar(v):
            return (v or "").strip().strip("'\"").strip()
        import os as _os
        api_key    = _limpiar(_os.getenv("BINANCE_API_KEY_TESTNET", ""))
        api_secret = _limpiar(_os.getenv("BINANCE_API_SECRET_TESTNET", ""))

    resultado = {}

    if not solo_resamplear:
        if not api_key or not api_secret:
            raise ValueError(
                "Se necesitan BINANCE_API_KEY_TESTNET y BINANCE_API_SECRET_TESTNET en .env"
            )
        if not _BINANCE_OK:
            raise ImportError("pip install python-binance")

        client = Client(api_key, api_secret, testnet=testnet)
        ruta_1m = descargar_1m(
            symbol       = symbol,
            client       = client,
            ruta_destino = ruta_data,
            desde        = desde,
            forzar       = forzar,
        )
        resultado["1m"] = ruta_1m

    resultado.update(resamplear_desde_1m(ruta_data))
    return resultado


def _cargar_env():
    """Busca y carga el .env subiendo hasta 6 niveles."""
    cur = _ROOT
    for _ in range(6):
        env_path = os.path.join(cur, ".env")
        if os.path.isfile(env_path):
            try:
                from dotenv import load_dotenv
                load_dotenv(env_path)
            except ImportError:
                pass
            break
        cur = os.path.dirname(cur)


# =============================================================================
# CLI
# =============================================================================

def main():
    if not _PANDAS_OK:
        print(f"{R}ERROR: pip install pandas{RST}")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="Descargador de datos historicos de Binance Futures"
    )
    parser.add_argument("simbolo",
                        help="Par a descargar (ej: XRPUSDT)")
    parser.add_argument("--desde", default=None,
                        help="Fecha inicio YYYY-MM-DD (defecto: 2 anos atras)")
    parser.add_argument("--solo-resamplear", action="store_true",
                        help="No descarga de Binance, solo regenera TFs desde 1m existente")
    parser.add_argument("--forzar", action="store_true",
                        help="Re-descarga todo aunque el CSV ya exista")
    parser.add_argument("--testnet", action="store_true", default=True,
                        help="Usar endpoint testnet (defecto: True)")
    args = parser.parse_args()

    desde_dt = None
    if args.desde:
        try:
            desde_dt = datetime.strptime(args.desde, "%Y-%m-%d")
        except ValueError:
            print(f"{R}ERROR: Formato de fecha invalido. Usa YYYY-MM-DD{RST}")
            sys.exit(1)

    sym = args.simbolo.upper()
    if not sym.endswith("USDT"):
        sym += "USDT"

    print(f"\n{BOLD}{'='*55}{RST}")
    print(f"  Descargador Historico — {W}{sym}{RST}")
    print(f"{'='*55}{RST}\n")

    try:
        resultado = descargar_historico(
            symbol          = sym,
            testnet         = args.testnet,
            desde           = desde_dt,
            solo_resamplear = args.solo_resamplear,
            forzar          = args.forzar,
        )
        print(f"\n{G}{BOLD}✓ Completado. Archivos generados:{RST}")
        for tf, ruta in sorted(resultado.items()):
            print(f"  {DIM}{tf:>4}{RST}  {ruta}")
    except Exception as e:
        print(f"\n{R}ERROR: {e}{RST}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
