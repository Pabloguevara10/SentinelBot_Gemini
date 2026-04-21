# =============================================================================
# NOMBRE: generar_datos_sinteticos.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Genera sesiones sinteticas para probar el pipeline completo
#           (Fase 2 → Fase 3 → Fase 4) sin necesitar dias de trading real.
#
# QUE GENERA:
#   - N sesiones con trayectorias de PnL realistas (LONG/SHORT sobre AAVEUSDT)
#   - Indicadores RSI/MACD/ATR/volumen con algo de correlacion con el PnL
#   - SL/TP coherentes con el precio de entrada
#   - Flags be_activado / trailing_activado progresivos segun el PnL
#   - Luego etiqueta todo con EtiquetadorRetrospectivo
#   Resultado: DB lista para entrenar directamente con entrenador_gestion.py
#
# TIPOS DE SESIONES (distribucion realista):
#   - Winner (35%) : sube hasta 1.5-4%, retrocede, cierra con ganancia
#   - Loser  (25%) : baja hasta -2.5%, cierra con perdida (SL)
#   - Breakeven(20%): sube hasta 1%, retrocede al entry
#   - Runner (20%) : sube hasta 3-6%, trailing activo, gran captura
#
# USO:
#   # Generar 200 sesiones (recomendado para primer entrenamiento)
#   python -X utf8 dep_gestion_posicion/generar_datos_sinteticos.py --n 200
#
#   # Generar en DB especifica
#   python -X utf8 dep_gestion_posicion/generar_datos_sinteticos.py --n 200 --db registro/gestion_test.db
#
#   # Solo ver cuantas sesiones existirian sin escribir
#   python -X utf8 dep_gestion_posicion/generar_datos_sinteticos.py --n 200 --dry-run
#
#   # Luego entrenar directamente:
#   python -X utf8 dep_gestion_posicion/entrenador_gestion.py --pasos 50000
# =============================================================================

import os
import sys
import sqlite3
import random
import math
import argparse
from datetime import datetime, timedelta
from typing import List, Dict

# --- Resolver ruta al root ---
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Colores ANSI
G   = "\033[92m"; Y = "\033[93m"; C = "\033[96m"
R   = "\033[91m"; W = "\033[97m"; DIM = "\033[2m"
RST = "\033[0m";  BOLD = "\033[1m"

# Parametros del activo (AAVEUSDT referencia)
PRECIO_BASE  = 100.0
INTERVALO_SEG = 15          # Cada 15s un snapshot (igual que MonitorPasivo)
SL_PCT       = 0.015        # SL inicial al 1.5%
TP_PCT       = 0.030        # TP al 3%

# =============================================================================
# GENERADORES DE TRAYECTORIAS
# =============================================================================

def _gbm(n: int, mu: float, sigma: float, dt: float = 1.0) -> List[float]:
    """Movimiento Browniano Geometrico — log-normal path."""
    ret = [0.0]
    for _ in range(n - 1):
        dW = random.gauss(0, math.sqrt(dt))
        ret.append(ret[-1] + mu * dt + sigma * dW)
    return ret


def _trayectoria_winner(n_snaps: int) -> List[float]:
    """Sube hasta ~1.5-4%, luego retrocede al 0.5-1.5%."""
    peak_idx   = random.randint(n_snaps // 3, 2 * n_snaps // 3)
    peak_pnl   = random.uniform(0.015, 0.04)
    final_pnl  = random.uniform(0.005, peak_pnl * 0.7)

    path = []
    for i in range(n_snaps):
        if i <= peak_idx:
            t = i / peak_idx if peak_idx > 0 else 1.0
            noise = random.gauss(0, 0.002)
            path.append(peak_pnl * t + noise)
        else:
            t = (i - peak_idx) / (n_snaps - peak_idx)
            noise = random.gauss(0, 0.002)
            path.append(peak_pnl + (final_pnl - peak_pnl) * t + noise)
    return path


def _trayectoria_loser(n_snaps: int) -> List[float]:
    """Baja directamente al SL (~-1.5 a -2.5%)."""
    final_pnl = random.uniform(-0.025, -0.012)
    path = []
    for i in range(n_snaps):
        t = i / (n_snaps - 1) if n_snaps > 1 else 1.0
        noise = random.gauss(0, 0.001)
        # Puede tener breve rebote antes de caer
        rebote = math.sin(t * math.pi) * random.uniform(0, 0.005)
        path.append(final_pnl * t + rebote + noise)
    return path


def _trayectoria_breakeven(n_snaps: int) -> List[float]:
    """Sube a ~0.5-1%, luego vuelve a cero o leve negativo."""
    peak_pnl  = random.uniform(0.005, 0.012)
    final_pnl = random.uniform(-0.003, 0.004)
    peak_idx  = random.randint(n_snaps // 4, 3 * n_snaps // 4)

    path = []
    for i in range(n_snaps):
        if i <= peak_idx:
            t = i / peak_idx if peak_idx > 0 else 1.0
            noise = random.gauss(0, 0.001)
            path.append(peak_pnl * t + noise)
        else:
            t = (i - peak_idx) / (n_snaps - peak_idx)
            noise = random.gauss(0, 0.001)
            path.append(peak_pnl + (final_pnl - peak_pnl) * t + noise)
    return path


def _trayectoria_runner(n_snaps: int) -> List[float]:
    """Sube sostenidamente hasta 3-6%, trailing activado a mitad."""
    final_pnl = random.uniform(0.03, 0.06)
    noise_sigma = 0.003
    path = []
    for i in range(n_snaps):
        t = i / (n_snaps - 1) if n_snaps > 1 else 1.0
        # Movimiento con momentum y algo de retroceso al final
        momentum = final_pnl * (1 - math.exp(-3 * t))
        pullback = final_pnl * 0.15 * max(0, t - 0.7) / 0.3
        noise = random.gauss(0, noise_sigma)
        path.append(momentum - pullback + noise)
    return path


# =============================================================================
# GENERADOR DE INDICADORES
# =============================================================================

def _indicadores_desde_pnl(pnl: float, i: int, n: int,
                             seed_rsi: float) -> dict:
    """
    Genera indicadores con correlacion debil con el PnL actual.
    No es perfecto — solo necesita ser plausible para que el agente aprenda.
    """
    # RSI: correlacionado con PnL (PnL positivo → RSI alto)
    rsi_base = 50 + pnl * 800   # ~0.5% PnL → RSI ~54
    rsi_base = max(20.0, min(80.0, rsi_base))
    rsi_1m   = rsi_base + random.gauss(0, 5)
    rsi_5m   = rsi_base + random.gauss(0, 8)
    rsi_1m   = max(10.0, min(90.0, rsi_1m))
    rsi_5m   = max(10.0, min(90.0, rsi_5m))

    # MACD histogram: pequeño, centrado en 0, correlacionado con tendencia
    macd_signo = 1 if pnl > 0 else -1
    macd_1m = macd_signo * abs(random.gauss(0.02, 0.05))
    macd_5m = macd_signo * abs(random.gauss(0.01, 0.08))

    # ATR: relativamente estable (~0.5-1.5% del precio)
    atr_norm_1m = random.uniform(0.004, 0.012)
    atr_norm_5m = random.uniform(0.006, 0.018)

    # Volumen: ligeramente mayor en movimientos grandes
    vol_base = 1.0 + abs(pnl) * 10
    vol_rel  = max(0.3, vol_base + random.gauss(0, 0.3))

    return {
        "rsi_1m":              round(rsi_1m, 2),
        "macd_hist_1m":        round(macd_1m, 5),
        "atr_norm_1m":         round(atr_norm_1m, 6),
        "volumen_relativo_1m": round(vol_rel, 3),
        "rsi_5m":              round(rsi_5m, 2),
        "macd_hist_5m":        round(macd_5m, 5),
        "atr_norm_5m":         round(atr_norm_5m, 6),
        # ATR absoluto (no normalizado) — usado para guardar pero no para obs
        "atr_1m":              round(atr_norm_1m * PRECIO_BASE, 4),
        "atr_5m":              round(atr_norm_5m * PRECIO_BASE, 4),
    }


# =============================================================================
# GENERADOR DE SESION
# =============================================================================

def _generar_sesion(tipo: str, id_posicion: int,
                    ts_apertura: datetime) -> dict:
    """
    Genera una sesion sintetica completa.
    Retorna dict con {'sesion': dict, 'snapshots': [dict]}.
    """
    direccion    = random.choice(["LONG", "SHORT"])
    precio_entry = PRECIO_BASE + random.uniform(-5, 5)
    cantidad     = round(random.uniform(0.5, 2.0), 2)
    estrategia   = random.choice(["MTF_VIP", "PIRAMIDE", "DETECTADA_BINANCE"])

    # Duracion de la sesion
    duracion_min = {
        "winner":    random.randint(30, 120),
        "loser":     random.randint(15, 60),
        "breakeven": random.randint(20, 90),
        "runner":    random.randint(60, 240),
    }[tipo]
    duracion_seg = duracion_min * 60

    n_snaps = max(5, duracion_seg // INTERVALO_SEG)

    # Trayectoria de PnL
    gen_fn = {
        "winner":    _trayectoria_winner,
        "loser":     _trayectoria_loser,
        "breakeven": _trayectoria_breakeven,
        "runner":    _trayectoria_runner,
    }[tipo]
    pnl_path = gen_fn(n_snaps)

    # Para SHORT, invertimos el signo del PnL efectivo en precios
    # (el PnL_pct ya representa "ganancia" independientemente de la direccion)

    ts_cierre     = ts_apertura + timedelta(seconds=duracion_seg)
    pnl_final     = pnl_path[-1]
    mfe           = max(pnl_path)
    mae           = min(pnl_path)
    eficiencia    = (pnl_final / mfe) if mfe > 0 else None
    precio_cierre = precio_entry * (1 + pnl_final) if direccion == "LONG" else \
                    precio_entry * (1 - pnl_final)

    # SL y TP en precio
    if direccion == "LONG":
        sl_base = precio_entry * (1 - SL_PCT)
        tp_base = precio_entry * (1 + TP_PCT)
    else:
        sl_base = precio_entry * (1 + SL_PCT)
        tp_base = precio_entry * (1 - TP_PCT)

    sesion = {
        "id_posicion_local":  id_posicion,
        "symbol":             "AAVEUSDT",
        "direccion":          direccion,
        "precio_entrada":     round(precio_entry, 2),
        "cantidad":           cantidad,
        "estrategia_origen":  estrategia,
        "timestamp_apertura": ts_apertura.isoformat(sep=" ", timespec="seconds"),
        "timestamp_cierre":   ts_cierre.isoformat(sep=" ", timespec="seconds"),
        "precio_cierre":      round(precio_cierre, 2),
        "pnl_pct_final":      round(pnl_final, 6),
        "mfe_pct":            round(mfe, 6),
        "mae_pct":            round(mae, 6),
        "eficiencia_salida":  round(eficiencia, 4) if eficiencia is not None else None,
        "duracion_segundos":  duracion_seg,
        "n_snapshots":        n_snaps,
    }

    snapshots = []
    pnl_max_hasta = 0.0
    pnl_min_hasta = 0.0
    be_activado   = False
    trailing_activado = False

    seed_rsi = random.random()

    for i, pnl in enumerate(pnl_path):
        ts_snap = ts_apertura + timedelta(seconds=i * INTERVALO_SEG)
        pnl_max_hasta = max(pnl_max_hasta, pnl)
        pnl_min_hasta = min(pnl_min_hasta, pnl)

        # BE y trailing progresivos
        if pnl >= 0.015 and not be_activado:
            be_activado = True
        if pnl >= 0.025 and be_activado and not trailing_activado:
            trailing_activado = True

        # SL efectivo (puede haberse movido por BE/trailing)
        if be_activado and not trailing_activado:
            if direccion == "LONG":
                sl_eff = max(sl_base, precio_entry * 1.002)
            else:
                sl_eff = min(sl_base, precio_entry * 0.998)
        elif trailing_activado:
            # trailing a 1% del precio actual
            precio_ahora = precio_entry * (1 + pnl) if direccion == "LONG" else \
                           precio_entry * (1 - pnl)
            if direccion == "LONG":
                sl_eff = precio_ahora * 0.99
            else:
                sl_eff = precio_ahora * 1.01
        else:
            sl_eff = sl_base

        precio_actual = precio_entry * (1 + pnl) if direccion == "LONG" else \
                        precio_entry * (1 - pnl)

        distancia_sl = abs(precio_actual - sl_eff) / precio_actual if precio_actual else None

        ind = _indicadores_desde_pnl(pnl, i, n_snaps, seed_rsi)

        snap = {
            "id_posicion_local":       id_posicion,
            "symbol":                  "AAVEUSDT",
            "direccion":               direccion,
            "timestamp":               ts_snap.isoformat(sep=" ", timespec="seconds"),
            "precio_actual":           round(precio_actual, 4),
            "precio_entrada":          round(precio_entry, 2),
            "pnl_pct":                 round(pnl, 6),
            "pnl_maximo_hasta_ahora":  round(pnl_max_hasta, 6),
            "pnl_minimo_hasta_ahora":  round(pnl_min_hasta, 6),
            "tiempo_en_trade_seg":     i * INTERVALO_SEG,
            "rsi_1m":                  ind["rsi_1m"],
            "macd_hist_1m":            ind["macd_hist_1m"],
            "atr_1m":                  ind["atr_1m"],
            "atr_norm_1m":             ind["atr_norm_1m"],
            "volumen_relativo_1m":     ind["volumen_relativo_1m"],
            "rsi_5m":                  ind["rsi_5m"],
            "macd_hist_5m":            ind["macd_hist_5m"],
            "atr_5m":                  ind["atr_5m"],
            "atr_norm_5m":             ind["atr_norm_5m"],
            "sl_actual":               round(sl_eff, 4),
            "tp_actual":               round(tp_base, 4),
            "be_activado":             int(be_activado),
            "trailing_activado":       int(trailing_activado),
            "distancia_sl_pct":        round(distancia_sl, 6) if distancia_sl else None,
            # Etiquetas se llenan despues por EtiquetadorRetrospectivo
            "accion_optima":           None,
            "reward_retrospectivo":    None,
        }
        snapshots.append(snap)

    return {"sesion": sesion, "snapshots": snapshots}


# =============================================================================
# ESCRITURA EN SQLITE
# =============================================================================

def _escribir_sesion(conn: sqlite3.Connection, datos: dict) -> int:
    """Inserta sesion + snapshots. Retorna id_sesion creado."""
    s = datos["sesion"]
    cur = conn.execute(
        """INSERT INTO gestion_sesiones (
            id_posicion_local, symbol, direccion, precio_entrada, cantidad,
            estrategia_origen, timestamp_apertura, timestamp_cierre,
            precio_cierre, pnl_pct_final, mfe_pct, mae_pct,
            eficiencia_salida, duracion_segundos, n_snapshots
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            s["id_posicion_local"], s["symbol"], s["direccion"],
            s["precio_entrada"], s["cantidad"], s["estrategia_origen"],
            s["timestamp_apertura"], s["timestamp_cierre"],
            s["precio_cierre"], s["pnl_pct_final"], s["mfe_pct"],
            s["mae_pct"], s["eficiencia_salida"], s["duracion_segundos"],
            s["n_snapshots"],
        )
    )
    id_sesion = cur.lastrowid

    for sn in datos["snapshots"]:
        conn.execute(
            """INSERT INTO gestion_snapshots (
                id_sesion, id_posicion_local, symbol, direccion, timestamp,
                precio_actual, precio_entrada, pnl_pct,
                pnl_maximo_hasta_ahora, pnl_minimo_hasta_ahora,
                tiempo_en_trade_seg,
                rsi_1m, macd_hist_1m, atr_1m, atr_norm_1m, volumen_relativo_1m,
                rsi_5m, macd_hist_5m, atr_5m, atr_norm_5m,
                sl_actual, tp_actual, be_activado, trailing_activado,
                distancia_sl_pct
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                id_sesion, sn["id_posicion_local"], sn["symbol"],
                sn["direccion"], sn["timestamp"],
                sn["precio_actual"], sn["precio_entrada"], sn["pnl_pct"],
                sn["pnl_maximo_hasta_ahora"], sn["pnl_minimo_hasta_ahora"],
                sn["tiempo_en_trade_seg"],
                sn["rsi_1m"], sn["macd_hist_1m"], sn["atr_1m"],
                sn["atr_norm_1m"], sn["volumen_relativo_1m"],
                sn["rsi_5m"], sn["macd_hist_5m"], sn["atr_5m"],
                sn["atr_norm_5m"],
                sn["sl_actual"], sn["tp_actual"],
                sn["be_activado"], sn["trailing_activado"],
                sn["distancia_sl_pct"],
            )
        )

    return id_sesion


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

def generar(n: int, ruta_db: str, semilla: int = 42,
            dry_run: bool = False) -> str:
    """
    Genera N sesiones sinteticas, las inserta en la DB y las etiqueta.
    Retorna la ruta de la DB creada/modificada.
    """
    random.seed(semilla)

    # Distribucion de tipos (realista)
    tipos_pool = (
        ["winner"]    * 35 +
        ["loser"]     * 25 +
        ["breakeven"] * 20 +
        ["runner"]    * 20
    )
    random.shuffle(tipos_pool)

    print(f"\n{BOLD}Generador de Datos Sinteticos{RST}")
    print(f"  Sesiones a generar: {W}{n}{RST}")
    print(f"  DB destino:         {C}{ruta_db}{RST}")
    print(f"  Semilla:            {semilla}")
    if dry_run:
        print(f"  {Y}Modo dry-run: no se escribe nada{RST}\n")
    else:
        print()

    if dry_run:
        total_snaps = sum(
            max(5, random.randint(30, 240) * 60 // INTERVALO_SEG)
            for _ in range(n)
        )
        print(f"{G}  {n} sesiones generarian ~{total_snaps} snapshots{RST}")
        return ruta_db

    # Aplicar schema
    from dep_gestion_posicion.gestor_snapshots import GestorSnapshots
    _g = GestorSnapshots(os.path.dirname(ruta_db))

    conn = sqlite3.connect(ruta_db, isolation_level=None, check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL")

    # Aplicar schema si la DB existe pero esta vacia
    ruta_schema = os.path.join(_THIS, "schema_gestion.sql")
    with open(ruta_schema, encoding="utf-8") as f:
        conn.executescript(f.read())

    ts_base  = datetime.now() - timedelta(days=30)
    offset   = timedelta(hours=0)
    sesiones_ok = 0
    snaps_total = 0

    for i in range(n):
        tipo      = tipos_pool[i % len(tipos_pool)]
        id_pos    = 1000 + i   # IDs ficticios — no existen en posiciones_*.db
        ts_ap     = ts_base + offset
        datos     = _generar_sesion(tipo, id_pos, ts_ap)

        if not dry_run:
            _escribir_sesion(conn, datos)

        offset       += timedelta(hours=random.uniform(2, 8))
        sesiones_ok  += 1
        snaps_total  += len(datos["snapshots"])

        # Barra de progreso simple
        if (i + 1) % 20 == 0 or (i + 1) == n:
            pct = (i + 1) / n
            barra = "█" * int(pct * 30) + "░" * (30 - int(pct * 30))
            print(f"  [{barra}] {i+1}/{n}", end="\r")

    print(f"\n{G}  {sesiones_ok} sesiones insertadas, {snaps_total} snapshots totales{RST}")
    conn.close()

    # ---- Etiquetar automaticamente ----
    print(f"\n{BOLD}Etiquetando con EtiquetadorRetrospectivo...{RST}")
    try:
        from dep_gestion_posicion.etiquetador_retrospectivo import EtiquetadorRetrospectivo
        etq   = EtiquetadorRetrospectivo(ruta_db, verbose=False)
        stats = etq.etiquetar_todo(dry_run=False)
        etq.cerrar()

        print(f"  Sesiones etiquetadas: {G}{stats.get('sesiones_procesadas', 0)}{RST}")
        print(f"  Snapshots etiquetados: {G}{stats.get('snapshots_etiquetados', 0)}{RST}")
        dist = stats.get("distribucion", {})
        total_d = sum(dist.values()) or 1
        print(f"\n  Distribucion de acciones optimas:")
        for accion, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            barra = "█" * int(cnt / total_d * 25)
            print(f"    {W}{accion:<18}{RST} {G}{barra:<25}{RST} {cnt:>5} ({cnt/total_d:.1%})")
    except Exception as e:
        print(f"{Y}  WARN: Etiquetado automatico fallo: {e}{RST}")
        print(f"  Ejecuta manualmente: python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --db {ruta_db}")

    print(f"\n{G}{BOLD}✓ Listo. Ahora ejecuta:{RST}")
    print(f"  {C}python -X utf8 dep_gestion_posicion/entrenador_gestion.py --db {ruta_db} --pasos 50000{RST}\n")
    return ruta_db


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generador de sesiones sinteticas para entrenamiento PPO"
    )
    parser.add_argument("--n", type=int, default=200,
                        help="Numero de sesiones a generar (default: 200)")
    parser.add_argument("--db", type=str, default=None,
                        help="Ruta de la DB (default: registro/gestion_YYYY_MM.db)")
    parser.add_argument("--semilla", type=int, default=42,
                        help="Semilla aleatoria para reproducibilidad (default: 42)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimar sin escribir")
    args = parser.parse_args()

    if args.db is None:
        mes = datetime.now().strftime("%Y_%m")
        registro_dir = os.path.join(_ROOT, "registro")
        os.makedirs(registro_dir, exist_ok=True)
        args.db = os.path.join(registro_dir, f"gestion_{mes}.db")

    generar(args.n, args.db, semilla=args.semilla, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
