# =============================================================================
# NOMBRE: etiquetador_retrospectivo.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Fase 2 — Etiquetado retrospectivo de snapshots.
#           Lee sesiones CERRADAS de gestion_YYYY_MM.db y escribe:
#             - accion_optima   : que hubiera sido optimo hacer en ese snapshot
#             - reward_retrospectivo : recompensa numerica para el PPO
#
# ALGORITMO:
#   Para cada snapshot T en una sesion:
#     1. Calcula mfe_futuro = max(pnl[T+1..fin])
#     2. Calcula upside_disponible = max(0, mfe_futuro - pnl[T])
#     3. Clasifica accion segun umbrales y contexto de la trayectoria futura
#     4. Reward = cuanto capturamos si seguimos la accion optima
#
# ACCIONES POSIBLES:
#   HOLD           → Hay upside significativo; esperar
#   BE_CONSERVADOR → Mover SL a entrada (pnl modesto, proteger capital)
#   BE_AGRESIVO    → Mover SL a +0.3% (pnl bueno, asegurar ganancia)
#   TRAILING       → Activar/apretar trailing (cerca o pasado el pico)
#   REDUCIR        → Cerrar parte de la posicion (ganancia alta, capturar)
#
# USO:
#   # Etiquetar todo lo pendiente del mes actual
#   python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py
#
#   # Solo mostrar estadisticas sin escribir
#   python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --dry-run
#
#   # Etiquetar una sesion especifica
#   python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --sesion 5
#
#   # DB especifica (otro mes)
#   python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --db registro/gestion_2026_03.db
#
# NOTA: 100% offline — no requiere conexion a Binance.
# =============================================================================

import os
import sys
import sqlite3
import argparse
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Umbrales configurables
# ---------------------------------------------------------------------------
UMBRAL_BE_MIN       = 0.0025   # 0.25% — minimo para mover a BE
UMBRAL_BE_AGRESIVO  = 0.0040   # 0.40% — mover SL a territorio positivo
UMBRAL_TRAILING     = 0.0070   # 0.70% — activar trailing stop
UMBRAL_REDUCIR      = 0.0140   # 1.40% — reducir posicion parcialmente
UPSIDE_MINIMO       = 0.0030   # 0.30% — upside minimo para considerar HOLD
GRACIA_PEAK         = 0.0015   # 0.15% — tolerancia para detectar "post-pico"
MIN_SNAPS_SESION    = 3        # Sesiones con menos snaps se omiten

# Colores ANSI para consola
G   = "\033[92m"; Y = "\033[93m"; C = "\033[96m"
R   = "\033[91m"; W = "\033[97m"; DIM = "\033[2m"
RST = "\033[0m";  BOLD = "\033[1m"


# =============================================================================
# CLASE PRINCIPAL
# =============================================================================

class EtiquetadorRetrospectivo:
    """
    Etiqueta snapshots de sesiones cerradas con la accion optima retrospectiva.

    Uso tipico:
        etq = EtiquetadorRetrospectivo(ruta_db)
        stats = etq.etiquetar_todo()
        print(stats)
    """

    def __init__(self, ruta_db: str, verbose: bool = True):
        if not os.path.exists(ruta_db):
            raise FileNotFoundError(f"DB no encontrada: {ruta_db}")
        self.ruta_db = ruta_db
        self.verbose = verbose
        self._conn = sqlite3.connect(ruta_db, check_same_thread=False,
                                     isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")

    def cerrar(self):
        self._conn.close()

    # -------------------------------------------------------------------------
    # PUNTO DE ENTRADA PRINCIPAL
    # -------------------------------------------------------------------------

    def etiquetar_todo(self, dry_run: bool = False) -> dict:
        """
        Etiqueta todos los snapshots sin etiqueta de sesiones cerradas.
        Retorna diccionario de estadisticas.
        """
        sesiones = self._obtener_sesiones_sin_etiquetar()
        if not sesiones:
            if self.verbose:
                print(f"{DIM}No hay sesiones sin etiquetar.{RST}")
            return {"sesiones": 0, "snapshots": 0, "distribucion": {}}

        total_snaps = 0
        distribucion_global: dict[str, int] = {}
        procesadas = 0
        omitidas = 0

        for s in sesiones:
            snaps = self._obtener_snapshots(s["id"])
            if len(snaps) < MIN_SNAPS_SESION:
                omitidas += 1
                continue

            etiquetas = self._etiquetar_sesion(snaps, float(s["mfe_pct"] or 0))
            n = len(etiquetas)
            total_snaps += n

            for e in etiquetas:
                accion = e["accion_optima"]
                distribucion_global[accion] = distribucion_global.get(accion, 0) + 1

            if not dry_run:
                self._escribir_etiquetas(etiquetas)

            procesadas += 1
            if self.verbose:
                self._imprimir_progreso(s, etiquetas)

        stats = {
            "sesiones_procesadas": procesadas,
            "sesiones_omitidas": omitidas,
            "snapshots_etiquetados": total_snaps,
            "distribucion": distribucion_global,
            "dry_run": dry_run,
        }
        return stats

    def etiquetar_sesion(self, id_sesion: int, dry_run: bool = False) -> dict:
        """Etiqueta una sesion especifica por ID."""
        row = self._conn.execute(
            "SELECT * FROM gestion_sesiones WHERE id = ?", (id_sesion,)
        ).fetchone()
        if not row:
            raise ValueError(f"Sesion {id_sesion} no encontrada")
        if not row["timestamp_cierre"]:
            raise ValueError(f"Sesion {id_sesion} todavia abierta — no se puede etiquetar")

        snaps = self._obtener_snapshots(id_sesion)
        if len(snaps) < MIN_SNAPS_SESION:
            return {"sesiones_procesadas": 0, "sesiones_omitidas": 1,
                    "snapshots_etiquetados": 0, "distribucion": {}}

        etiquetas = self._etiquetar_sesion(snaps, float(row["mfe_pct"] or 0))
        if not dry_run:
            self._escribir_etiquetas(etiquetas)
        if self.verbose:
            self._imprimir_progreso(dict(row), etiquetas)

        dist: dict[str, int] = {}
        for e in etiquetas:
            dist[e["accion_optima"]] = dist.get(e["accion_optima"], 0) + 1
        return {"sesiones_procesadas": 1, "sesiones_omitidas": 0,
                "snapshots_etiquetados": len(etiquetas), "distribucion": dist}

    # -------------------------------------------------------------------------
    # ALGORITMO DE ETIQUETADO
    # -------------------------------------------------------------------------

    def _etiquetar_sesion(self, snapshots: list, mfe_sesion: float) -> list:
        """
        Asigna accion_optima y reward_retrospectivo a cada snapshot.

        Parametros:
            snapshots  : lista de dicts ordenados por tiempo (ASC)
            mfe_sesion : mejor PnL de la sesion completa (para normalizar)

        Logica:
            Para cada snapshot en posicion i:
              - pnl_futuro   = pnl de todos los snapshots > i
              - mfe_futuro   = max(pnl_futuro)
              - upside       = max(0, mfe_futuro - pnl_actual)
              - post_pico    = pnl_actual > mfe_futuro + GRACIA_PEAK

            Decision:
              1. Si upside >= UPSIDE_MINIMO y no estamos post-pico → HOLD
              2. Si estamos post-pico y pnl > UMBRAL_TRAILING → TRAILING
              3. Si pnl > UMBRAL_REDUCIR → REDUCIR
              4. Si pnl > UMBRAL_TRAILING → TRAILING
              5. Si pnl > UMBRAL_BE_AGRESIVO y sin BE → BE_AGRESIVO
              6. Si pnl > UMBRAL_BE_MIN y sin BE → BE_CONSERVADOR
              7. En otro caso → HOLD

            Reward:
              - HOLD        : upside disponible (lo que ganamos esperando)
              - TRAILING    : pnl_actual (capturamos lo acumulado)
              - REDUCIR     : pnl_actual * 0.5 (capturamos la mitad)
              - BE_AGRESIVO : pnl_actual * 0.4 (protegemos ganancia parcial)
              - BE_CONSERVADOR: pnl_actual * 0.2 (protegemos capital)
        """
        n = len(snapshots)
        pnls = [float(s.get("pnl_pct") or 0.0) for s in snapshots]
        resultados = []

        for i, snap in enumerate(snapshots):
            pnl_actual = pnls[i]

            # Trayectoria futura
            pnl_futuro = pnls[i + 1:] if i < n - 1 else []
            mfe_futuro = max(pnl_futuro) if pnl_futuro else pnl_actual

            upside = max(0.0, mfe_futuro - pnl_actual)
            post_pico = pnl_actual > (mfe_futuro + GRACIA_PEAK)

            be_activo = bool(snap.get("be_activado"))
            trail_activo = bool(snap.get("trailing_activado"))

            # --- Clasificacion ---
            if upside >= UPSIDE_MINIMO and not post_pico:
                # Todavia hay upside significativo
                accion = "HOLD"
                reward = upside

            elif post_pico and pnl_actual >= UMBRAL_TRAILING:
                # Pasamos el pico con ganancia buena → trailing para proteger
                accion = "TRAILING"
                reward = pnl_actual

            elif pnl_actual >= UMBRAL_REDUCIR:
                # Ganancia alta → reducir/capturar
                accion = "REDUCIR"
                reward = pnl_actual * 0.5

            elif pnl_actual >= UMBRAL_TRAILING and not trail_activo:
                # Zona de trailing no activado
                accion = "TRAILING"
                reward = pnl_actual

            elif pnl_actual >= UMBRAL_BE_AGRESIVO and not be_activo:
                # Ganancia moderada → mover SL a zona positiva
                accion = "BE_AGRESIVO"
                reward = pnl_actual * 0.4

            elif pnl_actual >= UMBRAL_BE_MIN and not be_activo:
                # Ganancia minima → mover SL a entrada
                accion = "BE_CONSERVADOR"
                reward = pnl_actual * 0.2

            else:
                # Sin señal clara → esperar
                accion = "HOLD"
                reward = max(0.0, mfe_futuro)

            resultados.append({
                "id_snapshot": snap["id"],
                "accion_optima": accion,
                "reward_retrospectivo": round(reward, 8),
            })

        return resultados

    # -------------------------------------------------------------------------
    # PERSISTENCIA
    # -------------------------------------------------------------------------

    def _escribir_etiquetas(self, etiquetas: list):
        """Actualiza accion_optima y reward_retrospectivo en batch."""
        datos = [
            (e["accion_optima"], e["reward_retrospectivo"], e["id_snapshot"])
            for e in etiquetas
        ]
        self._conn.executemany(
            """UPDATE gestion_snapshots
               SET accion_optima = ?, reward_retrospectivo = ?
               WHERE id = ?""",
            datos
        )

    # -------------------------------------------------------------------------
    # CONSULTAS
    # -------------------------------------------------------------------------

    def _obtener_sesiones_sin_etiquetar(self) -> list:
        """
        Retorna sesiones cerradas que tienen al menos un snapshot sin etiquetar.
        """
        rows = self._conn.execute(
            """SELECT DISTINCT gs.*
               FROM gestion_sesiones gs
               JOIN gestion_snapshots sn ON sn.id_sesion = gs.id
               WHERE gs.timestamp_cierre IS NOT NULL
                 AND sn.accion_optima IS NULL
               ORDER BY gs.id ASC"""
        ).fetchall()
        return [dict(r) for r in rows]

    def _obtener_snapshots(self, id_sesion: int) -> list:
        rows = self._conn.execute(
            """SELECT * FROM gestion_snapshots
               WHERE id_sesion = ? ORDER BY id ASC""",
            (id_sesion,)
        ).fetchall()
        return [dict(r) for r in rows]

    def estadisticas_db(self) -> dict:
        """Estadisticas generales del estado de etiquetado."""
        r = self._conn.execute(
            """SELECT
               COUNT(*) as total,
               SUM(CASE WHEN accion_optima IS NOT NULL THEN 1 ELSE 0 END) as etiquetados,
               SUM(CASE WHEN accion_optima IS NULL THEN 1 ELSE 0 END) as pendientes
               FROM gestion_snapshots"""
        ).fetchone()
        dist = self._conn.execute(
            """SELECT accion_optima, COUNT(*) as n
               FROM gestion_snapshots
               WHERE accion_optima IS NOT NULL
               GROUP BY accion_optima
               ORDER BY n DESC"""
        ).fetchall()
        return {
            "total_snapshots": r["total"],
            "etiquetados": r["etiquetados"],
            "pendientes": r["pendientes"],
            "distribucion": {row["accion_optima"]: row["n"] for row in dist},
        }

    # -------------------------------------------------------------------------
    # DISPLAY
    # -------------------------------------------------------------------------

    def _imprimir_progreso(self, sesion: dict, etiquetas: list):
        dist: dict[str, int] = {}
        for e in etiquetas:
            dist[e["accion_optima"]] = dist.get(e["accion_optima"], 0) + 1

        pnl = sesion.get("pnl_pct_final", 0) or 0
        mfe = sesion.get("mfe_pct", 0) or 0
        pnl_c = G if pnl >= 0 else R
        sym = sesion.get("symbol", "?")
        direc = sesion.get("direccion", "?")
        dir_c = G if direc == "LONG" else R

        print(
            f"  {DIM}#{sesion['id']:>4}{RST}  "
            f"{dir_c}{direc:<5}{RST}  "
            f"{W}{sym:<10}{RST}  "
            f"PnL:{pnl_c}{pnl*100:>+6.3f}%{RST}  "
            f"MFE:{G}{mfe*100:>6.3f}%{RST}  "
            f"snaps:{W}{len(etiquetas):>4}{RST}  "
            + "  ".join(
                f"{DIM}{a[0]}{a[1] if len(a)>1 else ''}:{RST}{W}{n}{RST}"
                for a, n in sorted(dist.items())
            )
        )


# =============================================================================
# UTILIDADES PARA LLAMADA DESDE OTROS MODULOS
# =============================================================================

def etiquetar_db(ruta_db: str, dry_run: bool = False,
                 id_sesion: Optional[int] = None) -> dict:
    """
    Funcion de conveniencia para llamar desde otros scripts.

    Ejemplo:
        from dep_gestion_posicion.etiquetador_retrospectivo import etiquetar_db
        stats = etiquetar_db("registro/gestion_2026_04.db")
    """
    etq = EtiquetadorRetrospectivo(ruta_db)
    try:
        if id_sesion is not None:
            return etq.etiquetar_sesion(id_sesion, dry_run=dry_run)
        return etq.etiquetar_todo(dry_run=dry_run)
    finally:
        etq.cerrar()


def _encontrar_db_mes_actual() -> Optional[str]:
    """Busca la DB del mes actual en /registro/ desde el directorio actual."""
    mes = datetime.now().strftime("%Y_%m")
    candidatos = [
        os.path.join("registro", f"gestion_{mes}.db"),
        os.path.join("..", "registro", f"gestion_{mes}.db"),
    ]
    for c in candidatos:
        if os.path.exists(c):
            return os.path.abspath(c)
    return None


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Etiquetador Retrospectivo — Fase 2 Gestion de Posiciones"
    )
    parser.add_argument("--db",
                        help="Ruta a la DB (default: registro/gestion_YYYY_MM.db)")
    parser.add_argument("--sesion", type=int, default=None,
                        help="ID de sesion especifica a etiquetar")
    parser.add_argument("--dry-run", action="store_true",
                        help="Mostrar sin escribir")
    parser.add_argument("--stats", action="store_true",
                        help="Solo mostrar estadisticas de la DB")
    args = parser.parse_args()

    # Resolver ruta de la DB
    ruta_db = args.db
    if not ruta_db:
        ruta_db = _encontrar_db_mes_actual()
    if not ruta_db:
        # Buscar cualquier gestion_*.db en /registro/
        for r in ["registro", os.path.join("..", "registro")]:
            if os.path.isdir(r):
                dbs = sorted(
                    [os.path.join(r, f) for f in os.listdir(r) if f.startswith("gestion_") and f.endswith(".db")],
                    reverse=True
                )
                if dbs:
                    ruta_db = dbs[0]
                    break
    if not ruta_db:
        print(f"{R}No se encontro ninguna DB de gestion.{RST}")
        print(f"  Usa --db para especificar la ruta.")
        sys.exit(1)

    print(f"\n{BOLD}{C}{'═'*60}{RST}")
    print(f"{BOLD}  ETIQUETADOR RETROSPECTIVO — Fase 2{RST}")
    print(f"{BOLD}{C}{'═'*60}{RST}")
    print(f"  DB:      {W}{ruta_db}{RST}")
    if args.dry_run:
        print(f"  Modo:    {Y}DRY-RUN (sin escritura){RST}")
    print()

    try:
        etq = EtiquetadorRetrospectivo(ruta_db, verbose=True)
    except FileNotFoundError as e:
        print(f"{R}{e}{RST}")
        sys.exit(1)

    try:
        # Solo estadisticas
        if args.stats:
            s = etq.estadisticas_db()
            print(f"  Total snapshots : {W}{s['total_snapshots']}{RST}")
            pct = (s["etiquetados"] / s["total_snapshots"] * 100) if s["total_snapshots"] else 0
            print(f"  Etiquetados     : {G}{s['etiquetados']}{RST}  ({pct:.1f}%)")
            print(f"  Pendientes      : {Y}{s['pendientes']}{RST}")
            if s["distribucion"]:
                print(f"\n  {BOLD}Distribucion de acciones:{RST}")
                total_et = sum(s["distribucion"].values())
                for accion, n in sorted(s["distribucion"].items(), key=lambda x: -x[1]):
                    barra = "█" * int(n / total_et * 30)
                    pct_a = n / total_et * 100
                    print(f"    {W}{accion:<18}{RST} {G}{barra:<30}{RST} {DIM}{n:>5}{RST} ({pct_a:.1f}%)")
            print(f"{BOLD}{C}{'═'*60}{RST}\n")
            return

        # Etiquetar
        if args.sesion:
            stats = etq.etiquetar_sesion(args.sesion, dry_run=args.dry_run)
        else:
            print(f"  Sesiones pendientes de etiquetado:")
            print(f"  {DIM}{'ID':>4}  {'Dir':<5}  {'Symbol':<10}  {'PnL':>7}  {'MFE':>7}  {'Snaps':>5}  Distribucion{RST}")
            print(f"  {'─'*62}")
            stats = etq.etiquetar_todo(dry_run=args.dry_run)

        # Resumen final
        print(f"\n{BOLD}{C}{'═'*60}{RST}")
        print(f"  {G}Sesiones procesadas : {stats['sesiones_procesadas']}{RST}")
        if stats.get("sesiones_omitidas"):
            print(f"  {DIM}Sesiones omitidas   : {stats['sesiones_omitidas']} (< {MIN_SNAPS_SESION} snaps){RST}")
        print(f"  {G}Snapshots etiquetados: {stats['snapshots_etiquetados']}{RST}")
        if args.dry_run:
            print(f"  {Y}[DRY-RUN] No se escribio nada en la DB{RST}")

        if stats.get("distribucion"):
            print(f"\n  {BOLD}Distribucion de acciones (esta ejecucion):{RST}")
            total = sum(stats["distribucion"].values())
            for accion, n in sorted(stats["distribucion"].items(), key=lambda x: -x[1]):
                barra = "█" * int(n / total * 30) if total else ""
                pct = n / total * 100 if total else 0
                print(f"    {W}{accion:<18}{RST} {G}{barra:<30}{RST} {DIM}{n:>5}{RST} ({pct:.1f}%)")

        print(f"{BOLD}{C}{'═'*60}{RST}\n")

    finally:
        etq.cerrar()


if __name__ == "__main__":
    main()
