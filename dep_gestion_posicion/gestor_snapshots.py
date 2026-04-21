# =============================================================================
# NOMBRE: gestor_snapshots.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Persistencia SQLite de sesiones y snapshots de monitoreo.
#           Patron identico a GestorRegistro (dep_registro) para compatibilidad.
#           NO depende de ningun modulo existente del ecosistema.
# =============================================================================

import os
import sqlite3
import threading
from datetime import datetime
from typing import Optional


class GestorSnapshots:
    """
    Gestiona la base de datos de observacion pasiva de posiciones.

    Tablas:
      - gestion_sesiones   : una fila por trade (resumen estadistico)
      - gestion_snapshots  : una fila cada ~10s (dataset de entrenamiento PPO)

    Rotacion mensual identica a GestorRegistro: gestion_YYYY_MM.db
    """

    def __init__(self, directorio_registro: Optional[str] = None):
        if directorio_registro is None:
            # Mismo directorio /registro/ que usa GestorRegistro
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            directorio_registro = os.path.join(project_root, "registro")
        os.makedirs(directorio_registro, exist_ok=True)
        self.directorio = directorio_registro

        self._lock = threading.RLock()
        self._mes_actual = datetime.now().strftime("%Y_%m")
        self._ruta_db = os.path.join(directorio_registro, f"gestion_{self._mes_actual}.db")
        self._conexion = self._abrir_conexion(self._ruta_db)
        self._aplicar_schema()

    # -------------------------------------------------------------------------
    # INFRAESTRUCTURA INTERNA
    # -------------------------------------------------------------------------
    def _abrir_conexion(self, ruta: str) -> sqlite3.Connection:
        conn = sqlite3.connect(ruta, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _aplicar_schema(self):
        ruta_schema = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "schema_gestion.sql"
        )
        with open(ruta_schema, "r", encoding="utf-8") as f:
            sql = f.read()
        with self._lock:
            self._conexion.executescript(sql)

    def _rotar_si_necesario(self):
        """Rota a nuevo archivo DB al cambiar de mes (igual que GestorRegistro)."""
        mes = datetime.now().strftime("%Y_%m")
        if mes != self._mes_actual:
            self._mes_actual = mes
            self._ruta_db = os.path.join(self.directorio, f"gestion_{mes}.db")
            self._conexion.close()
            self._conexion = self._abrir_conexion(self._ruta_db)
            self._aplicar_schema()

    def _ts(self) -> str:
        return datetime.now().isoformat(sep=" ", timespec="seconds")

    # -------------------------------------------------------------------------
    # SESIONES
    # -------------------------------------------------------------------------
    def abrir_sesion(self, id_posicion_local: int, symbol: str, direccion: str,
                     precio_entrada: float, cantidad: float,
                     estrategia_origen: str = None) -> int:
        """
        Registra el inicio del monitoreo de una posicion.
        Retorna el id de la sesion creada.
        """
        self._rotar_si_necesario()
        with self._lock:
            cur = self._conexion.execute(
                """INSERT INTO gestion_sesiones
                   (id_posicion_local, symbol, direccion, precio_entrada,
                    cantidad, estrategia_origen, timestamp_apertura)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (id_posicion_local, symbol, direccion, precio_entrada,
                 cantidad, estrategia_origen, self._ts())
            )
            return cur.lastrowid

    def cerrar_sesion(self, id_sesion: int, precio_cierre: float,
                      pnl_pct_final: float, mfe_pct: float, mae_pct: float,
                      n_snapshots: int):
        """
        Completa la sesion al detectar el cierre de la posicion.
        Calcula eficiencia de salida: cuanto del MFE maximo se capturo.
        """
        eficiencia = (pnl_pct_final / mfe_pct) if mfe_pct and mfe_pct > 0 else None
        duracion = self._calcular_duracion(id_sesion)
        with self._lock:
            self._conexion.execute(
                """UPDATE gestion_sesiones SET
                   timestamp_cierre = ?, precio_cierre = ?,
                   pnl_pct_final = ?, mfe_pct = ?, mae_pct = ?,
                   eficiencia_salida = ?, duracion_segundos = ?, n_snapshots = ?
                   WHERE id = ?""",
                (self._ts(), precio_cierre, pnl_pct_final, mfe_pct, mae_pct,
                 eficiencia, duracion, n_snapshots, id_sesion)
            )

    def _calcular_duracion(self, id_sesion: int) -> Optional[int]:
        row = self._conexion.execute(
            "SELECT timestamp_apertura FROM gestion_sesiones WHERE id = ?",
            (id_sesion,)
        ).fetchone()
        if not row:
            return None
        try:
            ts_ap = datetime.fromisoformat(row["timestamp_apertura"])
            return int((datetime.now() - ts_ap).total_seconds())
        except Exception:
            return None

    def sesion_existe(self, id_posicion_local: int) -> Optional[int]:
        """Retorna id_sesion si ya hay una sesion abierta para esta posicion, None si no."""
        row = self._conexion.execute(
            """SELECT id FROM gestion_sesiones
               WHERE id_posicion_local = ? AND timestamp_cierre IS NULL
               ORDER BY id DESC LIMIT 1""",
            (id_posicion_local,)
        ).fetchone()
        return row["id"] if row else None

    # -------------------------------------------------------------------------
    # SNAPSHOTS
    # -------------------------------------------------------------------------
    def registrar_snapshot(self, id_sesion: int, id_posicion_local: int,
                           symbol: str, direccion: str,
                           precio_actual: float, precio_entrada: float,
                           pnl_pct: float, pnl_max: float, pnl_min: float,
                           tiempo_en_trade_seg: int,
                           ind_1m: dict, ind_5m: dict,
                           sl_actual: float, tp_actual: float,
                           be_activado: bool, trailing_activado: bool) -> int:
        """
        Graba un snapshot de estado. Retorna el id del snapshot.
        ind_1m / ind_5m: dicts con claves rsi, macd_hist, atr, atr_norm, vol_rel
        """
        distancia_sl = None
        if sl_actual and precio_actual:
            distancia_sl = abs(precio_actual - sl_actual) / precio_actual

        with self._lock:
            cur = self._conexion.execute(
                """INSERT INTO gestion_snapshots (
                    id_sesion, id_posicion_local, symbol, direccion, timestamp,
                    precio_actual, precio_entrada, pnl_pct,
                    pnl_maximo_hasta_ahora, pnl_minimo_hasta_ahora,
                    tiempo_en_trade_seg,
                    rsi_1m, macd_hist_1m, atr_1m, atr_norm_1m, volumen_relativo_1m,
                    rsi_5m, macd_hist_5m, atr_5m, atr_norm_5m,
                    sl_actual, tp_actual, be_activado, trailing_activado,
                    distancia_sl_pct
                ) VALUES (
                    ?,?,?,?,?,
                    ?,?,?,?,?,?,
                    ?,?,?,?,?,
                    ?,?,?,?,
                    ?,?,?,?,?
                )""",
                (
                    id_sesion, id_posicion_local, symbol, direccion, self._ts(),
                    precio_actual, precio_entrada, pnl_pct,
                    pnl_max, pnl_min, tiempo_en_trade_seg,
                    ind_1m.get("rsi"), ind_1m.get("macd_hist"),
                    ind_1m.get("atr"), ind_1m.get("atr_norm"),
                    ind_1m.get("vol_rel"),
                    ind_5m.get("rsi"), ind_5m.get("macd_hist"),
                    ind_5m.get("atr"), ind_5m.get("atr_norm"),
                    sl_actual, tp_actual,
                    int(be_activado), int(trailing_activado),
                    distancia_sl,
                )
            )
            return cur.lastrowid

    def contar_snapshots(self, id_sesion: int) -> int:
        row = self._conexion.execute(
            "SELECT COUNT(*) as n FROM gestion_snapshots WHERE id_sesion = ?",
            (id_sesion,)
        ).fetchone()
        return row["n"] if row else 0

    # -------------------------------------------------------------------------
    # CONSULTAS PARA FASE 2 (ETIQUETADOR) Y FASE 3 (ENTRENAMIENTO)
    # -------------------------------------------------------------------------
    def obtener_sesiones_cerradas(self, symbol: str = None,
                                  limit: int = 500) -> list:
        """Retorna sesiones completas para el etiquetador retrospectivo."""
        if symbol:
            rows = self._conexion.execute(
                """SELECT * FROM gestion_sesiones
                   WHERE timestamp_cierre IS NOT NULL AND symbol = ?
                   ORDER BY id DESC LIMIT ?""",
                (symbol, limit)
            ).fetchall()
        else:
            rows = self._conexion.execute(
                """SELECT * FROM gestion_sesiones
                   WHERE timestamp_cierre IS NOT NULL
                   ORDER BY id DESC LIMIT ?""",
                (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def obtener_snapshots_sesion(self, id_sesion: int) -> list:
        """Retorna todos los snapshots de una sesion para entrenamiento."""
        rows = self._conexion.execute(
            """SELECT * FROM gestion_snapshots
               WHERE id_sesion = ? ORDER BY id ASC""",
            (id_sesion,)
        ).fetchall()
        return [dict(r) for r in rows]

    def resumen_estadistico(self) -> dict:
        """Estadisticas globales del mes actual para diagnostico."""
        row = self._conexion.execute(
            """SELECT
                COUNT(*) as total_sesiones,
                SUM(CASE WHEN timestamp_cierre IS NOT NULL THEN 1 ELSE 0 END) as cerradas,
                AVG(pnl_pct_final) as pnl_promedio,
                AVG(mfe_pct) as mfe_promedio,
                AVG(eficiencia_salida) as eficiencia_promedio,
                SUM(n_snapshots) as total_snapshots
               FROM gestion_sesiones"""
        ).fetchone()
        return dict(row) if row else {}
