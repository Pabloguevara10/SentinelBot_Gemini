# =============================================================================
# NOMBRE: gestor_cartera_spot.py
# UBICACION: /dep_spot/
# OBJETIVO: Administra la billetera spot, las posiciones abiertas y el P&L.
#           Persiste el estado en SQLite para sobrevivir reinicios del bot.
#
# RESPONSABILIDADES:
#   - Leer saldo USDT y activo base de la billetera spot de Binance
#   - Registrar compras (tramos) y ventas en la DB local
#   - Calcular precio promedio de entrada ponderado entre tramos
#   - Calcular P&L realizado y no realizado
#   - Verificar si TP1, TP2 o SL han sido alcanzados
# =============================================================================

import os
import sqlite3
import threading
from datetime import datetime
from typing import Optional, List, Dict

from dep_spot.config_spot import (
    RESERVA_MINIMA_PCT, USDT_MINIMO_ORDEN,
    TP1_PCT, TP2_PCT, SL_PCT,
    TP1_FRACCION, TP2_FRACCION,
)

_SCHEMA_SPOT = """
CREATE TABLE IF NOT EXISTS posiciones_spot (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol              TEXT NOT NULL,
    tramo               INTEGER NOT NULL DEFAULT 1,
    precio_entrada      REAL NOT NULL,
    cantidad            REAL NOT NULL,
    usdt_invertido      REAL NOT NULL,
    precio_tp1          REAL,
    precio_tp2          REAL,
    precio_sl           REAL,
    precio_actual       REAL DEFAULT 0.0,
    pnl_pct             REAL DEFAULT 0.0,
    tp1_ejecutado       INTEGER DEFAULT 0,
    tp2_ejecutado       INTEGER DEFAULT 0,
    estado              TEXT DEFAULT 'ABIERTA',
    timestamp_entrada   TEXT,
    timestamp_cierre    TEXT,
    razon_cierre        TEXT,
    orden_compra_id     TEXT,
    orden_venta_tp1_id  TEXT,
    orden_venta_tp2_id  TEXT
);

CREATE TABLE IF NOT EXISTS eventos_spot (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tipo        TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    precio      REAL NOT NULL,
    cantidad    REAL NOT NULL,
    usdt        REAL NOT NULL,
    id_posicion INTEGER,
    timestamp   TEXT,
    detalle     TEXT
);

CREATE INDEX IF NOT EXISTS idx_pos_spot_estado  ON posiciones_spot(estado);
CREATE INDEX IF NOT EXISTS idx_pos_spot_symbol  ON posiciones_spot(symbol);
CREATE INDEX IF NOT EXISTS idx_ev_spot_symbol   ON eventos_spot(symbol);
"""


class GestorCarteraSpot:
    """
    Gestiona billetera, posiciones y P&L del departamento spot.

    Thread-safe via RLock interno.
    """

    def __init__(self, client, symbol: str,
                 directorio_registro: Optional[str] = None,
                 bitacora=None):
        self.client   = client
        self.symbol   = symbol
        self.bitacora = bitacora
        self._lock    = threading.RLock()

        # Resolver directorio de registro
        if directorio_registro is None:
            try:
                import sys, os as _os
                _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
                if _root not in sys.path:
                    sys.path.insert(0, _root)
                from dep_herramientas.gestor_simbolos import GestorSimbolos
                directorio_registro = GestorSimbolos().ruta_registro
            except Exception:
                directorio_registro = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registro"
                )

        os.makedirs(directorio_registro, exist_ok=True)
        mes = datetime.now().strftime("%Y_%m")
        self._ruta_db = os.path.join(directorio_registro, f"spot_{mes}.db")
        self._conn    = self._abrir_db()
        self._aplicar_schema()

        # Cache de saldos (se refresca cada 60s desde Binance)
        self._usdt_libre: float = 0.0
        self._asset_libre: float = 0.0
        self._ultima_sync_saldo: float = 0.0

        self._log("GestorCarteraSpot iniciado.")

    # -------------------------------------------------------------------------
    # BASE DE DATOS
    # -------------------------------------------------------------------------

    def _abrir_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._ruta_db, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _aplicar_schema(self):
        with self._lock:
            self._conn.executescript(_SCHEMA_SPOT)

    # -------------------------------------------------------------------------
    # SALDOS DE BILLETERA SPOT
    # -------------------------------------------------------------------------

    def sincronizar_saldos(self, forzar: bool = False) -> dict:
        """
        Lee los saldos de la billetera spot desde Binance.
        Cache de 60s para no saturar la API.

        Returns:
            dict con 'usdt_libre', 'asset_libre', 'asset_symbol'
        """
        import time
        ahora = time.time()
        if not forzar and (ahora - self._ultima_sync_saldo) < 60:
            return self._saldos_cache()

        base = self.symbol.replace("USDT", "")
        try:
            bal_usdt  = self.client.get_asset_balance(asset='USDT')
            bal_asset = self.client.get_asset_balance(asset=base)
            self._usdt_libre  = float(bal_usdt['free'])  if bal_usdt  else 0.0
            self._asset_libre = float(bal_asset['free']) if bal_asset else 0.0
            self._ultima_sync_saldo = ahora
        except Exception as e:
            self._log(f"WARN: no se pudo leer saldo spot ({e})", error=True)

        return self._saldos_cache()

    def _saldos_cache(self) -> dict:
        return {
            'usdt_libre':   round(self._usdt_libre, 4),
            'asset_libre':  round(self._asset_libre, 6),
            'asset_symbol': self.symbol.replace("USDT", ""),
        }

    def usdt_disponible_para_compra(self) -> float:
        """
        USDT disponible aplicando la reserva minima configurada.
        Ej: si hay 1000 USDT y RESERVA=20% → disponible = 800 USDT
        """
        total = self._usdt_libre
        return max(0.0, total * (1 - RESERVA_MINIMA_PCT))

    # -------------------------------------------------------------------------
    # POSICIONES
    # -------------------------------------------------------------------------

    def registrar_compra(self, tramo: int, precio: float,
                         cantidad: float, usdt_invertido: float,
                         orden_id: str) -> int:
        """
        Registra una compra nueva en la DB. Calcula TP1, TP2 y SL automaticamente.
        Retorna el id de la posicion creada.
        """
        tp1 = round(precio * (1 + TP1_PCT), 8)
        tp2 = round(precio * (1 + TP2_PCT), 8)
        sl  = round(precio * (1 - SL_PCT),  8)
        ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            cursor = self._conn.execute("""
                INSERT INTO posiciones_spot
                (symbol, tramo, precio_entrada, cantidad, usdt_invertido,
                 precio_tp1, precio_tp2, precio_sl, precio_actual,
                 estado, timestamp_entrada, orden_compra_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """, (self.symbol, tramo, precio, cantidad, usdt_invertido,
                  tp1, tp2, sl, precio, 'ABIERTA', ts, orden_id))
            pos_id = cursor.lastrowid

        self._registrar_evento('COMPRA', precio, cantidad, usdt_invertido, pos_id)
        self._log(f"Posicion #{pos_id} registrada: tramo {tramo} | "
                  f"{cantidad:.4f} @ {precio:.4f} | TP1={tp1:.4f} TP2={tp2:.4f} SL={sl:.4f}")
        return pos_id

    def actualizar_precio(self, precio_actual: float):
        """Actualiza el precio actual y P&L de todas las posiciones abiertas."""
        with self._lock:
            self._conn.execute("""
                UPDATE posiciones_spot
                SET precio_actual = ?,
                    pnl_pct = ROUND((? - precio_entrada) / precio_entrada * 100, 4)
                WHERE symbol = ? AND estado = 'ABIERTA'
            """, (precio_actual, precio_actual, self.symbol))

    def obtener_posiciones_abiertas(self) -> List[Dict]:
        """Retorna lista de posiciones spot abiertas para el simbolo activo."""
        with self._lock:
            rows = self._conn.execute("""
                SELECT * FROM posiciones_spot
                WHERE symbol = ? AND estado IN ('ABIERTA', 'PARCIAL')
                ORDER BY timestamp_entrada
            """, (self.symbol,)).fetchall()
        return [dict(r) for r in rows]

    def obtener_resumen_posicion(self) -> dict:
        """
        Calcula el resumen agregado de todos los tramos abiertos:
        precio promedio ponderado, cantidad total, usdt total invertido,
        P&L total no realizado.
        """
        abiertas = self.obtener_posiciones_abiertas()
        if not abiertas:
            return {'abierta': False, 'n_tramos': 0}

        total_usdt = sum(p['usdt_invertido'] for p in abiertas)
        total_qty  = sum(p['cantidad']       for p in abiertas)

        if total_qty > 0:
            precio_prom = total_usdt / total_qty
        else:
            precio_prom = 0.0

        precio_actual = abiertas[-1]['precio_actual'] if abiertas else 0.0
        pnl_pct = ((precio_actual - precio_prom) / precio_prom * 100) if precio_prom > 0 else 0.0

        return {
            'abierta':        True,
            'n_tramos':       len(abiertas),
            'tramos_ids':     [p['id'] for p in abiertas],
            'precio_prom':    round(precio_prom, 8),
            'cantidad_total': round(total_qty, 6),
            'usdt_invertido': round(total_usdt, 4),
            'precio_actual':  round(precio_actual, 8),
            'pnl_pct':        round(pnl_pct, 4),
            'pnl_usdt':       round(total_qty * (precio_actual - precio_prom), 4),
            'precio_tp1':     round(precio_prom * (1 + TP1_PCT), 8),
            'precio_tp2':     round(precio_prom * (1 + TP2_PCT), 8),
            'precio_sl':      round(precio_prom * (1 - SL_PCT),  8),
            'tp1_ok':         all(p['tp1_ejecutado'] for p in abiertas),
            'tp2_ok':         all(p['tp2_ejecutado'] for p in abiertas),
        }

    def registrar_venta_parcial(self, tipo: str, precio: float,
                                cantidad: float, usdt_recibidos: float,
                                orden_id: str):
        """Registra TP1 o TP2 ejecutado y actualiza flags en la DB."""
        abiertas = self.obtener_posiciones_abiertas()
        if not abiertas:
            return

        campo = 'tp1_ejecutado' if tipo == 'TP1' else 'tp2_ejecutado'
        nuevo_estado = 'PARCIAL'

        with self._lock:
            for p in abiertas:
                self._conn.execute(f"""
                    UPDATE posiciones_spot
                    SET {campo} = 1, estado = ?
                    WHERE id = ?
                """, (nuevo_estado, p['id']))

        self._registrar_evento(f'VENTA_{tipo}', precio, cantidad, usdt_recibidos, None)
        self._log(f"{tipo} ejecutado: {cantidad:.4f} @ {precio:.4f} ({usdt_recibidos:.2f} USDT)")

    def cerrar_posicion(self, precio: float, cantidad: float,
                        usdt_recibidos: float, razon: str, orden_id: str):
        """Cierra todos los tramos abiertos (SL, cierre manual o TP final)."""
        abiertas = self.obtener_posiciones_abiertas()
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            for p in abiertas:
                self._conn.execute("""
                    UPDATE posiciones_spot
                    SET estado = 'CERRADA', timestamp_cierre = ?, razon_cierre = ?
                    WHERE id = ?
                """, (ts, razon, p['id']))

        self._registrar_evento(f'CIERRE_{razon}', precio, cantidad, usdt_recibidos, None)
        self._log(f"Posicion cerrada [{razon}]: {cantidad:.4f} @ {precio:.4f} → {usdt_recibidos:.2f} USDT")

    def n_tramos_activos(self) -> int:
        """Cuenta los tramos activos para el simbolo."""
        with self._lock:
            row = self._conn.execute("""
                SELECT COUNT(*) FROM posiciones_spot
                WHERE symbol = ? AND estado IN ('ABIERTA', 'PARCIAL')
            """, (self.symbol,)).fetchone()
        return row[0] if row else 0

    # -------------------------------------------------------------------------
    # HISTORIAL
    # -------------------------------------------------------------------------

    def _registrar_evento(self, tipo, precio, cantidad, usdt, id_posicion):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._conn.execute("""
                INSERT INTO eventos_spot (tipo, symbol, precio, cantidad, usdt, id_posicion, timestamp)
                VALUES (?,?,?,?,?,?,?)
            """, (tipo, self.symbol, precio, cantidad, usdt, id_posicion, ts))

    def obtener_pnl_realizado_mes(self) -> float:
        """P&L realizado acumulado del mes en USDT."""
        with self._lock:
            row = self._conn.execute("""
                SELECT COALESCE(SUM(CASE WHEN tipo LIKE 'VENTA%' OR tipo LIKE 'CIERRE%'
                                    THEN usdt ELSE -usdt END), 0)
                FROM eventos_spot WHERE symbol = ?
            """, (self.symbol,)).fetchone()
        return round(row[0], 4) if row else 0.0

    # -------------------------------------------------------------------------
    # LOGGING
    # -------------------------------------------------------------------------

    def _log(self, msg: str, error: bool = False):
        hora = datetime.now().strftime("%H:%M:%S")
        print(f"[{hora}] [CarteraSpot] {msg}")
        if self.bitacora:
            try:
                if error:
                    self.bitacora.registrar_error("CarteraSpot", msg)
                else:
                    self.bitacora.registrar_actividad("CarteraSpot", msg)
            except Exception:
                pass
