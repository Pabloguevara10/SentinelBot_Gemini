# =============================================================================
# NOMBRE: monitor_pasivo.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Observacion pasiva de posiciones abiertas en hilo de fondo.
#           Registra snapshots de precio + indicadores cada INTERVALO_SEG.
#           NO coloca ordenes. NO modifica nada en el bot principal.
#           Todo el aprendizaje viene de observar, nunca de actuar.
#
# ARQUITECTURA:
#   MonitorPasivo corre como daemon thread (muere con el proceso principal).
#   Lee posiciones desde GestorRegistro (SQLite local, Pilar 1).
#   Lee precio y klines desde Binance (datos de mercado, no posiciones).
#   Escribe snapshots en GestorSnapshots (DB separada: gestion_YYYY_MM.db).
#
# FASE 1 — Solo observacion. Las Fases 2-4 se construyen sobre estos datos.
# =============================================================================

import time
import threading
import traceback
from datetime import datetime
from typing import Optional, Dict, Tuple

try:
    import pandas as pd
    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False

from dep_gestion_posicion.gestor_snapshots import GestorSnapshots


# =============================================================================
# CALCULO DE INDICADORES (sin dependencias externas)
# =============================================================================

def _rsi(serie: "pd.Series", periodo: int = 14) -> float:
    """RSI clasico de Wilder. Retorna el ultimo valor."""
    if len(serie) < periodo + 1:
        return float("nan")
    delta = serie.diff()
    ganancia = delta.clip(lower=0)
    perdida = (-delta).clip(lower=0)
    avg_g = ganancia.ewm(alpha=1 / periodo, adjust=False).mean()
    avg_p = perdida.ewm(alpha=1 / periodo, adjust=False).mean()
    rs = avg_g / avg_p.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def _macd_histogram(serie: "pd.Series",
                    rapido: int = 12, lento: int = 26, señal: int = 9) -> float:
    """Histograma MACD (MACD_line - Signal_line). Retorna el ultimo valor."""
    if len(serie) < lento + señal:
        return float("nan")
    ema_r = serie.ewm(span=rapido, adjust=False).mean()
    ema_l = serie.ewm(span=lento, adjust=False).mean()
    macd = ema_r - ema_l
    signal = macd.ewm(span=señal, adjust=False).mean()
    return float((macd - signal).iloc[-1])


def _atr(high: "pd.Series", low: "pd.Series",
         close: "pd.Series", periodo: int = 14) -> float:
    """ATR de Wilder. Retorna el ultimo valor."""
    if len(close) < periodo + 1:
        return float("nan")
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / periodo, adjust=False).mean()
    return float(atr.iloc[-1])


def _vol_relativo(volumen: "pd.Series", ventana: int = 20) -> float:
    """Volumen actual / promedio de N periodos anteriores."""
    if len(volumen) < ventana + 1:
        return float("nan")
    promedio = volumen.iloc[-ventana - 1:-1].mean()
    return float(volumen.iloc[-1] / promedio) if promedio > 0 else float("nan")


def _calcular_indicadores(klines_raw: list) -> dict:
    """
    Convierte klines de Binance en DataFrame y calcula todos los indicadores.
    klines_raw: lista de [open_time, open, high, low, close, volume, ...]
    Retorna dict con: rsi, macd_hist, atr, atr_norm, vol_rel
    """
    resultado = {
        "rsi": None, "macd_hist": None,
        "atr": None, "atr_norm": None, "vol_rel": None,
    }
    if not _PANDAS_OK or not klines_raw or len(klines_raw) < 30:
        return resultado

    df = pd.DataFrame(klines_raw, columns=[
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_vol", "n_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    try:
        resultado["rsi"]       = _rsi(df["close"])
        resultado["macd_hist"] = _macd_histogram(df["close"])
        atr_val                = _atr(df["high"], df["low"], df["close"])
        precio_ref             = float(df["close"].iloc[-1])
        resultado["atr"]       = atr_val
        resultado["atr_norm"]  = (atr_val / precio_ref) if precio_ref > 0 else None
        resultado["vol_rel"]   = _vol_relativo(df["volume"])
    except Exception:
        pass

    return resultado


# =============================================================================
# MONITOR PASIVO
# =============================================================================

class MonitorPasivo:
    """
    Hilo de fondo que observa posiciones abiertas y registra snapshots.

    Uso:
        monitor = MonitorPasivo(client=client, gestor_registro=registro,
                                symbol="AAVEUSDT")
        monitor.iniciar()          # arranca el daemon thread
        # ... bot opera normalmente ...
        monitor.detener()          # paro limpio al cerrar el bot

    El monitor es completamente pasivo: lee, calcula, graba. Nunca toca ordenes.
    """

    INTERVALO_SEG = 15          # Cada cuantos segundos registra un snapshot
    CACHE_1M_SEG  = 30          # TTL cache de klines 1m
    CACHE_5M_SEG  = 90          # TTL cache de klines 5m
    N_KLINES      = 60          # Velas a pedir para indicadores fiables

    def __init__(self, client, gestor_registro, symbol: str,
                 bitacora=None, directorio_registro: Optional[str] = None,
                 intervalo_seg_override: Optional[int] = None):
        """
        Args:
            client                : instancia de binance.Client (ya conectado)
            gestor_registro       : instancia de GestorRegistro (dep_registro)
            symbol                : par a monitorizar (ej: "AAVEUSDT")
            bitacora              : instancia de BitacoraCentral (opcional)
            directorio_registro   : ruta al directorio /registro/ (opcional)
            intervalo_seg_override: sobreescribe INTERVALO_SEG para pruebas
        """
        self.client   = client
        self.registro = gestor_registro
        self.symbol   = symbol
        self.bitacora = bitacora
        if intervalo_seg_override:
            self.INTERVALO_SEG = intervalo_seg_override

        self._gestor_snap = GestorSnapshots(directorio_registro)

        # Estado en memoria por sesion: {id_posicion_local: {...}}
        self._sesiones: Dict[int, dict] = {}

        # Cache de klines: {("AAVEUSDT", "1m"): (timestamp_fetch, raw_list)}
        self._cache_klines: Dict[str, Tuple[float, list]] = {}
        self._lock_cache = threading.Lock()

        # Control del hilo
        self._activo = threading.Event()
        self._hilo: Optional[threading.Thread] = None

    # -------------------------------------------------------------------------
    # CONTROL DEL HILO
    # -------------------------------------------------------------------------
    def iniciar(self):
        """Arranca el hilo de monitoreo en modo daemon."""
        if self._hilo and self._hilo.is_alive():
            return
        self._activo.set()
        self._hilo = threading.Thread(
            target=self._bucle_principal,
            name="MonitorGestionPasivo",
            daemon=True,
        )
        self._hilo.start()
        self._log("Monitor pasivo iniciado.")

    def detener(self):
        """Para el hilo de forma limpia."""
        self._activo.clear()
        if self._hilo:
            self._hilo.join(timeout=self.INTERVALO_SEG + 5)
        self._log("Monitor pasivo detenido.")

    @property
    def esta_activo(self) -> bool:
        return self._hilo is not None and self._hilo.is_alive()

    # -------------------------------------------------------------------------
    # BUCLE PRINCIPAL
    # -------------------------------------------------------------------------
    def _bucle_principal(self):
        while self._activo.is_set():
            try:
                self._ciclo_monitoreo()
            except Exception as e:
                self._log_error(f"Error en ciclo de monitoreo: {e}\n{traceback.format_exc()}")
            # Esperar el intervalo, pero respetando la señal de parada
            self._activo.wait(timeout=self.INTERVALO_SEG)

    def _ciclo_monitoreo(self):
        """Un ciclo completo: leer posiciones → calcular → grabar."""
        # 1. Leer posiciones abiertas desde SQLite (Pilar 1 — no llama a Binance)
        try:
            posiciones = self.registro.obtener_posiciones_abiertas(self.symbol)
        except Exception as e:
            self._log_error(f"No se pudo leer posiciones de SQLite: {e}")
            return

        ids_activos = {p["id_local"] for p in posiciones}

        # 2. Detectar sesiones que cerraron (posicion desaparecio de SQLite)
        for id_pos in list(self._sesiones.keys()):
            if id_pos not in ids_activos:
                self._cerrar_sesion(id_pos)

        # 3. Si no hay posiciones activas, no hay nada que hacer
        if not posiciones:
            return

        # 4. Obtener precio actual y klines UNA sola vez por ciclo
        try:
            ticker = self.client.futures_symbol_ticker(symbol=self.symbol)
            precio_actual = float(ticker["price"])
        except Exception as e:
            self._log_error(f"No se pudo obtener precio: {e}")
            return

        klines_1m = self._obtener_klines("1m")
        klines_5m = self._obtener_klines("5m")
        ind_1m    = _calcular_indicadores(klines_1m)
        ind_5m    = _calcular_indicadores(klines_5m)

        # 5. Obtener ordenes de proteccion actuales (SL/TP) de Binance
        sl_actual, tp_actual = self._leer_sl_tp()

        # 6. Procesar cada posicion
        for pos in posiciones:
            self._procesar_posicion(pos, precio_actual, ind_1m, ind_5m,
                                    sl_actual, tp_actual)

    # -------------------------------------------------------------------------
    # GESTION DE SESIONES
    # -------------------------------------------------------------------------
    def _procesar_posicion(self, pos: dict, precio_actual: float,
                           ind_1m: dict, ind_5m: dict,
                           sl_actual: float, tp_actual: float):
        """Actualiza o crea la sesion de una posicion y graba el snapshot."""
        id_pos       = pos["id_local"]
        direccion    = str(pos.get("direccion", "")).upper()
        precio_entr  = float(pos.get("precio_entrada", 0))
        cantidad     = float(pos.get("cantidad", 0))
        estrategia   = pos.get("estrategia_origen", "")
        ts_apertura  = pos.get("timestamp_apertura", "")

        if precio_entr == 0:
            return  # Precio de entrada desconocido — no podemos calcular PnL

        # PnL actual
        if direccion == "LONG":
            pnl_pct = (precio_actual - precio_entr) / precio_entr
        else:
            pnl_pct = (precio_entr - precio_actual) / precio_entr

        # Abrir sesion nueva si es necesario
        if id_pos not in self._sesiones:
            self._abrir_sesion(id_pos, pos, precio_entr, cantidad,
                               estrategia, ts_apertura)

        sesion = self._sesiones[id_pos]
        id_sesion = sesion["id_sesion"]

        # Actualizar MFE / MAE en memoria
        sesion["pnl_max"] = max(sesion["pnl_max"], pnl_pct)
        sesion["pnl_min"] = min(sesion["pnl_min"], pnl_pct)

        # Tiempo en trade
        tiempo_seg = int(time.time() - sesion["ts_apertura_unix"])

        # Estado de gestion (BE y trailing se leen del estado compartido si disponible)
        be_activado      = sesion.get("be_activado", False)
        trailing_activado = sesion.get("trailing_activado", False)

        # Actualizar campos en memoria para RecomendadorGestion (Fase 4)
        sesion["pnl_pct_actual"] = pnl_pct
        sesion["precio_actual"]  = precio_actual
        sesion["sl_actual"]      = sl_actual
        sesion["ind_1m"]         = ind_1m
        sesion["ind_5m"]         = ind_5m

        # Grabar snapshot
        try:
            self._gestor_snap.registrar_snapshot(
                id_sesion=id_sesion,
                id_posicion_local=id_pos,
                symbol=self.symbol,
                direccion=direccion,
                precio_actual=precio_actual,
                precio_entrada=precio_entr,
                pnl_pct=pnl_pct,
                pnl_max=sesion["pnl_max"],
                pnl_min=sesion["pnl_min"],
                tiempo_en_trade_seg=tiempo_seg,
                ind_1m=ind_1m,
                ind_5m=ind_5m,
                sl_actual=sl_actual,
                tp_actual=tp_actual,
                be_activado=be_activado,
                trailing_activado=trailing_activado,
            )
            sesion["n_snapshots"] += 1
        except Exception as e:
            self._log_error(f"Error grabando snapshot id_pos={id_pos}: {e}")

    def _abrir_sesion(self, id_pos: int, pos: dict, precio_entr: float,
                      cantidad: float, estrategia: str, ts_apertura: str):
        """Registra una nueva sesion de monitoreo."""
        direccion = str(pos.get("direccion", "")).upper()

        # Verificar si ya existe sesion abierta en la DB (reinicio del monitor)
        id_sesion_existente = self._gestor_snap.sesion_existe(id_pos)
        if id_sesion_existente:
            id_sesion = id_sesion_existente
        else:
            try:
                id_sesion = self._gestor_snap.abrir_sesion(
                    id_posicion_local=id_pos,
                    symbol=self.symbol,
                    direccion=direccion,
                    precio_entrada=precio_entr,
                    cantidad=cantidad,
                    estrategia_origen=estrategia,
                )
            except Exception as e:
                self._log_error(f"Error abriendo sesion id_pos={id_pos}: {e}")
                return

        # Parsear timestamp apertura para calcular tiempo en trade
        try:
            ts_unix = datetime.fromisoformat(ts_apertura).timestamp()
        except Exception:
            ts_unix = time.time()

        self._sesiones[id_pos] = {
            "id_sesion":       id_sesion,
            "precio_entrada":  precio_entr,
            "direccion":       direccion,
            "pnl_max":         0.0,
            "pnl_min":         0.0,
            "ts_apertura_unix": ts_unix,
            "n_snapshots":     0,
            "be_activado":     False,
            "trailing_activado": False,
        }
        self._log(
            f"Sesion abierta: {direccion} {self.symbol} "
            f"entry={precio_entr} id_sesion={id_sesion}"
        )

    def _cerrar_sesion(self, id_pos: int):
        """Registra el cierre de una sesion cuando la posicion desaparece de SQLite."""
        sesion = self._sesiones.pop(id_pos, None)
        if not sesion:
            return

        # Obtener precio actual como precio de cierre aproximado
        try:
            ticker = self.client.futures_symbol_ticker(symbol=self.symbol)
            precio_cierre = float(ticker["price"])
            precio_entr   = sesion["precio_entrada"]
            direccion     = sesion["direccion"]
            if direccion == "LONG":
                pnl_pct_final = (precio_cierre - precio_entr) / precio_entr
            else:
                pnl_pct_final = (precio_entr - precio_cierre) / precio_entr
        except Exception:
            precio_cierre = 0.0
            pnl_pct_final = sesion["pnl_max"]  # fallback: usar MFE como estimacion

        try:
            self._gestor_snap.cerrar_sesion(
                id_sesion=sesion["id_sesion"],
                precio_cierre=precio_cierre,
                pnl_pct_final=pnl_pct_final,
                mfe_pct=sesion["pnl_max"],
                mae_pct=sesion["pnl_min"],
                n_snapshots=sesion["n_snapshots"],
            )
        except Exception as e:
            self._log_error(f"Error cerrando sesion id_pos={id_pos}: {e}")
            return

        eficiencia = (pnl_pct_final / sesion["pnl_max"]
                      if sesion["pnl_max"] > 0 else None)
        self._log(
            f"Sesion cerrada: {sesion['direccion']} {self.symbol} "
            f"PnL={pnl_pct_final:.2%} MFE={sesion['pnl_max']:.2%} "
            f"Eficiencia={eficiencia:.2%} Snapshots={sesion['n_snapshots']}"
            if eficiencia is not None else
            f"Sesion cerrada: {sesion['direccion']} {self.symbol} "
            f"PnL={pnl_pct_final:.2%} Snapshots={sesion['n_snapshots']}"
        )

    # -------------------------------------------------------------------------
    # ACTUALIZACION DE ESTADO DE GESTION (llamable desde el bot principal)
    # -------------------------------------------------------------------------
    def notificar_be_activado(self, id_posicion_local: int):
        """
        El bot principal llama esto cuando activa el Break Even.
        Permite que el monitor registre el estado correcto en el proximo snapshot.
        Interfaz hacia Fase 4 (integracion).
        """
        if id_posicion_local in self._sesiones:
            self._sesiones[id_posicion_local]["be_activado"] = True

    def notificar_trailing_activado(self, id_posicion_local: int):
        """El bot principal llama esto cuando activa el trailing stop."""
        if id_posicion_local in self._sesiones:
            self._sesiones[id_posicion_local]["trailing_activado"] = True

    def obtener_ultimo_snapshot_como_dict(self, id_posicion_local: int) -> Optional[dict]:
        """
        Retorna el ultimo snapshot en memoria de una posicion como dict con
        las mismas keys de columnas de gestion_snapshots. Listo para pasar
        directamente a snapshot_a_observacion() → RecomendadorGestion.

        Retorna None si la posicion no esta siendo monitoreada.
        """
        sesion = self._sesiones.get(id_posicion_local)
        if not sesion:
            return None

        precio_actual = sesion.get("precio_actual", 0.0)
        sl_actual     = sesion.get("sl_actual", 0.0)
        dist_sl_pct   = None
        if sl_actual and precio_actual:
            dist_sl_pct = abs(precio_actual - sl_actual) / precio_actual

        ind_1m = sesion.get("ind_1m") or {}
        ind_5m = sesion.get("ind_5m") or {}

        return {
            "pnl_pct":                sesion.get("pnl_pct_actual", 0.0),
            "pnl_maximo_hasta_ahora": sesion.get("pnl_max", 0.0),
            "pnl_minimo_hasta_ahora": sesion.get("pnl_min", 0.0),
            "tiempo_en_trade_seg":    int(time.time() - sesion.get("ts_apertura_unix", time.time())),
            "rsi_1m":              ind_1m.get("rsi"),
            "macd_hist_1m":        ind_1m.get("macd_hist"),
            "atr_norm_1m":         ind_1m.get("atr_norm"),
            "volumen_relativo_1m": ind_1m.get("vol_rel"),
            "rsi_5m":              ind_5m.get("rsi"),
            "macd_hist_5m":        ind_5m.get("macd_hist"),
            "atr_norm_5m":         ind_5m.get("atr_norm"),
            "distancia_sl_pct":  dist_sl_pct,
            "be_activado":       int(sesion.get("be_activado", False)),
            "trailing_activado": int(sesion.get("trailing_activado", False)),
        }

    def obtener_ids_activos(self) -> list:
        """Retorna la lista de id_posicion_local actualmente monitoreados."""
        return list(self._sesiones.keys())

    # -------------------------------------------------------------------------
    # KLINES CON CACHE
    # -------------------------------------------------------------------------
    def _obtener_klines(self, intervalo: str) -> list:
        """
        Klines con cache TTL para no spamear la API de Binance.
        1m: TTL 30s | 5m: TTL 90s
        """
        ttl = self.CACHE_1M_SEG if intervalo == "1m" else self.CACHE_5M_SEG
        clave = f"{self.symbol}_{intervalo}"

        with self._lock_cache:
            if clave in self._cache_klines:
                ts_fetch, data = self._cache_klines[clave]
                if time.time() - ts_fetch < ttl:
                    return data

        try:
            raw = self.client.futures_klines(
                symbol=self.symbol, interval=intervalo, limit=self.N_KLINES
            )
            with self._lock_cache:
                self._cache_klines[clave] = (time.time(), raw)
            return raw
        except Exception as e:
            self._log_error(f"No se pudo obtener klines {intervalo}: {e}")
            return []

    # -------------------------------------------------------------------------
    # LECTURA DE SL/TP ACTUALES
    # -------------------------------------------------------------------------
    def _leer_sl_tp(self) -> Tuple[Optional[float], Optional[float]]:
        """
        Lee el SL y TP actuales desde las ordenes algo de Binance.
        Retorna (sl_precio, tp_precio) o (None, None) si no se puede leer.
        """
        try:
            from dep_herramientas.binance_ordenes_helper import obtener_ordenes_proteccion
            ordenes = obtener_ordenes_proteccion(self.client, self.symbol)
        except Exception:
            return None, None

        sl, tp = None, None
        for o in ordenes:
            tipo = str(o.get("type", "")).upper()
            try:
                precio = float(o.get("stopPrice", 0) or 0)
            except (ValueError, TypeError):
                precio = 0.0
            if precio == 0:
                continue
            if tipo == "STOP_MARKET" and sl is None:
                sl = precio
            elif tipo == "TAKE_PROFIT_MARKET" and tp is None:
                tp = precio

        return sl, tp

    # -------------------------------------------------------------------------
    # LOGGING (compatible con BitacoraCentral o fallback a print)
    # -------------------------------------------------------------------------
    def _log(self, mensaje: str):
        if self.bitacora:
            try:
                self.bitacora.registrar_actividad("MonitorGestion", mensaje)
                return
            except Exception:
                pass
        print(f"[MonitorGestion] {datetime.now().strftime('%H:%M:%S')} {mensaje}")

    def _log_error(self, mensaje: str):
        if self.bitacora:
            try:
                self.bitacora.registrar_error("MonitorGestion", mensaje)
                return
            except Exception:
                pass
        print(f"[MonitorGestion ERROR] {datetime.now().strftime('%H:%M:%S')} {mensaje}")

    # -------------------------------------------------------------------------
    # ESTADISTICAS (para dashboard o diagnostico)
    # -------------------------------------------------------------------------
    def obtener_estado(self) -> dict:
        """
        Retorna el estado actual del monitor para mostrar en UI o logs.
        No bloquea el hilo.
        """
        sesiones_info = []
        for id_pos, s in self._sesiones.items():
            sesiones_info.append({
                "id_posicion_local": id_pos,
                "id_sesion":         s["id_sesion"],
                "direccion":         s["direccion"],
                "pnl_max":           round(s["pnl_max"] * 100, 3),
                "pnl_min":           round(s["pnl_min"] * 100, 3),
                "n_snapshots":       s["n_snapshots"],
                "be_activado":       s["be_activado"],
                "trailing_activado": s["trailing_activado"],
            })
        return {
            "activo":   self.esta_activo,
            "symbol":   self.symbol,
            "sesiones": sesiones_info,
            "resumen_db": self._gestor_snap.resumen_estadistico(),
        }
