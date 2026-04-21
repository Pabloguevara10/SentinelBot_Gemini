# =============================================================================
# NOMBRE: monitor_noticias.py
# UBICACION: /dep_noticias/
# OBJETIVO: Hilo daemon que obtiene noticias periodicamente, las clasifica con
#           FinBERT y decide si hay que activar/desactivar el blackout spot.
#
# FLUJO POR CICLO (cada INTERVALO_FETCH_MIN minutos):
#   1. FuenteNoticias.obtener_noticias() → lista de articulos recientes
#   2. ClasificadorRiesgo.calcular_score(articulos) → score ∈ [-1, 1]
#   3. Comparar con UMBRAL_ALERTA y UMBRAL_BLACKOUT_AUTO
#   4. Si score < UMBRAL_BLACKOUT_AUTO y no hay blackout activo → activar
#   5. Si score > UMBRAL_RECUPERACION y hay blackout por IA → desactivar
#   6. Notificar por Telegram si corresponde
#
# INTERFAZ PUBLICA:
#   monitor.debe_bloquear_spot()     → bool
#   monitor.score_actual()           → float
#   monitor.obtener_estado()         → dict (para dashboard)
#   monitor.iniciar() / detener()
# =============================================================================

import time
import threading
from datetime import datetime
from typing import Optional, Callable

from dep_noticias.config_noticias import (
    INTERVALO_FETCH_MIN,
    UMBRAL_BLACKOUT_AUTO, UMBRAL_ALERTA, UMBRAL_RECUPERACION,
    MIN_NOTICIAS_VALIDAS,
    BLACKOUT_MIN_DURACION_MIN,
    NOTIFICAR_BLACKOUT_AUTO, NOTIFICAR_RECUPERACION_AUTO, NOTIFICAR_ALERTA,
)
from dep_noticias.fuente_noticias    import FuenteNoticias
from dep_noticias.clasificador_riesgo import ClasificadorRiesgo


class MonitorNoticias:
    """
    Daemon thread que clasifica noticias y expone el nivel de riesgo al spot.

    Args:
        symbol             : Par de trading (ej. 'BTCUSDT')
        notificador        : NotificadorTelegram
        bitacora           : BitacoraCentral
        on_blackout_auto   : Callable(razon: str) — se llama cuando IA activa blackout
        on_recuperacion_auto : Callable() — se llama cuando IA levanta el blackout
    """

    def __init__(self,
                 symbol: str = "BTCUSDT",
                 notificador=None,
                 bitacora=None,
                 on_blackout_auto: Optional[Callable] = None,
                 on_recuperacion_auto: Optional[Callable] = None):

        self.symbol        = symbol
        self.notificador   = notificador
        self.bitacora      = bitacora
        self._on_blackout  = on_blackout_auto
        self._on_recup     = on_recuperacion_auto

        self._fuente       = FuenteNoticias(symbol=symbol, bitacora=bitacora)
        self._clasificador = ClasificadorRiesgo(bitacora=bitacora)

        # Estado interno
        self._score:       float = 0.0
        self._n_noticias:  int   = 0
        self._estado_str:  str   = "Iniciando..."
        self._blackout_ia: bool  = False   # Blackout activado por la IA (no manual)
        self._ts_blackout: float = 0.0    # Timestamp de activacion del blackout
        self._ultimo_fetch: float = 0.0
        self._ultimas_noticias: list = []  # Para consulta del dashboard

        # Alerta ya notificada (evitar spam de Telegram)
        self._alerta_enviada:   bool = False
        self._blackout_enviado: bool = False

        self._activo  = False
        self._lock    = threading.Lock()
        self._hilo: Optional[threading.Thread] = None

        self._log("MonitorNoticias listo.")

    # -------------------------------------------------------------------------
    # CONTROL DEL HILO
    # -------------------------------------------------------------------------

    def iniciar(self):
        if self._activo:
            return
        self._activo = True
        self._hilo = threading.Thread(
            target=self._bucle, name="hilo_noticias", daemon=True
        )
        self._hilo.start()
        self._log("Hilo de noticias iniciado.")

    def detener(self):
        self._activo = False

    # -------------------------------------------------------------------------
    # BUCLE PRINCIPAL
    # -------------------------------------------------------------------------

    def _bucle(self):
        # Primer ciclo con un pequeño delay para no solapar con el arranque general
        time.sleep(15)
        while self._activo:
            t0 = time.time()
            try:
                self._ciclo()
            except Exception as e:
                self._log(f"ERROR en ciclo noticias: {e}", error=True)
                with self._lock:
                    self._estado_str = f"Error: {e}"
            # Esperar hasta el siguiente ciclo
            elapsed = time.time() - t0
            restante = max(30.0, INTERVALO_FETCH_MIN * 60 - elapsed)
            time.sleep(restante)

    def _ciclo(self):
        """Un ciclo completo: fetch → clasificar → decidir."""
        self._log("Obteniendo noticias recientes...")
        articulos = self._fuente.obtener_noticias()
        n = len(articulos)
        self._log(f"{n} noticias obtenidas.")

        with self._lock:
            self._ultimas_noticias = articulos[:8]  # Guardar las 8 mas recientes para dashboard

        # Clasificar
        score, n_validas, estado = self._clasificador.calcular_score(articulos)

        with self._lock:
            self._score       = score
            self._n_noticias  = n_validas
            self._estado_str  = estado
            self._ultimo_fetch = time.time()

        self._log(
            f"Score: {score:+.3f} | Noticias: {n_validas} | Estado: {estado}"
        )

        # Actualizar estado del dashboard
        self._evaluar_y_actuar(score, n_validas)

    def _evaluar_y_actuar(self, score: float, n_validas: int):
        """Decide si activar/desactivar blackout y notificar."""
        ahora = time.time()

        # --- Zona de alerta (sin blackout aun) ---
        if UMBRAL_ALERTA > score >= UMBRAL_BLACKOUT_AUTO:
            if not self._alerta_enviada:
                self._alerta_enviada = True
                self._log(f"ALERTA: score {score:.3f} en zona de alerta.")
                if NOTIFICAR_ALERTA:
                    self._notificar(
                        f"⚠️ ALERTA NOTICIAS — {self.symbol}\n"
                        f"Score de sentimiento: {score:+.3f}\n"
                        f"Noticias analizadas: {n_validas}\n"
                        f"Estado: precaucion — spot sigue activo\n"
                        f"Si el score baja de {UMBRAL_BLACKOUT_AUTO:.2f} "
                        f"el spot se pausara automaticamente."
                    )
        else:
            self._alerta_enviada = False  # Resetear si el score mejora o empeora a blackout

        # --- Blackout automatico ---
        if score <= UMBRAL_BLACKOUT_AUTO and n_validas >= MIN_NOTICIAS_VALIDAS:
            if not self._blackout_ia:
                self._blackout_ia    = True
                self._ts_blackout    = ahora
                self._blackout_enviado = True
                razon = (
                    f"Sentimiento negativo severo: score={score:+.3f} "
                    f"({n_validas} noticias analizadas)"
                )
                self._log(f"BLACKOUT AUTO activado: {razon}")
                if self._on_blackout:
                    try:
                        self._on_blackout(razon)
                    except Exception as e:
                        self._log(f"ERROR en callback blackout: {e}", error=True)
                if NOTIFICAR_BLACKOUT_AUTO:
                    self._notificar(
                        f"🔴 SPOT PAUSADO AUTOMATICAMENTE — {self.symbol}\n"
                        f"Score noticias: {score:+.3f}\n"
                        f"Noticias analizadas: {n_validas}\n"
                        f"─────\n"
                        f"El sistema detectó sentimiento severamente negativo "
                        f"en noticias crypto recientes.\n"
                        f"Los nuevos tramos spot quedan suspendidos hasta "
                        f"que el sentimiento se recupere (>{UMBRAL_RECUPERACION:.2f}).\n"
                        f"Las posiciones abiertas y el SL siguen activos."
                    )

        # --- Recuperacion: levanta el blackout automatico ---
        elif score >= UMBRAL_RECUPERACION and self._blackout_ia:
            minutos_activo = (ahora - self._ts_blackout) / 60
            if minutos_activo >= BLACKOUT_MIN_DURACION_MIN:
                self._blackout_ia    = False
                self._blackout_enviado = False
                self._log(f"Blackout IA levantado: score {score:+.3f} recuperado.")
                if self._on_recup:
                    try:
                        self._on_recup()
                    except Exception as e:
                        self._log(f"ERROR en callback recuperacion: {e}", error=True)
                if NOTIFICAR_RECUPERACION_AUTO:
                    self._notificar(
                        f"✅ SPOT REANUDADO AUTOMATICAMENTE — {self.symbol}\n"
                        f"Score noticias: {score:+.3f}\n"
                        f"El sentimiento de noticias se ha recuperado.\n"
                        f"Nuevos tramos spot habilitados."
                    )

    # -------------------------------------------------------------------------
    # INTERFAZ PUBLICA
    # -------------------------------------------------------------------------

    def debe_bloquear_spot(self) -> bool:
        """True si el monitor ha activado blackout automatico por noticias."""
        with self._lock:
            return self._blackout_ia

    def score_actual(self) -> float:
        """Score de sentimiento actual ∈ [-1, 1]."""
        with self._lock:
            return self._score

    def obtener_estado(self) -> dict:
        """Snapshot del estado para el dashboard."""
        with self._lock:
            return {
                'score':          self._score,
                'n_noticias':     self._n_noticias,
                'blackout_ia':    self._blackout_ia,
                'estado':         self._estado_str,
                'ultimo_fetch':   datetime.fromtimestamp(self._ultimo_fetch).strftime("%H:%M:%S")
                                  if self._ultimo_fetch > 0 else "—",
                'ultimas':        list(self._ultimas_noticias),
            }

    def obtener_resumen_telegram(self) -> str:
        """Texto de resumen para /status de Telegram."""
        with self._lock:
            score = self._score
            n     = self._n_noticias
            bl    = self._blackout_ia
            est   = self._estado_str

        estado_str = "🔴 BLACKOUT" if bl else ("⚠️ ALERTA" if score <= UMBRAL_ALERTA else "🟢 NORMAL")
        return (
            f"📰 Noticias ({self.symbol}): {estado_str}\n"
            f"  Score: {score:+.3f} | {n} noticias | {est}"
        )

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    def _notificar(self, msg: str):
        if self.notificador:
            try:
                self.notificador.enviar_mensaje(msg)
            except Exception:
                pass

    def _log(self, msg: str, error: bool = False):
        hora = datetime.now().strftime("%H:%M:%S")
        print(f"[{hora}] [Noticias] {msg}")
        if self.bitacora:
            try:
                if error:
                    self.bitacora.registrar_error("MonitorNoticias", msg)
                else:
                    self.bitacora.registrar_actividad("MonitorNoticias", msg)
            except Exception:
                pass
