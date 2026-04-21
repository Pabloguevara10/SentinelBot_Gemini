# =============================================================================
# NOMBRE: coordinador_spot.py
# UBICACION: /dep_spot/
# OBJETIVO: Orquestador principal del departamento spot.
#           Corre como hilo daemon en paralelo al motor de futuros.
#           Coordina el cazador de caidas, la cartera spot y el ejecutor.
#
# CICLO PRINCIPAL (cada INTERVALO_CICLO_SEG segundos):
#   1. Sincronizar saldos spot desde Binance (cacheado 60s)
#   2. Actualizar precio actual y P&L de posiciones abiertas
#   3. Evaluar salidas (TP1, TP2, SL, Trailing BE) si hay posicion abierta
#   4. Evaluar condiciones de entrada si no se supero el tope de tramos
#   5. Ejecutar la accion correspondiente y notificar por Telegram
#
# SISTEMA DE BLACKOUT (suspension de nuevos tramos):
#   MANUAL:     activar_blackout(razon) / desactivar_blackout()
#               Persiste en dep_spot/blackout_spot.json (sobrevive reinicios).
#               Comandos Telegram: /spot_pausa y /spot_reanudar.
#   AUTOMATICO: MonitorNoticias activa el blackout si el score de sentimiento
#               baja de UMBRAL_BLACKOUT_AUTO. Se levanta solo al recuperarse.
#   En blackout: NO se abren nuevos tramos. Las posiciones abiertas y el SL
#               siguen operando normalmente.
#
# COORDINACION CON FUTUROS:
#   - Recibe cache_mtf y estado_mtf_ui directamente del orquestador principal
#   - Consulta posiciones_futuros del registro SQLite (no a Binance cada ciclo)
#   - No descarga datos historicos propios (reutiliza el analisis de futuros)
#
# COOLDOWN ENTRE TRAMOS:
#   El segundo y tercer tramo solo se activan si pasaron
#   COOLDOWN_ENTRE_TRAMOS_MIN minutos desde el tramo anterior.
# =============================================================================

import os
import json
import time
import threading
from datetime import datetime
from typing import Optional, Callable

from dep_spot.config_spot import (
    INTERVALO_CICLO_SEG,
    COOLDOWN_ENTRE_TRAMOS_MIN,
    USDT_MINIMO_ORDEN,
    NOTIFICAR_COMPRA, NOTIFICAR_VENTA, NOTIFICAR_SL, NOTIFICAR_CAIDA_DET,
)
from dep_spot.cazador_caidas      import CazadorCaidas
from dep_spot.gestor_cartera_spot import GestorCarteraSpot
from dep_spot.ejecutor_spot       import EjecutorSpot

# Ruta del archivo de estado del blackout (al lado del coordinador)
_DIR_SPOT = os.path.dirname(os.path.abspath(__file__))
_RUTA_BLACKOUT_JSON = os.path.join(_DIR_SPOT, "blackout_spot.json")


class CoordinadorSpot:
    """
    Hilo daemon que orquesta el trading spot coordinado con futuros.

    Args:
        client                 : Instancia de binance.Client (compartida con futuros)
        symbol                 : Par de trading spot, ej. 'BTCUSDT'
        notificador            : NotificadorTelegram para alertas
        bitacora               : BitacoraCentral para logs
        dry_run                : Si True, ordenes simuladas (default: DRY_RUN_DEFECTO)
        get_cache_mtf          : Callable → dict cache_mtf del orquestador
        get_estado_ui          : Callable → dict estado_ui['mtf']
        get_posiciones_futuros : Callable → lista de posiciones futuros
        monitor_noticias       : MonitorNoticias (opcional, Fase 2)
    """

    def __init__(self,
                 client,
                 symbol: str,
                 notificador=None,
                 bitacora=None,
                 dry_run: Optional[bool] = None,
                 get_cache_mtf: Optional[Callable] = None,
                 get_estado_ui: Optional[Callable] = None,
                 get_posiciones_futuros: Optional[Callable] = None,
                 monitor_noticias=None):

        self.client   = client
        self.symbol   = symbol
        self.bitacora = bitacora
        self.notificador = notificador

        self._get_cache_mtf          = get_cache_mtf          or (lambda: {})
        self._get_estado_ui          = get_estado_ui          or (lambda: {})
        self._get_posiciones_futuros = get_posiciones_futuros or (lambda: [])

        # Monitor de noticias (Fase 2, opcional)
        self._monitor_noticias = monitor_noticias

        # Resolver dry_run
        if dry_run is None:
            from dep_spot.config_spot import DRY_RUN_DEFECTO
            dry_run = DRY_RUN_DEFECTO

        self.ejecutor = EjecutorSpot(client, bitacora=bitacora, dry_run=dry_run)
        self.cartera  = GestorCarteraSpot(client, symbol, bitacora=bitacora)
        self.cazador  = CazadorCaidas(bitacora=bitacora)

        # Control del hilo
        self._activo = False
        self._hilo: Optional[threading.Thread] = None
        self._lock   = threading.Lock()

        # ---- SISTEMA DE BLACKOUT ----
        # _blackout_manual : activado por usuario via Telegram (/spot_pausa)
        # _blackout_ia     : activado automaticamente por MonitorNoticias
        # _blackout_razon  : motivo del blackout activo (para logs/dashboard)
        self._blackout_manual: bool  = False
        self._blackout_ia:     bool  = False
        self._blackout_razon:  str   = ""
        self._blackout_por:    str   = ""   # "manual" o "noticias"
        self._ts_blackout:     float = 0.0
        self._cargar_blackout_manual()      # Restaurar estado desde JSON

        # Estado publico (leido por dashboard y Telegram /status)
        self.estado_ui: dict = {
            'activo':          True,
            'dry_run':         dry_run,
            'usdt_libre':      0.0,
            'asset_libre':     0.0,
            'tramos_activos':  0,
            'pnl_pct':         0.0,
            'pnl_usdt':        0.0,
            'ultimo_precio':   0.0,
            'ultima_accion':   '—',
            'ultimo_ciclo':    '—',
            'caida_pct':       0.0,
            'score_coord':     0,
            'razon_espera':    'Iniciando...',
            'blackout':        False,
            'blackout_razon':  '',
            'blackout_por':    '',
            'score_noticias':  0.0,
            'estado_noticias': '—',
        }

        # Timestamp del ultimo tramo activado (para cooldown)
        self._ts_ultimo_tramo: float = 0.0

        self._log("CoordinadorSpot listo.")

    # =========================================================================
    # ARRANQUE Y PARADA
    # =========================================================================

    def iniciar(self):
        """Inicia el hilo daemon del coordinador spot."""
        if self._activo:
            return
        self._activo = True
        self._hilo = threading.Thread(
            target=self._bucle_principal,
            name="hilo_spot",
            daemon=True,
        )
        self._hilo.start()
        self._log("Hilo spot iniciado.")

    def detener(self):
        self._activo = False

    # =========================================================================
    # SISTEMA DE BLACKOUT — INTERFAZ PUBLICA
    # =========================================================================

    def activar_blackout(self, razon: str = "", activado_por: str = "manual"):
        """
        Suspende la apertura de nuevos tramos spot.
        Las posiciones existentes y el SL siguen activos.

        Args:
            razon        : Motivo del blackout (aparece en Telegram y dashboard)
            activado_por : 'manual' | 'noticias'
        """
        with self._lock:
            if activado_por == "noticias":
                self._blackout_ia = True
            else:
                self._blackout_manual = True
            self._blackout_razon  = razon
            self._blackout_por    = activado_por
            self._ts_blackout     = time.time()
            self._actualizar_estado_blackout()

        if activado_por == "manual":
            self._guardar_blackout_manual()
            self._log(f"BLACKOUT MANUAL activado: {razon}")
            self._notificar(
                f"⛔ SPOT PAUSADO MANUALMENTE — {self.symbol}\n"
                f"Motivo: {razon or '(sin especificar)'}\n"
                f"Los nuevos tramos quedan suspendidos.\n"
                f"Usa /spot_reanudar para volver a operar."
            )

    def desactivar_blackout(self, activado_por: str = "manual"):
        """
        Levanta el blackout y permite nuevos tramos spot.

        Args:
            activado_por : 'manual' | 'noticias' (solo levanta el que corresponde)
        """
        with self._lock:
            if activado_por == "noticias":
                self._blackout_ia = False
            else:
                self._blackout_manual = False
            # Solo limpiar razon si YA no queda ningun blackout activo
            if not self._blackout_manual and not self._blackout_ia:
                self._blackout_razon = ""
                self._blackout_por   = ""
            self._actualizar_estado_blackout()

        if activado_por == "manual":
            self._guardar_blackout_manual()
            self._log("Blackout manual desactivado.")
            self._notificar(
                f"✅ SPOT REANUDADO — {self.symbol}\n"
                f"Nuevos tramos habilitados."
            )

    @property
    def en_blackout(self) -> bool:
        """True si hay algun blackout activo (manual o por noticias)."""
        return self._blackout_manual or self._blackout_ia

    # =========================================================================
    # BUCLE PRINCIPAL
    # =========================================================================

    def _bucle_principal(self):
        while self._activo:
            t_inicio = time.time()
            try:
                self._ciclo()
            except Exception as e:
                self._log(f"ERROR en ciclo spot: {e}", error=True)
            elapsed  = time.time() - t_inicio
            restante = max(5.0, INTERVALO_CICLO_SEG - elapsed)
            time.sleep(restante)

    def _ciclo(self):
        """Un ciclo completo del coordinador spot."""
        ahora_str = datetime.now().strftime("%H:%M:%S")

        # ---- 1. Precio actual spot ----
        precio_actual = self.ejecutor.obtener_precio_actual(self.symbol)
        if precio_actual <= 0:
            self.estado_ui['razon_espera'] = "Precio spot no disponible"
            return

        # ---- 2. Sincronizar saldos (cacheado 60s) ----
        saldos = self.cartera.sincronizar_saldos()
        self.estado_ui['usdt_libre']   = saldos['usdt_libre']
        self.estado_ui['asset_libre']  = saldos['asset_libre']
        self.estado_ui['ultimo_precio'] = precio_actual
        self.estado_ui['ultimo_ciclo']  = ahora_str

        # ---- 3. Actualizar estado de noticias (si MonitorNoticias activo) ----
        self._sync_estado_noticias()

        # ---- 4. Actualizar P&L ----
        self.cartera.actualizar_precio(precio_actual)
        resumen  = self.cartera.obtener_resumen_posicion()
        n_tramos = resumen.get('n_tramos', 0)
        self.estado_ui['tramos_activos'] = n_tramos
        self.estado_ui['pnl_pct']  = resumen.get('pnl_pct',  0.0)
        self.estado_ui['pnl_usdt'] = resumen.get('pnl_usdt', 0.0)

        # ---- 5. Evaluar salidas si hay posicion abierta ----
        if resumen.get('abierta'):
            self._gestionar_salidas(resumen, precio_actual)

        # ---- 6. Evaluar entrada (nuevo tramo) ----
        self._gestionar_entrada(precio_actual, n_tramos)

    # =========================================================================
    # GESTION DE SALIDAS
    # =========================================================================

    def _gestionar_salidas(self, resumen: dict, precio_actual: float):
        decision = self.cazador.evaluar_salidas(resumen, precio_actual)
        accion   = decision.get('accion')
        if accion is None:
            return

        cantidad_total = resumen['cantidad_total']
        pct_a_vender   = decision.get('cantidad_pct', 1.0)
        cantidad_venta  = cantidad_total * pct_a_vender
        detalle         = decision.get('detalle', '')

        self._log(f"Salida detectada [{accion}]: {detalle}")

        if accion == 'SL':
            resultado = self.ejecutor.vender_mercado(self.symbol, cantidad_venta, razon='SL')
            if resultado:
                usdt_rec = resultado.get('usdt_recibidos', cantidad_venta * precio_actual)
                self.cartera.cerrar_posicion(
                    precio_actual, cantidad_venta, usdt_rec, 'SL',
                    resultado.get('orden_id', '')
                )
                self.estado_ui['ultima_accion'] = f"SL @ {precio_actual:.4f}"
                if NOTIFICAR_SL:
                    self._notificar(
                        f"🛑 STOP LOSS SPOT — {self.symbol}\n"
                        f"Precio: {precio_actual:.4f}\n"
                        f"Cantidad: {cantidad_venta:.4f}\n"
                        f"P&L: {resumen['pnl_pct']:+.2f}%\n"
                        f"Motivo: {detalle}"
                    )

        elif accion in ('TP1', 'TP2'):
            precio_tp = decision.get('precio', precio_actual)
            resultado = self.ejecutor.vender_limit(self.symbol, cantidad_venta, precio_tp)
            if resultado:
                usdt_aprox = cantidad_venta * precio_tp
                self.cartera.registrar_venta_parcial(
                    accion, precio_tp, cantidad_venta, usdt_aprox,
                    resultado.get('orden_id', '')
                )
                self.estado_ui['ultima_accion'] = f"{accion} @ {precio_tp:.4f}"
                if NOTIFICAR_VENTA:
                    emoji = "🎯" if accion == 'TP1' else "💰"
                    self._notificar(
                        f"{emoji} {accion} SPOT — {self.symbol}\n"
                        f"Precio obj: {precio_tp:.4f}\n"
                        f"Vendiendo: {cantidad_venta:.4f} ({pct_a_vender*100:.0f}%)\n"
                        f"P&L acum: {resumen['pnl_pct']:+.2f}%"
                    )

        elif accion == 'TRAILING_BE':
            resultado = self.ejecutor.vender_mercado(
                self.symbol, cantidad_venta, razon='TRAILING_BE'
            )
            if resultado:
                usdt_rec = resultado.get('usdt_recibidos', cantidad_venta * precio_actual)
                self.cartera.cerrar_posicion(
                    precio_actual, cantidad_venta, usdt_rec, 'TRAILING_BE',
                    resultado.get('orden_id', '')
                )
                self.estado_ui['ultima_accion'] = f"TrailingBE @ {precio_actual:.4f}"
                if NOTIFICAR_VENTA:
                    self._notificar(
                        f"⚠️ TRAILING BREAKEVEN SPOT — {self.symbol}\n"
                        f"Precio volvio a entrada: {precio_actual:.4f}\n"
                        f"P&L final: {resumen['pnl_pct']:+.2f}%"
                    )

    # =========================================================================
    # GESTION DE ENTRADAS
    # =========================================================================

    def _gestionar_entrada(self, precio_actual: float, tramos_activos: int):
        """
        Evalua si hay condiciones para abrir un nuevo tramo de compra.
        Aplica cooldown entre tramos, verifica blackout y saldo disponible.
        """
        # ---- Verificar blackout (manual o por noticias) ----
        if self.en_blackout:
            razon_bl = self._blackout_razon or "blackout activo"
            origen   = f"[{self._blackout_por}]" if self._blackout_por else ""
            self.estado_ui['razon_espera'] = f"⛔ Blackout {origen}: {razon_bl[:60]}"
            return

        # ---- Cooldown entre tramos ----
        if tramos_activos > 0:
            minutos = (time.time() - self._ts_ultimo_tramo) / 60
            if minutos < COOLDOWN_ENTRE_TRAMOS_MIN:
                restante = int(COOLDOWN_ENTRE_TRAMOS_MIN - minutos)
                self.estado_ui['razon_espera'] = (
                    f"Cooldown entre tramos: {restante} min restantes"
                )
                return

        # ---- Obtener datos compartidos del orquestador principal ----
        cache_mtf          = self._get_cache_mtf()
        estado_mtf_ui      = self._get_estado_ui()
        posiciones_futuros = self._get_posiciones_futuros()

        # ---- Evaluar condiciones de entrada ----
        eval_result = self.cazador.evaluar(
            cache_mtf          = cache_mtf,
            estado_mtf_ui      = estado_mtf_ui,
            posiciones_futuros = posiciones_futuros,
            tramos_activos     = tramos_activos,
            ultimo_precio      = precio_actual,
        )

        self.estado_ui['caida_pct']    = eval_result.get('caida_pct',  0.0)
        self.estado_ui['score_coord']  = eval_result.get('score_coord', 0)
        self.estado_ui['razon_espera'] = eval_result.get('razon_no',   '—')

        # Log de caida detectada
        if eval_result.get('caida_pct', 0) >= 1.0 and NOTIFICAR_CAIDA_DET:
            if not getattr(self, '_ultima_caida_notificada', 0) or \
               abs(eval_result['caida_pct'] - self._ultima_caida_notificada) > 0.5:
                self._ultima_caida_notificada = eval_result['caida_pct']
                self._log(self.cazador.generar_reporte(
                    eval_result, self.cartera.obtener_resumen_posicion()
                ))

        if not eval_result.get('comprar'):
            return

        # ---- Comprar: nuevo tramo ----
        tramo    = eval_result['tramo']
        usdt_pct = eval_result['usdt_pct']
        usdt_total = self.cartera.usdt_disponible_para_compra()
        usdt_usar  = round(usdt_total * usdt_pct, 4)

        if usdt_usar < USDT_MINIMO_ORDEN:
            self._log(
                f"WARN: USDT disponible {usdt_usar:.2f} < minimo {USDT_MINIMO_ORDEN}. "
                "Tramo omitido."
            )
            self.estado_ui['razon_espera'] = f"USDT insuficiente ({usdt_usar:.2f})"
            return

        self._log(
            f"COMPRA TRAMO {tramo} — {self.symbol} | "
            f"Caida: {eval_result['caida_pct']:.2f}% | "
            f"Score: {eval_result['score_coord']}/3 | "
            f"USDT: {usdt_usar:.2f}"
        )

        resultado = self.ejecutor.comprar_mercado(self.symbol, usdt_usar)
        if resultado is None:
            self._log(f"ERROR: Orden de compra tramo {tramo} no ejecutada.", error=True)
            return

        # Registrar en DB
        self.cartera.registrar_compra(
            tramo          = tramo,
            precio         = resultado['precio_promedio'],
            cantidad       = resultado['cantidad'],
            usdt_invertido = resultado['usdt_gastado'],
            orden_id       = resultado['orden_id'],
        )

        self._ts_ultimo_tramo = time.time()
        self.estado_ui['ultima_accion'] = (
            f"COMPRA T{tramo} @ {resultado['precio_promedio']:.4f}"
        )

        if NOTIFICAR_COMPRA:
            coord_det = " | ".join(eval_result.get('detalle_coord', []))
            noticias_txt = ""
            if self._monitor_noticias:
                sn = self.estado_ui.get('score_noticias', 0.0)
                noticias_txt = f"\nScore noticias: {sn:+.3f}"
            self._notificar(
                f"🛒 COMPRA SPOT — {self.symbol}\n"
                f"Tramo {tramo} | Caida: {eval_result['caida_pct']:.2f}%\n"
                f"Precio: {resultado['precio_promedio']:.4f}\n"
                f"Cantidad: {resultado['cantidad']:.4f}\n"
                f"USDT usado: {resultado['usdt_gastado']:.2f}\n"
                f"Score coord: {eval_result['score_coord']}/3\n"
                f"─────\n{coord_det}"
                + noticias_txt
                + (f"\n[DRY-RUN]" if resultado.get('dry_run') else "")
            )

    # =========================================================================
    # SYNC NOTICIAS
    # =========================================================================

    def _sync_estado_noticias(self):
        """Actualiza el estado_ui con la info del MonitorNoticias."""
        if self._monitor_noticias is None:
            return
        try:
            estado = self._monitor_noticias.obtener_estado()
            self.estado_ui['score_noticias']  = estado.get('score', 0.0)
            self.estado_ui['estado_noticias'] = estado.get('estado', '—')
            # Sincronizar blackout_ia desde el monitor
            bl_ia = estado.get('blackout_ia', False)
            if bl_ia != self._blackout_ia:
                if bl_ia:
                    # El monitor activo el blackout — reflejar aqui
                    self._blackout_ia    = True
                    self._blackout_razon = f"Score noticias: {estado.get('score', 0):.3f}"
                    self._blackout_por   = "noticias"
                else:
                    self._blackout_ia = False
                    if not self._blackout_manual:
                        self._blackout_razon = ""
                        self._blackout_por   = ""
                self._actualizar_estado_blackout()
        except Exception as e:
            self._log(f"WARN: error leyendo estado noticias: {e}")

    # =========================================================================
    # PERSISTENCIA DEL BLACKOUT MANUAL
    # =========================================================================

    def _cargar_blackout_manual(self):
        """Restaura el estado del blackout manual desde el JSON."""
        try:
            if os.path.exists(_RUTA_BLACKOUT_JSON):
                with open(_RUTA_BLACKOUT_JSON, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("activo"):
                    self._blackout_manual = True
                    self._blackout_razon  = data.get("razon", "Blackout previo")
                    self._blackout_por    = "manual"
                    self._ts_blackout     = data.get("timestamp", time.time())
                    self._log(
                        f"Blackout manual restaurado desde JSON: {self._blackout_razon}"
                    )
        except Exception as e:
            self._log(f"WARN: no se pudo leer blackout JSON ({e})")

    def _guardar_blackout_manual(self):
        """Persiste el estado del blackout manual en JSON."""
        try:
            data = {
                "activo":    self._blackout_manual,
                "razon":     self._blackout_razon,
                "timestamp": self._ts_blackout,
                "activado":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(_RUTA_BLACKOUT_JSON, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self._log(f"WARN: no se pudo guardar blackout JSON ({e})")

    def _actualizar_estado_blackout(self):
        """Sincroniza estado_ui con el estado interno del blackout."""
        en_bl = self._blackout_manual or self._blackout_ia
        self.estado_ui['blackout']       = en_bl
        self.estado_ui['blackout_razon'] = self._blackout_razon if en_bl else ''
        self.estado_ui['blackout_por']   = self._blackout_por   if en_bl else ''

    # =========================================================================
    # INTERFAZ PUBLICA
    # =========================================================================

    def obtener_estado(self) -> dict:
        with self._lock:
            return dict(self.estado_ui)

    def generar_resumen_telegram(self) -> str:
        """Texto de resumen para /status de Telegram."""
        r = self.cartera.obtener_resumen_posicion()
        s = self.estado_ui
        lineas = [f"📊 SPOT — {self.symbol}"]

        # Blackout
        if s.get('blackout'):
            lineas.append(
                f"⛔ BLACKOUT [{s.get('blackout_por','')}]: "
                f"{s.get('blackout_razon','')[:50]}"
            )
        else:
            lineas.append("✅ Operando")

        # Posicion
        if r.get('abierta'):
            lineas += [
                f"  Tramos: {r['n_tramos']} | Prom: {r['precio_prom']:.4f}",
                f"  P&L: {r['pnl_pct']:+.2f}% ({r['pnl_usdt']:+.2f} USDT)",
            ]
        else:
            lineas.append("  Sin posicion activa")

        # Noticias
        sn = s.get('score_noticias', 0.0)
        en = s.get('estado_noticias', '—')
        if en != '—':
            lineas.append(f"📰 Noticias: {sn:+.3f} | {en}")

        lineas += [
            f"Caida 72h max: {s['caida_pct']:.2f}%",
            f"USDT libre: {s['usdt_libre']:.2f}",
            f"PnL mes: {self.cartera.obtener_pnl_realizado_mes():.2f} USDT",
            f"Modo: {'DRY-RUN' if s['dry_run'] else 'REAL'}",
        ]
        return "\n".join(lineas)

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _notificar(self, mensaje: str):
        if self.notificador:
            try:
                self.notificador.enviar_mensaje(mensaje)
            except Exception as e:
                self._log(f"WARN: Telegram no disponible ({e})")

    def _log(self, msg: str, error: bool = False):
        hora = datetime.now().strftime("%H:%M:%S")
        print(f"[{hora}] [Spot] {msg}")
        if self.bitacora:
            try:
                if error:
                    self.bitacora.registrar_error("CoordinadorSpot", msg)
                else:
                    self.bitacora.registrar_actividad("CoordinadorSpot", msg)
            except Exception:
                pass
