# =============================================================================
# NOMBRE: controlador_telegram.py
# UBICACIÓN: /dep_herramientas/
# OBJETIVO: Listener asíncrono para recibir comandos remotos 24/7.
#
# COMANDOS DISPONIBLES:
#   /status         — Estado general del bot de futuros
#   /pausar         — Pausa el trading de futuros (killswitch suave)
#   /reanudar       — Reanuda el trading de futuros
#   /panico         — Cierra todas las posiciones y desactiva el bot
#   /spot_status    — Estado del departamento spot + noticias
#   /spot_pausa     — Suspende nuevos tramos spot (blackout manual)
#                     Uso: /spot_pausa [motivo opcional]
#   /spot_reanudar  — Levanta el blackout manual del spot
# =============================================================================

import asyncio
import threading
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes


class ControladorTelegram:
    def __init__(self, token, orquestador):
        self.token = token
        self.orquestador = orquestador

    # =========================================================================
    # COMANDOS DE FUTUROS (originales)
    # =========================================================================

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Comando /status: Estado del bot de futuros."""
        estado = self.orquestador.estado_ui
        pnl    = estado['balance_actual'] - estado['balance_inicial']

        msg_sistema = estado['mensajes_sistema'][-1]
        msg_sistema = (msg_sistema
                       .replace('[bold white]', '').replace('[/bold white]', '')
                       .replace('[green]', '').replace('[/green]', '')
                       .replace('[red]', '').replace('[/red]', '')
                       .replace('[yellow]', '').replace('[yellow]', ''))

        msg = (
            f"🤖 *SENTINEL PRO — FUTUROS*\n"
            f"💰 Capital USDT: `${estado['balance_actual']:.2f}`\n"
            f"📊 PnL: `${pnl:+.2f}`\n"
            f"🪙 Precio: `${estado['precio_actual']:.4f}`\n"
            f"⚙️ Trading: `{'ACTIVO' if self.orquestador.trading_permitido else 'PAUSADO'}`\n"
            f"🛡️ Última acción: _{msg_sistema}_"
        )
        await update.message.reply_text(msg, parse_mode='Markdown')

    async def cmd_pausar(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Comando /pausar: Pausa el trading de futuros."""
        self.orquestador.procesar_comando_manual("k l 1")
        await update.message.reply_text(
            "⏸️ Bot de futuros pausado. Señales ignoradas.\n"
            "Usa /reanudar para volver a operar."
        )

    async def cmd_reanudar(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Comando /reanudar: Reanuda el trading de futuros."""
        self.orquestador.procesar_comando_manual("r")
        await update.message.reply_text("▶️ Bot de futuros reanudado. Operaciones activas.")

    async def cmd_panico(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Comando /panico: Killswitch nuclear — cierra todo."""
        await update.message.reply_text(
            "🚨 KILLSWITCH RECIBIDO — liquidando posiciones de futuros..."
        )
        self.orquestador.procesar_comando_manual("k l 2")
        await update.message.reply_text("☢️ Posiciones liquidadas. Bot desactivado.")

    # =========================================================================
    # COMANDOS DEL DEPARTAMENTO SPOT
    # =========================================================================

    async def cmd_spot_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Comando /spot_status: Estado completo del departamento spot.
        Muestra posicion, P&L, score de noticias y estado del blackout.
        """
        coord = getattr(self.orquestador, 'coordinador_spot', None)
        if coord is None:
            await update.message.reply_text(
                "ℹ️ El departamento spot no está activo en este bot."
            )
            return

        try:
            resumen = coord.generar_resumen_telegram()
        except Exception as e:
            resumen = f"Error generando resumen spot: {e}"

        # Añadir info de noticias si el monitor está disponible
        monitor = getattr(self.orquestador, 'monitor_noticias', None)
        noticias_txt = ""
        if monitor is not None:
            try:
                noticias_txt = "\n" + monitor.obtener_resumen_telegram()
            except Exception:
                pass

        await update.message.reply_text(
            f"*SPOT STATUS*\n{resumen}{noticias_txt}",
            parse_mode='Markdown'
        )

    async def cmd_spot_pausa(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Comando /spot_pausa [motivo]: Activa el blackout manual del spot.
        Los nuevos tramos quedan suspendidos; posiciones abiertas y SL siguen activos.

        Ejemplo: /spot_pausa Hack detectado en Binance
        """
        coord = getattr(self.orquestador, 'coordinador_spot', None)
        if coord is None:
            await update.message.reply_text(
                "ℹ️ El departamento spot no está activo en este bot."
            )
            return

        # Extraer el motivo del comando (todo lo que viene despues de /spot_pausa)
        args  = context.args or []
        razon = " ".join(args).strip() if args else ""

        try:
            coord.activar_blackout(razon=razon, activado_por="manual")
            msg_razon = f"\nMotivo: _{razon}_" if razon else ""
            await update.message.reply_text(
                f"⛔ *SPOT PAUSADO* — nuevos tramos suspendidos.{msg_razon}\n"
                f"Las posiciones abiertas y el SL siguen activos.\n"
                f"Usa /spot_reanudar para volver a operar.",
                parse_mode='Markdown'
            )
        except Exception as e:
            await update.message.reply_text(f"❌ Error activando blackout spot: {e}")

    async def cmd_spot_reanudar(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Comando /spot_reanudar: Levanta el blackout MANUAL del spot.
        Si hay un blackout automático por noticias, este comando no lo cancela
        (el monitor de noticias lo levanta solo cuando el sentimiento mejora).
        """
        coord = getattr(self.orquestador, 'coordinador_spot', None)
        if coord is None:
            await update.message.reply_text(
                "ℹ️ El departamento spot no está activo en este bot."
            )
            return

        try:
            # Solo levanta el blackout manual; el de noticias lo gestiona el monitor
            coord.desactivar_blackout(activado_por="manual")

            # Informar si aun queda el blackout de noticias activo
            if coord._blackout_ia:
                await update.message.reply_text(
                    "⚠️ El blackout manual fue levantado.\n"
                    "⛔ Sigue activo el *blackout automático por noticias*.\n"
                    f"Score actual: {coord.estado_ui.get('score_noticias', 0.0):+.3f}\n"
                    "El spot se reanudará automáticamente cuando el sentimiento mejore.",
                    parse_mode='Markdown'
                )
            else:
                await update.message.reply_text(
                    "✅ *SPOT REANUDADO* — nuevos tramos habilitados.",
                    parse_mode='Markdown'
                )
        except Exception as e:
            await update.message.reply_text(f"❌ Error levantando blackout spot: {e}")

    # =========================================================================
    # ARRANQUE DEL LISTENER
    # =========================================================================

    def _run_loop(self):
        """Bucle de eventos aislado para el hilo de Telegram."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        app = Application.builder().token(self.token).build()

        # --- Comandos futuros ---
        app.add_handler(CommandHandler("status",        self.cmd_status))
        app.add_handler(CommandHandler("pausar",        self.cmd_pausar))
        app.add_handler(CommandHandler("reanudar",      self.cmd_reanudar))
        app.add_handler(CommandHandler("panico",        self.cmd_panico))

        # --- Comandos spot ---
        app.add_handler(CommandHandler("spot_status",   self.cmd_spot_status))
        app.add_handler(CommandHandler("spot_pausa",    self.cmd_spot_pausa))
        app.add_handler(CommandHandler("spot_reanudar", self.cmd_spot_reanudar))

        app.run_polling(drop_pending_updates=True)

    def iniciar(self):
        """Arranca el listener en un hilo daemon."""
        if not self.token:
            self.orquestador.log_ui("⚠️ Telegram Inactivo: No se detectó TOKEN.")
            return

        hilo_telegram = threading.Thread(target=self._run_loop, daemon=True)
        hilo_telegram.start()
        self.orquestador.log_ui("✈️ Módulo de Telegram conectado a la nube.")
