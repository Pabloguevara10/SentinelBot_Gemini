import os
import requests
import threading
from dotenv import load_dotenv

class NotificadorTelegram:
    def __init__(self):
        # Buscar .env: primero CWD, luego directorio raiz del proyecto,
        # luego raiz real si estamos dentro de un worktree de git.
        load_dotenv()
        _this_dir = os.path.dirname(os.path.abspath(__file__))
        _proyecto_raiz = os.path.dirname(_this_dir)
        load_dotenv(os.path.join(_proyecto_raiz, ".env"))
        # Si estamos en un worktree (.claude/worktrees/X), el .env real
        # puede estar varios niveles arriba. Subir hasta encontrarlo.
        _buscar = _proyecto_raiz
        for _ in range(6):
            _env_candidato = os.path.join(_buscar, ".env")
            if os.path.isfile(_env_candidato):
                load_dotenv(_env_candidato)
                break
            _buscar = os.path.dirname(_buscar)

        # Leer token: aceptar TELEGRAM_TOKEN y TELEGRAM_BOT_TOKEN.
        # Limpiar comillas y espacios que pueda tener el .env.
        def _limpiar(val):
            return val.strip().strip("'\"").strip() if val else ""

        self.token = _limpiar(os.getenv("TELEGRAM_TOKEN")) or _limpiar(os.getenv("TELEGRAM_BOT_TOKEN"))
        self.chat_id = _limpiar(os.getenv("TELEGRAM_CHAT_ID")) or None
        self.base_url = f"https://api.telegram.org/bot{self.token}/sendMessage"

    def enviar_mensaje(self, mensaje: str):
        """Método público no bloqueante."""
        if not self.token or not self.chat_id:
            return # Ignora silenciosamente si no has configurado Telegram
        
        # Ejecutar en un hilo separado para evitar latencia en el trading
        hilo = threading.Thread(target=self._enviar_async, args=(mensaje,))
        hilo.start()

    def _enviar_async(self, mensaje):
        """Método privado que hace la petición a la red de Telegram."""
        try:
            payload = {
                'chat_id': self.chat_id, 
                'text': mensaje, 
                'parse_mode': 'HTML'
            }
            # Timeout muy corto para evitar cuelgues si la red de Telegram falla
            requests.post(self.base_url, data=payload, timeout=5)
        except Exception as e:
            print(f"⚠️ [Telegram] Error de red al enviar mensaje: {e}")

if __name__ == "__main__":
    print("Módulo Notificador Telegram Compilado.")