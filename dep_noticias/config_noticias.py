# =============================================================================
# NOMBRE: config_noticias.py
# UBICACION: /dep_noticias/
# OBJETIVO: Parametros del modulo de noticias y clasificacion de riesgo.
#
# FUENTES:
#   Nivel 1: CryptoPanic API (requiere token gratuito de cryptopanic.com)
#            Si no hay token en .env, se salta esta fuente automaticamente.
#   Nivel 2: RSS publicos de CoinTelegraph, CoinDesk, Decrypt (sin autenticacion)
#
# MODELO NLP:
#   FinBERT (ProsusAI/finbert) — modelo BERT preentrenado en texto financiero.
#   Se descarga automaticamente de HuggingFace en el primer uso (~420 MB).
#   Requiere: transformers + torch (ya instalados por el modulo IA).
#
# VARIABLES DE ENTORNO (en .env):
#   CRYPTOPANIC_TOKEN = tu_token_aqui    (obtenlo en cryptopanic.com, es gratis)
# =============================================================================

import os

# ---------------------------------------------------------------------------
# FUENTES DE NOTICIAS
# ---------------------------------------------------------------------------

# CryptoPanic API — filtra por moneda, muy relevante para crypto
CRYPTOPANIC_API_URL = "https://cryptopanic.com/api/v1/posts/"
CRYPTOPANIC_TOKEN   = os.getenv("CRYPTOPANIC_TOKEN", "")  # vacío = fuente deshabilitada

# RSS publicos sin autenticacion (fallback siempre disponible)
FUENTES_RSS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/.rss/full/",
]

# Palabras clave para filtrar noticias relevantes al mercado crypto
# (descartar noticias de otras industrias en feeds generales)
KEYWORDS_RELEVANTES = [
    "bitcoin", "btc", "ethereum", "eth", "crypto", "blockchain",
    "binance", "coinbase", "defi", "altcoin", "market", "bull", "bear",
    "regulation", "sec", "hack", "exploit", "stablecoin", "usdt", "usdc",
    "liquidation", "whale", "exchange", "token", "airdrop", "rug",
    "xrp", "ripple", "solana", "sol", "aave", "comp",
]

# ---------------------------------------------------------------------------
# MODELO NLP
# ---------------------------------------------------------------------------

# Modelo FinBERT de HuggingFace (preentrenado en texto financiero)
# Se descarga automaticamente en el primer uso y se cachea localmente
FINBERT_MODEL = "ProsusAI/finbert"

# Timeout de inferencia por batch (segundos)
FINBERT_TIMEOUT_SEG = 30

# Tamano maximo de batch (titulos) por inferencia
FINBERT_BATCH_SIZE = 16

# ---------------------------------------------------------------------------
# PARAMETROS DE CLASIFICACION
# ---------------------------------------------------------------------------

# Ventana temporal: solo considerar noticias de las ultimas N horas
VENTANA_HORAS = 6

# Numero de noticias recientes a clasificar (las mas nuevas primero)
N_NOTICIAS_CLASIFICAR = 20

# Peso temporal: noticias mas recientes pesan mas en el score final
# Una noticia de hace 1h pesa DECAY_BASE^1, hace 2h pesa DECAY_BASE^2, etc.
DECAY_BASE = 0.75   # 0.75^4h ≈ 0.32 (noticias de hace 4h ya pesan poco)

# ---------------------------------------------------------------------------
# UMBRALES DE RIESGO
# ---------------------------------------------------------------------------

# Score compuesto: 1.0 = muy positivo, -1.0 = muy negativo
# Calculado como promedio ponderado por recencia de los scores FinBERT

# Por debajo de este score: BLACKOUT AUTOMATICO (suspender nuevos tramos spot)
UMBRAL_BLACKOUT_AUTO = -0.55

# Por debajo de este score: ALERTA (notificar por Telegram pero no bloquear)
UMBRAL_ALERTA = -0.30

# Por encima de este score: recuperacion (desactivar blackout automatico)
# Se usa histeresis (umbral de recuperacion != umbral de activacion) para
# evitar que el blackout se active/desactive demasiado rapido.
UMBRAL_RECUPERACION = -0.15

# Minimo de noticias clasificadas para que el score sea valido
# (evita que 1 sola noticia negativa active el blackout)
MIN_NOTICIAS_VALIDAS = 3

# ---------------------------------------------------------------------------
# TIEMPOS
# ---------------------------------------------------------------------------

# Intervalo de actualizacion del monitor (minutos)
INTERVALO_FETCH_MIN = 5

# Timeout de cada request HTTP (segundos)
HTTP_TIMEOUT_SEG = 10

# Tiempo minimo que debe durar un blackout automatico antes de poder
# desactivarse automaticamente (evita fluctuaciones rapidas)
BLACKOUT_MIN_DURACION_MIN = 30

# ---------------------------------------------------------------------------
# NOTIFICACIONES
# ---------------------------------------------------------------------------

NOTIFICAR_BLACKOUT_AUTO    = True   # Telegram cuando se activa blackout por IA
NOTIFICAR_RECUPERACION_AUTO = True   # Telegram cuando el blackout se levanta
NOTIFICAR_ALERTA           = True   # Telegram cuando score cae a zona de alerta
