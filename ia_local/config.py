# =============================================================================
# NOMBRE: config.py
# UBICACION: /ia_local/
# OBJETIVO: Fuente unica de verdad para todos los hiperparametros del sistema
#           de IA local. Centralizar aqui evita que los modulos hagan asunciones
#           distintas sobre ventanas, features, etc.
# =============================================================================

import os
import sys as _sys

# --- RUTAS DEL ECOSISTEMA ---
IA_ROOT       = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(IA_ROOT)
DATA_BASE     = os.path.join(PROJECT_ROOT, "data_historica")
TOOLS_PATH    = os.path.join(PROJECT_ROOT, "dep_herramientas")
DEP_DES_PATH  = os.path.join(PROJECT_ROOT, "dep_desarrollo")

# ---------------------------------------------------------------------------
# SIMBOLO ACTIVO — leido desde GestorSimbolos (simbolo_activo.json).
# Si no se puede importar GestorSimbolos se usa "AAVEUSDT" como fallback.
# Para sobrescribir desde CLI: pasar --symbol XRPUSDT al script principal.
# ---------------------------------------------------------------------------
def _leer_simbolo_activo() -> str:
    """Lee el simbolo activo del GestorSimbolos. Fallback: AAVEUSDT."""
    try:
        if PROJECT_ROOT not in _sys.path:
            _sys.path.insert(0, PROJECT_ROOT)
        from dep_herramientas.gestor_simbolos import GestorSimbolos
        return GestorSimbolos().simbolo
    except Exception:
        return "AAVEUSDT"

SYMBOL    = _leer_simbolo_activo()
DATA_PATH = os.path.join(DATA_BASE, SYMBOL)

# --- TEMPORALIDADES Y CONFIGURACION DE VENTANAS ---
# Cada temporalidad tiene su propia ventana de lookback:
# ventanas mas cortas en TF rapidas (1m): mas reactividad
# ventanas mas largas en TF lentas (4h, 1d): mas contexto

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]

WINDOW_SIZES = {
    "1m":  60,   # Ultima hora en 1m
    "5m":  48,   # Ultimas 4h en 5m
    "15m": 32,   # Ultimas 8h en 15m
    "1h":  24,   # Ultimo dia en 1h
    "4h":  10,   # Ultimos 40h (casi 2 dias) en 4h
    "1d":  5,    # Ultimos 5 dias en 1d
}

# Features por temporalidad. Se calculan con CalculadoraIndicadores.
# El orden importa: debe ser consistente entre entrenamiento e inferencia.
FEATURES_SENTINEL = ["rsi", "macd_hist", "obv_slope", "bb_dist", "atr_norm"]
FEATURES_MTF_FULL = ["rsi", "macd_hist", "stochrsi", "adx", "bb_dist",
                      "bb_ancho", "atr_norm", "obv_slope"]

# Mapeado por TF (algunas TF lentas no necesitan StochRSI ni OBV granular)
FEATURES_POR_TF = {
    "1m":  ["rsi", "macd_hist", "bb_dist", "bb_ancho", "atr_norm"],
    "5m":  ["rsi", "macd_hist", "bb_dist", "bb_ancho", "atr_norm"],
    "15m": ["rsi", "macd_hist", "stochrsi", "bb_dist", "bb_ancho", "atr_norm"],
    "1h":  ["rsi", "macd_hist", "adx", "bb_dist", "bb_ancho", "obv_slope"],
    "4h":  ["rsi", "macd_hist", "adx", "bb_dist", "bb_ancho", "obv_slope"],
    "1d":  ["rsi", "macd_hist", "adx", "bb_dist"],
}

# Dimension del vector de estado del mercado (salida del encoder)
MARKET_STATE_DIM = 512

# Dimension del vector de estado del portafolio
# 6 dims base + 3 dims TSL (ratio_posicion_rest, tsl_distancia_norm, incertidumbre)
PORTFOLIO_STATE_DIM = 9

# Dimension total del estado post-encoder que recibe el ActorCriticHead
TOTAL_STATE_DIM = MARKET_STATE_DIM + PORTFOLIO_STATE_DIM  # 521

# Dimension real del tensor de mercado RAW (pre-encoder, aplanado)
# = sum(WINDOW_SIZES[tf] * len(FEATURES_POR_TF[tf]) for tf in TIMEFRAMES)
# = 60*5 + 48*5 + 32*6 + 24*6 + 10*6 + 5*4 = 956
MARKET_RAW_DIM = sum(
    WINDOW_SIZES[tf] * len(FEATURES_POR_TF[tf]) for tf in TIMEFRAMES
)

# Dimension del observation_space del TradingEnv (raw market flat + portfolio)
# Este es el vector que el env entrega; el MarketFeatureExtractor lo codifica
# a TOTAL_STATE_DIM (518) antes de pasarlo al ActorCriticHead.
OBS_SPACE_DIM = MARKET_RAW_DIM + PORTFOLIO_STATE_DIM  # 956 + 9 = 965

# --- ARQUITECTURA DEL ENCODER ---
LSTM_HIDDEN_PER_TF = {
    "1m":  64,
    "5m":  64,
    "15m": 128,
    "1h":  128,
    "4h":  128,
    "1d":  64,
}
LSTM_LAYERS         = 2
ATTENTION_HEADS     = 8
ENCODER_DROPOUT     = 0.15

# --- ARQUITECTURA DEL AGENTE PPO ---
N_ACCIONES     = 10        # HOLD, LONG×3, SHORT×3, CLOSE, PYR_L, PYR_S
ACTOR_LAYERS   = [256, 128]
CRITIC_LAYERS  = [256, 128]
AGENT_DROPOUT  = 0.20

# --- ESPACIO DE ACCIONES ---
ACCION_HOLD         = 0
ACCION_LONG_SMALL   = 1   # 0.5% del capital
ACCION_LONG_NORMAL  = 2   # 1.0% del capital
ACCION_LONG_GRANDE  = 3   # 2.0% del capital
ACCION_SHORT_SMALL  = 4
ACCION_SHORT_NORMAL = 5
ACCION_SHORT_GRANDE = 6
ACCION_CLOSE        = 7
ACCION_PIR_LONG     = 8   # Piramidacion long
ACCION_PIR_SHORT    = 9   # Piramidacion short

# Mapping accion -> porcentaje de capital
CAPITAL_PCT_POR_ACCION = {
    ACCION_HOLD:         0.000,
    ACCION_LONG_SMALL:   0.005,
    ACCION_LONG_NORMAL:  0.010,
    ACCION_LONG_GRANDE:  0.020,
    ACCION_SHORT_SMALL:  0.005,
    ACCION_SHORT_NORMAL: 0.010,
    ACCION_SHORT_GRANDE: 0.020,
    ACCION_CLOSE:        0.000,
    ACCION_PIR_LONG:     0.005,
    ACCION_PIR_SHORT:    0.005,
}

# --- HIPERPARAMETROS DE ENTRENAMIENTO PPO ---
# Criterio unificado v2 (2026-04-18):
#   clip_fraction objetivo < 0.15  |  approx_kl objetivo < 0.03
#   Reduccion moderada respecto a defaults SB3 para evitar saltos de politica
#   grandes con episodios largos de trading (1500+ pasos por episodio).
#   online_trainer.py usa LR/10 = 2e-5 para fine-tuning — no modificar ahi.
LEARNING_RATE       = 2e-4    # era 3e-4 — pasos de gradiente mas conservadores
GAMMA               = 0.995   # Factor de descuento (largo plazo importa en trading)
GAE_LAMBDA          = 0.95    # Generalized Advantage Estimation
CLIP_RANGE          = 0.15    # era 0.2 — limita cambio de politica por iteracion
N_EPOCHS            = 8       # era 10 — menos reutilizacion del mismo batch
BATCH_SIZE          = 512
MINI_BATCH_SIZE     = 64
ENTROPY_COEF        = 0.01    # Exploracion (penaliza politica demasiado determinista)
VF_COEF             = 0.5     # Peso de la perdida del critic vs el actor

# --- REPLAY BUFFER ---
REPLAY_BUFFER_SIZE  = 1_000_000   # 1M experiencias (~18 GB RAM en float32)
UPDATE_EVERY_N_STEPS = 200        # Actualizar pesos cada N pasos de entorno
PRIORITIZED_ALPHA   = 0.6         # Exponente de prioridad en PER
PRIORITIZED_BETA    = 0.4         # Correccion de sesgo en PER (sube con el tiempo)

# --- FUNCION DE RECOMPENSA ---
REWARD_SHARPE_WEIGHT      = 0.5   # Peso del Sharpe rolling en la recompensa
REWARD_DRAWDOWN_PENALTY   = 2.0   # Penalizacion por superar threshold de DD
REWARD_DRAWDOWN_THRESHOLD = 0.08  # Umbral de drawdown (8%)
REWARD_OVERTRADE_PENALTY  = 0.10  # Penalizacion por > MAX_TRADES_DIA trades/dia
MAX_TRADES_DIA            = 8     # Threshold de sobreoperacion

REWARD_BONUS_TP           = 1.0   # Bonus por cerrar en TP
REWARD_BONUS_BE           = 0.3   # Bonus por cerrar en Breakeven
REWARD_PENALTY_SL         = -0.5  # Penalizacion por SL (ademas del PnL negativo)

# --- ENTORNO DE SIMULACION ---
INITIAL_CAPITAL     = 2000.0   # Consistente con Config de los simuladores
LEVERAGE            = 10
SL_PCT_DEFECTO      = 0.019    # 1.9% - cercano al ADN MTF-9696E766
TP_PCT_DEFECTO      = 0.043    # 4.3%
MAKER_FEE           = 0.0002   # 0.02% (Binance Futures maker)
TAKER_FEE           = 0.0005   # 0.05% (Binance Futures taker)
SLIPPAGE_ESTIMADO   = 0.0003   # 0.03% de slippage promedio en AAVE

# Periodo de calentamiento: velas iniciales que la IA no puede operar
# (espera a que los indicadores converjan)
WARMUP_STEPS = 60

# --- VALIDACION Y DEPLOY ---
MIN_TRADES_PARA_EVALUAR  = 20       # Igual que CertificadorMonteCarlo
SHARPE_MINIMO_DEPLOY     = 1.0      # No hacer deploy si Sharpe < 1.0
DRAWDOWN_MAXIMO_DEPLOY   = 0.15     # No hacer deploy si DD > 15%
RUINA_MAXIMA_MC          = 3.0      # Riesgo de ruina MC < 3% (igual que certificador)
MONTECARLO_ITERACIONES   = 1000     # Consistente con CertificadorMonteCarlo

# --- DETECTOR DE REGIMEN ---
N_REGIMENES = 6
REGIMEN_NOMBRES = [
    "TENDENCIA_ALCISTA_FUERTE",
    "TENDENCIA_BAJISTA_FUERTE",
    "RANGO_COMPRIMIDO",
    "RANGO_VOLATIL",
    "RUPTURA_ALCISTA",
    "RUPTURA_BAJISTA",
]
CONFIANZA_MINIMA_REGIMEN = 0.70  # Si < 70%, usar agente universal

# --- SERVIDOR DE INFERENCIA ---
# Las rutas apuntan a la carpeta del simbolo activo (con fallback AAVEUSDT legacy).
IA_SERVER_HOST    = "127.0.0.1"
IA_SERVER_PORT    = 8080
IA_SERVER_URL     = f"http://{IA_SERVER_HOST}:{IA_SERVER_PORT}"

def _ruta_inference(filename: str) -> str:
    """Devuelve la ruta al modelo dentro de ia_local/inference/SYMBOL/ con
    fallback a ia_local/inference/ para compatibilidad con AAVEUSDT legacy."""
    ruta_nueva = os.path.join(IA_ROOT, "inference", SYMBOL, filename)
    ruta_legacy = os.path.join(IA_ROOT, "inference", filename)
    # Si ya existe la ruta nueva (o es un nuevo simbolo), usarla siempre
    if SYMBOL != "AAVEUSDT":
        return ruta_nueva
    # Para AAVEUSDT: priorizar legacy si existe, sino usar nueva
    return ruta_legacy if os.path.exists(ruta_legacy) else ruta_nueva

ONNX_MODEL_PATH   = _ruta_inference("modelo_produccion.onnx")
TORCH_MODEL_PATH  = _ruta_inference("modelo_produccion.pt")

# --- MLFLOW (tracking local) ---
# En Windows os.path genera "C:\...\mlflow_runs" que MLflow parsea como scheme "c:"
# Se usa pathlib.Path.as_uri() para obtener "file:///C:/..." que si es valido.
import pathlib as _pathlib
_mlflow_dir = os.path.join(IA_ROOT, "mlflow_runs")
os.makedirs(_mlflow_dir, exist_ok=True)
MLFLOW_TRACKING_URI = _pathlib.Path(_mlflow_dir).as_uri()   # file:///C:/...
MLFLOW_EXPERIMENT   = "ia_trading_local"

# --- EVOLUCION MENSUAL ---
POBLACION_EVOLUTIVA = 20        # Variantes por generacion
ELITE_SIZE          = 5         # Las 5 mejores pasan a la siguiente generacion
DIAS_EVALUACION_VAR = 3         # Cada variante se evalua 3 dias de datos

# --- MODO HIBRIDO (IA vs Reglas) ---
IA_CAPITAL_PCT      = 0.70      # La IA controla el 70% del capital
REGLAS_CAPITAL_PCT  = 0.30      # Las reglas clasicas controlan el 30%
CONFIANZA_IA_SOLO   = 0.85      # Si confianza > 85% y reglas callan, ejecutar solo IA

# --- GESTION ACTIVA DE POSICION (TSL + CIERRES PARCIALES) ---
# Espacio de acciones del agente TSL: MultiDiscrete([3, 4])
#   Dim 0 — decision TSL:      0=MANTENER, 1=ACERCAR_SUAVE, 2=ACERCAR_AGRESIVO
#   Dim 1 — cierre parcial:    0=0%, 1=25%, 2=50%, 3=100%
TSL_ACCIONES_TSL        = 3    # MANTENER / ACERCAR_SUAVE / ACERCAR_AGRESIVO
TSL_ACCIONES_CIERRE     = 4    # 0% / 25% / 50% / 100%

TSL_MANTENER            = 0
TSL_ACERCAR_SUAVE       = 1    # Acercar TSL a 1.5×ATR
TSL_ACERCAR_AGRESIVO    = 2    # Acercar TSL a 0.8×ATR (casi tocar precio)

CIERRE_0PCT             = 0
CIERRE_25PCT            = 1
CIERRE_50PCT            = 2
CIERRE_100PCT           = 3

# Multiplicadores ATR por tipo de accion TSL
TSL_ATR_NORMAL          = 2.0   # Distancia normal de mantenimiento
TSL_ATR_SUAVE           = 1.5   # Acercamiento suave (reduce volatilidad tolerable)
TSL_ATR_AGRESIVO        = 0.8   # Acercamiento agresivo (casi breakeven)

# Umbrales de incertidumbre para la funcion de recompensa
INCERTIDUMBRE_ALTA      = 0.65  # Por encima de esto: mercado incierto
INCERTIDUMBRE_MEDIA     = 0.40  # Zona neutral
INCERTIDUMBRE_BAJA      = 0.25  # Por debajo: mercado claro

# Recompensas calibradas de los 4 escenarios TSL
# Premio Mayor:  cerro 50% en alta incertidumbre + mercado colapso
REWARD_TSL_PREMIO_MAYOR   =  3.0
# Premio Menor:  mantuvo 100% en ruido menor + alcanzo TP completo
REWARD_TSL_PREMIO_MENOR   =  1.0
# Castigo Oportunidad:  cerro 50% prematuramente + mercado siguio subiendo
REWARD_TSL_CASTIGO_OPT    = -1.5
# Castigo Letal:  ignoro incertidumbre alta + mercado revirtio + SL total
REWARD_TSL_CASTIGO_LETAL  = -4.0
