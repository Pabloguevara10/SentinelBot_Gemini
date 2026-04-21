# =============================================================================
# config_v2.py — Configuración del Ecosistema V2
# Extiende ia_local/config.py SIN modificarlo.
# =============================================================================
import os

# --- RUTAS ---
_V2_ROOT    = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT  = os.path.dirname(_V2_ROOT)

# --- DETECTOR DE RÉGIMEN (VolatilityRegime) ---
VOL_REGIME_LOOKBACK   = 252    # Barras históricas para percentil ATR (252 x 15m ≈ 1 semana)
VOL_REGIME_LOW_PCT    = 0.30   # Percentil < 30% → régimen LOW
VOL_REGIME_HIGH_PCT   = 0.70   # Percentil > 70% → régimen HIGH
VOL_ATR_PERIOD        = 14     # Periodo ATR

# Multiplicadores de tamaño por régimen:
# LOW vol → aumentar tamaño (tendencias más claras)
# HIGH vol → reducir tamaño (whipsaws frecuentes)
REGIME_SIZE_MULTIPLIERS = {
    0: 1.20,   # LOW
    1: 1.00,   # MEDIUM
    2: 0.65,   # HIGH
}

# --- KELLY SIZER ---
KELLY_MIN_RISK        = 0.005   # 0.5% mínimo de riesgo (floor de seguridad)
KELLY_MAX_RISK        = 0.030   # 3.0% máximo (igual que VIP actual)
KELLY_FRACTION        = 0.50    # Half-Kelly: reduce riesgo de ruina a la mitad
KELLY_WARMUP_TRADES   = 20      # Trades mínimos antes de activar Kelly
KELLY_FALLBACK_RISK   = 0.010   # Riesgo durante warmup (entre light y vip)
KELLY_WINDOW          = 50      # Ventana rolling para estadísticas

# --- BLOCK BOOTSTRAP MC ---
BLOCK_BOOTSTRAP_SIZE  = None    # None = auto: max(5, sqrt(N))
BLOCK_RUIN_THRESHOLD  = 0.10    # Capital < 10% = ruina
BLOCK_RUIN_MAX_PCT    = 3.0     # Máximo % de ruina aceptado
BLOCK_DD_MAX_PCT      = 55.0    # Máximo drawdown P95 aceptado

# --- REWARD CALMAR V2 ---
CALMAR_VENTANA         = 30     # Trades rolling para Calmar
CALMAR_WEIGHT          = 0.30   # Peso del Calmar en el reward (era 0.5 Sharpe)
DD_DURATION_PENALTY    = 0.002  # Penalización por paso en drawdown persistente
DD_DURATION_THRESHOLD  = 0.08   # Umbral DD para activar penalización (8%)
MIN_TRADES_CALMAR      = 5      # Mínimo de trades para calcular Calmar

# --- WALK-FORWARD ---
WF_N_SPLITS           = 6       # Ventanas de test
WF_TEST_BARS          = 2000    # Barras 15m por ventana test (~20 días)
WF_MIN_TRAIN_BARS     = 8000    # Mínimo de barras de entrenamiento
WF_MIN_SHARPE_WINDOW  = 0.0     # Min Sharpe en CUALQUIER ventana (no-overfit check)
WF_PVALUE_THRESHOLD   = 0.10    # p-value máximo para significancia estadística

# --- FEATURES AUMENTADAS ---
FUNDING_RATE_CSV = os.path.join(_PROJ_ROOT, "data_historica", "AAVEUSDT", "funding_rates.csv")

# Features por TF (V2 — reemplaza stochrsi/obv_slope por tiempo + funding)
FEATURES_POR_TF_V2 = {
    "1m":  ["rsi", "macd_hist", "bb_dist", "bb_ancho", "atr_norm"],
    "5m":  ["rsi", "macd_hist", "bb_dist", "bb_ancho", "atr_norm"],
    "15m": ["rsi", "macd_hist", "bb_dist", "bb_ancho", "atr_norm", "hour_sin", "hour_cos"],
    "1h":  ["rsi", "macd_hist", "adx", "bb_dist", "bb_ancho", "funding_rate_norm"],
    "4h":  ["rsi", "macd_hist", "adx", "bb_dist", "bb_ancho", "funding_rate_norm", "funding_cum_8h"],
    "1d":  ["rsi", "macd_hist", "adx", "bb_dist"],
}
