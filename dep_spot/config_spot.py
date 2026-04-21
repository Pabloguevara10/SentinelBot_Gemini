# =============================================================================
# NOMBRE: config_spot.py
# UBICACION: /dep_spot/
# OBJETIVO: Fuente unica de verdad para todos los parametros del departamento
#           de trading SPOT. Compatible y coordinado con el ecosistema de futuros.
#
# ESTRATEGIA: Caza de caidas coordinada
#   - Detecta caidas significativas desde el maximo reciente (72h)
#   - Compra en hasta 3 tramos escalonados cuando RSI confirma sobreventas
#   - Solo opera si el analisis de futuros confirma sesgo LONG (coordinacion)
#   - Vende parcialmente en TP1 y TP2; el resto con trailing breakeven
#   - Stop-loss duro en caso de caida no esperada
# =============================================================================

# ---------------------------------------------------------------------------
# GESTION DE CAPITAL
# ---------------------------------------------------------------------------
# Porcentaje del saldo USDT spot disponible a asignar a cada tramo de compra.
# Con 3 tramos de 25% se despliega el 75% del capital; 25% queda de reserva.
PCTS_POR_TRAMO = [0.25, 0.25, 0.25]   # 25% por tramo (max 3 tramos)
RESERVA_MINIMA_PCT  = 0.20            # Nunca usar mas del 80% del saldo disponible
USDT_MINIMO_ORDEN   = 10.0            # Binance rechaza ordenes spot < ~10 USDT

# ---------------------------------------------------------------------------
# DETECCION DE CAIDAS (% de caida desde el maximo de las ultimas VENTANA_H horas)
# ---------------------------------------------------------------------------
VENTANA_HIGH_HORAS  = 72    # Buscar maximo en las ultimas 72h (3 dias)

# Umbral de caida para activar cada tramo (valor positivo = caida)
CAIDA_TRAMO = [0.030, 0.055, 0.080]   # -3%, -5.5%, -8%

# ---------------------------------------------------------------------------
# FILTROS RSI (caida valida solo si RSI confirma sobrevendida)
# ---------------------------------------------------------------------------
RSI_1H_MAX_TRAMO    = [42, 38, 35]    # RSI 1h maximo permitido por tramo
RSI_4H_MAX          = 50              # RSI 4h debe estar por debajo (no sobrecomprado)
RSI_1D_MIN          = 30              # RSI diario minimo (evitar downtrend severo)

# ---------------------------------------------------------------------------
# OBJETIVOS DE VENTA
# ---------------------------------------------------------------------------
TP1_PCT             = 0.040    # +4.0% sobre precio promedio de entrada
TP2_PCT             = 0.080    # +8.0% sobre precio promedio de entrada
SL_PCT              = 0.040    # -4.0% sobre precio promedio de entrada (stop duro)

# Fraccion del holding a vender en cada objetivo
TP1_FRACCION        = 0.40     # Vender 40% en TP1
TP2_FRACCION        = 0.40     # Vender 40% en TP2 (queda 20% con trailing BE)

# Trailing breakeven: el 20% restante se protege con un stop en el precio de entrada
# Una vez que TP2 se alcanza, el stop sube al precio promedio de entrada.

# ---------------------------------------------------------------------------
# COORDINACION CON FUTUROS (modo coordinado)
# ---------------------------------------------------------------------------
# El spot solo compra cuando el departamento de futuros confirma sesgo LONG.
# Se evaluan 3 criterios; se necesitan al menos SCORE_MINIMO para autorizar.
SCORE_MINIMO_COORDINACION = 2  # Minimo de criterios positivos (sobre 3)

# Criterio 1: RSI 4h > 40 (mercado no en caida libre macro)
# Criterio 2: RSI 1h < RSI_1H_MAX_TRAMO[tramo] (sobrevendida a corto)
# Criterio 3: Futuros tiene posicion LONG activa o senales MTF alcistas en 4h

# ---------------------------------------------------------------------------
# COOLDOWNS Y TIEMPOS
# ---------------------------------------------------------------------------
COOLDOWN_ENTRE_TRAMOS_MIN = 20   # Minutos minimos entre activacion de tramos
INTERVALO_CICLO_SEG       = 30   # Frecuencia del ciclo principal del coordinador
TIMEOUT_ORDEN_SEG         = 15   # Segundos max esperando confirmacion de orden

# ---------------------------------------------------------------------------
# MODO DRY-RUN (SEGURIDAD)
# ---------------------------------------------------------------------------
# True  = simular ordenes sin enviarlas a Binance (testnet spot no disponible)
# False = ejecutar ordenes reales en la billetera spot
# Se activa automaticamente si el cliente es testnet de futuros, ya que
# ese testnet no admite endpoints de spot.
DRY_RUN_DEFECTO = True   # PRECAUCION: cambiar a False solo en produccion real

# ---------------------------------------------------------------------------
# NOTIFICACIONES TELEGRAM
# ---------------------------------------------------------------------------
NOTIFICAR_COMPRA    = True
NOTIFICAR_VENTA     = True
NOTIFICAR_SL        = True
NOTIFICAR_CAIDA_DET = True   # Notificar cuando se detecta caida (sin comprar)
