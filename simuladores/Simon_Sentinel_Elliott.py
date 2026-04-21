# =============================================================================
# NOMBRE: Simon_Sentinel_Elliott.py
# UBICACION: /simuladores/
# OBJETIVO: Simulador Hibrido MTF + Validacion de Elliott + Riesgo Institucional
# =============================================================================
#
# CORRECCIONES APLICADAS (refactor de consolidacion):
#   1. prepare_data delegado a CalculadoraIndicadores.preparar_dataframe_simulador
#      (elimina reimplementacion de RSI/MACD y garantiza formula unica con
#      Gold_MTF, Gold_MTF2 y produccion).
#   2. Contradiccion de riesgo resuelta: RISK_PER_TRADE = 0.03 (3%).
#      Antes coexistian: valor 0.08, comentario "8%" y print "3%". Se eligio el
#      valor del print porque es el que el usuario ve en cada ejecucion.
#   3. Filtro de sobre-exposicion: ahora recalcula riesgo_usd_efectivo cuando
#      el margen se capea, evitando que el trade asuma mas riesgo del declarado.
#   4. LEVERAGE declarado como atributo institucional (10x).
# =============================================================================

import pandas as pd
import sys
import os

# --- 1. CONFIGURACION DINAMICA DE RUTAS ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

tools_path = os.path.join(project_root, 'dep_herramientas')
sys.path.append(tools_path)

try:
    from Reporter import TradingReporter
    from calculadoras_indicadores import CalculadoraIndicadores
    print(f"Entorno vinculado: {tools_path}")
except ImportError as e:
    print(f"Error de Vinculacion: {e}")
    sys.exit(1)

# =============================================================================
# 2. CONFIGURACION DEL ECOSISTEMA INSTITUCIONAL
# =============================================================================
class Config:
    DATA_BASE_PATH = os.path.join(project_root, "data_historica", "AAVEUSDT")
    FILE_1H  = os.path.join(DATA_BASE_PATH, "historico_1h.csv")
    FILE_15M = os.path.join(DATA_BASE_PATH, "historico_15m.csv")

    # Parametros Elliott y ATR
    ATR_PERIOD = 14
    ATR_MULTIPLIER = 2.5
    FIBO_W2_MIN = 0.382
    FIBO_W2_MAX = 0.950

    # --- GESTION DE RIESGO INSTITUCIONAL ---
    INITIAL_CAPITAL = 2000
    LEVERAGE = 10
    RISK_PER_TRADE = 0.03       # 3% del capital vivo por trade (consistente con el print)
    BE_ACTIVATION_PCT = 0.012   # Si el precio va 1.2% a favor, mover a Breakeven

# =============================================================================
# 3. PROCESADOR Y RASTREADOR DE ONDAS (ATR Pivots)
# =============================================================================
class ElliottProcessor:
    @staticmethod
    def prepare_data(df, rsi_period=14):
        """Delega en CalculadoraIndicadores (fuente unica de verdad)."""
        return CalculadoraIndicadores.preparar_dataframe_simulador(
            df, rsi_period=rsi_period, incluir_macd=True, incluir_obv=False
        )

    @staticmethod
    def precompute_live_pivots(df_1h):
        print("Mapeando topologia estructural del mercado (ATR)...")
        df = df_1h.copy()
        df['atr'] = CalculadoraIndicadores.calcular_atr(df, period=Config.ATR_PERIOD)
        df.dropna(inplace=True)

        tendencia = 1
        ultimo_extremo = df['high'].iloc[0]
        ts_extremo = df.index[0]
        pivotes = []

        for ts, row in df.iterrows():
            umbral = row['atr'] * Config.ATR_MULTIPLIER
            if tendencia == 1:
                if row['high'] > ultimo_extremo:
                    ultimo_extremo = row['high']
                    ts_extremo = ts
                elif row['low'] < ultimo_extremo - umbral:
                    pivotes.append({'ts_pivote': ts_extremo, 'precio': ultimo_extremo, 'tipo': 'MAX', 'ts_confirmacion': ts})
                    tendencia = -1
                    ultimo_extremo = row['low']
                    ts_extremo = ts
            else:
                if row['low'] < ultimo_extremo:
                    ultimo_extremo = row['low']
                    ts_extremo = ts
                elif row['high'] > ultimo_extremo + umbral:
                    pivotes.append({'ts_pivote': ts_extremo, 'precio': ultimo_extremo, 'tipo': 'MIN', 'ts_confirmacion': ts})
                    tendencia = 1
                    ultimo_extremo = row['high']
                    ts_extremo = ts

        return pd.DataFrame(pivotes)

# =============================================================================
# 4. MOTOR DE SIMULACION ELLIOTT
# =============================================================================
class SimonSentinelElliott:
    def __init__(self):
        self.reporter = TradingReporter("Sentinel_Elliott_V3", initial_capital=Config.INITIAL_CAPITAL)
        self.positions = []
        self.current_capital = Config.INITIAL_CAPITAL

    def load_data(self):
        print("Cargando Datos Historicos con Telemetria MACD...")
        df_1h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_1H))
        df_15m_raw = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_15M))

        self.df_1h  = ElliottProcessor.prepare_data(df_1h_raw)
        self.df_15m = ElliottProcessor.prepare_data(df_15m_raw, 14)

        for df in [self.df_1h, self.df_15m]:
            df.set_index('timestamp', inplace=True)

        self.df_pivotes = ElliottProcessor.precompute_live_pivots(self.df_1h)

    def run(self):
        print(f"Iniciando Caza de Onda 3 con Escudo Institucional "
              f"(Riesgo: {Config.RISK_PER_TRADE*100:.1f}% | Lev: x{Config.LEVERAGE})...")
        for i in range(10, len(self.df_15m)):
            row_15m = self.df_15m.iloc[i]
            ts = row_15m.name

            if self.positions:
                active_trade = self.positions[0]
                self._manage_trade(active_trade, row_15m)
                if active_trade['status'] == 'CLOSED':
                    self.reporter.add_trade(active_trade)
                    self.positions.clear()
                continue

            self._check_elliott_entry(row_15m, ts, i)

        self.reporter.generate_report()

    def _check_elliott_entry(self, row_15m, ts, idx_15m):
        pivotes_visibles = self.df_pivotes[self.df_pivotes['ts_confirmacion'] <= ts]
        if len(pivotes_visibles) < 3: return

        p0 = pivotes_visibles.iloc[-3]
        p1 = pivotes_visibles.iloc[-2]
        p2 = pivotes_visibles.iloc[-1]
        w1_size = abs(p1['precio'] - p0['precio'])
        if w1_size == 0: return

        rsi_15m = row_15m['rsi']
        prev_rsi_15m = self.df_15m.iloc[idx_15m-1]['rsi']
        rsi_slope = rsi_15m - prev_rsi_15m
        macd_15m = row_15m['macd_hist']  # Doble Confirmacion

        signal = None
        tp_dinamico = None
        sl_dinamico = None

        # --- LOGICA: CAZA DE ONDA 3 ALCISTA ---
        if p0['tipo'] == 'MIN' and p1['tipo'] == 'MAX' and p2['tipo'] == 'MIN':
            if p2['precio'] > p0['precio']:
                fibo_w2 = abs(p2['precio'] - p1['precio']) / w1_size
                if Config.FIBO_W2_MIN <= fibo_w2 <= Config.FIBO_W2_MAX:
                    if rsi_15m < 48 and rsi_slope > 1 and macd_15m > 0:
                        signal = "LONG"
                        tp_dinamico = p2['precio'] + (w1_size * 1.618)
                        sl_dinamico = p2['precio'] * 0.995

        # --- LOGICA: CAZA DE ONDA 3 BAJISTA ---
        elif p0['tipo'] == 'MAX' and p1['tipo'] == 'MIN' and p2['tipo'] == 'MAX':
            if p2['precio'] < p0['precio']:
                fibo_w2 = abs(p2['precio'] - p1['precio']) / w1_size
                if Config.FIBO_W2_MIN <= fibo_w2 <= Config.FIBO_W2_MAX:
                    if rsi_15m > 52 and rsi_slope < -1 and macd_15m < 0:
                        signal = "SHORT"
                        tp_dinamico = p2['precio'] - (w1_size * 1.618)
                        sl_dinamico = p2['precio'] * 1.005

        if signal and sl_dinamico and tp_dinamico:
            self._open_position(ts, row_15m['close'], signal, tp_dinamico, sl_dinamico)

    def _open_position(self, ts, price, side, tp_price, sl_price):
        # CALCULO DE LOTAJE ESTRATEGICO
        riesgo_usd = self.current_capital * Config.RISK_PER_TRADE
        riesgo_por_moneda = abs(price - sl_price)

        if riesgo_por_moneda == 0: return

        cantidad_monedas = riesgo_usd / riesgo_por_moneda
        margen_requerido = (cantidad_monedas * price) / Config.LEVERAGE

        # Filtro de sobre-exposicion de margen.
        # FIX: al capear el margen, recalcular el riesgo efectivo para que
        # el trade no tome mas riesgo del declarado ni lo reporte mal.
        if margen_requerido > self.current_capital:
            margen_requerido = self.current_capital * 0.95
            cantidad_monedas = (margen_requerido * Config.LEVERAGE) / price
            riesgo_usd = cantidad_monedas * riesgo_por_moneda  # riesgo efectivo real

        trade = {
            'Trade_ID': f"EW3_{side[:1]}_{ts.strftime('%m%d')}",
            'Side': side, 'Entry_Time': ts, 'Entry_Price': price,
            'SL': sl_price, 'TP': tp_price, 'Qty': cantidad_monedas,
            'Capital_Entrada': self.current_capital,
            'Riesgo_USD_Declarado': riesgo_usd,
            'Margen_Usado': margen_requerido,
            'Trailing_Active': False,
            'status': 'OPEN', 'PnL_Pct': 0.0, 'Exit_Price': None, 'Exit_Time': None
        }
        self.positions.append(trade)

    def _manage_trade(self, trade, row):
        curr = row['close']
        entry = trade['Entry_Price']

        if trade['Side'] == 'LONG':
            # Escudo Breakeven Activo
            if not trade['Trailing_Active'] and curr >= entry * (1 + Config.BE_ACTIVATION_PCT):
                trade['SL'] = entry * 1.002  # Breakeven + comisiones
                trade['Trailing_Active'] = True

            if curr >= trade['TP']: self._close(trade, trade['TP'], row.name)
            elif curr <= trade['SL']: self._close(trade, trade['SL'], row.name)

        else:
            # Escudo Breakeven Activo
            if not trade['Trailing_Active'] and curr <= entry * (1 - Config.BE_ACTIVATION_PCT):
                trade['SL'] = entry * 0.998  # Breakeven + comisiones
                trade['Trailing_Active'] = True

            if curr <= trade['TP']: self._close(trade, trade['TP'], row.name)
            elif curr >= trade['SL']: self._close(trade, trade['SL'], row.name)

    def _close(self, trade, price, time):
        trade['Exit_Price'] = price
        trade['Exit_Time'] = time
        trade['status'] = 'CLOSED'

        # Matematicas Financieras Reales
        if trade['Side'] == 'LONG':
            pnl_usd = trade['Qty'] * (price - trade['Entry_Price'])
        else:
            pnl_usd = trade['Qty'] * (trade['Entry_Price'] - price)

        self.current_capital += pnl_usd

        # PnL_Pct adaptado para que el Reporter calcule la curva de balance correctamente
        trade['PnL_Pct'] = pnl_usd / trade['Capital_Entrada']

if __name__ == "__main__":
    sim = SimonSentinelElliott()
    sim.load_data()
    sim.run()
