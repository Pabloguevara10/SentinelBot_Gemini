# =============================================================================
# NOMBRE: Simon_Sentinel_Gold_MTF.py
# UBICACION: /simuladores/
# OBJETIVO: Estrategia Gamma V7 en Cascada (4H -> 1H -> 15m)
# =============================================================================
#
# CORRECCIONES APLICADAS:
#   1. prepare_data delegado a CalculadoraIndicadores.preparar_dataframe_simulador.
#      Antes reimplementaba RSI/MACD/OBV con formula distinta a Elliott y MTF2
#      (adjust=True por defecto). Ahora todos los Sentinel comparten la misma
#      fuente unica de verdad.
#   2. Deteccion de timestamp en epoch ms (antes fallaba silenciosamente con
#      CSVs numericos). Delegado a CalculadoraIndicadores.normalizar_timestamp.
#   3. Rama SHORT anadida. Antes solo implementaba LONG pese a ser una
#      estrategia 'cascada MTF' - ahora simetrica con LONG respetando el mismo
#      filtro 4H/1H/15m y usando OBV/MACD como validadores.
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
    from StructureScanner_2 import StructureScanner
    from Reporter import TradingReporter
    from calculadoras_indicadores import CalculadoraIndicadores
    print(f"Entorno vinculado: {tools_path}")
except ImportError as e:
    print(f"Error de Vinculacion: {e}")
    print("Verifica que StructureScanner_2.py este en 'dep_herramientas'.")
    sys.exit(1)

# =============================================================================
# 2. CONFIGURACION DE RUTAS DE DATOS
# =============================================================================
class Config:
    DATA_BASE_PATH = os.path.join(project_root, "data_historica", "AAVEUSDT")

    FILE_4H  = os.path.join(DATA_BASE_PATH, "historico_4h.csv")
    FILE_1H  = os.path.join(DATA_BASE_PATH, "historico_1h.csv")
    FILE_15M = os.path.join(DATA_BASE_PATH, "historico_15m.csv")

    # --- PARAMETROS ESTRATEGICOS ---
    G_RSI_PERIOD = 14
    G_RSI_OVERSOLD_4H = 35
    G_RSI_OVERBOUGHT_4H = 65
    G_RSI_OVERSOLD_15M = 35
    G_RSI_OVERBOUGHT_15M = 65
    G_RSI_SLOPE_MIN = 2
    G_FILTRO_DIST_FIBO_MAX = 0.008
    G_FILTRO_MACD_MIN = 0.0
    G_FILTRO_OBV_SLOPE_MIN = -500
    G_TP_NORMAL = 0.035
    G_SL_NORMAL = 0.020
    G_TRAIL_TRIGGER = 0.50
    INITIAL_CAPITAL = 2000

# =============================================================================
# 3. MOTOR DE PROCESAMIENTO Y SIMULACION
# =============================================================================
class DataProcessor:
    @staticmethod
    def prepare_data(df, rsi_period=Config.G_RSI_PERIOD):
        """Delega en CalculadoraIndicadores (fuente unica de verdad)."""
        return CalculadoraIndicadores.preparar_dataframe_simulador(
            df, rsi_period=rsi_period, incluir_macd=True, incluir_obv=True
        )

class SimonSentinel:
    def __init__(self):
        self.reporter = TradingReporter("Sentinel_Gold_MTF", initial_capital=Config.INITIAL_CAPITAL)
        self.positions = []
        self.scanner_1h = None

    def load_data(self):
        print("Accediendo a base de datos historica...")
        for f in [Config.FILE_4H, Config.FILE_1H, Config.FILE_15M]:
            if not os.path.exists(f):
                print(f"Archivo no encontrado: {f}")
                sys.exit(1)

        # FIX: normalizar timestamp (detecta epoch ms) antes de preparar indicadores.
        df_4h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_4H))
        df_1h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_1H))
        df_15m_raw = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_15M))

        self.df_4h  = DataProcessor.prepare_data(df_4h_raw)
        self.df_1h  = DataProcessor.prepare_data(df_1h_raw)
        self.df_15m = DataProcessor.prepare_data(df_15m_raw)

        for df in [self.df_4h, self.df_1h, self.df_15m]:
            df.set_index('timestamp', inplace=True)

        print("Inicializando StructureScanner_2...")
        self.scanner_1h = StructureScanner(self.df_1h)
        self.scanner_1h.precompute()

    def get_fibo_context(self, ts):
        idx = self.df_1h.index.get_indexer([ts], method='pad')[0]
        if idx == -1: return 999
        ctx = self.scanner_1h.get_fibonacci_context(idx)
        if not ctx: return 999
        price = self.df_1h.iloc[idx]['close']
        return min([abs(price - v) / price for v in ctx['fibs'].values()])

    def run(self):
        print(f"Ejecutando Cascada 4H -> 1H -> 15m (LONG + SHORT)...")
        for i in range(50, len(self.df_15m)):
            row_15m = self.df_15m.iloc[i]
            ts = row_15m.name
            if self.positions:
                self._manage_trade(self.positions[0], row_15m)
                if self.positions[0]['status'] == 'CLOSED':
                    self.reporter.add_trade(self.positions[0])
                    self.positions.clear()
                continue
            self._check_entry(row_15m, ts, i)
        self.reporter.generate_report()

    def _check_entry(self, row_15m, ts, idx_15m):
        idx_4h = self.df_4h.index.get_indexer([ts], method='pad')[0]
        idx_1h = self.df_1h.index.get_indexer([ts], method='pad')[0]
        if idx_4h == -1 or idx_1h == -1: return

        rsi_4h = self.df_4h.iloc[idx_4h]['rsi']
        row_1h = self.df_1h.iloc[idx_1h]
        macd_1h = row_1h['macd_hist']
        obv_slope_1h = row_1h['obv_slope']

        rsi_15m = row_15m['rsi']
        prev_rsi_15m = self.df_15m.iloc[idx_15m - 1]['rsi']
        rsi_slope = rsi_15m - prev_rsi_15m
        dist_fibo = self.get_fibo_context(ts)

        signal = None

        # --- CASCADA LONG ---
        if rsi_4h < Config.G_RSI_OVERSOLD_4H:                                       # Setup 4H
            if rsi_15m < Config.G_RSI_OVERSOLD_15M and rsi_slope > Config.G_RSI_SLOPE_MIN:  # Trigger 15m
                if dist_fibo < Config.G_FILTRO_DIST_FIBO_MAX and \
                   macd_1h > Config.G_FILTRO_MACD_MIN and \
                   obv_slope_1h > Config.G_FILTRO_OBV_SLOPE_MIN:                    # Filtro 1H
                    signal = "LONG"

        # --- CASCADA SHORT (FIX: rama ausente en version previa) ---
        elif rsi_4h > Config.G_RSI_OVERBOUGHT_4H:                                   # Setup 4H
            if rsi_15m > Config.G_RSI_OVERBOUGHT_15M and rsi_slope < -Config.G_RSI_SLOPE_MIN:
                if dist_fibo < Config.G_FILTRO_DIST_FIBO_MAX and \
                   macd_1h < -Config.G_FILTRO_MACD_MIN and \
                   obv_slope_1h < -Config.G_FILTRO_OBV_SLOPE_MIN:
                    signal = "SHORT"

        if signal:
            self._open_position(ts, row_15m['close'], signal)

    def _open_position(self, ts, price, side):
        if side == 'LONG':
            sl_price = price * (1 - Config.G_SL_NORMAL)
            tp_price = price * (1 + Config.G_TP_NORMAL)
        else:
            sl_price = price * (1 + Config.G_SL_NORMAL)
            tp_price = price * (1 - Config.G_TP_NORMAL)

        trade = {
            'Trade_ID': f"MTF_{side[:1]}_{ts.strftime('%m%d%H%M')}",
            'Side': side, 'Entry_Time': ts, 'Entry_Price': price,
            'SL': sl_price, 'TP': tp_price,
            'status': 'OPEN', 'PnL_Pct': 0.0,
            'Exit_Price': None, 'Exit_Time': None
        }
        self.positions.append(trade)

    def _manage_trade(self, trade, row):
        curr = row['close']
        if trade['Side'] == 'LONG':
            if curr >= trade['TP']: self._close(trade, trade['TP'], row.name, "TP")
            elif curr <= trade['SL']: self._close(trade, trade['SL'], row.name, "SL")
        else:
            if curr <= trade['TP']: self._close(trade, trade['TP'], row.name, "TP")
            elif curr >= trade['SL']: self._close(trade, trade['SL'], row.name, "SL")

    def _close(self, trade, price, time, reason):
        trade['Exit_Price'] = price
        trade['Exit_Time'] = time
        trade['Exit_Reason'] = reason
        trade['status'] = 'CLOSED'
        if trade['Side'] == 'LONG':
            trade['PnL_Pct'] = (price - trade['Entry_Price']) / trade['Entry_Price']
        else:
            trade['PnL_Pct'] = (trade['Entry_Price'] - price) / trade['Entry_Price']

if __name__ == "__main__":
    sim = SimonSentinel()
    sim.load_data()
    sim.run()
