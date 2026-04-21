# =============================================================================
# NOMBRE: Simon_Sentinel_Gold_MTF2.py
# UBICACION: /simuladores/
# OBJETIVO: Simulador de Alta Fidelidad configurado con ADN MTF-9696E766
# =============================================================================
#
# CORRECCIONES APLICADAS:
#   1. prepare_data delegado a CalculadoraIndicadores.preparar_dataframe_simulador
#      (unifica formulas con Elliott y Gold_MTF).
#   2. Deteccion de timestamp epoch ms centralizada.
#   3. FIX CRITICO DE LEVERAGE:
#      Antes: trade['PnL_Pct'] *= LEVERAGE al cierre (infla el retorno sin
#      pagar comisiones ni financiacion proporcional al notional apalancado,
#      y el capital de la simulacion nunca queda en riesgo real).
#      Ahora: el leverage se aplica al SIZING (Qty) como en Elliott, trackeando
#      current_capital y modelando el margen requerido. El PnL_Pct resultante
#      es el retorno real sobre el capital vivo.
#   4. Filtro de sobre-exposicion de margen (capea al 95% del capital disponible).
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
    sys.exit(1)

# =============================================================================
# 2. CONFIGURACION DEL ADN GANADOR (MTF-9696E766)
# =============================================================================
class Config:
    DATA_BASE_PATH = os.path.join(project_root, "data_historica", "AAVEUSDT")
    FILE_4H  = os.path.join(DATA_BASE_PATH, "historico_4h.csv")
    FILE_1H  = os.path.join(DATA_BASE_PATH, "historico_1h.csv")
    FILE_15M = os.path.join(DATA_BASE_PATH, "historico_15m.csv")

    # --- PARAMETROS GENETICOS ---
    # Setup Macro (4H)
    G_RSI_PERIOD_MACRO = 9
    G_RSI_OVERSOLD_MACRO = 36
    G_RSI_OVERBOUGHT_MACRO = 64

    # Setup Micro (15m)
    G_RSI_PERIOD_MICRO = 14
    G_RSI_OVERSOLD_MICRO = 35
    G_RSI_OVERBOUGHT_MICRO = 65

    # Filtros Estructurales (1H)
    G_FILTRO_DIST_FIBO_MAX = 0.015

    # Gestion de Riesgo Institucional
    G_SL_NORMAL = 0.0192       # 1.92%
    G_TP_NORMAL = 0.0427       # 4.27%
    LEVERAGE = 10
    RISK_PER_TRADE = 0.03      # 3% del capital vivo (consistente con Elliott)
    INITIAL_CAPITAL = 1500

# =============================================================================
# 3. PROCESADOR DE DATOS
# =============================================================================
class DataProcessor:
    @staticmethod
    def prepare_data(df, rsi_period):
        """Delega en CalculadoraIndicadores (fuente unica de verdad)."""
        return CalculadoraIndicadores.preparar_dataframe_simulador(
            df, rsi_period=rsi_period, incluir_macd=True, incluir_obv=True
        )

# =============================================================================
# 4. MOTOR DE SIMULACION MULTITEMPORAL
# =============================================================================
class SimonSentinel:
    def __init__(self):
        self.reporter = TradingReporter("Sentinel_MTF-9696E766", initial_capital=Config.INITIAL_CAPITAL)
        self.positions = []
        self.scanner_1h = None
        self.current_capital = Config.INITIAL_CAPITAL

    def load_data(self):
        print("Cargando Datos Historicos...")
        for f in [Config.FILE_4H, Config.FILE_1H, Config.FILE_15M]:
            if not os.path.exists(f):
                print(f"Archivo no encontrado: {f}")
                sys.exit(1)

        df_4h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_4H))
        df_1h_raw  = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_1H))
        df_15m_raw = CalculadoraIndicadores.normalizar_timestamp(pd.read_csv(Config.FILE_15M))

        self.df_4h  = DataProcessor.prepare_data(df_4h_raw,  Config.G_RSI_PERIOD_MACRO)
        self.df_1h  = DataProcessor.prepare_data(df_1h_raw,  14)
        self.df_15m = DataProcessor.prepare_data(df_15m_raw, Config.G_RSI_PERIOD_MICRO)

        for df in [self.df_4h, self.df_1h, self.df_15m]:
            df.set_index('timestamp', inplace=True)

        print("Inicializando Scanner de Estructuras...")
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
        print(f"Ejecutando Simulacion Estricta de ADN: MTF-9696E766 "
              f"(Riesgo: {Config.RISK_PER_TRADE*100:.1f}% | Lev: x{Config.LEVERAGE})...")
        for i in range(50, len(self.df_15m)):
            row_15m = self.df_15m.iloc[i]
            ts = row_15m.name

            if self.positions:
                active_trade = self.positions[0]
                self._manage_trade(active_trade, row_15m)
                if active_trade['status'] == 'CLOSED':
                    self.reporter.add_trade(active_trade)
                    self.positions.clear()
                continue

            self._check_entry(row_15m, ts, i)

        self.reporter.generate_report()

    def _check_entry(self, row_15m, ts, idx_15m):
        idx_4h = self.df_4h.index.get_indexer([ts], method='pad')[0]
        idx_1h = self.df_1h.index.get_indexer([ts], method='pad')[0]
        if idx_4h == -1 or idx_1h == -1: return

        row_4h = self.df_4h.iloc[idx_4h]
        row_1h = self.df_1h.iloc[idx_1h]

        rsi_4h = row_4h['rsi']
        macd_1h = row_1h['macd_hist']
        obv_slope_1h = row_1h['obv_slope']
        dist_fibo_1h = self.get_fibo_context(ts)

        rsi_15m = row_15m['rsi']
        prev_rsi_15m = self.df_15m.iloc[idx_15m-1]['rsi']
        rsi_slope_15m = rsi_15m - prev_rsi_15m

        signal = None

        # --- LOGICA LONG ---
        if rsi_4h < Config.G_RSI_OVERSOLD_MACRO:
            if rsi_15m < Config.G_RSI_OVERSOLD_MICRO and rsi_slope_15m > 2:
                if dist_fibo_1h < Config.G_FILTRO_DIST_FIBO_MAX and macd_1h > 0 and obv_slope_1h > -500:
                    signal = "LONG"

        # --- LOGICA SHORT ---
        elif rsi_4h > Config.G_RSI_OVERBOUGHT_MACRO:
            if rsi_15m > Config.G_RSI_OVERBOUGHT_MICRO and rsi_slope_15m < -2:
                if dist_fibo_1h < Config.G_FILTRO_DIST_FIBO_MAX and macd_1h < 0 and obv_slope_1h < 500:
                    signal = "SHORT"

        if signal:
            self._open_position(ts, row_15m['close'], signal)

    def _open_position(self, ts, price, side):
        if side == 'LONG':
            tp_price = price * (1 + Config.G_TP_NORMAL)
            sl_price = price * (1 - Config.G_SL_NORMAL)
        else:
            tp_price = price * (1 - Config.G_TP_NORMAL)
            sl_price = price * (1 + Config.G_SL_NORMAL)

        # FIX: Leverage aplicado al sizing (no al PnL_Pct al cierre).
        riesgo_usd = self.current_capital * Config.RISK_PER_TRADE
        riesgo_por_moneda = abs(price - sl_price)
        if riesgo_por_moneda == 0: return

        cantidad_monedas = riesgo_usd / riesgo_por_moneda
        margen_requerido = (cantidad_monedas * price) / Config.LEVERAGE

        # Filtro de sobre-exposicion del margen
        if margen_requerido > self.current_capital:
            margen_requerido = self.current_capital * 0.95
            cantidad_monedas = (margen_requerido * Config.LEVERAGE) / price
            riesgo_usd = cantidad_monedas * riesgo_por_moneda  # riesgo efectivo real

        trade = {
            'Trade_ID': f"9696_{side[:1]}_{ts.strftime('%m%d%H%M')}",
            'Side': side, 'Entry_Time': ts, 'Entry_Price': price,
            'SL': sl_price, 'TP': tp_price,
            'Qty': cantidad_monedas,
            'Capital_Entrada': self.current_capital,
            'Riesgo_USD_Declarado': riesgo_usd,
            'Margen_Usado': margen_requerido,
            'status': 'OPEN', 'PnL_Pct': 0.0,
            'Exit_Price': None, 'Exit_Time': None
        }
        self.positions.append(trade)

    def _manage_trade(self, trade, row):
        curr = row['close']
        if trade['Side'] == 'LONG':
            if curr >= trade['TP']: self._close(trade, trade['TP'], row.name)
            elif curr <= trade['SL']: self._close(trade, trade['SL'], row.name)
        else:
            if curr <= trade['TP']: self._close(trade, trade['TP'], row.name)
            elif curr >= trade['SL']: self._close(trade, trade['SL'], row.name)

    def _close(self, trade, price, time):
        trade['Exit_Price'] = price
        trade['Exit_Time'] = time
        trade['status'] = 'CLOSED'

        # Matematicas Financieras Reales (leverage ya dentro de Qty).
        if trade['Side'] == 'LONG':
            pnl_usd = trade['Qty'] * (price - trade['Entry_Price'])
        else:
            pnl_usd = trade['Qty'] * (trade['Entry_Price'] - price)

        self.current_capital += pnl_usd

        # PnL_Pct = retorno real sobre el capital al momento de la entrada.
        # NO se multiplica por LEVERAGE al final (eso era el bug previo).
        trade['PnL_Pct'] = pnl_usd / trade['Capital_Entrada']

if __name__ == "__main__":
    sim = SimonSentinel()
    sim.load_data()
    sim.run()
