# =============================================================================
# NOMBRE: monitor_mercado.py
# UBICACION: /dep_analisis/
# OBJETIVO: Descargar K-lines en vivo de Binance. Los indicadores se delegan
#           en dep_herramientas/calculadoras_indicadores.py (fuente unica de
#           verdad compartida con los simuladores Cazador y Sentinel).
# =============================================================================
#
# REFACTOR: antes este modulo reimplementaba el pipeline MTF (RSI/MACD/
# StochRSI/ADX/Bollinger) con pandas_ta, y los simuladores Cazador
# importaban este modulo directamente, acoplando backtest a codigo de
# produccion. Ahora todo el calculo vive en dep_herramientas y este
# archivo solo descarga velas y delega.

import os
import sys
import pandas as pd

# Vincular dep_herramientas para importar la calculadora unificada.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
_TOOLS_PATH = os.path.join(_PROJECT_ROOT, "dep_herramientas")
if _TOOLS_PATH not in sys.path:
    sys.path.append(_TOOLS_PATH)

from calculadoras_indicadores import CalculadoraIndicadores


class MonitorMercado:
    def __init__(self, client):
        """
        Recibe el cliente oficial de Binance inyectado desde el Orquestador Central.
        """
        self.client = client

    def obtener_velas(self, symbol, timeframe, limit=150):
        """
        Descarga el historico reciente de velas japonesas.
        Limite 150 para que ADX/MACD converjan con precision.
        """
        try:
            klines = self.client.futures_klines(symbol=symbol, interval=timeframe, limit=limit)

            df = pd.DataFrame(klines, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])

            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)

            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

        except Exception as e:
            print(f"[MonitorMercado] Error descargando velas de {timeframe} para {symbol}: {e}")
            return pd.DataFrame()

    def calcular_indicadores(self, df, rsi_period=14):
        """
        Enriquece el DataFrame con la bateria MTF completa (RSI, MACD, StochRSI,
        ADX, Bollinger Bands). Delega en CalculadoraIndicadores para garantizar
        que produccion y simuladores usen exactamente la misma formula.
        """
        return CalculadoraIndicadores.preparar_dataframe_mtf(df, rsi_period=rsi_period)
