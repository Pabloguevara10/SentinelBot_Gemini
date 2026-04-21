# Modulo: calculadoras_indicadores.py - Pertenece a dep_herramientas
#
# Fuente UNICA de verdad de indicadores tecnicos para todo el ecosistema:
#   - Simuladores (Sentinel Elliott, Gold_MTF, Gold_MTF2, Maestro/Master Cazador).
#   - Produccion (dep_analisis/monitor_mercado delega aqui para MTF completo).
#
# Si cambias alguna formula aqui, cambia en UN solo lugar y todos los backtests
# y el motor en vivo quedaran sincronizados automaticamente.

import pandas as pd
import numpy as np


class CalculadoraIndicadores:

    # =========================================================================
    # RSI
    # =========================================================================
    @staticmethod
    def calcular_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """RSI clasico de Wilder (EWM). Usado por produccion."""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def calcular_rsi_simple(series: pd.Series, period: int = 14) -> pd.Series:
        """
        RSI con rolling mean simple (no Wilder).
        Firma usada historicamente por los simuladores Sentinel:
        mantiene la reproducibilidad de los backtests existentes.
        """
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    # =========================================================================
    # MACD
    # =========================================================================
    @staticmethod
    def calcular_macd_histograma(series: pd.Series, fast: int = 12,
                                  slow: int = 26, signal: int = 9) -> pd.Series:
        """
        Histograma MACD con EWM(adjust=False) - convencion estandar.
        Unificado para que Elliott, Gold_MTF y Gold_MTF2 produzcan EXACTAMENTE
        el mismo valor (antes Gold_MTF/MTF2 usaban adjust=True por omision).
        """
        k_fast = series.ewm(span=fast, adjust=False).mean()
        k_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = k_fast - k_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line - signal_line

    # =========================================================================
    # OBV
    # =========================================================================
    @staticmethod
    def calcular_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """On Balance Volume acumulado."""
        return (np.sign(close.diff()) * volume).fillna(0).cumsum()

    # =========================================================================
    # BOLLINGER BANDS
    # =========================================================================
    @staticmethod
    def calcular_bollinger_bands(series: pd.Series, period: int = 20,
                                  std_dev: float = 2.0):
        """Devuelve Banda Superior, Media (SMA) y Banda Inferior."""
        sma = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band, sma, lower_band

    # =========================================================================
    # ATR
    # =========================================================================
    @staticmethod
    def calcular_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average True Range (volatilidad) con rolling mean."""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())

        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        return true_range.rolling(window=period).mean()

    # =========================================================================
    # FVG (Fair Value Gaps)
    # =========================================================================
    @staticmethod
    def detectar_fvg(df: pd.DataFrame) -> pd.DataFrame:
        """
        Escaner de Fair Value Gaps (vacios de liquidez institucional).
        Identifica FVG Alcistas (Bullish) y Bajistas (Bearish).
        """
        df = df.copy()
        df['fvg_bull'] = False
        df['fvg_bear'] = False

        bullish_cond = df['low'] > df['high'].shift(2)
        bearish_cond = df['high'] < df['low'].shift(2)

        df.loc[bullish_cond, 'fvg_bull'] = True
        df.loc[bearish_cond, 'fvg_bear'] = True

        return df

    # =========================================================================
    # DIVERGENCIAS RSI (precio vs RSI)
    # =========================================================================
    @staticmethod
    def detectar_divergencia_rsi(df: pd.DataFrame, lookback: int = 14,
                                  rsi_col: str = 'rsi') -> str:
        """
        Detecta divergencias clásicas entre precio y RSI.

        Método: compara los 2 últimos swings (pivots) del precio con los del RSI.

        Divergencia ALCISTA (bullish):
            Precio hace LOW más bajo, RSI hace LOW más alto.
        Divergencia BAJISTA (bearish):
            Precio hace HIGH más alto, RSI hace HIGH más bajo.

        Los pivots deben estar separados por al menos `lookback` barras
        para evitar detecciones en flat zones o ruido.

        Args:
            df:       DataFrame con columnas 'close', 'high', 'low' y rsi_col.
            lookback: ventana para buscar pivots (default 14 barras).
            rsi_col:  nombre de la columna RSI.

        Returns:
            "ALCISTA", "BAJISTA" o "Ninguna"
        """
        if df is None or len(df) < lookback * 3 or rsi_col not in df.columns:
            return "Ninguna"

        high  = df['high'].values
        low   = df['low'].values
        rsi   = df[rsi_col].values
        n     = len(df)
        half  = lookback // 2

        # --- Encontrar pivots y deduplicar (solo el primero de cada cluster) ---
        raw_lows  = []
        raw_highs = []
        for i in range(half, n - half):
            win_lo = low[max(0, i - half):min(n, i + half + 1)]
            if low[i] <= win_lo.min():
                raw_lows.append(i)
            win_hi = high[max(0, i - half):min(n, i + half + 1)]
            if high[i] >= win_hi.max():
                raw_highs.append(i)

        # Dedup: colapsar pivots separados por < lookback barras (mismo swing)
        def dedup(indices, min_sep):
            if not indices:
                return []
            result = [indices[0]]
            for idx in indices[1:]:
                if idx - result[-1] >= min_sep:
                    result.append(idx)
            return result

        pivot_lows  = dedup(raw_lows,  lookback)
        pivot_highs = dedup(raw_highs, lookback)

        # --- Divergencia ALCISTA: 2 últimos pivot lows ---
        if len(pivot_lows) >= 2:
            i1, i2 = pivot_lows[-2], pivot_lows[-1]
            # Segundo pivot debe ser en la mitad reciente del DataFrame
            if i2 >= n // 2:
                if low[i2] < low[i1] and rsi[i2] > rsi[i1]:
                    return "ALCISTA"

        # --- Divergencia BAJISTA: 2 últimos pivot highs ---
        if len(pivot_highs) >= 2:
            i1, i2 = pivot_highs[-2], pivot_highs[-1]
            if i2 >= n // 2:
                if high[i2] > high[i1] and rsi[i2] < rsi[i1]:
                    return "BAJISTA"

        return "Ninguna"

    # =========================================================================
    # HELPERS DE NORMALIZACION DE DATA
    # =========================================================================
    @staticmethod
    def normalizar_timestamp(df: pd.DataFrame,
                              columna: str = 'timestamp') -> pd.DataFrame:
        """
        Convierte la columna de timestamp detectando epoch en milisegundos.
        Centraliza el patron que Elliott/MTF2 tenian inline y que Gold_MTF
        omitia (generando crashes silenciosos con CSVs en epoch).
        """
        df = df.copy()
        col = df[columna]
        if pd.api.types.is_numeric_dtype(col) and len(col) > 0 and col.iloc[0] > 1e10:
            df[columna] = pd.to_datetime(col, unit='ms')
        else:
            df[columna] = pd.to_datetime(col)
        return df

    # =========================================================================
    # PIPELINE UNIFICADO PARA SIMULADORES SENTINEL
    # =========================================================================
    @staticmethod
    def preparar_dataframe_simulador(df: pd.DataFrame,
                                      rsi_period: int = 14,
                                      incluir_macd: bool = True,
                                      incluir_obv: bool = True) -> pd.DataFrame:
        """
        Prepara un DataFrame de velas con RSI simple + MACD histograma + OBV slope.

        Fuente UNICA de verdad para los simuladores Sentinel
        (Elliott, Gold_MTF, Gold_MTF2). Si alguno requiere un indicador distinto
        debe anadirse aqui, no reimplementarse en el simulador.
        """
        df = df.copy()
        df.columns = [c.lower().strip() for c in df.columns]

        df['rsi'] = CalculadoraIndicadores.calcular_rsi_simple(
            df['close'], period=rsi_period
        )

        if incluir_macd:
            df['macd_hist'] = CalculadoraIndicadores.calcular_macd_histograma(
                df['close']
            )

        if incluir_obv and 'volume' in df.columns:
            df['obv'] = CalculadoraIndicadores.calcular_obv(
                df['close'], df['volume']
            )
            df['obv_slope'] = df['obv'].diff(3).fillna(0)

        return df.dropna()

    # =========================================================================
    # PIPELINE UNIFICADO PARA SIMULADORES CAZADOR Y PRODUCCION MTF
    # =========================================================================
    @staticmethod
    def preparar_dataframe_mtf(df: pd.DataFrame,
                                rsi_period: int = 14) -> pd.DataFrame:
        """
        Enriquecimiento completo (RSI, MACD, StochRSI, ADX, Bollinger) usando
        pandas_ta - la libreria que ya usa produccion en monitor_mercado.

        Desacopla los simuladores 'Cazador' de dep_analisis.monitor_mercado
        y permite que produccion delegue aqui para eliminar duplicacion.
        """
        if df is None or df.empty:
            return df

        try:
            import pandas_ta as ta
        except ImportError:
            raise ImportError(
                "preparar_dataframe_mtf requiere pandas_ta instalado. "
                "Ejecuta: pip install pandas_ta"
            )

        df = df.copy()

        df['rsi'] = ta.rsi(df['close'], length=rsi_period)

        macd_df = ta.macd(df['close'], fast=12, slow=26, signal=9)
        if macd_df is not None:
            df['macd'] = macd_df.iloc[:, 0]
            df['macd_hist'] = macd_df.iloc[:, 1]

        stochrsi_df = ta.stochrsi(df['close'], length=14, rsi_length=14, k=3, d=3)
        if stochrsi_df is not None:
            df['stochrsi'] = stochrsi_df.iloc[:, 0]

        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        if adx_df is not None:
            df['adx'] = adx_df.iloc[:, 0]

        bb_df = ta.bbands(df['close'], length=20, std=2)
        if bb_df is not None:
            df['bb_lower'] = bb_df.iloc[:, 0]
            df['bb_mid'] = bb_df.iloc[:, 1]
            df['bb_upper'] = bb_df.iloc[:, 2]

        df.dropna(inplace=True)
        return df


if __name__ == "__main__":
    # Prueba virtual aislada
    print("Modulo de Calculadoras Matematicas Compilado Correctamente.")
