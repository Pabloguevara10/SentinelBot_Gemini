# =============================================================================
# augmented_features.py — Feature Engineering Aumentado
# Agrega funding rate y features de tiempo (hora cíclica) al tensor MTF.
# =============================================================================

import os
import numpy as np
import pandas as pd
from typing import Optional


class AugmentedFeatureBuilder:
    """
    Agrega 4 features de alto valor al DataFrame MTF:

    1. funding_rate_norm:  Funding rate normalizado (z-score rolling 30d)
    2. funding_cum_8h:     Suma de últimos 3 funding events (costo 24h de hold)
    3. hour_sin:           sin(2π * hora_utc / 24) — sesión asiática vs EU vs US
    4. hour_cos:           cos(2π * hora_utc / 24) — encoding cíclico sin discontinuidad

    Estas features NO tienen look-ahead:
        - Funding rate se anuncia 8h antes de aplicarse
        - Hora es determinística desde el timestamp
    """

    FUNDING_COLS = ["funding_rate_norm", "funding_cum_8h"]
    TIME_COLS    = ["hour_sin", "hour_cos"]
    ALL_NEW_COLS = FUNDING_COLS + TIME_COLS

    def __init__(self, funding_rate_csv: Optional[str] = None):
        self._funding_df: Optional[pd.DataFrame] = None
        if funding_rate_csv and os.path.exists(funding_rate_csv):
            self.load_funding_rates(funding_rate_csv)

    # ------------------------------------------------------------------
    def load_funding_rates(self, path: str) -> "AugmentedFeatureBuilder":
        """
        Carga funding rates desde CSV con columnas [timestamp, funding_rate].
        timestamp: epoch ms o datetime string.
        """
        try:
            df = pd.read_csv(path)
            # Normalizar columnas
            df.columns = [c.lower().strip() for c in df.columns]
            ts_col = next((c for c in df.columns if "time" in c or "ts" in c), df.columns[0])
            fr_col = next((c for c in df.columns if "fund" in c or "rate" in c), df.columns[1])

            df = df[[ts_col, fr_col]].copy()
            df.columns = ["timestamp", "funding_rate"]
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
            df = df.dropna().sort_values("timestamp").set_index("timestamp")

            # Normalizar: z-score rolling 30 días (90 períodos de 8h)
            df["funding_rate_norm"] = (
                (df["funding_rate"] - df["funding_rate"].rolling(90, min_periods=3).mean()) /
                (df["funding_rate"].rolling(90, min_periods=3).std() + 1e-8)
            ).clip(-3, 3)

            # Funding acumulado: suma de últimos 3 eventos (24h de costo)
            df["funding_cum_8h"] = df["funding_rate_norm"].rolling(3, min_periods=1).sum()

            self._funding_df = df
        except Exception as e:
            print(f"[AugmentedFeatures] No se pudo cargar funding rates: {e}")
            self._funding_df = None

        return self

    def compute_funding_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrega funding_rate_norm y funding_cum_8h al DataFrame.
        Si no hay datos de funding, rellena con 0.0 (neutral).
        """
        df = df.copy()

        if self._funding_df is None:
            df["funding_rate_norm"] = 0.0
            df["funding_cum_8h"]    = 0.0
            return df

        # Asegurar que el índice del df es datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            if "timestamp" in df.columns:
                df = df.set_index(pd.to_datetime(df["timestamp"]))
            else:
                df["funding_rate_norm"] = 0.0
                df["funding_cum_8h"]    = 0.0
                return df

        # merge_asof: asigna el último funding conocido a cada barra (no look-ahead)
        df_reset   = df.reset_index().rename(columns={"index": "timestamp"})
        fund_reset = self._funding_df[["funding_rate_norm", "funding_cum_8h"]].reset_index()

        merged = pd.merge_asof(
            df_reset.sort_values("timestamp"),
            fund_reset.sort_values("timestamp"),
            on="timestamp",
            direction="backward"  # Solo datos PASADOS (sin look-ahead)
        )

        df["funding_rate_norm"] = merged["funding_rate_norm"].fillna(0.0).values
        df["funding_cum_8h"]    = merged["funding_cum_8h"].fillna(0.0).values

        return df

    def compute_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrega hour_sin y hour_cos al DataFrame.
        Funciona con índice DatetimeIndex o columna 'timestamp'.
        """
        df = df.copy()

        if isinstance(df.index, pd.DatetimeIndex):
            hours = df.index.hour.astype(float)
        elif "timestamp" in df.columns:
            hours = pd.to_datetime(df["timestamp"], errors="coerce").dt.hour.astype(float)
        else:
            # Fallback: hora 0 (neutral para backtests sin timestamp)
            hours = pd.Series(np.zeros(len(df)))

        angle         = 2 * np.pi * hours / 24.0
        df["hour_sin"] = np.sin(angle)
        df["hour_cos"] = np.cos(angle)
        return df

    def build(self, df: pd.DataFrame, tf: str = "") -> pd.DataFrame:
        """
        Pipeline completo: agrega todas las features aumentadas.
        Compatible con MTFTensorBuilder._agregar_features_extra().
        """
        df = self.compute_time_features(df)
        df = self.compute_funding_features(df)
        return df

    @staticmethod
    def get_new_feature_names() -> list:
        return AugmentedFeatureBuilder.ALL_NEW_COLS
