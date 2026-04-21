# =============================================================================
# volatility_regime.py — Detector de Régimen de Volatilidad
# Clasifica el mercado en 3 estados via ATR percentile rank.
# SIN dependencias de red neuronal — determinístico y reproducible.
# =============================================================================

import numpy as np
import pandas as pd
from typing import Optional
from ecosistema_v2.config_v2 import (
    VOL_REGIME_LOOKBACK, VOL_REGIME_LOW_PCT, VOL_REGIME_HIGH_PCT,
    VOL_ATR_PERIOD, REGIME_SIZE_MULTIPLIERS,
)


class VolatilityRegime:
    """
    3-state volatility regime detector using rolling ATR percentile rank.

    States:
        REGIME_LOW    (0): ATR percentile < 30% — mercado tranquilo, señales limpias
        REGIME_MEDIUM (1): ATR percentile 30–70% — condiciones normales
        REGIME_HIGH   (2): ATR percentile > 70% — alta volatilidad, reducir tamaño

    Usage:
        vr = VolatilityRegime()
        vr.fit(df_15m)
        regime_series = vr.classify_series(df_15m)
        current_regime = vr.classify_last(df_15m)
        multiplier = vr.size_multiplier(current_regime)
    """

    REGIME_LOW    = 0
    REGIME_MEDIUM = 1
    REGIME_HIGH   = 2

    REGIME_NAMES  = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}

    def __init__(self,
                 lookback:   int   = VOL_REGIME_LOOKBACK,
                 low_pct:    float = VOL_REGIME_LOW_PCT,
                 high_pct:   float = VOL_REGIME_HIGH_PCT,
                 atr_period: int   = VOL_ATR_PERIOD):
        self.lookback   = lookback
        self.low_pct    = low_pct
        self.high_pct   = high_pct
        self.atr_period = atr_period
        self._atr_cache: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    def _compute_atr(self, df: pd.DataFrame) -> pd.Series:
        """True Range → ATR(period) usando EMA."""
        high = df["high"]
        low  = df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.ewm(span=self.atr_period, adjust=False).mean()
        return atr

    def fit(self, df: pd.DataFrame) -> "VolatilityRegime":
        """Pre-computa el ATR sobre el histórico completo para acelerar classify_series."""
        self._atr_cache = self._compute_atr(df)
        return self

    def _atr_pct_rank(self, atr_series: pd.Series) -> pd.Series:
        """Percentil rank rolling: posición del ATR actual dentro del histórico lookback."""
        def _rank_scalar(window):
            if len(window) < 2:
                return 0.5
            return float(np.sum(window[:-1] <= window[-1])) / (len(window) - 1)

        return atr_series.rolling(window=self.lookback, min_periods=10).apply(
            _rank_scalar, raw=True
        )

    def classify_series(self, df: pd.DataFrame) -> pd.Series:
        """
        Clasifica cada barra del DataFrame.
        Returns: pd.Series de ints (0/1/2), mismo índice que df.
        """
        atr = self._atr_cache if self._atr_cache is not None else self._compute_atr(df)
        pct_rank = self._atr_pct_rank(atr)

        regimes = pd.Series(self.REGIME_MEDIUM, index=df.index, dtype=int)
        regimes[pct_rank < self.low_pct]  = self.REGIME_LOW
        regimes[pct_rank > self.high_pct] = self.REGIME_HIGH
        return regimes

    def classify_last(self, df: pd.DataFrame) -> int:
        """Clasifica solo la última barra. Útil para inferencia en vivo."""
        series = self.classify_series(df)
        return int(series.iloc[-1])

    def classify_scalar(self, atr_current: float, atr_history: np.ndarray) -> int:
        """
        Clasifica un único valor de ATR dado su historial.
        Para uso en entornos de entrenamiento donde ya se tiene el historial.
        """
        if len(atr_history) < 2:
            return self.REGIME_MEDIUM
        rank = float(np.sum(atr_history <= atr_current)) / len(atr_history)
        if rank < self.low_pct:
            return self.REGIME_LOW
        if rank > self.high_pct:
            return self.REGIME_HIGH
        return self.REGIME_MEDIUM

    def size_multiplier(self, regime: int) -> float:
        """Multiplicador de tamaño de posición según el régimen."""
        return REGIME_SIZE_MULTIPLIERS.get(regime, 1.0)

    def regime_name(self, regime: int) -> str:
        return self.REGIME_NAMES.get(regime, "UNKNOWN")

    def summary(self, regime_series: pd.Series) -> dict:
        """Estadísticas de distribución de regímenes en una serie histórica."""
        total = len(regime_series)
        if total == 0:
            return {}
        counts = regime_series.value_counts().to_dict()
        return {
            self.regime_name(r): round(counts.get(r, 0) / total * 100, 1)
            for r in [self.REGIME_LOW, self.REGIME_MEDIUM, self.REGIME_HIGH]
        }
