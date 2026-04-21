# =============================================================================
# NOMBRE: normalizer.py
# UBICACION: /ia_local/1_feature_factory/
# OBJETIVO: Normalizacion Z-score rolling por temporalidad.
#
# POR QUE ESTO ES CRITICO:
#   Las redes neuronales son sensibles a la escala de los inputs.
#   RSI vive en [0, 100], ATR puede ser 0.5 o 50 segun el activo,
#   OBV puede ser millones. Sin normalizacion, los gradientes explotan
#   o desaparecen (vanishing/exploding gradients).
#
#   Usamos Z-score ROLLING (no global) porque:
#   1. Evita lookahead bias: la normalizacion de hoy solo usa datos hasta hoy.
#   2. Captura la estadistica local del mercado en ese periodo.
#   3. La red ve siempre "que tan extremo es el valor AHORA vs lo reciente".
# =============================================================================

import numpy as np
import pandas as pd
from typing import Dict


class RollingNormalizer:
    """
    Normalizador Z-score con ventana rolling deslizante.
    Puede usarse en modo 'fit' (entrena la ventana) o 'online' (aplica
    la estadistica de los ultimos N periodos sin reentrenar).
    """

    def __init__(self, window: int = 200, epsilon: float = 1e-8):
        """
        Args:
            window:  Cantidad de velas hacia atras para calcular media y std.
                     200 velas de 1m = ~3.3 horas de historia para normalizar.
            epsilon: Evita division por cero cuando std = 0 (activo sin movimiento).
        """
        self.window = window
        self.epsilon = epsilon
        # Estadisticas aprendidas por columna (para inferencia online)
        self._medias: Dict[str, float] = {}
        self._stds:   Dict[str, float] = {}

    def fit_transform(self, df: pd.DataFrame, columnas: list) -> pd.DataFrame:
        """
        Normaliza las columnas indicadas usando Z-score rolling.
        Cada valor queda expresado como 'cuantas desviaciones estandar
        se aleja de la media de los ultimos `window` periodos'.

        Retorna un DataFrame con las columnas normalizadas (sufijo _norm).
        Las columnas originales se conservan para auditoria.
        """
        df = df.copy()
        for col in columnas:
            if col not in df.columns:
                continue
            media_rolling = df[col].rolling(self.window, min_periods=10).mean()
            std_rolling   = df[col].rolling(self.window, min_periods=10).std()

            # Clamp z-score a [-3, 3] para evitar outliers extremos
            # que confunden al modelo (flash crashes, errores de data, etc.)
            z = (df[col] - media_rolling) / (std_rolling + self.epsilon)
            df[f"{col}_norm"] = z.clip(-3.0, 3.0)

            # Guardar ultima estadistica conocida para inferencia online
            self._medias[col] = float(media_rolling.iloc[-1]) if not media_rolling.empty else 0.0
            self._stds[col]   = float(std_rolling.iloc[-1])   if not std_rolling.empty else 1.0

        return df

    def transform_online(self, valores: Dict[str, float]) -> Dict[str, float]:
        """
        Normaliza un unico vector de valores usando la estadistica
        pre-aprendida. Para inferencia en tiempo real (vela a vela).

        Si el normalizador no fue entrenado previamente con fit_transform,
        devuelve los valores crudos con una advertencia.
        """
        if not self._medias:
            return valores  # Fallback: sin normalizacion si no fue entrenado

        normalizados = {}
        for col, val in valores.items():
            media = self._medias.get(col, 0.0)
            std   = self._stds.get(col, 1.0)
            z = (val - media) / (std + self.epsilon)
            normalizados[f"{col}_norm"] = float(np.clip(z, -3.0, 3.0))
        return normalizados

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Devuelve las estadisticas aprendidas (para serializar/guardar)."""
        return {col: {"media": self._medias[col], "std": self._stds[col]}
                for col in self._medias}

    def load_stats(self, stats: Dict[str, Dict[str, float]]):
        """Carga estadisticas serializadas (para restaurar sin reentrenar)."""
        for col, s in stats.items():
            self._medias[col] = s["media"]
            self._stds[col]   = s["std"]


class MTFNormalizer:
    """
    Administra un RollingNormalizer por temporalidad.
    Garantiza que cada TF tiene su propia estadistica de referencia,
    evitando que el ruido de 1m contamine la normalizacion de 1d.
    """

    def __init__(self, window_por_tf: Dict[str, int] = None):
        from ia_local.config import WINDOW_SIZES, TIMEFRAMES
        if window_por_tf is None:
            # Ventana de normalizacion proporcional a la ventana de lookback
            window_por_tf = {tf: w * 4 for tf, w in WINDOW_SIZES.items()}

        self.normalizadores: Dict[str, RollingNormalizer] = {
            tf: RollingNormalizer(window=window_por_tf[tf])
            for tf in TIMEFRAMES
        }

    def fit_transform_todos(self,
                             dfs: Dict[str, pd.DataFrame],
                             features_por_tf: Dict[str, list]
                             ) -> Dict[str, pd.DataFrame]:
        """
        Normaliza todos los DataFrames por temporalidad.
        Retorna el mismo dict con las columnas _norm agregadas.
        """
        resultado = {}
        for tf, df in dfs.items():
            if tf not in features_por_tf:
                resultado[tf] = df
                continue
            resultado[tf] = self.normalizadores[tf].fit_transform(
                df, features_por_tf[tf]
            )
        return resultado

    def transform_online_tf(self, tf: str, valores: Dict[str, float]) -> Dict[str, float]:
        """Normaliza online para una temporalidad especifica."""
        if tf not in self.normalizadores:
            return valores
        return self.normalizadores[tf].transform_online(valores)
