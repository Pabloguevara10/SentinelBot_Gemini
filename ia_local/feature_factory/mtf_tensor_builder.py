# =============================================================================
# NOMBRE: mtf_tensor_builder.py
# UBICACION: /ia_local/1_feature_factory/
# OBJETIVO: Construir el tensor multi-temporal que sirve de entrada al encoder
#           neuronal. Reutiliza CalculadoraIndicadores (dep_herramientas) y
#           los CSVs historicos existentes en data_historica/SYMBOL/.
#
# ESTRUCTURA DEL TENSOR DE SALIDA:
#   Un diccionario { tf: np.ndarray de shape (window, n_features) }
#   Cada tf tiene su propia ventana y sus propias features (ver config.py).
#   El encoder LSTM procesa cada uno por separado.
#
# FLUJO:
#   CSV historico
#     → CalculadoraIndicadores.preparar_dataframe_mtf()
#     → MTFNormalizer.fit_transform_todos()
#     → Extraccion de ventana deslizante
#     → Dict de arrays listos para el modelo
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

# Vincular dep_herramientas
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_IA_ROOT     = os.path.dirname(_THIS_DIR)
_PROJ_ROOT   = os.path.dirname(_IA_ROOT)
_TOOLS_PATH  = os.path.join(_PROJ_ROOT, "dep_herramientas")
if _TOOLS_PATH not in sys.path:
    sys.path.insert(0, _TOOLS_PATH)

from calculadoras_indicadores import CalculadoraIndicadores
from ia_local.config import (
    TIMEFRAMES, WINDOW_SIZES, FEATURES_POR_TF, DATA_PATH, SYMBOL
)
from ia_local.feature_factory.normalizer import MTFNormalizer


class MTFTensorBuilder:
    """
    Carga, prepara y construye el tensor multi-temporal de entrada
    para el encoder neuronal.

    Uso en entrenamiento offline:
        builder = MTFTensorBuilder()
        builder.cargar_historico()
        tensor_dict, timestamp = builder.get_tensor_en(idx_15m)

    Uso en inferencia online:
        builder.actualizar_con_vela_nueva("15m", nueva_fila_df)
        tensor_dict = builder.get_tensor_actual()
    """

    def __init__(self, symbol: str = SYMBOL,
                 data_path: str = DATA_PATH,
                 normalizar: bool = True):
        self.symbol     = symbol
        self.data_path  = data_path
        self.normalizar = normalizar
        self.normalizer = MTFNormalizer() if normalizar else None

        # DataFrames preparados por TF (con indicadores + columnas _norm)
        self.dfs: Dict[str, pd.DataFrame] = {}

        # Cache de arrays numpy por TF para evitar re-conversion en cada paso
        self._arrays_cache: Dict[str, np.ndarray] = {}
        self._ts_arrays:    Dict[str, np.ndarray] = {}

    # =========================================================================
    # CARGA Y PREPARACION
    # =========================================================================
    def cargar_historico(self, tfs: Optional[list] = None) -> None:
        """
        Carga los CSVs de data_historica, calcula indicadores y normaliza.
        Construye la df_master unificada al final con merge_asof.
        """
        tfs = tfs or TIMEFRAMES
        dfs_raw = {}

        for tf in tfs:
            path = os.path.join(self.data_path, f"historico_{tf}.csv")
            if not os.path.exists(path):
                print(f"[WARN] MTFTensorBuilder: historico_{tf}.csv no encontrado.")
                continue

            df = pd.read_csv(path)
            df = CalculadoraIndicadores.normalizar_timestamp(df)
            df = CalculadoraIndicadores.preparar_dataframe_mtf(df)
            df = df.sort_values("timestamp").reset_index(drop=True)

            # Calcular features adicionales que no vienen del pipeline estandar
            df = self._agregar_features_extra(df, tf)
            dfs_raw[tf] = df
            print(f"[OK] {tf}: {len(df)} velas, {len(df.columns)} columnas")

        # Normalizar
        if self.normalizar and self.normalizer:
            self.dfs = self.normalizer.fit_transform_todos(dfs_raw, FEATURES_POR_TF)
        else:
            self.dfs = dfs_raw

        # Construir cache de arrays para acceso O(1)
        self._construir_cache()
        print(f"[OK] MTFTensorBuilder: historico cargado para {list(self.dfs.keys())}")

    def _agregar_features_extra(self, df: pd.DataFrame, tf: str) -> pd.DataFrame:
        """
        Agrega features que CalculadoraIndicadores no calcula directamente:
          - bb_dist:  distancia del precio a la banda media BB (normalizada)
          - bb_ancho: anchura de las bandas BB (volatilidad implicita)
          - atr_norm: ATR normalizado por el precio (volatilidad relativa)
        """
        df = df.copy()

        # Distancia a la banda media de Bollinger (en fraccion del precio)
        if "bb_mid" in df.columns and "close" in df.columns:
            df["bb_dist"] = (df["close"] - df["bb_mid"]) / df["bb_mid"].replace(0, np.nan)
            df["bb_dist"] = df["bb_dist"].fillna(0).clip(-0.15, 0.15)

        # Anchura de las bandas (volatilidad implicita de BB)
        if "bb_upper" in df.columns and "bb_lower" in df.columns and "bb_mid" in df.columns:
            ancho = (df["bb_upper"] - df["bb_lower"])
            df["bb_ancho"] = (ancho / df["bb_mid"].replace(0, np.nan)).fillna(0)

        # ATR normalizado por el precio de cierre
        atr = CalculadoraIndicadores.calcular_atr(df, period=14)
        df["atr_norm"] = (atr / df["close"].replace(0, np.nan)).fillna(0).clip(0, 0.10)

        return df.dropna()

    def _construir_cache(self) -> None:
        """
        Precomputa los arrays numpy de features por TF.
        Evita pandas overhead en el loop de entrenamiento.
        """
        for tf, df in self.dfs.items():
            features = FEATURES_POR_TF.get(tf, [])
            # Usar columnas normalizadas si existen, de lo contrario las crudas
            cols = [f"{c}_norm" if f"{c}_norm" in df.columns else c
                    for c in features if c in df.columns or f"{c}_norm" in df.columns]

            if not cols:
                print(f"[WARN] {tf}: ninguna feature encontrada en el DF.")
                continue

            self._arrays_cache[tf] = df[cols].values.astype(np.float32)
            # Normalizar siempre a int64 nanosegundos para que np.searchsorted
            # pueda comparar contra pd.Timestamp.value sin TypeError.
            self._ts_arrays[tf] = (
                pd.to_datetime(df["timestamp"]).values.astype("datetime64[ns]")
                .view(np.int64)
            )

    # =========================================================================
    # CONSTRUCCION DEL TENSOR
    # =========================================================================
    def get_tensor_en_idx(self, tf_referencia: str,
                           idx: int) -> Tuple[Dict[str, np.ndarray], pd.Timestamp]:
        """
        Construye el tensor MTF completo para el paso `idx` de la temporalidad
        de referencia (normalmente '15m' o '1m').

        Retorna:
            tensor_dict: { tf: np.ndarray shape (window_tf, n_features_tf) }
            timestamp:   pd.Timestamp del paso actual

        GARANTIA TEMPORAL: Solo usa datos hasta `idx` — sin lookahead bias.
        """
        if tf_referencia not in self.dfs:
            raise ValueError(f"TF de referencia '{tf_referencia}' no cargada.")

        # Convertir ts_ref a int64 nanosegundos para que sea comparable con
        # los _ts_arrays (que tambien estan en int64 ns tras _construir_cache).
        _ts_raw = self.dfs[tf_referencia]["timestamp"].iloc[idx]
        ts_ref  = pd.Timestamp(_ts_raw).value  # int64 nanosegundos desde epoch
        tensor_dict = {}

        for tf in TIMEFRAMES:
            if tf not in self._arrays_cache:
                continue

            window = WINDOW_SIZES[tf]
            ts_array = self._ts_arrays[tf]  # int64 ns

            # Encontrar el indice en este TF correspondiente al timestamp de referencia
            # searchsorted es O(log N)
            idx_tf = int(np.searchsorted(ts_array, ts_ref, side="right")) - 1

            if idx_tf < window:
                # No hay suficientes datos historicos → padding con ceros
                arr = self._arrays_cache[tf]
                n_features = arr.shape[1] if arr.ndim == 2 else 1
                tensor_dict[tf] = np.zeros((window, n_features), dtype=np.float32)
            else:
                # Ventana deslizante: [idx_tf - window : idx_tf]
                tensor_dict[tf] = self._arrays_cache[tf][idx_tf - window: idx_tf]

        return tensor_dict, pd.Timestamp(ts_ref, unit="ns")

    def get_tensor_actual(self) -> Dict[str, np.ndarray]:
        """
        Construye el tensor para la ULTIMA vela disponible de cada TF.
        Usado en inferencia en tiempo real.
        """
        tensor_dict = {}
        for tf in TIMEFRAMES:
            if tf not in self._arrays_cache:
                continue
            window = WINDOW_SIZES[tf]
            arr = self._arrays_cache[tf]
            n_features = arr.shape[1] if arr.ndim == 2 else 1
            if len(arr) < window:
                tensor_dict[tf] = np.zeros((window, n_features), dtype=np.float32)
            else:
                tensor_dict[tf] = arr[-window:]
        return tensor_dict

    def n_features_por_tf(self) -> Dict[str, int]:
        """Devuelve el numero de features por TF (para definir el encoder)."""
        return {tf: arr.shape[1] for tf, arr in self._arrays_cache.items()
                if arr.ndim == 2}

    # =========================================================================
    # ACTUALIZACION ONLINE (para inferencia en produccion)
    # =========================================================================
    def actualizar_con_df_nuevo(self, tf: str, df_nuevo: pd.DataFrame) -> None:
        """
        Reemplaza el DataFrame de una temporalidad con data fresca.
        Para uso en produccion: cada N minutos MonitorMercado trae velas nuevas
        y el builder actualiza su cache.
        """
        if df_nuevo is None or df_nuevo.empty:
            return

        df_nuevo = CalculadoraIndicadores.normalizar_timestamp(df_nuevo)
        df_nuevo = CalculadoraIndicadores.preparar_dataframe_mtf(df_nuevo)
        df_nuevo = df_nuevo.sort_values("timestamp").reset_index(drop=True)
        df_nuevo = self._agregar_features_extra(df_nuevo, tf)

        if self.normalizar and self.normalizer:
            df_dict = self.normalizer.fit_transform_todos(
                {tf: df_nuevo}, {tf: FEATURES_POR_TF.get(tf, [])}
            )
            df_nuevo = df_dict[tf]

        self.dfs[tf] = df_nuevo

        # Actualizar cache
        features = FEATURES_POR_TF.get(tf, [])
        cols = [f"{c}_norm" if f"{c}_norm" in df_nuevo.columns else c
                for c in features if c in df_nuevo.columns or f"{c}_norm" in df_nuevo.columns]
        if cols:
            self._arrays_cache[tf] = df_nuevo[cols].values.astype(np.float32)
            self._ts_arrays[tf] = (
                pd.to_datetime(df_nuevo["timestamp"]).values.astype("datetime64[ns]")
                .view(np.int64)
            )

    # =========================================================================
    # UTILIDADES
    # =========================================================================
    def shape_info(self) -> None:
        """Imprime un resumen de las dimensiones del tensor por TF."""
        print("\n=== MTFTensorBuilder — Resumen de Tensores ===")
        for tf in TIMEFRAMES:
            if tf not in self._arrays_cache:
                print(f"  {tf:4s}: NO CARGADO")
                continue
            arr = self._arrays_cache[tf]
            window = WINDOW_SIZES[tf]
            print(f"  {tf:4s}: {len(arr):6d} velas | "
                  f"window={window:3d} | features={arr.shape[1]:2d} | "
                  f"tensor_shape=({window}, {arr.shape[1]})")
        print("=" * 48)
