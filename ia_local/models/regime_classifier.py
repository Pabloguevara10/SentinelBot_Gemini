# =============================================================================
# NOMBRE: regime_classifier.py
# UBICACION: /ia_local/models/
# OBJETIVO: Clasificador de regimen de mercado. Detecta en que tipo de
#           mercado esta operando el bot y activa el agente especializado.
#
# CLASES (6 regimenes):
#   0: TENDENCIA_ALCISTA_FUERTE
#   1: TENDENCIA_BAJISTA_FUERTE
#   2: RANGO_COMPRIMIDO
#   3: RANGO_VOLATIL
#   4: RUPTURA_ALCISTA
#   5: RUPTURA_BAJISTA
#
# ETIQUETADO AUTOMATICO:
#   Las etiquetas se generan con reglas deterministicas sobre los indicadores
#   existentes (ADX, BB_ancho, slope de precio, volumen relativo).
#   Esto permite entrenar el clasificador SIN etiquetas manuales.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ia_local.config import (
    N_REGIMENES, REGIMEN_NOMBRES, CONFIANZA_MINIMA_REGIMEN, MARKET_STATE_DIM
)


class RegimenClassifier(nn.Module):
    """
    Red neuronal clasificadora de regimen de mercado.
    Input:  Vector de estado del mercado (MARKET_STATE_DIM = 512)
    Output: Probabilidades sobre N_REGIMENES clases
    """

    def __init__(self, input_dim: int = MARKET_STATE_DIM,
                 hidden_layers: list = None,
                 dropout: float = 0.25):
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [256, 128, 64]

        # LayerNorm en lugar de BatchNorm1d: normaliza por fila (muestra),
        # no por columna (feature). No divide por sigma=0 cuando el batch
        # tiene filas con valores identicos (ej: features padeadas con ceros).
        capas = []
        prev = input_dim
        for h in hidden_layers:
            capas += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h

        capas.append(nn.Linear(prev, N_REGIMENES))
        self.red = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor (batch, MARKET_STATE_DIM)
        Returns:
            logits: Tensor (batch, N_REGIMENES)
        """
        return self.red(x)

    def predecir(self, x: torch.Tensor) -> Tuple[int, float, str]:
        """
        Prediccion con confianza. Para inferencia online (un solo paso).

        Returns:
            regimen_idx:  int indice del regimen predicho
            confianza:    float en [0,1]
            nombre:       str nombre del regimen
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 1:
                x = x.unsqueeze(0)
            logits = self.forward(x)
            probs  = F.softmax(logits, dim=-1)
            idx    = int(probs.argmax(dim=-1).item())
            conf   = float(probs[0, idx].item())
        return idx, conf, REGIMEN_NOMBRES[idx]


class EtiquetadorRegimen:
    """
    Etiquetador automatico de regimenes sobre datos historicos.
    Usa reglas deterministicas para generar las etiquetas de entrenamiento
    del RegimenClassifier sin necesidad de anotacion manual.

    Las reglas reflejan definiciones tecnicas consensuadas de los regimenes.
    """

    @staticmethod
    def etiquetar(df_1h: pd.DataFrame) -> pd.Series:
        """
        Genera una Serie de etiquetas [0-5] para cada vela del DataFrame 1H.

        Requiere las columnas: adx, bb_upper, bb_lower, bb_mid, close,
                               macd_hist, volume (o bb_ancho calculado).

        Returns:
            pd.Series de int64 con el regimen de cada vela.
        """
        n = len(df_1h)
        labels = np.full(n, 2, dtype=np.int64)  # Default: RANGO_COMPRIMIDO

        # Calcular metricas de apoyo si no existen
        df = df_1h.copy()

        # Anchura de bandas de Bollinger como proxy de volatilidad
        if "bb_ancho" not in df.columns and "bb_upper" in df.columns:
            df["bb_ancho"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)

        # Slope del precio (tendencia de corto plazo)
        if "close" in df.columns:
            df["price_slope"] = df["close"].pct_change(5).rolling(3).mean()

        # Volumen relativo (ruptura requiere volumen alto)
        if "volume" in df.columns:
            vol_ma = df["volume"].rolling(20).mean()
            df["vol_relativo"] = df["volume"] / vol_ma.replace(0, np.nan)
        else:
            df["vol_relativo"] = 1.0

        # Percentiles de BB_ancho para definir rango comprimido/volatil
        p30 = df["bb_ancho"].quantile(0.30) if "bb_ancho" in df.columns else 0.02
        p70 = df["bb_ancho"].quantile(0.70) if "bb_ancho" in df.columns else 0.04

        for i in range(20, n):
            row = df.iloc[i]

            adx        = row.get("adx",        15.0) or 15.0
            bb_ancho   = row.get("bb_ancho",   0.03) or 0.03
            slope      = row.get("price_slope", 0.0) or 0.0
            vol_rel    = row.get("vol_relativo", 1.0) or 1.0
            macd_hist  = row.get("macd_hist",   0.0) or 0.0

            # --- Rupturas (prioridad maxima si hay volumen alto) ---
            if vol_rel > 2.0 and bb_ancho > p70:
                if slope > 0.01 and macd_hist > 0:
                    labels[i] = 4  # RUPTURA_ALCISTA
                    continue
                elif slope < -0.01 and macd_hist < 0:
                    labels[i] = 5  # RUPTURA_BAJISTA
                    continue

            # --- Tendencias fuertes ---
            if adx > 28:
                if slope > 0.005:
                    labels[i] = 0  # TENDENCIA_ALCISTA_FUERTE
                elif slope < -0.005:
                    labels[i] = 1  # TENDENCIA_BAJISTA_FUERTE
                else:
                    labels[i] = 3  # ADX alto pero sin direccion clara = RANGO_VOLATIL
                continue

            # --- Rangos ---
            if bb_ancho > p70:
                labels[i] = 3   # RANGO_VOLATIL
            elif bb_ancho < p30:
                labels[i] = 2   # RANGO_COMPRIMIDO
            else:
                labels[i] = 2   # Default moderado

        return pd.Series(labels, index=df_1h.index, name="regimen")

    @staticmethod
    def distribucion(labels: pd.Series) -> Dict[str, float]:
        """Devuelve la distribucion de regimenes como porcentajes."""
        total = len(labels)
        dist = {}
        for idx, nombre in enumerate(REGIMEN_NOMBRES):
            count = int((labels == idx).sum())
            dist[nombre] = round(count / total * 100, 1)
        return dist


class MetaControlador:
    """
    Selecciona el agente especializado segun el regimen detectado.
    Si la confianza del clasificador es baja, usa el agente universal.

    Uso:
        meta = MetaControlador(clasificador, agente_universal,
                               agente_tendencia, agente_rango, agente_ruptura)
        accion = meta.predecir(estado_mercado)
    """

    def __init__(self, clasificador: RegimenClassifier,
                 agente_universal,
                 agentes_por_regimen: Dict[int, object] = None):
        self.clasificador = clasificador
        self.agente_universal = agente_universal
        self.agentes = agentes_por_regimen or {}

    def predecir(self, estado_mercado: torch.Tensor,
                 obs_completa: np.ndarray) -> Tuple[int, dict]:
        """
        Selecciona el agente adecuado y devuelve la accion.

        Returns:
            accion: int accion del agente seleccionado
            info:   dict con regimen, confianza y agente usado
        """
        regimen_idx, confianza, nombre = self.clasificador.predecir(estado_mercado)

        # Mapeo de regimenes a grupos de agentes
        # Regimenes 0,1 -> agente de tendencia (key=0)
        # Regimenes 2,3 -> agente de rango (key=2)
        # Regimenes 4,5 -> agente de ruptura (key=4)
        grupo = {0: 0, 1: 0, 2: 2, 3: 2, 4: 4, 5: 4}.get(regimen_idx, -1)
        agente_key = grupo if grupo in self.agentes else -1

        if confianza >= CONFIANZA_MINIMA_REGIMEN and agente_key != -1:
            agente = self.agentes[agente_key]
            agente_nombre = f"ESPECIALIZADO[{nombre}]"
        else:
            agente = self.agente_universal
            agente_nombre = "UNIVERSAL"

        accion, _ = agente.predict(obs_completa, deterministic=False)

        return int(accion), {
            "regimen": nombre,
            "confianza": round(confianza, 3),
            "agente": agente_nombre,
        }
