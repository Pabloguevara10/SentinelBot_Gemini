# =============================================================================
# NOMBRE: temporal_encoder.py
# UBICACION: /ia_local/models/
# OBJETIVO: Encoder multi-temporal que convierte el tensor de mercado
#           [6TF x features x window] en un vector de estado compacto [512].
#
# ARQUITECTURA:
#   1. Un BiLSTM independiente por temporalidad → embedding por TF
#   2. Cross-Temporal Attention → pondera que TF importa mas en este instante
#   3. Proyeccion final → vector de estado [MARKET_STATE_DIM]
#
# POR QUE BILSTM:
#   Bidireccional = la red lee la ventana hacia adelante Y hacia atras.
#   Esto captura tanto la inercia (tendencia pasada) como la estructura
#   (donde estuvo el precio dentro de la ventana).
#
# POR QUE ATENCION CRUZADA:
#   En un mercado en tendencia fuerte, el 4H importa mas que el 1m.
#   En una ruptura intradiaria, el 15m y 1m importan mas que el 1d.
#   La atencion aprende a ponderar dinamicamente segun el contexto.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ia_local.config import (
    TIMEFRAMES, WINDOW_SIZES, FEATURES_POR_TF,
    LSTM_HIDDEN_PER_TF, LSTM_LAYERS, ATTENTION_HEADS,
    ENCODER_DROPOUT, MARKET_STATE_DIM
)


class TemporalEncoderTF(nn.Module):
    """
    BiLSTM encoder para una sola temporalidad.
    Comprime (window, n_features) -> embedding [hidden*2].
    """

    def __init__(self, n_features: int, hidden_size: int, n_layers: int = 2,
                 dropout: float = 0.15):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size  = n_features,
            hidden_size = hidden_size,
            num_layers  = n_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if n_layers > 1 else 0.0,
        )
        # Proyeccion del output bidireccional [hidden*2] -> [hidden]
        self.proj = nn.Linear(hidden_size * 2, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor (batch, window, n_features)
        Returns:
            embedding: Tensor (batch, hidden_size)
        """
        lstm_out, _ = self.lstm(x)           # (batch, window, hidden*2)
        # Usar el ultimo estado hidden (representa el resumen de la secuencia)
        last = lstm_out[:, -1, :]            # (batch, hidden*2)
        proj = self.proj(last)               # (batch, hidden)
        return self.norm(proj)               # Normalizar para estabilidad


class CrossTemporalAttention(nn.Module):
    """
    Mecanismo de atencion multi-cabeza entre temporalidades.

    La atencion usa los embeddings de cada TF como keys/values,
    y el embedding del TF principal (1m o 15m) como query.
    Esto permite que la red aprenda: 'dada la situacion actual en 15m,
    que informacion de los otros TF es mas relevante?'
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.15):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim   = embed_dim,
            num_heads   = num_heads,
            dropout     = dropout,
            batch_first = True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, embeddings: torch.Tensor,
                devolver_pesos: bool = False):
        """
        Args:
            embeddings:      Tensor (batch, n_tfs, embed_dim)
            devolver_pesos:  Si True, retorna tambien los pesos de atencion
        Returns:
            context:         Tensor (batch, embed_dim)
            attn_weights:    Tensor (batch, n_tfs, n_tfs) — solo si devolver_pesos=True
        """
        # Self-attention con pesos: necesarios para calcular la incertidumbre
        attn_out, attn_weights = self.attention(
            embeddings, embeddings, embeddings,
            need_weights=True, average_attn_weights=True,
        )
        attn_out = self.dropout(attn_out)
        attn_out = self.norm(attn_out + embeddings)  # Residual connection

        # Agregar: media ponderada sobre todos los TF
        context = attn_out.mean(dim=1)               # (batch, embed_dim)

        if devolver_pesos:
            return context, attn_weights
        return context


class TemporalEncoder(nn.Module):
    """
    Encoder multi-temporal completo.

    Input:  Dict { tf -> Tensor (batch, window_tf, n_features_tf) }
    Output: Tensor (batch, MARKET_STATE_DIM)

    Este modulo es el 'cerebro perceptivo' del sistema: transforma la
    representacion raw del mercado en un vector denso que el agente PPO
    puede interpretar para tomar decisiones.
    """

    def __init__(self, n_features_por_tf: Dict[str, int] = None):
        super().__init__()

        # Si no se especifica, inferir del config
        if n_features_por_tf is None:
            n_features_por_tf = {tf: len(feats)
                                  for tf, feats in FEATURES_POR_TF.items()}

        self.tfs = [tf for tf in TIMEFRAMES if tf in n_features_por_tf]

        # Un encoder LSTM independiente por temporalidad
        self.encoders = nn.ModuleDict()
        total_embed_dim = 0
        self.embed_dims = {}

        for tf in self.tfs:
            n_feat  = n_features_por_tf[tf]
            hidden  = LSTM_HIDDEN_PER_TF.get(tf, 64)
            encoder = TemporalEncoderTF(
                n_features = n_feat,
                hidden_size = hidden,
                n_layers    = LSTM_LAYERS,
                dropout     = ENCODER_DROPOUT,
            )
            self.encoders[tf] = encoder
            self.embed_dims[tf] = hidden
            total_embed_dim += hidden

        # Proyeccion a dimension uniforme para la atencion
        # Todos los embeddings TF deben tener la misma dim para MultiheadAttention
        self.attention_dim = 128  # Dim comun para atencion cruzada
        self.tf_projections = nn.ModuleDict({
            tf: nn.Linear(self.embed_dims[tf], self.attention_dim)
            for tf in self.tfs
        })

        # Atencion cruzada entre temporalidades
        self.cross_attention = CrossTemporalAttention(
            embed_dim  = self.attention_dim,
            num_heads  = min(ATTENTION_HEADS, self.attention_dim // 16),
            dropout    = ENCODER_DROPOUT,
        )

        # Proyeccion final al vector de estado del mercado
        # Combina: atencion cruzada + concatenacion directa de embeddings
        self.final_proj = nn.Sequential(
            nn.Linear(self.attention_dim + total_embed_dim, MARKET_STATE_DIM),
            nn.ReLU(),
            nn.Dropout(ENCODER_DROPOUT),
            nn.LayerNorm(MARKET_STATE_DIM),
        )

    def forward(self, tensor_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            tensor_dict: { tf: Tensor (batch, window, n_features) }
        Returns:
            estado_mercado: Tensor (batch, MARKET_STATE_DIM)
        """
        embeddings_raw = {}
        embeddings_proj = []

        for tf in self.tfs:
            if tf not in tensor_dict:
                # TF ausente: usar embedding cero
                batch = next(iter(tensor_dict.values())).shape[0]
                device = next(self.parameters()).device
                emb = torch.zeros(batch, self.embed_dims[tf], device=device)
            else:
                emb = self.encoders[tf](tensor_dict[tf])  # (batch, hidden_tf)

            embeddings_raw[tf] = emb
            # Proyectar a dimension comun para atencion
            proj = self.tf_projections[tf](emb)           # (batch, attention_dim)
            embeddings_proj.append(proj)

        # Stack para atencion: (batch, n_tfs, attention_dim)
        stacked = torch.stack(embeddings_proj, dim=1)

        # Atencion cruzada: (batch, attention_dim)
        context = self.cross_attention(stacked)

        # Concatenar contexto de atencion + todos los embeddings crudos
        all_raw = torch.cat(list(embeddings_raw.values()), dim=-1)  # (batch, total_embed)
        combined = torch.cat([context, all_raw], dim=-1)             # (batch, attn+total)

        # Proyeccion final
        return self.final_proj(combined)                              # (batch, 512)

    def forward_con_incertidumbre(
        self, tensor_dict: Dict[str, torch.Tensor]
    ) -> tuple:
        """
        Igual que forward() pero retorna ademas el indice de incertidumbre [0,1].

        El indice de incertidumbre se calcula como la desviacion estandar
        de los embeddings proyectados entre temporalidades, normalizada.
        Interpretacion:
          - Alta std entre TF-embeddings = TFs en estados muy distintos = ALTA incertidumbre
          - Baja std entre TF-embeddings = TFs alineados = BAJA incertidumbre

        Returns:
            estado_mercado:   Tensor (batch, MARKET_STATE_DIM)
            incertidumbre:    Tensor (batch,)  en [0, 1]
        """
        embeddings_raw = {}
        embeddings_proj = []

        for tf in self.tfs:
            if tf not in tensor_dict:
                batch  = next(iter(tensor_dict.values())).shape[0]
                device = next(self.parameters()).device
                emb    = torch.zeros(batch, self.embed_dims[tf], device=device)
            else:
                emb = self.encoders[tf](tensor_dict[tf])

            embeddings_raw[tf] = emb
            proj = self.tf_projections[tf](emb)
            embeddings_proj.append(proj)

        stacked = torch.stack(embeddings_proj, dim=1)  # (batch, n_tfs, attention_dim)

        # INDICE DE INCERTIDUMBRE: std de los embeddings entre TFs
        # std alta → TFs en estados muy distintos → mercado incierto
        std_entre_tf = stacked.std(dim=1)              # (batch, attention_dim)
        incertidumbre = std_entre_tf.mean(dim=-1)      # (batch,)
        # Normalizar a [0, 1] con percentil empirico (std ≈ 0.5 = alta)
        incertidumbre = torch.sigmoid(incertidumbre * 4 - 2)  # mapear a [0,1]

        context, attn_weights = self.cross_attention(stacked, devolver_pesos=True)

        # Entropia de los pesos de atencion como segunda medida de incertidumbre
        # (alta entropia = atencion dispersa entre TFs = sin TF dominante = incertidumbre)
        eps  = 1e-8
        w    = attn_weights.mean(dim=1)                # (batch, n_tfs)
        ent  = -(w * (w + eps).log()).sum(dim=-1)      # (batch,) — entropia de Shannon
        ent_norm = ent / float(len(self.tfs))          # normalizar a [0, 1]

        # Combinar ambas medidas (promedio ponderado)
        incertidumbre_final = 0.6 * incertidumbre + 0.4 * ent_norm

        all_raw  = torch.cat(list(embeddings_raw.values()), dim=-1)
        combined = torch.cat([context, all_raw], dim=-1)
        estado   = self.final_proj(combined)

        return estado, torch.clamp(incertidumbre_final, 0.0, 1.0)

    def get_output_dim(self) -> int:
        return MARKET_STATE_DIM
