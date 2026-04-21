# =============================================================================
# NOMBRE: ppo_agent.py
# UBICACION: /ia_local/models/
# OBJETIVO: Politica personalizada PPO que usa el TemporalEncoder como
#           extractor de features, compatible con Stable-Baselines3.
#
# INTEGRACION CON SB3:
#   SB3 permite definir una 'CustomPolicy' que reemplaza su MLP por
#   nuestra arquitectura BiLSTM + Attention. El algoritmo PPO sigue siendo
#   el de SB3 (auditado y probado), solo cambia el extractor de features.
#
# ARQUITECTURA:
#   Observation (518)
#     -> MarketState (512) split del vector de observacion
#     -> TemporalEncoder.forward()  <-- nuestra IA
#     -> ActorCriticHead
#        - Actor:  FC(256) -> FC(128) -> Softmax(10 acciones)
#        - Critic: FC(256) -> FC(128) -> Escalar (valor del estado)
# =============================================================================

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Type, Union

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3 import PPO
import gymnasium as gym

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ia_local.config import (
    MARKET_STATE_DIM, MARKET_RAW_DIM, OBS_SPACE_DIM,
    PORTFOLIO_STATE_DIM, TOTAL_STATE_DIM,
    N_ACCIONES, ACTOR_LAYERS, CRITIC_LAYERS, AGENT_DROPOUT,
    LEARNING_RATE, GAMMA, GAE_LAMBDA, CLIP_RANGE,
    N_EPOCHS, BATCH_SIZE, MINI_BATCH_SIZE, ENTROPY_COEF, VF_COEF,
    TIMEFRAMES, WINDOW_SIZES, FEATURES_POR_TF,
)
from ia_local.models.temporal_encoder import TemporalEncoder


class MarketFeatureExtractor(BaseFeaturesExtractor):
    """
    Extractor de features personalizado para SB3.

    Recibe el vector de observacion flat (518,) del TradingEnv,
    lo separa en [market_raw (512) | portfolio (6)], reconstruye el
    tensor MTF y lo pasa por el TemporalEncoder.

    NOTA IMPORTANTE - Reconstruccion del tensor:
      El TradingEnv pasa el estado como un vector flat por compatibilidad
      con la API de Gymnasium. Aqui lo reconstruimos en el formato que
      el TemporalEncoder espera: { tf -> Tensor (batch, window, n_features) }
    """

    def __init__(self, observation_space: gym.spaces.Box,
                 n_features_por_tf: Dict[str, int] = None):
        # features_dim = salida del encoder = MARKET_STATE_DIM + PORTFOLIO_STATE_DIM (518)
        # El observation_space que SB3 pasa aqui tiene shape (OBS_SPACE_DIM,) = (962,)
        # porque el env entrega el tensor raw de mercado (956 dims) + portfolio (6 dims).
        super().__init__(observation_space, features_dim=TOTAL_STATE_DIM)

        if n_features_por_tf is None:
            n_features_por_tf = {tf: len(feats) for tf, feats in FEATURES_POR_TF.items()}

        self.n_features_por_tf = n_features_por_tf
        self.encoder = TemporalEncoder(n_features_por_tf=n_features_por_tf)

        # Precomputar offsets para reconstruir el tensor desde el vector flat
        self._compute_offsets()

    def _compute_offsets(self):
        """Calcula donde empieza cada TF en el vector flat de mercado."""
        self.tf_slices = {}
        offset = 0
        for tf in TIMEFRAMES:
            if tf not in self.n_features_por_tf:
                continue
            window   = WINDOW_SIZES[tf]
            n_feat   = self.n_features_por_tf[tf]
            size     = window * n_feat
            self.tf_slices[tf] = (offset, offset + size, window, n_feat)
            offset += size
        self._market_raw_size = offset  # Total de bytes del estado de mercado

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Args:
            observations: Tensor (batch, OBS_SPACE_DIM)  = (batch, 962)
                          Layout: [market_raw_flat (956) | portfolio (6)]
        Returns:
            features: Tensor (batch, TOTAL_STATE_DIM)    = (batch, 518)
                      Layout: [market_encoded (512) | portfolio (6)]
        """
        # Separar estado de mercado raw y portafolio.
        # self._market_raw_size = 956 (calculado en _compute_offsets a partir de
        # WINDOW_SIZES × n_features_por_tf por cada TF, en el orden de TIMEFRAMES).
        market_flat = observations[:, :self._market_raw_size]    # (batch, 956)
        portfolio   = observations[:, self._market_raw_size:]    # (batch, 6)

        # Reconstruir el tensor MTF { tf -> (batch, window, n_features) }
        tensor_dict = {}
        for tf, (start, end, window, n_feat) in self.tf_slices.items():
            chunk = market_flat[:, start:end]                      # (batch, window*n_feat)
            if chunk.shape[1] > 0:
                tensor_dict[tf] = chunk.view(-1, window, n_feat)  # (batch, window, n_feat)

        # Pasar por el TemporalEncoder
        if tensor_dict:
            market_encoded = self.encoder(tensor_dict)             # (batch, MARKET_STATE_DIM)
        else:
            market_encoded = torch.zeros(
                observations.shape[0], MARKET_STATE_DIM,
                device=observations.device
            )

        # Concatenar con estado del portafolio
        return torch.cat([market_encoded, portfolio], dim=-1)      # (batch, 518)


class ActorCriticHead(nn.Module):
    """
    Cabeza Actor-Critic sobre el vector de features.
    Actor: decide que accion tomar.
    Critic: evalua cuanto vale el estado actual.
    """

    def __init__(self, input_dim: int,
                 actor_layers: List[int] = None,
                 critic_layers: List[int] = None,
                 dropout: float = AGENT_DROPOUT):
        super().__init__()

        if actor_layers is None:
            actor_layers = ACTOR_LAYERS
        if critic_layers is None:
            critic_layers = CRITIC_LAYERS

        # Red del Actor (policy)
        actor_modules = []
        prev = input_dim
        for h in actor_layers:
            actor_modules += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.actor_net  = nn.Sequential(*actor_modules)
        self.latent_dim_pi = prev  # SB3 necesita este atributo

        # Red del Critic (value function)
        critic_modules = []
        prev = input_dim
        for h in critic_layers:
            critic_modules += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.critic_net = nn.Sequential(*critic_modules)
        self.latent_dim_vf = prev  # SB3 necesita este atributo

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor_net(features), self.critic_net(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.actor_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.critic_net(features)


class TradingActorCriticPolicy(ActorCriticPolicy):
    """
    Politica Actor-Critic personalizada para SB3.
    Reemplaza el MLP por defecto con TemporalEncoder + ActorCriticHead.
    """

    def __init__(self, *args,
                 n_features_por_tf: Dict[str, int] = None, **kwargs):
        self._n_features_por_tf = n_features_por_tf or {
            tf: len(feats) for tf, feats in FEATURES_POR_TF.items()
        }
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        """Sustituye el MLP extractor de SB3 por nuestro Actor-Critic personalizado."""
        features_dim = MARKET_STATE_DIM + PORTFOLIO_STATE_DIM  # 518
        self.mlp_extractor = ActorCriticHead(
            input_dim     = features_dim,
            actor_layers  = ACTOR_LAYERS,
            critic_layers = CRITIC_LAYERS,
        )

    def _build(self, lr_schedule):
        """Sobreescribe para inyectar nuestro extractor de features."""
        super()._build(lr_schedule)


def crear_agente_ppo(env, n_features_por_tf: Dict[str, int] = None,
                     verbose: int = 1) -> PPO:
    """
    Factory que crea el agente PPO con nuestra politica personalizada.
    Lista para ser usada por el offline_trainer y el online_trainer.

    Args:
        env:               El TradingEnv (o un VecEnv envolviendo varios).
        n_features_por_tf: Mapa { tf: n_features } para el encoder.
        verbose:           Nivel de logging de SB3 (0=silencio, 1=info, 2=debug).

    Returns:
        PPO: Agente listo para .learn() y .predict().
    """
    if n_features_por_tf is None:
        n_features_por_tf = {tf: len(feats) for tf, feats in FEATURES_POR_TF.items()}

    # Configuracion de la politica: inyectar nuestro extractor de features
    policy_kwargs = {
        "features_extractor_class": MarketFeatureExtractor,
        "features_extractor_kwargs": {"n_features_por_tf": n_features_por_tf},
        "net_arch": [],   # El ActorCriticHead maneja la arquitectura
    }

    agente = PPO(
        policy          = "MlpPolicy",
        env             = env,
        learning_rate   = LEARNING_RATE,
        n_steps         = BATCH_SIZE,
        batch_size      = MINI_BATCH_SIZE,
        n_epochs        = N_EPOCHS,
        gamma           = GAMMA,
        gae_lambda      = GAE_LAMBDA,
        clip_range      = CLIP_RANGE,
        ent_coef        = ENTROPY_COEF,
        vf_coef         = VF_COEF,
        policy_kwargs   = policy_kwargs,
        verbose         = verbose,
        device          = "cuda" if torch.cuda.is_available() else "cpu",
    )

    device = "GPU" if torch.cuda.is_available() else "CPU"
    params  = sum(p.numel() for p in agente.policy.parameters())
    print(f"[PPO] Agente creado | Device: {device} | Parametros: {params:,}")
    return agente
