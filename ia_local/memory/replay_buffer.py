# =============================================================================
# NOMBRE: replay_buffer.py
# UBICACION: /ia_local/memory/
# OBJETIVO: Prioritized Experience Replay (PER) buffer para aprendizaje online.
#
# POR QUE PER:
#   En trading, los eventos raros (SL, rupturas, crisis) son los mas informativos
#   pero los menos frecuentes. Un buffer uniforme los veria pocas veces.
#   PER prioriza experiencias con mayor error de prediccion (TD-error alto),
#   asegurando que el agente aprende mas de las situaciones inesperadas.
#
# IMPLEMENTACION:
#   - SumTree: estructura de arbol binario para sampling O(log N)
#   - Prioridades: |TD-error| + epsilon (evitar prioridad cero)
#   - Importance Sampling: corrige el sesgo introducido por el sampling no uniforme
#   - Circular buffer: cuando llena, sobreescribe las experiencias mas antiguas
#
# USO:
#   buffer = PrioritizedReplayBuffer(capacity=100_000)
#   buffer.agregar(obs, accion, reward, next_obs, done)
#   batch, indices, pesos = buffer.muestrear(batch_size=64, beta=0.4)
#   buffer.actualizar_prioridades(indices, td_errors)
# =============================================================================

import numpy as np
from typing import Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ia_local.config import (
    REPLAY_BUFFER_SIZE, MINI_BATCH_SIZE,
    PRIORITIZED_ALPHA, PRIORITIZED_BETA,
    OBS_SPACE_DIM,
)


class SumTree:
    """
    Arbol binario de suma para sampling eficiente O(log N).

    Estructura:
      - Las hojas almacenan las prioridades de cada experiencia.
      - Cada nodo interno almacena la suma de sus hijos.
      - El nodo raiz (indice 0) almacena la suma total de prioridades.

    Propiedad clave: se puede muestrear proporcional a la prioridad
    en O(log N) recorriendo el arbol desde la raiz.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        # El arbol tiene 2*capacity - 1 nodos (nodos internos + hojas)
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.ptr  = 0       # Puntero circular para escritura
        self.size = 0       # Numero de experiencias almacenadas

    def _propagar(self, idx: int, delta: float):
        """Propaga el cambio de prioridad hacia arriba del arbol."""
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent != 0:
            self._propagar(parent, delta)

    def actualizar(self, hoja_idx: int, prioridad: float):
        """
        Actualiza la prioridad de una hoja.
        hoja_idx: indice de la hoja (0-based, relativo a las hojas).
        """
        tree_idx = hoja_idx + self.capacity - 1
        delta = prioridad - self.tree[tree_idx]
        self.tree[tree_idx] = prioridad
        self._propagar(tree_idx, delta)

    def agregar(self, prioridad: float) -> int:
        """
        Inserta una nueva experiencia con la prioridad dada.
        Retorna el indice de la hoja donde se almaceno.
        """
        hoja_idx = self.ptr
        self.actualizar(hoja_idx, prioridad)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return hoja_idx

    def obtener(self, valor: float) -> Tuple[int, float]:
        """
        Dado un valor en [0, suma_total], retorna (hoja_idx, prioridad)
        correspondiente al sampling proporcional.
        """
        idx = 0  # Empezar desde la raiz
        while idx < self.capacity - 1:
            izq = 2 * idx + 1
            der = izq + 1
            if valor <= self.tree[izq]:
                idx = izq
            else:
                valor -= self.tree[izq]
                idx = der
        hoja_idx = idx - (self.capacity - 1)
        return hoja_idx, self.tree[idx]

    @property
    def suma_total(self) -> float:
        return float(self.tree[0])

    @property
    def prioridad_maxima(self) -> float:
        """Prioridad maxima entre las hojas actuales (usada para nuevas exp.)"""
        if self.size == 0:
            return 1.0
        hojas = self.tree[self.capacity - 1: self.capacity - 1 + self.size]
        return float(np.max(hojas))


class PrioritizedReplayBuffer:
    """
    Buffer de experiencias con Prioritized Experience Replay.

    Almacena transiciones (obs, action, reward, next_obs, done) y permite
    muestrearlas proporcional a su prioridad (|TD-error| + epsilon).

    Parametros:
        capacity:   Numero maximo de experiencias a almacenar.
        alpha:      Exponente de prioridad (0=uniforme, 1=totalmente prioritario).
        obs_dim:    Dimension del vector de observacion.
        epsilon:    Constante para evitar prioridad cero.
    """

    def __init__(self,
                 capacity:   int   = REPLAY_BUFFER_SIZE,
                 alpha:      float = PRIORITIZED_ALPHA,
                 obs_dim:    int   = OBS_SPACE_DIM,
                 epsilon:    float = 1e-6):
        self.capacity  = capacity
        self.alpha     = alpha
        self.epsilon   = epsilon
        self.obs_dim   = obs_dim

        # SumTree para prioridades
        self.tree = SumTree(capacity)

        # Arrays pre-alocados en RAM (evita allocations durante el entrenamiento)
        self.obs      = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self.acciones = np.zeros((capacity,),           dtype=np.int32)
        self.rewards  = np.zeros((capacity,),           dtype=np.float32)
        self.dones    = np.zeros((capacity,),           dtype=np.float32)

        # Estadisticas para logging
        self._n_agregadas = 0
        self._n_muestreadas = 0

    # =========================================================================
    # INTERFAZ PRINCIPAL
    # =========================================================================
    def agregar(self, obs: np.ndarray, accion: int, reward: float,
                next_obs: np.ndarray, done: bool,
                td_error: Optional[float] = None):
        """
        Agrega una nueva experiencia al buffer.

        Si se provee td_error, se usa como prioridad inicial.
        Si no, se asigna la prioridad maxima actual (garantiza que la nueva
        experiencia se muestree al menos una vez antes de ser evaluada).

        Args:
            obs:      Observacion actual (OBS_SPACE_DIM,)
            accion:   Accion tomada (int)
            reward:   Recompensa recibida
            next_obs: Observacion siguiente (OBS_SPACE_DIM,)
            done:     Si el episodio termino
            td_error: Error temporal de la experiencia (opcional)
        """
        if td_error is not None:
            prioridad = (abs(float(td_error)) + self.epsilon) ** self.alpha
        else:
            # Nueva experiencia: usar prioridad maxima para garantizar muestreo
            prioridad = (self.tree.prioridad_maxima + self.epsilon) ** self.alpha

        hoja_idx = self.tree.agregar(prioridad)

        self.obs[hoja_idx]      = obs
        self.next_obs[hoja_idx] = next_obs
        self.acciones[hoja_idx] = int(accion)
        self.rewards[hoja_idx]  = float(reward)
        self.dones[hoja_idx]    = float(done)

        self._n_agregadas += 1

    def muestrear(self, batch_size: int = MINI_BATCH_SIZE,
                  beta: float = PRIORITIZED_BETA
                  ) -> Tuple[dict, np.ndarray, np.ndarray]:
        """
        Muestrea un batch proporcional a las prioridades.

        Beta controla la correccion de sesgo (Importance Sampling):
        - beta = 0: sin correccion (igual que buffer uniforme ponderado)
        - beta = 1: correccion completa (sin sesgo)
        Beta debe aumentar gradualmente de 0.4 a 1.0 durante el entrenamiento.

        Args:
            batch_size: Numero de experiencias a muestrear.
            beta:       Exponente de importance sampling (0.4 -> 1.0).

        Returns:
            batch:    dict con {obs, acciones, rewards, next_obs, dones} en arrays
            indices:  np.ndarray (batch_size,) indices para actualizar prioridades
            pesos_is: np.ndarray (batch_size,) pesos de importance sampling [0,1]
        """
        if self.tree.size < batch_size:
            raise ValueError(
                f"Buffer insuficiente: {self.tree.size} < batch_size={batch_size}. "
                "Necesitas mas experiencias antes de muestrear."
            )

        indices  = np.zeros(batch_size, dtype=np.int64)
        pesos_is = np.zeros(batch_size, dtype=np.float32)

        # Dividir el rango [0, suma_total] en batch_size segmentos iguales
        # y muestrear uno de cada segmento (stratified sampling: reduce varianza)
        segmento = self.tree.suma_total / batch_size
        suma_total = self.tree.suma_total

        for i in range(batch_size):
            a = segmento * i
            b = segmento * (i + 1)
            valor = float(np.random.uniform(a, b))
            hoja_idx, prioridad = self.tree.obtener(valor)

            indices[i] = hoja_idx

            # Probability = prioridad / suma_total
            # Peso IS = (N * P(i))^(-beta) / max_peso (normalizado a [0,1])
            prob = prioridad / suma_total if suma_total > 0 else 1.0 / self.tree.size
            pesos_is[i] = (self.tree.size * prob) ** (-beta)

        # Normalizar pesos IS al maximo (para que max_peso = 1.0)
        pesos_is = pesos_is / (pesos_is.max() + 1e-8)

        batch = {
            "obs":      self.obs[indices],
            "acciones": self.acciones[indices],
            "rewards":  self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "dones":    self.dones[indices],
        }

        self._n_muestreadas += batch_size
        return batch, indices, pesos_is

    def actualizar_prioridades(self, indices: np.ndarray,
                                td_errors: np.ndarray):
        """
        Actualiza las prioridades tras calcular los TD-errors del batch.

        Debe llamarse despues de cada actualizacion de pesos del modelo.

        Args:
            indices:   indices devueltos por muestrear()
            td_errors: TD-errors del batch (float array, puede ser negativo)
        """
        for idx, td_err in zip(indices, td_errors):
            prioridad = (abs(float(td_err)) + self.epsilon) ** self.alpha
            # Clamp para evitar prioridades extremas
            prioridad = min(float(prioridad), 1e6)
            self.tree.actualizar(int(idx), prioridad)

    # =========================================================================
    # UTILIDADES
    # =========================================================================
    def __len__(self) -> int:
        return self.tree.size

    def listo_para_entrenar(self, min_experiencias: int = MINI_BATCH_SIZE) -> bool:
        """True cuando hay suficientes experiencias para muestrear un batch."""
        return len(self) >= min_experiencias

    def get_stats(self) -> dict:
        """Estadisticas del buffer para logging."""
        return {
            "size":           len(self),
            "capacity":       self.capacity,
            "pct_lleno":      round(len(self) / self.capacity * 100, 1),
            "n_agregadas":    self._n_agregadas,
            "n_muestreadas":  self._n_muestreadas,
            "prioridad_max":  round(self.tree.prioridad_maxima, 6),
            "suma_prioridad": round(self.tree.suma_total, 4),
        }

    def guardar(self, ruta: str):
        """Persiste el buffer a disco para continuar el entrenamiento."""
        import pickle
        with open(ruta, "wb") as f:
            pickle.dump({
                "obs":       self.obs[:len(self)],
                "next_obs":  self.next_obs[:len(self)],
                "acciones":  self.acciones[:len(self)],
                "rewards":   self.rewards[:len(self)],
                "dones":     self.dones[:len(self)],
                "tree_data": self.tree.tree.copy(),
                "tree_ptr":  self.tree.ptr,
                "tree_size": self.tree.size,
                "alpha":     self.alpha,
                "epsilon":   self.epsilon,
                "obs_dim":   self.obs_dim,
            }, f)
        print(f"[PER] Buffer guardado: {len(self):,} exp → {ruta}")

    @classmethod
    def cargar(cls, ruta: str) -> "PrioritizedReplayBuffer":
        """Carga un buffer previamente guardado."""
        import pickle
        with open(ruta, "rb") as f:
            data = pickle.load(f)

        n = data["tree_size"]
        buf = cls(
            capacity  = len(data["obs"]),
            alpha     = data["alpha"],
            obs_dim   = data["obs_dim"],
            epsilon   = data["epsilon"],
        )
        buf.obs[:n]      = data["obs"]
        buf.next_obs[:n] = data["next_obs"]
        buf.acciones[:n] = data["acciones"]
        buf.rewards[:n]  = data["rewards"]
        buf.dones[:n]    = data["dones"]
        buf.tree.tree[:]  = data["tree_data"]
        buf.tree.ptr      = data["tree_ptr"]
        buf.tree.size     = data["tree_size"]
        print(f"[PER] Buffer cargado: {n:,} experiencias desde {ruta}")
        return buf


class BetaSchedule:
    """
    Incrementa beta linealmente de beta_inicio a 1.0 durante el entrenamiento.
    Segun el paper original de PER (Schaul et al., 2016), beta debe aumentar
    hasta 1.0 al final del entrenamiento para eliminar el sesgo completamente.
    """

    def __init__(self, beta_inicio: float = PRIORITIZED_BETA,
                 pasos_totales: int = 1_000_000):
        self.beta_inicio   = beta_inicio
        self.pasos_totales = pasos_totales
        self.paso_actual   = 0

    def get(self) -> float:
        """Devuelve el beta actual y avanza un paso."""
        fraccion = min(1.0, self.paso_actual / self.pasos_totales)
        beta = self.beta_inicio + fraccion * (1.0 - self.beta_inicio)
        self.paso_actual += 1
        return float(beta)

    def reset(self):
        self.paso_actual = 0
