# =============================================================================
# NOMBRE: clasificador_riesgo.py
# UBICACION: /dep_noticias/
# OBJETIVO: Clasifica noticias con FinBERT y calcula un score de riesgo
#           compuesto [-1.0, +1.0] ponderado por recencia.
#
# MODELO: ProsusAI/finbert (HuggingFace)
#   - Preentrenado en texto financiero (noticias, reportes, SEC filings)
#   - 3 clases: positive, negative, neutral
#   - Se descarga automaticamente (~420 MB) en el primer uso y se cachea
#   - Requiere: transformers + torch (ya instalados por el modulo IA)
#
# CARGA DIFERIDA (lazy):
#   El modelo NO se carga al importar el modulo. Se carga la primera vez que
#   se llama a clasificar_batch(). Esto evita que el bot tarde mas en arrancar.
#
# SCORE FINAL:
#   Para cada noticia: score_i = P(positive) - P(negative)  ∈ [-1, 1]
#   Score compuesto  = suma(score_i × peso_recencia_i) / suma(pesos)
#   Peso recencia    = DECAY_BASE ^ horas_desde_publicacion
# =============================================================================

import time
import math
import threading
from typing import List, Optional, Tuple

from dep_noticias.config_noticias import (
    FINBERT_MODEL, FINBERT_BATCH_SIZE, FINBERT_TIMEOUT_SEG,
    DECAY_BASE, MIN_NOTICIAS_VALIDAS,
)


class ClasificadorRiesgo:
    """
    Wrapper sobre FinBERT para clasificacion de sentimiento financiero.
    Thread-safe: carga el modelo una sola vez (lazy, protegida por Lock).
    """

    def __init__(self, bitacora=None):
        self.bitacora = bitacora
        self._modelo     = None   # transformers pipeline
        self._tokenizer  = None
        self._lock       = threading.Lock()
        self._disponible = None   # None=no intentado, True/False=resultado

    # -------------------------------------------------------------------------
    # INTERFAZ PRINCIPAL
    # -------------------------------------------------------------------------

    def calcular_score(self, articulos: list) -> Tuple[float, int, str]:
        """
        Calcula el score de riesgo compuesto de una lista de articulos.

        Args:
            articulos: lista de dicts con 'titulo', 'texto', 'timestamp'

        Returns:
            (score, n_validas, estado)
            score     : float en [-1, 1] (negativo = pesimista, positivo = optimista)
            n_validas : int   — cuantos articulos se clasificaron efectivamente
            estado    : str   — descripcion del estado del clasificador
        """
        if not articulos:
            return 0.0, 0, "Sin noticias"

        if not self.esta_disponible():
            return 0.0, 0, "FinBERT no disponible"

        try:
            # Extraer textos a clasificar (titulo + primeros 128 chars del texto)
            textos = []
            timestamps = []
            for a in articulos:
                titulo = str(a.get('titulo', ''))
                texto  = str(a.get('texto',  ''))[:128]
                if texto and texto != titulo:
                    entrada = f"{titulo}. {texto}"
                else:
                    entrada = titulo
                textos.append(entrada[:512])   # FinBERT max 512 tokens
                timestamps.append(float(a.get('timestamp', time.time())))

            # Clasificar en batches
            scores_individuales = self._clasificar_batch(textos)
            if not scores_individuales:
                return 0.0, 0, "Error en clasificacion"

            # Calcular score ponderado por recencia
            ahora = time.time()
            suma_ponderada = 0.0
            suma_pesos     = 0.0
            for score_i, ts_i in zip(scores_individuales, timestamps):
                horas = (ahora - ts_i) / 3600
                horas = max(0.0, horas)
                peso  = DECAY_BASE ** horas
                suma_ponderada += score_i * peso
                suma_pesos     += peso

            n_validas = len(scores_individuales)
            if suma_pesos < 1e-9 or n_validas < MIN_NOTICIAS_VALIDAS:
                estado = f"Pocas noticias ({n_validas}/{MIN_NOTICIAS_VALIDAS} min)"
                score  = suma_ponderada / max(suma_pesos, 1e-9)
                return round(score, 4), n_validas, estado

            score_final = suma_ponderada / suma_pesos
            estado = f"OK — {n_validas} noticias clasificadas"
            return round(score_final, 4), n_validas, estado

        except Exception as e:
            self._log(f"ERROR calculando score: {e}", error=True)
            return 0.0, 0, f"Error: {e}"

    # -------------------------------------------------------------------------
    # CARGA Y DISPONIBILIDAD
    # -------------------------------------------------------------------------

    def esta_disponible(self) -> bool:
        """True si FinBERT esta disponible (cargado o cargable)."""
        if self._disponible is not None:
            return self._disponible
        return self._cargar_modelo()

    def _cargar_modelo(self) -> bool:
        """Carga FinBERT de forma lazy y thread-safe. Retorna True si exito."""
        with self._lock:
            if self._disponible is not None:
                return self._disponible
            try:
                self._log("Cargando FinBERT (primera vez, puede tardar 30-60s)...")
                from transformers import pipeline
                self._modelo = pipeline(
                    "text-classification",
                    model     = FINBERT_MODEL,
                    tokenizer = FINBERT_MODEL,
                    top_k     = None,   # retornar todas las clases
                    device    = -1,     # CPU (mas compatible que GPU)
                    truncation = True,
                    max_length = 512,
                )
                self._disponible = True
                self._log("FinBERT cargado correctamente.")
            except ImportError:
                self._log(
                    "WARN: transformers no instalado. "
                    "Instala con: pip install transformers. "
                    "Clasificacion de noticias deshabilitada.",
                    error=True
                )
                self._disponible = False
            except Exception as e:
                self._log(f"ERROR cargando FinBERT: {e}", error=True)
                self._disponible = False
        return self._disponible

    # -------------------------------------------------------------------------
    # CLASIFICACION INTERNA
    # -------------------------------------------------------------------------

    def _clasificar_batch(self, textos: List[str]) -> List[float]:
        """
        Clasifica una lista de textos con FinBERT.
        Retorna lista de scores individuales en [-1, 1].
        Positive → +1, Negative → -1, Neutral → 0
        """
        scores = []
        for i in range(0, len(textos), FINBERT_BATCH_SIZE):
            batch = textos[i : i + FINBERT_BATCH_SIZE]
            try:
                resultados = self._modelo(batch)
                for resultado in resultados:
                    # resultado = lista de dicts [{label, score}, ...]
                    probs = {r['label'].lower(): r['score'] for r in resultado}
                    p_pos = probs.get('positive', 0.0)
                    p_neg = probs.get('negative', 0.0)
                    # Score en [-1, 1]: positivo cuando hay mas optimismo que pesimismo
                    score_i = p_pos - p_neg
                    scores.append(round(score_i, 4))
            except Exception as e:
                self._log(f"ERROR en batch {i}: {e}", error=True)
                # Para las entradas fallidas, anotar 0 (neutral) para no perder el batch
                scores.extend([0.0] * len(batch))
        return scores

    # -------------------------------------------------------------------------
    # LOGGING
    # -------------------------------------------------------------------------

    def _log(self, msg: str, error: bool = False):
        print(f"[ClasificadorRiesgo] {msg}")
        if self.bitacora:
            try:
                if error:
                    self.bitacora.registrar_error("ClasificadorRiesgo", msg)
                else:
                    self.bitacora.registrar_actividad("ClasificadorRiesgo", msg)
            except Exception:
                pass
