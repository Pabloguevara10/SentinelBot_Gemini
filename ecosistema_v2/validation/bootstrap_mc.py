# =============================================================================
# bootstrap_mc.py — Block Bootstrap Monte Carlo
# Reemplaza el i.i.d. shuffle del CertificadorMonteCarlo con bootstrap por bloques,
# preservando la autocorrelación serial de las pérdidas consecutivas.
# =============================================================================

import random
import math
import numpy as np
from typing import Optional, List


class BlockBootstrapMC:
    """
    Block Bootstrap Monte Carlo para estimación de riesgo de ruina.

    Diferencia clave vs CertificadorMonteCarlo (V1):
        V1: random.sample() = i.i.d. shuffle (destruye autocorrelación)
        V2: bloques contiguos de K trades (preserva rachas de pérdidas)

    Esto produce estimaciones de ruina más conservadoras y realistas
    cuando los trades tienen autocorrelación positiva (rachas perdedoras).

    Interface compatible con CertificadorMonteCarlo:
        cert = BlockBootstrapMC(trades, iteraciones=1000, leverage=1)
        result = cert.ejecutar_certificacion()
        # result tiene las mismas keys que V1 + campos adicionales
    """

    def __init__(self,
                 trades:          List[dict],
                 iteraciones:     int   = 1000,
                 leverage:        float = 1.0,
                 block_size:      Optional[int] = None,
                 ruin_threshold:  float = 0.10,
                 ruin_max_pct:    float = 3.0,
                 dd_max_pct:      float = 55.0):
        self.iteraciones    = iteraciones
        self.leverage       = leverage
        self.ruin_threshold = ruin_threshold
        self.ruin_max_pct   = ruin_max_pct
        self.dd_max_pct     = dd_max_pct

        self.pnl_history = [
            t["PnL_Pct"] * self.leverage
            for t in trades if "PnL_Pct" in t
        ]
        n = len(self.pnl_history)
        self.block_size = block_size if block_size is not None else max(5, int(math.sqrt(n)))

    # ------------------------------------------------------------------
    def _autocorr_lag1(self) -> float:
        """Autocorrelación lag-1 empírica de la serie de PnL."""
        if len(self.pnl_history) < 3:
            return 0.0
        arr = np.array(self.pnl_history)
        return float(np.corrcoef(arr[:-1], arr[1:])[0, 1])

    def _calcular_drawdown(self, curva: list) -> float:
        """Maximum Drawdown de una curva de capital."""
        arr   = np.array(curva)
        peaks = np.maximum.accumulate(arr)
        peaks[peaks < 1e-9] = 1e-9
        dds = (peaks - arr) / peaks
        return float(np.max(dds))

    def _simular_bloque(self) -> list:
        """
        Genera un camino de capital mediante block bootstrap circular.
        Extrae ceil(N/K) bloques aleatorios contiguos de tamaño K.
        Preserva la autocorrelación dentro de cada bloque.
        """
        n = len(self.pnl_history)
        if n == 0:
            return [1.0]

        k      = self.block_size
        needed = n
        camino = []

        while len(camino) < needed:
            # Bloque circular: el inicio puede estar en cualquier posición
            start = random.randint(0, n - 1)
            for i in range(k):
                camino.append(self.pnl_history[(start + i) % n])
                if len(camino) >= needed:
                    break

        capital = 1.0
        curva   = [capital]
        for pnl in camino[:n]:
            capital = max(capital * (1 + pnl), 0.0)
            curva.append(capital)
        return curva

    def ejecutar_certificacion(self) -> dict:
        """
        Misma interface que CertificadorMonteCarlo.ejecutar_certificacion().
        Campos adicionales: block_size_used, autocorr_lag1, pct_ruina_racha.
        """
        if len(self.pnl_history) < 20:
            return {
                "riesgo_ruina_absoluta": "N/A",
                "drawdown_esperado":     "N/A",
                "aprobado":              False,
                "error":                 "Insuficientes operaciones",
                "block_size_used":       self.block_size,
                "autocorr_lag1":         0.0,
            }

        ruinas         = 0
        ruinas_racha   = 0
        max_drawdowns  = []
        autocorr       = self._autocorr_lag1()

        for _ in range(self.iteraciones):
            curva = self._simular_bloque()

            es_ruina = any(c < self.ruin_threshold for c in curva)
            if es_ruina:
                ruinas += 1
                # ¿Fue la ruina por racha? (3+ pérdidas consecutivas > 2%)
                arr     = np.array(curva)
                retornos = np.diff(arr) / np.where(arr[:-1] > 0, arr[:-1], 1)
                racha   = 0
                for r in retornos:
                    if r < -0.02:
                        racha += 1
                        if racha >= 3:
                            ruinas_racha += 1
                            break
                    else:
                        racha = 0

            max_drawdowns.append(self._calcular_drawdown(curva))

        riesgo_ruina = (ruinas / self.iteraciones) * 100
        dd_esperado  = float(np.percentile(max_drawdowns, 95)) * 100
        pct_racha    = (ruinas_racha / max(ruinas, 1)) * 100 if ruinas > 0 else 0.0

        aprobado = bool(riesgo_ruina < self.ruin_max_pct and dd_esperado < self.dd_max_pct)

        return {
            "riesgo_ruina_absoluta": float(riesgo_ruina),
            "drawdown_esperado":     float(dd_esperado),
            "aprobado":              aprobado,
            "block_size_used":       self.block_size,
            "autocorr_lag1":         round(autocorr, 4),
            "pct_ruina_racha":       round(pct_racha, 1),
            "n_trades":              len(self.pnl_history),
        }
