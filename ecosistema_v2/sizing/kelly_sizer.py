# =============================================================================
# kelly_sizer.py — Sizing Dinámico con Half-Kelly + Régimen
# Reemplaza el riesgo fijo de GestorCupos con una fracción adaptativa.
# =============================================================================

import threading
import numpy as np
from collections import deque
from typing import Optional
from ecosistema_v2.config_v2 import (
    KELLY_MIN_RISK, KELLY_MAX_RISK, KELLY_FRACTION,
    KELLY_WARMUP_TRADES, KELLY_FALLBACK_RISK, KELLY_WINDOW,
    REGIME_SIZE_MULTIPLIERS,
)
from ecosistema_v2.regime.volatility_regime import VolatilityRegime


class KellySizer:
    """
    Half-Kelly position sizer con scaling por régimen de volatilidad.

    Fórmula:
        kelly_raw    = (WR * (avg_win/avg_loss) - (1 - WR)) / (avg_win/avg_loss)
        half_kelly   = kelly_raw * KELLY_FRACTION
        regime_adj   = half_kelly * multiplier[regime]
        final_risk   = clip(regime_adj, MIN_RISK, MAX_RISK)

    Drop-in interface para GestorCupos:
        risk_pct = sizer.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_MEDIUM)
    """

    def __init__(self,
                 min_risk:       float = KELLY_MIN_RISK,
                 max_risk:       float = KELLY_MAX_RISK,
                 kelly_fraction: float = KELLY_FRACTION,
                 warmup_trades:  int   = KELLY_WARMUP_TRADES,
                 fallback_risk:  float = KELLY_FALLBACK_RISK,
                 window:         int   = KELLY_WINDOW):
        self.min_risk       = min_risk
        self.max_risk       = max_risk
        self.kelly_fraction = kelly_fraction
        self.warmup_trades  = warmup_trades
        self.fallback_risk  = fallback_risk
        self._lock          = threading.Lock()

        # PnL history por estrategia
        self._wins:   dict[str, deque] = {
            "LIGHT": deque(maxlen=window),
            "VIP":   deque(maxlen=window),
        }
        self._losses: dict[str, deque] = {
            "LIGHT": deque(maxlen=window),
            "VIP":   deque(maxlen=window),
        }
        self._n_trades: dict[str, int] = {"LIGHT": 0, "VIP": 0}

    # ------------------------------------------------------------------
    def update(self, pnl_pct: float, strategy_type: str = "LIGHT") -> None:
        """
        Registra el resultado de un trade cerrado.
        Thread-safe.

        Args:
            pnl_pct:       PnL neto como fracción del capital (ej: 0.015 = +1.5%)
            strategy_type: "LIGHT" o "VIP"
        """
        key = strategy_type if strategy_type in self._wins else "LIGHT"
        with self._lock:
            if pnl_pct > 0:
                self._wins[key].append(pnl_pct)
            else:
                self._losses[key].append(abs(pnl_pct))
            self._n_trades[key] += 1

    def _compute_kelly(self, strategy_type: str) -> float:
        """
        Calcula la fracción Kelly cruda para una estrategia.
        Retorna KELLY_FALLBACK_RISK si no hay suficientes trades.
        """
        key = strategy_type if strategy_type in self._wins else "LIGHT"

        with self._lock:
            n = self._n_trades[key]
            wins   = list(self._wins[key])
            losses = list(self._losses[key])

        if n < self.warmup_trades:
            return self.fallback_risk

        total = len(wins) + len(losses)
        if total == 0:
            return self.fallback_risk

        win_rate = len(wins) / total
        avg_win  = np.mean(wins)  if wins   else 0.0
        avg_loss = np.mean(losses) if losses else 1e-6

        if avg_loss < 1e-8:
            return self.max_risk   # Sin pérdidas: usar máximo (situación ideal)

        profit_factor = avg_win / avg_loss
        kelly_raw = (win_rate * profit_factor - (1 - win_rate)) / profit_factor
        return float(kelly_raw)

    def get_risk_pct(self,
                     strategy_type: str = "LIGHT",
                     regime: int = VolatilityRegime.REGIME_MEDIUM) -> float:
        """
        Retorna el porcentaje de riesgo para el próximo trade.

        Args:
            strategy_type: "LIGHT" o "VIP"
            regime:        VolatilityRegime.REGIME_LOW/MEDIUM/HIGH

        Returns:
            float en [min_risk, max_risk]
        """
        key = strategy_type if strategy_type in self._wins else "LIGHT"
        with self._lock:
            n = self._n_trades[key]

        # Durante warmup: retornar fallback_risk directamente (sin Half-Kelly)
        if n < self.warmup_trades:
            return float(np.clip(self.fallback_risk, self.min_risk, self.max_risk))

        kelly_raw = self._compute_kelly(strategy_type)

        # Half-Kelly
        half_k = kelly_raw * self.kelly_fraction

        # Scaling por régimen
        multiplier = REGIME_SIZE_MULTIPLIERS.get(regime, 1.0)
        adjusted   = half_k * multiplier

        return float(np.clip(adjusted, self.min_risk, self.max_risk))

    def get_stats(self, strategy_type: str = "LIGHT") -> dict:
        """Estado interno para monitoreo y dashboard."""
        key   = strategy_type if strategy_type in self._wins else "LIGHT"
        kelly = self._compute_kelly(strategy_type)

        with self._lock:
            wins   = list(self._wins[key])
            losses = list(self._losses[key])
            n      = self._n_trades[key]

        total    = len(wins) + len(losses)
        win_rate = len(wins) / total if total > 0 else 0.0
        avg_win  = float(np.mean(wins))  if wins  else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0

        return {
            "strategy":       strategy_type,
            "n_trades":       n,
            "win_rate":       round(win_rate, 3),
            "avg_win_pct":    round(avg_win * 100, 3),
            "avg_loss_pct":   round(avg_loss * 100, 3),
            "kelly_raw":      round(kelly, 4),
            "kelly_half":     round(kelly * self.kelly_fraction, 4),
            "in_warmup":      n < self.warmup_trades,
            "current_risk_light": round(self.get_risk_pct("LIGHT"), 4),
            "current_risk_vip":   round(self.get_risk_pct("VIP"), 4),
        }

    def to_dict(self) -> dict:
        """Serialización para persistencia en SQLite."""
        with self._lock:
            return {
                "n_light":     self._n_trades.get("LIGHT", 0),
                "n_vip":       self._n_trades.get("VIP", 0),
                "wins_light":  list(self._wins.get("LIGHT", [])),
                "wins_vip":    list(self._wins.get("VIP", [])),
                "losses_light": list(self._losses.get("LIGHT", [])),
                "losses_vip":  list(self._losses.get("VIP", [])),
            }

    @classmethod
    def from_dict(cls, d: dict) -> "KellySizer":
        """Restaurar estado desde persistencia."""
        sizer = cls()
        for pnl in d.get("wins_light", []):
            sizer._wins["LIGHT"].append(pnl)
        for pnl in d.get("wins_vip", []):
            sizer._wins["VIP"].append(pnl)
        for pnl in d.get("losses_light", []):
            sizer._losses["LIGHT"].append(pnl)
        for pnl in d.get("losses_vip", []):
            sizer._losses["VIP"].append(pnl)
        sizer._n_trades["LIGHT"] = d.get("n_light", 0)
        sizer._n_trades["VIP"]   = d.get("n_vip", 0)
        return sizer
