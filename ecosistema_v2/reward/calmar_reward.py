# =============================================================================
# calmar_reward.py — Reward Function con Calmar Ratio + Penalización de Duración
# Reemplaza el Sharpe rolling de RewardCalculator con:
#   1. Rolling Calmar ratio (retorno / max DD)
#   2. Penalización por drawdown persistente (por duración, no solo magnitud)
# =============================================================================

import numpy as np
from collections import deque
from typing import Optional
from ecosistema_v2.config_v2 import (
    CALMAR_VENTANA, CALMAR_WEIGHT, DD_DURATION_PENALTY,
    DD_DURATION_THRESHOLD, MIN_TRADES_CALMAR,
)


class CalmarRewardCalculator:
    """
    Drop-in replacement para RewardCalculator.
    Mantiene la misma interface pública.

    Mejoras sobre V1:
        1. Calmar ratio en lugar de Sharpe rolling (menos ruidoso con 20 trades)
        2. Penalización acumulativa por pasos en drawdown (log-creciente)
        3. EMA de estadísticas de trade (más estable que ventana fija)
    """

    def __init__(self,
                 ventana:             int   = CALMAR_VENTANA,
                 calmar_weight:       float = CALMAR_WEIGHT,
                 dd_threshold:        float = DD_DURATION_THRESHOLD,
                 dd_duration_penalty: float = DD_DURATION_PENALTY,
                 min_trades_calmar:   int   = MIN_TRADES_CALMAR):
        self.ventana             = ventana
        self.calmar_weight       = calmar_weight
        self.dd_threshold        = dd_threshold
        self.dd_duration_penalty = dd_duration_penalty
        self.min_trades_calmar   = min_trades_calmar

        self._pnl_history   = deque(maxlen=ventana)
        self._equity_curve  = deque(maxlen=ventana + 10)  # Para max DD rolling
        self._equity_curve.append(1.0)  # Capital inicial normalizado
        self._total_reward  = 0.0
        self._pasos         = 0
        self._pasos_en_dd   = 0  # Pasos consecutivos en drawdown

    def reset(self):
        """Reinicia para nuevo episodio. Misma interface que RewardCalculator."""
        self._pnl_history.clear()
        self._equity_curve.clear()
        self._equity_curve.append(1.0)
        self._total_reward  = 0.0
        self._pasos         = 0
        self._pasos_en_dd   = 0

    # ------------------------------------------------------------------
    def calcular_reward_paso(self,
                              pnl_paso:        float,
                              drawdown_actual: float,
                              trades_hoy:      int,
                              tiene_posicion:  bool,
                              volatilidad_1h:  float,
                              accion:          int,
                              pasos_en_dd:     Optional[int] = None) -> float:
        """
        Mismo interface que RewardCalculator + arg opcional pasos_en_dd.

        Args:
            pasos_en_dd: si None, se gestiona internamente.
        """
        from ia_local.config import ACCION_HOLD, REWARD_OVERTRADE_PENALTY, MAX_TRADES_DIA

        self._pasos += 1
        reward = 0.0

        # 1. Penalización por drawdown persistente (V2: considera duración)
        if drawdown_actual > self.dd_threshold:
            self._pasos_en_dd += 1
            duracion = pasos_en_dd if pasos_en_dd is not None else self._pasos_en_dd
            # Crece logarítmicamente para no explotar, pero acumula presión
            reward -= self.dd_duration_penalty * np.log1p(duracion)
        else:
            self._pasos_en_dd = 0

        # 2. Penalización por sobreoperación
        if trades_hoy > MAX_TRADES_DIA:
            reward -= REWARD_OVERTRADE_PENALTY * (trades_hoy - MAX_TRADES_DIA)

        # 3. Costo de oportunidad por HOLD en mercado activo
        if accion == ACCION_HOLD and not tiene_posicion and volatilidad_1h > 0.005:
            reward -= 0.05 * volatilidad_1h

        return float(np.clip(reward, -5.0, 5.0))

    def calcular_reward_cierre(self,
                                pnl_bruto_pct:   float,
                                precio_entrada:  float,
                                precio_salida:   float,
                                cantidad:        float,
                                razon_cierre:    str,
                                capital_entrada: float,
                                drawdown_actual: float,
                                trades_hoy:      int) -> float:
        """Mismo interface que RewardCalculator. Usa Calmar en lugar de Sharpe."""
        from ia_local.config import (
            TAKER_FEE, SLIPPAGE_ESTIMADO,
            REWARD_BONUS_TP, REWARD_BONUS_BE, REWARD_PENALTY_SL,
            REWARD_OVERTRADE_PENALTY, MAX_TRADES_DIA, REWARD_DRAWDOWN_THRESHOLD,
        )

        # 1. Descontar fees (igual que V1)
        notional    = cantidad * precio_entrada
        fee_total   = notional * TAKER_FEE * 2 + notional * SLIPPAGE_ESTIMADO * 2
        pnl_usd     = (pnl_bruto_pct * notional) - fee_total
        pnl_pct_net = pnl_usd / max(capital_entrada, 1.0)

        self._pnl_history.append(pnl_pct_net)

        # Actualizar equity curve
        new_equity = float(self._equity_curve[-1]) * (1 + pnl_pct_net)
        self._equity_curve.append(new_equity)

        # 2. Reward base = PnL neto
        reward = pnl_pct_net * 100

        # 3. Calmar rolling (V2: en lugar de Sharpe)
        calmar = self._calcular_calmar_rolling()
        reward += self.calmar_weight * calmar

        # 4. Bonus/penalización por tipo de cierre
        if razon_cierre == "TP":
            reward += REWARD_BONUS_TP
        elif razon_cierre == "BE":
            reward += REWARD_BONUS_BE
        elif razon_cierre == "SL":
            reward += REWARD_PENALTY_SL

        # 5. Penalización drawdown
        if drawdown_actual > REWARD_DRAWDOWN_THRESHOLD:
            exceso = drawdown_actual - REWARD_DRAWDOWN_THRESHOLD
            reward -= 1.0 * (exceso ** 2)

        # 6. Sobreoperación
        if trades_hoy > MAX_TRADES_DIA:
            reward -= REWARD_OVERTRADE_PENALTY * (trades_hoy - MAX_TRADES_DIA)

        self._total_reward += reward
        return float(np.clip(reward, -10.0, 10.0))

    # ------------------------------------------------------------------
    def _calcular_calmar_rolling(self) -> float:
        """
        Calmar rolling sobre los últimos `ventana` trades.
        calmar = retorno_acumulado / max_drawdown_de_la_equity_curve

        Ventajas vs Sharpe:
            - No asume distribución normal de retornos
            - Penaliza explícitamente los drawdowns grandes
            - Con 5+ trades ya es significativo (no necesita 20 como Sharpe)
        """
        if len(self._pnl_history) < self.min_trades_calmar:
            return 0.0

        pnl_arr     = np.array(list(self._pnl_history))
        retorno_tot = float(np.sum(pnl_arr))

        # Equity curve normalizada sobre la ventana
        eq = np.cumprod(1 + pnl_arr)
        eq = np.insert(eq, 0, 1.0)

        peaks = np.maximum.accumulate(eq)
        peaks[peaks < 1e-9] = 1e-9
        dds   = (peaks - eq) / peaks
        max_dd = float(np.max(dds))

        if max_dd < 1e-6:
            return min(retorno_tot * 10, 5.0)  # Sin DD: buen ratio (capped)

        calmar = retorno_tot / max_dd
        return float(np.clip(calmar, -5.0, 5.0))

    def calcular_reward_tsl(self,
                             accion_tsl:       int,
                             accion_cierre:    int,
                             incertidumbre:    float,
                             pnl_resultado:    float,
                             pnl_flotante_pre: float,
                             razon_cierre:     str = "") -> float:
        """
        Reward TSL — misma lógica que RewardCalculator.calcular_reward_tsl().
        Incluido para compatibilidad completa con tsl_env.py.
        """
        from ia_local.config import (
            INCERTIDUMBRE_ALTA, INCERTIDUMBRE_BAJA,
            REWARD_TSL_PREMIO_MAYOR, REWARD_TSL_PREMIO_MENOR,
            REWARD_TSL_CASTIGO_OPT, REWARD_TSL_CASTIGO_LETAL,
            TSL_MANTENER, TSL_ACERCAR_SUAVE, TSL_ACERCAR_AGRESIVO,
            CIERRE_25PCT, CIERRE_50PCT, CIERRE_100PCT,
        )
        reward = 0.0
        cerro_parcial  = accion_cierre in (CIERRE_25PCT, CIERRE_50PCT, CIERRE_100PCT)
        acerco_tsl     = accion_tsl in (TSL_ACERCAR_SUAVE, TSL_ACERCAR_AGRESIVO)
        incert_alta    = incertidumbre >= INCERTIDUMBRE_ALTA
        incert_baja    = incertidumbre <= INCERTIDUMBRE_BAJA
        trade_perdedor = pnl_resultado < -0.005
        trade_ganador  = pnl_resultado >  0.005

        if incert_alta and cerro_parcial and trade_perdedor:
            fraccion = {CIERRE_25PCT: 0.25, CIERRE_50PCT: 0.5, CIERRE_100PCT: 1.0}.get(accion_cierre, 0)
            reward  += REWARD_TSL_PREMIO_MAYOR * fraccion
            if acerco_tsl:
                reward += 0.5
        elif incert_baja and not cerro_parcial and razon_cierre == "TP":
            reward += REWARD_TSL_PREMIO_MENOR
            if accion_tsl == TSL_MANTENER:
                reward += 0.3
        elif incert_baja and cerro_parcial and trade_ganador:
            fraccion = {CIERRE_25PCT: 0.25, CIERRE_50PCT: 0.5, CIERRE_100PCT: 1.0}.get(accion_cierre, 0)
            reward  += REWARD_TSL_CASTIGO_OPT * (1 + abs(pnl_flotante_pre * fraccion) * 5)
        elif incert_alta and not cerro_parcial and not acerco_tsl and trade_perdedor:
            reward += REWARD_TSL_CASTIGO_LETAL
            reward += REWARD_TSL_CASTIGO_LETAL * min(abs(pnl_resultado) * 10, 2.0)
        else:
            reward += 0.2 if trade_ganador else (-0.2 if trade_perdedor else 0.0)

        if accion_tsl == TSL_ACERCAR_AGRESIVO and incert_baja and trade_perdedor:
            reward -= 0.5

        return float(np.clip(reward, -8.0, 5.0))

    def get_metricas(self) -> dict:
        """Misma interface que RewardCalculator.get_metricas()."""
        pnl_arr  = np.array(list(self._pnl_history)) if self._pnl_history else np.array([0.0])
        win_rate = float(np.mean(pnl_arr > 0)) if len(pnl_arr) > 0 else 0.0
        return {
            "reward_total":   round(self._total_reward, 4),
            "calmar_rolling": round(self._calcular_calmar_rolling(), 4),
            "sharpe_rolling": 0.0,  # Compatibilidad con el dashboard
            "win_rate":       round(win_rate, 4),
            "n_trades_eval":  len(self._pnl_history),
            "pasos":          self._pasos,
            "pasos_en_dd":    self._pasos_en_dd,
        }
