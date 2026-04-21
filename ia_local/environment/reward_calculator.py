# =============================================================================
# NOMBRE: reward_calculator.py
# UBICACION: /ia_local/3_environment/
# OBJETIVO: Funcion de recompensa multi-objetivo para el agente PPO.
#
# POR QUE ESTO ES EL COMPONENTE MAS CRITICO:
#   La funcion de recompensa define QUE APRENDE la IA. Una funcion mal disenada
#   produce comportamientos patologicos:
#   - Solo PnL: el agente aprende a operar 1000 veces al dia con PnL microscopico
#     ignorando comisiones reales (reward hacking).
#   - Solo win rate: el agente cierra rapido los ganadores y deja correr los perdedores
#     (lo opuesto a lo que queremos).
#   - Solo Sharpe: el agente prefiere no operar nunca (Sharpe de HOLD = 0,
#     que es mejor que Sharpe negativo).
#
#   Nuestra funcion combina:
#   1. PnL neto (descontando fees y slippage)
#   2. Penalizacion por drawdown que supera el umbral
#   3. Penalizacion por sobreoperacion
#   4. Bonus de calidad de cierre (TP > BE > SL)
#   5. Penalizacion por inaccion en mercado volatil (costo de oportunidad)
# =============================================================================

import numpy as np
from collections import deque
from typing import Optional
from ia_local.config import (
    REWARD_SHARPE_WEIGHT, REWARD_DRAWDOWN_PENALTY, REWARD_DRAWDOWN_THRESHOLD,
    REWARD_OVERTRADE_PENALTY, MAX_TRADES_DIA,
    REWARD_BONUS_TP, REWARD_BONUS_BE, REWARD_PENALTY_SL,
    MAKER_FEE, TAKER_FEE, SLIPPAGE_ESTIMADO,
    INCERTIDUMBRE_ALTA, INCERTIDUMBRE_BAJA,
    REWARD_TSL_PREMIO_MAYOR, REWARD_TSL_PREMIO_MENOR,
    REWARD_TSL_CASTIGO_OPT, REWARD_TSL_CASTIGO_LETAL,
    TSL_MANTENER, TSL_ACERCAR_SUAVE, TSL_ACERCAR_AGRESIVO,
    CIERRE_0PCT, CIERRE_25PCT, CIERRE_50PCT, CIERRE_100PCT,
)


class RewardCalculator:
    """
    Calcula la recompensa compuesta por paso del entorno.

    Mantiene estadisticas rolling para el calculo del Sharpe
    sin necesitar el historial completo en memoria.
    """

    def __init__(self, ventana_sharpe: int = 20):
        """
        Args:
            ventana_sharpe: Numero de trades para calcular el Sharpe rolling.
                            20 trades = aprox. 1-2 dias de operacion activa.
        """
        self.ventana_sharpe = ventana_sharpe
        self._pnl_history   = deque(maxlen=ventana_sharpe)  # Ultimos N PnL
        self._total_reward  = 0.0
        self._pasos         = 0

    def reset(self):
        """Reinicia el calculador para un nuevo episodio."""
        self._pnl_history.clear()
        self._total_reward = 0.0
        self._pasos = 0

    # =========================================================================
    # RECOMPENSA POR ACCION (HOLD, abrir, mantener)
    # =========================================================================
    def calcular_reward_paso(self,
                              pnl_paso:         float,
                              drawdown_actual:  float,
                              trades_hoy:       int,
                              tiene_posicion:   bool,
                              volatilidad_1h:   float,
                              accion:           int) -> float:
        """
        Calcula la recompensa para un paso donde NO hay cierre de operacion
        (HOLD, apertura, piramidacion).

        Args:
            pnl_paso:        PnL no realizado del paso (en fraccion del capital).
            drawdown_actual: Drawdown actual desde el pico de capital.
            trades_hoy:      Trades ejecutados hoy.
            tiene_posicion:  True si hay posicion activa.
            volatilidad_1h:  ATR normalizado de 1H (proxy de oportunidad perdida).
            accion:          Accion tomada (para penalizar HOLD en volatilidad alta).

        Retorna: float en aprox. [-2, 2]
        """
        from ia_local.config import ACCION_HOLD

        self._pasos += 1
        reward = 0.0

        # 1. Penalizacion por drawdown que supera el umbral
        if drawdown_actual > REWARD_DRAWDOWN_THRESHOLD:
            exceso = drawdown_actual - REWARD_DRAWDOWN_THRESHOLD
            reward -= REWARD_DRAWDOWN_PENALTY * (exceso ** 2)

        # 2. Penalizacion por sobreoperacion
        if trades_hoy > MAX_TRADES_DIA:
            reward -= REWARD_OVERTRADE_PENALTY * (trades_hoy - MAX_TRADES_DIA)

        # 3. Costo de oportunidad: penalizar HOLD cuando el mercado es muy volatil
        #    Esto evita que el agente aprenda a no operar nunca (modo "cobarde")
        if accion == ACCION_HOLD and not tiene_posicion:
            if volatilidad_1h > 0.005:  # ATR relativo > 0.5% en 1H = mercado activo
                reward -= 0.05 * volatilidad_1h  # Penalizacion suave, no agresiva

        return float(np.clip(reward, -5.0, 5.0))

    # =========================================================================
    # RECOMPENSA POR CIERRE DE OPERACION
    # =========================================================================
    def calcular_reward_cierre(self,
                                pnl_bruto_pct:    float,
                                precio_entrada:   float,
                                precio_salida:    float,
                                cantidad:         float,
                                razon_cierre:     str,
                                capital_entrada:  float,
                                drawdown_actual:  float,
                                trades_hoy:       int) -> float:
        """
        Calcula la recompensa al cerrar una operacion.
        Descuenta fees y slippage del PnL bruto.

        Args:
            pnl_bruto_pct:  PnL porcentual bruto (sin comisiones).
            precio_entrada: Precio al que se abrio la posicion.
            precio_salida:  Precio al que se cierra la posicion.
            cantidad:       Qty en monedas.
            razon_cierre:   "TP", "SL", "BE", "MANUAL".
            capital_entrada:Capital en el momento de la apertura.
            drawdown_actual:Drawdown actual tras el cierre.
            trades_hoy:     Trades del dia tras este cierre.

        Retorna: float en aprox. [-3, 3]
        """
        # 1. Descontar fees reales (Taker en ambos lados = worst case)
        notional = cantidad * precio_entrada
        fee_entrada = notional * TAKER_FEE
        fee_salida  = notional * TAKER_FEE
        slippage    = notional * SLIPPAGE_ESTIMADO * 2  # ida y vuelta
        costo_total = fee_entrada + fee_salida + slippage

        pnl_usd_neto = (pnl_bruto_pct * notional) - costo_total
        pnl_pct_neto = pnl_usd_neto / max(capital_entrada, 1.0)

        # Registrar para Sharpe rolling
        self._pnl_history.append(pnl_pct_neto)

        # 2. Recompensa base = PnL neto
        reward = pnl_pct_neto * 100  # Escalar a rango legible por la red

        # 3. Componente Sharpe rolling (calidad de la curva, no solo el trade)
        sharpe = self._calcular_sharpe_rolling()
        reward += REWARD_SHARPE_WEIGHT * sharpe

        # 4. Bonus / penalizacion por calidad de cierre
        if razon_cierre == "TP":
            reward += REWARD_BONUS_TP
        elif razon_cierre == "BE":
            reward += REWARD_BONUS_BE
        elif razon_cierre == "SL":
            reward += REWARD_PENALTY_SL
            # Penalizacion adicional si el SL fue innecesariamente amplio
            # (heuristico: si perdimos mas del 3×SL esperado, habia un problema)

        # 5. Penalizacion por drawdown que supera umbral (tambien al cerrar)
        if drawdown_actual > REWARD_DRAWDOWN_THRESHOLD:
            exceso = drawdown_actual - REWARD_DRAWDOWN_THRESHOLD
            reward -= REWARD_DRAWDOWN_PENALTY * (exceso ** 2)

        # 6. Penalizacion por sobreoperacion
        if trades_hoy > MAX_TRADES_DIA:
            reward -= REWARD_OVERTRADE_PENALTY * (trades_hoy - MAX_TRADES_DIA)

        self._total_reward += reward
        return float(np.clip(reward, -10.0, 10.0))

    # =========================================================================
    # METRICAS INTERNAS
    # =========================================================================
    def _calcular_sharpe_rolling(self) -> float:
        """
        Sharpe rolling sobre los ultimos N trades cerrados.
        Retorna 0.0 si hay menos de 3 trades (no hay estadistica suficiente).
        """
        if len(self._pnl_history) < 3:
            return 0.0

        pnl_arr = np.array(list(self._pnl_history))
        media = np.mean(pnl_arr)
        std   = np.std(pnl_arr)

        if std < 1e-8:
            return 0.0

        # Anualizar (aproximacion: 252 dias de trading, 8 trades/dia)
        sharpe = (media / std) * np.sqrt(252 * 8)
        return float(np.clip(sharpe, -5.0, 5.0))

    # =========================================================================
    # RECOMPENSA TSL + CIERRE PARCIAL (4 escenarios calibrados)
    # =========================================================================
    def calcular_reward_tsl(self,
                             accion_tsl:       int,
                             accion_cierre:    int,
                             incertidumbre:    float,
                             pnl_resultado:    float,
                             pnl_flotante_pre: float,
                             razon_cierre:     str = "") -> float:
        """
        Recompensa para el agente TSL segun los 4 escenarios del framework.

        Los escenarios se evaluan RETROACTIVAMENTE: la recompensa se entrega
        cuando se conoce el resultado del trade (SL, TP, cierre manual).

        ESCENARIO 1 — PREMIO MAYOR (+3.0):
          La IA detecto INCERTIDUMBRE ALTA, cerro 50%+ y el mercado revirtio.
          → Proteccion magistral del capital.

        ESCENARIO 2 — PREMIO MENOR (+1.0):
          La IA MANTUVO frente a ruido (incertidumbre BAJA), el trade llego a TP.
          → Confianza correcta en la estructura.

        ESCENARIO 3 — CASTIGO OPORTUNIDAD (-1.5):
          La IA cerro parcialmente con incertidumbre BAJA y el mercado siguio a favor.
          → Salida prematura, dinero dejado en la mesa.

        ESCENARIO 4 — CASTIGO LETAL (-4.0):
          La IA MANTUVO con incertidumbre ALTA y el mercado revirtio completamente.
          → Ignorar la señal de peligro es el peor error.

        Args:
            accion_tsl:       Decision TSL tomada (TSL_MANTENER/ACERCAR_SUAVE/AGRESIVO)
            accion_cierre:    Cierre parcial ejecutado (CIERRE_0/25/50/100)
            incertidumbre:    Indice [0,1] en el momento de la decision
            pnl_resultado:    PnL neto del trade completo (% del capital)
            pnl_flotante_pre: PnL flotante que habia en el momento de decidir (% capital)
            razon_cierre:     Como termino el trade: "TP", "SL", "TSL", "MANUAL"

        Returns:
            reward: float en aprox. [-4, 3]
        """
        reward = 0.0
        cerro_parcial  = accion_cierre in (CIERRE_25PCT, CIERRE_50PCT, CIERRE_100PCT)
        acerco_tsl     = accion_tsl in (TSL_ACERCAR_SUAVE, TSL_ACERCAR_AGRESIVO)
        incert_alta    = incertidumbre >= INCERTIDUMBRE_ALTA
        incert_baja    = incertidumbre <= INCERTIDUMBRE_BAJA
        trade_perdedor = pnl_resultado < -0.005   # Perdio mas del 0.5%
        trade_ganador  = pnl_resultado > 0.005    # Gano mas del 0.5%

        # -----------------------------------------------------------------------
        # ESCENARIO 1: Premio Mayor — detecto peligro, aseguro, mercado colapso
        # -----------------------------------------------------------------------
        if incert_alta and cerro_parcial and trade_perdedor:
            # La IA acerto: habia incertidumbre, vendio parte, y el mercado bajo
            # La ganancia parcial asegurada amortiguo la perdida del resto
            fraccion_protegida = {CIERRE_25PCT: 0.25, CIERRE_50PCT: 0.5, CIERRE_100PCT: 1.0}.get(accion_cierre, 0)
            reward += REWARD_TSL_PREMIO_MAYOR * fraccion_protegida
            # Bonus adicional si ademas acerco el TSL
            if acerco_tsl:
                reward += 0.5

        # -----------------------------------------------------------------------
        # ESCENARIO 2: Premio Menor — mantuvo con ruido bajo, llego a TP
        # -----------------------------------------------------------------------
        elif incert_baja and not cerro_parcial and razon_cierre == "TP":
            reward += REWARD_TSL_PREMIO_MENOR
            # Bonus si mantuvo TSL a distancia prudente (no lo acerco bajo ruido)
            if accion_tsl == TSL_MANTENER:
                reward += 0.3

        # -----------------------------------------------------------------------
        # ESCENARIO 3: Castigo Oportunidad — cerro antes de tiempo, mercado siguio
        # -----------------------------------------------------------------------
        elif incert_baja and cerro_parcial and trade_ganador:
            # La IA vendio con incertidumbre baja y el mercado siguio en su favor
            # Se perdio la oportunidad de ganar el TP completo
            fraccion_perdida = {CIERRE_25PCT: 0.25, CIERRE_50PCT: 0.5, CIERRE_100PCT: 1.0}.get(accion_cierre, 0)
            ganancia_perdida = pnl_flotante_pre * fraccion_perdida
            # Penalizacion proporcional al potencial no capturado
            reward += REWARD_TSL_CASTIGO_OPT * (1 + abs(ganancia_perdida) * 5)

        # -----------------------------------------------------------------------
        # ESCENARIO 4: Castigo Letal — ignoro peligro, mercado revirtio completo
        # -----------------------------------------------------------------------
        elif incert_alta and not cerro_parcial and not acerco_tsl and trade_perdedor:
            # La IA vio alta incertidumbre pero no hizo nada → SL completo
            reward += REWARD_TSL_CASTIGO_LETAL
            # Penalizacion extra proporcional a la perdida
            reward += REWARD_TSL_CASTIGO_LETAL * min(abs(pnl_resultado) * 10, 2.0)

        # -----------------------------------------------------------------------
        # CASOS NEUTROS: situaciones intermedias
        # -----------------------------------------------------------------------
        else:
            # Acciones TSL en incertidumbre media: recompensa neutra levemente positiva
            # si el trade termino bien, levemente negativa si termino mal
            if trade_ganador:
                reward += 0.2
            elif trade_perdedor:
                reward -= 0.2

        # Penalizacion por acercamiento agresivo innecesario en mercado tranquilo
        # (puede producir salidas prematuras por volatilidad normal)
        if accion_tsl == TSL_ACERCAR_AGRESIVO and incert_baja and trade_perdedor:
            reward -= 0.5  # Se acerco demasiado, el ruido lo saco prematuramente

        return float(np.clip(reward, -8.0, 5.0))

    def get_metricas(self) -> dict:
        """
        Devuelve las metricas acumuladas del episodio actual.
        Usado por el entorno para el 'info' dict del step().
        """
        pnl_arr  = np.array(list(self._pnl_history)) if self._pnl_history else np.array([0.0])
        win_rate = float(np.mean(pnl_arr > 0)) if len(pnl_arr) > 0 else 0.0
        return {
            "reward_total":   round(self._total_reward, 4),
            "sharpe_rolling": round(self._calcular_sharpe_rolling(), 4),
            "win_rate":       round(win_rate, 4),
            "n_trades_eval":  len(self._pnl_history),
            "pasos":          self._pasos,
        }
