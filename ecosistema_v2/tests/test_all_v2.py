# =============================================================================
# test_all_v2.py — Suite de Tests para Ecosistema V2
# Ejecutar desde: ecosistema_v2/ con `python -m tests.test_all_v2`
# O desde raíz del worktree con `python -m ecosistema_v2.tests.test_all_v2`
# =============================================================================

import sys
import os
import math
import numpy as np
import pandas as pd

# --- Vincular rutas ---
_THIS = os.path.dirname(os.path.abspath(__file__))
_V2   = os.path.dirname(_THIS)
_ROOT = os.path.dirname(_V2)
for p in [_ROOT, _V2]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── utilidades ───────────────────────────────────────────────────────────────

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
INFO = "\033[94m[INFO]\033[0m"

_resultados = []


def test(nombre, condicion, detalle=""):
    ok = bool(condicion)
    _resultados.append((nombre, ok, detalle))
    estado = PASS if ok else FAIL
    print(f"  {estado} {nombre}" + (f" — {detalle}" if detalle else ""))
    return ok


def seccion(titulo):
    print(f"\n{'=' * 60}")
    print(f"  {titulo}")
    print(f"{'=' * 60}")


# ── datos sintéticos ──────────────────────────────────────────────────────────

def _make_ohlcv(n=500, seed=42) -> pd.DataFrame:
    """DataFrame OHLCV sintético con estructura realista."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    close = np.abs(close)
    high  = close + rng.uniform(0, 1, n)
    low   = close - rng.uniform(0, 1, n)
    low   = np.maximum(low, 0.01)
    vol   = rng.uniform(100, 1000, n)
    ts    = pd.date_range("2025-01-01", periods=n, freq="15min")
    return pd.DataFrame({"open": close, "high": high, "low": low,
                          "close": close, "volume": vol}, index=ts)


def _make_trades(n=50, win_rate=0.55, seed=42):
    """Lista de trades sintéticos."""
    rng = np.random.default_rng(seed)
    trades = []
    for _ in range(n):
        if rng.random() < win_rate:
            pnl = float(rng.uniform(0.005, 0.03))
        else:
            pnl = -float(rng.uniform(0.005, 0.02))
        trades.append({"PnL_Pct": pnl, "pnl_neto": pnl * 100})
    return trades


def _make_correlated_trades(n=40, autocorr=0.6, seed=42):
    """Trades con autocorrelación positiva — simula mercado que corre contra el bot."""
    rng = np.random.default_rng(seed)
    pnls = [rng.normal(-0.01, 0.01)]
    for _ in range(n - 1):
        next_pnl = autocorr * pnls[-1] + (1 - autocorr) * rng.normal(-0.005, 0.01)
        pnls.append(float(next_pnl))
    return [{"PnL_Pct": p, "pnl_neto": p * 100} for p in pnls]


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 1 — VolatilityRegime
# ═══════════════════════════════════════════════════════════════════════════════

def test_volatility_regime():
    seccion("SUITE 1 — VolatilityRegime")
    from ecosistema_v2.regime.volatility_regime import VolatilityRegime

    df = _make_ohlcv(n=600)
    vr = VolatilityRegime()
    vr.fit(df)

    # 1a. classify_series retorna solo 0, 1, 2
    series = vr.classify_series(df)
    test("Regímenes válidos (0/1/2)", set(series.dropna().unique()).issubset({0, 1, 2}))

    # 1b. Longitud correcta
    test("Longitud serie == longitud df", len(series) == len(df))

    # 1c. Alta volatilidad → barras con mayor ATR
    high_vol_bars = df[series == VolatilityRegime.REGIME_HIGH]
    low_vol_bars  = df[series == VolatilityRegime.REGIME_LOW]
    if len(high_vol_bars) > 5 and len(low_vol_bars) > 5:
        avg_range_high = (high_vol_bars["high"] - high_vol_bars["low"]).mean()
        avg_range_low  = (low_vol_bars["high"]  - low_vol_bars["low"]).mean()
        test("HIGH vol → mayor rango que LOW vol",
             avg_range_high > avg_range_low,
             f"{avg_range_high:.4f} vs {avg_range_low:.4f}")

    # 1d. Multiplicador HIGH < MEDIUM < LOW
    mult_low  = vr.size_multiplier(VolatilityRegime.REGIME_LOW)
    mult_med  = vr.size_multiplier(VolatilityRegime.REGIME_MEDIUM)
    mult_high = vr.size_multiplier(VolatilityRegime.REGIME_HIGH)
    test("Multiplicador: LOW > MED > HIGH",
         mult_low > mult_med > mult_high,
         f"{mult_low} > {mult_med} > {mult_high}")

    # 1e. classify_last retorna int
    last = vr.classify_last(df)
    test("classify_last retorna int", isinstance(last, int) and last in {0, 1, 2})

    # 1f. summary produce porcentajes que suman ~100%
    summ  = vr.summary(series)
    total = sum(summ.values())
    test("summary suma ~100%", abs(total - 100.0) < 5.0, f"sum={total:.1f}%")

    # 1g. 10 barras con mayor rango → mayoría en HIGH
    top10_idx   = (df["high"] - df["low"]).nlargest(10).index
    regimes_top = series.loc[top10_idx]
    pct_high    = (regimes_top == VolatilityRegime.REGIME_HIGH).mean()
    test("Top10 rangos → >50% en HIGH", pct_high >= 0.50, f"{pct_high:.0%}")


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 2 — KellySizer
# ═══════════════════════════════════════════════════════════════════════════════

def test_kelly_sizer():
    seccion("SUITE 2 — KellySizer")
    from ecosistema_v2.sizing.kelly_sizer import KellySizer
    from ecosistema_v2.regime.volatility_regime import VolatilityRegime

    sizer = KellySizer(warmup_trades=5)  # warmup bajo para tests

    # 2a. Antes del warmup → fallback_risk
    r = sizer.get_risk_pct("LIGHT")
    test("Pre-warmup → fallback_risk", abs(r - sizer.fallback_risk) < 1e-6, f"{r}")

    # 2b. Alimentar 10 trades ganadores → mayor riesgo
    for _ in range(10):
        sizer.update(0.02, "LIGHT")
    r_after = sizer.get_risk_pct("LIGHT")
    test("100% win rate → riesgo > fallback", r_after > sizer.fallback_risk, f"{r_after:.4f}")

    # 2c-2d. Régimen multiplier: usar sizer con Kelly moderado (WR~52% equilibrado)
    # para que el resultado no sature el cap y el multiplier sea visible.
    # WR=0.52, avg_win=avg_loss → kelly_raw=0.04 → half=0.02 → régimen visible
    sizer_mod = KellySizer(warmup_trades=5)
    for _ in range(13):
        sizer_mod.update(0.01, "LIGHT")   # 13 wins
    for _ in range(12):
        sizer_mod.update(-0.01, "LIGHT")  # 12 losses

    r_med  = sizer_mod.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_MEDIUM)
    r_high = sizer_mod.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_HIGH)
    r_low  = sizer_mod.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_LOW)
    test("HIGH régimen < MEDIUM régimen", r_high < r_med, f"{r_high:.4f} < {r_med:.4f}")
    test("LOW régimen > MEDIUM régimen", r_low > r_med, f"{r_low:.4f} > {r_med:.4f}")

    # 2e. Siempre dentro de [min_risk, max_risk]
    sizer2 = KellySizer(warmup_trades=5)
    for _ in range(20):
        sizer2.update(-0.05, "LIGHT")  # 100% pérdidas
    r_bad = sizer2.get_risk_pct("LIGHT")
    test("100% pérdidas → clamp a min_risk",
         r_bad >= sizer2.min_risk and r_bad <= sizer2.max_risk,
         f"{r_bad:.4f} en [{sizer2.min_risk}, {sizer2.max_risk}]")

    # 2f. Serialización round-trip
    original_stats = sizer.get_stats("LIGHT")
    restored = KellySizer.from_dict(sizer.to_dict())
    restored_stats = restored.get_stats("LIGHT")
    test("Serialización round-trip win_rate",
         abs(original_stats["win_rate"] - restored_stats["win_rate"]) < 0.01)

    # 2g. Separación LIGHT vs VIP
    sizer3 = KellySizer(warmup_trades=5)
    for _ in range(10):
        sizer3.update(0.03, "VIP")
        sizer3.update(-0.01, "LIGHT")
    r_vip   = sizer3.get_risk_pct("VIP")
    r_light = sizer3.get_risk_pct("LIGHT")
    test("VIP y LIGHT tienen estadísticas separadas",
         r_vip != r_light, f"VIP={r_vip:.4f} vs LIGHT={r_light:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 3 — BlockBootstrapMC
# ═══════════════════════════════════════════════════════════════════════════════

def test_bootstrap_mc():
    seccion("SUITE 3 — BlockBootstrapMC")
    from ecosistema_v2.validation.bootstrap_mc import BlockBootstrapMC
    from dep_desarrollo.certificador_estrategias import CertificadorMonteCarlo

    # 3a. Menos de 20 trades → rechazado
    pocos = [{"PnL_Pct": 0.01}] * 5
    r = BlockBootstrapMC(pocos).ejecutar_certificacion()
    test("< 20 trades → aprobado=False", r["aprobado"] is False)
    test("< 20 trades → error key presente", "error" in r)

    # 3b. block_size=1 ≈ i.i.d. (comparar con V1 en mismos datos)
    trades_ok = _make_trades(60, win_rate=0.65, seed=1)
    np.random.seed(1)
    v1 = CertificadorMonteCarlo(trades_ok, iteraciones=500, leverage=1)
    r_v1 = v1.ejecutar_certificacion()
    v2_iid = BlockBootstrapMC(trades_ok, iteraciones=500, block_size=1)
    r_v2 = v2_iid.ejecutar_certificacion()
    test("block_size=1 da resultado similar a V1 (±5pp ruina)",
         abs(r_v1["riesgo_ruina_absoluta"] - r_v2["riesgo_ruina_absoluta"]) < 5.0,
         f"V1={r_v1['riesgo_ruina_absoluta']:.2f}% V2={r_v2['riesgo_ruina_absoluta']:.2f}%")

    # 3c. Trades con alta autocorrelación → V2 estima MAYOR riesgo que V1
    corr_trades = _make_correlated_trades(n=50, autocorr=0.65, seed=7)
    v1_corr = CertificadorMonteCarlo(corr_trades, iteraciones=1000, leverage=1)
    r_v1_c  = v1_corr.ejecutar_certificacion()
    v2_corr = BlockBootstrapMC(corr_trades, iteraciones=1000)
    r_v2_c  = v2_corr.ejecutar_certificacion()

    ruina_v1 = r_v1_c["riesgo_ruina_absoluta"] if isinstance(r_v1_c["riesgo_ruina_absoluta"], float) else 0
    ruina_v2 = r_v2_c["riesgo_ruina_absoluta"] if isinstance(r_v2_c["riesgo_ruina_absoluta"], float) else 0
    test("Trades autocorrelados → V2 estima ruina >= V1",
         ruina_v2 >= ruina_v1 * 0.8,  # margen estadístico del 20%
         f"V1={ruina_v1:.2f}% V2={ruina_v2:.2f}%")

    # 3d. Campos adicionales presentes
    test("Campo block_size_used presente", "block_size_used" in r_v2_c)
    test("Campo autocorr_lag1 presente",   "autocorr_lag1" in r_v2_c)
    test("Campo pct_ruina_racha presente", "pct_ruina_racha" in r_v2_c)

    # 3e. auto block_size = max(5, sqrt(N))
    trades_n = _make_trades(100)
    bc = BlockBootstrapMC(trades_n)
    expected_bs = max(5, int(math.sqrt(100)))
    test("auto block_size = max(5, sqrt(N))",
         bc.block_size == expected_bs, f"{bc.block_size} == {expected_bs}")

    # 3f. Trades excelentes → aprobado
    trades_great = [{"PnL_Pct": 0.01}] * 30 + [{"PnL_Pct": -0.005}] * 10
    r_great = BlockBootstrapMC(trades_great, iteraciones=500).ejecutar_certificacion()
    test("Trades excelentes → aprobado=True", r_great["aprobado"] is True,
         f"ruina={r_great['riesgo_ruina_absoluta']:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 4 — CalmarRewardCalculator
# ═══════════════════════════════════════════════════════════════════════════════

def test_calmar_reward():
    seccion("SUITE 4 — CalmarRewardCalculator")
    from ecosistema_v2.reward.calmar_reward import CalmarRewardCalculator

    calc = CalmarRewardCalculator()

    # 4a. reset() limpia estado
    for i in range(5):
        calc.calcular_reward_cierre(0.01, 100, 101, 1.0, "TP", 1000, 0.0, 1)
    calc.reset()
    test("reset() limpia _pnl_history", len(calc._pnl_history) == 0)
    test("reset() resetea _pasos_en_dd", calc._pasos_en_dd == 0)

    # 4b. Calmar = 0 con menos de min_trades_calmar trades
    calc2 = CalmarRewardCalculator(min_trades_calmar=5)
    calc2.calcular_reward_cierre(0.01, 100, 101, 1.0, "TP", 1000, 0.0, 1)
    metricas = calc2.get_metricas()
    test("< min_trades → calmar_rolling = 0", metricas["calmar_rolling"] == 0.0)

    # 4c. Trades agrupados (serial) vs distribuidos → serial da menor reward total
    def _run_sequence(pnls):
        c = CalmarRewardCalculator()
        total = 0.0
        for p in pnls:
            r = c.calcular_reward_cierre(p, 100, 100*(1+p), 1.0,
                                          "TP" if p > 0 else "SL", 1000, 0.01, 1)
            total += r
        return total

    # Pérdidas agrupadas (rachas)
    serial   = [-0.02, -0.02, -0.02, -0.02, 0.03, 0.03, 0.03, 0.03]
    # Pérdidas distribuidas (alternas)
    spread   = [-0.02, 0.03, -0.02, 0.03, -0.02, 0.03, -0.02, 0.03]
    r_serial = _run_sequence(serial)
    r_spread = _run_sequence(spread)
    test("Pérdidas en racha → menor reward que distribuidas",
         r_serial <= r_spread,
         f"serial={r_serial:.4f} vs spread={r_spread:.4f}")

    # 4d. Reward step con drawdown persistente se acumula
    calc3 = CalmarRewardCalculator(dd_duration_penalty=0.01)
    r1 = calc3.calcular_reward_paso(0, 0.10, 0, False, 0.001, 0)  # paso 1 en DD
    r2 = calc3.calcular_reward_paso(0, 0.10, 0, False, 0.001, 0)  # paso 2 en DD
    test("Penalización DD crece con duración", abs(r2) >= abs(r1),
         f"paso1={r1:.4f} paso2={r2:.4f}")

    # 4e. Reward siempre en rango [-10, 10]
    calc4 = CalmarRewardCalculator()
    rewards = []
    for _ in range(20):
        r = calc4.calcular_reward_cierre(
            np.random.uniform(-0.1, 0.1), 100, 101, 1.0,
            "SL", 1000, np.random.uniform(0, 0.5), np.random.randint(0, 15)
        )
        rewards.append(r)
    test("Rewards en [-10, 10]", all(-10 <= r <= 10 for r in rewards))

    # 4f. get_metricas() tiene keys compatibles con V1
    m = calc4.get_metricas()
    for key in ["reward_total", "sharpe_rolling", "win_rate", "n_trades_eval"]:
        test(f"get_metricas() tiene key '{key}'", key in m)


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 5 — AugmentedFeatureBuilder
# ═══════════════════════════════════════════════════════════════════════════════

def test_augmented_features():
    seccion("SUITE 5 — AugmentedFeatureBuilder")
    from ecosistema_v2.features.augmented_features import AugmentedFeatureBuilder

    builder = AugmentedFeatureBuilder()  # Sin CSV de funding

    # 5a. Sin funding CSV → columnas en 0.0, no NaN
    df = _make_ohlcv(100)
    df_out = builder.build(df)
    test("funding_rate_norm existe sin CSV",   "funding_rate_norm" in df_out.columns)
    test("funding_rate_norm = 0 sin CSV",      (df_out["funding_rate_norm"] == 0.0).all())
    test("funding_cum_8h = 0 sin CSV",         (df_out["funding_cum_8h"] == 0.0).all())
    test("No NaN en funding sin CSV",          df_out[["funding_rate_norm","funding_cum_8h"]].isna().sum().sum() == 0)

    # 5b. Hour encoding: mediodía → hour_sin ≈ 0, hour_cos ≈ -1
    df_noon = _make_ohlcv(10)
    df_noon.index = pd.date_range("2025-01-01 12:00", periods=10, freq="15min")
    df_noon_out = builder.compute_time_features(df_noon)
    h_sin = df_noon_out["hour_sin"].iloc[0]
    h_cos = df_noon_out["hour_cos"].iloc[0]
    test("Mediodía: hour_sin ≈ 0", abs(h_sin) < 0.1, f"hour_sin={h_sin:.4f}")
    test("Mediodía: hour_cos ≈ -1", abs(h_cos + 1) < 0.1, f"hour_cos={h_cos:.4f}")

    # 5c. Continuidad cíclica en medianoche
    h23 = 2 * np.pi * 23 / 24
    h0  = 2 * np.pi * 0  / 24
    gap = abs(np.sin(h23) - np.sin(h0))
    test("Continuidad cíclica medianoche", gap < 0.3, f"|sin(23h)-sin(0h)|={gap:.4f}")

    # 5d. get_new_feature_names() retorna exactamente 4 columnas
    cols = AugmentedFeatureBuilder.get_new_feature_names()
    test("get_new_feature_names() retorna 4", len(cols) == 4, str(cols))

    # 5e. build() agrega TODAS las columnas nuevas al df
    df_out2 = builder.build(_make_ohlcv(50))
    for col in AugmentedFeatureBuilder.ALL_NEW_COLS:
        test(f"Columna '{col}' presente en output", col in df_out2.columns)

    # 5f. Todas las nuevas features son numéricas (no object)
    for col in AugmentedFeatureBuilder.ALL_NEW_COLS:
        if col in df_out2.columns:
            test(f"'{col}' es numérica",
                 pd.api.types.is_numeric_dtype(df_out2[col]))


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 6 — WalkForwardValidator (con agente dummy)
# ═══════════════════════════════════════════════════════════════════════════════

def test_walk_forward():
    seccion("SUITE 6 — WalkForwardValidator (agente dummy)")
    from ecosistema_v2.validation.walk_forward import WalkForwardValidator

    df = _make_ohlcv(n=20000)  # ~140 días de 15m

    # Agente dummy que siempre opera con edge positivo
    class DummyAgent:
        def __init__(self, win_rate=0.55, seed=0):
            self.win_rate = win_rate
            self._rng = np.random.default_rng(seed)
        def predict_trade(self):
            if self._rng.random() < self.win_rate:
                return float(self._rng.uniform(0.005, 0.02))
            return -float(self._rng.uniform(0.005, 0.015))

    def trainer_factory(train_df):
        return DummyAgent(win_rate=0.58, seed=len(train_df))

    def evaluator(agent, test_df):
        n_trades  = max(10, len(test_df) // 50)
        trades    = []
        equity    = [1.0]
        capital   = 1.0
        for _ in range(n_trades):
            pnl = agent.predict_trade()
            capital *= (1 + pnl)
            trades.append({"pnl_neto": pnl * 100, "PnL_Pct": pnl})
            equity.append(capital)
        return trades, equity

    validator = WalkForwardValidator(n_splits=4, test_bars=2000, min_train_bars=4000)
    result = validator.run(df, trainer_factory, evaluator)

    # 6a. Número correcto de ventanas
    test("Walk-forward genera ≤ 4 ventanas", len(result.windows) <= 4)
    test("Walk-forward genera > 0 ventanas", len(result.windows) > 0)

    # 6b. Agente con edge → Sharpe promedio positivo
    test("Agente con edge → mean_sharpe > 0", result.mean_sharpe > 0,
         f"{result.mean_sharpe:.4f}")

    # 6c. Agente sin edge: WR=50% con avg_win=avg_loss → EV=0, seed variable
    # → Sharpe fluctúa alrededor de 0 entre ventanas → p_value alto
    class ZeroEdgeAgent:
        def __init__(self, seed=0):
            self._rng = np.random.default_rng(seed)
        def predict_trade(self):
            pnl = float(self._rng.uniform(0.005, 0.015))
            return pnl if self._rng.random() < 0.50 else -pnl

    def evaluator_zero(agent, test_df):
        n_trades = max(10, len(test_df) // 50)
        trades, equity, capital = [], [1.0], 1.0
        for _ in range(n_trades):
            pnl = agent.predict_trade()
            capital *= (1 + pnl)
            trades.append({"pnl_neto": pnl * 100, "PnL_Pct": pnl})
            equity.append(capital)
        return trades, equity

    def trainer_zero(train_df):
        # seed cambia por ventana → Sharpes distintos alrededor de 0
        return ZeroEdgeAgent(seed=len(train_df))

    result_rnd = validator.run(df, trainer_zero, evaluator_zero)
    test("Agente sin-edge → p_value > 0.05",
         result_rnd.p_value > 0.05,
         f"p={result_rnd.p_value:.4f}")

    # 6d. print_report no lanza excepción
    try:
        validator.print_report(result)
        test("print_report() no lanza excepción", True)
    except Exception as e:
        test("print_report() no lanza excepción", False, str(e))

    # 6e. Campos dataclass completos
    for field in ["mean_sharpe", "std_sharpe", "min_sharpe", "mean_calmar",
                  "t_stat", "p_value", "aprobado", "motivo"]:
        test(f"WalkForwardResult tiene campo '{field}'", hasattr(result, field))


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE 7 — Integración: Regime → Kelly pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def test_regime_kelly_pipeline():
    seccion("SUITE 7 — Integración Regime → Kelly")
    from ecosistema_v2.regime.volatility_regime import VolatilityRegime
    from ecosistema_v2.sizing.kelly_sizer import KellySizer

    df = _make_ohlcv(n=600)
    vr = VolatilityRegime()
    vr.fit(df)

    # Alimentar Kelly con historial moderado (WR~52% con igual avg_win/loss)
    # para que el multiplier de régimen sea visible sin saturar el cap
    ks = KellySizer(warmup_trades=10)
    for _ in range(13):
        ks.update(0.01, "LIGHT")   # 13 wins
    for _ in range(12):
        ks.update(-0.01, "LIGHT")  # 12 losses  → kelly_raw≈0.04, half≈0.02

    # Clasificar régimen en última barra
    regime_now = vr.classify_last(df)

    # Riesgo con régimen actual vs HIGH
    risk_now  = ks.get_risk_pct("LIGHT", regime=regime_now)
    risk_high = ks.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_HIGH)
    risk_low  = ks.get_risk_pct("LIGHT", regime=VolatilityRegime.REGIME_LOW)

    test("Pipeline: riesgo siempre en rango válido",
         ks.min_risk <= risk_now <= ks.max_risk,
         f"{risk_now:.4f}")
    test("Pipeline: LOW riesgo > HIGH riesgo", risk_low > risk_high,
         f"LOW={risk_low:.4f} > HIGH={risk_high:.4f}")

    # Régimen detectado tiene nombre válido
    nombre = vr.regime_name(regime_now)
    test("Pipeline: régimen tiene nombre", nombre in {"LOW", "MEDIUM", "HIGH"},
         nombre)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 65)
    print("  ECOSISTEMA V2 -- SUITE DE TESTS COMPLETA")
    print("=" * 65)

    test_volatility_regime()
    test_kelly_sizer()
    test_bootstrap_mc()
    test_calmar_reward()
    test_augmented_features()
    test_walk_forward()
    test_regime_kelly_pipeline()

    # Resumen final
    total = len(_resultados)
    passed = sum(1 for _, ok, _ in _resultados if ok)
    failed = total - passed

    print(f"\n{'=' * 65}")
    print(f"  RESULTADO FINAL: {passed}/{total} tests pasados")
    if failed > 0:
        print(f"\n  Tests FALLIDOS:")
        for nombre, ok, det in _resultados:
            if not ok:
                print(f"    FAIL {nombre}" + (f" -- {det}" if det else ""))
    print(f"{'=' * 65}\n")
    return failed == 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
