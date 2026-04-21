# =============================================================================
# walk_forward.py — Validación Walk-Forward Expanding Window
# Produce métricas out-of-sample reales, detecta overfitting in-sample.
# =============================================================================

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, List, Optional
from scipy import stats as scipy_stats

from ecosistema_v2.config_v2 import (
    WF_N_SPLITS, WF_TEST_BARS, WF_MIN_TRAIN_BARS,
    WF_MIN_SHARPE_WINDOW, WF_PVALUE_THRESHOLD,
)


@dataclass
class WindowResult:
    """Resultado de una ventana individual de walk-forward."""
    window_idx:   int
    train_bars:   int
    test_bars:    int
    n_trades:     int
    sharpe:       float
    calmar:       float
    max_dd:       float
    win_rate:     float
    total_pnl:    float
    equity_curve: List[float] = field(default_factory=list)


@dataclass
class WalkForwardResult:
    """Resultado agregado de todas las ventanas."""
    windows:      List[WindowResult]
    mean_sharpe:  float
    std_sharpe:   float
    min_sharpe:   float
    mean_calmar:  float
    mean_max_dd:  float
    n_profitable: int
    t_stat:       float
    p_value:      float
    aprobado:     bool
    motivo:       str


class WalkForwardValidator:
    """
    Validación expanding-window walk-forward para modelos de trading.

    Esquema (ejemplo 6 splits):
        |------ train_0 ------|test_0|
        |-------- train_1 --------|test_1|
        |---------- train_2 ----------|test_2|
        ...

    Cada ventana test es ESTRICTAMENTE posterior a todos los datos de entrenamiento.
    El modelo NO ve datos futuros durante el entrenamiento de cada split.
    """

    def __init__(self,
                 n_splits:        int = WF_N_SPLITS,
                 test_bars:       int = WF_TEST_BARS,
                 min_train_bars:  int = WF_MIN_TRAIN_BARS,
                 min_sharpe:      float = WF_MIN_SHARPE_WINDOW,
                 pvalue_threshold: float = WF_PVALUE_THRESHOLD):
        self.n_splits         = n_splits
        self.test_bars        = test_bars
        self.min_train_bars   = min_train_bars
        self.min_sharpe       = min_sharpe
        self.pvalue_threshold = pvalue_threshold

    # ------------------------------------------------------------------
    def _split_data(self, df: pd.DataFrame):
        """
        Genera (train_df, test_df) para cada split expanding-window.
        Yields: (window_idx, train_df, test_df)
        """
        total = len(df)
        # Primera ventana de test comienza en min_train_bars
        test_start = self.min_train_bars

        for i in range(self.n_splits):
            test_end = test_start + self.test_bars
            if test_end > total:
                break

            train_df = df.iloc[:test_start].copy()
            test_df  = df.iloc[test_start:test_end].copy()

            yield i, train_df, test_df
            test_start = test_end  # Siguiente ventana empieza donde termina la anterior

    def _compute_metrics(self, trades: list, equity_curve: list) -> dict:
        """Calcula Sharpe, Calmar, max DD y win rate de un conjunto de trades."""
        if not trades:
            return {"sharpe": 0.0, "calmar": 0.0, "max_dd": 0.0,
                    "win_rate": 0.0, "total_pnl": 0.0}

        pnls    = np.array([t.get("pnl_neto", t.get("PnL_Pct", 0.0)) for t in trades])
        total   = float(np.sum(pnls))
        win_r   = float(np.mean(pnls > 0))
        std     = float(np.std(pnls))

        # Sharpe anualizado (proxy: 252 * 8 trades/día)
        sharpe = float(np.mean(pnls) / (std + 1e-8) * np.sqrt(252 * 8))

        # Calmar = retorno anualizado / max DD
        if len(equity_curve) > 1:
            eq    = np.array(equity_curve)
            peaks = np.maximum.accumulate(eq)
            peaks[peaks < 1e-9] = 1e-9
            max_dd = float(np.max((peaks - eq) / peaks))
        else:
            max_dd = 0.0

        calmar = (total / max(max_dd, 1e-4)) if max_dd > 0 else (total / 1e-4)

        return {
            "sharpe":    round(sharpe, 4),
            "calmar":    round(calmar, 4),
            "max_dd":    round(max_dd, 4),
            "win_rate":  round(win_r, 4),
            "total_pnl": round(total, 6),
        }

    def run(self,
            df: pd.DataFrame,
            trainer_factory: Callable,
            evaluator: Callable) -> WalkForwardResult:
        """
        Ejecuta la validación walk-forward completa.

        Args:
            df:              DataFrame completo (15m OHLCV + features)
            trainer_factory: fn(train_df) -> agent_object
                             Entrena el agente sobre los datos de entrenamiento.
            evaluator:       fn(agent, test_df) -> (trades_list, equity_curve)
                             Evalúa el agente sobre los datos de test.
                             trades: list de dicts con key "pnl_neto"
                             equity_curve: list de floats (capital en cada paso)

        Returns:
            WalkForwardResult con métricas por ventana y agregadas.
        """
        window_results = []

        for i, train_df, test_df in self._split_data(df):
            print(f"[WalkForward] Ventana {i+1}/{self.n_splits} — "
                  f"train={len(train_df)} barras, test={len(test_df)} barras")

            try:
                agent  = trainer_factory(train_df)
                trades, equity = evaluator(agent, test_df)
                metrics = self._compute_metrics(trades, equity)

                wr = WindowResult(
                    window_idx   = i,
                    train_bars   = len(train_df),
                    test_bars    = len(test_df),
                    n_trades     = len(trades),
                    sharpe       = metrics["sharpe"],
                    calmar       = metrics["calmar"],
                    max_dd       = metrics["max_dd"],
                    win_rate     = metrics["win_rate"],
                    total_pnl    = metrics["total_pnl"],
                    equity_curve = equity[:100],  # Guardar primeros 100 pts
                )
                window_results.append(wr)
                print(f"  → Sharpe={wr.sharpe:.3f} | Calmar={wr.calmar:.3f} | "
                      f"MaxDD={wr.max_dd:.2%} | Trades={wr.n_trades}")

            except Exception as e:
                print(f"  [ERROR] Ventana {i}: {e}")

        return self._aggregate(window_results)

    def _aggregate(self, windows: List[WindowResult]) -> WalkForwardResult:
        """Agrega resultados de todas las ventanas y calcula significancia estadística."""
        if not windows:
            return WalkForwardResult(
                windows=[], mean_sharpe=0.0, std_sharpe=0.0, min_sharpe=0.0,
                mean_calmar=0.0, mean_max_dd=0.0, n_profitable=0,
                t_stat=0.0, p_value=1.0, aprobado=False,
                motivo="Sin ventanas válidas"
            )

        sharpes = [w.sharpe for w in windows]
        calmars = [w.calmar for w in windows]
        dds     = [w.max_dd for w in windows]

        mean_s  = float(np.mean(sharpes))
        std_s   = float(np.std(sharpes))
        min_s   = float(np.min(sharpes))
        mean_c  = float(np.mean(calmars))
        mean_dd = float(np.mean(dds))
        n_profit = sum(1 for s in sharpes if s > 0)

        # T-test: H0 = media del Sharpe es <= 0 (sin edge)
        if len(sharpes) >= 2:
            t_stat, p_val_two = scipy_stats.ttest_1samp(sharpes, 0.0)
            p_value = float(p_val_two / 2)  # One-sided
        else:
            t_stat  = 0.0
            p_value = 1.0

        # Criterios de aprobación
        motivos = []
        if min_s < self.min_sharpe:
            motivos.append(f"min_sharpe={min_s:.3f}<{self.min_sharpe}")
        if p_value > self.pvalue_threshold:
            motivos.append(f"p_value={p_value:.3f}>{self.pvalue_threshold}")
        if n_profit < len(windows) // 2:
            motivos.append(f"solo {n_profit}/{len(windows)} ventanas rentables")

        aprobado = len(motivos) == 0
        motivo   = "APROBADO" if aprobado else " | ".join(motivos)

        return WalkForwardResult(
            windows      = windows,
            mean_sharpe  = round(mean_s, 4),
            std_sharpe   = round(std_s, 4),
            min_sharpe   = round(min_s, 4),
            mean_calmar  = round(mean_c, 4),
            mean_max_dd  = round(mean_dd, 4),
            n_profitable = n_profit,
            t_stat       = round(t_stat, 4),
            p_value      = round(p_value, 4),
            aprobado     = aprobado,
            motivo       = motivo,
        )

    def print_report(self, result: WalkForwardResult) -> None:
        """Imprime reporte formateado."""
        print("\n" + "=" * 65)
        print("  WALK-FORWARD VALIDATION REPORT")
        print("=" * 65)
        print(f"  Ventanas evaluadas: {len(result.windows)}")
        print(f"  Ventanas rentables: {result.n_profitable}/{len(result.windows)}")
        print(f"  Sharpe promedio:    {result.mean_sharpe:.4f} ± {result.std_sharpe:.4f}")
        print(f"  Sharpe mínimo:      {result.min_sharpe:.4f}")
        print(f"  Calmar promedio:    {result.mean_calmar:.4f}")
        print(f"  Max DD promedio:    {result.mean_max_dd:.2%}")
        print(f"  T-stat / p-value:   {result.t_stat:.3f} / {result.p_value:.4f}")
        print(f"  Estado: {'✔ ' + result.motivo if result.aprobado else '✘ ' + result.motivo}")
        print("=" * 65)
        print(f"  {'Win':>4} | {'Sharpe':>8} | {'Calmar':>8} | {'MaxDD':>7} | {'Trades':>6}")
        print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}")
        for w in result.windows:
            print(f"  {w.window_idx:>4} | {w.sharpe:>8.4f} | {w.calmar:>8.4f} | "
                  f"{w.max_dd:>6.2%} | {w.n_trades:>6}")
        print("=" * 65 + "\n")
