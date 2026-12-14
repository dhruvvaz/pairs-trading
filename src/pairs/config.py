"""Experiment parameters.

These were fixed BEFORE running any backtest, using standard values from the
literature (Gatev, Goetzmann & Rouwenhorst 2006; Vidyamurthy 2004; Chan 2013).
They are deliberately NOT tuned on results. The parameter grid in
scripts/run_experiment.py is a robustness check only, and every grid point is
counted as a "trial" when computing the Deflated Sharpe Ratio.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Data range
    start: str = "2005-01-01"
    end: str = "2026-12-01"

    # Walk-forward windows (in trading days). 252 ~ 1 year, 126 ~ 6 months.
    formation_days: int = 252
    trading_days: int = 126

    # Pair selection
    top_n: int = 10                 # pair "slots" per trading window
    max_pvalue: float = 0.05        # cointegration p-value cut-off
    min_half_life: float = 2.0      # days; faster than this is likely noise
    max_half_life: float = 63.0     # days; slower than ~1 quarter won't revert in time
    fdr_q: float = 0.05             # Benjamini-Hochberg false-discovery-rate level

    # Trading rule (z-score thresholds)
    entry_z: float = 2.0
    exit_z: float = 0.0
    stop_z: float | None = None

    # Kalman filter: how fast the hedge ratio is allowed to drift.
    # Chan (2013) uses 1e-4, but on RAW prices. On LOG prices that makes the
    # filter absorb ~64% of each day's surprise (memory ~1.6 days), so it would
    # "explain away" the very gap we want to trade. 1e-7 gives ~30 days of
    # memory, longer than a typical spread half-life. This was decided from the
    # filter's steady-state gain alone, before any backtest was run.
    # All of 1e-4..1e-8 are reported as robustness.
    kalman_delta: float = 1e-7

    # Position sizing. "hedge": legs sized by the price hedge ratio (original
    # study). "beta_neutral": legs sized so the pair's market beta is zero,
    # using betas to SPY estimated on the formation window (post-hoc
    # extension, added after the study found a 0.3 market correlation).
    sizing: str = "hedge"
    min_beta: float = 0.2

    # Execution and costs
    execution_lag: int = 1          # trade one day AFTER the signal (conservative)
    cost_bps: float = 5.0           # cost per side, in basis points of $ traded
    borrow_bps_annual: float = 25.0 # stock-borrow fee on the short leg, per year

    seed: int = 7
