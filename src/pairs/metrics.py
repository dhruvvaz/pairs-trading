"""Performance and statistical-significance measures.

The question is not "did it make money?" but "how sure can we be that it
wasn't luck?" Main tools:

* Sharpe ratio: return per unit of risk (annualised).
* Newey-West t-statistic: is the mean daily return different from zero,
  allowing for returns that are correlated from one day to the next?
* Stationary block bootstrap (Politis & Romano 1994): resample blocks of days
  to get a confidence interval for the Sharpe ratio.
* Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012): probability the
  true Sharpe exceeds a benchmark, correcting for skew and fat tails.
* Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): the same, but the
  benchmark is raised to what the BEST of N random strategies would show,
  correcting for having tried many parameter combinations.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def annual_return(r: np.ndarray) -> float:
    return float(np.mean(r) * TRADING_DAYS)


def annual_vol(r: np.ndarray) -> float:
    return float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS))


def sharpe(r: np.ndarray, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(r, dtype=float)
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd * math.sqrt(periods)) if sd > 0 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    """Largest peak-to-trough fall in compounded wealth, as a positive fraction."""
    wealth = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.max(1.0 - wealth / peak)) if wealth.size else 0.0


def newey_west_tstat(r: np.ndarray, lags: int | None = None) -> float:
    """t-stat of the mean with Newey-West (Bartlett kernel) standard errors."""
    r = np.asarray(r, dtype=float)
    n = r.size
    if lags is None:
        lags = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    u = r - r.mean()
    lrv = np.dot(u, u) / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * np.dot(u[k:], u[:-k]) / n
    se = math.sqrt(lrv / n)
    return float(r.mean() / se) if se > 0 else 0.0


def stationary_bootstrap_sharpe(r: np.ndarray, n_boot: int = 2000,
                                mean_block: int = 20, seed: int = 0,
                                ci: float = 0.95) -> tuple[float, float]:
    """Confidence interval for the annualised Sharpe via the stationary bootstrap."""
    r = np.asarray(r, dtype=float)
    n = r.size
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    out = np.empty(n_boot)
    t = np.arange(n)
    for b in range(n_boot):
        # Each day starts a new block with probability p; otherwise it continues
        # the previous block (wrapping around the end of the sample).
        new_block = rng.random(n) < p
        new_block[0] = True
        starts = rng.integers(n, size=n)
        last_start = np.maximum.accumulate(np.where(new_block, t, 0))
        idx = (starts[last_start] + (t - last_start)) % n
        out[b] = sharpe(r[idx])
    lo, hi = np.quantile(out, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR: P(true per-period Sharpe > sr_benchmark). Inputs are per-period (daily)."""
    r = np.asarray(r, dtype=float)
    n = r.size
    sr = np.mean(r) / np.std(r, ddof=1)
    skew = sps.skew(r)
    kurt = sps.kurtosis(r, fisher=False)   # 3 for a normal distribution
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    return float(sps.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(trial_sharpes: np.ndarray) -> float:
    """Expected maximum per-period Sharpe among N trials if all had zero true skill."""
    s = np.asarray(trial_sharpes, dtype=float)
    n = s.size
    if n < 2:
        return 0.0
    sd = np.std(s, ddof=1)
    return float(sd * ((1 - EULER_GAMMA) * sps.norm.ppf(1 - 1.0 / n)
                       + EULER_GAMMA * sps.norm.ppf(1 - 1.0 / (n * math.e))))


def deflated_sharpe(r: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """DSR: PSR against the luck-adjusted benchmark from all trials tried."""
    return probabilistic_sharpe(r, sr_benchmark=expected_max_sharpe(trial_sharpes))


def summarize(r: np.ndarray, market: np.ndarray | None = None) -> dict:
    r = np.asarray(r, dtype=float)
    out = {
        "annual_return": annual_return(r),
        "annual_vol": annual_vol(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "newey_west_t": newey_west_tstat(r),
        "psr_vs_0": probabilistic_sharpe(r),
        "skew": float(sps.skew(r)),
        "days": int(r.size),
    }
    if market is not None:
        m = np.asarray(market, dtype=float)
        out["corr_to_market"] = float(np.corrcoef(r, m)[0, 1])
        out["beta_to_market"] = float(np.cov(r, m)[0, 1] / np.var(m, ddof=1))
    return out
