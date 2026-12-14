"""Statistics for pairs: hedge ratios, cointegration, mean reversion.

Key ideas:

* Hedge ratio: how many dollars of stock X to short per dollar of stock Y so
  the combination ("spread") doesn't just follow the market.
* Cointegration (Engle & Granger 1987): two prices can each wander randomly
  while a combination of them stays tied to a fixed level. That combination
  is "stationary": it keeps coming back.
* Ornstein-Uhlenbeck (OU) process: dS = theta*(mu - S) dt + sigma dW.
  theta is the "spring strength"; the half-life ln(2)/theta says how many days
  it takes for a gap to shrink by half.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from statsmodels.tsa.stattools import coint


def ols_hedge_ratio(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Fit y = alpha + beta * x by least squares. Returns (alpha, beta)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    A = np.column_stack([np.ones_like(x), x])
    (alpha, beta), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(alpha), float(beta)


@dataclass(frozen=True)
class CointResult:
    y: str
    x: str
    pvalue: float      # conservative: the larger of the two orderings' p-values
    stat: float        # ADF statistic of the chosen ordering
    alpha: float
    beta: float


def engle_granger(log_a: np.ndarray, log_b: np.ndarray, name_a: str = "A",
                  name_b: str = "B") -> CointResult:
    """Two-step Engle-Granger cointegration test on log prices.

    The test result depends on which series is the dependent variable, so we
    run it both ways. We report the LARGER p-value (both orderings must agree)
    which is a valid, conservative p-value: P(max(p1, p2) <= a) <= a.
    The ordering with the more negative ADF statistic defines the hedge.
    """
    stat_ab, p_ab, _ = coint(log_a, log_b, trend="c", autolag="AIC")
    stat_ba, p_ba, _ = coint(log_b, log_a, trend="c", autolag="AIC")
    if stat_ab <= stat_ba:
        y_name, x_name, y, x, stat = name_a, name_b, log_a, log_b, stat_ab
    else:
        y_name, x_name, y, x, stat = name_b, name_a, log_b, log_a, stat_ba
    alpha, beta = ols_hedge_ratio(y, x)
    return CointResult(y_name, x_name, float(max(p_ab, p_ba)), float(stat),
                       alpha, beta)


@dataclass(frozen=True)
class OUParams:
    theta: float       # mean-reversion speed (per day)
    mu: float          # long-run level
    sigma: float       # volatility of the continuous process
    half_life: float   # ln(2)/theta, in days (inf if not mean reverting)


def fit_ou(spread: np.ndarray, dt: float = 1.0) -> OUParams:
    """Estimate OU parameters via its exact AR(1) discretisation.

    An OU process sampled every dt satisfies
        S[t] = c + phi * S[t-1] + eps,   phi = exp(-theta*dt),
        c = mu*(1-phi),  Var(eps) = sigma^2 * (1-phi^2) / (2*theta).
    So an ordinary regression of S[t] on S[t-1] recovers theta, mu, sigma.
    """
    s = np.asarray(spread, dtype=float)
    c, phi = ols_hedge_ratio(s[1:], s[:-1])
    resid = s[1:] - (c + phi * s[:-1])
    if not (0.0 < phi < 1.0):
        return OUParams(theta=0.0, mu=float(np.mean(s)),
                        sigma=float(np.std(resid)), half_life=math.inf)
    theta = -math.log(phi) / dt
    mu = c / (1.0 - phi)
    sigma = float(np.std(resid, ddof=2)) * math.sqrt(2.0 * theta / (1.0 - phi ** 2))
    return OUParams(theta=theta, mu=mu, sigma=sigma, half_life=math.log(2.0) / theta)


def half_life(spread: np.ndarray) -> float:
    """Days for a deviation of the spread to decay by half."""
    return fit_ou(spread).half_life


def market_beta(stock_returns, market_returns):
    """How much a stock tends to move when the market moves 1%.

    beta = cov(stock, market) / var(market)
    """
    beta = np.cov(stock_returns, market_returns)[0,1] / np.var(market_returns, ddof = 1)
    return beta


def beta_neutral_ratio(beta_y: float, beta_x: float, fallback, min_beta: float = 0.2):
    """Dollars of X per dollar of Y that make a pair market-neutral.

    A pair holding w_Y = 1/(1+k) of Y and w_X = -k/(1+k) of X has market beta
    (beta_y - k * beta_x) / (1 + k), which is zero when k = beta_y / beta_x.

    Only trusted when BOTH betas are clearly positive: a beta near zero makes
    k explode (e.g. -0.41 / -0.02 = 20.5, a one-stock bet), and betas of
    opposite sign make k negative, which would buy both stocks. In those
    cases return `fallback` (the usual hedge ratio).
    """
    if beta_y >= min_beta and beta_x >= min_beta:
        return beta_y / beta_x
    return fallback


def benjamini_hochberg(pvalues: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of discoveries controlling the false discovery rate at q.

    When you test hundreds of pairs, about 5% of truly unrelated pairs pass a
    5% test by luck. BH (Benjamini & Hochberg 1995) tells you how many of your
    "discoveries" you can trust collectively.
    """
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresholds = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresholds
    mask = np.zeros(m, dtype=bool)
    if passed.any():
        k = np.max(np.nonzero(passed)[0])
        mask[order[: k + 1]] = True
    return mask
