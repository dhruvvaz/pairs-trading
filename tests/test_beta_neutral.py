"""Beta-neutral sizing: market_beta, the safeguard, and the end-to-end effect."""
import numpy as np
import pandas as pd
import pytest

from pairs.config import Config
from pairs.stats import beta_neutral_ratio, market_beta
from pairs.strategy import positions_to_weights
from pairs.walkforward import METHODS, build_selections, run_strategy


def test_market_beta_recovers_known_beta():
    rng = np.random.default_rng(0)
    mkt = rng.normal(0, 0.01, 5000)
    stock = 2.0 * mkt + rng.normal(0, 0.005, 5000)
    assert market_beta(stock, mkt) == pytest.approx(2.0, abs=0.03)


@pytest.mark.parametrize("by, bx, fallback, expected", [
    (1.51, 0.82, 1.0, 1.51 / 0.82),   # GS / JPM: normal case
    (-0.41, -0.02, 0.7, 0.7),         # ED / AEP: betas near zero -> fallback
    (0.5, -0.3, 1.2, 1.2),            # opposite signs -> fallback
    (0.5, 0.1, 1.2, 1.2),             # one beta too small -> fallback
])
def test_beta_neutral_ratio_cases(by, bx, fallback, expected):
    assert beta_neutral_ratio(by, bx, fallback) == pytest.approx(expected)


def test_beta_neutral_weights_have_zero_market_beta():
    by, bx = 1.51, 0.82
    k = beta_neutral_ratio(by, bx, fallback=1.0)
    w = positions_to_weights(np.array([1]), np.array([k]))[0]
    assert w[0] * by + w[1] * bx == pytest.approx(0.0, abs=1e-12)
    assert abs(w[0]) + abs(w[1]) == pytest.approx(1.0)   # still $1 gross


def _market_universe(n=900, seed=0):
    """Stocks driven by a common market factor with different betas, plus a
    planted cointegrated pair whose legs have very different betas."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    mkt = rng.normal(0.0004, 0.01, n)
    cols = {}
    common = np.cumsum(mkt * 1.0 + rng.normal(0, 0.008, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.normal(0, 0.008)
    cols["A1"] = np.exp(4 + common + spread)
    cols["A2"] = np.exp(4 + common)
    for name, b in [("A3", 1.6), ("B1", 0.6), ("B2", 1.4), ("B3", 1.0)]:
        cols[name] = np.exp(4 + np.cumsum(b * mkt + rng.normal(0, 0.012, n)))
    prices = pd.DataFrame(cols, index=idx)
    return prices, pd.Series(mkt, index=idx), {"a": ["A1", "A2", "A3"], "b": ["B1", "B2", "B3"]}


def test_beta_neutral_requires_market_returns():
    prices, _, universe = _market_universe()
    cfg = Config(top_n=2, sizing="beta_neutral")
    ws = build_selections(prices, universe, cfg)
    with pytest.raises(ValueError):
        run_strategy(prices, ws, "static", cfg, universe)


@pytest.mark.parametrize("method", METHODS)
def test_beta_neutral_has_no_look_ahead(method):
    prices, mkt, universe = _market_universe()
    cfg = Config(top_n=2, sizing="beta_neutral")
    ws = build_selections(prices, universe, cfg)
    base = run_strategy(prices, ws, method, cfg, universe, market_returns=mkt).net
    k = ws[0].trading[60]
    shocked_p, shocked_m = prices.copy(), mkt.copy()
    shocked_p.loc[k:] *= 1.3
    shocked_m.loc[k:] += 0.05
    ws2 = build_selections(shocked_p, universe, cfg)
    alt = run_strategy(shocked_p, ws2, method, cfg, universe, market_returns=shocked_m).net
    pd.testing.assert_series_equal(base.loc[:k].iloc[:-1], alt.loc[:k].iloc[:-1])


def test_beta_neutral_lowers_market_exposure():
    """On data where pair legs have different betas, beta-neutral sizing should
    make the strategy's returns much less sensitive to the market."""
    betas = {}
    for sizing in ("hedge", "beta_neutral"):
        rs = []
        for seed in range(6):
            prices, mkt, universe = _market_universe(seed=seed)
            cfg = Config(top_n=2, sizing=sizing, cost_bps=0, borrow_bps_annual=0)
            ws = build_selections(prices, universe, cfg)
            res = run_strategy(prices, ws, "random", cfg, universe, market_returns=mkt)
            m = mkt.reindex(res.net.index).to_numpy()
            active = res.net.to_numpy() != 0
            rs.append(abs(market_beta(res.net.to_numpy()[active], m[active])))
        betas[sizing] = np.mean(rs)
    assert betas["beta_neutral"] < 0.5 * betas["hedge"]
