import math

import numpy as np
import pytest

from pairs import metrics as m


def test_max_drawdown_hand_example():
    # wealth: 1.1, 0.55, 0.66 -> peak 1.1, trough 0.55 -> 50%
    assert m.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(0.5)


def test_sharpe_scaling():
    r = np.array([0.01, -0.005, 0.002, 0.004])
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert m.sharpe(r) == pytest.approx(expected)


def test_newey_west_equals_plain_t_without_lags():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 1000)
    plain = r.mean() / (r.std(ddof=0) / math.sqrt(r.size))
    assert m.newey_west_tstat(r, lags=0) == pytest.approx(plain)


def test_psr_is_half_at_the_benchmark():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 2000)
    sr = r.mean() / r.std(ddof=1)
    assert m.probabilistic_sharpe(r, sr_benchmark=sr) == pytest.approx(0.5)


def test_psr_high_for_strong_strategy_low_for_noise():
    rng = np.random.default_rng(2)
    assert m.probabilistic_sharpe(rng.normal(0.002, 0.01, 2000)) > 0.99
    assert m.probabilistic_sharpe(rng.normal(-0.001, 0.01, 2000)) < 0.1


def test_deflated_sharpe_falls_as_more_trials_are_tried():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0006, 0.01, 2500)
    few = rng.normal(0, 0.01, 5)
    many = rng.normal(0, 0.01, 500)
    assert m.deflated_sharpe(r, many) < m.deflated_sharpe(r, few)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0005, 0.01, 1500)
    lo, hi = m.stationary_bootstrap_sharpe(r, n_boot=300, seed=1)
    assert lo < m.sharpe(r) < hi


def test_summarize_market_beta():
    rng = np.random.default_rng(5)
    mkt = rng.normal(0, 0.01, 3000)
    r = 0.5 * mkt + rng.normal(0, 0.002, 3000)
    s = m.summarize(r, mkt)
    assert s["beta_to_market"] == pytest.approx(0.5, abs=0.02)
