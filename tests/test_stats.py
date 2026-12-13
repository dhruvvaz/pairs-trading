import math

import numpy as np

from pairs.stats import benjamini_hochberg, engle_granger, fit_ou, ols_hedge_ratio
from conftest import simulate_cointegrated


def test_ols_recovers_exact_line():
    x = np.linspace(0, 10, 50)
    alpha, beta = ols_hedge_ratio(3.0 + 2.5 * x, x)
    assert math.isclose(alpha, 3.0, abs_tol=1e-10)
    assert math.isclose(beta, 2.5, abs_tol=1e-10)


def test_ou_fit_recovers_known_parameters():
    rng = np.random.default_rng(0)
    theta, mu, sigma, n = 0.1, 0.5, 0.02, 20_000
    phi = math.exp(-theta)
    sd = sigma * math.sqrt((1 - phi ** 2) / (2 * theta))
    s = np.empty(n)
    s[0] = mu
    for t in range(1, n):
        s[t] = mu + phi * (s[t - 1] - mu) + rng.normal(0, sd)
    p = fit_ou(s)
    assert abs(p.theta - theta) / theta < 0.1
    assert abs(p.mu - mu) < 0.01
    assert abs(p.sigma - sigma) / sigma < 0.05
    assert abs(p.half_life - math.log(2) / theta) < 1.0


def test_random_walk_is_not_mean_reverting():
    rng = np.random.default_rng(1)
    s = np.cumsum(rng.normal(size=5000))
    assert fit_ou(s).half_life > 200


def test_engle_granger_detects_cointegration_and_hedge_ratio():
    ly, lx, _ = simulate_cointegrated(n=500, beta=1.3, seed=3)
    res = engle_granger(ly, lx, "Y", "X")
    assert res.pvalue < 0.01
    if res.y == "Y":
        assert abs(res.beta - 1.3) < 0.1


def test_engle_granger_false_positive_rate_is_controlled():
    """Independent random walks should pass a 5% test at most ~5% of the time.

    This checks that the conservative max-p rule really is a valid test.
    """
    rng = np.random.default_rng(4)
    n_trials, hits = 200, 0
    for _ in range(n_trials):
        a = np.cumsum(rng.normal(size=252))
        b = np.cumsum(rng.normal(size=252))
        hits += engle_granger(a, b).pvalue < 0.05
    assert hits / n_trials <= 0.08


def test_engle_granger_power_on_cointegrated_pairs():
    """With one year of data and a 7-day half-life, the conservative test
    detects a TRUE relationship only ~78% of the time (measured: 39/50).
    Short samples make cointegration hard to see -- noted in RESEARCH.md."""
    hits = sum(engle_granger(*simulate_cointegrated(n=252, seed=s)[:2]).pvalue < 0.05
               for s in range(50))
    assert hits / 50 >= 0.7


def test_benjamini_hochberg_textbook_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    mask = benjamini_hochberg(p, 0.05)
    # thresholds q*k/m: .005 .01 .015 .02 .025 ... -> only the first two pass
    assert mask.tolist() == [True, True] + [False] * 8


def test_benjamini_hochberg_all_null_rarely_discovers():
    rng = np.random.default_rng(5)
    discoveries = sum(benjamini_hochberg(rng.uniform(size=100), 0.05).any()
                      for _ in range(200))
    assert discoveries / 200 <= 0.1   # FWER under the full null equals q
