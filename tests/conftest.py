import numpy as np
import pandas as pd
import pytest


def simulate_cointegrated(n=600, beta=1.3, theta=0.1, sigma_s=0.01, seed=0):
    """log X is a random walk; log Y = beta * log X + OU spread."""
    rng = np.random.default_rng(seed)
    lx = 4.0 + np.cumsum(rng.normal(0, 0.015, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = s[t - 1] - theta * s[t - 1] + rng.normal(0, sigma_s)
    ly = 0.2 + beta * lx + s
    return ly, lx, s


@pytest.fixture
def synthetic_prices():
    """A tiny 2-sector universe: one cointegrated pair per sector + noise stocks."""
    rng = np.random.default_rng(42)
    n = 900
    idx = pd.bdate_range("2015-01-01", periods=n)
    cols = {}
    ly, lx, _ = simulate_cointegrated(n, beta=1.0, seed=1)
    cols["A1"], cols["A2"] = np.exp(ly), np.exp(lx)
    cols["A3"] = np.exp(4 + np.cumsum(rng.normal(0, 0.015, n)))
    ly, lx, _ = simulate_cointegrated(n, beta=0.8, seed=2)
    cols["B1"], cols["B2"] = np.exp(ly), np.exp(lx)
    cols["B3"] = np.exp(4 + np.cumsum(rng.normal(0, 0.015, n)))
    universe = {"a": ["A1", "A2", "A3"], "b": ["B1", "B2", "B3"]}
    return pd.DataFrame(cols, index=idx), universe
