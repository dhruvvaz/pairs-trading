import numpy as np

from pairs.kalman import kalman_hedge


def test_converges_to_constant_hedge_ratio():
    rng = np.random.default_rng(0)
    x = 4 + np.cumsum(rng.normal(0, 0.02, 2000))
    y = 1.5 * x + 0.2 + rng.normal(0, 0.01, 2000)
    kf = kalman_hedge(y, x, delta=1e-7, obs_var=1e-4)
    assert abs(kf.beta[-1] - 1.5) < 0.05
    assert abs(kf.alpha[-1] - 0.2) < 0.2


def test_tracks_slowly_changing_hedge_ratio():
    rng = np.random.default_rng(1)
    n = 3000
    true_beta = 1.0 + 0.3 * np.sin(np.linspace(0, 2 * np.pi, n))
    x = 4 + np.cumsum(rng.normal(0, 0.02, n))
    y = true_beta * x + rng.normal(0, 0.01, n)
    kf = kalman_hedge(y, x, delta=1e-5, obs_var=1e-4)
    err = np.abs(kf.beta[500:] - true_beta[500:])
    assert np.median(err) < 0.05


def test_zscores_are_standardised_when_model_is_true():
    rng = np.random.default_rng(2)
    x = 4 + np.cumsum(rng.normal(0, 0.02, 5000))
    y = 0.9 * x + rng.normal(0, 0.01, 5000)
    z = kalman_hedge(y, x, delta=1e-8, obs_var=1e-4, init_beta=0.9).zscore[200:]
    assert abs(np.mean(z)) < 0.1
    assert 0.9 < np.std(z) < 1.1


def test_no_look_ahead():
    """Output at time t must not change if data after t is changed."""
    rng = np.random.default_rng(3)
    x = 4 + np.cumsum(rng.normal(0, 0.02, 300))
    y = 1.2 * x + rng.normal(0, 0.01, 300)
    a = kalman_hedge(y, x)
    y2, x2 = y.copy(), x.copy()
    y2[200:] += 5.0
    x2[200:] -= 3.0
    b = kalman_hedge(y2, x2)
    np.testing.assert_array_equal(a.beta[:200], b.beta[:200])
    np.testing.assert_array_equal(a.zscore[:200], b.zscore[:200])
