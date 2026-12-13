"""The C++ Kalman filter must reproduce the Python one exactly.

Build first:  cmake -S cpp -B cpp/build && cmake --build cpp/build
(Skipped automatically if the binary has not been built.)
"""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pairs.kalman import kalman_hedge

BIN = Path(__file__).resolve().parents[1] / "cpp" / "build" / "kalman_cli"


@pytest.mark.skipif(not BIN.exists(), reason="C++ binary not built")
@pytest.mark.parametrize("delta", [1e-4, 1e-7])
def test_cpp_matches_python(delta):
    rng = np.random.default_rng(0)
    x = 4 + np.cumsum(rng.normal(0, 0.02, 2000))
    y = 1.1 * x + 0.3 + rng.normal(0, 0.01, 2000)
    params = dict(delta=delta, obs_var=1e-3, init_beta=1.0, init_alpha=0.0, init_cov=1e-2)
    py = kalman_hedge(y, x, **params)
    stdin = "\n".join(f"{a:.17g},{b:.17g}" for a, b in zip(y, x))
    res = subprocess.run([str(BIN), *(repr(v) for v in params.values())], input=stdin,
                         capture_output=True, text=True, check=True)
    cpp = np.loadtxt(res.stdout.splitlines(), delimiter=",")
    np.testing.assert_allclose(cpp[:, 0], py.beta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cpp[:, 1], py.alpha, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cpp[:, 2], py.innovation, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(cpp[:, 3], py.innovation_var, rtol=1e-10)
