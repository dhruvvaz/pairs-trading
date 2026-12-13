"""Kalman filter for a time-varying hedge ratio.

Model (a "state-space" model):
    hidden state     s_t = [beta_t, alpha_t]   (hedge ratio and intercept)
    state evolution  s_t = s_{t-1} + w_t,      w_t ~ N(0, Q)   (random walk)
    observation      y_t = beta_t * x_t + alpha_t + v_t,   v_t ~ N(0, R)

Each day the filter
  1. PREDICTS today's y from yesterday's estimate of (beta, alpha),
  2. measures the surprise (the "innovation") e_t = y_t - prediction,
  3. UPDATES (beta, alpha) a little toward whatever explains today's data.

The innovation divided by its predicted standard deviation, e_t / sqrt(S_t),
is a z-score built only from information available at time t, so it can be
traded without look-ahead. Q = delta/(1-delta) * I follows Chan (2013):
small delta means beta drifts slowly.

A C++ implementation of the same recursion lives in cpp/kalman.hpp; the test
suite checks that both produce identical numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanResult:
    beta: np.ndarray        # filtered hedge ratio after seeing day t
    alpha: np.ndarray       # filtered intercept after seeing day t
    innovation: np.ndarray  # e_t = y_t - prediction made BEFORE seeing day t
    innovation_var: np.ndarray  # S_t, the predicted variance of e_t

    @property
    def zscore(self) -> np.ndarray:
        return self.innovation / np.sqrt(self.innovation_var)


def kalman_hedge(y: np.ndarray, x: np.ndarray, delta: float = 1e-4,
                 obs_var: float = 1e-3, init_beta: float = 0.0,
                 init_alpha: float = 0.0, init_cov: float = 1.0) -> KalmanResult:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    Q = (delta / (1.0 - delta)) * np.eye(2)
    R = float(obs_var)

    state = np.array([init_beta, init_alpha], dtype=float)
    P = init_cov * np.eye(2)

    beta = np.empty(n)
    alpha = np.empty(n)
    innov = np.empty(n)
    innov_var = np.empty(n)

    for t in range(n):
        # 1. Predict: random-walk state, so the mean is unchanged and
        #    uncertainty grows by Q.
        P = P + Q
        H = np.array([x[t], 1.0])
        y_hat = H @ state
        # 2. Innovation and its variance
        e = y[t] - y_hat
        S = H @ P @ H + R
        # 3. Update
        K = (P @ H) / S                  # Kalman gain
        state = state + K * e
        P = P - np.outer(K, H) @ P
        P = 0.5 * (P + P.T)              # keep symmetric (numerical hygiene)

        beta[t], alpha[t] = state
        innov[t] = e
        innov_var[t] = S

    return KalmanResult(beta, alpha, innov, innov_var)
