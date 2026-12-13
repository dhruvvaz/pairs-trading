"""Pairs trading research library.

Modules
-------
config      Pre-registered experiment parameters.
data        Stock universe and price download/caching.
stats       Hedge ratios, cointegration tests, Ornstein-Uhlenbeck fitting.
kalman      Kalman filter for a time-varying hedge ratio.
selection   Pair selection (cointegration, distance method, random control).
strategy    Z-score trading rules.
backtest    Converts target positions into daily P&L with costs.
walkforward Rolling formation/trading windows (out-of-sample evaluation).
metrics     Performance and significance statistics (Sharpe, PSR, DSR, ...).
"""
