## Main results (pre-registered parameters)

| Metric | Distance (Gatev 2006) | Cointegration, static hedge | Cointegration, Kalman hedge | Cointegration + FDR filter | Random pairs (control) | S&P 500 (SPY) |
|---|---|---|---|---|---|---|
| Annual return | -0.61% | 1.03% | 0.99% | 0.14% | -0.98% | 12.41% |
| Annual volatility | 2.57% | 4.00% | 3.40% | 0.37% | 5.19% | 19.26% |
| Sharpe ratio (net) | -0.24 | 0.26 | 0.29 | 0.39 | -0.19 | 0.64 |
| Sharpe ratio (before costs) | -0.11 | 0.33 | 0.36 | 0.41 | -0.13 | — |
| Max drawdown | 17.1% | 10.5% | 10.9% | 0.8% | 21.7% | 55.2% |
| Newey-West t-stat | -1.14 | 1.41 | 1.54 | 2.06 | -0.99 | 3.40 |
| Prob. Sharpe > 0 (PSR) | 0.14 | 0.88 | 0.91 | 0.96 | 0.20 | 1.00 |
| Deflated Sharpe prob. (DSR) | 0.00 | 0.15 | 0.18 | 0.33 | 0.00 | — |
| Correlation to S&P 500 | 0.15 | 0.32 | 0.27 | 0.05 | 0.28 | — |
| Market-adjusted alpha / yr* | -0.86% | 0.20% | 0.39% | 0.13% | -1.90% | — |
| Alpha Newey-West t-stat* | -1.64 | 0.27 | 0.62 | 1.88 | -1.98 | — |
| Sharpe excluding 2008-09* | -0.16 | 0.08 | 0.14 | 0.41 | -0.33 | — |
| Annual cost drag | 0.33% | 0.28% | 0.24% | 0.01% | 0.29% | — |
| Trades | 514 | 441 | 426 | 12 | 426 | — |
| Win rate | 52.5% | 62.4% | 64.6% | 66.7% | 53.5% | — |
| Median holding (days) | 60 | 49 | 18 | 57 | 71 | — |
| Avg pairs traded / 10 slots | 10.0 | 7.3 | 7.3 | 0.2 | 10.0 | — |
| Sharpe 95% CI (bootstrap) | [-0.63, 0.14] | [-0.09, 0.59] | [-0.07, 0.65] | [0.04, 0.74] | [-0.55, 0.14] | — |

\* post-hoc analysis, added after seeing the first results.

## Extension: beta-neutral sizing (post-hoc)

| Metric | Cointegration, static hedge: original | beta-neutral | Cointegration, Kalman hedge: original | beta-neutral |
|---|---|---|---|---|
| Sharpe ratio (net) | 0.26 | 0.22 | 0.29 | 0.29 |
| Correlation to S&P 500 | 0.32 | 0.05 | 0.27 | 0.08 |
| Beta to S&P 500 | 0.067 | 0.009 | 0.048 | 0.012 |
| Market-adjusted alpha / yr | 0.20% | 0.61% | 0.39% | 0.66% |
| Alpha Newey-West t-stat | 0.27 | 0.98 | 0.62 | 1.22 |
| Sharpe excluding 2008-09 | 0.08 | 0.12 | 0.14 | 0.15 |
| Max drawdown | 10.5% | 7.3% | 10.9% | 9.1% |
| Deflated Sharpe prob. (DSR) | 0.15 | 0.12 | 0.18 | 0.19 |

Beta-neutral, all methods: Distance (Gatev 2006) Sharpe -0.28, corr 0.11, 88% of pairs sized beta-neutral; Cointegration, static hedge Sharpe 0.22, corr 0.05, 95% of pairs sized beta-neutral; Cointegration, Kalman hedge Sharpe 0.29, corr 0.08, 95% of pairs sized beta-neutral; Random pairs (control) Sharpe 0.06, corr 0.13, 96% of pairs sized beta-neutral

## Sharpe ratio vs trading cost (bp per side)

| Method | 0 bp | 2 bp | 5 bp | 10 bp | 20 bp |
|---|---|---|---|---|---|
| Distance (Gatev 2006) | -0.14 | -0.18 | -0.24 | -0.34 | -0.53 |
| Cointegration, static hedge | 0.31 | 0.29 | 0.26 | 0.20 | 0.10 |
| Cointegration, Kalman hedge | 0.35 | 0.33 | 0.29 | 0.23 | 0.11 |

## Kalman delta sensitivity

| delta | Net Sharpe | Gross Sharpe | Trades | Median hold (d) |
|---|---|---|---|---|
| 0.0001 | 0.30 | 0.31 | 23 | 3.0 |
| 1e-05 | 0.34 | 0.36 | 98 | 5.5 |
| 1e-06 | 0.36 | 0.41 | 265 | 10.0 |
| 1e-07 | 0.29 | 0.36 | 426 | 18.0 |
| 1e-08 | 0.21 | 0.29 | 478 | 31.0 |

## Sharpe by sub-period

| Period | Distance | Static | Kalman | Random |
|---|---|---|---|---|
| 2006-2012 | -0.19 | 0.53 | 0.46 | -0.18 |
| 2013-2019 | -0.29 | 0.04 | 0.52 | 0.09 |
| 2020-2026 | -0.26 | 0.13 | 0.10 | -0.41 |

## Annual returns

| Year | Distance | Static | Kalman | Random | SPY |
|---|---|---|---|---|---|
| 2006 | 0.7% | 0.5% | 0.2% | -3.7% | 15.8% |
| 2007 | -0.7% | -1.3% | -0.6% | -4.7% | 5.1% |
| 2008 | -4.8% | 8.6% | 9.0% | -1.8% | -36.8% |
| 2009 | -0.7% | 7.5% | 3.6% | 8.0% | 26.4% |
| 2010 | -0.6% | 0.6% | -1.2% | -2.1% | 15.1% |
| 2011 | 1.8% | -1.2% | 0.9% | -0.5% | 1.9% |
| 2012 | 1.0% | 1.8% | 0.4% | -3.8% | 16.0% |
| 2013 | -0.9% | 2.4% | 1.1% | -2.6% | 32.3% |
| 2014 | -1.8% | -1.2% | 0.5% | 0.9% | 13.5% |
| 2015 | -0.2% | -0.5% | 0.8% | 3.9% | 1.2% |
| 2016 | -0.4% | -1.1% | 1.0% | -1.5% | 12.0% |
| 2017 | -0.4% | 1.5% | 0.2% | -4.3% | 21.7% |
| 2018 | 0.9% | 0.2% | 1.5% | 2.5% | -4.6% |
| 2019 | -0.9% | -0.6% | 0.2% | 3.1% | 31.2% |
| 2020 | 1.4% | -1.8% | -2.0% | -4.6% | 18.3% |
| 2021 | -0.2% | -1.6% | -1.7% | -4.8% | 28.7% |
| 2022 | -2.0% | 2.9% | 0.9% | -2.6% | -18.2% |
| 2023 | -2.1% | -0.6% | -0.2% | 1.5% | 26.2% |
| 2024 | -4.5% | 2.1% | -0.2% | -1.6% | 24.9% |
| 2025 | -0.4% | -1.9% | -0.1% | -2.1% | 17.7% |
| 2026 | 2.0% | 4.2% | 5.5% | -0.8% | 9.6% |

## Robustness grid (net Sharpe; entry x exit x top-N)

| Method | min | median | max | share > 0 |
|---|---|---|---|---|
| Distance (Gatev 2006) | -0.24 | -0.14 | -0.03 | 0% |
| Cointegration, Kalman hedge | 0.13 | 0.28 | 0.42 | 100% |
| Cointegration, static hedge | 0.17 | 0.27 | 0.35 | 100% |

Total trials counted for the Deflated Sharpe Ratio: 62. Expected best annualised Sharpe from 62 zero-skill trials: 0.48.

## Does cointegration persist out of sample?

- Selected pairs still cointegrated (p<0.05) in the next 6 months: 6.4% (n=299)
- Random same-sector pairs cointegrated in the same 6 months: 6.7%

## Selection diagnostics (averages over windows)

- Pairs tested per window: 222
- Pairs with p<0.05: 9.4 (expected by luck alone: 11.1)
- Pairs surviving Benjamini-Hochberg FDR control: 0.2
- Windows where zero pairs survive FDR control: 35 of 41
- Pairs selected for trading: 7.3 of 10 slots
- Median half-life of selected pairs: 6.4 days

Most frequently selected pairs: ED/AEP (5), WFC/BAC (4), DUK/ED (4), XEL/DUK (4), ORCL/AAPL (4), SO/ED (4), EMR/HON (3), KMB/GIS (3), D/XEL (3), COP/HAL (3)
