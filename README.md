# Pairs Trading: A Walk-Forward Study

Statistical-arbitrage research on 64 U.S. large-cap stocks, 2006–2026. It compares the distance method of Gatev et al. (2006), Engle–Granger cointegration, and a Kalman-filter dynamic hedge ratio, against a random-pair control. Testing is strictly out of sample, with realistic costs and a correction for multiple testing.

**Read the full report: [RESEARCH.md](RESEARCH.md)**

## About this project

I'm Dhruv Vaz, an Industrial & Systems Engineering student at Georgia Tech with a minor in Computer Science.

What got me into markets is that a trade doesn't need a loser. Someone who needs to sell right now and someone who wants to buy can both come out ahead. Market makers get paid for making that possible, by always being ready to buy or sell. I think that's a really cool idea, and market making is the area I'm most excited about. And honestly, I also wanted to understand how people actually make money doing this.

So I wanted a project that would teach me how quant research really works, not just how to write a trading bot.

When I started, I didn't know what an order book was, and I'd only written a little C++. My first idea was a stock market predictor. But a lot of the predictors online report amazing accuracy that turns out to come from accidentally using future data. So I went the other way: take one well-studied strategy, pairs trading, and test it as carefully as I could, using the kind of statistical checks a real quant firm would use.

### How I built it

I built this with [Claude](https://claude.ai), Anthropic's AI assistant, and I want to be upfront about that. Claude wrote most of the code and tests, ran the experiments and drafted the report. My part was choosing the project and its direction, asking questions along the way, and now working through every piece until I can explain it myself and build on it. The point for me is understanding, so changes I make on my own will show up as separate commits.

### What surprised me

I expected to end up with a strategy that makes money. Instead, the most interesting result was seeing how easy it is to fool yourself:

- Of the 224 stock pairs tested in each window, fewer looked "statistically linked" than pure chance would produce.
- The strategy's small profit came mostly from ordinary stock-market exposure and the 2008 crash, not from the pairs themselves.
- With 59 settings tried, the best one would look good by luck alone, and the Deflated Sharpe Ratio showed by how much.

The biggest lesson for me: a backtest that looks profitable is the start of the question, not the answer.

### What I'm working on now

- The math underneath: cointegration, the Ornstein–Uhlenbeck process and Kalman filters
- The papers behind it, starting with Gatev, Goetzmann & Rouwenhorst (2006)
- My first change: sizing each side of a trade by its market beta, to remove the hidden market exposure the study found
- After that, I'd like to build a simple market-making simulator on a limit order book, since that's what got me interested in the first place

![Equity curves](results/figures/equity_curves.png)

## Key findings

| | Distance | Coint. static | Coint. Kalman | Random control |
|---|---|---|---|---|
| Net Sharpe | −0.24 | 0.26 | 0.29 | −0.19 |
| 95% CI | [−0.63, 0.14] | [−0.09, 0.59] | [−0.07, 0.65] | [−0.55, 0.14] |
| Deflated Sharpe (P[skill]) | 0.00 | 0.16 | 0.20 | 0.00 |
| Market-adjusted alpha / yr | −0.86% | 0.20% | 0.39% | −1.90% |

- **The distance method no longer works.** It was negative in all 18 parameter combinations.
- **Cointegration beats distance and random selection in every configuration**, but its profit is not statistically distinguishable from luck after accounting for 59 trials. Most of it comes from market exposure and the 2008 crisis.
- **Why:** one-year cointegration rarely persists. Selected pairs were still cointegrated over the next six months only 6.4% of the time, versus 6.7% for random pairs.

## What's inside

```
src/pairs/
  config.py       pre-registered parameters (fixed before any backtest)
  data.py         universe (8 sectors x 8 stocks) and Yahoo Finance download
  stats.py        OLS hedge ratio, Engle-Granger test, OU fit, Benjamini-Hochberg
  kalman.py       Kalman filter for a time-varying hedge ratio
  selection.py    cointegration / distance / random pair selection
  strategy.py     z-score state machine and position sizing
  backtest.py     P&L with execution lag, trading and borrow costs
  walkforward.py  rolling formation (1y) -> trading (6m) windows
  metrics.py      Sharpe, Newey-West t, stationary bootstrap, PSR, Deflated Sharpe
cpp/              the Kalman filter in C++ (~850x faster), unit tests, benchmark
tests/            40 pytest tests: math, no-look-ahead, costs, C++/Python parity
scripts/run_experiment.py   runs the whole study and writes results/
results/          tables.md, results.json, figures/
```

## Run it

```bash
pip install -r requirements.txt
```

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build && ./cpp/build/test_kalman
```

```bash
python -m pytest
```

```bash
python scripts/run_experiment.py
```

The experiment downloads about 20 years of daily prices (cached in `data/`) and takes about 3 minutes.

## Methodology at a glance

- **Walk-forward:** 41 windows. Pairs are selected on 252 days, then traded on the next 126 days, which the selection never saw.
- **Signals:** enter at |z| > 2, exit when z crosses 0, trade at the next day's close, hedge ratio locked at entry.
- **Costs:** 5 bp per side and 25 bp/yr borrow; sensitivity tested from 0 to 20 bp.
- **Statistics:** Newey–West t-stats, block-bootstrap confidence intervals, Probabilistic and Deflated Sharpe Ratios, Benjamini–Hochberg FDR control, and alpha relative to the S&P 500.
- **Verification:** tests check parameter recovery on simulated data, cointegration test size and power, end-to-end no-look-ahead for every strategy, exact cost accounting, and agreement between C++ and Python.

## Limitations

Survivorship bias (today's large caps), daily closing prices, daily rebalancing not charged, and a small hand-picked universe. See [RESEARCH.md §7](RESEARCH.md#7-limitations).
