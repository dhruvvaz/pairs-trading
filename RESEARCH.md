# Does Pairs Trading Still Work? A Walk-Forward Study of Distance, Cointegration and Kalman-Filter Methods on U.S. Large Caps, 2006–2026

*This study was built with Claude, Anthropic's AI assistant, as a learning project. See the [README](README.md#how-i-built-it) for how the work was split.*

## Abstract

We test three well-known pairs-trading methods on 64 large U.S. stocks in 8 sectors. The out-of-sample period runs from January 2006 to July 2026. The methods are the distance method of Gatev, Goetzmann & Rouwenhorst (2006), Engle–Granger cointegration with a fixed hedge ratio, and cointegration with a hedge ratio updated daily by a Kalman filter. A random-pair control is included as a fourth strategy. All parameters were fixed from the literature before any backtest was run. Selection uses only past data, positions are opened one day after the signal, and returns are net of trading and borrowing costs.

**Findings:**

1. **The distance method lost money**, before and after costs (net Sharpe −0.24). It was negative in all 18 parameter combinations tried. This agrees with published evidence that its profits have faded.
2. **Both cointegration strategies were profitable** (net Sharpe 0.26 static, 0.29 Kalman) and beat the random control in every parameter combination. **But neither result is statistically significant.** The bootstrap confidence intervals include zero. The Deflated Sharpe Ratio, which adjusts for the 62 configurations tried, gives only a 15–18% probability of real skill. The best of 62 zero-skill strategies would be expected to reach a Sharpe of 0.48 by luck alone.
3. **Much of the profit comes from one crisis, and the trades carry hidden market exposure.** The strategies are 0.27–0.32 correlated with the S&P 500. Excluding 2008–09, the Sharpe falls to 0.08–0.14, and about 84% of the static strategy's trade profit came from bank pairs. Subtracting the market exposure after the fact leaves an alpha of only 0.2–0.4% per year. But sizing each trade to be market-neutral from the start (an extension, §5.9) cuts the market correlation to 0.05–0.08 while keeping most of the Sharpe (0.22 and 0.29), so market exposure was not the main source of profit. The result is still not statistically significant.
4. **Cointegration found in one year rarely holds in the next six months.** Each window had fewer significant pairs (9.4 on average) than chance alone predicts (11.1). Only 6.4% of selected pairs were still cointegrated over the next six months, versus 6.7% of random same-sector pairs. Spreads with an estimated half-life of 6.4 days took a median 49 days to close out of sample.

The conclusion is a careful negative: **with daily data, standard methods and realistic costs, there is no reliable evidence of a market-neutral edge in large-cap U.S. pairs trading over the last 20 years.** The rest of this report explains how we reached that conclusion and why each safeguard mattered.

---

## 1. Introduction

Pairs trading is one of the oldest quantitative strategies. Find two stocks whose prices move together, wait for them to drift apart, then buy the cheap one and short the expensive one, betting the gap will close. Because one stock is held long and the other short, the position should be roughly protected from moves in the overall market ("market-neutral").

The idea is simple, but testing it honestly is hard. There are three common ways a backtest can mislead:

- **Look-ahead bias:** using information that wasn't available at the time, for example choosing pairs based on how they behaved during the test period.
- **Selection bias (multiple testing):** test 224 pairs and about 11 will look "significant" at the 5% level by luck alone. Likewise, try 62 parameter settings and the best will look good by luck.
- **Ignored frictions:** trading costs and the cost of borrowing shares to short them.

This project is built around avoiding all three. The main questions:

- **Q1.** Does the classic distance method still make money after costs?
- **Q2.** Does cointegration-based selection do better than distance-based and random selection?
- **Q3.** Does letting the hedge ratio change over time (Kalman filter) help?
- **Q4.** Are any profits statistically real once multiple testing and market exposure are accounted for?

## 2. Background and literature

**The distance method.** Gatev, Goetzmann & Rouwenhorst (2006) rescale each stock's price to start at $1 and pair each stock with the one whose path stays closest. They open a trade when the gap exceeds two standard deviations of its past values and close it when the prices cross. They report annualised excess returns of up to about 11% over 1962–2002. Do & Faff (2010) find that this profitability declined substantially in later years. Krauss (2017) surveys the wider literature.

**Cointegration.** Engle & Granger (1987) formalised the idea that two non-stationary series can share a common stochastic trend. Each wanders like a random walk, but a linear combination *y − βx* is stationary, meaning it keeps returning to a fixed level. Their two-step test regresses *y* on *x*, then applies a Dickey–Fuller (1979) unit-root test to the residual. p-values use MacKinnon's (2010) critical values, which account for β being estimated. Vidyamurthy (2004) applies this directly to pairs trading.

**Mean-reversion dynamics.** A stationary spread is often modelled as an Ornstein–Uhlenbeck process (Uhlenbeck & Ornstein 1930), *dS = θ(μ − S)dt + σdW*. Its half-life, ln 2 / θ, says how quickly gaps close. Elliott, van der Hoek & Malcolm (2005) model pairs as a mean-reverting process observed with noise, and Avellaneda & Lee (2010) apply OU models to statistical arbitrage on U.S. stocks.

**Time-varying hedge ratios.** The relationship between two companies changes over time. A Kalman filter (Kalman 1960) treats β as a hidden quantity that drifts slowly and updates its estimate each day. Chan (2013) popularised this approach for pairs trading.

**Evaluation.** Harvey, Liu & Zhu (2016) argue that with so many strategies tested, the usual t > 2 bar is far too low. Bailey & López de Prado (2012, 2014) introduced the Probabilistic Sharpe Ratio and the Deflated Sharpe Ratio, which correct for non-normal returns and for the number of strategies tried. Lo (2002) derives the sampling error of Sharpe ratios. López de Prado (2018) covers backtest overfitting in general.

## 3. Data

- **Source:** daily split- and dividend-adjusted closing prices from Yahoo Finance (via `yfinance`), from 3 Jan 2005 to 30 Nov 2026 (5,512 trading days). S&P 500 ETF (SPY) as the market benchmark.
- **Universe:** 64 large-cap stocks, 8 from each of 8 sectors: consumer staples, energy, banks, technology, utilities, retail, healthcare and industrials. Pairs are formed only within a sector (28 per sector, 224 in total), because companies with the same economic drivers are the ones expected to move together.
- **Missing data:** a stock is eligible in a window only if it has prices for the whole window. Only Dollar General (DG, listed Nov 2009) joins late.

## 4. Methodology

### 4.1 Walk-forward design

The sample is split into **41 rolling windows**. Each has a 252-day (about 1-year) *formation* period followed by a 126-day (about 6-month) *trading* period. Pairs, hedge ratios and spread statistics are estimated on the formation period only. The trading period is then traded "blind", the window moves forward 126 days, and the process repeats. Trading periods do not overlap, so together they form one continuous out-of-sample return series from 3 Jan 2006 to 17 Jul 2026.

### 4.2 Pair selection (formation data only)

| Method | Selection rule |
|---|---|
| **Distance** | Rescale prices to 1 at the start of formation. Rank pairs by the sum of squared differences and take the closest 10. |
| **Cointegration** | Engle–Granger test on log prices, run with each stock as *y* in turn. To be conservative, we report the **larger** of the two p-values, which is still a valid p-value because P(max(p₁,p₂) ≤ a) ≤ a. Keep pairs with p < 0.05, a positive hedge ratio, and an OU half-life between 2 and 63 days. Take up to 10 with the lowest p-values. |
| **Cointegration + FDR** | As above, but a pair must also survive Benjamini–Hochberg false-discovery-rate control at q = 0.05 across all 224 tests. |
| **Random (control)** | 10 random same-sector pairs, traded exactly like the static cointegration strategy. |

### 4.3 Trading signals

For a pair (Y, X), the spread is *s = log Y − β log X − α*, and the z-score is *(s − mean)/std* using formation-period statistics.

- **Enter** when |z| > 2: buy the spread if z < −2, sell it if z > +2.
- **Exit** when z crosses back through 0.
- **Close** all positions at the end of each trading period.
- **Kalman variant:** the state *(β, α)* follows a random walk and is updated daily from log prices. The filter is started from the formation-period regression and warmed up over the formation period. The signal is the filter's standardised one-step-ahead prediction error *e_t / √S_t*, which uses only information up to day *t*.
- **Hedge ratio locked at entry:** once a trade is open, its β stays fixed until it closes.
- **Position size:** each pair holds $1 gross: *1/(1+|β|)* in Y and *β/(1+|β|)* in X, on opposite sides.

### 4.4 Execution and costs

- A signal computed at the close of day *t* is traded at the close of day *t+1*. This is Gatev et al.'s "wait one day" rule. It avoids trading on prices that may reflect a temporary bid–ask bounce.
- **Trading cost:** 5 basis points (0.05%) per side on every dollar traded. That's a reasonable all-in cost (commission, half the bid–ask spread, market impact) for liquid large caps. Results for 0–20 bp are in §5.4.
- **Borrow cost:** 0.25% per year on the short leg.
- **Return on committed capital:** each window has 10 equal pair "slots". Unused slots earn zero but still count in the denominator, following Gatev et al. This is conservative.

### 4.5 Statistical evaluation

| Tool | Question it answers |
|---|---|
| Newey–West t-statistic | Is the average daily return different from zero, allowing for correlation between days? |
| Stationary bootstrap 95% CI (Politis & Romano 1994; 2,000 samples, mean block 20 days) | How uncertain is the Sharpe ratio? |
| Probabilistic Sharpe Ratio (PSR) | What is the probability the true Sharpe is above 0, allowing for skew and fat tails? |
| Deflated Sharpe Ratio (DSR) | The same probability, but measured against the best Sharpe that 62 zero-skill trials would produce by luck. |
| Market regression | How much return is left after removing S&P 500 exposure (alpha)? |

### 4.6 Fixing the parameters in advance

All main parameters are standard values from the literature, written into `src/pairs/config.py` before any backtest was run. One deliberate design decision was made before running and is documented there: Chan's (2013) Kalman setting δ = 10⁻⁴ is meant for raw prices. On log prices, the filter's steady-state gain shows it would absorb 64% of each day's surprise, a memory of about 1.6 days, which removes the very gap being traded. We therefore chose δ = 10⁻⁷ (about 30 days of memory) from the filter's math alone. Everything else (cost levels, other δ values, entry and exit levels, number of pairs) appears only as robustness checks, and every configuration counts toward the DSR. The market-adjusted alpha and "excluding 2008–09" analyses were added *after* seeing the first results and are labelled as post-hoc. So is the beta-neutral sizing extension in §5.9; its three variants are counted as extra trials, bringing the total to 62.

## 5. Results

### 5.1 Main results

![Out-of-sample equity curves](results/figures/equity_curves.png)

| | Distance | Coint. static | Coint. Kalman | Coint. + FDR | Random | S&P 500 |
|---|---|---|---|---|---|---|
| Annual return | −0.61% | 1.03% | 0.99% | 0.14% | −0.98% | 12.41% |
| Annual volatility | 2.57% | 4.00% | 3.40% | 0.37% | 5.19% | 19.26% |
| **Sharpe (net)** | **−0.24** | **0.26** | **0.29** | 0.39 | −0.19 | 0.64 |
| Sharpe (before costs) | −0.11 | 0.33 | 0.36 | 0.41 | −0.13 | — |
| Max drawdown | 17.1% | 10.5% | 10.9% | 0.8% | 21.7% | 55.2% |
| Newey–West t | −1.14 | 1.41 | 1.54 | 2.06 | −0.99 | 3.40 |
| Sharpe 95% CI | [−0.63, 0.14] | [−0.09, 0.59] | [−0.07, 0.65] | [0.04, 0.74] | [−0.55, 0.14] | — |
| PSR (P[Sharpe > 0]) | 0.14 | 0.88 | 0.91 | 0.96 | 0.20 | 1.00 |
| **DSR** | 0.00 | **0.15** | **0.18** | 0.33 | 0.00 | — |
| Correlation to S&P 500 | 0.15 | 0.32 | 0.27 | 0.05 | 0.28 | — |
| Market-adj. alpha / yr* | −0.86% | 0.20% | 0.39% | 0.13% | −1.90% | — |
| Alpha t-stat* | −1.64 | 0.27 | 0.62 | 1.88 | −1.98 | — |
| Sharpe excl. 2008–09* | −0.16 | 0.08 | 0.14 | 0.41 | −0.33 | — |
| Trades | 514 | 441 | 426 | 12 | 426 | — |
| Win rate | 52.5% | 62.4% | 64.6% | 66.7% | 53.5% | — |
| Median holding (days) | 60 | 49 | 18 | 57 | 71 | — |

\* post-hoc analysis.

**Q1 (distance method): no.** It loses money even before costs, and every one of its 18 parameter combinations has a negative Sharpe.

**Q2 (cointegration vs. others): better, but not convincingly profitable.** Cointegration selection clearly ranks above distance and random selection. However, the "Coint. + FDR" column, which has the best Sharpe and t-statistic, should not be taken at face value. FDR control left almost nothing to trade: 0.2 pairs on average out of 10 slots, and only 12 trades in 20 years. Its 0.37% volatility reflects being nearly always out of the market, and 12 trades are far too few to conclude anything.

### 5.2 Could it be luck?

The cointegration strategies' t-statistics (1.41 and 1.54) are below the usual 2.0 threshold, and their bootstrap intervals include zero. More importantly, we tried 62 configurations. If all of them had zero true skill, the best would still be expected to show an annualised Sharpe of **0.48**, well above the 0.26–0.29 observed. The Deflated Sharpe Ratio puts the probability of real skill at **15% (static) and 18% (Kalman)**. That is not evidence of an edge.

### 5.3 Where did the profit come from?

Two post-hoc checks look at where the small profit came from:

- **Market exposure.** A dollar-neutral pair is not automatically *market*-neutral: if the long stock reacts more strongly to the market than the short stock, the pair as a whole moves with the market. The strategies are 0.27–0.32 correlated with the S&P 500, which had a Sharpe of 0.64 over this period. Subtracting that exposure after the fact (regressing returns on the market) leaves an alpha of 0.20% (static) and 0.39% (Kalman) per year, with t-statistics of 0.27 and 0.62. This suggested most of the profit was market exposure, but §5.9 shows that conclusion was too strong: removing the exposure at the source keeps most of the return.
- **One crisis and one sector.** The cointegration strategies earned 8.6% (static) and 9.0% (Kalman) in 2008, while the S&P 500 fell 36.8%. Spreads between bank stocks widened sharply and then partly closed. Excluding 2008–09, the Sharpe falls to 0.08 and 0.14. Bank pairs produced about 84% of the static strategy's summed trade returns.

![Calendar-year returns](results/figures/annual_returns.png)

### 5.4 Trading costs

| Cost per side | 0 bp | 2 bp | 5 bp (base case) | 10 bp | 20 bp |
|---|---|---|---|---|---|
| Distance | −0.14 | −0.18 | −0.24 | −0.34 | −0.53 |
| Coint. static | 0.31 | 0.29 | 0.26 | 0.20 | 0.10 |
| Coint. Kalman | 0.35 | 0.33 | 0.29 | 0.23 | 0.11 |

![Cost sensitivity](results/figures/cost_sensitivity.png)

Costs aren't what kills this strategy: even with zero costs, the distance method loses money and the cointegration methods stay below a Sharpe of 0.4. The weak result is mainly a lack of signal, not too much trading.

### 5.5 Robustness

Across 3 entry levels (1.5, 2.0, 2.5σ) × 2 exit levels (0, 0.5σ) × 3 portfolio sizes (5, 10, 20 pairs):

| Method | Min Sharpe | Median | Max | Share > 0 |
|---|---|---|---|---|
| Distance | −0.24 | −0.14 | −0.03 | 0% |
| Coint. static | 0.17 | 0.27 | 0.35 | 100% |
| Coint. Kalman | 0.13 | 0.28 | 0.42 | 100% |

![Parameter grid](results/figures/parameter_grid.png)

The ranking (cointegration above distance) holds in every combination, so it isn't a fluke of one parameter choice. But the size of the effect is consistently small.

**Kalman δ (how fast the hedge ratio can change):**

| δ | Net Sharpe | Trades | Median holding (days) |
|---|---|---|---|
| 10⁻⁴ | 0.30 | 23 | 3 |
| 10⁻⁵ | 0.34 | 98 | 5.5 |
| 10⁻⁶ | 0.36 | 265 | 10 |
| **10⁻⁷ (chosen in advance)** | 0.29 | 426 | 18 |
| 10⁻⁸ | 0.21 | 478 | 31 |

With a faster-adapting filter, the filter absorbs most deviations itself, so there are far fewer trades: only 23 in 20 years at δ = 10⁻⁴, which confirms the reasoning in §4.6. No value of δ produces a convincing result.

### 5.6 Why it fails: cointegration doesn't last

![Selection diagnostics](results/figures/selection_diagnostics.png)

This is the most important finding. With 224 pairs tested per window, pure chance would produce about 11.1 pairs with p < 0.05. The average observed was **9.4**, below what chance predicts. Only 0.2 pairs per window survived false-discovery-rate control, and 35 of 41 windows had none.

Two further checks agree:

- **Out-of-sample persistence:** only **6.4%** of selected pairs were still cointegrated (p < 0.05) over the following 6 months, versus **6.7%** of random same-sector pairs. Both are close to the 5% expected from chance.
- **Reversion speed:** selected pairs had a median estimated half-life of **6.4 days**, yet trades took a median **49 days** to close. The fast mean reversion seen in the formation period was mostly not real.

So the pairs selected by the cointegration test are largely the *luckiest* of 224 random-looking relationships, not genuinely linked stocks. Part of this is limited test power. In a simulation (`tests/test_stats.py`), a genuinely cointegrated pair with a 7-day half-life is detected only about 78% of the time with one year of data, using our conservative test. But low power alone can't explain finding fewer significant pairs than chance predicts. In this universe, stable cointegration among large caps appears to be genuinely rare.

The worked example below shows the most frequently selected pair, Consolidated Edison / American Electric Power. In the formation year it looked cointegrated (p = 0.016, half-life 6.2 days). In the trading period the gap opened in March and kept widening until the forced close. The Kalman filter adapted to the shift and never triggered a trade.

![Worked example](results/figures/worked_example.png)

### 5.7 Static vs. Kalman hedge ratios (Q3)

The Kalman version has a slightly higher Sharpe (0.29 vs 0.26), lower volatility and much shorter holding periods (18 vs 49 days). It also held up better in 2013–2019 (Sharpe 0.52 vs 0.04). The difference is small compared with the statistical uncertainty, but the chart below shows why adapting helps. The hedge ratio estimated by regression on each 1-year window jumps between 0.07 and 1.07 for the same pair, while the Kalman estimate moves smoothly between about 0.6 and 1.0.

![Hedge-ratio drift](results/figures/hedge_ratio_drift.png)

### 5.8 Sub-periods

| Period | Distance | Static | Kalman | Random |
|---|---|---|---|---|
| 2006–2012 | −0.19 | 0.53 | 0.46 | −0.18 |
| 2013–2019 | −0.29 | 0.04 | 0.52 | 0.09 |
| 2020–2026 | −0.26 | 0.13 | 0.10 | −0.41 |

Results are strongest in the period that includes the financial crisis and weaker afterwards, consistent with the trend of declining profits reported in the literature.

### 5.9 Extension: beta-neutral sizing

*Post-hoc: designed after seeing the market correlation in §5.3.*

**Idea.** The original sizing puts the trade's dollars on the two legs according to the price hedge ratio, which is not the same as cancelling market risk. For example, over July 2025 – June 2026 Goldman Sachs had a market beta of 1.51 and JPMorgan 0.82. Holding $0.50 long GS and $0.50 short JPM leaves a net market beta of 0.5 × 1.51 − 0.5 × 0.82 = +0.35.

**Method.** For each selected pair, estimate each stock's beta to the S&P 500 from formation-window daily returns, *β = cov(r, r_m) / var(r_m)*. Size the legs as *1/(1+k)* and *k/(1+k)* with *k = β_Y / β_X*, so the pair's net beta is zero. A beta near zero would make *k* explode (e.g. −0.41 / −0.02 = 20.5, a one-stock bet), and betas of opposite sign would put both legs on the same side. So the ratio is used only when both betas are at least 0.2; otherwise the pair keeps its original hedge ratio. This affected 5% of cointegration pairs. Signals and pair selection are unchanged.

| | Coint. static: original | beta-neutral | Coint. Kalman: original | beta-neutral |
|---|---|---|---|---|
| Sharpe (net) | 0.26 | 0.22 | 0.29 | 0.29 |
| 95% CI | [−0.09, 0.59] | [−0.14, 0.58] | [−0.07, 0.65] | [−0.09, 0.66] |
| Annual return | 1.03% | 0.72% | 0.99% | 0.81% |
| Annual volatility | 4.00% | 3.22% | 3.40% | 2.78% |
| Correlation to S&P 500 | 0.32 | **0.05** | 0.27 | **0.08** |
| Market-adjusted alpha / yr | 0.20% | 0.61% | 0.39% | 0.66% |
| Alpha t-stat | 0.27 | 0.98 | 0.62 | 1.22 |
| Sharpe excl. 2008–09 | 0.08 | 0.12 | 0.14 | 0.15 |
| Max drawdown | 10.5% | 7.3% | 10.9% | 9.1% |
| DSR | 0.15 | 0.12 | 0.18 | 0.19 |

![Beta-neutral sizing](results/figures/beta_neutral.png)

**Findings.**

1. **The market exposure is gone.** Correlation with the S&P 500 fell from about 0.3 to 0.05–0.08, and drawdowns shrank.
2. **Most of the profit survived.** The Sharpe ratio was almost unchanged, and the market-adjusted alpha roughly doubled to 0.6–0.7% per year. The regression in §5.3 overstated how much of the profit was market exposure. Subtracting exposure after the fact is not the same as trading without it, because the sizing changes the positions themselves.
3. **It is still not significant.** Alpha t-statistics are about 1.0–1.2, the confidence intervals include zero, and the DSR stays below 0.2.
4. **The gap over random pairs narrows.** With beta-neutral sizing, random pairs improve from a Sharpe of −0.19 to +0.06, and the distance method stays negative (−0.28). Part of the original advantage of cointegration selection over random pairs came from differences in market exposure.
5. **Betas themselves are noisy.** Random pairs still show a 0.13 market correlation, because a beta estimated over one year can differ from the beta during the next six months.

## 6. Verifying the code

Results are only as trustworthy as the code that produced them. The test suite (`pytest`, 52 tests, plus C++ unit tests) checks:

| What is tested | How |
|---|---|
| OU estimation | Simulate a process with known θ, μ, σ (20,000 days) and check they are recovered within 10% / 0.01 / 5% |
| Cointegration test calibration | Unrelated random walks should pass at most about 5% of the time (checked across 200 simulated pairs) |
| Cointegration test power | Genuinely cointegrated pairs are detected 78% of the time with 1 year of data |
| Benjamini–Hochberg | A textbook worked example, and under the full null false discoveries occur at most about q of the time |
| Kalman filter | Converges to a constant β, tracks a slowly changing β, produces standardised z-scores, uses no future data |
| **No look-ahead (end to end)** | For each of the 4 methods: change prices from a date onward and check every return *before* that date is unchanged |
| Selection uses only formation data | Scramble trading-period prices and check the selected pairs are identical |
| Trade timing | A return on the day before a position is held must not count |
| Cost accounting | Exact round-trip and borrow costs checked against hand calculation |
| Metrics | Max drawdown, Sharpe, Newey–West, PSR = 0.5 at the benchmark, DSR falls as trials increase |
| C++ vs Python | Same inputs give the same outputs to about 1e-10 relative tolerance |
| Beta-neutral sizing | `market_beta` recovers a known beta of 2.0; the safeguard falls back for near-zero or opposite-sign betas; sized pairs have exactly zero net beta; no look-ahead for all 4 methods; on simulated data it cuts strategy market beta about tenfold (0.165 → 0.016) |

The C++ filter (`cpp/kalman.hpp`) runs at 11.6 ns per update, versus about 9,850 ns for the Python loop: roughly 850× faster. It avoids memory allocation in the loop and writes out the 2×2 matrix algebra by hand.

## 7. Limitations

- **Survivorship bias.** The universe is today's large companies. Firms that failed or were acquired after 2005 (for example Lehman Brothers or Bear Stearns among banks) are missing. This most likely *flatters* the results, which strengthens the negative conclusion.
- **Daily closing prices only.** Real execution uses intraday prices and pays the bid–ask spread. Closing prices may also suffer from end-of-day noise.
- **A small, hand-picked universe.** 64 well-known stocks, with pairs only within the same sector. Bigger universes, or pairs selected by industry sub-group, ETF-versus-stock pairs, or factor models (Avellaneda & Lee 2010) might behave differently.
- **Daily rebalancing assumed.** Weights are reset to target every day. This is not charged as trading cost, which slightly favours the strategy.
- **One-year formation windows.** As the power test shows, one year of data struggles to detect cointegration. Longer windows (2–3 years) would detect it better but are slower to notice changes.
- **Eligibility requires complete data.** A stock is eligible only if it has prices for the whole window, including the trading period. This is a mild look-ahead, irrelevant here since only DG is affected (it listed in 2009).
- **Simple exits.** There is no stop-loss or time-based exit, and no ranking of trades by expected profit (e.g. the optimal OU-based thresholds of Bertram 2010).

## 8. Conclusion and future work

The classic distance method no longer works on U.S. large caps after 2005. Cointegration-based selection is consistently better than distance or random selection, but its small profit (Sharpe about 0.3) is not statistically distinguishable from luck after adjusting for the 62 configurations tried. Much of it comes from the 2008 financial crisis. Sizing trades to be market-neutral removes the hidden market exposure while keeping most of the profit, but does not make the result significant. The underlying reason is clear in the data: cointegration measured over one year rarely holds over the next six months.

Natural extensions:

1. **Larger universe and multiple-testing-aware selection:** e.g. all S&P 500 stocks, with stricter selection to filter out spurious pairs.
2. **Better beta estimates:** shrink one-year betas toward 1 or toward sector averages, since noisy betas left some market exposure in place (§5.9).
3. **Factor-residual mean reversion** (Avellaneda & Lee 2010): trade each stock against a basket of factors instead of a single partner.
4. **Johansen test** for baskets of 3 or more stocks, which may give more stable relationships than pairs.
5. **Intraday data**, where short-term mean reversion is stronger, together with a realistic model of bid–ask costs.
6. **Regime detection:** trade only when spread volatility suggests a crisis-type opportunity, given that most of the profit came from 2008.

## References

- Avellaneda, M., & Lee, J.-H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7), 761–782.
- Bailey, D. H., & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.
- Bertram, W. K. (2010). Analytic solutions for optimal statistical arbitrage trading. *Physica A*, 389(11), 2234–2243.
- Chan, E. P. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.
- Do, B., & Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95.
- Elliott, R. J., van der Hoek, J., & Malcolm, W. P. (2005). Pairs trading. *Quantitative Finance*, 5(3), 271–276.
- Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica*, 55(2), 251–276.
- Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.
- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Krauss, C. (2017). Statistical arbitrage pairs trading strategies: Review and outlook. *Journal of Economic Surveys*, 31(2), 513–545.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- MacKinnon, J. G. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper No. 1227.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
- Uhlenbeck, G. E., & Ornstein, L. S. (1930). On the theory of the Brownian motion. *Physical Review*, 36(5), 823–841.
- Vidyamurthy, G. (2004). *Pairs Trading: Quantitative Methods and Analysis*. Wiley.

## Reproducing these results

```bash
pip install -r requirements.txt
python -m pytest                      # 52 tests
python scripts/run_experiment.py      # downloads data, ~3 minutes; writes results/
```

Every number in this report is in `results/results.json` and `results/tables.md`.
