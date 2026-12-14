"""Run the full study end to end.

    python scripts/run_experiment.py            # uses cached prices if present
    python scripts/run_experiment.py --refresh  # re-download prices

Outputs:
    results/results.json   every number quoted in RESEARCH.md
    results/tables.md      formatted tables
    results/figures/*.png  charts
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs import metrics as M                                   # noqa: E402
from pairs.config import Config                                  # noqa: E402
from pairs.data import BENCHMARK, UNIVERSE, load_prices          # noqa: E402
from pairs.kalman import kalman_hedge                            # noqa: E402
from pairs.stats import engle_granger                            # noqa: E402
from pairs.walkforward import (build_selections, filter_cointegrated,  # noqa: E402
                               pair_signals, run_strategy)

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
LABELS = {"distance": "Distance (Gatev 2006)", "static": "Cointegration, static hedge",
          "kalman": "Cointegration, Kalman hedge", "random": "Random pairs (control)",
          "static_bh": "Cointegration + FDR filter"}
COLORS = {"distance": "#4C72B0", "static": "#DD8452", "kalman": "#55A868",
          "random": "#8C8C8C", "static_bh": "#C44E52"}


def run(method: str, prices, windows, cfg) -> "StrategyResult":
    if method == "static_bh":
        res = run_strategy(prices, windows, "static", cfg, UNIVERSE, require_bh=True)
        res.method = "static_bh"
        return res
    return run_strategy(prices, windows, method, cfg, UNIVERSE)


def describe(res, spy_r: np.ndarray, cfg: Config) -> dict:
    """All headline statistics for one strategy's out-of-sample returns."""
    r = res.net.to_numpy()
    s = M.summarize(r, spy_r)
    s["gross_sharpe"] = M.sharpe(res.gross.to_numpy())
    s["gross_annual_return"] = M.annual_return(res.gross.to_numpy())
    s["annual_cost_drag"] = M.annual_return(res.cost.to_numpy())
    s["sharpe_ci95"] = M.stationary_bootstrap_sharpe(r, n_boot=2000, seed=cfg.seed)
    s["avg_pairs_traded"] = float(np.mean(res.pairs_per_window))
    s.update(trade_stats(res.trades))
    # Post-hoc (added after seeing the 0.3 market correlation): return left
    # after removing S&P 500 exposure, and results without the 2008-09 crisis.
    b = np.cov(r, spy_r)[0, 1] / np.var(spy_r, ddof=1)
    resid = r - b * spy_r
    s["alpha_annual"] = M.annual_return(resid)
    s["alpha_newey_west_t"] = M.newey_west_tstat(resid)
    ex = ~((res.net.index.year >= 2008) & (res.net.index.year <= 2009))
    s["sharpe_ex_2008_2009"] = M.sharpe(r[ex])
    return s


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n_trades": 0}
    return {"n_trades": int(len(trades)),
            "trades_per_year": float(len(trades) / ((trades["close"].max() - trades["open"].min()).days / 365.25)),
            "win_rate": float((trades["return"] > 0).mean()),
            "avg_trade_return": float(trades["return"].mean()),
            "median_holding_days": float(trades["days"].median())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cache").mkdir(parents=True, exist_ok=True)
    cfg = Config()
    out: dict = {"config": asdict(cfg)}

    # ---------------------------------------------------------------- data
    prices = load_prices(cfg.start, cfg.end, ROOT / "data", refresh=args.refresh)
    spy = prices[BENCHMARK]
    stocks = prices.drop(columns=[BENCHMARK])
    out["data"] = {"first_date": str(prices.index[0].date()),
                   "last_date": str(prices.index[-1].date()),
                   "n_days": int(len(prices)), "n_stocks": int(stocks.shape[1]),
                   "first_valid": {c: str(stocks[c].first_valid_index().date())
                                   for c in stocks.columns
                                   if stocks[c].first_valid_index() != stocks.index[0]}}
    print(f"[data] {out['data']['n_stocks']} stocks, {out['data']['first_date']} .. "
          f"{out['data']['last_date']}")

    # ----------------------------------------------------------- selection
    cache = RESULTS / "cache" / "windows.pkl"
    key = (cfg.formation_days, cfg.trading_days, cfg.fdr_q, str(prices.index[-1]))
    windows = None
    if cache.exists():
        k, w = pickle.loads(cache.read_bytes())
        windows = w if k == key else None
    if windows is None:
        windows = build_selections(stocks, UNIVERSE, cfg)
        cache.write_bytes(pickle.dumps((key, windows)))
    print(f"[selection] {len(windows)} walk-forward windows "
          f"({time.time() - t0:.0f}s)")

    # ---------------------------------------------- main (pre-registered) run
    methods = ["distance", "static", "kalman", "random", "static_bh"]
    main_res = {m: run(m, stocks, windows, cfg) for m in methods}
    oos_index = main_res["static"].net.index
    spy_r = spy.pct_change().reindex(oos_index).fillna(0.0).to_numpy()
    out["oos_period"] = [str(oos_index[0].date()), str(oos_index[-1].date())]

    summary = {m: describe(res, spy_r, cfg) for m, res in main_res.items()}
    spy_summary = M.summarize(spy_r)
    summary["SPY"] = spy_summary
    print("[main] done", {m: round(summary[m]["sharpe"], 2) for m in summary})

    # ------------------------- extension: beta-neutral sizing (post-hoc)
    bn_cfg = replace(cfg, sizing="beta_neutral")
    bn_res = {m: run_strategy(stocks, windows, m, bn_cfg, UNIVERSE,
                              market_returns=spy.pct_change())
              for m in ["distance", "static", "kalman", "random"]}
    bn_summary = {}
    for m, res in bn_res.items():
        bn_summary[m] = describe(res, spy_r, cfg)
        bn_summary[m]["share_sized_beta_neutral"] = (
            res.n_beta_neutral / max(1, res.n_beta_neutral + res.n_fallback))
    print("[beta-neutral] done", {m: round(v["sharpe"], 2) for m, v in bn_summary.items()})

    # ------------------------------------------------------ cost sensitivity
    costs = [0, 2, 5, 10, 20]
    cost_tab = {m: {c: M.sharpe(run(m, stocks, windows, replace(cfg, cost_bps=c)).net.to_numpy())
                    for c in costs} for m in ["distance", "static", "kalman"]}
    out["cost_sensitivity_sharpe"] = cost_tab

    # ------------------------------------------------ Kalman delta sensitivity
    deltas = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    delta_res = {d: run("kalman", stocks, windows, replace(cfg, kalman_delta=d)) for d in deltas}
    out["kalman_delta_sensitivity"] = {
        str(d): {"sharpe": M.sharpe(r.net.to_numpy()),
                 "gross_sharpe": M.sharpe(r.gross.to_numpy()),
                 "trades": int(len(r.trades)),
                 "median_holding_days": float(r.trades["days"].median()) if len(r.trades) else None}
        for d, r in delta_res.items()}

    # ----------------------------------------------- robustness grid (trials)
    trials = []
    for m in ["distance", "static", "kalman"]:
        for entry in [1.5, 2.0, 2.5]:
            for exit_ in [0.0, 0.5]:
                for n in [5, 10, 20]:
                    c = replace(cfg, entry_z=entry, exit_z=exit_, top_n=n)
                    r = run(m, stocks, windows, c).net.to_numpy()
                    trials.append({"method": m, "entry": entry, "exit": exit_, "top_n": n,
                                   "sharpe": M.sharpe(r),
                                   "daily_sr": float(r.mean() / r.std(ddof=1))})
    for d, r in delta_res.items():
        if d != cfg.kalman_delta:
            rr = r.net.to_numpy()
            trials.append({"method": "kalman", "delta": d, "sharpe": M.sharpe(rr),
                           "daily_sr": float(rr.mean() / rr.std(ddof=1))})
    rr = main_res["static_bh"].net.to_numpy()
    trials.append({"method": "static_bh", "sharpe": M.sharpe(rr),
                   "daily_sr": float(rr.mean() / rr.std(ddof=1))})
    for m in ["distance", "static", "kalman"]:
        rr = bn_res[m].net.to_numpy()
        trials.append({"method": m, "sizing": "beta_neutral", "sharpe": M.sharpe(rr),
                       "daily_sr": float(rr.mean() / rr.std(ddof=1))})
    trial_srs = np.array([t["daily_sr"] for t in trials])
    out["grid"] = trials
    out["n_trials"] = len(trials)
    out["expected_max_sharpe_under_null_annualised"] = M.expected_max_sharpe(trial_srs) * np.sqrt(252)
    for m in methods:
        summary[m]["deflated_sharpe_prob"] = M.deflated_sharpe(main_res[m].net.to_numpy(), trial_srs)
    for m in bn_res:
        bn_summary[m]["deflated_sharpe_prob"] = M.deflated_sharpe(bn_res[m].net.to_numpy(), trial_srs)
    out["summary"] = summary
    out["beta_neutral"] = bn_summary
    print(f"[grid] {len(trials)} trials ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------- calendar breakdown
    annual = pd.DataFrame({m: (1 + main_res[m].net).groupby(main_res[m].net.index.year).prod() - 1
                           for m in ["distance", "static", "kalman", "random"]})
    annual["SPY"] = (1 + pd.Series(spy_r, index=oos_index)).groupby(oos_index.year).prod() - 1
    out["annual_returns"] = {str(y): row.to_dict() for y, row in annual.iterrows()}
    eras = {"2006-2012": ("2006", "2012"), "2013-2019": ("2013", "2019"),
            "2020-2026": ("2020", "2026")}
    out["subperiod_sharpe"] = {
        e: {m: M.sharpe(main_res[m].net.loc[a:b].to_numpy())
            for m in ["distance", "static", "kalman", "random"]}
        for e, (a, b) in eras.items()}

    # ------------------------------------------------ selection diagnostics
    diag = []
    persist_sel, persist_rand = [], []
    rng = np.random.default_rng(cfg.seed)
    for w in windows:
        cands = w.selection.cointegration
        chosen = filter_cointegrated(cands, cfg.top_n, cfg.max_pvalue,
                                     cfg.min_half_life, cfg.max_half_life)
        diag.append({"trading_start": str(w.trading[0].date()), "n_tested": w.selection.n_tested,
                     "n_p05": int(sum(p.pvalue < 0.05 for p in cands)),
                     "expected_false_p05": 0.05 * w.selection.n_tested,
                     "n_bh": w.selection.n_bh, "n_selected": len(chosen),
                     "median_half_life": float(np.median([p.half_life for p in chosen])) if chosen else None})
        lp = np.log(stocks.loc[w.trading])
        for p in chosen:   # does the relationship still hold out of sample?
            persist_sel.append(engle_granger(lp[p.y].to_numpy(), lp[p.x].to_numpy()).pvalue < 0.05)
        for i in rng.choice(len(cands), size=min(len(chosen), len(cands)), replace=False):
            p = cands[i]
            persist_rand.append(engle_granger(lp[p.y].to_numpy(), lp[p.x].to_numpy()).pvalue < 0.05)
    out["selection_diagnostics"] = diag
    out["cointegration_persistence"] = {
        "selected_pairs_still_cointegrated_next_6m": float(np.mean(persist_sel)),
        "random_pairs_cointegrated_next_6m": float(np.mean(persist_rand)),
        "n_selected": len(persist_sel)}
    counts = Counter(p.name for w in windows for p in filter_cointegrated(
        w.selection.cointegration, cfg.top_n, cfg.max_pvalue, cfg.min_half_life, cfg.max_half_life))
    out["most_selected_pairs"] = counts.most_common(10)
    sectors = main_res["static"].trades.groupby("sector")["return"].agg(["count", "mean", "sum"])
    out["static_by_sector"] = sectors.to_dict(orient="index")

    # ------------------------------------------------------------- figures
    make_beta_neutral_figure(main_res, bn_res)
    make_figures(main_res, spy_r, oos_index, cost_tab, annual, diag, trials,
                 windows, stocks, cfg, counts)

    RESULTS.joinpath("results.json").write_text(json.dumps(out, indent=2, default=str))
    write_tables(out)
    print(f"[done] {time.time() - t0:.0f}s total")


def make_beta_neutral_figure(main_res, bn_res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axes, ["static", "kalman"]):
        for res, ls, lab in [(main_res[m], "-", "hedge-ratio sizing (original)"),
                             (bn_res[m], "--", "beta-neutral sizing")]:
            w = (1 + res.net).cumprod()
            ax.plot(w.index, w, ls, color=COLORS[m], lw=1.2, label=lab)
        ax.axhline(1, color="k", lw=0.5)
        ax.set_title(LABELS[m])
        ax.legend(frameon=False)
    axes[0].set_ylabel("Growth of $1 (net of costs)")
    fig.suptitle("Effect of beta-neutral sizing")
    fig.tight_layout()
    fig.savefig(FIG / "beta_neutral.png")
    plt.close(fig)


def make_figures(main_res, spy_r, idx, cost_tab, annual, diag, trials, windows,
                 stocks, cfg, counts):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})

    # 1. Equity curves + drawdowns
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    for m in ["distance", "static", "kalman", "random"]:
        w = (1 + main_res[m].net).cumprod()
        a1.plot(w.index, w, label=LABELS[m], color=COLORS[m], lw=1.3)
        a2.plot(w.index, w / w.cummax() - 1, color=COLORS[m], lw=0.9)
    a1.axhline(1, color="k", lw=0.5)
    a1.set_ylabel("Growth of $1 (net of costs)")
    a1.set_title("Out-of-sample performance, walk-forward 2006-2026")
    a1.legend(frameon=False)
    a2.set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(FIG / "equity_curves.png")
    plt.close(fig)

    # 2. Cost sensitivity
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m, row in cost_tab.items():
        ax.plot(list(row), list(row.values()), "o-", label=LABELS[m], color=COLORS[m])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Trading cost per side (basis points)")
    ax.set_ylabel("Sharpe ratio (net)")
    ax.set_title("How trading costs change the result")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "cost_sensitivity.png")
    plt.close(fig)

    # 3. Annual returns
    fig, ax = plt.subplots(figsize=(10, 3.8))
    cols = ["distance", "static", "kalman"]
    x = np.arange(len(annual))
    for i, m in enumerate(cols):
        ax.bar(x + (i - 1) * 0.27, annual[m] * 100, 0.27, label=LABELS[m], color=COLORS[m])
    ax.set_xticks(x, annual.index, rotation=45)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Return (%)")
    ax.set_title("Calendar-year returns (net)")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "annual_returns.png")
    plt.close(fig)

    # 4. Selection diagnostics: are the "discoveries" more than luck?
    d = pd.DataFrame(diag)
    d["trading_start"] = pd.to_datetime(d["trading_start"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(d["trading_start"], d["n_p05"], "o-", ms=3, label="pairs with p < 0.05")
    ax.plot(d["trading_start"], d["expected_false_p05"], "--", color="gray",
            label="expected by pure luck (5% of tested)")
    ax.plot(d["trading_start"], d["n_bh"], "s-", ms=3, color="#C44E52",
            label="survive FDR control (BH, q=0.05)")
    ax.set_ylabel("Number of pairs")
    ax.set_title(f"Cointegration discoveries per formation window ({d['n_tested'].iloc[-1]} pairs tested)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "selection_diagnostics.png")
    plt.close(fig)

    # 5. Robustness grid
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g = pd.DataFrame([t for t in trials if "entry" in t])
    for m in ["distance", "static", "kalman"]:
        ax.hist(g.loc[g.method == m, "sharpe"], bins=12, alpha=0.6, label=LABELS[m],
                color=COLORS[m])
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Net Sharpe ratio")
    ax.set_ylabel("Parameter combinations")
    ax.set_title("Robustness: 54 parameter combinations")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "parameter_grid.png")
    plt.close(fig)

    # 6. Worked example: the pair selected most often, in its latest selected window
    name = counts.most_common(1)[0][0]
    y, x_ = name.split("/")
    for w in reversed(windows):
        chosen = filter_cointegrated(w.selection.cointegration, cfg.top_n, cfg.max_pvalue,
                                     cfg.min_half_life, cfg.max_half_life)
        match = [p for p in chosen if p.name == name]
        if match:
            break
    p = match[0]
    form, trade = stocks.loc[w.formation], stocks.loc[w.trading]
    z_s, _, pos_s = pair_signals("static", p, form, trade, cfg)
    z_k, beta_k, pos_k = pair_signals("kalman", p, form, trade, cfg)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    both = pd.concat([form, trade])
    axes[0].plot(both.index, both[y] / both[y].iloc[0], label=y)
    axes[0].plot(both.index, both[x_] / both[x_].iloc[0], label=x_)
    axes[0].axvspan(trade.index[0], trade.index[-1], color="gold", alpha=0.15,
                    label="trading period (unseen)")
    axes[0].set_ylabel("Price (start = 1)")
    axes[0].legend(frameon=False)
    axes[0].set_title(f"Worked example: {name} (most frequently selected pair), "
                      f"p = {p.pvalue:.3f}, half-life = {p.half_life:.1f} days")
    for ax, z, pos, lab in [(axes[1], z_s, pos_s, "static hedge"),
                            (axes[2], z_k, pos_k, "Kalman hedge")]:
        ax.plot(trade.index, z, color="k", lw=1)
        for lvl in (cfg.entry_z, -cfg.entry_z):
            ax.axhline(lvl, color="r", ls="--", lw=0.7)
        ax.axhline(0, color="gray", lw=0.5)
        ax.fill_between(trade.index, -4, 4, where=pos > 0, color="green", alpha=0.12,
                        label="long spread")
        ax.fill_between(trade.index, -4, 4, where=pos < 0, color="red", alpha=0.12,
                        label="short spread")
        ax.set_ylim(-4, 4)
        ax.set_ylabel(f"z-score ({lab})")
        ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "worked_example.png")
    plt.close(fig)

    # 7. Kalman hedge ratio over the full history of that pair
    ly, lx = np.log(stocks[y]).dropna(), np.log(stocks[x_]).dropna()
    common = ly.index.intersection(lx.index)
    kf = kalman_hedge(ly[common].to_numpy(), lx[common].to_numpy(), delta=cfg.kalman_delta,
                      obs_var=1e-3, init_beta=1.0, init_cov=1e-2)
    roll = [(w.trading[0], p.beta) for w in windows
            for p in w.selection.cointegration if p.name == name]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(common[250:], kf.beta[250:], label="Kalman filter (daily)", color=COLORS["kalman"])
    if roll:
        ax.step([r[0] for r in roll], [r[1] for r in roll], where="post",
                label="OLS on each 1-year formation window", color=COLORS["static"])
    ax.set_ylabel("Hedge ratio beta")
    ax.set_title(f"{name}: the relationship between the two stocks drifts over time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "hedge_ratio_drift.png")
    plt.close(fig)


def write_tables(out: dict) -> None:
    s = out["summary"]
    cols = ["distance", "static", "kalman", "static_bh", "random", "SPY"]
    rows = [("Annual return", "annual_return", "{:.2%}"), ("Annual volatility", "annual_vol", "{:.2%}"),
            ("Sharpe ratio (net)", "sharpe", "{:.2f}"), ("Sharpe ratio (before costs)", "gross_sharpe", "{:.2f}"),
            ("Max drawdown", "max_drawdown", "{:.1%}"), ("Newey-West t-stat", "newey_west_t", "{:.2f}"),
            ("Prob. Sharpe > 0 (PSR)", "psr_vs_0", "{:.2f}"),
            ("Deflated Sharpe prob. (DSR)", "deflated_sharpe_prob", "{:.2f}"),
            ("Correlation to S&P 500", "corr_to_market", "{:.2f}"),
            ("Market-adjusted alpha / yr*", "alpha_annual", "{:.2%}"),
            ("Alpha Newey-West t-stat*", "alpha_newey_west_t", "{:.2f}"),
            ("Sharpe excluding 2008-09*", "sharpe_ex_2008_2009", "{:.2f}"),
            ("Annual cost drag", "annual_cost_drag", "{:.2%}"), ("Trades", "n_trades", "{:d}"),
            ("Win rate", "win_rate", "{:.1%}"), ("Median holding (days)", "median_holding_days", "{:.0f}"),
            ("Avg pairs traded / 10 slots", "avg_pairs_traded", "{:.1f}")]
    lines = ["| Metric | " + " | ".join(LABELS.get(c, "S&P 500 (SPY)") for c in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for label, key, fmt in rows:
        cells = []
        for c in cols:
            v = s[c].get(key)
            cells.append("—" if v is None else fmt.format(v))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    ci = " | ".join(f"[{s[c]['sharpe_ci95'][0]:.2f}, {s[c]['sharpe_ci95'][1]:.2f}]"
                    for c in cols[:-1])
    lines.append(f"| Sharpe 95% CI (bootstrap) | {ci} | — |")
    md = ["## Main results (pre-registered parameters)", "", *lines, "",
          "\\* post-hoc analysis, added after seeing the first results.", ""]

    b = out["beta_neutral"]
    md += ["## Extension: beta-neutral sizing (post-hoc)", "",
           "| Metric | " + " | ".join(f"{LABELS[m]}: original | beta-neutral" for m in ["static", "kalman"]) + " |",
           "|---" * 5 + "|"]
    for label, key, fmt in [("Sharpe ratio (net)", "sharpe", "{:.2f}"),
                            ("Correlation to S&P 500", "corr_to_market", "{:.2f}"),
                            ("Beta to S&P 500", "beta_to_market", "{:.3f}"),
                            ("Market-adjusted alpha / yr", "alpha_annual", "{:.2%}"),
                            ("Alpha Newey-West t-stat", "alpha_newey_west_t", "{:.2f}"),
                            ("Sharpe excluding 2008-09", "sharpe_ex_2008_2009", "{:.2f}"),
                            ("Max drawdown", "max_drawdown", "{:.1%}"),
                            ("Deflated Sharpe prob. (DSR)", "deflated_sharpe_prob", "{:.2f}")]:
        cells = []
        for m in ["static", "kalman"]:
            cells += [fmt.format(s[m][key]), fmt.format(b[m][key])]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md += ["", "Beta-neutral, all methods: " + "; ".join(
        f"{LABELS[m]} Sharpe {b[m]['sharpe']:.2f}, corr {b[m]['corr_to_market']:.2f}, "
        f"{b[m]['share_sized_beta_neutral']:.0%} of pairs sized beta-neutral"
        for m in ["distance", "static", "kalman", "random"]), ""]

    md += ["## Sharpe ratio vs trading cost (bp per side)", "",
           "| Method | " + " | ".join(f"{c} bp" for c in out["cost_sensitivity_sharpe"]["static"]) + " |",
           "|---" * 6 + "|"]
    for m, row in out["cost_sensitivity_sharpe"].items():
        md.append(f"| {LABELS[m]} | " + " | ".join(f"{v:.2f}" for v in row.values()) + " |")

    md += ["", "## Kalman delta sensitivity", "", "| delta | Net Sharpe | Gross Sharpe | Trades | Median hold (d) |",
           "|---|---|---|---|---|"]
    for d, v in out["kalman_delta_sensitivity"].items():
        md.append(f"| {d} | {v['sharpe']:.2f} | {v['gross_sharpe']:.2f} | {v['trades']} | {v['median_holding_days']} |")

    md += ["", "## Sharpe by sub-period", "", "| Period | Distance | Static | Kalman | Random |", "|---|---|---|---|---|"]
    for e, v in out["subperiod_sharpe"].items():
        md.append(f"| {e} | {v['distance']:.2f} | {v['static']:.2f} | {v['kalman']:.2f} | {v['random']:.2f} |")

    md += ["", "## Annual returns", "", "| Year | Distance | Static | Kalman | Random | SPY |", "|---|---|---|---|---|---|"]
    for y, v in out["annual_returns"].items():
        md.append(f"| {y} | " + " | ".join(f"{v[k]:.1%}" for k in ["distance", "static", "kalman", "random", "SPY"]) + " |")

    g = pd.DataFrame([t for t in out["grid"] if "entry" in t])
    md += ["", "## Robustness grid (net Sharpe; entry x exit x top-N)", "",
           "| Method | min | median | max | share > 0 |", "|---|---|---|---|---|"]
    for m, grp in g.groupby("method"):
        md.append(f"| {LABELS[m]} | {grp.sharpe.min():.2f} | {grp.sharpe.median():.2f} | "
                  f"{grp.sharpe.max():.2f} | {(grp.sharpe > 0).mean():.0%} |")
    md.append(f"\nTotal trials counted for the Deflated Sharpe Ratio: {out['n_trials']}. "
              f"Expected best annualised Sharpe from {out['n_trials']} zero-skill trials: "
              f"{out['expected_max_sharpe_under_null_annualised']:.2f}.")

    c = out["cointegration_persistence"]
    md += ["", "## Does cointegration persist out of sample?", "",
           f"- Selected pairs still cointegrated (p<0.05) in the next 6 months: {c['selected_pairs_still_cointegrated_next_6m']:.1%} (n={c['n_selected']})",
           f"- Random same-sector pairs cointegrated in the same 6 months: {c['random_pairs_cointegrated_next_6m']:.1%}"]
    d = pd.DataFrame(out["selection_diagnostics"])
    md += ["", "## Selection diagnostics (averages over windows)", "",
           f"- Pairs tested per window: {d.n_tested.mean():.0f}",
           f"- Pairs with p<0.05: {d.n_p05.mean():.1f} (expected by luck alone: {d.expected_false_p05.mean():.1f})",
           f"- Pairs surviving Benjamini-Hochberg FDR control: {d.n_bh.mean():.1f}",
           f"- Windows where zero pairs survive FDR control: {(d.n_bh == 0).sum()} of {len(d)}",
           f"- Pairs selected for trading: {d.n_selected.mean():.1f} of 10 slots",
           f"- Median half-life of selected pairs: {d.median_half_life.median():.1f} days",
           "", "Most frequently selected pairs: " + ", ".join(f"{n} ({k})" for n, k in out["most_selected_pairs"])]
    (RESULTS / "tables.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
