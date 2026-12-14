"""Walk-forward (rolling out-of-sample) evaluation.

    |---- formation (252d) ----|-- trading (126d) --|
                     |---- formation (252d) ----|-- trading (126d) --|
                                      ... step forward 126 days each time

Pairs and parameters are estimated on the formation window only, then traded
on the following trading window, which the model has never seen. Trading
windows do not overlap, so stitching them together gives one continuous
out-of-sample return series.

Methods:
    distance   Gatev et al. (2006): normalised-price gap, fixed 1:1 dollars.
    static     Cointegration pairs, fixed OLS hedge ratio from formation.
    kalman     Cointegration pairs, hedge ratio re-estimated daily by a
               Kalman filter (warmed up on the formation window).
    random     Random same-sector pairs traded exactly like `static`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .backtest import pair_pnl, trade_returns
from .config import Config
from .kalman import kalman_hedge
from .selection import Pair, Selection, filter_cointegrated, random_pairs, select
from .stats import beta_neutral_ratio, market_beta, ols_hedge_ratio
from .strategy import positions_to_weights, zscore_positions

METHODS = ("distance", "static", "kalman", "random")


@dataclass
class Window:
    formation: pd.DatetimeIndex
    trading: pd.DatetimeIndex
    tickers: list[str]
    selection: Selection | None = None


def make_windows(prices: pd.DataFrame, formation_days: int,
                 trading_days: int) -> list[Window]:
    idx = prices.index
    windows = []
    start = 0
    while start + formation_days + trading_days <= len(idx):
        f = idx[start:start + formation_days]
        t = idx[start + formation_days:start + formation_days + trading_days]
        # Only stocks with complete data over the whole window are eligible.
        block = prices.loc[f[0]:t[-1]]
        tickers = [c for c in block.columns if block[c].notna().all()]
        windows.append(Window(formation=f, trading=t, tickers=tickers))
        start += trading_days
    return windows


def build_selections(prices: pd.DataFrame, universe: dict[str, list[str]],
                     cfg: Config) -> list[Window]:
    stocks = prices[[c for c in prices.columns
                     if any(c in m for m in universe.values())]]
    windows = make_windows(stocks, cfg.formation_days, cfg.trading_days)
    for w in windows:
        w.selection = select(stocks.loc[w.formation, w.tickers], universe, cfg.fdr_q)
    return windows


def _pairs_for(method: str, w: Window, cfg: Config, universe,
               rng: np.random.Generator, require_bh: bool) -> list[Pair]:
    if method == "distance":
        return w.selection.distance[:cfg.top_n]
    if method in ("static", "kalman"):
        return filter_cointegrated(w.selection.cointegration, cfg.top_n,
                                   cfg.max_pvalue, cfg.min_half_life,
                                   cfg.max_half_life, require_bh)
    if method == "random":
        return random_pairs(w.tickers, universe, cfg.top_n, rng)
    raise ValueError(method)


def pair_signals(method: str, pair: Pair, form: pd.DataFrame, trade: pd.DataFrame,
                 cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (z-score, hedge ratio, positions) over the trading window.

    Everything here uses formation data plus trading data up to day t only.
    """
    if method == "distance":
        base = form.iloc[0]
        ny = trade[pair.y].to_numpy() / base[pair.y]
        nx = trade[pair.x].to_numpy() / base[pair.x]
        z = ((ny - nx) - pair.spread_mean) / pair.spread_std
        beta = np.ones(z.size)
    elif method in ("static", "random"):
        if method == "random":   # fit hedge on formation like any other pair
            ly, lx = np.log(form[pair.y]).to_numpy(), np.log(form[pair.x]).to_numpy()
            pair.alpha, pair.beta = ols_hedge_ratio(ly, lx)
            s = ly - pair.beta * lx - pair.alpha
            pair.spread_mean, pair.spread_std = float(s.mean()), float(s.std(ddof=1))
        ly, lx = np.log(trade[pair.y]).to_numpy(), np.log(trade[pair.x]).to_numpy()
        spread = ly - pair.beta * lx - pair.alpha
        z = (spread - pair.spread_mean) / pair.spread_std
        beta = np.full(z.size, pair.beta)
    elif method == "kalman":
        both = pd.concat([form, trade])
        ly, lx = np.log(both[pair.y]).to_numpy(), np.log(both[pair.x]).to_numpy()
        n_form = len(form)
        resid_var = float(np.var(ly[:n_form] - pair.beta * lx[:n_form] - pair.alpha))
        kf = kalman_hedge(ly, lx, delta=cfg.kalman_delta, obs_var=resid_var,
                          init_beta=pair.beta, init_alpha=pair.alpha, init_cov=1e-2)
        z = kf.zscore[n_form:]
        beta = kf.beta[n_form:]
    else:
        raise ValueError(method)
    pos = zscore_positions(z, cfg.entry_z, cfg.exit_z, cfg.stop_z)
    return z, beta, pos


@dataclass
class StrategyResult:
    method: str
    net: pd.Series
    gross: pd.Series
    cost: pd.Series
    trades: pd.DataFrame
    pairs_per_window: list[int] = field(default_factory=list)
    n_beta_neutral: int = 0      # pairs sized beta-neutral
    n_fallback: int = 0          # pairs where betas were unusable -> hedge ratio


def run_strategy(prices: pd.DataFrame, windows: list[Window], method: str,
                 cfg: Config, universe, require_bh: bool = False,
                 market_returns: pd.Series | None = None) -> StrategyResult:
    if cfg.sizing not in ("hedge", "beta_neutral"):
        raise ValueError(f"unknown sizing {cfg.sizing!r}")
    if cfg.sizing == "beta_neutral" and market_returns is None:
        raise ValueError("beta_neutral sizing needs market_returns")
    rng = np.random.default_rng(cfg.seed)
    rets = prices.pct_change()
    n_bn = n_fb = 0
    net_parts, gross_parts, cost_parts, trades = [], [], [], []
    n_pairs = []
    for w in windows:
        form = prices.loc[w.formation]
        trade = prices.loc[w.trading]
        r = rets.loc[w.trading]
        pairs = _pairs_for(method, w, cfg, universe, rng, require_bh)
        n_pairs.append(len(pairs))
        T = len(w.trading)
        g_tot, c_tot = np.zeros(T), np.zeros(T)
        for p in pairs:
            p = replace(p)   # don't mutate the cached selection
            z, beta, pos = pair_signals(method, p, form, trade, cfg)
            if cfg.sizing == "beta_neutral":
                # Betas from formation-window returns only (no look-ahead).
                # The first day is dropped: its return needs the previous price.
                fr = rets.loc[w.formation].iloc[1:]
                m = market_returns.loc[w.formation].iloc[1:].to_numpy()
                k = beta_neutral_ratio(market_beta(fr[p.y].to_numpy(), m),
                                       market_beta(fr[p.x].to_numpy(), m),
                                       fallback=None, min_beta=cfg.min_beta)
                if k is None:
                    n_fb += 1
                else:
                    n_bn += 1
                    beta = np.full(len(beta), k)
            wts = positions_to_weights(pos, beta)
            pnl = pair_pnl(wts, r[[p.y, p.x]].to_numpy(), cfg.execution_lag,
                           cfg.cost_bps, cfg.borrow_bps_annual)
            g_tot += pnl.gross
            c_tot += pnl.cost
            for s, e, ret in trade_returns(pnl):
                trades.append({"window_start": w.trading[0], "pair": p.name,
                               "sector": p.sector, "open": w.trading[s],
                               "close": w.trading[e], "days": e - s,
                               "return": ret})
        g_tot /= cfg.top_n
        c_tot /= cfg.top_n
        gross_parts.append(pd.Series(g_tot, index=w.trading))
        cost_parts.append(pd.Series(c_tot, index=w.trading))
        net_parts.append(pd.Series(g_tot - c_tot, index=w.trading))
    return StrategyResult(method=method, net=pd.concat(net_parts),
                          gross=pd.concat(gross_parts), cost=pd.concat(cost_parts),
                          trades=pd.DataFrame(trades), pairs_per_window=n_pairs,
                          n_beta_neutral=n_bn, n_fallback=n_fb)
