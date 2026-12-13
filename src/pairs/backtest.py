"""Turn target weights into daily profit and loss, net of costs.

Timeline (execution_lag = 1, the default):
    close of day t     signal computed from prices up to and including t
    close of day t+1   we trade to the new target   ("wait one day" rule,
                       Gatev et al. 2006; avoids trading on a price that
                       may just be a bid/ask bounce)
    day t+2 onward     the position earns returns

Costs:
    trading cost  = cost_bps/10_000 * (dollars traded), charged each side
    borrow cost   = borrow_bps_annual/10_000/252 * (dollars held short), daily

Capital: each trading window has `n_slots` pair slots with equal capital.
Portfolio return = sum of pair returns / n_slots, i.e. "return on committed
capital": idle slots earn zero and still count. This is the conservative
convention from Gatev et al.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """Shift rows down by k, filling with zeros (a position delayed by k days)."""
    if k == 0:
        return a.copy()
    out = np.zeros_like(a)
    out[k:] = a[:-k]
    return out


@dataclass
class PairPnL:
    gross: np.ndarray       # daily gross return of this pair slot
    cost: np.ndarray        # daily trading + borrow costs
    executed: np.ndarray    # (T x 2) weights actually held at each close

    @property
    def net(self) -> np.ndarray:
        return self.gross - self.cost


def pair_pnl(target_w: np.ndarray, returns: np.ndarray, execution_lag: int,
             cost_bps: float, borrow_bps_annual: float) -> PairPnL:
    """target_w and returns are (T x 2) arrays for legs [Y, X]."""
    target_w = np.asarray(target_w, dtype=float)
    returns = np.asarray(returns, dtype=float)
    # Force flat at the end of the window, accounting for the lag, so that
    # every trade is opened and closed inside the window.
    target_w = target_w.copy()
    target_w[max(0, len(target_w) - 1 - execution_lag):] = 0.0

    held = shift(target_w, execution_lag)          # weights after trading at close t
    prev = shift(held, 1)                           # weights carried INTO day t
    gross = np.sum(prev * returns, axis=1)
    traded = np.sum(np.abs(held - prev), axis=1)
    borrow = np.sum(np.clip(-prev, 0.0, None), axis=1)
    cost = traded * cost_bps / 1e4 + borrow * borrow_bps_annual / 1e4 / 252.0
    return PairPnL(gross=gross, cost=cost, executed=held)


def trade_returns(pnl: PairPnL) -> list[tuple[int, int, float]]:
    """List of (open_index, close_index, net_return) for each round-trip trade."""
    active = np.any(pnl.executed != 0.0, axis=1)
    net = pnl.net
    trades = []
    t, n = 0, active.size
    while t < n:
        if active[t]:
            s = t
            while t < n and active[t]:
                t += 1
            e = min(t, n - 1)        # day the position is closed
            trades.append((s, e, float(np.sum(net[s:e + 1]))))
        else:
            t += 1
    return trades
