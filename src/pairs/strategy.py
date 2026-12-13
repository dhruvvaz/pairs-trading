"""Trading rules: turn a z-score series into target positions.

Position convention for a pair (Y, X):
    +1  "long the spread":  buy Y, short X  (spread is unusually LOW, expect rise)
    -1  "short the spread": short Y, buy X  (spread is unusually HIGH, expect fall)
     0  flat

Dollar weights: for hedge ratio b, one unit of position holds
    w_Y = pos / (1 + |b|),   w_X = -pos * b / (1 + |b|)
so total gross exposure is always $1 per pair. The hedge ratio is LOCKED at
the moment a trade is opened, so we are betting on the exact spread we saw.
"""
from __future__ import annotations

import numpy as np


def zscore_positions(z: np.ndarray, entry: float, exit: float,
                     stop: float | None = None) -> np.ndarray:
    """State machine: enter beyond +/-entry, exit when z comes back past exit.

    Optional stop: if |z| exceeds `stop` while in a trade, close it and stay
    out until z has returned inside +/-entry (prevents immediate re-entry).
    """
    z = np.asarray(z, dtype=float)
    pos = np.zeros(z.size, dtype=int)
    cur = 0
    stopped_out = False
    for t, zt in enumerate(z):
        if np.isnan(zt):
            pos[t] = cur
            continue
        if stopped_out and abs(zt) < entry:
            stopped_out = False
        # exits
        if cur == 1 and zt >= -exit:
            cur = 0
        elif cur == -1 and zt <= exit:
            cur = 0
        elif stop is not None and cur != 0 and abs(zt) > stop:
            cur = 0
            stopped_out = True
        # entries (also allows a same-day flip)
        if cur == 0 and not stopped_out:
            if zt > entry:
                cur = -1
            elif zt < -entry:
                cur = 1
        pos[t] = cur
    return pos


def positions_to_weights(pos: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Convert positions to (T x 2) dollar weights [w_Y, w_X], locking beta at entry."""
    pos = np.asarray(pos)
    beta = np.broadcast_to(np.asarray(beta, dtype=float), pos.shape)
    w = np.zeros((pos.size, 2))
    locked = np.nan
    prev = 0
    for t, p in enumerate(pos):
        if p != 0 and p != prev:          # new trade (or a flip): lock hedge ratio
            locked = beta[t]
        if p != 0:
            g = 1.0 + abs(locked)
            w[t, 0] = p / g
            w[t, 1] = -p * locked / g
        prev = p
    return w
