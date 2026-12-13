"""Pair selection, using ONLY formation-period data.

Three selectors:
1. cointegration  Engle-Granger test within each sector, plus sanity filters
                  (positive hedge ratio, half-life between min and max days).
2. distance       Gatev, Goetzmann & Rouwenhorst (2006): normalise each price
                  to start at 1, pick the pairs whose paths are closest
                  (smallest sum of squared differences).
3. random         Control group: random same-sector pairs. If the clever
                  selectors can't beat this, the selection adds nothing.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .stats import benjamini_hochberg, engle_granger, half_life


@dataclass
class Pair:
    y: str
    x: str
    sector: str
    alpha: float = 0.0
    beta: float = 1.0
    pvalue: float = float("nan")
    half_life: float = float("nan")
    spread_mean: float = 0.0
    spread_std: float = 1.0
    score: float = float("nan")     # ranking key (lower = better)
    bh_pass: bool = False

    @property
    def name(self) -> str:
        return f"{self.y}/{self.x}"


@dataclass
class Selection:
    cointegration: list[Pair] = field(default_factory=list)  # all tested pairs, sorted
    distance: list[Pair] = field(default_factory=list)       # all pairs, sorted by SSD
    n_tested: int = 0
    n_bh: int = 0


def sector_pairs(tickers: list[str], universe: dict[str, list[str]]):
    available = set(tickers)
    for sector, members in universe.items():
        members = [t for t in members if t in available]
        for a, b in itertools.combinations(members, 2):
            yield sector, a, b


def cointegration_candidates(log_prices: pd.DataFrame,
                             universe: dict[str, list[str]],
                             fdr_q: float = 0.05) -> tuple[list[Pair], int]:
    """Test every same-sector pair. Returns (pairs sorted by p-value, number passing BH)."""
    pairs = []
    for sector, a, b in sector_pairs(list(log_prices.columns), universe):
        res = engle_granger(log_prices[a].to_numpy(), log_prices[b].to_numpy(), a, b)
        y, x = log_prices[res.y].to_numpy(), log_prices[res.x].to_numpy()
        spread = y - res.beta * x - res.alpha
        pairs.append(Pair(y=res.y, x=res.x, sector=sector, alpha=res.alpha,
                          beta=res.beta, pvalue=res.pvalue,
                          half_life=half_life(spread),
                          spread_mean=float(spread.mean()),
                          spread_std=float(spread.std(ddof=1)),
                          score=res.pvalue))
    mask = benjamini_hochberg(np.array([p.pvalue for p in pairs]), fdr_q)
    for p, m in zip(pairs, mask):
        p.bh_pass = bool(m)
    pairs.sort(key=lambda p: p.score)
    return pairs, int(mask.sum())


def filter_cointegrated(pairs: list[Pair], top_n: int, max_pvalue: float,
                        min_hl: float, max_hl: float,
                        require_bh: bool = False) -> list[Pair]:
    chosen, used = [], set()
    for p in pairs:
        if len(chosen) >= top_n:
            break
        ok = (p.pvalue <= max_pvalue and p.beta > 0
              and min_hl <= p.half_life <= max_hl
              and (p.bh_pass or not require_bh))
        if ok:
            chosen.append(p)
    return chosen


def distance_candidates(prices: pd.DataFrame,
                        universe: dict[str, list[str]]) -> list[Pair]:
    norm = prices / prices.iloc[0]
    pairs = []
    for sector, a, b in sector_pairs(list(prices.columns), universe):
        d = (norm[a] - norm[b]).to_numpy()
        pairs.append(Pair(y=a, x=b, sector=sector, beta=1.0,
                          spread_mean=float(d.mean()),
                          spread_std=float(d.std(ddof=1)),
                          score=float(np.sum(d ** 2))))
    pairs.sort(key=lambda p: p.score)
    return pairs


def random_pairs(tickers: list[str], universe: dict[str, list[str]],
                 n: int, rng: np.random.Generator) -> list[Pair]:
    allp = list(sector_pairs(tickers, universe))
    idx = rng.choice(len(allp), size=min(n, len(allp)), replace=False)
    return [Pair(y=allp[i][1], x=allp[i][2], sector=allp[i][0]) for i in idx]


def select(prices_formation: pd.DataFrame, universe: dict[str, list[str]],
           fdr_q: float = 0.05) -> Selection:
    """Run all selectors on one formation window."""
    coint_pairs, n_bh = cointegration_candidates(np.log(prices_formation),
                                                 universe, fdr_q)
    return Selection(cointegration=coint_pairs,
                     distance=distance_candidates(prices_formation, universe),
                     n_tested=len(coint_pairs), n_bh=n_bh)
