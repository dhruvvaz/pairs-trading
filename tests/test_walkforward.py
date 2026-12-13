import numpy as np
import pandas as pd
import pytest

from pairs.config import Config
from pairs.walkforward import METHODS, build_selections, make_windows, run_strategy

CFG = Config(formation_days=252, trading_days=126, top_n=2)


def test_windows_are_ordered_and_trading_periods_do_not_overlap(synthetic_prices):
    prices, _ = synthetic_prices
    ws = make_windows(prices, 252, 126)
    assert len(ws) == (len(prices) - 252) // 126
    for w in ws:
        assert w.formation[-1] < w.trading[0]
    for a, b in zip(ws, ws[1:]):
        assert a.trading[-1] < b.trading[0]


def test_selection_finds_the_planted_pairs(synthetic_prices):
    prices, universe = synthetic_prices
    ws = build_selections(prices, universe, CFG)
    for w in ws:
        best = {frozenset((p.y, p.x)) for p in w.selection.cointegration[:2]}
        assert frozenset(("A1", "A2")) in best
        assert frozenset(("B1", "B2")) in best


def test_selection_uses_only_formation_data(synthetic_prices):
    prices, universe = synthetic_prices
    poisoned = prices.copy()
    ws = make_windows(prices, 252, 126)
    poisoned.loc[ws[0].trading[0]:] *= np.exp(np.random.default_rng(0)
                                              .normal(0, 0.5, poisoned.loc[ws[0].trading[0]:].shape))
    a = build_selections(prices, universe, CFG)[0].selection
    b = build_selections(poisoned, universe, CFG)[0].selection
    assert [(p.y, p.x, p.pvalue) for p in a.cointegration] == \
           [(p.y, p.x, p.pvalue) for p in b.cointegration]


@pytest.mark.parametrize("method", METHODS)
def test_backtest_has_no_look_ahead(synthetic_prices, method):
    """Changing prices from day k onward must not change any return before day k."""
    prices, universe = synthetic_prices
    ws = build_selections(prices, universe, CFG)
    base = run_strategy(prices, ws, method, CFG, universe).net
    k = ws[0].trading[60]
    shocked = prices.copy()
    shocked.loc[k:] *= 1.3
    shocked.loc[k:, "A1"] *= 0.7
    ws2 = build_selections(shocked, universe, CFG)
    alt = run_strategy(shocked, ws2, method, CFG, universe).net
    pd.testing.assert_series_equal(base.loc[:k].iloc[:-1], alt.loc[:k].iloc[:-1])


def test_cointegration_strategy_profits_on_truly_cointegrated_data(synthetic_prices):
    """Sanity check: when the spread really is mean-reverting, the strategy
    should make money before costs."""
    prices, universe = synthetic_prices
    ws = build_selections(prices, universe, CFG)
    res = run_strategy(prices, ws, "static", CFG, universe)
    assert res.gross.sum() > 0
    assert len(res.trades) > 0
