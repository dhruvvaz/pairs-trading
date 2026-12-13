import numpy as np
import pytest

from pairs.backtest import pair_pnl, shift, trade_returns
from pairs.strategy import positions_to_weights, zscore_positions


def test_zscore_state_machine():
    z = np.array([0, 2.5, 1.0, 0.1, -0.2, -2.1, -1.0, 0.3, 0.0])
    pos = zscore_positions(z, entry=2.0, exit=0.0)
    assert pos.tolist() == [0, -1, -1, -1, 0, 1, 1, 0, 0]


def test_same_day_flip():
    pos = zscore_positions(np.array([-2.5, 2.5]), entry=2.0, exit=0.0)
    assert pos.tolist() == [1, -1]


def test_stop_loss_blocks_reentry_until_back_inside_entry():
    z = np.array([2.5, 4.5, 3.0, 1.5, 2.5])
    pos = zscore_positions(z, entry=2.0, exit=0.0, stop=4.0)
    assert pos.tolist() == [-1, 0, 0, 0, -1]


def test_weights_have_unit_gross_exposure_and_lock_beta():
    pos = np.array([0, 1, 1, 0, -1])
    beta = np.array([1.0, 2.0, 5.0, 1.0, 0.5])
    w = positions_to_weights(pos, beta)
    np.testing.assert_allclose(np.abs(w[[1, 2, 4]]).sum(axis=1), 1.0)
    np.testing.assert_allclose(w[1], [1 / 3, -2 / 3])
    np.testing.assert_allclose(w[2], w[1])          # beta locked at entry
    np.testing.assert_allclose(w[4], [-1 / 1.5, 0.5 / 1.5])


def test_shift():
    a = np.array([[1, 2], [3, 4], [5, 6]])
    assert shift(a, 1).tolist() == [[0, 0], [1, 2], [3, 4]]


def test_pnl_timing_with_one_day_lag():
    """Signal on day 1 -> trade at close of day 2 -> first return earned on day 3."""
    T = 8
    target = np.zeros((T, 2))
    target[1:4] = [0.5, -0.5]
    r = np.zeros((T, 2))
    r[2] = [0.10, 0.0]   # happens before we hold the position: must NOT count
    r[3] = [0.04, -0.02]
    pnl = pair_pnl(target, r, execution_lag=1, cost_bps=0, borrow_bps_annual=0)
    assert pnl.gross[2] == 0.0
    assert pnl.gross[3] == pytest.approx(0.5 * 0.04 + 0.5 * 0.02)


def test_costs_round_trip():
    T = 10
    target = np.zeros((T, 2))
    target[2:5] = [0.5, -0.5]
    pnl = pair_pnl(target, np.zeros((T, 2)), execution_lag=1, cost_bps=10,
                   borrow_bps_annual=0)
    # $1 traded to open and $1 to close, at 10bp each
    assert pnl.cost.sum() == pytest.approx(2 * 1.0 * 10 / 1e4)


def test_borrow_cost():
    T = 10
    target = np.zeros((T, 2))
    target[0:5] = [0.5, -0.5]
    pnl = pair_pnl(target, np.zeros((T, 2)), execution_lag=0, cost_bps=0,
                   borrow_bps_annual=252)
    held_short_days = 5
    assert pnl.cost.sum() == pytest.approx(held_short_days * 0.5 * 252 / 1e4 / 252)


def test_positions_forced_flat_at_window_end():
    T = 6
    target = np.tile([0.5, -0.5], (T, 1))
    pnl = pair_pnl(target, np.zeros((T, 2)), 1, 0, 0)
    assert np.all(pnl.executed[-1] == 0)


def test_trade_returns_sum_to_total_pnl():
    rng = np.random.default_rng(0)
    T = 60
    pos = zscore_positions(rng.normal(0, 1.5, T), 1.5, 0.0)
    w = positions_to_weights(pos, np.ones(T))
    pnl = pair_pnl(w, rng.normal(0, 0.01, (T, 2)), 1, 5, 25)
    trades = trade_returns(pnl)
    assert len(trades) > 0
    assert sum(t[2] for t in trades) == pytest.approx(pnl.net.sum())
