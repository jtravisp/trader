"""S17 leveraged SPY trend filter (D39) and the leveraged-ETF tracking quality check."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from trader import calendar
from trader.backtest.panel import Panel
from trader.data.quality import check_leveraged_tracking
from trader.signals.library import REGISTRY
from trader.signals.spy import LEVER_WEIGHT


def _panel(spy: np.ndarray) -> Panel:
    sess = calendar.sessions(date(2024, 1, 2), date(2024, 12, 31))[: len(spy)]
    T = len(spy)
    syms = ["SHY", "SPY", "SSO", "UPRO"]
    close = np.column_stack([np.full(T, 80.0), spy, spy * 0.5, spy * 0.2])
    return Panel(dates=np.array([str(d) for d in sess], dtype="datetime64[D]"), symbols=syms, open=close, close=close,
                 raw_close=close, dollar_volume=np.full((T, 4), 1e9), is_etf=np.ones(4, dtype=bool))


@pytest.mark.parametrize("lever", ["SSO", "UPRO"])
def test_s17_matches_s14_state_with_the_lever_leg(lever):
    spy = np.concatenate([np.linspace(100, 120, 40), np.linspace(120, 90, 40)])
    p = _panel(spy)
    s14 = REGISTRY["S14"](sma=20, rebalance="daily").targets(p)
    s17 = REGISTRY["S17"](sma=20, rebalance="daily", lever=lever).targets(p)
    warm = np.all(np.isnan(s14), axis=1)
    assert np.array_equal(warm, np.all(np.isnan(s17), axis=1)) and warm[:19].all() and not warm[19:].any()
    on = s14[~warm, p.col("SPY")]  # S14: 1 risk-on, 0 risk-off
    assert set(on) == {0.0, 1.0}
    np.testing.assert_allclose(s17[~warm, p.col("SPY")], on * (1 - LEVER_WEIGHT))
    np.testing.assert_allclose(s17[~warm, p.col(lever)], on * LEVER_WEIGHT)
    np.testing.assert_allclose(s17[~warm, p.col("SHY")], 1 - on)
    other = "UPRO" if lever == "SSO" else "SSO"
    assert (s17[~warm, p.col(other)] == 0).all()
    np.testing.assert_allclose(np.nansum(s17[~warm], axis=1), 1.0)


def test_s17_rejects_unknown_lever():
    with pytest.raises(ValueError):
        REGISTRY["S17"](sma=20, rebalance="daily", lever="TQQQ").targets(_panel(np.linspace(100, 120, 40)))


def _bars(r_spy: np.ndarray, mult: float, bump: int | None = None) -> pl.DataFrame:
    sess = calendar.sessions(date(2024, 1, 2), date(2024, 12, 31))[: len(r_spy) + 1]
    spy = 100 * np.cumprod(np.concatenate([[1.0], 1 + r_spy]))
    lev = 100 * np.cumprod(np.concatenate([[1.0], 1 + mult * r_spy]))
    if bump is not None:
        lev[bump:] *= 0.5  # an unadjusted 2:1 split
    return pl.DataFrame({"symbol": ["SPY"] * len(sess) + ["SSO"] * len(sess), "date": list(sess) * 2,
                         "adj_close": np.concatenate([spy, lev])})


def test_tracking_check_passes_clean_and_catches_a_split():
    r = np.random.default_rng(0).normal(0, 0.01, 100)
    assert check_leveraged_tracking(_bars(r, 2.0), {"SSO": 2.0}) == []
    bad = check_leveraged_tracking(_bars(r, 2.0, bump=50), {"SSO": 2.0})
    assert len(bad) == 1 and bad[0].key == "SSO"
    missing = check_leveraged_tracking(_bars(r, 2.0), {"SSO": 2.0, "UPRO": 3.0})
    assert [i.key for i in missing] == ["UPRO"]
