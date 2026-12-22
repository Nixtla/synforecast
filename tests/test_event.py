"""Tests for EventGenerator."""

import numpy as np
import pytest

from synforecast.generators import EventGenerator
from tests.helpers import assert_long_format, series_values


def _make(engine: str = "pandas", **overrides) -> EventGenerator:
    params = {
        "min_length": 50,
        "max_length": 100,
        "freq": "h",
        "engine": engine,
        "seed": 42,
    }
    return EventGenerator(**{**params, **overrides})


def test_long_format_and_determinism(engine: str) -> None:
    df = _make(engine).generate(n_series=3)
    assert_long_format(df, n_series=3, min_length=50, max_length=100)
    again = series_values(_make(engine).generate(n_series=3))
    for uid, vals in series_values(df).items():
        np.testing.assert_array_equal(vals, again[uid])


def test_flags_are_binary_and_depths_stay_in_range() -> None:
    flags = _make(min_length=2000, max_length=2000).generate_single_series(2000)
    assert set(np.unique(flags)) == {0.0, 1.0}
    deep = _make(
        depth=(0.2, 0.6), active_share=(0.3, 0.3), duration=(10, 10)
    ).generate_single_series(2000)
    active = deep[deep > 0]
    assert active.min() >= 0.2 and active.max() <= 0.6
    # The depth is drawn per event, so it holds while the event lasts
    assert len(np.unique(active)) < 0.5 * len(active)


def test_periodic_events_repeat() -> None:
    x = _make(period=24, duration=(4, 4)).generate_single_series(240)
    np.testing.assert_array_equal(x[24:], x[:-24])
    assert x[:24].sum() == 4


def test_periodic_events_always_rest() -> None:
    """The default duration reaches past a short period, but no event does."""
    for period in (2, 7):
        x = _make(period=period, min_length=70, max_length=70).generate(n_series=60)
        for vals in series_values(x).values():
            assert 1 <= np.count_nonzero(vals[:period]) < period


@pytest.mark.parametrize(
    "bad",
    [
        {"active_share": (0.2, 0.1)},
        {"active_share": (0.0, 1.0)},
        {"duration": (0.5, 2.0)},
        {"depth": (0.0, 1.0)},
        {"period": 1},
        {"period": 7, "duration": (7, 9)},
    ],
)
def test_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        _make(**bad)


@pytest.mark.stats
def test_share_and_duration_match_their_parameters() -> None:
    n = 200_000
    x = _make(active_share=(0.1, 0.1), duration=(10, 10)).generate_single_series(n)
    starts = np.flatnonzero(np.diff(x) > 0)
    # About n * share / duration independent runs of geometric length
    runs = n * 0.1 / 10
    assert abs(x.sum() / len(starts) - 10) < 5 * 10 / np.sqrt(runs)
    assert abs(x.mean() - 0.1) < 5 * 0.1 * np.sqrt(2 / runs)
