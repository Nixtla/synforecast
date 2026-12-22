"""Tests for ScheduleGenerator."""

import numpy as np
import pytest

from synforecast.generators import ScheduleGenerator
from tests.helpers import assert_long_format, series_values


def _make(engine: str = "pandas", **overrides) -> ScheduleGenerator:
    params = {
        "min_length": 50,
        "max_length": 100,
        "freq": "h",
        "engine": engine,
        "seed": 42,
    }
    return ScheduleGenerator(**{**params, **overrides})


def test_long_format_and_determinism(engine: str) -> None:
    df = _make(engine).generate(n_series=3)
    assert_long_format(df, n_series=3, min_length=50, max_length=100)
    again = series_values(_make(engine).generate(n_series=3))
    for uid, vals in series_values(df).items():
        np.testing.assert_array_equal(vals, again[uid])


@pytest.mark.parametrize("period", [1, 7, 24])
def test_repeats_and_reaches_the_peak(period: int) -> None:
    gen = _make(period=period, p_change=0.0, peak=(5, 5))
    for _ in range(20):
        x = gen.generate_single_series(period * 5)
        np.testing.assert_array_equal(x[period:], x[:-period])
        assert x.max() == 5
        np.testing.assert_array_equal(x, np.round(x))


def test_closed_segments() -> None:
    x = _make(p_closed=1.0, p_change=0.0, segments=(4, 4)).generate_single_series(240)
    assert len(np.unique(x)) == 2 and x.min() == 0


def test_peak_changes_once() -> None:
    gen = _make(p_change=1.0, period=1, segments=(1, 1), peak=(1, 1000))
    changes = [
        np.count_nonzero(np.diff(gen.generate_single_series(200))) for _ in range(20)
    ]
    assert max(changes) == 1 and np.mean(changes) > 0.8


@pytest.mark.parametrize(
    "bad", [{"period": 0}, {"segments": (0, 2)}, {"peak": (3, 2)}, {"p_closed": 1.5}]
)
def test_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        _make(**bad)


@pytest.mark.parametrize(
    "field, value", [("peak", (5, 4)), ("segments", (0, 3)), ("period", 10**12)]
)
def test_values_assigned_after_construction_are_checked(field, value) -> None:
    gen = _make()
    setattr(gen, field, value)
    with pytest.raises(ValueError, match=field):
        gen.generate(n_series=1)
