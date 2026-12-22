"""Tests for StepGenerator."""

import numpy as np
import pytest

from synforecast.generators import StepGenerator
from tests.helpers import assert_long_format, series_values


def _make(engine: str = "pandas", **overrides) -> StepGenerator:
    params = {
        "min_length": 50,
        "max_length": 100,
        "freq": "h",
        "engine": engine,
        "seed": 42,
    }
    return StepGenerator(**{**params, **overrides})


@pytest.mark.parametrize("levels", ["normal", "binary", "walk", "lognormal"])
def test_long_format_and_determinism(engine: str, levels: str) -> None:
    df = _make(engine, levels=levels).generate(n_series=3)
    assert_long_format(df, n_series=3, min_length=50, max_length=100)
    again = series_values(_make(engine, levels=levels).generate(n_series=3))
    for uid, vals in series_values(df).items():
        np.testing.assert_array_equal(vals, again[uid])


def test_level_domains() -> None:
    assert set(np.unique(_make(levels="binary").generate_single_series(5000))) == {0, 1}
    assert _make(levels="lognormal").generate_single_series(5000).min() > 0


def test_ramp_is_a_trailing_mean_of_the_jumps() -> None:
    jumps = _make(hold=(30, 30)).generate_single_series(600)
    ramps = _make(hold=(30, 30), ramp=(8, 8)).generate_single_series(600)
    held = np.concatenate([np.full(7, jumps[0]), jumps])
    expected = np.convolve(held, np.ones(8) / 8, mode="valid")
    np.testing.assert_allclose(ramps, expected, atol=1e-9)


@pytest.mark.parametrize(
    "bad",
    [{"hold": (0.5, 2)}, {"hold": (9, 3)}, {"ramp": (0, 2)}, {"level_std": 0}],
)
def test_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        _make(**bad)


@pytest.mark.stats
def test_hold_time_and_level_std() -> None:
    n = 200_000
    x = _make(hold=(40, 40), level_std=2.0).generate_single_series(n)
    changes = np.flatnonzero(np.diff(x))
    levels = x[np.concatenate([[0], changes + 1])]
    m = len(levels)
    assert abs(n / m - 40) < 5 * 40 / np.sqrt(m)
    assert abs(levels.std() - 2.0) < 5 * 2.0 / np.sqrt(2 * m)
    assert abs(levels.mean()) < 5 * 2.0 / np.sqrt(m)


@pytest.mark.parametrize("hold", [(0.0, 50.0), (float("nan"), 50.0), (50.0, 2.0)])
def test_values_assigned_after_construction_are_checked(hold) -> None:
    """Assignment skips the constructor's validation; the native kernel would
    never reach the end of the series with such a hold time."""
    gen = _make()
    gen.hold = hold
    with pytest.raises(ValueError, match="hold"):
        gen.generate(n_series=1)
    with pytest.raises(ValueError, match="hold"):
        gen.generate_single_series(50)
