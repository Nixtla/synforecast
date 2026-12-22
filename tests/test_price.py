"""Tests for PriceGenerator."""

import numpy as np
import pytest

from synforecast.generators import PriceGenerator
from tests.helpers import assert_long_format, series_values


def _make(engine: str = "pandas", **overrides) -> PriceGenerator:
    params = {
        "min_length": 50,
        "max_length": 100,
        "freq": "D",
        "engine": engine,
        "seed": 42,
    }
    return PriceGenerator(**{**params, **overrides})


def test_long_format_and_determinism(engine: str) -> None:
    df = _make(engine).generate(n_series=3)
    assert_long_format(df, n_series=3, min_length=50, max_length=100)
    again = series_values(_make(engine).generate(n_series=3))
    for uid, vals in series_values(df).items():
        np.testing.assert_array_equal(vals, again[uid])


def test_only_the_regular_and_the_discounted_price() -> None:
    x = _make(
        price=(20, 20), change_rate=(0, 0), promo_share=(0.2, 0.2), discount=(0.25,) * 2
    ).generate_single_series(3000)
    assert set(np.unique(x)) == {15.0, 20.0}


def test_listed_prices_are_rounded_and_positive() -> None:
    x = _make(price=(0.01, 0.02), decimals=1).generate_single_series(500)
    assert x.min() >= 0.1
    np.testing.assert_allclose(x * 10, np.round(x * 10), atol=1e-9)
    raw = _make(decimals=None).generate_single_series(500)
    assert not np.allclose(raw * 100, np.round(raw * 100))


@pytest.mark.parametrize(
    "bad",
    [
        {"price": (0, 1)},
        {"discount": (0.5, 1.0)},
        {"promo_duration": (0.5, 3)},
        {"change_rate": (0.2, 0.1)},
        {"decimals": -1},
    ],
)
def test_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        _make(**bad)


@pytest.mark.stats
def test_change_rate_and_size() -> None:
    n = 200_000
    x = _make(
        change_rate=(0.01, 0.01), change_std=0.02, promo_share=(0, 0), decimals=None
    ).generate_single_series(n)
    moves = np.diff(np.log(x))
    moves = moves[moves != 0]
    assert abs(len(moves) - 0.01 * n) < 5 * np.sqrt(0.01 * n)
    assert abs(moves.std() - 0.02) < 5 * 0.02 / np.sqrt(2 * len(moves))
