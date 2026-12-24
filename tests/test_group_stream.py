"""The random stream behind the plan of a group."""

import math

import numpy as np
import pytest
from scipy import stats

from synforecast.groups.base import _log_uniform, _maybe, _Stream
from tests.helpers import assert_distribution, assert_mean

EXPECTED = (
    0.16418540751178423,
    3.2571280033058976,
    9,
    -3,
    [1, 0, 2, 3],
    # Its logarithm and cosine round differently from one platform to another
    pytest.approx(-0.46579496535361564, rel=1e-14, abs=0.0),
    6737705417552867328,
)


def test_streams_are_fixed_by_their_key() -> None:
    """These are what a recipe can be replayed from: they must not change."""
    rng = _Stream(3, 5, 0)
    drawn = (
        rng.random(),
        rng.uniform(2.0, 4.0),
        rng.integers(10),
        rng.integers(-3, 4),
        rng.permutation(4),
        rng.normal(),
        rng.seed(),
    )
    assert drawn == EXPECTED
    keys = [(3, 5, 0), (3, 5), (5, 3), (3, 5, 0, 0), (0, 3, 5), (2**64 * 3 + 5, 0)]
    assert len({_Stream(*key).random() for key in keys}) == len(keys)


@pytest.mark.stats
def test_draws_follow_their_distributions() -> None:
    rng = _Stream(1)
    n = 20_000
    assert_distribution(np.array([rng.normal() for _ in range(n)]), stats.norm())
    uniform = np.array([rng.uniform(-1.0, 3.0) for _ in range(n)])
    assert_distribution(uniform, stats.uniform(-1.0, 4.0))
    logs = [math.log(_log_uniform(rng, (0.5, 50.0))) for _ in range(n)]
    low = math.log(0.5)
    assert_distribution(np.array(logs), stats.uniform(low, math.log(50.0) - low))
    counts = np.bincount([rng.integers(2, 7) for _ in range(n)], minlength=7)
    assert (counts[:2] == 0).all() and stats.chisquare(counts[2:]).pvalue > 1e-6
    places = np.array([rng.permutation(4) for _ in range(n)])
    for place in places.T:
        assert stats.chisquare(np.bincount(place)).pvalue > 1e-6
    shares = np.array([rng.shares(3) for _ in range(n)])
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert_distribution(shares[:, 0], stats.beta(1, 2))
    # Neighbouring keys are independent
    first = np.array([_Stream(7, i).random() for i in range(n)])
    assert_distribution(first, stats.uniform())
    assert abs(np.corrcoef(first[1:], first[:-1])[0, 1]) < 5 / math.sqrt(n)
    chosen = np.array([_maybe(rng, 0.3, (1.0, 2.0)) is not None for _ in range(n)])
    assert_mean(chosen, 0.3, math.sqrt(0.21))
