"""Tests for ``synforecast.support``."""

import numpy as np
import pytest
from pydantic import ValidationError

from synforecast import CovariateEffects, GeneratorSpec, Support, generate_series
from synforecast.generators import PoissonProcessGenerator

CENTS = Support(low=0, step=0.01)


@pytest.mark.parametrize(
    ("support", "expected"),
    [
        (Support(), [-1.5, 0.004, 0.6, 2.0, np.nan]),
        (Support.named("nonnegative"), [0.0, 0.004, 0.6, 2.0, np.nan]),
        (Support.named("fraction"), [0.0, 0.004, 0.6, 1.0, np.nan]),
        (Support.named("count"), [0.0, 0.0, 1.0, 2.0, np.nan]),
        (Support.named("binary"), [0.0, 0.0, 1.0, 1.0, np.nan]),
        (CENTS, [0.0, 0.0, 0.6, 2.0, np.nan]),
        (Support(low=-2, high=2, step=0.5), [-1.5, 0.0, 0.5, 2.0, np.nan]),
        (Support(low=0, step=3), [0.0, 0.0, 0.0, 3.0, np.nan]),
    ],
)
def test_project_goes_to_the_nearest_value(support, expected) -> None:
    x = np.array([-1.5, 0.004, 0.6, 2.0, np.nan])
    out = support.project(x)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(support.project(out), out)
    assert support.contains(out)
    assert support.contains(x) == (support == Support())


def test_decimal_grids_are_exact() -> None:
    prices = np.arange(1, 200_000) / 100
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(CENTS.project(prices), prices)
    np.testing.assert_array_equal(CENTS.round_randomly(prices, rng), prices)
    noisy = np.nextafter(prices, np.inf)
    np.testing.assert_array_equal(CENTS.round_randomly(noisy, rng), prices)


@pytest.mark.parametrize("support", [CENTS, Support(step=1), Support(low=0, step=3)])
def test_random_rounding_is_unbiased(support) -> None:
    rng = np.random.default_rng(0)
    x = np.repeat([0.123, 1.5, 4.0], 100_000)
    out = support.round_randomly(x, rng)
    assert support.contains(out)
    assert np.abs(out - x).max() < support.step
    np.testing.assert_allclose(
        out.reshape(3, -1).mean(axis=1), x[::100_000], atol=0.01 * support.step
    )
    missing = support.round_randomly(np.array([np.nan, 3.0]), rng)
    np.testing.assert_array_equal(np.isnan(missing), [True, False])


@pytest.mark.parametrize("level", [1e6, 1e9, 1e12])
def test_random_rounding_keeps_small_effects_on_large_values(level) -> None:
    out = Support(low=0, step=1).round_randomly(
        np.full(100_000, level + 0.25), np.random.default_rng(0)
    )
    assert (out - level).mean() == pytest.approx(0.25, abs=0.01)
    assert not Support(step=1).contains(np.array([level + 0.25]))


@pytest.mark.parametrize("name", ["real", "nonnegative", "binary", "count"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_no_support_contains_infinity(name, value) -> None:
    support = Support.named(name)
    assert not support.contains(np.array([1.0, value]))
    np.testing.assert_array_equal(
        support.fits(np.array([1.0, value, np.nan])), [True, False, True]
    )


def test_random_rounding_stays_within_the_bounds() -> None:
    x = np.random.default_rng(0).normal(0.5, 1.0, 1000)
    out = Support.named("binary").round_randomly(x, np.random.default_rng(1))
    assert set(np.unique(out)) == {0.0, 1.0}
    assert (out[x <= 0] == 0).all() and (out[x >= 1] == 1).all()


def test_derived_supports() -> None:
    support = Support(low=0, high=10, step=0.5)
    assert support.scaled(4) == Support(low=0, high=40, step=2)
    assert support.continuous == Support(low=0, high=10)
    assert support.nonnegative and Support(low=2).nonnegative
    assert not Support().nonnegative and not Support(low=-1).nonnegative
    assert Support(low=1).bounds == (1, np.inf)


@pytest.mark.parametrize(
    "fields",
    [
        {"low": 1, "high": 0},
        {"low": 1, "high": 1},
        {"step": 0},
        {"step": -1},
        {"low": 0.5, "step": 1},
        {"high": 0.025, "step": 0.01},
        {"low": float("nan")},
        {"high": float("inf")},
        {"levels": 2},
    ],
)
def test_invalid_supports(fields) -> None:
    with pytest.raises(ValidationError):
        Support(**fields)


def test_a_changed_copy_derives_its_values_again() -> None:
    support = Support(low=0, high=10, step=1)
    assert support.native == (0.0, 10.0, 1.0)
    assert support.continuous == Support(low=0, high=10)
    changed = support.model_copy(update={"high": 20.0})
    assert changed.native == (0.0, 20.0, 1.0)
    assert changed.continuous == Support(low=0, high=20)
    with pytest.raises(ValidationError, match="multiples"):
        support.model_copy(update={"high": 9.5})


def test_generator_spec_support() -> None:
    def spec(**kw):
        return GeneratorSpec(generator=PoissonProcessGenerator, **kw)

    named = spec(support="count")
    assert named == spec(support=Support(low=0, step=1))
    assert named == spec(support={"low": 0, "step": 1})
    assert named.describe()["support"] == {"low": 0.0, "step": 1.0}
    assert "support" not in spec().describe() and spec() == spec(support="real")
    with pytest.raises(ValidationError, match="support must be one of"):
        spec(support="integer")
    with pytest.raises(ValidationError):
        spec(positive=True)


def test_covariate_effects_keep_the_support() -> None:
    df = generate_series(n_series=3, freq="D", min_length=200, max_length=200, seed=0)
    low = df["y"].min()
    counts = df.assign(y=np.round(20 * (df["y"] - low) / (df["y"].max() - low)))
    out = CovariateEffects(seed=0, n_augment=3).apply(counts, include_original=False)
    assert Support(low=0, step=1).contains(out["y"].to_numpy())
    capped = CovariateEffects(seed=0, n_augment=3, support=Support(low=0, high=20))
    y = capped.apply(counts, include_original=False)["y"].to_numpy()
    assert y.min() >= 0 and y.max() <= 20 and not Support(step=1).contains(y)
    with pytest.raises(ValueError, match="outside its support"):
        CovariateEffects(seed=0, support="binary").apply(counts)


def test_binary_supports_are_told_by_their_values() -> None:
    """Not by equality: with pydantic 2.0 it also compares cached properties."""
    named = Support.named("binary")
    assert named.is_binary and Support(low=0, high=1, step=1).is_binary
    _ = named.bounds
    assert named.is_binary and Support(low=0.0, high=1.0, step=1.0).is_binary
    others = (Support(), Support(low=0, high=1), Support(low=0, step=1))
    assert not any(support.is_binary for support in others)
