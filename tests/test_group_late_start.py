"""Tests for targets that start shortly before the forecast origin."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from synforecast import (
    Capacity,
    Closure,
    DriverSpec,
    FollowerSpec,
    ForecastSpec,
    GeneratorSpec,
    GroupOverlaySpec,
    GroupPrior,
    LateStart,
    Link,
    LinkedDrivers,
    RegressionSpec,
    Response,
    Support,
    constraint_driver_pool,
    default_driver_pool,
    event_driver_pool,
    linked_driver_pool,
    retail_prior,
)
from synforecast.generators import (
    DailyActiveUsersGenerator,
    EventGenerator,
    IntermittentDemandGenerator,
    PoissonProcessGenerator,
    PriceGenerator,
    SARIMAGenerator,
)

WHITE = GeneratorSpec(
    generator=SARIMAGenerator,
    params={"p": 0, "d": 0, "q": 0, "P": 0, "D": 0, "Q": 0, "noise_std": 1.0},
)
SALES = GeneratorSpec(generator=DailyActiveUsersGenerator, support="nonnegative")
FLAG = GeneratorSpec(
    generator=EventGenerator,
    params={"active_share": (0.2, 0.2), "duration": (3.0, 3.0)},
    support="binary",
)
SHARE = GeneratorSpec(
    generator=EventGenerator, params={"depth": (0.2, 1.0)}, support="fraction"
)
ITEMS = GeneratorSpec(generator=IntermittentDemandGenerator, support="count")
PRICE = GeneratorSpec(generator=PriceGenerator, support=Support(low=0, step=0.01))
VISITORS = GeneratorSpec(
    generator=PoissonProcessGenerator, params={"lambda_rate": 400.0}, support="count"
)
ALWAYS = LateStart(p=1.0)


class OwnPrice(PriceGenerator):
    """A price from outside the library, whose promotions are not known."""


STARTING = [
    DriverSpec(series=FLAG, scale="unit", starts_with_target=True),
    DriverSpec(series=ITEMS, starts_with_target=True),
    DriverSpec(series=PRICE, scale="relative", starts_with_target=True),
    DriverSpec(series=WHITE, starts_with_target=True),
]


def _starting(entry):
    """A copy of a pool entry whose covariates start with the target."""
    if isinstance(entry, GeneratorSpec):
        entry = DriverSpec(series=entry)
    if isinstance(entry, DriverSpec):
        return entry.model_copy(update={"starts_with_target": True})
    drivers = [_starting_follower(d) for d in entry.drivers]
    return entry.model_copy(update={"drivers": tuple(drivers)})


def _starting_follower(driver):
    return driver.model_copy(update={"starts_with_target": True})


def _prior(late=ALWAYS, length=(100, 160), horizon=(8, 20), overlays=None, **mechanism):
    fields = {"target_pool": [SALES], "driver_pool": STARTING, "late_start": late}
    return GroupPrior(
        mechanism=RegressionSpec(**{**fields, **mechanism}),
        length=length,
        horizon=horizon,
        overlays=overlays,
    )


POOL = [
    *default_driver_pool(),
    *linked_driver_pool(),
    *event_driver_pool(),
    *constraint_driver_pool(weight=3.0),
]
RICH = Response(p_lead=0.3, max_lead=6, max_lag=12, p_rebound=0.3, p_modulation=0.3)
MIXED = {
    "target_pool": [SALES, WHITE],
    "driver_pool": [*POOL, *map(_starting, POOL)],
    "response": RICH,
    "target_forecast": ForecastSpec(p=0.3),
    "forecast": ForecastSpec(p=0.5),
    "p_count": 0.4,
}


def _assert_blank(group) -> None:
    late = group.recipe["late_start"]
    opening = late["opening"]
    assert group.origin - opening == late["observed"] > 0
    shown = {entry["channel"]: entry["before"] for entry in late["channels"]}
    assert group.target_index in shown
    for channel, row in enumerate(group.values):
        if channel not in shown:
            assert np.isfinite(row).all()
            continue
        before = row[:opening]
        assert (
            np.isnan(before).all()
            if shown[channel] == "missing"
            else (not before.any())
        )
        assert np.isfinite(row[opening:]).all()


# -- the option ---------------------------------------------------------------------


def test_nothing_changes_without_it() -> None:
    plain = _prior(late=None)
    assert "late_start" not in plain.mechanism.model_dump()
    assert "starts_with_target" not in DriverSpec(series=WHITE).model_dump()
    never = _prior(late=LateStart(p=0.0)).sample(20, seed=1)
    for a, b in zip(plain.sample(20, seed=1), never, strict=True):
        np.testing.assert_array_equal(a.values, b.values)
        assert "late_start" not in b.recipe


def test_it_needs_a_horizon() -> None:
    with pytest.raises(ValidationError, match="horizon"):
        GroupPrior(mechanism=RegressionSpec(late_start=ALWAYS))


@pytest.mark.parametrize(
    "bad",
    [{"p": 1.1}, {"min_steps": 0}, {"max_share": 1.0}, {"ramp": (3, 2)}],
    ids=str,
)
def test_bad_settings_are_rejected(bad) -> None:
    with pytest.raises(ValidationError):
        LateStart(**bad)


def test_the_opening_follows_the_settings() -> None:
    late = LateStart(p=0.5, min_steps=4, max_share=0.25, ramp=(2, 5), p_missing=0.5)
    groups = _prior(late, length=(200, 200), horizon=(20, 20)).sample(400, seed=0)
    found = [g.recipe["late_start"] for g in groups if "late_start" in g.recipe]
    assert 0.4 < len(found) / 400 < 0.6
    steps = np.array([f["observed"] for f in found])
    assert steps.min() >= 4 and steps.max() <= 45 and np.median(steps) < 20
    assert {f["ramp"] for f in found} == {2, 3, 4, 5}
    zero = [
        next(c["before"] for c in f["channels"] if c["channel"] == g.target_index)
        for g in groups
        if (f := g.recipe.get("late_start"))
    ]
    assert 0.4 < np.mean([z == "zero" for z in zero]) < 0.6


def test_a_history_too_short_does_not_start_late() -> None:
    late = LateStart(p=1.0, min_steps=60)
    for group in _prior(late, length=(100, 100), horizon=(10, 10)).sample(5, seed=0):
        assert "late_start" not in group.recipe


# -- what is empty before the opening -------------------------------------------------


def test_channels_that_start_late_are_empty_until_then() -> None:
    kinds = {"Event": "zero", "Intermittent": "zero", "Price": "missing"}
    seen = set()
    for group in _prior().sample(60, seed=2):
        _assert_blank(group)
        shown = {
            c["channel"]: c["before"] for c in group.recipe["late_start"]["channels"]
        }
        assert set(shown) == set(range(len(group.roles)))
        for entry in group.recipe["channels"][1:]:
            name = entry["spec"]["generator"].rsplit(".", 1)[-1]
            expected = next((v for k, v in kinds.items() if k in name), "missing")
            assert shown[entry["channel"]] == expected
            seen.add(name)
    assert len(seen) == 4


def test_covariates_with_a_history_of_their_own_keep_it() -> None:
    pool = [*STARTING, DriverSpec(series=WHITE), DriverSpec(series=FLAG)]
    late = _prior(driver_pool=pool).sample(60, seed=3)
    plain = _prior(late=None, driver_pool=pool).sample(60, seed=3)
    kept = 0
    for a, b in zip(late, plain, strict=True):
        if a.recipe["attempt"]:
            continue
        _assert_blank(a)
        opening = a.recipe["late_start"]["opening"]
        starting = {c["channel"] for c in a.recipe["late_start"]["channels"]}
        for channel in a.covariate_indices:
            start = opening if channel in starting else 0
            np.testing.assert_array_equal(
                a.values[channel, start:], b.values[channel, start:]
            )
            kept += channel not in starting
    assert kept > 20


def test_every_relation_works_with_a_late_start() -> None:
    prior = _prior(LateStart(p=0.8), **MIXED)
    batch = prior.sample(150, seed=4)
    labels = set()
    for group in batch:
        json.dumps(group.recipe, allow_nan=False)
        if "late_start" in group.recipe:
            _assert_blank(group)
            for entry in group.recipe["channels"]:
                labels |= {k for k, v in entry.items() if v is True}
                labels |= {entry["kind"], *({"issued"} & set(entry))}
    assert labels >= {"consequence", "indirect", "target_forecast", "issued"}
    for i in (0, 60, 149):
        alone = prior.sample(1, seed=4, start_group=i, n_jobs=2, recipes=False)[0]
        np.testing.assert_array_equal(alone.values, batch[i].values)
        again = prior.replay(alone.recipe)
        np.testing.assert_array_equal(again.values, batch[i].values)
        assert again.recipe == batch[i].recipe


@pytest.mark.parametrize("apply_to", ["emitted", "drivers"])
def test_overlays_leave_the_time_before_the_opening_empty(apply_to) -> None:
    overlays = GroupOverlaySpec(
        shared_rate=1.0, local_rate=1.0, calendar_rate=1.0, apply_to=apply_to
    )
    for group in _prior(overlays=overlays).sample(40, seed=5):
        late = group.recipe["late_start"]
        for entry in late["channels"]:
            before = group.values[entry["channel"], : late["opening"]]
            empty = np.isnan(before) if entry["before"] == "missing" else before == 0
            assert empty.all()


# -- what the target responds to ------------------------------------------------------


@pytest.mark.parametrize(
    ("driver", "neutral"),
    [
        (DriverSpec(series=FLAG, scale="unit"), 0.0),
        (DriverSpec(series=ITEMS), 0.0),
        (DriverSpec(series=PRICE, scale="relative", sign=-1), None),
        (DriverSpec(series=WHITE), None),
        (DriverSpec(series=VISITORS), None),
    ],
    ids=["flag", "items", "price", "measured", "visitors"],
)
@pytest.mark.parametrize("overlaid", [False, True])
def test_the_target_matches_its_recipe(driver, neutral, overlaid) -> None:
    """A lagged effect of a covariate that starts late, computed again from what
    is shown: nothing before the opening matters. It includes the shared events of
    the covariate."""
    overlays = GroupOverlaySpec(
        shared_rate=1.0,
        shared_channels="covariates",
        local_rate=0.0,
        apply_to="drivers",
    )
    lag = 20
    prior = _prior(
        LateStart(p=1.0, max_share=0.95, ramp=(3, 6)),
        length=(24, 48),
        overlays=overlays if overlaid else None,
        driver_pool=[driver.model_copy(update={"starts_with_target": True})],
        response=Response(edge_kinds=("linear",), max_lag=lag, p_adstock=0.0),
        n_covariates=(1, 1),
        p_null=0.0,
        p_persistence=0.0,
        p_target_ar=0.0,
        p_multiplicative=1.0,
    )
    lags, longer = set(), 0
    for group in prior.sample(150, seed=6, components=True):
        recipe, late = group.recipe, group.recipe["late_start"]
        if recipe["composition"] != "multiplicative":
            continue
        (term,), entry, start = recipe["terms"], recipe["channels"][1], late["opening"]
        x = group.values[entry["channel"]].copy()
        rest = entry["calibration_mean"] if neutral is None else neutral
        x[:start] = rest
        if driver.scale == "unit":
            z, scale = x, recipe["unit_effect_scale"]
        else:
            z = (x - entry["calibration_mean"]) / entry["calibration_std"]
            scale = recipe["effect_scale"]
        lags.add(term["lag"])
        steps = np.arange(start, group.length)
        # Nothing moved before the first step either
        before = np.full(term["lag"], z[0])
        effect = scale * term["coef"] * np.concatenate([before, z])[steps]
        longer += term["lag"] > start
        if driver.scale == "window":
            effect -= scale * recipe["effect_center"]
        np.testing.assert_allclose(group.components["effect"][steps], effect, atol=1e-8)
        level = np.minimum((steps - start + 1) / (late["ramp"] + 1), 1.0)
        np.testing.assert_allclose(
            group.values[group.target_index, steps],
            group.components["base"][steps] * np.exp(effect) * level,
            rtol=1e-8,
        )
    assert len(lags) > 3 and longer > 3


def test_a_covariate_with_a_high_level_does_not_rest_at_zero() -> None:
    """Zero is many stds below it, which persistence and feedback of the target
    would carry past the opening: the target stays at the level it has without a
    late start."""
    settings = {
        "driver_pool": [_starting(VISITORS)],
        "response": Response(edge_kinds=("linear",), max_lag=20, p_adstock=1.0),
        "n_covariates": (1, 1),
        "p_null": 0.0,
        "p_persistence": 1.0,
        "p_target_ar": 1.0,
        "p_multiplicative": 1.0,
        "log_effect_std": (0.7, 0.7),
    }
    late = _prior(LateStart(p=1.0, ramp=(0, 0)), **settings)
    for group in late.sample(60, seed=17, components=True):
        recipe, opening = group.recipe, group.recipe["late_start"]["opening"]
        entry = recipe["channels"][1]
        assert entry["calibration_mean"] > 10 * entry["calibration_std"]
        assert recipe["composition"] == "multiplicative"
        (shown,) = (
            c["before"]
            for c in recipe["late_start"]["channels"]
            if c["channel"] == entry["channel"]
        )
        assert shown == "zero" and not group.values[entry["channel"], :opening].any()
        # At zero the log effect would be 0.7 * mean / std, here at least 7
        assert np.abs(group.components["effect"]).max() < 5


def test_promotions_before_the_opening_never_have_an_effect() -> None:
    """Also not through a lag, a distributed lag, a rebound or persistence that
    reaches back into the calibration window, which has promotions."""
    prior = _prior(
        LateStart(p=1.0, max_share=0.95),
        length=(24, 48),
        horizon=(6, 6),
        driver_pool=STARTING[:1],
        response=Response(
            edge_kinds=("linear",),
            max_lag=20,
            p_adstock=1.0,
            adstock_decay=(0.9, 0.95),
            p_rebound=1.0,
        ),
        p_persistence=1.0,
        n_covariates=(1, 1),
        p_null=0.0,
    )
    early = 0
    for group in prior.sample(100, seed=13, components=True):
        opening = group.recipe["late_start"]["opening"]
        flag = group.values[group.covariate_indices[0]]
        moved = np.flatnonzero(flag)
        first = moved[0] if moved.size else group.length
        first = min(first + group.recipe["terms"][0]["lag"], group.length)
        assert not group.components["effect"][:first].any()
        early += first > opening
        if first < group.length:
            assert group.components["effect"][first] != 0
    assert early > 50


@pytest.mark.parametrize("starts", [False, True])
@pytest.mark.parametrize("follower", [WHITE, FLAG], ids=["measured", "flag"])
def test_what_follows_a_covariate_sees_it_at_rest_before_the_opening(
    follower, starts
) -> None:
    """A series that only follows promotions, late and spread out, stays where it is
    until the first one after the opening, whatever came before."""
    link = Link(
        share=(1.0, 1.0),
        edge_kinds=("linear",),
        max_lag=12,
        p_adstock=1.0,
        adstock_decay=(0.9, 0.95),
    )
    linked = LinkedDrivers(
        source=WHITE,
        drivers=(
            FollowerSpec(series=FLAG, starts_with_target=True),
            FollowerSpec(series=follower, starts_with_target=starts),
        ),
        link=link,
        p_chain=1.0,
        n_hidden=(0, 0),
    )
    prior = _prior(
        LateStart(p=1.0, max_share=0.95),
        length=(48, 48),
        horizon=(6, 6),
        driver_pool=[linked],
        n_covariates=(2, 2),
        p_null=0.0,
    )
    waited = after = 0
    for group in prior.sample(150, seed=14):
        opening = group.recipe["late_start"]["opening"]
        for one, other in ((1, 2), (2, 1)):
            entry = group.recipe["channels"][one]
            cause = entry["link"]["causes"][0]
            parent = group.recipe["channels"][other]
            if cause.get("channel") == parent["channel"]:
                break
        else:
            continue
        starting = {c["channel"] for c in group.recipe["late_start"]["channels"]}
        if parent["channel"] not in starting:
            continue
        if (entry["channel"] in starting) != starts:
            continue
        x, flag = (group.values[e["channel"]] for e in (entry, parent))
        moved = np.flatnonzero(flag)
        first = moved[0] if moved.size else group.length
        first = min(first + cause["lag"], group.length)
        still = x[opening if starts else 0 : first]
        if follower is FLAG:
            assert not still.any()
        elif still.size:
            np.testing.assert_allclose(still, still[0], atol=1e-9)
        waited += first > opening
        after += first < group.length and x[first] != x[first - 1]
    assert waited > 20 and after > 5


@pytest.mark.parametrize("starts", [False, True])
def test_a_flag_follows_the_promotions_of_a_late_price(starts) -> None:
    """Not its other steps, nor promotions from before the opening. Without
    ``starts`` the price has a history, but can follow a flag that has none."""
    price = GeneratorSpec(
        generator=PriceGenerator,
        params={"change_rate": (0.0, 0.0), "promo_share": (0.2, 0.2), "decimals": None},
        support="nonnegative",
    )
    linked = LinkedDrivers(
        source=FLAG,
        drivers=(
            FollowerSpec(series=FLAG, starts_with_target=True),
            FollowerSpec(series=price, scale="relative", starts_with_target=starts),
            FollowerSpec(series=SHARE),
        ),
        link=Link(share=(1.0, 1.0), max_lag=6),
        p_chain=1.0,
        n_hidden=(0, 0),
    )
    prior = _prior(
        LateStart(p=1.0, max_share=0.95),
        driver_pool=[linked],
        n_covariates=(3, 3),
        p_null=0.0,
    )
    compared = after_flag = 0
    for group in prior.sample(150, seed=15):
        opening = group.recipe["late_start"]["opening"]
        entries = {e["channel"]: e for e in group.recipe["channels"][1:]}
        for entry in entries.values():
            (cause,) = entry["link"]["causes"]
            parent = entries.get(cause.get("channel"))
            if entry["spec"] != SHARE.describe() or parent is None:
                continue
            if parent["spec"] != price.describe():
                continue
            on = group.values[entry["channel"]] > 0
            path, lag = group.values[parent["channel"]], cause["lag"]
            if starts:
                assert not on[: opening + lag].any()
            promoted = path < np.nanmax(path) - 1e-9
            if on[lag:].all() or not promoted.any():
                continue
            np.testing.assert_array_equal(on[lag:], promoted[: path.size - lag])
            compared += 1
            after_flag += "channel" in parent["link"]["causes"][0]
    assert compared > 10 and after_flag > 5


@pytest.mark.parametrize("decay", [None, 0.9])
@pytest.mark.parametrize("cause", ["covariate", "price", "target"])
def test_the_time_before_the_opening_is_no_event(cause, decay) -> None:
    """A flag that takes the lowest values as events does not take the zeros from
    before the opening for them, not even late or spread out. Nor is the mean at
    which a price rests a discount."""
    own = GeneratorSpec(generator=OwnPrice, support="nonnegative")
    series = own if cause == "price" else ITEMS
    linked = LinkedDrivers(
        source=WHITE,
        drivers=(
            FollowerSpec(series=series, starts_with_target=True),
            FollowerSpec(series=SHARE),
        ),
        link=Link(
            share=(1.0, 1.0),
            max_lag=6,
            sign=-1,
            p_adstock=float(decay is not None),
            adstock_decay=(decay or 0.5, decay or 0.5),
        ),
        p_chain=1.0,
        p_consequence=float(cause == "target"),
        n_hidden=(0, 0),
    )
    prior = _prior(
        LateStart(p=1.0, max_share=0.95),
        driver_pool=[linked],
        n_covariates=(2, 2),
        n_informative=(1, 1),
        p_null=0.0,
    )
    compared = after = 0
    for group in prior.sample(200, seed=16):
        opening = group.recipe["late_start"]["opening"]
        target, *entries = group.recipe["channels"]
        parents = [target] if cause == "target" else entries
        (flag,) = (e for e in entries if e["spec"] == SHARE.describe())
        (link,) = flag["link"]["causes"]
        parent = [e for e in parents if e["channel"] == link.get("channel")]
        if not parent or parent[0] is flag:
            continue
        on = group.values[flag["channel"]] > 0
        assert not on[: opening + link["lag"]].any()
        compared += 1
        after += on.any()
    assert compared > 20 and after > 5


def test_nothing_waits_for_a_capacity_when_the_target_opens() -> None:
    """Demand from before the opening is not served after it, also when every
    covariate has a history of its own."""
    capacity = DriverSpec(
        series=PRICE,
        response=Capacity(ratio=(0.7, 0.7), p_backlog=1.0, backlog=(1.0, 1.0)),
    )
    prior = _prior(
        LateStart(p=1.0, ramp=(0, 0), p_missing=0.0),
        driver_pool=[capacity],
        n_covariates=(1, 1),
        p_null=0.0,
        p_target_ar=0.0,
    )
    limited = 0
    for group in prior.sample(60, seed=15, components=True):
        (term,), opening = group.recipe["terms"], group.recipe["late_start"]["opening"]
        cap = term["reference"] * group.values[group.covariate_indices[0]]
        demand, y = group.components["base"], group.values[group.target_index]
        waiting = 0.0
        for t in range(opening, group.length):
            if t >= term["lag"]:
                wanted = demand[t] + waiting
                expected = min(wanted, cap[t - term["lag"]])
                np.testing.assert_allclose(y[t], expected, rtol=1e-8)
                waiting = wanted - expected
                limited += waiting > 0
    assert limited > 100


@pytest.mark.parametrize("linked", [False, True])
def test_effects_are_as_strong_as_without_a_late_start(linked) -> None:
    pool = STARTING
    if linked:
        fields = {"p_chain": 0.5, "p_consequence": 0.5, "n_causes": (1, 2)}
        drivers = [FollowerSpec(series=s) for s in (FLAG, WHITE, PRICE, VISITORS)]
        entry = LinkedDrivers(source=FLAG, drivers=drivers, **fields)
        pool = [_starting(entry)]
    late = _prior(driver_pool=pool, n_covariates=(2, 4)).sample(60, seed=7)
    plain = _prior(None, driver_pool=pool, n_covariates=(2, 4)).sample(60, seed=7)
    compared = 0
    for a, b in zip(late, plain, strict=True):
        if a.recipe["attempt"] or b.recipe["attempt"]:
            continue
        for name in ("effect_scale", "effect_center", "calibration", "terms"):
            assert a.recipe[name] == b.recipe[name]
        for x, y in zip(a.recipe["channels"], b.recipe["channels"], strict=True):
            # The target before the opening, which sets the scale of what follows
            # it, has covariates at rest
            assert x == y or x.get("consequence")
        compared += 1
    assert compared > 40


@pytest.mark.parametrize(
    ("follower", "share"), [(WHITE, 0.8), (FLAG, 1.0)], ids=["measured", "flag"]
)
@pytest.mark.parametrize("p_missing", [0.0, 1.0])
def test_what_follows_a_late_target_does_so_as_without_a_late_start(
    follower, share, p_missing
) -> None:
    """The empty history of the target sets neither the scale nor the events of the
    series that follow it: they are the same once they read the open target."""
    linked = LinkedDrivers(
        source=WHITE,
        drivers=(follower, follower),
        link=Link(
            share=(share, share), edge_kinds=("linear",), max_lag=6, p_adstock=0.0
        ),
        p_consequence=1.0,
    )
    settings = {
        "driver_pool": [linked],
        "n_covariates": (2, 2),
        "n_informative": (1, 1),
        "p_null": 0.0,
    }
    start = LateStart(p=1.0, ramp=(0, 0), p_missing=p_missing)
    pairs = zip(
        _prior(start, **settings).sample(60, seed=18),
        _prior(None, **settings).sample(60, seed=18),
        strict=True,
    )
    compared = moved = 0
    for late, plain in pairs:
        if late.recipe["attempt"] or plain.recipe["attempt"]:
            continue
        (entry,) = (e for e in late.recipe["channels"] if e.get("consequence"))
        (cause,) = entry["link"]["causes"]
        first = late.recipe["late_start"]["opening"] + cause["lag"]
        a, b = (g.values[entry["channel"]] for g in (late, plain))
        np.testing.assert_allclose(a[first:], b[first:], rtol=1e-9, atol=1e-9)
        compared += first < late.length
        moved += not np.allclose(a[:first], b[:first])
    assert compared > 40 and moved > 20


def test_counts_keep_their_level_and_ramp_up() -> None:
    settings = {
        "p_count": 1.0,
        "count_mean": (50.0, 50.0),
        "driver_pool": [DriverSpec(series=WHITE)],
        "p_null": 1.0,
        "p_target_ar": 0.0,
    }
    late = LateStart(p=1.0, min_steps=30, ramp=(9, 9), p_missing=0.0)
    groups = _prior(late, length=(120, 120), horizon=(10, 10), **settings).sample(
        3000, seed=8, components=True
    )
    ratio = np.zeros(20)
    for group in groups:
        y, start = group.values[group.target_index], group.recipe["late_start"]
        assert (y == np.round(y)).all()
        steps = slice(start["opening"], start["opening"] + 20)
        ratio += y[steps] / group.components["base"][steps] / 3000
    expected = np.minimum(np.arange(1, 21) / 10, 1.0)
    np.testing.assert_allclose(ratio, expected, atol=0.05)


def test_a_closure_that_starts_late_leaves_the_target_open() -> None:
    closed = DriverSpec(series=FLAG, response=Closure(level=(0.0, 0.0)))
    prior = _prior(
        LateStart(p=1.0, p_missing=0.0),
        driver_pool=[_starting(closed)],
        n_covariates=(1, 1),
        p_null=0.0,
    )
    for group in prior.sample(20, seed=9):
        opening = group.recipe["late_start"]["opening"]
        flag = group.values[group.covariate_indices[0], opening:]
        assert not group.values[group.target_index, opening:][flag > 0].any()


# -- redraws --------------------------------------------------------------------------


def test_every_late_target_sells_before_the_origin() -> None:
    sparse = GeneratorSpec(
        generator=IntermittentDemandGenerator,
        params={"demand_probability": 0.2},
        support="count",
    )
    redrawn = 0
    for group in _prior(target_pool=[sparse], p_target_ar=0.0).sample(200, seed=10):
        redrawn += any("between the opening" in f for f in group.recipe["failures"])
        if late := group.recipe.get("late_start"):
            y = group.values[group.target_index]
            assert y[late["opening"] : group.origin].any()
    assert redrawn > 10


def test_the_last_redraw_does_not_start_late() -> None:
    """So a target that hardly sells does not end the whole call."""
    rare = GeneratorSpec(
        generator=IntermittentDemandGenerator,
        params={"demand_probability": 0.03},
        support="count",
    )
    fields = {"target_pool": [rare], "p_target_ar": 0.0, "p_multiplicative": 1.0}
    late = LateStart(p=1.0, max_share=0.1)
    prior = _prior(late, **fields)
    last = [g for g in prior.sample(60, seed=19) if "late_start" not in g.recipe]
    assert len(last) > 5
    assert {g.recipe["attempt"] for g in last} == {5}
    again = prior.replay(last[0].recipe)
    np.testing.assert_array_equal(again.values, last[0].values)


@pytest.mark.parametrize("target", [SALES, WHITE], ids=["sales", "measured"])
def test_overlays_leave_some_history(target) -> None:
    """Missing values may not take all there is between the opening and the
    origin."""
    overlays = GroupOverlaySpec(shared_rate=0.0, local_rate=0.0, observability_rate=1.0)
    late = LateStart(p=1.0, max_share=0.05)
    redrawn = 0
    for group in _prior(late, overlays=overlays, target_pool=[target]).sample(
        300, seed=20
    ):
        redrawn += any("between the opening" in f for f in group.recipe["failures"])
        if start := group.recipe.get("late_start"):
            y = group.values[group.target_index, start["opening"] : group.origin]
            y = y[np.isfinite(y)]
            assert y.size and (target is WHITE or y.any())
    assert redrawn > 3


def test_overlays_are_sized_on_what_is_shown() -> None:
    """Not on a level shift from zero at the opening."""
    flat = GeneratorSpec(
        generator=SARIMAGenerator,
        params={**WHITE.params, "noise_std": 1.0, "mean": 100.0},
        support="nonnegative",
    )
    overlays = GroupOverlaySpec(local_rate=0.0, shared_rate=1.0)
    prior = _prior(
        LateStart(p=1.0, min_steps=40, ramp=(0, 0), p_missing=0.0),
        overlays=overlays,
        target_pool=[flat],
        p_null=1.0,
        p_target_ar=0.0,
    )
    moved = 0
    for group in prior.sample(60, seed=21, components=True):
        opening = group.recipe["late_start"]["opening"]
        y, base = group.values[group.target_index], group.components["base"]
        change = np.abs(y - base)[opening:]
        assert change.max() < 40 * base[opening:].std()
        moved += change.max() > 0
    assert moved > 30


# -- given series ---------------------------------------------------------------------


def test_given_series_can_start_late() -> None:
    rng = np.random.default_rng(0)
    series = [np.round(20 + 5 * rng.normal(size=n)).clip(1) for n in (90, 150)]
    series += [rng.normal(size=120), series[0].copy()]
    series[3][60:75] = np.nan
    series += [series[3]] * 12
    batch = _prior(p_multiplicative=1.0).sample_onto(series, seed=1)
    gaps = 0
    for i, (group, given) in enumerate(zip(batch, series, strict=True)):
        late, y = group.recipe["late_start"], group.values[group.target_index]
        opening = late["opening"]
        before = next(
            c["before"] for c in late["channels"] if c["channel"] == group.target_index
        )
        assert before == "missing" if i == 2 else before in ("zero", "missing")
        gaps += before == "zero" and np.isnan(given[:opening]).any()
        np.testing.assert_array_equal(np.isnan(y[opening:]), np.isnan(given[opening:]))
        # Before it the target is empty, also in the gaps of the series
        empty = np.isnan(y[:opening]) if before == "missing" else y[:opening] == 0
        assert empty.all()
        if i != 2:
            observed = y[opening:][np.isfinite(y[opening:])]
            np.testing.assert_array_equal(observed, np.round(observed))
            assert (observed >= 0).all()
    assert gaps > 2


def test_the_future_of_a_given_series_does_not_change_its_past() -> None:
    rng = np.random.default_rng(1)
    given = np.round(30 + 6 * rng.normal(size=140))
    prior = _prior(LateStart(p=1.0, ramp=(4, 8)), horizon=(20, 20))
    changed = given.copy()
    changed[120:] = -3.5
    for seed in range(12):
        a, b = (prior.sample_onto([y], seed=seed)[0] for y in (given, changed))
        assert a.recipe["late_start"] == b.recipe["late_start"]
        np.testing.assert_array_equal(a.values[:, :120], b.values[:, :120])


def test_a_given_series_without_recent_sales_does_not_start_late() -> None:
    given = np.zeros(120)
    given[:40] = np.arange(40) % 7
    # An additive effect would sell something
    prior = _prior(
        LateStart(p=1.0, max_share=0.3),
        driver_pool=[STARTING[0]],
        p_multiplicative=1.0,
    )
    (group,) = prior.sample_onto([given], seed=0)
    assert "late_start" not in group.recipe and group.values[group.target_index].any()
    failures = group.recipe["failures"]
    assert len(failures) == 5 and all("between the opening" in f for f in failures)
    # Without redraws there is no other start to try
    strict = prior.model_copy(update={"max_redraws": 0})
    with pytest.raises(RuntimeError, match="between the opening"):
        strict.sample_onto([given], seed=0)


# -- the retail preset ----------------------------------------------------------------


def test_retail_promotions_start_with_the_store() -> None:
    plain = retail_prior()
    assert plain.mechanism.late_start is None
    late = retail_prior(late_start=ALWAYS)
    full = 0
    for group in late.sample(80, seed=11):
        shown = {c["channel"] for c in group.recipe["late_start"]["channels"]}
        for entry in group.recipe["channels"][1:]:
            series = entry["spec"]["params"]
            own = "period" in series or "active_share" in series
            assert (entry["channel"] in shown) != own
            full += own
    assert full > 10


def test_more_items_on_promotion_never_sell_less() -> None:
    seen = 0
    for group in retail_prior(length=(64, 64)).sample(200, seed=12):
        for entry in group.recipe["channels"][1:]:
            if "IntermittentDemand" not in entry["spec"]["generator"]:
                continue
            x = group.values[entry["channel"]]
            assert (x == np.round(x)).all() and x.min() >= 0
            terms = [
                t
                for t in group.recipe["terms"]
                if t["driver_channel"] == entry["channel"]
            ]
            if terms:
                assert {t["kind"] for t in terms} == {"saturating"}
                assert terms[0]["coef"] > 0 and sum(t["coef"] for t in terms) > 0
                seen += 1
    assert seen > 20
