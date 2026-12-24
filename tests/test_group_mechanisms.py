"""Tests for the covariate mechanisms of ``synforecast.groups``: response
shapes, rules, issued forecasts, forecast origins, followers, domain presets
and composition onto given series."""

import json
import os
import signal
import time
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import pytest
from pydantic import ValidationError

from synforecast import (
    Capacity,
    Closure,
    CoupledSpec,
    DriverSpec,
    EnergySimulator,
    FixedRegressionSpec,
    FollowerSpec,
    ForecastSpec,
    GeneratorSpec,
    GroupBatch,
    GroupOverlaySpec,
    GroupPrior,
    Link,
    LinkedDrivers,
    ObservationSpec,
    RegressionSpec,
    Response,
    SimulationSpec,
    SourceSpec,
    Support,
    Term,
    constraint_driver_pool,
    default_driver_pool,
    default_target_pool,
    energy_prior,
    event_driver_pool,
    linked_driver_pool,
    retail_prior,
)
from synforecast.generators import (
    EventGenerator,
    PoissonProcessGenerator,
    PriceGenerator,
    SARIMAGenerator,
    ScheduleGenerator,
    StepGenerator,
)
from synforecast.groups import (
    Simulator,
    System,
    SystemResponse,
    regression,
)
from synforecast.groups import prior as prior_module

WHITE = GeneratorSpec(
    generator=SARIMAGenerator,
    params={"p": 0, "d": 0, "q": 0, "P": 0, "D": 0, "Q": 0, "noise_std": 1.0},
)
COUNTS = GeneratorSpec(
    generator=PoissonProcessGenerator, params={"lambda_rate": 20.0}, support="count"
)
FLAG = GeneratorSpec(
    generator=EventGenerator,
    params={"active_share": (0.1, 0.1), "duration": (5.0, 5.0)},
    support="binary",
)
LEVELS = GeneratorSpec(
    generator=StepGenerator,
    params={"levels": "lognormal", "level_std": 0.3, "hold": (20.0, 20.0)},
    support="nonnegative",
)
SHARE = GeneratorSpec(
    generator=EventGenerator, params={"depth": (0.2, 1.0)}, support="fraction"
)
PRICE = GeneratorSpec(generator=PriceGenerator, support=Support(low=0, step=0.01))
BINARY_STEPS = GeneratorSpec(
    generator=StepGenerator, params={"levels": "binary"}, support="binary"
)
PROMOTION = DriverSpec(series=FLAG, scale="unit")
CLOSED = DriverSpec(series=FLAG, response=Closure())
CAPPED = DriverSpec(series=LEVELS, response=Capacity())
CAPPED_FOLLOWER = FollowerSpec(series=LEVELS, response=Capacity())
# A price that only moves with promotions, which a flag shows too
CAMPAIGN = LinkedDrivers(
    source=FLAG,
    drivers=[
        FollowerSpec(
            series=GeneratorSpec(
                generator=PriceGenerator,
                params={"change_rate": (0.0, 0.0)},
                support=Support(low=0, step=0.01),
            ),
            scale="relative",
            sign=-1,
        ),
        FollowerSpec(series=FLAG, scale="unit", sign=1),
    ],
    link=Link(share=(0.6, 1.0)),
)
# One known-future linear covariate on a white base, nothing else
PLAIN = {
    "target_pool": [WHITE],
    "driver_pool": [WHITE],
    "n_covariates": (1, 1),
    "n_informative": (1, 1),
    "p_null": 0.0,
    "p_known_future": 1.0,
    "edge_kinds": ["linear"],
    "max_lag": 0,
    "p_interaction": 0.0,
    "p_adstock": 0.0,
    "p_persistence": 0.0,
    "p_target_ar": 0.0,
    "p_multiplicative": 0.0,
}
EVERYTHING = {
    "p_lead": 0.3,
    "max_lead": 12,
    "p_oscillation": 0.5,
    "p_rebound": 0.3,
    "p_modulation": 0.3,
    "event_effect_std": (0.0, 0.8),
    "driver_pool": [
        CAMPAIGN,
        *linked_driver_pool(),
        *default_driver_pool(),
        *event_driver_pool(),
        *constraint_driver_pool(weight=3.0),
    ],
    "target_forecast": ForecastSpec(p=0.3),
    "forecast": ForecastSpec(p=0.4),
    "p_count": 0.3,
}


def _regression(**fields) -> RegressionSpec:
    """A RegressionSpec; fields of :class:`Response` go to its ``response``."""
    shape = {k: fields.pop(k) for k in list(fields) if k in Response.model_fields}
    return RegressionSpec(**fields, response=Response(**shape))


def _plain(length=400, horizon=None, **overrides) -> GroupPrior:
    return GroupPrior(
        mechanism=_regression(**{**PLAIN, **overrides}),
        length=(length, length),
        horizon=horizon,
    )


def _fixed(terms, drivers=(WHITE,), length=200, **kw) -> GroupPrior:
    mechanism = FixedRegressionSpec(drivers=drivers, terms=terms, **kw)
    return GroupPrior(mechanism=mechanism, length=(length, length), burn_in=64)


def _assert_observes(y, expected, support) -> None:
    """``y`` is the composed ``expected``, up to rounding on the grid of a
    support."""
    if support.step is None:
        np.testing.assert_allclose(y, expected)
    else:
        assert support.contains(y)
        assert np.abs(y - expected).max() < support.step


def _xy(group):
    return (
        group.values[group.covariate_indices[0]],
        group.values[group.target_index],
    )


def _simulation(targets=("load", "solar", "wind", "price"), **kw) -> SimulationSpec:
    return SimulationSpec(simulator=EnergySimulator(targets=targets), **kw)


PRIORS = {
    "everything": GroupPrior(
        mechanism=_regression(**EVERYTHING),
        length=(100, 300),
        horizon=(8, 48),
    ),
    "retail": retail_prior(length=(120, 200)),
    "followers": GroupPrior(
        mechanism=CoupledSpec(targets="followers"), length=(100, 200), horizon=(8, 8)
    ),
    "energy": GroupPrior(
        mechanism=_simulation(n_distractors=(0, 2)),
        length=(100, 200),
        horizon=(24, 48),
    ),
}


# -- every mechanism ---------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PRIORS))
def test_groups_do_not_depend_on_batching_and_replay(name) -> None:
    prior = PRIORS[name]
    batch = prior.sample(40, seed=3, n_jobs=1)
    for group in batch:
        assert np.isfinite(group.values).all()
        json.dumps(group.recipe, allow_nan=False)
        assert group.recipe["origin"] == group.origin
        for entry in group.recipe["channels"]:
            assert group.roles[entry["channel"]] == entry["role"]
    for i in (0, 17, 39):
        alone = prior.sample(1, seed=3, start_group=i, n_jobs=2, recipes=False)[0]
        np.testing.assert_array_equal(alone.values, batch[i].values)
        for recipe in (batch[i].recipe, alone.recipe):
            again = prior.replay(recipe)
            np.testing.assert_array_equal(again.values, batch[i].values)
            assert again.recipe == batch[i].recipe
            assert again.origin == batch[i].origin


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_one_worker_runs_in_a_forked_process() -> None:
    """As in the worker processes of a data loader: a thread pool of the parent
    does not exist there, and waiting for it never ends."""
    prior = PRIORS["everything"]
    expected = [g.values for g in prior.sample(3, seed=0, n_jobs=1)]
    prior.sample(8, seed=0, n_jobs=2)
    child = os.fork()
    if child == 0:
        same = False
        try:
            groups = prior.sample(3, seed=0, n_jobs=1)
            same = all(
                np.array_equal(g.values, x)
                for g, x in zip(groups, expected, strict=True)
            )
        finally:
            os._exit(0 if same else 1)
    deadline = time.monotonic() + 30.0
    done, status = os.waitpid(child, os.WNOHANG)
    while not done and time.monotonic() < deadline:
        time.sleep(0.02)
        done, status = os.waitpid(child, os.WNOHANG)
    if not done:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        pytest.fail("the forked process hangs")
    assert os.waitstatus_to_exitcode(status) == 0


def test_unused_options_change_nothing() -> None:
    plain = GroupPrior(length=(64, 128))
    spelled = GroupPrior(
        mechanism=_regression(p_lead=0.0, p_count=0.0, rebound=(0.1, 0.5)),
        length=(64, 128),
        horizon=None,
    )
    assert plain.fingerprint == spelled.fingerprint
    used = GroupPrior(mechanism=_regression(p_lead=0.1, max_lead=1), length=(64, 128))
    assert used.fingerprint != plain.fingerprint


def test_an_option_leaves_the_other_draws_in_place() -> None:
    plain = GroupPrior(length=(100, 100)).sample(30, seed=5)
    counted = GroupPrior(
        mechanism=RegressionSpec(p_count=1.0), length=(100, 100)
    ).sample(30, seed=5)
    changed = 0
    for a, b in zip(plain, counted, strict=True):
        assert a.roles == b.roles
        cov = a.covariate_indices
        np.testing.assert_array_equal(a.values[cov], b.values[cov])
        changed += "count" in b.recipe
    assert changed > 3


# -- response shapes ---------------------------------------------------------------


def test_lead_reads_the_future_covariate() -> None:
    group = _fixed([Term(kind="linear", driver=0, coef=2.0, lead=3)]).sample(1, 0)[0]
    x, y = _xy(group)
    np.testing.assert_allclose(y[:-3], 2.0 * x[3:])
    # The steps past the end were drawn, not held at the last value
    assert not np.allclose(y[-3:], 2.0 * x[-1])


def test_sampled_leads_only_use_known_future_covariates() -> None:
    prior = _plain(p_lead=1.0, max_lead=6, p_known_future=0.5, max_lag=4)
    leads = {"future": set(), "past": set()}
    for group in prior.sample(60, seed=1):
        role = group.roles[group.covariate_indices[0]]
        leads[role].add(group.recipe["terms"][0].get("lead", 0))
    assert leads["past"] == {0}
    assert leads["future"] == {1, 2, 3, 4, 5, 6}


def test_difference_and_vshape_edges() -> None:
    group = _fixed([Term(kind="difference", driver=0, coef=1.0)]).sample(1, 0)[0]
    x, y = _xy(group)
    np.testing.assert_allclose(y[1:], np.diff(x), atol=1e-12)
    group = _fixed([Term(kind="vshape", driver=0, coef=1.0, param=0.5)]).sample(1, 0)[0]
    x, y = _xy(group)
    np.testing.assert_allclose(y, np.abs(x - 0.5))


def test_oscillation_matches_its_recursion() -> None:
    term = Term(kind="linear", driver=0, coef=1.0, adstock=0.9, period=10.0)
    group = _fixed([term]).sample(1, 0)[0]
    x, y = _xy(group)
    a1, a2 = 2 * 0.9 * np.cos(2 * np.pi / 10), -0.81
    expected = a1 * y[1:-1] + a2 * y[:-2] + (1 - a1 - a2) * x[2:]
    np.testing.assert_allclose(y[2:], expected, atol=1e-9)


def test_rebound_follows_the_effect_with_the_opposite_sign() -> None:
    prior = _plain(driver_pool=[PROMOTION], p_rebound=1.0, rebound=(0.5, 0.5))
    for group in prior.sample(10, seed=2, components=True):
        main, back = group.recipe["terms"]
        assert back["coef"] == pytest.approx(-0.5 * main["coef"])
        assert back["driver"] == main["driver"] and back["lag"] == main["lag"] + 1
        flag = _xy(group)[0]
        ends = np.flatnonzero(np.diff(flag) < 0) + 1
        after = group.components["effect"][ends]
        assert (np.sign(after) == -np.sign(main["coef"])).all()


def test_modulation_moves_the_coefficient_with_a_hidden_series() -> None:
    prior = _plain(p_modulation=1.0, modulation_depth=(0.8, 0.8))
    group = prior.sample(1, seed=4, components=True)[0]
    assert group.values.shape[0] == 2  # the hidden series is not emitted
    term = group.recipe["terms"][0]
    hidden = term["modulator"]
    spec = next(
        s
        for s in prior.mechanism.response.modulator_pool
        if s.describe() == hidden["spec"]
    )
    b = prior.burn_in
    path = prior.draw_channel(spec, b + group.length, hidden["seed"])[b:]
    z = (path - hidden["calibration_mean"]) / hidden["calibration_std"]
    entry = group.recipe["channels"][1]
    x = (_xy(group)[0] - entry["calibration_mean"]) / entry["calibration_std"]
    effect = term["coef"] * x * (1 + 0.8 * np.tanh(z)) - group.recipe["effect_center"]
    np.testing.assert_allclose(
        group.components["effect"], group.recipe["effect_scale"] * effect, atol=1e-9
    )


# -- driver scales -----------------------------------------------------------------


def test_unit_drivers_have_the_requested_size_without_window_statistics() -> None:
    """A single event outside the calibration window still moves the target by
    coef * requested ratio * base std."""
    rare = GeneratorSpec(
        generator=EventGenerator,
        params={"active_share": (0.004, 0.004), "duration": (4.0, 4.0)},
        support="binary",
    )
    rare = DriverSpec(series=rare, scale="unit")
    prior = _plain(driver_pool=[rare], effect_share=(0.5, 0.5))
    seen = 0
    for group in prior.sample(80, seed=6, components=True):
        flag, y = _xy(group)
        recipe = group.recipe
        assert recipe["calibration"] == "unit"
        on = group.components["effect"][flag > 0]
        size = recipe["unit_effect_scale"] * recipe["terms"][0]["coef"]
        np.testing.assert_allclose(on, size)
        # share 0.5: one unit is one base std (1 for the white base)
        assert abs(recipe["unit_effect_scale"] - 1.0) < 0.35
        np.testing.assert_allclose(y - group.components["base"], size * flag)
        seen += on.size > 0
    assert seen > 10


def test_non_window_drivers_only_get_edges_that_rest_at_zero() -> None:
    for allowed, expected in (
        (["quadratic", "threshold"], {"linear"}),
        (["quadratic", "saturating"], {"saturating"}),
        (["linear", "saturating", "hinge"], {"linear", "saturating"}),
    ):
        prior = _plain(driver_pool=[PROMOTION], edge_kinds=allowed)
        batch = prior.sample(20, seed=0)
        assert {t["kind"] for g in batch for t in g.recipe["terms"]} == expected


def test_sign_fixes_the_direction_of_an_effect() -> None:
    signed = DriverSpec(series=FLAG, scale="unit", sign=-1)
    terms = [
        g.recipe["terms"][0]
        for g in _plain(driver_pool=[signed]).sample(30, seed=0, recipes=True)
    ]
    assert all(t["coef"] < 0 for t in terms)


# -- drivers -----------------------------------------------------------------------


def _drivers(group) -> list[dict]:
    return group.recipe["channels"][1:]


def test_a_bare_series_is_a_driver_with_every_default() -> None:
    bare = RegressionSpec(driver_pool=[WHITE, FLAG])
    wrapped = RegressionSpec(
        driver_pool=[DriverSpec(series=WHITE), DriverSpec(series=FLAG)]
    )
    assert bare == wrapped
    assert GroupPrior(mechanism=bare).fingerprint == (
        GroupPrior(mechanism=wrapped).fingerprint
    )


def test_drivers_keep_their_own_response() -> None:
    """Prices rebound, temperature does not."""
    price = DriverSpec(
        series=PRICE,
        scale="relative",
        sign=-1,
        response=Response(edge_kinds=["linear"], max_lag=0, p_rebound=1.0),
        p_known_future=1.0,
    )
    warm = DriverSpec(
        series=WHITE,
        response=Response(edge_kinds=["vshape"], max_lag=0),
        p_known_future=0.0,
    )
    prior = _plain(
        driver_pool=[price, warm, LEVELS],
        n_covariates=(4, 4),
        n_informative=(4, 4),
        p_interaction=1.0,
        edge_kinds=["quadratic"],
        p_known_future=0.5,
    )
    seen = {"price": 0, "warm": 0, "other": set()}
    for group in prior.sample(40, seed=0):
        by_channel = {}
        for term in group.recipe["terms"]:
            if term["partner"] is None:
                by_channel.setdefault(term["driver_channel"], []).append(term)
        for entry in _drivers(group):
            terms = by_channel[entry["channel"]]
            if entry["spec"] == PRICE.describe():
                assert [t["kind"] for t in terms] == ["linear"] * 2
                assert terms[0]["coef"] < 0 < terms[1]["coef"]
                assert entry["role"] == "future" and entry["scale"] == "relative"
                seen["price"] += 1
            elif entry["spec"] == WHITE.describe():
                assert [t["kind"] for t in terms] == ["vshape"]
                assert entry["role"] == "past" and "scale" not in entry
                seen["warm"] += 1
            else:
                assert [t["kind"] for t in terms] == ["quadratic"]
                seen["other"].add(entry["role"])
    assert seen["price"] > 20 and seen["warm"] > 20
    assert seen["other"] == {"future", "past"}


def test_changing_one_driver_leaves_the_others_in_place() -> None:
    kw = {"n_covariates": (4, 4), "n_informative": (4, 4), "p_interaction": 0.0}
    other = DriverSpec(series=FLAG, scale="unit")
    plain = DriverSpec(series=WHITE)
    changed = DriverSpec(
        series=WHITE,
        response=Response(
            edge_kinds=["hinge", "saturating"], p_rebound=1.0, p_modulation=1.0
        ),
        p_known_future=0.0,
    )
    a, b = (
        _plain(driver_pool=[driver, other], **kw).sample(20, seed=0)
        for driver in (plain, changed)
    )
    fields = ("kind", "lag", "coef", "param", "adstock")
    checked = 0
    for x, y in zip(a, b, strict=True):
        cov = x.covariate_indices
        np.testing.assert_array_equal(x.values[cov], y.values[y.covariate_indices])
        for before, after in zip(_drivers(x), _drivers(y), strict=True):
            if before["spec"] != FLAG.describe():
                continue
            assert before == after
            terms = [
                [
                    [t[f] for f in fields]
                    for t in g.recipe["terms"]
                    if t["driver_channel"] == before["channel"]
                ]
                for g in (x, y)
            ]
            assert terms[0] == terms[1] and len(terms[0]) == 1
            checked += 1
    assert checked > 20


def test_weights_set_how_often_a_driver_is_drawn() -> None:
    pool = [DriverSpec(series=WHITE, weight=3.0), FLAG]
    prior = _plain(100, driver_pool=pool, n_covariates=(5, 5))
    drawn = [e["spec"] for g in prior.sample(200, seed=0) for e in _drivers(g)]
    share = np.mean([spec == WHITE.describe() for spec in drawn])
    assert abs(share - 0.75) < 5 * np.sqrt(0.75 * 0.25 / len(drawn))


def test_signed_drivers_take_no_part_in_interactions() -> None:
    signed = DriverSpec(series=PRICE, scale="relative", sign=-1)
    kw = {
        "n_covariates": (3, 3),
        "n_informative": (3, 3),
        "p_interaction": 1.0,
        "edge_kinds": ["linear"],
    }
    alone = _plain(driver_pool=[signed], **kw).sample(20, seed=0)
    assert all(t["partner"] is None for g in alone for t in g.recipe["terms"])
    mixed = _plain(driver_pool=[signed, WHITE, CLOSED], **kw).sample(60, seed=0)
    interactions = 0
    for group in mixed:
        free = {e["channel"] for e in _drivers(group) if e["spec"] == WHITE.describe()}
        for term in group.recipe["terms"]:
            if term["partner"] is not None:
                assert {term["driver_channel"], term["partner_channel"]} <= free
                interactions += 1
        assert (len(free) >= 2) == any(
            t["partner"] is not None for t in group.recipe["terms"]
        )
    assert interactions > 5


def test_rules_can_be_distractors() -> None:
    prior = _plain(driver_pool=[CLOSED], p_null=1.0)
    for group in prior.sample(5, seed=0, components=True):
        flag, y = _xy(group)
        assert flag.any() and group.recipe["terms"] == []
        assert not _drivers(group)[0]["informative"]
        np.testing.assert_array_equal(y, group.components["base"])


def test_capacities_only_meet_non_negative_targets() -> None:
    prior = _plain(target_pool=[WHITE, COUNTS], driver_pool=[CAPPED, WHITE])
    capped = {True: 0, False: 0}
    for group in prior.sample(60, seed=0):
        nonnegative = "support" in group.recipe["channels"][0]["spec"]
        capped[nonnegative] += _drivers(group)[0]["spec"] == LEVELS.describe()
    assert capped[False] == 0 and capped[True] > 5
    # Without anything else in the pool a signed target has no covariates
    fields = {"target_pool": [COUNTS, WHITE], "driver_pool": [CAPPED]}
    with pytest.raises(ValidationError, match="only non-negative targets"):
        _plain(**fields)
    assert _plain(**fields, n_covariates=(0, 0)).sample(1, seed=0)
    prior = _plain(target_pool=[COUNTS], driver_pool=[CAPPED])
    signed = np.random.default_rng(0).normal(size=100)
    with pytest.raises(RuntimeError, match="only non-negative targets"):
        prior.sample_onto([signed], seed=0)


def test_several_rules_act_together() -> None:
    kw = {"n_covariates": (2, 2), "n_informative": (2, 2)}
    shut = DriverSpec(series=FLAG, response=Closure(level=(0.0, 0.0)))
    prior = _plain(target_pool=[COUNTS], driver_pool=[shut, CAPPED], **kw)
    both = 0
    for group in prior.sample(20, seed=0, components=True):
        expected = group.components["base"].copy()
        kinds = [t["kind"] for t in group.recipe["terms"]]
        assert kinds == sorted(kinds)  # capacities, then switches
        for term in group.recipe["terms"]:
            x = group.values[term["driver_channel"]]
            if term["kind"] == "capacity" and term["reference"] is not None:
                expected = np.minimum(expected, term["reference"] * x)
            elif term["kind"] == "switch":
                expected[x > 0] = 0.0
        _assert_observes(group.values[group.target_index], expected, COUNTS.support)
        both += len(set(kinds)) == 2
    assert both > 3


# -- linked drivers ----------------------------------------------------------------


def _campaigns(n=30, n_covariates=2, n_informative=None, share=(0.6, 1.0)) -> list:
    """Groups of the price and flag of CAMPAIGN, with this ``share``, as
    (group, recipe entry of the price, of the flag)."""
    k = n_covariates if n_informative is None else n_informative
    prior = _plain(
        driver_pool=[CAMPAIGN.model_copy(update={"link": Link(share=share)})],
        n_covariates=(n_covariates, n_covariates),
        n_informative=(k, k),
    )
    out = []
    for group in prior.sample(n, seed=2, components=True):
        by_name = {e["spec"]["generator"].split(".")[-1]: e for e in _drivers(group)}
        price, flag = by_name["PriceGenerator"], by_name["EventGenerator"]
        out.append((prior, group, price, flag))
    return out


def _discounted(price: np.ndarray) -> np.ndarray:
    return price < price.max()


def test_linked_drivers_take_part_in_the_same_events() -> None:
    for _, group, price, flag in _campaigns(share=(1.0, 1.0)):
        assert price["link"] == flag["link"]
        np.testing.assert_array_equal(
            _discounted(group.values[price["channel"]]),
            group.values[flag["channel"]] > 0,
        )


def test_unlinked_drivers_hardly_coincide() -> None:
    prior = _plain(
        2000,
        driver_pool=[
            DriverSpec(series=d.series, scale=d.scale, sign=d.sign)
            for d in CAMPAIGN.drivers
        ],
        n_covariates=(2, 2),
        n_informative=(2, 2),
    )
    shares = []
    for group in prior.sample(40, seed=2):
        generators = {e["channel"]: e["spec"]["generator"] for e in _drivers(group)}
        assert all("link" not in entry for entry in _drivers(group))
        if len(set(generators.values())) == 2:
            price, flag = (
                group.values[c] for c in sorted(generators, key=generators.get)[::-1]
            )
            shares.append(_discounted(price)[flag > 0].mean())
    assert len(shares) > 10 and np.mean(shares) < 0.3


def test_share_is_the_share_of_events_a_driver_joins() -> None:
    n_events = joined = 0
    for prior, group, *entries in _campaigns(share=(0.7, 0.7)):
        channels, (shared,) = prior.draw_covariates(group.recipe)
        assert [h["spec"] for h in group.recipe["hidden"]] == [FLAG.describe()]
        shared = shared > 0
        starts = np.flatnonzero(shared & ~np.r_[False, shared[:-1]])
        for entry in entries:
            assert entry["link"] == {"share": 0.7, "causes": [{"hidden": 0, "lag": 0}]}
            path = channels[entry["channel"]]
            np.testing.assert_array_equal(
                path[prior.burn_in :], group.values[entry["channel"]]
            )
            is_flag = entry["spec"]["generator"].endswith("EventGenerator")
            active = path > 0 if is_flag else _discounted(path)
            # It joins whole events, and is at rest outside of them
            assert not active[~shared].any()
            same = shared[1:] & shared[:-1]
            np.testing.assert_array_equal(active[1:][same], active[:-1][same])
            n_events += len(starts)
            joined += active[starts].sum()
    assert joined / n_events == pytest.approx(0.7, abs=0.04)


def test_linked_drivers_keep_their_own_effect() -> None:
    for _, group, price, flag in _campaigns(10):
        recipe = group.recipe
        effect = 0.0
        for entry, sign in ((price, -1), (flag, 1)):
            (term,) = (
                t for t in recipe["terms"] if t["driver_channel"] == entry["channel"]
            )
            assert np.sign(term["coef"]) == sign
            x = group.values[entry["channel"]] - entry["calibration_mean"]
            effect = effect + term["coef"] * x / entry["calibration_std"]
        np.testing.assert_allclose(
            group.components["effect"], recipe["unit_effect_scale"] * effect
        )


def test_share_leaves_the_other_draws_in_place() -> None:
    few, all_ = (_campaigns(10, share=(q, q)) for q in (0.5, 1.0))
    for (_, a, price, _), (_, b, _, _) in zip(few, all_, strict=True):
        assert a.roles == b.roles
        # The calibration mean of the price moves with its discounts
        assert [t["coef"] for t in a.recipe["terms"]] == [
            t["coef"] for t in b.recipe["terms"]
        ]
        x, y = (g.values[price["channel"]] for g in (a, b))
        assert x.max() == y.max()
        assert (y <= x).all()


def test_linked_drivers_fill_the_slots_that_are_left() -> None:
    prior = _plain(
        driver_pool=[CAMPAIGN, WHITE],
        n_covariates=(1, 5),
        n_informative=(1, 2),
        length=64,
    )
    seen = set()
    n_groups = dict.fromkeys(range(1, 6), 0)
    for group in prior.sample(300, seed=0):
        entries = _drivers(group)
        n_groups[len(entries)] += 1
        linked: dict[int, list] = {}
        for entry in entries:
            if "link" in entry:
                (cause,) = entry["link"]["causes"]
                linked.setdefault(cause["hidden"], []).append(entry)
        for members in linked.values():
            generators = [e["spec"]["generator"] for e in members]
            assert len(set(generators)) == len(generators) <= 2
            seen.add(tuple(sorted(e["informative"] for e in members)))
    assert min(n_groups.values()) > 30
    # Whole and cut entries, with any mix of informative members and distractors
    assert seen == {(False,), (True,), (False, False), (False, True), (True, True)}


def test_a_closure_can_be_linked() -> None:
    holiday = LinkedDrivers(
        source=FLAG,
        drivers=[FLAG, FollowerSpec(series=FLAG, response=Closure())],
        link=Link(share=(1.0, 1.0)),
    )
    prior = _plain(
        target_pool=[COUNTS],
        driver_pool=[holiday],
        n_covariates=(2, 2),
        n_informative=(2, 2),
    )
    for group in prior.sample(10, seed=0):
        a, b = (group.values[c] for c in group.covariate_indices)
        np.testing.assert_array_equal(a, b)
        assert {t["kind"] for t in group.recipe["terms"]} == {"linear", "switch"}


def _follow(
    n=20, length=2000, informative=None, seed=0, n_covariates=None, **fields
) -> tuple:
    """A prior whose covariates are the drivers of one LinkedDrivers, all
    informative by default, and groups of it."""
    link = {"edge_kinds": ["linear"], "sign": 1, **fields.pop("link", {})}
    fields = {"source": WHITE, "drivers": [WHITE, WHITE], **fields}
    k = n_covariates or len(fields["drivers"])
    prior = _plain(
        length,
        driver_pool=[LinkedDrivers(link=Link(**link), **fields)],
        n_covariates=(k, k),
        n_informative=(informative or k,) * 2,
    )
    return prior, prior.sample(n, seed=seed, components=True)


def _latent(prior, group) -> tuple[dict, list]:
    """The covariates by channel and the hidden series, on the emitted window."""
    channels, hidden = prior.draw_covariates(group.recipe)
    window = slice(prior.burn_in, None)
    return {c: x[window] for c, x in channels.items()}, [x[window] for x in hidden]


def _causes(record: dict) -> list[dict]:
    return record["link"]["causes"]


def _in_causal_order(group) -> list[dict]:
    """The covariates' recipe entries, each after the ones it follows."""
    entries, done, out = _drivers(group), {group.target_index}, []
    while len(out) < len(entries):
        ready = [
            e
            for e in entries
            if e["channel"] not in done
            and all(c.get("channel") in {None, *done} for c in _causes(e))
        ]
        out += ready
        done |= {e["channel"] for e in ready}
    return out


def _spec_of(prior, record: dict) -> GeneratorSpec:
    return next(
        s for s in prior.mechanism.generator_specs() if s.describe() == record["spec"]
    )


@pytest.mark.stats
@pytest.mark.parametrize("share", [0.0, 0.5, 0.9, 1.0])
def test_share_is_the_share_of_variance_from_the_source(share) -> None:
    prior, batch = _follow(link={"share": (share, share)})
    between = []
    for group in batch:
        _, (source,) = _latent(prior, group)
        x, y = (group.values[e["channel"]] for e in _drivers(group))
        for z in (x, y):
            r = np.corrcoef(source, z)[0, 1]
            assert r == pytest.approx(np.sqrt(share), abs=0.08)
            assert z.std() == pytest.approx(1.0, abs=0.1)
        between.append(np.corrcoef(x, y)[0, 1])
    assert np.mean(between) == pytest.approx(share, abs=0.03)


EDGES = {
    "linear": lambda z, _: z,
    "saturating": lambda z, p: p * np.tanh(z / p),
    "quadratic": lambda z, _: z**2,
    "threshold": lambda z, p: (z > p).astype(float),
    "vshape": lambda z, p: np.abs(z - p),
}


def _standard(x: np.ndarray, known: int | None = None) -> np.ndarray:
    seen = x[:known]
    return (x - seen.mean()) / seen.std() if np.ptp(seen) > 0 else np.zeros(len(x))


def _parent(cause: dict) -> tuple[str, int]:
    """What a cause in a recipe follows."""
    kind = "hidden" if "hidden" in cause else "channel"
    return kind, cause[kind]


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    return x[np.maximum(np.arange(len(x)) - lag, 0)]


def _cause_signal(parent: np.ndarray, cause: dict, known: int) -> np.ndarray:
    """What a covariate sees of a cause that is not a series of events."""
    z = _lagged(_standard(parent, known), cause["lag"])
    x = cause["sign"] * EDGES[cause["kind"]](z, cause.get("param"))
    decay = cause.get("adstock")
    if decay is not None:
        for t in range(1, len(x)):
            x[t] = decay * x[t - 1] + (1 - decay) * x[t]
    return _standard(x, known)


def _cause_events(parent: np.ndarray, spec: dict, cause: dict, known: int):
    """The steps in which a cause has an event."""
    if "kind" not in cause:
        # Only right for a price without regular changes
        is_price = spec["generator"].endswith("PriceGenerator")
        return _lagged(_discounted(parent) if is_price else parent > 0, cause["lag"])
    x = _cause_signal(parent, cause, known)
    seen = np.sort(x[:known])
    high = x > seen[int((known - 1) * (1 - cause["event_share"]))] + 1e-9
    # A highest value that lasts longer than the share is all events
    return high if high[:known].any() else x > seen[-1] - 1e-9


def _recomputed(prior, group) -> dict[tuple[str, int], np.ndarray]:
    """The path of every covariate and hidden series, burn-in included, from the
    recipe and without the native kernels. Of a covariate that takes part in
    events, 1 while it does; that needs a ``share`` of 1."""
    total = prior.burn_in + group.length
    known = total if group.origin is None else prior.burn_in + group.origin
    waiting = {("channel", e["channel"]): e for e in _drivers(group)}
    waiting |= {("hidden", k): h for k, h in enumerate(group.recipe["hidden"])}
    specs = {key: entry["spec"] for key, entry in waiting.items()}
    paths, out = {}, {}
    while waiting:
        key, entry = next(
            (key, entry)
            for key, entry in waiting.items()
            if all(_parent(c) in paths for c in entry.get("link", {}).get("causes", []))
        )
        del waiting[key]
        spec = _spec_of(prior, entry)
        own = prior.draw_channel(spec, total, entry["seed"])
        if "link" not in entry:
            paths[key] = out[key] = own
            continue
        share, causes = entry["link"]["share"], entry["link"]["causes"]
        assert len({_parent(c) for c in causes}) == len(causes)
        if spec.generator in (EventGenerator, PriceGenerator):
            assert share == 1.0
            on = np.zeros(total, dtype=bool)
            for c in causes:
                on |= _cause_events(paths[_parent(c)], specs[_parent(c)], c, known)
            out[key] = on.astype(float)
            # The sizes of its events are its own, and checked against ``on``
            channels, hidden = prior.draw_covariates(group.recipe)
            paths[key] = (channels if key[0] == "channel" else hidden)[key[1]]
            continue
        signal = np.zeros(total)
        for c in causes:
            weight = c["weight"] if len(causes) > 1 else 1.0
            signal += np.sqrt(weight) * _cause_signal(paths[_parent(c)], c, known)
        signal = _standard(signal, known)
        if not signal.any():
            paths[key] = out[key] = own
            continue
        in_logs = spec.support.nonnegative and spec.support.high is None
        x, seen = own, own[:known]
        if in_logs:
            seen = np.log(seen[seen > 0])
            x = np.log(np.where(own > 0, own, 1.0))
        path = seen.mean() + np.sqrt(1 - share) * (x - seen.mean())
        path += np.sqrt(share) * seen.std() * signal
        if in_logs:
            path = np.where(own > 0, np.exp(path), 0.0)
        if spec.support.step is not None:
            path = spec.support.step * np.round(path / spec.support.step)
            path = np.where(own > 0, np.maximum(path, spec.support.step), path)
        paths[key] = out[key] = path
    return out


def test_recipes_describe_every_link() -> None:
    """Covariates computed again from their recipe, without the native kernel."""
    link = {"max_lag": 20, "edge_kinds": list(EDGES), "sign": None, "p_adstock": 0.5}
    fields = {"drivers": [WHITE] * 6, "p_chain": 0.5, "n_causes": (1, 3)}
    prior, batch = _follow(
        40, link=link, length=300, n_covariates=5, n_hidden=(0, 1), **fields
    )
    seen, lags, n_causes, n_hidden = set(), set(), set(), set()
    for group in batch:
        for entry in [*_drivers(group), *group.recipe["hidden"][1:]]:
            causes = _causes(entry)
            if len(causes) > 1:
                assert sum(c["weight"] for c in causes) == pytest.approx(1.0)
            seen |= {(c["kind"], "adstock" in c, c["sign"]) for c in causes}
            lags |= {c["lag"] for c in causes}
            n_causes.add(len(causes))
        channels, unseen = _latent(prior, group)
        for (kind, k), path in _recomputed(prior, group).items():
            np.testing.assert_allclose(
                path[prior.burn_in :],
                group.values[k] if kind == "channel" else unseen[k],
                atol=1e-9,
            )
        n_hidden.add(len(group.recipe["hidden"]))
    assert len(seen) == 2 * 2 * len(EDGES) and len(lags) > 10
    assert n_causes == {1, 2, 3} and n_hidden == {1, 2}


@pytest.mark.parametrize("horizon", [None, (60, 60)])
@pytest.mark.parametrize("source", [WHITE, FLAG, COUNTS], ids=["white", "flag", "n"])
def test_recipes_describe_events_prices_and_counts(source, horizon) -> None:
    """As above, for every kind of covariate and of cause. With a horizon, every
    scale and threshold comes from the steps before the origin."""
    shared = {"max_lag": 9, "edge_kinds": ("linear", "threshold"), "p_adstock": 0.3}
    joins = Link(share=(1.0, 1.0), event_share=(0.05, 0.3), **shared)
    follows = Link(share=(0.3, 0.9), **shared)
    linked = LinkedDrivers(
        source=source,
        drivers=[
            FollowerSpec(series=FLAG, link=joins),
            FollowerSpec(series=CAMPAIGN.drivers[0].series, link=joins),
            FollowerSpec(series=COUNTS, link=follows),
            FollowerSpec(series=WHITE, link=follows),
        ],
        p_chain=0.7,
        n_causes=(1, 2),
    )
    prior = _plain(
        300, horizon, driver_pool=[linked], n_covariates=(4, 4), n_informative=(4, 4)
    )
    pairs, lags = set(), set()
    for group in prior.sample(60, seed=0):
        paths = _recomputed(prior, group)
        channels, hidden = prior.draw_covariates(group.recipe)
        np.testing.assert_array_equal(paths["hidden", 0], hidden[0])
        names = {("hidden", 0): source.name}
        names |= {
            ("channel", e["channel"]): _spec_of(prior, e).name for e in _drivers(group)
        }
        for entry in _drivers(group):
            c, name = entry["channel"], names["channel", entry["channel"]]
            np.testing.assert_array_equal(channels[c][prior.burn_in :], group.values[c])
            drawn = channels[c]
            if name == "EventGenerator":
                drawn = (drawn > 0).astype(float)
            elif name == "PriceGenerator" and not paths["channel", c].all():
                drawn = _discounted(drawn).astype(float)
            np.testing.assert_allclose(paths["channel", c], drawn, atol=1e-9)
            pairs |= {(names[_parent(cause)], name) for cause in _causes(entry)}
            lags |= {cause["lag"] for cause in _causes(entry)}
    followers = {names["channel", e["channel"]] for e in _drivers(group)}
    assert len(followers) == 4 and lags == set(range(10))
    assert pairs >= {(a, b) for a in followers | {source.name} for b in followers} - {
        (a, a) for a in followers - {source.name}
    }


def test_a_link_keeps_the_support_level_and_zeros_of_a_covariate() -> None:
    sparse = GeneratorSpec(
        generator=PoissonProcessGenerator, params={"lambda_rate": 1.0}, support="count"
    )
    prior, batch = _follow(drivers=[COUNTS, sparse], link={"share": (0.8, 0.8)})
    for group in batch:
        _, (source,) = _latent(prior, group)
        for entry in _drivers(group):
            x = group.values[entry["channel"]]
            assert (x >= 0).all() and (x == np.round(x)).all()
            spec, total = _spec_of(prior, entry), prior.burn_in + group.length
            alone = prior.draw_channel(spec, total, entry["seed"])[prior.burn_in :]
            np.testing.assert_array_equal(x == 0, alone == 0)
            assert np.median(x) == pytest.approx(np.median(alone), abs=2)
            assert np.corrcoef(source[x > 0], np.log(x[x > 0]))[0, 1] > 0.6


def test_covariates_can_follow_each_other() -> None:
    fields = {"drivers": [WHITE] * 4, "p_chain": 1.0, "link": {"share": (0.8, 0.8)}}
    prior, batch = _follow(**fields)
    seen = set()
    for group in batch:
        channels, (source,) = _latent(prior, group)
        depth: dict[int, int] = {}
        for i, entry in enumerate(_in_causal_order(group)):
            channel, (cause,) = entry["channel"], entry["link"]["causes"]
            # The first follows the source, the others an earlier covariate
            assert ("hidden" in cause) == (i == 0)
            depth[channel] = 1 + (depth[cause["channel"]] if i else 0)
            seen.add(depth[channel])
            np.testing.assert_array_equal(channels[channel], group.values[channel])
            # Each link passes on its share: chains lose the source gradually
            r = np.corrcoef(source, group.values[channel])[0, 1]
            assert r == pytest.approx(0.8 ** (depth[channel] / 2), abs=0.08)
    assert seen == {1, 2, 3, 4}


def test_a_flag_takes_part_in_the_events_of_all_its_causes() -> None:
    link = {"share": (1.0, 1.0), "event_share": (0.1, 0.1)}
    prior, batch = _follow(
        drivers=[WHITE, FLAG], n_causes=(2, 2), link=link, length=1000
    )
    both = 0
    for group in batch:
        flag = next(e for e in _drivers(group) if "Event" in e["spec"]["generator"])
        causes = flag["link"]["causes"]
        if len(causes) < 2:
            continue  # drawn first: only the source was there to follow
        both += 1
        assert all("weight" not in c for c in causes)
        channels, hidden = prior.draw_covariates(group.recipe)
        expected = np.zeros(prior.burn_in + 1000, dtype=bool)
        for cause in causes:
            x = hidden[0] if "hidden" in cause else channels[cause["channel"]]
            expected |= x > np.quantile(x, 0.9)
        np.testing.assert_array_equal(
            group.values[flag["channel"]] > 0, expected[prior.burn_in :]
        )
    assert both > 5


def test_events_follow_the_highest_values_of_a_series() -> None:
    link = {"share": (1.0, 1.0), "event_share": (0.1, 0.1)}
    prior, batch = _follow(drivers=[FLAG, SHARE], link=link)
    for group in batch:
        _, (source,) = _latent(prior, group)
        for entry in _drivers(group):
            assert entry["link"]["causes"][0]["event_share"] == 0.1
            active = group.values[entry["channel"]] > 0
            assert active.mean() == pytest.approx(0.1, abs=0.02)
            assert source[active].min() > source[~active].max()


def test_a_cause_can_have_events_never_or_always() -> None:
    def channels(event_share: float) -> list[tuple[str, np.ndarray]]:
        # A threshold gives the cause two values, with many steps at each
        link = {
            "share": (1.0, 1.0),
            "event_share": (event_share, event_share),
            "edge_kinds": ["threshold"],
        }
        _, batch = _follow(drivers=[FLAG, CAMPAIGN.drivers[0]], link=link)
        return [
            (e["spec"]["generator"].split(".")[-1], group.values[e["channel"]])
            for group in batch
            for e in _drivers(group)
        ]

    seen = set()
    for (name, never), (same, always) in zip(channels(0.0), channels(1.0), strict=True):
        assert name == same
        seen.add(name)
        if name == "EventGenerator":
            assert (never == 0).all() and (always > 0).all()
        else:
            # The same price, at its regular level and at a discount
            assert np.ptp(never) == np.ptp(always) == 0
            assert always[0] < never[0]
    assert seen == {"EventGenerator", "PriceGenerator"}


def test_events_follow_a_cause_with_few_values() -> None:
    link = {
        "share": (1.0, 1.0),
        "event_share": (0.05, 0.05),
        "edge_kinds": ["threshold"],
    }
    _, batch = _follow(drivers=[FLAG, SHARE], link=link)
    for group in batch:
        for entry in _drivers(group):
            # The threshold decides when the events are, whatever their share
            active = group.values[entry["channel"]] > 0
            assert 0.1 < active.mean() < 0.9


def test_linked_channels_are_reproduced_with_leads() -> None:
    linked = LinkedDrivers(source=WHITE, drivers=[WHITE, FLAG], p_chain=0.5)
    prior = _plain(driver_pool=[linked], n_covariates=(2, 2), p_lead=0.5, max_lead=12)
    for group in prior.sample(10, seed=0):
        channels, _ = _latent(prior, group)
        for channel, path in channels.items():
            np.testing.assert_array_equal(path, group.values[channel])


def _price(**params) -> GeneratorSpec:
    return GeneratorSpec(
        generator=PriceGenerator,
        params={"change_std": 0.01, "decimals": None, **params},
        support="nonnegative",
    )


def _flag_after(price: GeneratorSpec, **fields):
    """The path of a price and of a flag that follows it with a lag of 3, burn-in
    included. The price is the source, or follows it."""
    fields = {"source": price, "drivers": [FLAG, WHITE], **fields}
    link = {"share": (1.0, 1.0), "event_share": (0.5, 0.5), "max_lag": 3}
    prior, batch = _follow(link=link, length=400, n=40, **fields)
    for group in batch:
        channels, hidden = prior.draw_covariates(group.recipe)
        paths = {("channel", c): x for c, x in channels.items()}
        paths |= {("hidden", k): x for k, x in enumerate(hidden)}
        records = {("channel", e["channel"]): e for e in _drivers(group)}
        records |= {("hidden", k): h for k, h in enumerate(group.recipe["hidden"])}
        for entry in _drivers(group):
            if entry["spec"] != FLAG.describe():
                continue
            (cause,) = _causes(entry)
            if records[_parent(cause)]["spec"] == price.describe():
                # The promotions as they are: no shape, sign or share of steps
                assert cause.keys() == {"lag", _parent(cause)[0]}
                yield paths[_parent(cause)], channels[entry["channel"]], cause["lag"]


@pytest.mark.parametrize("chained", [False, True])
def test_events_that_follow_a_price_are_its_promotions(chained) -> None:
    """A discount is at least 10%, a regular change about 1%."""
    price = _price(change_rate=(0.05, 0.05), promo_share=(0.2, 0.2))
    fields = {"source": FLAG, "drivers": [price, FLAG], "p_chain": 1.0}
    seen = []
    for path, flag, lag in _flag_after(price, **(fields if chained else {})):
        step = np.diff(np.log(path))
        assert (np.abs(step) > 1e-4).mean() > (np.abs(step) > 0.05).mean()
        promoted = _lagged(path, lag)
        ratio = np.diff(np.log(promoted))
        on = flag > 0
        # Two promotions can touch, with a discount each
        inside = on[1:] & on[:-1]
        assert (ratio[on[1:] & ~on[:-1]] < -0.05).all()
        assert (ratio[~on[1:] & on[:-1]] > 0.05).all()
        assert (np.abs(ratio[~on[1:] & ~on[:-1]]) < 0.05).all()
        assert (np.abs(ratio[inside]) < 0.05).mean() > 0.5
        seen.append((on.any() and not on.all(), lag))
    assert sum(s for s, _ in seen) > 5 and len({lag for _, lag in seen}) == 4


def test_a_price_without_promotions_has_no_events() -> None:
    price = _price(change_rate=(0.2, 0.2), promo_share=(0.0, 0.0))
    flags = [flag for path, flag, _ in _flag_after(price) if np.ptp(path) > 0]
    assert len(flags) == 40 and not np.any(flags)


class _ForeignPrice(SARIMAGenerator):
    """A price class whose promotions the library cannot know."""

    nature: ClassVar[str] = "price"


def test_the_lowest_values_stand_in_for_the_promotions_of_other_prices() -> None:
    price = GeneratorSpec(generator=_ForeignPrice, params=WHITE.params)
    link = {"share": (1.0, 1.0), "event_share": (0.1, 0.1), "sign": 1}
    prior, batch = _follow(source=price, drivers=[FLAG, FLAG], link=link, n=5)
    for group in batch:
        _, (source,) = _latent(prior, group)
        for entry in _drivers(group):
            assert _causes(entry)[0]["sign"] == -1
            on = group.values[entry["channel"]] > 0
            assert on.any() and source[on].max() < source[~on].min()


def test_a_series_moves_with_events() -> None:
    prior, batch = _follow(source=FLAG, link={"share": (0.5, 0.5)})
    for group in batch:
        active = _latent(prior, group)[1][0] > 0
        for entry in _drivers(group):
            x = group.values[entry["channel"]]
            assert x[active].mean() > x[~active].mean() + 1.0


def test_proxies_of_a_hidden_cause() -> None:
    source = SourceSpec(series=WHITE, sign=1)
    fields = {"source": source, "p_proxy": 1.0, "link": {"share": (0.5, 0.5)}}
    prior, batch = _follow(**fields, informative=1)
    for group in batch:
        entries = _drivers(group)
        assert [e["informative"] for e in entries] == [False, False]
        assert all(e["proxy"] for e in entries) and not group.recipe["null"]
        (term,) = group.recipe["terms"]
        assert term["driver"] is None and term["driver_channel"] is None
        assert term["source"]["hidden"] == 0
        _, (hidden,) = _latent(prior, group)
        effect = group.components["effect"]
        assert np.corrcoef(hidden, effect)[0, 1] == pytest.approx(1.0)
        for entry in entries:
            r = np.corrcoef(group.values[entry["channel"]], effect)[0, 1]
            assert r == pytest.approx(np.sqrt(0.5), abs=0.08)


def test_a_hidden_cause_can_confound_the_effect_of_a_covariate() -> None:
    fields = {
        "source": SourceSpec(series=WHITE, sign=1),
        "drivers": [FollowerSpec(series=WHITE, sign=1)] * 2,
        "p_confounded": 1.0,
        "link": {"share": (0.5, 0.5)},
    }
    prior, batch = _follow(**fields, informative=1)
    for group in batch:
        first, second = _drivers(group)
        assert first["informative"] and first["confounded"] and "proxy" not in first
        assert not second["informative"] and second["proxy"]
        own, source = group.recipe["terms"]
        assert own["driver_channel"] == first["channel"]
        assert source["source"]["hidden"] == 0
        # The effect is that of the covariate plus that of its cause
        _, (hidden,) = _latent(prior, group)
        x = group.values[first["channel"]]
        design = np.stack([x, hidden, np.ones_like(x)], axis=1)
        effect = group.components["effect"]
        coefs, *_ = np.linalg.lstsq(design, effect, rcond=None)
        np.testing.assert_allclose(design @ coefs, effect, atol=1e-8)
        scale = [first["calibration_std"], source["source"]["calibration_std"]]
        ratio = own["coef"] / scale[0] / (source["coef"] / scale[1])
        assert coefs[0] / coefs[1] == pytest.approx(ratio)
        # Without its cause, the covariate seems to do more than it does
        assert np.polyfit(x, effect, 1)[0] > 1.2 * coefs[0]


def test_event_effects_of_a_covariate_and_its_cause_differ() -> None:
    response = Response(max_lag=0, p_adstock=0.0, event_effect_std=(0.5, 0.5))
    fields = {"series": FLAG, "scale": "unit", "response": response}
    source, flag = SourceSpec(**fields), FollowerSpec(**fields)
    _, batch = _follow(5, source=source, drivers=[flag, flag], p_confounded=1.0)
    for group in batch:
        seeds = [t["event_effect"]["seed"] for t in group.recipe["terms"]]
        assert len(set(seeds)) == 3


def test_the_source_can_close_the_target() -> None:
    shut = SourceSpec(series=FLAG, response=Closure(level=(0.0, 0.0)))
    linked = LinkedDrivers(source=shut, drivers=[FLAG, FLAG], p_proxy=1.0)
    prior = _plain(target_pool=[COUNTS], driver_pool=[linked], n_covariates=(2, 2))
    for group in prior.sample(10, seed=0):
        (term,) = group.recipe["terms"]
        assert term["kind"] == "switch"
        closed = _latent(prior, group)[1][0] > 0
        assert (group.values[group.target_index][closed] == 0).all()
        assert (group.values[group.target_index][~closed] > 0).any()


def test_a_hidden_driver_passes_on_its_cause() -> None:
    fields = {"drivers": [WHITE] * 4, "n_hidden": (1, 1)}
    prior, batch = _follow(30, **fields, link={"share": (0.8, 0.8)}, n_covariates=3)
    places = set()
    for group in batch:
        entries, hidden = _drivers(group), group.recipe["hidden"]
        assert len(entries) == 3 and len(hidden) == 2
        assert "link" not in hidden[0] and _causes(hidden[1])[0]["hidden"] == 0
        # Exactly the driver after the hidden one follows it
        follows = [_causes(e)[0]["hidden"] for e in entries]
        assert sorted(follows) == [0, 0, 1]
        places.add(follows.index(1))
        _, (source, between) = _latent(prior, group)
        x = group.values[entries[follows.index(1)]["channel"]]
        assert np.corrcoef(between, x)[0, 1] == pytest.approx(0.8**0.5, abs=0.08)
        assert np.corrcoef(source, x)[0, 1] == pytest.approx(0.8, abs=0.08)
    assert places == {0, 1, 2}


def test_the_target_can_respond_to_a_hidden_driver() -> None:
    fields = {"drivers": [WHITE] * 3, "n_hidden": (1, 1), "p_proxy": 1.0}
    prior, batch = _follow(30, **fields, informative=1, n_covariates=2)
    seen = set()
    for group in batch:
        (term,) = group.recipe["terms"]
        index = term["source"]["hidden"]
        seen.add(index)
        hidden = _latent(prior, group)[1][index]
        r = np.corrcoef(hidden, group.components["effect"])[0, 1]
        assert abs(r) == pytest.approx(1.0)
        assert all(e["proxy"] for e in _drivers(group))
    assert seen == {0, 1}


def test_a_consequence_follows_the_observed_target() -> None:
    fields = {"p_consequence": 1.0, "link": {"share": (0.8, 0.8), "max_lag": 10}}
    prior, batch = _follow(30, **fields, informative=1)
    lags = set()
    for group in batch:
        cause, effect = _drivers(group)
        assert cause["informative"] and "consequence" not in cause
        assert effect["consequence"] and not effect["informative"]
        assert effect["role"] == "past" and "proxy" not in effect
        (follows,) = _causes(effect)
        assert follows["channel"] == group.target_index
        y, x = (group.values[c] for c in (group.target_index, effect["channel"]))
        lag = follows["lag"]
        lags.add(lag)
        r = np.corrcoef(y[: len(y) - lag], x[lag:])[0, 1]
        assert r == pytest.approx(0.8**0.5, abs=0.08)
        np.testing.assert_array_equal(
            _latent(prior, group)[0][effect["channel"]], group.values[effect["channel"]]
        )
        stats = effect["calibration_mean"], effect["calibration_std"]
        window = prior.draw_covariates(group.recipe)[0][effect["channel"]][:128]
        assert stats == pytest.approx((window.mean(), window.std()))
    assert len(lags) > 4


@pytest.mark.parametrize("counts", [False, True])
def test_a_consequence_reads_the_target_as_it_is_observed(counts) -> None:
    linked = LinkedDrivers(
        source=WHITE,
        drivers=[WHITE, WHITE],
        link=Link(share=(1.0, 1.0), edge_kinds=["linear"], max_lag=5),
        p_consequence=1.0,
    )
    prior = _plain(
        200,
        target_pool=[COUNTS if counts else WHITE],
        driver_pool=[linked],
        n_covariates=(2, 2),
        n_informative=(1, 1),
        p_count=float(counts),
        p_target_ar=1.0,
    )
    for group in prior.sample(10, seed=0):
        (effect,) = (e for e in _drivers(group) if e.get("consequence"))
        (cause,) = _causes(effect)
        lag, y = cause["lag"], group.values[group.target_index]
        x = group.values[effect["channel"]]
        r = np.corrcoef(y[: len(y) - lag], x[lag:])[0, 1]
        assert r == pytest.approx(cause["sign"])


def test_consequences_leave_the_target_and_its_causes_in_place() -> None:
    drivers = [WHITE, COUNTS, FLAG, PRICE]
    fields = {"drivers": drivers, "informative": 2, "length": 200}
    _, without = _follow(**fields)
    _, with_them = _follow(**fields, p_consequence=1.0)
    for a, b in zip(without, with_them, strict=True):
        np.testing.assert_array_equal(
            a.values[a.target_index], b.values[b.target_index]
        )
        for old, new in zip(_drivers(a), _drivers(b), strict=True):
            same = np.array_equal(a.values[old["channel"]], b.values[new["channel"]])
            assert same or new["consequence"]


def test_what_follows_a_consequence_is_one_too() -> None:
    fields = {"drivers": [WHITE] * 5, "p_chain": 0.7, "n_causes": (1, 2)}
    prior, batch = _follow(
        100,
        **fields,
        n_hidden=(0, 1),
        p_consequence=0.4,
        length=100,
        informative=2,
        n_covariates=4,
        p_confounded=0.5,
    )
    indirect = 0
    for group in batch:
        entries = {e["channel"]: e for e in _in_causal_order(group)}
        after = {group.target_index}
        for channel, entry in entries.items():
            causes = {c.get("channel") for c in _causes(entry)}
            assert entry.get("consequence", False) == bool(causes & after)
            if causes & after:
                indirect += group.target_index not in causes
                after.add(channel)
                assert entry["role"] == "past" and not entry["informative"]
        # Nothing the target responds to follows it
        for record in group.recipe["hidden"]:
            if "link" in record:
                assert not {c.get("channel") for c in _causes(record)} & after
        for term in group.recipe["terms"]:
            assert term["driver_channel"] not in after
        channels, _ = _latent(prior, group)
        for channel, path in channels.items():
            np.testing.assert_array_equal(path, group.values[channel])
    assert indirect > 5


def test_events_and_prices_can_follow_the_target() -> None:
    link = {"share": (1.0, 1.0), "event_share": (0.1, 0.1)}
    prior = _plain(
        1000,
        target_pool=[COUNTS],
        driver_pool=[
            LinkedDrivers(
                source=WHITE,
                drivers=[WHITE, CAMPAIGN.drivers[0], FLAG],
                link=Link(**link, edge_kinds=["linear"], sign=-1),
                p_consequence=1.0,
            )
        ],
        n_covariates=(3, 3),
    )
    seen = set()
    for group in prior.sample(20, seed=0):
        y = group.values[group.target_index]
        for entry in _drivers(group):
            if not entry.get("consequence"):
                continue
            x = group.values[entry["channel"]]
            name = entry["spec"]["generator"].rsplit(".", 1)[-1]
            seen.add(name)
            if name == "SARIMAGenerator":
                continue
            # A markdown, or an alarm, when demand is lowest
            active = x > 0 if name == "EventGenerator" else _discounted(x)
            assert 0 < active.mean() < 0.3
            assert y[active].max() <= y[~active].min()
    assert len(seen) == 3


def test_consequences_are_past_only_unless_they_say_otherwise() -> None:
    known = FollowerSpec(series=WHITE, p_known_future=1.0)
    for driver, role in ((WHITE, "past"), (known, "future")):
        _, batch = _follow(
            10, drivers=[driver] * 2, p_consequence=1.0, informative=1, length=64
        )
        assert {_drivers(g)[1]["role"] for g in batch} == {role}
        assert {_drivers(g)[0]["role"] for g in batch} == {"future"}


def test_consequences_with_counts_overlays_and_given_series() -> None:
    linked = LinkedDrivers(
        source=WHITE, drivers=[WHITE, FLAG, PRICE], p_consequence=1.0
    )
    fields = {
        "target_pool": [COUNTS],
        "driver_pool": [linked],
        "n_covariates": (3, 3),
        "p_count": 1.0,
        "p_multiplicative": 1.0,
        "p_lead": 0.5,
        "max_lead": 5,
    }
    overlays = GroupOverlaySpec(shared_rate=1.0, local_rate=0.0, apply_to="drivers")
    for extra in ({}, {"overlays": overlays}):
        prior = GroupPrior(
            mechanism=_regression(**{**PLAIN, **fields}), length=(200, 200), **extra
        )
        for group in prior.sample(10, seed=1):
            assert any(e.get("consequence") for e in _drivers(group))
            for channel, path in _latent(prior, group)[0].items():
                np.testing.assert_array_equal(path, group.values[channel])
    rng = np.random.default_rng(0)
    given = rng.poisson(20, size=300).astype(float)
    for group in prior.model_copy(update={"overlays": None}).sample_onto(
        [given] * 5, 0
    ):
        for entry in _drivers(group):
            if entry.get("consequence"):
                assert _causes(entry)[0]["channel"] == group.target_index
                assert np.isfinite(group.values[entry["channel"]]).all()


@pytest.mark.parametrize("apply_to", ["emitted", "drivers"])
def test_a_consequence_moves_with_the_target_under_overlays(apply_to) -> None:
    linked = LinkedDrivers(
        source=WHITE,
        drivers=[WHITE, WHITE],
        link=Link(share=(0.9, 0.9), edge_kinds=["linear"], sign=1),
        p_consequence=1.0,
    )
    prior = _plain(
        400,
        target_pool=[WHITE],
        driver_pool=[linked],
        n_covariates=(2, 2),
        n_informative=(1, 1),
    ).model_copy(
        update={
            "overlays": GroupOverlaySpec(
                shared_rate=float(apply_to == "drivers"),
                local_rate=float(apply_to == "emitted"),
                apply_to=apply_to,
            )
        }
    )
    correlations = []
    for group in prior.sample(20, seed=0):
        (effect,) = (e for e in _drivers(group) if e.get("consequence"))
        y, x = (group.values[c] for c in (group.target_index, effect["channel"]))
        keep = np.isfinite(y) & np.isfinite(x)
        correlations.append(np.corrcoef(y[keep], x[keep])[0, 1])
    # Overlays on the drivers reach both through the target; overlays on the
    # emitted channels hit each on its own
    assert np.median(correlations) > (0.9 if apply_to == "drivers" else 0.5)


def test_groups_without_an_effect_have_no_proxies() -> None:
    linked = LinkedDrivers(
        source=WHITE,
        drivers=[WHITE, WHITE],
        p_proxy=0.5,
        p_confounded=0.5,
        p_consequence=1.0,
    )
    prior = _plain(driver_pool=[linked], n_covariates=(2, 2), p_null=1.0)
    for group in prior.sample(10, seed=0):
        assert group.recipe["null"] and not group.recipe["terms"]
        effects = {"proxy", "confounded", "consequence"}
        assert not any(effects & set(e) for e in _drivers(group))


def test_a_driver_can_have_its_own_link() -> None:
    weather = [
        FollowerSpec(series=WHITE, link=Link(share=(0.9, 0.9), sign=-1)),
        LEVELS,
    ]
    _, batch = _follow(drivers=weather, link={"share": (0.2, 0.2)}, length=64)
    for group in batch:
        links = {e["spec"]["generator"]: e["link"] for e in _drivers(group)}
        own = next(v for k, v in links.items() if k.endswith("SARIMAGenerator"))
        other = next(v for k, v in links.items() if k.endswith("StepGenerator"))
        assert (own["share"], own["causes"][0]["sign"]) == (0.9, -1)
        assert (other["share"], other["causes"][0]["sign"]) == (0.2, 1)


def test_n_drivers_bounds_the_drivers_of_an_entry() -> None:
    linked = LinkedDrivers(source=WHITE, drivers=[WHITE] * 6, n_drivers=(2, 3))
    prior = _plain(64, driver_pool=[linked], n_covariates=(6, 6))
    sizes = set()
    for group in prior.sample(40, seed=0):
        roots = [e["link"]["causes"][0]["hidden"] for e in _drivers(group)]
        sizes.update(roots.count(r) for r in roots[:2])
        assert len(set(roots)) >= 2
    assert sizes == {2, 3}


def test_a_forecast_of_the_target_can_replace_a_cause() -> None:
    prior = _plain(
        driver_pool=[
            LinkedDrivers(source=WHITE, drivers=[WHITE] * 3, p_chain=1.0, p_proxy=0.5)
        ],
        n_covariates=(3, 3),
        n_informative=(1, 2),
        target_forecast=ForecastSpec(),
    )
    replaced = 0
    for group in prior.sample(60, seed=0):
        entries = _drivers(group)
        (forecast,) = (e for e in entries if e["kind"] == "target_forecast")
        assert forecast["informative"] and not {"link", "proxy"} & set(forecast)
        hidden = group.recipe["hidden"]
        channels, series = _latent(prior, group)
        assert forecast["channel"] not in channels and len(series) == len(hidden)
        for entry in entries:
            if entry is forecast:
                continue
            channel, (cause,) = entry["channel"], entry["link"]["causes"]
            assert cause.get("channel") != forecast["channel"]
            np.testing.assert_array_equal(channels[channel], group.values[channel])
            # The covariate it replaced is still a cause, now a hidden one
            replaced += "link" in hidden[cause.get("hidden", 0)]
    assert replaced > 10


def test_signed_targets_have_no_linked_capacities() -> None:
    linked = LinkedDrivers(source=WHITE, drivers=[CAPPED_FOLLOWER, WHITE])
    prior = _plain(driver_pool=[linked, COUNTS], n_covariates=(2, 2))
    for group in prior.sample(20, seed=0):
        assert not any("link" in e for e in _drivers(group))
    prior = _plain(target_pool=[COUNTS], driver_pool=[linked], n_covariates=(2, 2))
    kinds = {t["kind"] for g in prior.sample(20, seed=0) for t in g.recipe["terms"]}
    assert "capacity" in kinds


def test_burn_in_covers_a_chain_of_links() -> None:
    fields = {"source": WHITE, "drivers": [WHITE] * 3, "link": Link(max_lag=50)}
    assert (
        _regression(max_lag=0, driver_pool=[LinkedDrivers(**fields)]).largest_lag == 50
    )
    for passes_on in ({"p_chain": 0.5}, {"n_causes": (1, 2)}):
        chain = LinkedDrivers(**fields, **passes_on)
        assert _regression(max_lag=0, driver_pool=[chain]).largest_lag == 150
    hidden = LinkedDrivers(**fields, n_hidden=(0, 1))
    assert _regression(max_lag=0, driver_pool=[hidden]).largest_lag == 100
    # From the source to an informative driver, the target and its consequence,
    # over two entries if one has no room for all of it
    for fields_, lag in (
        ({}, 100),
        ({"p_chain": 0.5}, 300),
        ({"n_hidden": (1, 1)}, 150),
    ):
        linked = LinkedDrivers(**fields, **fields_, p_consequence=0.5)
        assert _regression(max_lag=0, driver_pool=[linked]).largest_lag == lag
    with pytest.raises(ValidationError, match="burn_in"):
        _plain(driver_pool=[chain])


@pytest.mark.parametrize("effect", ["p_proxy", "p_confounded"])
def test_a_hidden_capacity_can_be_without_effect(effect) -> None:
    """Demand that is zero while it is calibrated has no level to cap."""
    capped = [FollowerSpec(series=LEVELS, response=Capacity(ratio=(0.5, 0.5)))] * 3
    linked = LinkedDrivers(source=WHITE, drivers=capped, n_hidden=(1, 1), **{effect: 1})
    rare = GeneratorSpec(
        generator=PoissonProcessGenerator, params={"lambda_rate": 0.01}, support="count"
    )
    for target, usable in ((rare, {True, False}), (COUNTS, {True})):
        prior = _plain(target_pool=[target], driver_pool=[linked], n_covariates=(2, 2))
        seen = set()
        for group in prior.sample(60, seed=0):
            term = next(t for t in group.recipe["terms"] if "source" in t)
            if term["kind"] != "capacity":
                continue  # the target responds to the source
            used = term["reference"] is not None
            seen.add(used)
            for entry in _drivers(group):
                assert (bool({"proxy", "confounded"} & set(entry))) == used
                assert "confounded" not in entry or entry["informative"]
        assert seen == usable


def test_linked_driver_pool_replays_and_shards() -> None:
    prior = GroupPrior(
        mechanism=RegressionSpec(driver_pool=linked_driver_pool()), length=(64, 128)
    )
    batch = prior.sample(80, seed=4)
    seen = set()
    for group in batch:
        channels, _ = _latent(prior, group)
        for entry in _drivers(group):
            causes = entry["link"]["causes"]
            seen |= {"proxy", "confounded", "consequence"} & set(entry)
            seen |= {k for c in causes for k in ("hidden", "channel") if k in c}
            seen.add(len(causes))
            np.testing.assert_array_equal(
                channels[entry["channel"]], group.values[entry["channel"]]
            )
    kinds = {"proxy", "confounded", "consequence", "hidden", "channel"}
    assert seen == kinds | {1, 2}
    later = prior.sample(5, seed=4, start_group=40, n_jobs=1)
    for i, group in enumerate(later):
        np.testing.assert_array_equal(group.values, batch[40 + i].values)
        recipe = json.loads(json.dumps(group.recipe))
        np.testing.assert_array_equal(prior.replay(recipe).values, group.values)


def test_the_source_can_cap_the_target() -> None:
    capped = SourceSpec(series=LEVELS, response=Capacity(ratio=(0.5, 0.5)))
    fields = {"source": capped, "drivers": [WHITE, WHITE]}
    exposed = LinkedDrivers(**fields, p_proxy=1.0)
    prior = _plain(target_pool=[COUNTS], driver_pool=[exposed], n_covariates=(2, 2))
    for group in prior.sample(10, seed=0):
        (term,) = group.recipe["terms"]
        assert term["kind"] == "capacity"
        limit = term["reference"] * _latent(prior, group)[1][0]
        assert (group.values[group.target_index] < limit + 1).all()
    # A signed target cannot have it, unless it never responds to the source
    for linked, taken in ((exposed, False), (LinkedDrivers(**fields), True)):
        prior = _plain(driver_pool=[linked, COUNTS], n_covariates=(2, 2))
        batch = prior.sample(20, seed=0)
        assert any("link" in e for g in batch for e in _drivers(g)) == taken


def test_groups_whose_only_effect_is_replaced_have_no_consequences() -> None:
    linked = LinkedDrivers(source=WHITE, drivers=[WHITE] * 3, p_consequence=1.0)
    fields = {"driver_pool": [linked], "n_covariates": (3, 3)}
    for n_informative in (1, 2):
        prior = _plain(
            **fields,
            n_informative=(n_informative, n_informative),
            target_forecast=ForecastSpec(),
        )
        for group in prior.sample(20, seed=0):
            caused = [e for e in _drivers(group) if e.get("consequence")]
            assert len(group.recipe["terms"]) == n_informative - 1
            assert len(caused) == n_informative - 1


@pytest.mark.parametrize("scale", ["window", "unit", "relative"])
def test_calibration_statistics_follow_the_scale(scale) -> None:
    linked = LinkedDrivers(
        source=WHITE,
        drivers=[FollowerSpec(series=PRICE, scale=scale)] * 2,
        p_consequence=1.0,
    )
    prior = _plain(driver_pool=[linked], n_covariates=(2, 2))
    kinds = set()
    for group in prior.sample(10, seed=0):
        channels, _ = prior.draw_covariates(group.recipe)
        for entry in _drivers(group):
            kinds.add("consequence" in entry)
            x = channels[entry["channel"]][: prior.burn_in]
            expected = {
                "window": (x.mean(), x.std()),
                "unit": (0.0, 1.0),
                "relative": (x.mean(), 0.2 * abs(x.mean())),
            }[scale]
            got = entry["calibration_mean"], entry["calibration_std"]
            assert got == pytest.approx(expected)
    assert kinds == {True, False}


def test_groups_do_not_depend_on_how_many_are_drawn_at_once(monkeypatch) -> None:
    mechanism = RegressionSpec(driver_pool=linked_driver_pool())
    priors = GroupPrior(mechanism=mechanism, length=(64, 128)), energy_prior()
    whole = [p.sample(12, seed=3, start_group=5) for p in priors]
    monkeypatch.setattr(prior_module, "_GROUPS_AT_ONCE", 5)
    for p, batch in zip(priors, whole, strict=True):
        for a, b in zip(p.sample(12, seed=3, start_group=5), batch, strict=True):
            assert a.group_id == b.group_id and a.recipe == b.recipe
            np.testing.assert_array_equal(a.values, b.values)


def _upstream(group, start: tuple, without: tuple | None = None) -> set[tuple]:
    """Everything that ``start``, a channel or hidden series, follows, leaving out
    paths through ``without``."""
    links = {("channel", e["channel"]): e.get("link") for e in _drivers(group)}
    links |= {
        ("hidden", k): h.get("link") for k, h in enumerate(group.recipe["hidden"])
    }
    found, todo = set(), [start]
    while todo:
        link = links.get(todo.pop())
        for cause in link["causes"] if link else ():
            parent = _parent(cause)
            if parent != without and parent not in found:
                found.add(parent)
                todo.append(parent)
    return found


@pytest.mark.parametrize("target_forecast", [None, ForecastSpec(p=0.5)])
def test_the_recipe_tells_proxies_from_indirect_causes(target_forecast) -> None:
    mechanism = RegressionSpec(
        driver_pool=linked_driver_pool(), target_forecast=target_forecast
    )
    prior = GroupPrior(mechanism=mechanism, length=(32, 48))
    names = {"proxy", "confounded", "consequence", "indirect"}
    seen: dict[frozenset, int] = {}
    for group in prior.sample(1500, seed=1):
        if "hidden" not in group.recipe:
            continue
        target = ("channel", group.target_index)
        responds = {
            ("hidden", t["source"]["hidden"])
            if t["driver_channel"] is None
            else ("channel", t["driver_channel"])
            for t in group.recipe["terms"]
        }
        for entry in _drivers(group):
            if entry["kind"] == "target_forecast":
                assert not names & set(entry)
                continue
            me = ("channel", entry["channel"])
            above = _upstream(group, me)
            expected = set()
            if target in above:
                expected.add("consequence")
            else:
                if any(me in _upstream(group, r) for r in responds):
                    expected.add("indirect")
                for cause in responds - {me}:
                    if entry["informative"]:
                        if above & {cause, *_upstream(group, cause, without=me)}:
                            expected.add("confounded")
                    elif above & {cause, *_upstream(group, cause)} and not expected:
                        expected.add("proxy")
            assert names & set(entry) == expected
            key = frozenset(
                expected | ({"informative"} & {k for k in entry if entry[k]})
            )
            seen[key] = seen.get(key, 0) + 1
    both = frozenset({"informative", "confounded", "indirect"})
    for key in ({"proxy"}, {"indirect"}, {"consequence"}, both):
        assert seen.get(frozenset(key), 0) > 10, (key, seen)


def test_covariates_that_share_a_cause_with_an_informative_one_are_labelled() -> None:
    _, batch = _follow(20, drivers=[WHITE] * 3, informative=2, n_covariates=3)
    for group in batch:
        # The hidden source reaches the target through the first two
        first, second, third = sorted(_drivers(group), key=lambda e: -e["informative"])
        assert first["confounded"] and second["confounded"] and third["proxy"]
    _, batch = _follow(20, informative=1)
    for group in batch:
        only, other = sorted(_drivers(group), key=lambda e: -e["informative"])
        assert "confounded" not in only and other["proxy"]
    related = 0
    for group in retail_prior().sample(200, seed=0):
        entries = [e for e in _drivers(group) if "link" in e]
        effects = {_parent(e["link"]["causes"][0]) for e in entries if e["informative"]}
        for entry in entries:
            if not entry["informative"]:
                shares = _parent(entry["link"]["causes"][0]) in effects
                assert ("proxy" in entry) == shares
                related += shares
    assert related > 30


def test_an_effect_past_the_covariate_is_what_confounds() -> None:
    """The hidden cause of the target follows the covariate itself: nothing
    that moves the covariate reaches the target without it."""
    fields = {"n_hidden": (1, 1), "p_chain": 1.0, "p_confounded": 1.0}
    _, batch = _follow(60, length=64, drivers=[WHITE] * 3, **fields, n_covariates=2)
    seen = set()
    for group in batch:
        cause = max(
            t.get("source", {}).get("hidden", -1) for t in group.recipe["terms"]
        )
        for entry in _drivers(group):
            me = ("channel", entry["channel"])
            if cause == 1 and me in _upstream(group, ("hidden", 1)):
                assert entry["indirect"] and "confounded" not in entry
                seen.add("before")
            else:
                assert entry["confounded"]
                seen.add("after")
    assert seen == {"before", "after"}


def test_informative_covariates_can_be_anywhere_in_a_chain() -> None:
    _, batch = _follow(200, drivers=[WHITE] * 4, p_chain=1.0, informative=2, length=64)
    pairs = set()
    for group in batch:
        informative = {e["channel"]: e["informative"] for e in _drivers(group)}
        for entry in _drivers(group):
            (cause,) = _causes(entry)
            if "channel" in cause:
                pairs.add((informative[cause["channel"]], entry["informative"]))
    assert pairs == {(a, b) for a in (True, False) for b in (True, False)}


def test_events_follow_the_highest_values_unless_the_sign_says_otherwise() -> None:
    """Whatever ``sign=None`` draws for covariates that share variance."""
    for sign, expected in ((None, 1), (1, 1), (-1, -1)):
        link = {"sign": sign, "share": (1.0, 1.0), "event_share": (0.1, 0.1)}
        prior, batch = _follow(10, drivers=[FLAG, SHARE], link=link, length=500)
        for group in batch:
            _, (source,) = _latent(prior, group)
            for entry in _drivers(group):
                assert _causes(entry)[0]["sign"] == expected
                active = group.values[entry["channel"]] > 0
                assert (expected * source[active]).min() > (
                    expected * source[~active]
                ).max()
    _, batch = _follow(20, link={"sign": None}, length=64)
    signs = {_causes(e)[0]["sign"] for g in batch for e in _drivers(g)}
    assert signs == {-1, 1}


def test_coupling_needs_values() -> None:
    with pytest.raises(ValidationError, match="LinkedDrivers couples events"):
        CoupledSpec(base_pool=[WHITE, FLAG])
    pool = [d.series for d in event_driver_pool() if d.series.support.high != 1]
    prior = GroupPrior(
        mechanism=CoupledSpec(base_pool=pool, n_channels=(2, 2)), length=(200, 200)
    )
    # Every other pool entry is coupled, not only recorded as such
    for group in prior.sample(30, seed=0):
        for entry in group.recipe["channels"][-1:]:
            spec = _spec_of(prior, group.recipe)
            alone = prior.draw_channel(
                spec, prior.burn_in + group.length, entry["seed"]
            )[prior.burn_in :]
            moved = not np.array_equal(alone, group.values[entry["channel"]])
            assert moved or alone.std() == 0


def test_draw_covariates_needs_a_recipe_of_the_prior() -> None:
    prior, (group,) = _follow(1, length=64)
    other, _ = _follow(1, length=65)
    with pytest.raises(ValueError, match="different prior"):
        other.draw_covariates(group.recipe)
    coupled = GroupPrior(mechanism=CoupledSpec(), length=(64, 64))
    with pytest.raises(ValueError, match="RegressionSpec"):
        coupled.draw_covariates(coupled.sample(1, seed=0)[0].recipe)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"drivers": [FLAG]}, "at least 2"),
        ({"drivers": [FLAG, BINARY_STEPS]}, "needs an EventGenerator"),
        # Each role has its own spec, which only takes what applies to it
        ({"drivers": [FLAG, PROMOTION]}, "FollowerSpec"),
        ({"source": PROMOTION}, "SourceSpec"),
        ({"source": {"series": FLAG, "p_known_future": 1.0}}, "p_known_future"),
        ({"n_drivers": (1, 3)}, "n_drivers"),
        ({"n_drivers": (0, 1)}, "n_drivers"),
        ({"p_chain": 1.5}, "less than or equal to 1"),
        ({"p_proxy": 0.6, "p_confounded": 0.6}, "must not exceed 1"),
        ({"n_causes": (0, 1)}, "n_causes"),
        ({"n_causes": (2, 1)}, "n_causes"),
        ({"n_hidden": (0, 2)}, "n_hidden"),
        ({"n_hidden": (1, 0)}, "n_hidden"),
        ({"n_hidden": (0, 1), "n_drivers": (1, 2)}, "n_hidden"),
        ({"weight": 0.0}, "greater than 0"),
    ],
)
def test_linked_driver_validation(bad, match) -> None:
    with pytest.raises(ValidationError, match=match):
        LinkedDrivers(**{"source": FLAG, "drivers": [FLAG, FLAG], **bad})


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"share": (0.5, 1.5)}, "share"),
        ({"event_share": (0.5, 0.1)}, "event_share"),
        ({"adstock_decay": (0.5, 1.0)}, "adstock_decay"),
        ({"edge_kinds": []}, "edge_kinds"),
        ({"max_lag": -1}, "greater than or equal to 0"),
    ],
)
def test_link_validation(bad, match) -> None:
    with pytest.raises(ValidationError, match=match):
        Link(**bad)


def test_only_linked_drivers_take_a_link() -> None:
    with pytest.raises(ValidationError, match="link"):
        DriverSpec(series=WHITE, link=Link())


def _closed_shop(p_backlog: float) -> GroupPrior:
    """Demand with a capacity it often exceeds, and days without any sales."""
    return _plain(
        1000,
        target_pool=[COUNTS],
        driver_pool=[
            DriverSpec(
                series=LEVELS,
                response=Capacity(
                    ratio=(1.1, 1.1), p_backlog=p_backlog, backlog=(1.0, 1.0)
                ),
            ),
            DriverSpec(series=FLAG, response=Closure(level=(0.0, 0.0))),
        ],
        n_covariates=(2, 2),
        n_informative=(2, 2),
    )


def test_a_queue_outlasts_a_closure() -> None:
    """What waits is not sold while the target is closed. All of it still waits
    after that, as the share that does from step to step is 1 here."""
    checked = 0
    pairs = zip(
        _closed_shop(1.0).sample(60, seed=0, components=True),
        _closed_shop(0.0).sample(60, seed=0),
        strict=True,
    )
    for queued, lost in pairs:
        terms = {t["kind"]: t for t in queued.recipe["terms"]}
        if set(terms) != {"capacity", "switch"}:
            continue
        cap = (
            terms["capacity"]["reference"]
            * queued.values[terms["capacity"]["driver_channel"]]
        )
        closed = queued.values[terms["switch"]["driver_channel"]] > 0
        y, without = (g.values[g.target_index] for g in (queued, lost))
        assert (y[closed] == 0).all() and (without[closed] == 0).all()
        demand = queued.components["base"]
        waiting = None
        for t in range(1, len(y)):
            # The queue is known once it is used up
            if waiting is None:
                waiting = 0.0 if y[t] < np.floor(cap[t]) and not closed[t] else None
                continue
            if closed[t]:
                continue
            sold = min(demand[t] + waiting, cap[t])
            assert abs(y[t] - sold) < 1.0
            waiting += demand[t] - sold
            checked += closed[t - 1] and waiting > 0
    assert checked > 50


# -- the size of an event's effect -------------------------------------------------


@pytest.mark.parametrize("std", [np.nan, np.inf, -1.0])
def test_the_kernel_rejects_an_invalid_event_effect(monkeypatch, std) -> None:
    effect = {"std": std, "seed": 0}
    monkeypatch.setattr(regression, "_draw_event_effect", lambda *_: effect)
    prior = _plain(driver_pool=[DriverSpec(series=FLAG, scale="unit")])
    with pytest.raises(ValueError, match="event_std must be finite"):
        prior.sample(1, seed=0)


def test_event_effects_differ_between_events() -> None:
    varied = DriverSpec(
        series=FLAG, scale="unit", sign=1, response=Response(max_lag=0, p_adstock=0.0)
    )
    fixed = _plain(3000, driver_pool=[varied])
    response = Response(max_lag=0, p_adstock=0.0, event_effect_std=(0.5, 0.5))
    varied = varied.model_copy(update={"response": response})
    ratios = []
    pairs = zip(
        fixed.sample(12, seed=0, components=True),
        _plain(3000, driver_pool=[varied]).sample(12, seed=0, components=True),
        strict=True,
    )
    for same, group in pairs:
        # Only the target changes
        x, _ = _xy(group)
        np.testing.assert_array_equal(x, _xy(same)[0])
        (term,) = group.recipe["terms"]
        assert term["event_effect"]["std"] == 0.5
        assert "event_effect" not in same.recipe["terms"][0]
        effect = group.components["effect"]
        assert (effect[x == 0] == 0).all() and (effect[x > 0] > 0).all()
        # One size per event
        inside = (x[1:] > 0) & (x[:-1] > 0)
        np.testing.assert_allclose(effect[1:][inside], effect[:-1][inside])
        starts = np.flatnonzero((x > 0) & (np.r_[0.0, x[:-1]] == 0))
        ratios.append(effect[starts] / same.components["effect"][starts])
    ratios = np.concatenate(ratios)
    assert len(ratios) > 400
    assert ratios.mean() == pytest.approx(1.0, abs=0.1)
    assert np.log(ratios).std() == pytest.approx(0.5, abs=0.05)


def test_the_rebound_of_an_event_has_its_size() -> None:
    prior = _plain(
        driver_pool=[PROMOTION],
        edge_kinds=["linear"],
        p_rebound=1.0,
        event_effect_std=(0.8, 0.8),
    )
    for group in prior.sample(10, seed=0):
        effect, rebound = group.recipe["terms"]
        assert effect["event_effect"] == rebound["event_effect"]


def test_event_effects_need_events() -> None:
    varied = Response(event_effect_std=(0.1, 0.5))
    for series, scale in ((PRICE, "relative"), (WHITE, "unit"), (LEVELS, "unit")):
        with pytest.raises(ValidationError, match="needs a series of events"):
            DriverSpec(series=series, response=varied, scale=scale)
    for series in (FLAG, SHARE, BINARY_STEPS):
        DriverSpec(series=series, response=varied)
    with pytest.raises(ValidationError, match="event_effect_std"):
        Response(event_effect_std=(0.5, 0.1))
    # A shared response leaves drivers without events alone
    plain, shared = (
        _plain(event_effect_std=(0.0, high)).sample(5, seed=0) for high in (0.0, 0.5)
    )
    for a, b in zip(plain, shared, strict=True):
        np.testing.assert_array_equal(a.values, b.values)


# -- rules -------------------------------------------------------------------------


@pytest.mark.parametrize("target", [WHITE, COUNTS])
def test_closure_shuts_the_target_down(target) -> None:
    prior = _plain(target_pool=[target], driver_pool=[CLOSED])
    for group in prior.sample(10, seed=1, components=True):
        flag, y = _xy(group)
        rule = group.recipe["terms"][0]
        assert rule["kind"] == "switch" and group.recipe["calibration"] == "no_effect"
        assert (rule["reference"] == 0.0) == target.support.nonnegative
        base = group.components["base"]
        rest, keep = rule["reference"], rule["coef"]
        expected = np.where(flag > 0, rest + keep * (base - rest), base)
        _assert_observes(y, expected, target.support)


def test_capacity_caps_the_target() -> None:
    prior = _plain(target_pool=[COUNTS], driver_pool=[CAPPED])
    bound = 0
    for group in prior.sample(10, seed=1, components=True):
        capacity, y = _xy(group)
        limit = group.recipe["terms"][0]["reference"] * capacity
        capped = np.minimum(group.components["base"], limit)
        _assert_observes(y, capped, COUNTS.support)
        bound += (capped < group.components["base"]).any()
    assert bound > 5


def test_demand_above_a_capacity_waits() -> None:
    term = Term(kind="capacity", driver=0, coef=15.0, backlog=0.8)
    base = GeneratorSpec(
        generator=PoissonProcessGenerator,
        params={"lambda_rate": 15.0},
        support="nonnegative",
    )
    prior = _fixed([term], drivers=(LEVELS,), target=base)
    waited = 0
    for group in prior.sample(5, seed=0):
        assert group.recipe["terms"][0]["backlog"] == 0.8
        target, capacity = group.recipe["channels"]
        total = prior.burn_in + 200
        demand = prior.draw_channel(base, total, target["seed"])
        limit = 15.0 * prior.draw_channel(LEVELS, total, capacity["seed"])
        waiting, expected = 0.0, np.empty(total)
        for t in range(total):
            wanted = demand[t] + waiting
            expected[t] = min(wanted, limit[t])
            waiting = 0.8 * (wanted - expected[t])
        y = group.values[group.target_index]
        np.testing.assert_allclose(y, expected[prior.burn_in :])
        waited += (y > np.minimum(demand, limit)[prior.burn_in :]).sum()
    assert waited > 100


def test_what_waits_stays_below_every_capacity() -> None:
    base = GeneratorSpec(
        generator=PoissonProcessGenerator,
        params={"lambda_rate": 15.0},
        support="nonnegative",
    )

    def sample(backlog):
        terms = [
            Term(kind="capacity", driver=0, coef=15.0),
            Term(kind="capacity", driver=1, coef=15.0, backlog=backlog),
        ]
        prior = _fixed(terms, drivers=(LEVELS, LEVELS), target=base)
        return prior.sample(20, seed=0)

    served = 0
    for waits, lost in zip(sample(0.8), sample(0.0), strict=True):
        y = waits.values[waits.target_index]
        for term in waits.recipe["terms"]:
            limit = term["reference"] * waits.values[term["driver_channel"]]
            assert (y <= limit * (1 + 1e-12)).all()
        served += (y > lost.values[lost.target_index]).sum()
    assert served > 100


def test_a_backlog_is_sampled_and_leaves_the_capacity_in_place() -> None:
    def sample(**backlog):
        capacity = Capacity(ratio=(0.8, 1.2), **backlog)
        driver = DriverSpec(series=LEVELS, response=capacity)
        return _plain(target_pool=[COUNTS], driver_pool=[driver]).sample(40, seed=0)

    with_backlog = higher = 0
    for lost, waits in zip(sample(), sample(p_backlog=0.5), strict=True):
        (a,), (b,) = lost.recipe["terms"], waits.recipe["terms"]
        x, y = _xy(waits)
        np.testing.assert_array_equal(x, _xy(lost)[0])
        assert a["reference"] == b["reference"]
        assert COUNTS.support.contains(y) and (y < b["reference"] * x + 1).all()
        if "backlog" in b:
            assert 0.5 <= b["backlog"] <= 1.0
            with_backlog += 1
            higher += y.sum() > _xy(lost)[1].sum()
        else:
            np.testing.assert_array_equal(lost.values, waits.values)
    assert 10 < with_backlog < 30
    assert higher > with_backlog / 2


def test_rules_in_a_fixed_regression() -> None:
    terms = [
        Term(kind="switch", driver=0, coef=0.0),
        Term(kind="capacity", driver=1, coef=2.0),
    ]
    group = _fixed(terms, drivers=(FLAG, LEVELS), intercept=1.5).sample(1, 0)[0]
    channel = {i: e["channel"] for i, e in enumerate(group.recipe["channels"])}
    flag, level = group.values[channel[1]], group.values[channel[2]]
    y = group.values[group.target_index]
    np.testing.assert_allclose(y, np.where(flag > 0, 0.0, np.minimum(1.5, 2 * level)))


def _linear_effect(group) -> np.ndarray:
    """The additive effect a recipe with one lag-0 linear term describes."""
    recipe = group.recipe
    (term,) = [t for t in recipe["terms"] if t["kind"] == "linear"]
    entry = next(
        e for e in recipe["channels"] if e["channel"] == term["driver_channel"]
    )
    z = group.values[term["driver_channel"]] - entry["calibration_mean"]
    raw = term["coef"] * z / entry["calibration_std"]
    return recipe["effect_scale"] * (raw - recipe["effect_center"])


def test_counts_are_integers_with_the_requested_mean() -> None:
    prior = _plain(target_pool=[COUNTS], p_count=1.0, length=4000)
    for group in prior.sample(6, seed=1, components=True):
        y = group.values[group.target_index]
        # The mean is set on the 128 burn-in steps, so it is matched up to noise
        assert y.mean() == pytest.approx(group.recipe["count"]["mean"], rel=0.25)
        # The recipe gives the effect in counts
        np.testing.assert_allclose(_linear_effect(group), group.components["effect"])
        np.testing.assert_array_equal(y, np.round(y))
        assert y.min() >= 0
        expected = np.clip(
            group.components["base"] + group.components["effect"], 0, None
        )
        shape = group.recipe["count"]["shape"] or np.inf
        variance = expected + expected**2 / shape
        z = (y - expected).sum() / np.sqrt(variance.sum())
        assert abs(z) < 5


def test_count_rules_are_recorded_in_counts() -> None:
    prior = _plain(
        target_pool=[COUNTS],
        n_covariates=(2, 2),
        n_informative=(2, 2),
        driver_pool=[
            WHITE,
            DriverSpec(series=LEVELS, response=Capacity(ratio=(0.8, 0.8))),
        ],
        p_count=1.0,
        length=2000,
    )
    checked = 0
    for group in prior.sample(24, seed=0, components=True):
        if sorted(t["kind"] for t in group.recipe["terms"]) != ["capacity", "linear"]:
            continue
        rule = group.recipe["terms"][1]
        if rule["reference"] is None:
            continue
        cap = rule["reference"] * group.values[rule["driver_channel"]]
        expected = group.components["base"] + group.components["effect"]
        expected = np.clip(np.minimum(expected, cap), 0, None)
        assert (cap < expected.max() + 1e-9).any()
        y = group.values[group.target_index]
        shape = group.recipe["count"]["shape"] or np.inf
        variance = expected + expected**2 / shape
        assert abs((y - expected).sum()) < 5 * np.sqrt(variance.sum())
        checked += 1
    assert checked >= 6


def test_counts_need_demand_on_the_calibration_window(monkeypatch) -> None:
    config = {"mean": 10.0, "shape": None, "seed": 0}
    base = np.ones(150)
    y = np.r_[np.tile([0.0, 1.0], 50), np.full(50, 2.0)]
    counts, factor = regression._counts(y, 100, config, base)
    assert factor == pytest.approx(10.0 / 0.5)
    assert (counts[:100:2] == 0).all()
    assert counts[1:100:2].mean() == pytest.approx(20.0, rel=0.2)
    for left in (0.0, 0.1):
        assert regression._counts(left * y, 100, config, base) is None
    # Such a group is redrawn; a high bar makes that common
    monkeypatch.setattr(regression, "_MIN_COUNT_SHARE", 0.95)
    prior = GroupPrior(
        mechanism=RegressionSpec(driver_pool=event_driver_pool(), p_count=1.0),
        length=(200, 200),
    )
    redrawn = 0
    for group in prior.sample(400, seed=1):
        redrawn += any("no demand" in f for f in group.recipe["failures"])
        if "count" in group.recipe:
            y = group.values[group.target_index]
            assert 0 < y.mean() < 20 * group.recipe["count"]["mean"]
    assert redrawn > 0


def test_lasting_retail_prices_always_lower_sales() -> None:
    prior = retail_prior(length=(64, 64))
    seen = 0
    for group in prior.sample(200, seed=0):
        price = {
            e["channel"]
            for e in group.recipe["channels"]
            if e["kind"] == "covariate" and "Price" in e["spec"]["generator"]
        }
        terms = group.recipe["terms"]
        assert all(t["partner"] is None for t in terms)
        for channel in price:
            # A rebound is a later, smaller term of the opposite sign
            effects = [t for t in terms if t["driver_channel"] == channel]
            if effects:
                assert effects[0]["coef"] < 0
                assert sum(t["coef"] for t in effects) < 0
                assert len({(t["kind"], t["param"]) for t in effects}) == 1
                seen += 1
    assert seen > 20


# -- origins, issued forecasts and future cuts ----------------------------------------


@pytest.mark.parametrize(
    "mechanism",
    [RegressionSpec(), CoupledSpec(), _simulation()],
    ids=lambda m: m.kind,
)
def test_every_mechanism_gets_an_origin(mechanism) -> None:
    prior = GroupPrior(mechanism=mechanism, length=(100, 140), horizon=(10, 20))
    batch = prior.sample(30, seed=0)
    horizons = {g.length - g.origin for g in batch}
    assert horizons <= set(range(10, 21)) and len(horizons) > 5
    np.testing.assert_array_equal(
        batch.to_padded()["horizon"], [g.length - g.origin for g in batch]
    )


def test_padded_horizon_counts_the_kept_forecast_steps() -> None:
    batch = _plain(100, (20, 20)).sample(3, seed=0)
    for align, max_length, kept in [
        ("end", None, 20),
        ("end", 50, 20),
        ("end", 10, 10),
        ("start", 50, 0),
        ("start", 90, 10),
    ]:
        out = batch.to_padded(align=align, max_length=max_length)
        assert (out["horizon"] == kept).all(), (align, max_length)


def test_padded_origin_position() -> None:
    batch = GroupPrior(length=(60, 120), horizon=(5, 20)).sample(8, seed=0)
    assert len({g.length for g in batch}) > 1
    for align in ("end", "start"):
        out = batch.to_padded(align=align, dtype=np.float64)
        stop = out["values"].shape[-1] if align == "end" else out["lengths"]
        for i, at in enumerate(np.broadcast_to(stop, len(batch)) - out["horizon"]):
            group = batch[i]
            np.testing.assert_array_equal(
                out["values"][i, : len(group.roles), at], group.values[:, group.origin]
            )


def test_target_statistics_exclude_steps_a_lead_fills(monkeypatch) -> None:
    prior = _plain(
        target_pool=[COUNTS],
        n_covariates=(2, 2),
        n_informative=(2, 2),
        p_lead=1.0,
        max_lead=6,
        p_count=1.0,
        target_forecast=ForecastSpec(),
    )
    windows = {"_counts": [], "_issue": []}
    for name, seen in windows.items():
        original = getattr(regression, name)

        def spy(x, burn_in, *args, original=original, seen=seen):
            seen.append(burn_in)
            return original(x, burn_in, *args)

        monkeypatch.setattr(regression, name, spy)
    batch = prior.sample(10, seed=0)
    leads = [max(t.get("lead", 0) for t in g.recipe["terms"]) for g in batch]
    assert max(leads) > 0
    expected = [prior.burn_in - lead for lead in leads]
    assert windows == {"_counts": expected, "_issue": expected}


def test_issued_covariates_are_forecasts_of_the_driver() -> None:
    horizon = (100, 100)
    truth = _plain(1000, horizon).sample(80, seed=3)
    issued = _plain(1000, horizon, forecast=ForecastSpec(error=(0.3, 0.3))).sample(
        80, seed=3
    )
    errors = []
    for a, b in zip(truth, issued, strict=True):
        config = b.recipe["channels"][1]["issued"]
        (x, y), (f, y_issued) = _xy(a), _xy(b)
        # The target responds to the driver, not to its forecast
        np.testing.assert_array_equal(y, y_issued)
        if config["gain"] == 1.0:
            std = b.recipe["channels"][1]["calibration_std"]
            assert np.std((f - x)[:900]) == pytest.approx(0.3 * std, rel=0.6)
            errors.append((np.std((f - x)[900:]), np.std((f - x)[:900])))
    after, before = np.array(errors).T
    assert (after > before).mean() > 0.7


@pytest.mark.stats
@pytest.mark.parametrize(
    "mechanism",
    [
        lambda f: _regression(**PLAIN, forecast=f),
        lambda f: CoupledSpec(
            base_pool=[WHITE], targets="one", p_known_future=1.0, forecast=f
        ),
        lambda f: FixedRegressionSpec(drivers=(WHITE,), terms=(), forecast=f),
    ],
    ids=["regression", "coupled", "fixed"],
)
def test_forecast_errors_grow_over_the_horizon(mechanism) -> None:
    """Up to ``1 + growth`` times the variance before the origin."""
    forecast = ForecastSpec(
        error=(0.3, 0.3), persistence=(0.0, 0.0), growth=(3.0, 3.0), p_bias=0.0
    )
    plain, issued = (
        GroupPrior(
            mechanism=mechanism(f), length=(400, 400), horizon=(100, 100), burn_in=256
        ).sample(200, seed=3)
        for f in (None, forecast)
    )
    errors = []
    for a, b in zip(plain, issued, strict=True):
        for entry in b.recipe["channels"]:
            if "issued" in entry:
                c = entry["channel"]
                errors.append((b.values[c] - a.values[c]) / a.values[c].std() / 0.3)
    variance = np.square(errors).mean(axis=0)
    assert variance[:300].mean() == pytest.approx(1.0, rel=0.1)
    for start, stop in ((300, 310), (390, 400)):
        expected = 1.0 + 3.0 * (0.5 * (start + stop + 1) - 300) / 100
        assert variance[start:stop].mean() == pytest.approx(expected, rel=0.15)


def test_forecast_errors_after_the_origin_are_fresh() -> None:
    """The archive before the origin says nothing about the run issued at it."""
    prior = _plain(400, (50, 50), forecast=ForecastSpec())
    truth = _plain(400, (50, 50)).sample(300, seed=9)
    pairs = []
    for a, b in zip(truth, prior.sample(300, seed=9), strict=True):
        config = b.recipe["channels"][1]["issued"]
        if config["gain"] == 1.0 and config["phi"] > 0.5:
            e = _xy(b)[0] - _xy(a)[0]
            pairs.append((e[349] / e[:350].std(), e[350] / e[:350].std()))
    r = np.corrcoef(np.array(pairs).T)[0, 1]
    assert abs(r) < 5 / np.sqrt(len(pairs))


@pytest.mark.parametrize(
    "mechanism",
    [
        CoupledSpec(base_pool=[WHITE], targets="one", n_channels=(4, 4)),
        CoupledSpec(base_pool=[WHITE], targets="followers", n_channels=(4, 4)),
        FixedRegressionSpec(
            drivers=(WHITE, WHITE),
            terms=(Term(kind="linear", driver=0, coef=1.0),),
            noise_std=0.1,
            n_distractors=1,
        ),
    ],
    ids=["one", "followers", "fixed"],
)
def test_every_mechanism_can_forecast_its_covariates(mechanism) -> None:
    """Only known-future covariates change; targets and past-only covariates
    keep responding to the realized series."""
    spec = ForecastSpec(p=0.6, error=(0.3, 0.3), p_bias=0.0)
    forecast = type(mechanism)(**{**dict(mechanism), "forecast": spec})
    plain, issued = (
        GroupPrior(mechanism=m, length=(400, 400), horizon=(40, 40), burn_in=256)
        for m in (mechanism, forecast)
    )
    n_future = n_issued = 0
    for a, b in zip(plain.sample(60, seed=1), issued.sample(60, seed=1), strict=True):
        assert a.roles == b.roles
        for entry in b.recipe["channels"]:
            c = entry["channel"]
            n_future += b.roles[c] == "future"
            if "issued" not in entry:
                np.testing.assert_array_equal(a.values[c], b.values[c])
                continue
            n_issued += 1
            assert b.roles[c] == "future" and entry["issued"]["gain"] == 1.0
            error = (b.values[c] - a.values[c])[:360]
            assert 0.05 < error.std() / a.values[c].std() < 0.8
        again = issued.replay(b.recipe)
        np.testing.assert_array_equal(again.values, b.values)
    assert 0.4 < n_issued / n_future < 0.8


def test_forecast_settings_are_drawn_from_their_ranges() -> None:
    spec = ForecastSpec(
        error=(0.2, 0.4),
        persistence=(0.5, 0.6),
        growth=(1.0, 2.0),
        p_bias=1.0,
        gain=(0.5, 0.7),
        offset=0.0,
    )
    for group in _plain(100, (10, 10), forecast=spec).sample(30, seed=0):
        config = group.recipe["channels"][1]["issued"]
        assert 0.2 <= config["error"] <= 0.4 and 0.5 <= config["phi"] <= 0.6
        assert 1.0 <= config["growth"] <= 2.0 and 0.5 <= config["gain"] <= 0.7
        assert config["offset"] == 0.0


SCHEDULE = GeneratorSpec(generator=ScheduleGenerator, support="count")


class _Holidays(EventGenerator):
    """Events with a kernel of their own."""


class _Tariff(StepGenerator):
    nature = "price"


def test_the_nature_of_a_series() -> None:
    def nature(spec: GeneratorSpec) -> tuple[bool, bool, bool]:
        return spec.is_events, spec.is_measured, spec.joins_events

    holidays = GeneratorSpec(generator=_Holidays)
    assert nature(FLAG) == nature(SHARE) == (True, False, True)
    assert nature(PRICE) == (False, False, True)
    assert nature(holidays) == (True, False, False)
    assert nature(GeneratorSpec(generator=_Tariff)) == (False, False, False)
    assert nature(BINARY_STEPS) == (True, False, False)
    assert nature(LEVELS) == nature(SCHEDULE) == (False, False, False)
    assert nature(WHITE) == nature(COUNTS) == (False, True, False)
    # Only the native events can be given
    with pytest.raises(ValidationError, match="needs an EventGenerator"):
        LinkedDrivers(source=WHITE, drivers=[WHITE, holidays])


@pytest.mark.parametrize("series", [FLAG, SHARE, PRICE, LEVELS, SCHEDULE])
def test_no_mechanism_forecasts_what_is_set_in_advance(series) -> None:
    noisy = ForecastSpec(error=(0.5, 0.5))
    mechanisms = [
        _regression(**{**PLAIN, "driver_pool": [series]}, forecast=noisy),
        FixedRegressionSpec(drivers=(series, WHITE), terms=(), forecast=noisy),
    ]
    if series is not FLAG:
        mechanisms.append(
            CoupledSpec(
                base_pool=[series], targets="one", p_known_future=1.0, forecast=noisy
            )
        )
    for mechanism in mechanisms:
        prior = GroupPrior(mechanism=mechanism, length=(200, 200), horizon=(20, 20))
        for group in prior.sample(5, seed=0):
            for entry in group.recipe["channels"]:
                spec = entry.get("spec", series.describe())
                if entry["role"] == "future" and spec == series.describe():
                    assert "issued" not in entry
                    assert series.support.contains(group.values[entry["channel"]])
                else:
                    assert ("issued" in entry) == (entry["role"] == "future")


def test_only_measured_drivers_take_the_shared_forecast() -> None:
    """Events and rules are set in advance: only a forecast of their own
    applies to them."""
    noisy = ForecastSpec(error=(0.5, 0.5))
    for driver in (PROMOTION, CLOSED, CAPPED):
        own = driver.model_copy(update={"forecast": noisy})
        for pool, issued in (([driver], False), ([own], True)):
            prior = _plain(target_pool=[COUNTS], driver_pool=pool, forecast=noisy)
            for group in prior.sample(3, seed=0):
                assert ("issued" in group.recipe["channels"][1]) == issued
    certain = DriverSpec(series=WHITE, forecast=ForecastSpec(p=0.0))
    prior = _plain(driver_pool=[certain], forecast=noisy)
    assert "issued" not in prior.sample(1, seed=0)[0].recipe["channels"][1]


@pytest.mark.parametrize(
    "bad",
    [
        {"p": 1.5},
        {"error": (0.0, 1.0)},
        {"error": (0.5, 0.2)},
        {"persistence": (0.0, 1.0)},
        {"growth": (-1.0, 1.0)},
        {"gain": (0.0, 1.0)},
        {"offset": -0.1},
        {"p_bias": 2.0},
    ],
)
def test_forecast_validation(bad) -> None:
    with pytest.raises(ValidationError):
        ForecastSpec(**bad)


def test_forecasts_need_known_future_covariates() -> None:
    with pytest.raises(ValidationError, match="targets='one'"):
        CoupledSpec(forecast=ForecastSpec())
    with pytest.raises(ValidationError, match="role='future'"):
        FixedRegressionSpec(
            drivers=(WHITE,), terms=(), role="past", forecast=ForecastSpec()
        )


def test_target_forecast_tracks_the_target() -> None:
    prior = _plain(
        400,
        (40, 40),
        target_forecast=ForecastSpec(error=(0.1, 0.1)),
        p_known_future=0,
    )
    for group in prior.sample(20, seed=2):
        f, y = _xy(group)
        entry = group.recipe["channels"][1]
        assert entry["kind"] == "target_forecast" and entry["informative"]
        assert group.roles[group.covariate_indices[0]] == "future"
        assert group.recipe["terms"] == []
        assert np.corrcoef(f, y)[0, 1] > 0.9


def test_null_groups_have_no_target_forecast_or_rule() -> None:
    prior = GroupPrior(
        mechanism=_regression(**{**EVERYTHING, "p_null": 1.0}), length=(64, 64)
    )
    for group in prior.sample(30, seed=0):
        assert group.recipe["null"] and group.recipe["terms"] == []
        assert {e["kind"] for e in group.recipe["channels"]} <= {"target", "covariate"}


def test_future_cuts_only_hide_known_future_covariates_after_the_origin() -> None:
    prior = GroupPrior(length=(80, 120), horizon=(10, 30))
    spec = ObservationSpec(slots=6, p_future_cut=1.0)
    batch = prior.sample(40, seed=1)
    for before, after in zip(batch, batch.observe(spec, seed=7), strict=True):
        cuts = after.recipe["observation"]["future_cut"]
        for c, role in enumerate(before.roles):
            hidden = np.flatnonzero(np.isnan(after.values[c]))
            if role != "future":
                assert hidden.size == 0
                continue
            cut = cuts.get(str(c), before.length)
            assert cut > before.origin
            np.testing.assert_array_equal(hidden, np.arange(cut, before.length))
        np.testing.assert_array_equal(prior.replay(after.recipe).values, after.values)
    with pytest.raises(ValueError, match="forecast origin"):
        GroupPrior(length=(64, 64)).sample(1, 0).observe(spec, seed=0)


def test_shuffled_controls_keep_a_valid_origin() -> None:
    batch = GroupPrior(
        mechanism=CoupledSpec(n_channels=(3, 3), targets="one"),
        length=(60, 120),
        horizon=(10, 10),
    ).sample(12, seed=0)
    shuffled = batch.shuffle_covariates(seed=1)
    for group, control in zip(batch, shuffled, strict=True):
        if "cropped_to" in control.recipe:
            donor = batch[control.recipe["covariates_from"]]
            assert control.origin == control.recipe["origin"] == donor.origin
        else:
            assert control.origin == group.origin
            assert "origin" not in control.recipe


def test_shuffled_controls_can_be_observed_with_future_cuts() -> None:
    """The longest group is cropped to a donor shorter than its own origin."""
    mechanism = RegressionSpec(n_covariates=(2, 2), p_known_future=1.0)
    parts = [
        GroupPrior(mechanism=mechanism, length=(n, n), horizon=(20, 20)).sample(k, 0)
        for n, k in ((400, 1), (100, 3))
    ]
    batch = GroupBatch(tuple(g for p in parts for g in p), parts[0].time_dtype)
    shuffled = batch.shuffle_covariates(seed=0)
    assert shuffled[0].length == 100 and shuffled[0].origin == 80
    observed = shuffled.observe(ObservationSpec(slots=2, p_future_cut=1.0), seed=0)
    for group in observed:
        hidden = np.isnan(group.values[group.covariate_indices])
        assert hidden.any() and not hidden[:, : group.origin + 1].any()


# -- followers ---------------------------------------------------------------------


def test_followers_are_targets_and_leaders_covariates() -> None:
    prior = GroupPrior(mechanism=CoupledSpec(targets="followers"), length=(64, 64))
    for group in prior.sample(40, seed=0):
        pairs = group.recipe["coupling"]["leadlag"]
        followers = {p["dst"] for p in pairs}
        leaders = {p["src"] for p in pairs} - followers
        for latent, entry in enumerate(group.recipe["channels"]):
            assert (entry["role"] != "target") == (latent in leaders)
        assert leaders and followers
    with pytest.raises(ValidationError, match="leadlag"):
        CoupledSpec(targets="followers", couplings=("mixing",))


# -- domain presets ----------------------------------------------------------------


@pytest.mark.parametrize("preset", [retail_prior, energy_prior])
def test_presets_are_priors_with_settings_to_replace(preset) -> None:
    prior = preset()
    assert isinstance(prior, GroupPrior)
    changed = preset(length=(400, 400), horizon=(10, 10), burn_in=200)
    assert changed.mechanism == prior.mechanism and changed.freq == prior.freq
    (group,) = changed.sample(1, seed=0)
    assert group.length == 400 and group.origin == 390
    with pytest.raises(ValidationError):
        preset(p_count=1.0)


@pytest.mark.parametrize("period", [2, 7, 24])
def test_retail_lengths_follow_the_period(period) -> None:
    prior = retail_prior(period)
    assert prior.length == (26 * period, 104 * period)
    assert prior.horizon == (period, 4 * period)
    assert len(prior.sample(3, seed=0)) == 3
    with pytest.raises(ValueError, match="at least 2"):
        retail_prior(1)


@pytest.mark.parametrize(
    ("freq", "day"), [("12h", 2), ("8h", 3), ("h", 24), ("15min", 96)]
)
def test_energy_groups_follow_the_frequency(freq, day) -> None:
    prior = energy_prior(freq)
    assert prior.freq == freq and prior.burn_in == (28 if day == 2 else 7 * day)
    for group in prior.sample(5, seed=0):
        assert 14 * day <= group.length <= 42 * day
        assert day <= group.length - group.origin <= 2 * day


@pytest.mark.parametrize("freq", ["D", "7min", 1])
def test_energy_needs_a_sub_daily_frequency(freq) -> None:
    with pytest.raises(ValueError, match="sub-daily"):
        energy_prior(freq)


@pytest.mark.parametrize("target", ["load", "solar", "wind", "price"])
def test_energy_targets_can_be_chosen(target) -> None:
    prior = energy_prior(targets=[target], p_known_future=1.0, forecast=None)
    for group in prior.sample(3, seed=0):
        first, *others = group.recipe["channels"]
        assert first["variable"] == target
        assert {e["observed_as"] for e in others} == {"measurement"}
        assert set(group.roles) == {"target", "future"}
    with pytest.raises(ValidationError):
        energy_prior(targets=["gas"])


# -- energy ------------------------------------------------------------------------


def _energy(target, **kw) -> GroupPrior:
    return GroupPrior(
        mechanism=_simulation((target,), n_distractors=(0, 0), **kw),
        length=(480, 480),
        horizon=(48, 48),
    )


def _variables(group) -> dict[str, np.ndarray]:
    return {e["variable"]: group.values[e["channel"]] for e in group.recipe["channels"]}


@pytest.mark.parametrize("target", ["load", "solar", "wind", "price"])
def test_energy_measurements_explain_the_target(target) -> None:
    prior = _energy(target, n_covariates=(4, 4), p_known_future=0.0, noise=(0.0, 0.0))
    correlations = []
    for group in prior.sample(12, seed=2):
        v = _variables(group)
        first = group.recipe["channels"][1]
        assert first["informative"] and first["observed_as"] == "measurement"
        assert set(group.roles) == {"target", "past"}
        if target == "solar":
            night = v["irradiance"] == 0
            assert night.any() and (v["solar"][night] == 0).all()
        if target in ("solar", "wind"):
            assert v[target].min() >= 0
            driver = {"solar": "irradiance", "wind": "wind_speed"}[target]
            correlations.append(np.corrcoef(v[driver], v[target])[0, 1])
        if target == "price":
            residual = v["load"] - v["renewables"]
            order = np.argsort(residual)
            assert (np.diff(v["price"][order]) >= -1e-9).all()
    if correlations:
        assert np.median(correlations) > 0.7


def test_load_responds_to_the_temperature() -> None:
    """Without its response to the temperature, the load repeats every week."""
    prior = _energy("load", n_covariates=(4, 4), p_known_future=0.0, noise=(0.0, 0.0))
    moved = []
    for group in prior.sample(30, seed=2):
        r = group.recipe["process"]["response"]
        if r["embedded_solar_share"]:
            continue
        v = _variables(group)
        decay = 0.5 ** (1.0 / r["thermal_half_life_hours"])
        smoothed = v["temperature"].copy()
        for t in range(1, len(smoothed)):
            smoothed[t] = decay * smoothed[t - 1] + (1 - decay) * smoothed[t]
        response = r["heating_per_degree"] * np.maximum(
            r["heating_below"] - smoothed, 0
        ) + r["cooling_per_degree"] * np.maximum(smoothed - r["cooling_above"], 0)
        profile = v["load"] / (1 + response)
        # The filter's start is forgotten after 240 h, ten half-lives or more
        week = slice(240, 480 - 168), slice(240 + 168, 480)
        np.testing.assert_allclose(profile[week[0]], profile[week[1]], rtol=5e-3)
        moved.append(np.abs(v["load"][week[0]] / v["load"][week[1]] - 1).max())
    assert len(moved) >= 10 and np.median(moved) > 0.02


def test_energy_forecasts_differ_from_measurements_consistently() -> None:
    kw = {
        "n_covariates": (3, 3),
        "noise": (0.0, 0.0),
        "forecast": ForecastSpec(error=(0.2, 0.2)),
    }
    actual = _energy("solar", p_known_future=0.0, **kw).sample(8, seed=5)
    known = _energy("solar", p_known_future=1.0, **kw).sample(8, seed=5)
    for a, f in zip(actual, known, strict=True):
        assert all(r in ("target", "future") for r in f.roles)
        va, vf = _variables(a), _variables(f)
        np.testing.assert_array_equal(va["solar"], vf["solar"])
        assert not np.allclose(va["cloud"], vf["cloud"])
        # Forecast irradiance is zero at night and follows the forecast clouds
        assert (vf["irradiance"][va["irradiance"] == 0] == 0).all()
        day = va["irradiance"] > 50
        clear_a = va["irradiance"][day] / (1 - 0.75 * va["cloud"][day] ** 3.4)
        clear_f = vf["irradiance"][day] / (1 - 0.75 * vf["cloud"][day] ** 3.4)
        np.testing.assert_allclose(clear_a, clear_f)


def test_energy_groups_without_forecasts_show_the_weather() -> None:
    actual = _energy("solar", p_known_future=0.0).sample(20, seed=5)
    known, never, some = (
        _energy("solar", p_known_future=1.0, forecast=f).sample(20, seed=5)
        for f in (None, ForecastSpec(p=0.0), ForecastSpec(p=0.5))
    )
    exact = []
    for a, k, n, s in zip(actual, known, never, some, strict=True):
        np.testing.assert_array_equal(a.values, k.values)
        np.testing.assert_array_equal(a.values, n.values)
        assert set(k.roles) == {"target", "future"}
        exact.append(np.array_equal(a.values, s.values))
        assert exact[-1] == (s.recipe["process"]["issued"] is None)
        observed = {e["observed_as"] for e in s.recipe["channels"][1:]}
        assert observed == {"measurement" if exact[-1] else "forecast"}
    assert 4 <= sum(exact) <= 16


def test_energy_follows_the_calendar_and_the_frequency() -> None:
    group = _energy("solar", noise=(0.0, 0.0)).sample(1, seed=0)[0]
    sun = group.values[group.target_index].reshape(-1, 24).mean(0)
    offset = group.recipe["process"]["utc_offset"]
    peak = np.average(np.arange(24), weights=np.roll(sun, offset))
    assert 10 < peak < 14
    for freq in ("30min", "15min"):
        GroupPrior(mechanism=_simulation(), freq=freq, length=(96, 96)).sample(3, 0)
    for freq in ("D", "7min", 1):
        with pytest.raises(ValidationError, match="sub-daily"):
            GroupPrior(mechanism=_simulation(), freq=freq)
    with pytest.raises(ValidationError, match="apply_to"):
        GroupPrior(
            mechanism=_simulation(), overlays=GroupOverlaySpec(apply_to="drivers")
        )


# -- simulators -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Tank(System):
    states: ClassVar[tuple[str, ...]] = ("inflow",)
    inflow: np.ndarray

    @property
    def doubled(self) -> np.ndarray:
        return 2.0 * self.inflow


class _Level(SystemResponse):
    informative = frozenset({"inflow"})
    support = Support()
    relative = False
    record: ClassVar[dict] = {"gain": 3.0}

    def __call__(self, system) -> np.ndarray:
        return 3.0 * system.inflow


class _TankSimulator(Simulator):
    kind: Literal["tank"] = "tank"
    targets: tuple[str, ...] = ("level",)
    covariates: ClassVar[dict] = {"level": ("inflow", "doubled")}
    surroundings: ClassVar[tuple] = ("inflow",)
    supports: ClassVar[dict] = {"inflow": Support(), "doubled": Support()}

    def draw_system(self, paths, calendar) -> _Tank:
        return _Tank({}, paths.standard_normal(len(calendar.hour)))

    def draw_response(self, *_) -> _Level:
        return _Level()


class _OffshoreSimulator(EnergySimulator):
    kind: Literal["offshore"] = "offshore"


class _CountingSimulator(_TankSimulator):
    kind: Literal["counting"] = "counting"
    supports: ClassVar[dict] = {
        "inflow": Support(low=0, step=1),
        "doubled": Support(low=0, step=1),
    }


def test_simulated_forecasts_keep_the_bounds_but_not_the_grid() -> None:
    spec = SimulationSpec(
        simulator=_CountingSimulator(), n_covariates=(2, 2), p_known_future=0.5
    )
    prior = GroupPrior(mechanism=spec, length=(100, 100), horizon=(24, 24))
    seen = set()
    for group in prior.sample(20, seed=0):
        for entry in group.recipe["channels"]:
            if entry["role"] == "target":
                continue
            x = group.values[entry["channel"]]
            assert (x >= 0).all()
            whole = bool((x == np.round(x)).all())
            assert whole == (entry["observed_as"] == "measurement")
            seen.add(whole)
    assert seen == {True, False}


def test_a_domain_only_supplies_a_simulator() -> None:
    spec = SimulationSpec(
        simulator=_TankSimulator(),
        n_covariates=(2, 2),
        n_distractors=(1, 1),
        noise=(0.0, 0.0),
        p_known_future=1.0,
    )
    prior = GroupPrior(mechanism=spec, length=(100, 100), horizon=(24, 24))
    for group in prior.sample(10, seed=0):
        target, inflow, doubled, far = sorted(
            group.recipe["channels"],
            key=lambda e: (
                e["role"] != "target",
                e.get("system") == "unrelated",
                e["variable"] == "doubled",
            ),
        )
        x = {
            k: group.values[e["channel"]]
            for k, e in enumerate((target, inflow, doubled, far))
        }
        # One forecast system: what is derived from a state follows its forecast
        np.testing.assert_allclose(x[2], 2.0 * x[1])
        assert not np.allclose(x[0], 3.0 * x[1])
        assert [e["informative"] for e in (inflow, doubled, far)] == [
            True,
            False,
            False,
        ]
        again = prior.replay(group.recipe)
        np.testing.assert_array_equal(again.values, group.values)


@pytest.mark.parametrize(
    "simulator",
    [_TankSimulator(), EnergySimulator(targets=["wind"]), _OffshoreSimulator()],
)
def test_a_simulation_survives_json(simulator) -> None:
    prior = GroupPrior(mechanism=SimulationSpec(simulator=simulator))
    again = GroupPrior.model_validate_json(prior.model_dump_json())
    assert again == prior and type(again.mechanism.simulator) is type(simulator)
    assert again.fingerprint == prior.fingerprint


class _SlowSimulator(_TankSimulator):
    kind: Literal["slow"] = "slow"

    def draw_system(self, paths, clock) -> _Tank:
        assert (np.diff(clock.day) == clock.step_hours / 24.0).all()
        season = np.sin(2 * np.pi * clock.day_of_year / 365.0)
        season += 0.01 * paths.standard_normal(len(season))
        return _Tank({"weekday": int(clock.weekday[0])}, season)


@pytest.mark.parametrize(
    ("freq", "hours"), [("D", 24), ("W", 168), ("2W-MON", 336), ("48h", 48)]
)
def test_simulators_can_have_steps_of_days(freq, hours) -> None:
    assert _SlowSimulator().step_hours(freq) == hours
    assert _SlowSimulator().step_hours("90min") == 1.5
    spec = SimulationSpec(simulator=_SlowSimulator(), noise=(0.0, 0.0), forecast=None)
    for group in GroupPrior(mechanism=spec, freq=freq, length=(80, 80)).sample(5, 0):
        process = group.recipe["process"]
        day = (process["utc_offset"] + np.arange(80) * hours) // 24
        season = (1 + process["season_shift"] + day) % 365
        expected = 3.0 * np.sin(2 * np.pi * season / 365.0)
        y = group.values[group.target_index]
        np.testing.assert_allclose(y, expected, atol=0.2)


@pytest.mark.parametrize("freq", ["MS", "4YS", "B", 1])
def test_simulators_need_steps_of_the_same_length(freq) -> None:
    with pytest.raises(ValidationError, match="same length"):
        GroupPrior(mechanism=SimulationSpec(simulator=_SlowSimulator()), freq=freq)


def test_simulators_have_a_kind_of_their_own() -> None:
    with pytest.raises(TypeError, match="needs a kind of its own"):

        class _Copy(EnergySimulator):
            pass

    def define() -> type[Simulator]:
        class _Again(_TankSimulator):
            kind: Literal["again"] = "again"

        return _Again

    # As when a notebook cell runs twice
    first, second = define(), define()
    spec = SimulationSpec(simulator={"kind": "again"})
    assert first is not second and type(spec.simulator) is second


def test_simulators_say_what_they_lack() -> None:
    def tank(**fields) -> Simulator:
        """A tank with other class attributes."""
        name = f"lacks {sorted(fields)}"
        types = {"kind": str, **dict.fromkeys(fields, ClassVar)}
        body = {"kind": name, "__module__": __name__, "__annotations__": types}
        return type(f"_Tank{len(Simulator._kinds)}", (_TankSimulator,), body | fields)

    with pytest.raises(ValidationError, match=r"\['levl'\] have no covariates"):
        _TankSimulator(targets=("levl",))
    with pytest.raises(ValidationError, match=r"no supports for \['doubled'\]"):
        tank(supports={"inflow": Support()})()
    alone = tank(surroundings=())()
    with pytest.raises(ValidationError, match="no surroundings"):
        SimulationSpec(simulator=alone)
    group = GroupPrior(
        mechanism=SimulationSpec(simulator=alone, n_distractors=(0, 0))
    ).sample(1, seed=0)[0]
    assert group.roles.count("target") == 1
    # A kind that is not a Literal can be set, but would name another simulator
    with pytest.raises(ValidationError, match="the kind of a _Tank.* not 'energy'"):
        type(alone)(kind="energy")
    with pytest.raises(TypeError, match="must define covariates"):

        class _Empty(Simulator):
            kind: Literal["empty"] = "empty"
            targets: tuple[str, ...] = ("level",)


class _DrawnSimulator(_TankSimulator):
    """A tank whose states and response a test chooses."""

    kind: Literal["drawn"] = "drawn"
    system: ClassVar = None
    response: ClassVar = _Level

    def draw_system(self, paths, clock) -> System:
        return type(self).system(paths, len(clock.hour))

    def draw_response(self, *_) -> SystemResponse:
        return self.response()


def _drawn(monkeypatch, system, response=_Level, **fields) -> GroupPrior:
    monkeypatch.setattr(_DrawnSimulator, "system", staticmethod(system))
    monkeypatch.setattr(_DrawnSimulator, "response", response)
    fields = {"p_known_future": 1.0, **fields}
    spec = SimulationSpec(simulator=_DrawnSimulator(), **fields)
    return GroupPrior(mechanism=spec, length=(100, 100), horizon=(24, 24))


def test_forecasts_need_the_states_of_a_system(monkeypatch) -> None:
    """Without them a forecast would show the truth and be recorded as one."""

    @dataclass(frozen=True)
    class _Stateless(_Tank):
        states: ClassVar[tuple[str, ...]] = ()

    def draw(paths, n) -> _Stateless:
        return _Stateless({}, paths.standard_normal(n))

    with pytest.raises(TypeError, match="_Stateless must name its latent paths"):
        _drawn(monkeypatch, draw).sample(1, seed=0)
    # Nor are they needed where nothing shows a forecast
    for fields in ({"forecast": None}, {"p_known_future": 0.0}):
        for group in _drawn(monkeypatch, draw, **fields).sample(5, seed=0):
            observed = {e.get("observed_as") for e in group.recipe["channels"]}
            assert "forecast" not in observed


def test_a_response_names_the_first_covariate(monkeypatch) -> None:
    class _Unaware(_Level):
        informative = frozenset({"doubled"})

    def draw(paths, n) -> _Tank:
        return _Tank({}, paths.standard_normal(n))

    with pytest.raises(TypeError, match="informative must name 'inflow'"):
        _drawn(monkeypatch, draw, _Unaware).sample(1, seed=0)


@pytest.mark.parametrize(
    "draw",
    [
        lambda paths, n: _Tank({}, paths.poisson(5, n)),
        lambda paths, n: _Tank({}, paths.standard_normal((n, 3))[:, 1]),
        lambda paths, n: _Tank({}, paths.standard_normal(n).astype(np.float32)),
    ],
    ids=["integers", "strided", "float32"],
)
def test_states_can_be_any_array_of_numbers(monkeypatch, draw) -> None:
    prior = _drawn(monkeypatch, draw)
    for group in prior.sample(3, seed=0):
        assert np.isfinite(group.values).all()
        assert group.recipe["process"]["issued"] is not None


def test_simulated_values_that_are_not_finite_are_not_emitted(monkeypatch) -> None:
    prior = _drawn(monkeypatch, lambda _, n: _Tank({}, np.full(n, np.nan)))
    with pytest.raises(RuntimeError, match="simulated channels not finite"):
        prior.sample(1, seed=0)


def test_simulators_are_validated() -> None:
    with pytest.raises(ValidationError, match="unknown simulator 'gas'"):
        SimulationSpec(simulator={"kind": "gas"})
    with pytest.raises(ValidationError, match="targets must not be empty"):
        EnergySimulator(targets=[])


# -- overlays with leads and hidden series --------------------------------------------


@pytest.mark.parametrize("apply_to", ["emitted", "drivers"])
def test_overlays_with_every_option(apply_to) -> None:
    prior = GroupPrior(
        mechanism=_regression(**EVERYTHING),
        length=(100, 160),
        horizon=(8, 24),
        overlays=GroupOverlaySpec(shared_rate=1.0, apply_to=apply_to),
    )
    for group in prior.sample(15, seed=0):
        again = prior.replay(group.recipe)
        np.testing.assert_array_equal(again.values, group.values)


# -- supports ------------------------------------------------------------------------


def _supports(recipe) -> dict[int, Support]:
    """The support every channel must keep, from the recipe alone."""
    channels = recipe["channels"]
    if recipe["mechanism"] == "coupled":
        support = Support(**recipe["spec"].get("support", {}))
        return {
            e["channel"]: support.continuous if "issued" in e else support
            for e in channels
        }
    if recipe["mechanism"] == "simulation":
        process = recipe["process"]
        known = {"cloud": Support(low=0, high=1)}
        known |= {name: Support() for name in ("temperature", "price")}
        for name in ("solar", "wind"):
            known[name] = Support(low=0, high=process["scale"])
        if process["response"].get("embedded_solar_share", 0) > 0:
            known["load"] = Support()
        return {
            e["channel"]: known.get(e["variable"], Support(low=0)) for e in channels
        }
    (target,) = [e for e in channels if e["kind"] == "target"]
    counted = "count" in recipe
    own = {"low": 0, "step": 1} if counted else target["spec"].get("support", {})
    out = {}
    for e in channels:
        is_target = e["kind"] in ("target", "target_forecast")
        support = Support(**(own if is_target else e["spec"].get("support", {})))
        out[e["channel"]] = support.continuous if "issued" in e else support
    return out


@pytest.mark.parametrize("overlays", [None, "emitted", "drivers"])
@pytest.mark.parametrize(
    "mechanism",
    [
        RegressionSpec(
            target_pool=[COUNTS, WHITE],
            effect_share=(0.8, 0.9),
            p_multiplicative=0.3,
            forecast=ForecastSpec(p=0.7),
            target_forecast=ForecastSpec(p=0.5),
            p_count=0.2,
        ),
        CoupledSpec(base_pool=[COUNTS, WHITE]),
        _simulation(noise=(1.0, 1.0)),
        FixedRegressionSpec(
            drivers=(COUNTS,),
            terms=(Term(kind="linear", driver=0, coef=-1.0),),
            target=COUNTS,
            noise_std=5.0,
        ),
        _regression(target_pool=[FLAG, SHARE, COUNTS], **EVERYTHING),
        CoupledSpec(base_pool=[SHARE, PRICE]),
        CoupledSpec(
            base_pool=[COUNTS, SHARE, WHITE], targets="one", forecast=ForecastSpec()
        ),
        FixedRegressionSpec(
            drivers=(COUNTS, SHARE), terms=(), target=COUNTS, forecast=ForecastSpec()
        ),
    ],
    ids=[
        "regression",
        "coupled",
        "energy",
        "fixed",
        "everything",
        "coupled/bounded",
        "coupled/forecast",
        "fixed/forecast",
    ],
)
def test_channels_keep_their_support(mechanism, overlays) -> None:
    """No effect, noise, forecast error or overlay takes a channel out of its
    support, and channels without one are left alone."""
    if overlays == "drivers" and mechanism.kind == "simulation":
        pytest.skip("energy groups have no drawn series to overlay")
    spec = overlays and GroupOverlaySpec(
        shared_rate=1.0, local_rate=0.5, apply_to=overlays
    )
    prior = GroupPrior(
        mechanism=mechanism, length=(150, 150), horizon=(20, 20), overlays=spec
    )
    batch = prior.sample(80, seed=0)
    kept, negative, off_grid = 0, 0, 0
    for group in batch:
        supports = _supports(group.recipe)
        for c, values in enumerate(group.values):
            assert supports[c].contains(values), (supports[c], group.recipe)
            kept += supports[c] != Support()
            negative += np.nanmin(values) < 0
            off_grid += np.nanmax(np.abs(values - np.round(values))) > 0
        np.testing.assert_array_equal(prior.replay(group.recipe).values, group.values)
    assert kept > 20
    if WHITE in getattr(mechanism, "target_pool", getattr(mechanism, "base_pool", [])):
        assert negative > 20 and off_grid > 20


def test_bounds_do_not_hide_an_overflow() -> None:
    terms = [Term(kind="linear", driver=0, coef=c) for c in (1e308, -1e308)]
    prior = _fixed(terms, drivers=(COUNTS,), target=COUNTS)
    with pytest.raises(RuntimeError, match="not finite or too large"):
        prior.sample(1, seed=0)


def test_additive_non_negative_targets_are_the_floored_composition() -> None:
    demand = GeneratorSpec(
        generator=COUNTS.generator, params=COUNTS.params, support="nonnegative"
    )
    prior = _plain(target_pool=[demand], effect_share=(0.9, 0.9))
    below = 0
    for group in prior.sample(10, seed=0, components=True):
        total = group.components["base"] + group.components["effect"]
        below += (total < 0).sum()
        np.testing.assert_allclose(
            group.values[group.target_index], np.maximum(total, 0.0), atol=1e-9
        )
    assert below > 0


@pytest.mark.parametrize(
    ("support", "rest"),
    [
        (Support(high=-1), -1.0),
        (Support(high=5), 0.0),
        (Support(low=2), 2.0),
        (Support(low=-3, high=-1), -3.0),
    ],
)
def test_a_closed_target_rests_in_its_support(support, rest) -> None:
    target = GeneratorSpec(
        generator=WHITE.generator, params=WHITE.params, support=support
    )
    for coef in (0.0, 0.5):
        closed = Term(kind="switch", driver=0, coef=coef)
        for group in _fixed([closed], drivers=(FLAG,), target=target).sample(10, 0):
            x, y = _xy(group)
            assert support.contains(y)
            assert group.recipe["terms"][0]["reference"] == rest
            if coef == 0.0:
                assert (y[x > 0] == rest).all()


@pytest.mark.parametrize("target", [COUNTS, FLAG])
def test_whole_number_targets_have_the_composed_expectation(target) -> None:
    """Rounding moves a target by less than one step and adds no bias, so a
    flag responds through its probability."""
    prior = _plain(2000, target_pool=[target], effect_share=(0.3, 0.3))
    low, high = target.support.bounds
    gaps = []
    for group in prior.sample(20, seed=0, components=True):
        total = group.components["base"] + group.components["effect"]
        gap = group.values[group.target_index] - np.clip(total, low, high)
        assert np.abs(gap).max() < 1.0
        gaps.append(gap)
    gaps = np.concatenate(gaps)
    assert gaps.std() > 0.2
    assert abs(gaps.mean()) < 5 * gaps.std() / np.sqrt(gaps.size)


def test_targets_without_an_effect_are_their_base() -> None:
    prior = _plain(target_pool=[COUNTS, FLAG, PRICE], p_null=1.0)
    for group in prior.sample(12, seed=0, components=True):
        np.testing.assert_array_equal(
            group.values[group.target_index], group.components["base"]
        )


def test_draws_are_brought_to_their_support() -> None:
    """A support narrower than what the generator emits applies to the series
    before anything reads it."""
    whole = GeneratorSpec(
        generator=WHITE.generator, params=WHITE.params, support=Support(low=-1, step=1)
    )
    prior = _plain(driver_pool=[whole])
    group = prior.sample(1, seed=0, components=True)[0]
    x, _ = _xy(group)
    assert set(np.unique(x)) <= {-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
    np.testing.assert_allclose(_linear_effect(group), group.components["effect"])
    raw = prior.draw_channel(WHITE, 100, 3)
    np.testing.assert_array_equal(
        prior.draw_channel(whole, 100, 3), np.maximum(np.round(raw), -1.0)
    )


@pytest.mark.parametrize(
    "pool",
    [
        default_driver_pool,
        default_target_pool,
        event_driver_pool,
        constraint_driver_pool,
        lambda: retail_prior().mechanism.target_pool,
        lambda: retail_prior().mechanism.driver_pool,
    ],
)
def test_preset_supports_describe_their_generators(pool) -> None:
    """The declared supports change no draw of the preset pools."""
    specs = RegressionSpec(driver_pool=pool()).generator_specs()
    for spec in specs:
        for seed in range(20):
            assert spec.support.contains(spec.draw(300, "h", seed)), spec


def test_given_series_keep_the_support_they_show() -> None:
    prior = _plain(
        effect_share=(0.9, 0.9),
        target_forecast=ForecastSpec(p=0.5),
        n_covariates=(2, 2),
    )
    rng = np.random.default_rng(0)
    sales = rng.poisson(3000, size=300) * rng.integers(0, 2, 300).astype(float)
    sales[50:60] = np.nan
    for x, support in (
        (sales, Support(low=0, step=1)),
        (sales - 1000, Support(step=1)),
        (sales / 7, Support(low=0)),
        (sales / 7 - 100, Support()),
    ):
        batch = prior.sample_onto([x] * 20, seed=0)
        y = np.concatenate([g.values[g.target_index] for g in batch])
        assert support.contains(y)
        # and no narrower one
        assert (np.nanmin(y) < 0) == (support.low is None)
        assert Support(step=1).contains(y) == (support.step is not None)


def test_given_support_overrides_the_observed_one() -> None:
    prior = _plain(effect_share=(0.9, 0.9))
    rates = np.random.default_rng(0).integers(0, 101, 300).astype(float)
    batch = prior.sample_onto([rates] * 10, 0, support=Support(low=0, high=100))
    y = np.concatenate([g.values[g.target_index] for g in batch])
    assert y.min() == 0 and y.max() == 100
    assert not Support(step=1).contains(y)
    with pytest.raises(ValueError, match="series 1 needs values in the given support"):
        prior.sample_onto([rates, rates - 1], 0, support="nonnegative")
    with pytest.raises(ValueError, match="support must be one of"):
        prior.sample_onto([rates], 0, support="integers")


# -- given series --------------------------------------------------------------------


def _series() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(size=300))
    sales = rng.poisson(20, size=500).astype(float)
    gaps = walk.copy()
    gaps[40:50] = np.nan
    return [walk, sales, gaps, 1e10 + 1e8 * walk]


def test_given_series_are_the_base() -> None:
    prior = _plain(100, (10, 10))
    series = _series()
    batch = prior.sample_onto(series, seed=1, components=True)
    for x, group in zip(series, batch, strict=True):
        assert group.length == len(x) == len(group.timestamps)
        assert group.origin == len(x) - 10
        missing = np.isnan(x)
        y = group.values[group.target_index]
        np.testing.assert_array_equal(np.isnan(y), missing)
        np.testing.assert_allclose(group.components["base"][~missing], x[~missing])
        total = group.components["base"] + group.components["effect"]
        whole = np.array_equal(x, np.round(x))
        _assert_observes(
            y[~missing], total[~missing], Support(step=1 if whole else None)
        )
        with pytest.raises(ValueError, match="sample_onto"):
            prior.replay(group.recipe)
    alone = prior.sample_onto(series[1:2], seed=1, start_group=1, recipes=False)[0]
    np.testing.assert_array_equal(alone.values, batch[1].values)
    assert "terms" not in alone.recipe


def test_given_null_groups_keep_the_series() -> None:
    prior = _plain(p_null=1.0, p_target_ar=1.0, p_count=1.0)
    for x, group in zip(_series(), prior.sample_onto(_series(), seed=0), strict=True):
        np.testing.assert_allclose(group.values[group.target_index], x)


@pytest.mark.parametrize("level", [1e-6, 0.01, 1.0, 5000.0, 1e9])
@pytest.mark.parametrize("start", [0.0, np.nan])
def test_given_effect_has_the_size_of_the_series(level, start) -> None:
    """Neither the unit nor a flat or missing start changes the effect."""
    prior = _plain(effect_share=(0.5, 0.5))
    rng = np.random.default_rng(0)
    x = 10 + rng.normal(size=400)
    late = np.r_[np.full(150, start), x]
    for group in prior.sample_onto([level * late] * 5, seed=0, components=True):
        assert group.recipe["calibration"] == "calibrated"
        effect = group.components["effect"][150:] / level
        # Equal shares; one constant step at 0 widens the calibration window
        assert 0.7 < effect.std() < 1.6
        np.testing.assert_allclose(
            _linear_effect(group), group.components["effect"], rtol=1e-9
        )


def test_given_effect_ignores_values_after_the_origin() -> None:
    prior = GroupPrior(
        mechanism=_regression(**{**EVERYTHING, "target_forecast": None}),
        horizon=(30, 30),
    )
    x = 10 + np.random.default_rng(0).normal(size=100)
    changed = x.copy()
    changed[70:] *= 5
    a = prior.sample_onto([x] * 40, seed=1)
    b = prior.sample_onto([changed] * 40, seed=1)
    for before, after in zip(a, b, strict=True):
        assert before.recipe["attempt"] == after.recipe["attempt"]
        np.testing.assert_allclose(before.values[:, :70], after.values[:, :70])
        i = before.target_index
        assert not np.allclose(before.values[i, 70:], after.values[i, 70:]) or any(
            t["kind"] in ("switch", "capacity") for t in before.recipe["terms"]
        )


def test_consequences_ignore_values_after_the_origin() -> None:
    """Neither their scale nor what counts as an event depends on them."""
    drivers = [WHITE, FLAG, PRICE, COUNTS]
    linked = LinkedDrivers(source=WHITE, drivers=drivers, p_consequence=1.0)
    fields = {"driver_pool": [linked], "n_covariates": (4, 4)}
    prior = GroupPrior(mechanism=_regression(**{**PLAIN, **fields}), horizon=(30, 30))
    x = 10 + np.random.default_rng(0).normal(size=200)
    changed = np.r_[x[:170], 100 - 8 * x[170:]]
    moved = 0
    a, b = (prior.sample_onto([y] * 20, seed=1) for y in (x, changed))
    for before, after in zip(a, b, strict=True):
        assert before.recipe["attempt"] == after.recipe["attempt"]
        np.testing.assert_array_equal(before.values[:, :170], after.values[:, :170])
        for entry in _drivers(before):
            c = entry["channel"]
            same = np.array_equal(before.values[c, 170:], after.values[c, 170:])
            assert same or entry["consequence"]
            moved += not same
    assert moved > 40


@pytest.mark.parametrize("spike", [1e3, 1e5, 1e9, 1e15])
def test_a_spike_after_the_origin_does_not_redraw_a_group(spike) -> None:
    """However large it is, also for covariates that follow the target in logs."""
    linked = LinkedDrivers(
        source=WHITE, drivers=[WHITE, FLAG, LEVELS, COUNTS], p_consequence=1.0
    )
    pools = {
        "linked": {"driver_pool": [linked], "n_covariates": (4, 4)},
        "plain": {"driver_pool": [WHITE, LEVELS], "effect_share": (0.5, 0.5)},
    }
    x = 20 + 3 * np.random.default_rng(0).normal(size=300)
    changed = x.copy()
    changed[285] = spike
    for name, fields in pools.items():
        mechanism = _regression(**{**PLAIN, **fields})
        prior = GroupPrior(mechanism=mechanism, horizon=(30, 30))
        a, b = (prior.sample_onto([y] * 40, seed=1) for y in (x, changed))
        for before, after in zip(a, b, strict=True):
            assert before.recipe["attempt"] == after.recipe["attempt"], name
            np.testing.assert_array_equal(before.values[:, :270], after.values[:, :270])
            assert np.isfinite(after.values).all()


@pytest.mark.parametrize("gap", [(165, 175), (150, 170), (169, 171)])
def test_a_gap_at_the_origin_does_not_reveal_what_follows(gap) -> None:
    """Covariates that follow or forecast the target read it where it is
    missing; interpolation would take the values after the origin there."""
    linked = LinkedDrivers(
        source=WHITE, drivers=[WHITE, COUNTS, FLAG], p_consequence=1.0
    )
    x = 10 + np.random.default_rng(0).normal(size=200).cumsum()
    x[slice(*gap)] = np.nan
    changed = np.r_[x[:170], 500 - 8 * x[170:]]
    for fields in (
        {"driver_pool": [linked], "n_covariates": (3, 3)},
        {"target_forecast": ForecastSpec(), "n_covariates": (2, 2)},
    ):
        mechanism = _regression(**{**PLAIN, **fields})
        prior = GroupPrior(mechanism=mechanism, horizon=(30, 30))
        a, b = (prior.sample_onto([y] * 20, seed=1) for y in (x, changed))
        for before, after in zip(a, b, strict=True):
            assert before.recipe["attempt"] == after.recipe["attempt"]
            np.testing.assert_array_equal(before.values[:, :170], after.values[:, :170])


@pytest.mark.parametrize("apply_to", [None, "emitted", "drivers"])
@pytest.mark.parametrize("later", [0.5, -40.0, -40.5])
def test_given_support_is_that_of_the_history(later, apply_to) -> None:
    """Horizon values outside the support the history shows change nothing
    before them, and are kept."""
    overlays = apply_to and GroupOverlaySpec(
        shared_rate=1.0, local_rate=0.0, apply_to=apply_to
    )
    sales = np.random.default_rng(0).poisson(3, size=120).astype(float)
    changed = sales.copy()
    changed[100] += later
    for p_null in (0.0, 1.0):
        mechanism = _regression(
            **{**EVERYTHING, "p_null": p_null, "target_forecast": None}
        )
        prior = GroupPrior(mechanism=mechanism, horizon=(30, 30), overlays=overlays)
        a = prior.sample_onto([sales] * 40, seed=1)
        b = prior.sample_onto([changed] * 40, seed=1)
        for before, after in zip(a, b, strict=True):
            # Shared changes are sized on the whole emitted channel
            if overlays is None:
                np.testing.assert_array_equal(
                    before.values[:, :90], after.values[:, :90]
                )
            y = after.values[after.target_index]
            assert Support(low=0, step=1).contains(y[:100])
            if overlays is None and p_null:
                np.testing.assert_array_equal(y, changed)


@pytest.mark.parametrize("last", [1e8, 1e12])
def test_given_history_is_usable_whatever_follows_it(last) -> None:
    prior = _plain(100, (1, 1), effect_share=(0.5, 0.5))
    x = np.r_[np.zeros(20), np.tile([1.0, 2.0], 150)]
    changed = x.copy()
    changed[-1] = last
    a = prior.sample_onto([x] * 5, seed=0)
    b = prior.sample_onto([changed] * 5, seed=0)
    for before, after in zip(a, b, strict=True):
        assert after.recipe["calibration"] == "calibrated"
        np.testing.assert_allclose(before.values[:, :-1], after.values[:, :-1])
        assert after.values[after.target_index, -1] == pytest.approx(last, rel=1e-3)


@pytest.mark.parametrize("level", [0.01, 1.0, 1e6])
def test_given_recipes_record_rules_in_target_units(level) -> None:
    rng = np.random.default_rng(0)
    x = level * (10 + np.sin(np.arange(400) / 9) + 0.2 * rng.normal(size=400))
    kw = {"n_covariates": (2, 2), "n_informative": (2, 2)}
    ratio = Capacity(ratio=(0.9, 0.9))
    capped = _plain(
        driver_pool=[WHITE, DriverSpec(series=LEVELS, response=ratio)], **kw
    )
    checked = 0
    for group in capped.sample_onto([x] * 24, seed=0, components=True):
        if sorted(t["kind"] for t in group.recipe["terms"]) != ["capacity", "linear"]:
            continue
        rule = group.recipe["terms"][1]
        cap = rule["reference"] * group.values[rule["driver_channel"]]
        total = group.components["base"] + group.components["effect"]
        assert (cap < total).any()
        np.testing.assert_allclose(
            group.values[group.target_index], np.minimum(total, cap)
        )
        checked += 1
    assert checked > 5
    shut = DriverSpec(series=FLAG, response=Closure(level=(0.0, 0.0)))
    closed = _plain(driver_pool=[WHITE, shut], **kw)
    seen = 0
    # A series with negative values rests at its lowest calibration value
    for group in closed.sample_onto([x - 10 * level] * 16, seed=0, components=True):
        rules = [t for t in group.recipe["terms"] if t["kind"] == "switch"]
        if len(rules) != 1:
            continue
        (rule,) = rules
        off = group.values[rule["driver_channel"]] > 0
        y = group.values[group.target_index]
        assert rule["reference"] < 0
        np.testing.assert_allclose(y[off], rule["reference"])
        total = group.components["base"] + group.components["effect"]
        np.testing.assert_allclose(y[~off], total[~off])
        seen += off.any()
    assert seen > 0


def test_given_target_forecasts_are_in_target_units() -> None:
    prior = _plain(400, (40, 40), target_forecast=ForecastSpec(error=(0.05, 0.05)))
    x = 1e6 * (10 + np.random.default_rng(0).normal(size=400))
    for group in prior.sample_onto([x] * 6, seed=0):
        f, y = _xy(group)
        assert np.abs(f.mean() / y.mean() - 1) < 0.1
        assert np.corrcoef(f, y)[0, 1] > 0.9


def test_given_series_rejects_what_it_cannot_use() -> None:
    for constant in (np.full(50, 3.0), np.zeros(50), np.r_[np.nan, np.full(9, 1.0)]):
        with pytest.raises(ValueError, match="series 1 needs two different values"):
            _plain().sample_onto([np.arange(50.0), constant], seed=0)
    with pytest.raises(ValueError, match="before the forecast origin"):
        # Only the horizon varies
        _plain(100, (10, 10)).sample_onto([np.r_[np.ones(40), np.arange(10.0)]], 0)
    with pytest.raises(ValueError, match="finite"):
        _plain().sample_onto([np.full(50, np.nan)], seed=0)
    with pytest.raises(ValueError, match="at least 11"):
        _plain(100, (10, 10)).sample_onto([np.arange(10.0)], seed=0)
    with pytest.raises(ValueError, match="RegressionSpec"):
        GroupPrior(mechanism=CoupledSpec()).sample_onto([np.arange(50.0)], seed=0)


# -- validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"p_lead": 0.5},
        {"p_oscillation": 0.5, "p_adstock": 0.0},
        {"rebound": (0.5, 1.5)},
        {"oscillation_period": (1.0, 5.0)},
        {"edge_kinds": []},
        {"forecast": {"error": (0.0, 1.0)}},
        {"p_issued": 0.5},
        {"driver_pool": []},
        {"p_closure": 0.1},
        {"modulator_pool": []},
    ],
)
def test_regression_option_validation(bad) -> None:
    with pytest.raises(ValidationError):
        _regression(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"response": Capacity()},
        {"response": Closure(), "sign": -1},
        {"response": Closure(), "scale": "unit"},
        {"sign": 0},
        {"weight": 0.0},
        {"p_known_future": 1.5},
    ],
)
def test_driver_validation(bad) -> None:
    with pytest.raises(ValidationError):
        DriverSpec(series=WHITE, **bad)


@pytest.mark.parametrize(
    ("rule", "bad"),
    [
        (Closure, {"level": (0.4, 0.2)}),
        (Closure, {"level": (0.0, 1.5)}),
        (Capacity, {"ratio": (0.0, 1.0)}),
        (Capacity, {"ratio": (2.0, 1.0)}),
        (Capacity, {"backlog": (0.5, 1.5)}),
        (Capacity, {"p_backlog": 2.0}),
    ],
)
def test_rule_validation(rule, bad) -> None:
    with pytest.raises(ValidationError):
        rule(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "linear", "lead": 2, "lag": 1},
        {"kind": "product", "partner": 1, "lead": 1},
        {"kind": "linear", "period": 8.0},
        {"kind": "switch", "coef": 1.5},
        {"kind": "capacity", "coef": -1.0},
        {"kind": "switch", "coef": 0.5, "adstock": 0.5},
        {"kind": "switch", "coef": 0.5, "backlog": 0.5},
        {"kind": "capacity", "backlog": 1.5},
    ],
)
def test_term_validation(bad) -> None:
    with pytest.raises(ValidationError):
        Term(**{"driver": 0, "coef": 1.0, **bad})


def test_prior_validation() -> None:
    with pytest.raises(ValidationError, match="horizon"):
        GroupPrior(length=(50, 100), horizon=(10, 50))
    with pytest.raises(ValidationError, match="lead"):
        GroupPrior(mechanism=_regression(p_lead=0.1, max_lead=100), burn_in=110)
