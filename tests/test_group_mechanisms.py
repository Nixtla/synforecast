"""Tests for the covariate mechanisms of ``synforecast.groups``: response
shapes, rules, issued forecasts, forecast origins, followers, energy groups
and composition onto given series."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from synforecast import (
    CoupledSpec,
    EnergySpec,
    FixedRegressionSpec,
    GeneratorSpec,
    GroupOverlaySpec,
    GroupPrior,
    ObservationSpec,
    RegressionSpec,
    Term,
    default_driver_pool,
    event_driver_pool,
    groups,
    retail_regression,
)
from synforecast.generators import (
    EventGenerator,
    PoissonProcessGenerator,
    SARIMAGenerator,
    StepGenerator,
)

WHITE = GeneratorSpec(
    generator=SARIMAGenerator,
    params={"p": 0, "d": 0, "q": 0, "P": 0, "D": 0, "Q": 0, "noise_std": 1.0},
)
COUNTS = GeneratorSpec(
    generator=PoissonProcessGenerator, params={"lambda_rate": 20.0}, positive=True
)
FLAG = GeneratorSpec(
    generator=EventGenerator,
    params={"active_share": (0.1, 0.1), "duration": (5.0, 5.0)},
    positive=True,
    scale="unit",
)
LEVELS = GeneratorSpec(
    generator=StepGenerator,
    params={"levels": "lognormal", "level_std": 0.3, "hold": (20.0, 20.0)},
    positive=True,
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
    "p_closure": 0.3,
    "p_capacity": 0.3,
    "p_target_forecast": 0.3,
    "p_issued": 0.4,
    "p_count": 0.3,
}


def _plain(length=400, horizon=None, **overrides) -> GroupPrior:
    return GroupPrior(
        mechanism=RegressionSpec(**{**PLAIN, **overrides}),
        length=(length, length),
        horizon=horizon,
    )


def _fixed(terms, drivers=(WHITE,), length=200, **kw) -> GroupPrior:
    mechanism = FixedRegressionSpec(drivers=drivers, terms=terms, **kw)
    return GroupPrior(mechanism=mechanism, length=(length, length), burn_in=64)


def _xy(group):
    return (
        group.values[group.covariate_indices[0]],
        group.values[group.target_index],
    )


PRIORS = {
    "everything": GroupPrior(
        mechanism=RegressionSpec(
            driver_pool=[*default_driver_pool(), *event_driver_pool()], **EVERYTHING
        ),
        length=(100, 300),
        horizon=(8, 48),
    ),
    "retail": GroupPrior(
        mechanism=retail_regression(), length=(120, 200), freq="D", horizon=(7, 28)
    ),
    "followers": GroupPrior(
        mechanism=CoupledSpec(targets="followers"), length=(100, 200), horizon=(8, 8)
    ),
    "energy": GroupPrior(
        mechanism=EnergySpec(n_distractors=(0, 2)), length=(100, 200), horizon=(24, 48)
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


def test_unused_options_change_nothing() -> None:
    plain = GroupPrior(length=(64, 128))
    spelled = GroupPrior(
        mechanism=RegressionSpec(p_lead=0.0, p_closure=0.0, rebound=(0.1, 0.5)),
        length=(64, 128),
        horizon=None,
    )
    assert plain.fingerprint == spelled.fingerprint
    used = GroupPrior(mechanism=RegressionSpec(p_closure=0.1), length=(64, 128))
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
    prior = _plain(driver_pool=[FLAG], p_rebound=1.0, rebound=(0.5, 0.5))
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
        s for s in prior.mechanism.modulator_pool if s.describe() == hidden["spec"]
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
        positive=True,
        scale="unit",
    )
    prior = _plain(driver_pool=[rare], effect_share=(0.5, 0.5))
    seen = 0
    for group in prior.sample(40, seed=6, components=True):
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
    prior = _plain(driver_pool=[FLAG], edge_kinds=["quadratic", "threshold"])
    kinds = {t["kind"] for g in prior.sample(20, seed=0) for t in g.recipe["terms"]}
    assert kinds == {"linear"}


def test_sign_fixes_the_direction_of_an_effect() -> None:
    signed = GeneratorSpec(
        generator=EventGenerator, positive=True, scale="unit", sign=-1
    )
    terms = [
        g.recipe["terms"][0]
        for g in _plain(driver_pool=[signed]).sample(30, seed=0, recipes=True)
    ]
    assert all(t["coef"] < 0 for t in terms)


# -- rules -------------------------------------------------------------------------


@pytest.mark.parametrize("target", [WHITE, COUNTS])
def test_closure_shuts_the_target_down(target) -> None:
    prior = _plain(target_pool=[target], p_closure=1.0, closure_pool=[FLAG])
    for group in prior.sample(10, seed=1, components=True):
        flag, y = _xy(group)
        rule = group.recipe["terms"][0]
        assert rule["kind"] == "switch" and group.recipe["calibration"] == "no_effect"
        assert (rule["reference"] == 0.0) == target.positive
        base = group.components["base"]
        rest, keep = rule["reference"], rule["coef"]
        expected = np.where(flag > 0, rest + keep * (base - rest), base)
        np.testing.assert_allclose(y, expected)


def test_capacity_caps_the_target() -> None:
    prior = _plain(target_pool=[COUNTS], p_capacity=1.0, capacity_pool=[LEVELS])
    bound = 0
    for group in prior.sample(10, seed=1, components=True):
        capacity, y = _xy(group)
        limit = group.recipe["terms"][0]["reference"] * capacity
        np.testing.assert_allclose(y, np.minimum(group.components["base"], limit))
        bound += (y >= limit - 1e-9).any()
    assert bound > 5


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


def test_counts_are_integers_with_the_requested_mean() -> None:
    prior = _plain(target_pool=[COUNTS], p_count=1.0, length=4000)
    for group in prior.sample(6, seed=1, components=True):
        y = group.values[group.target_index]
        np.testing.assert_array_equal(y, np.round(y))
        assert y.min() >= 0
        expected = np.clip(
            group.components["base"] + group.components["effect"], 0, None
        )
        shape = group.recipe["count"]["shape"] or np.inf
        variance = expected + expected**2 / shape
        z = (y - expected).sum() / np.sqrt(variance.sum())
        assert abs(z) < 5


# -- origins, issued forecasts and future cuts ----------------------------------------


@pytest.mark.parametrize(
    "mechanism", [RegressionSpec(), CoupledSpec(), EnergySpec()], ids=lambda m: m.kind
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


def test_target_statistics_exclude_steps_a_lead_fills(monkeypatch) -> None:
    prior = _plain(
        target_pool=[COUNTS],
        n_covariates=(2, 2),
        n_informative=(2, 2),
        p_lead=1.0,
        max_lead=6,
        p_count=1.0,
        p_target_forecast=1.0,
    )
    windows = {"_counts": [], "_window_stats": []}
    for name, seen in windows.items():
        original = getattr(groups, name)

        def spy(x, burn_in, *args, original=original, seen=seen):
            seen.append(burn_in)
            return original(x, burn_in, *args)

        monkeypatch.setattr(groups, name, spy)
    batch = prior.sample(10, seed=0)
    leads = [max(t.get("lead", 0) for t in g.recipe["terms"]) for g in batch]
    assert max(leads) > 0
    expected = [prior.burn_in - lead for lead in leads]
    assert windows == {"_counts": expected, "_window_stats": expected}


def test_issued_covariates_are_forecasts_of_the_driver() -> None:
    horizon = (100, 100)
    truth = _plain(1000, horizon).sample(80, seed=3)
    issued = _plain(1000, horizon, p_issued=1.0, forecast_error=(0.3, 0.3)).sample(
        80, seed=3
    )
    errors = []
    for a, b in zip(truth, issued, strict=True):
        config = b.recipe["channels"][1]["issued"]
        (x, y), (f, y_issued) = _xy(a), _xy(b)
        # The target responds to the driver, not to its forecast
        np.testing.assert_array_equal(y, y_issued)
        if config["gain"] == 1.0:
            errors.append((f - x) / np.sqrt(1.0 + config["growth"] * 0.5))
            std = b.recipe["channels"][1]["calibration_std"]
            assert np.std((f - x)[:900]) == pytest.approx(0.3 * std, rel=0.6)
            errors[-1] = (np.std((f - x)[900:]), np.std((f - x)[:900]))
    after, before = np.array(errors).T
    assert (after > before).mean() > 0.7


def test_forecast_errors_after_the_origin_are_fresh() -> None:
    """The archive before the origin says nothing about the run issued at it."""
    prior = _plain(400, (50, 50), p_issued=1.0)
    truth = _plain(400, (50, 50)).sample(300, seed=9)
    pairs = []
    for a, b in zip(truth, prior.sample(300, seed=9), strict=True):
        config = b.recipe["channels"][1]["issued"]
        if config["gain"] == 1.0 and config["phi"] > 0.5:
            e = _xy(b)[0] - _xy(a)[0]
            pairs.append((e[349] / e[:350].std(), e[350] / e[:350].std()))
    r = np.corrcoef(np.array(pairs).T)[0, 1]
    assert abs(r) < 5 / np.sqrt(len(pairs))


def test_target_forecast_tracks_the_target() -> None:
    prior = _plain(
        400,
        (40, 40),
        p_target_forecast=1.0,
        forecast_error=(0.1, 0.1),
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
        mechanism=RegressionSpec(**{**EVERYTHING, "p_null": 1.0}), length=(64, 64)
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
    for group in batch.shuffle_covariates(seed=1):
        assert group.origin is None or 0 < group.origin < group.length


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


# -- energy ------------------------------------------------------------------------


def _energy(target, **kw) -> GroupPrior:
    return GroupPrior(
        mechanism=EnergySpec(targets=(target,), n_distractors=(0, 0), **kw),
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


def test_energy_forecasts_differ_from_measurements_consistently() -> None:
    kw = {"n_covariates": (3, 3), "noise": (0.0, 0.0), "forecast_error": (0.2, 0.2)}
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


def test_energy_follows_the_calendar_and_the_frequency() -> None:
    group = _energy("solar", noise=(0.0, 0.0)).sample(1, seed=0)[0]
    sun = group.values[group.target_index].reshape(-1, 24).mean(0)
    offset = group.recipe["process"]["utc_offset"]
    peak = np.average(np.arange(24), weights=np.roll(sun, offset))
    assert 10 < peak < 14
    for freq in ("30min", "15min"):
        GroupPrior(mechanism=EnergySpec(), freq=freq, length=(96, 96)).sample(3, 0)
    for freq in ("D", "7min", 1):
        with pytest.raises(ValidationError, match="sub-daily"):
            GroupPrior(mechanism=EnergySpec(), freq=freq)
    with pytest.raises(ValidationError, match="apply_to"):
        GroupPrior(
            mechanism=EnergySpec(), overlays=GroupOverlaySpec(apply_to="drivers")
        )


# -- overlays with leads and hidden series --------------------------------------------


@pytest.mark.parametrize("apply_to", ["emitted", "drivers"])
def test_overlays_with_every_option(apply_to) -> None:
    prior = GroupPrior(
        mechanism=RegressionSpec(**EVERYTHING),
        length=(100, 160),
        horizon=(8, 24),
        overlays=GroupOverlaySpec(shared_rate=1.0, apply_to=apply_to),
    )
    for group in prior.sample(15, seed=0):
        again = prior.replay(group.recipe)
        np.testing.assert_array_equal(again.values, group.values)


# -- given series --------------------------------------------------------------------


def _series() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(size=300))
    sales = rng.poisson(20, size=500).astype(float)
    gaps = walk.copy()
    gaps[40:50] = np.nan
    return [walk, sales, gaps, 1e9 + 1e8 * walk]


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
        np.testing.assert_allclose(y[~missing], total[~missing])
        with pytest.raises(ValueError, match="sample_onto"):
            prior.replay(group.recipe)
    alone = prior.sample_onto(series[1:2], seed=1, start_group=1, recipes=False)[0]
    np.testing.assert_array_equal(alone.values, batch[1].values)
    assert "terms" not in alone.recipe


def test_given_null_groups_keep_the_series() -> None:
    prior = _plain(p_null=1.0, p_target_ar=1.0, p_count=1.0)
    for x, group in zip(_series(), prior.sample_onto(_series(), seed=0), strict=True):
        np.testing.assert_allclose(group.values[group.target_index], x)


def test_given_series_rejects_what_it_cannot_use() -> None:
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
        {"rebound": (0.5, 1.5)},
        {"closure_level": (0.4, 0.2)},
        {"oscillation_period": (1.0, 5.0)},
        {"forecast_error": (0.0, 1.0)},
        {"capacity_pool": [WHITE]},
        {"modulator_pool": []},
    ],
)
def test_regression_option_validation(bad) -> None:
    with pytest.raises(ValidationError):
        RegressionSpec(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "linear", "lead": 2, "lag": 1},
        {"kind": "product", "partner": 1, "lead": 1},
        {"kind": "linear", "period": 8.0},
        {"kind": "switch", "coef": 1.5},
        {"kind": "capacity", "coef": -1.0},
        {"kind": "switch", "coef": 0.5, "adstock": 0.5},
    ],
)
def test_term_validation(bad) -> None:
    with pytest.raises(ValidationError):
        Term(**{"driver": 0, "coef": 1.0, **bad})


def test_prior_validation() -> None:
    with pytest.raises(ValidationError, match="horizon"):
        GroupPrior(length=(50, 100), horizon=(10, 50))
    with pytest.raises(ValidationError, match="lead"):
        GroupPrior(mechanism=RegressionSpec(p_lead=0.1, max_lead=100), burn_in=110)
