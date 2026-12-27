"""Priors and digests for the fixture of default draws (tests/fixtures/group_draws.json).

New options must leave these draws in place: a recipe replays in every release
with the same ``RECIPE_VERSION``. When a draw changes on purpose, bump the version
and regenerate the fixture:
``python -c "import tests._group_reference as r; r.write()"``.
The fixture holds the version it was made with, and :func:`write` refuses other
draws under the same one. As long as no release has the version, its draws may
still change: ``r.write(unreleased=True)``.

Float bits of coupled draws differ across CPUs (BLAS kernels and NumPy's
AVX-512 ``exp``/``log``), so a digest hashes only what floats cannot move
(shapes, roles, recipe structure, ints and strings, the fingerprint) and
summarizes values and recipe floats for comparison with :func:`same`.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from synforecast import (
    CoupledSpec,
    FixedRegressionSpec,
    ForecastSpec,
    GeneratorSpec,
    GroupOverlaySpec,
    GroupPrior,
    LateStart,
    RegressionSpec,
    Response,
    VARXSpec,
    constraint_driver_pool,
    default_driver_pool,
    energy_prior,
    event_driver_pool,
    linked_driver_pool,
    probe_suite,
    retail_prior,
)
from synforecast import generators as gen
from synforecast.generators import PoissonProcessGenerator
from synforecast.groups.base import RECIPE_VERSION

FIXTURE = Path(__file__).parent / "fixtures" / "group_draws.json"
RTOL = 1e-9


def reference_priors() -> dict[str, GroupPrior]:
    """Every mechanism, several lengths, frequencies and composition modes."""
    probes = probe_suite(context=64, horizon=32)
    priors = {
        "regression": GroupPrior(
            mechanism=RegressionSpec(), length=(32, 300), freq="h"
        ),
        "regression/positive": GroupPrior(
            mechanism=RegressionSpec(p_multiplicative=1.0, p_interaction=1.0),
            length=(200, 200),
            freq="D",
        ),
        "coupled/one": GroupPrior(
            mechanism=CoupledSpec(targets="one", n_channels=(2, 6)),
            length=(64, 512),
            freq="h",
        ),
        "coupled/all": GroupPrior(
            mechanism=CoupledSpec(), length=(128, 128), freq="MS"
        ),
        "varx": GroupPrior(
            mechanism=VARXSpec(n_targets=(2, 3), n_future=1, n_past=1, n_shared=1),
            length=(100, 400),
        ),
        "varx/int": GroupPrior(mechanism=VARXSpec(), length=(64, 64), freq=1),
    }
    linked = RegressionSpec(driver_pool=linked_driver_pool(), n_covariates=(3, 6))
    priors["linked"] = GroupPrior(mechanism=linked, length=(64, 200), horizon=(8, 24))
    priors["constraints"] = GroupPrior(
        mechanism=RegressionSpec(
            target_pool=[
                GeneratorSpec(generator=PoissonProcessGenerator, support="count")
            ],
            driver_pool=constraint_driver_pool(),
        ),
        length=(100, 100),
    )
    priors["retail"] = retail_prior()
    late = LateStart(p=1.0)
    priors["retail/late"] = retail_prior(late_start=late)
    priors["linked/late"] = GroupPrior(
        mechanism=linked.model_copy(update={"late_start": late}),
        length=(64, 200),
        horizon=(8, 24),
    )
    for target in ("load", "solar", "wind", "price"):
        priors[f"energy/{target}"] = energy_prior(targets=[target])
    everything = RegressionSpec(
        response=Response(
            p_lead=0.3,
            max_lead=12,
            p_oscillation=0.5,
            p_rebound=0.3,
            p_modulation=0.3,
        ),
        driver_pool=[
            *linked_driver_pool(),
            *default_driver_pool(),
            *event_driver_pool(),
            *constraint_driver_pool(weight=3.0),
        ],
        n_covariates=(3, 6),
        forecast=ForecastSpec(p=0.5),
        target_forecast=ForecastSpec(p=0.3),
        p_count=0.3,
    )
    grouped = {"length": (100, 200), "horizon": (8, 24)}
    priors["events"] = GroupPrior(
        mechanism=RegressionSpec(driver_pool=event_driver_pool()), length=(64, 200)
    )
    priors["everything"] = GroupPrior(mechanism=everything, **grouped)
    priors["coupled/followers"] = GroupPrior(
        mechanism=CoupledSpec(targets="followers", forecast=ForecastSpec()), **grouped
    )
    for where in ("emitted", "drivers"):
        priors[f"overlays/{where}"] = GroupPrior(
            overlays=GroupOverlaySpec(shared_rate=1.0, apply_to=where),
            length=(100, 200),
        )
    for name in ("sum/phi0.3/past/d2/smooth", "nonlinear/phi0.0/future/d0/iid"):
        priors[f"probe/{name}"] = probes[name]
    assert all(
        isinstance(p.mechanism, FixedRegressionSpec)
        for k, p in priors.items()
        if k.startswith("probe")
    )
    return priors


def _split(obj: Any, floats: list[float]) -> Any:
    """``obj`` with every float replaced by a marker, appended to ``floats``
    in key-sorted traversal order."""
    if isinstance(obj, float):
        floats.append(obj)
        return "<float>"
    if isinstance(obj, dict):
        return {k: _split(obj[k], floats) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_split(v, floats) for v in obj]
    return obj


def summarize(values: np.ndarray) -> dict:
    """NaN count (exact), and sums, a position-weighted sum and probe values
    (compared with tolerance)."""
    x = np.asarray(values, dtype=np.float64).ravel()
    nan = np.isnan(x)
    y = np.where(nan, 0.0, x)
    weights = 1.0 + np.arange(y.size) % 97 / 97.0
    probes = (
        [float(y[i]) for i in np.linspace(0, y.size - 1, 5).astype(int)]
        if y.size
        else []
    )
    return {
        "n": int(x.size),
        "nan": int(nan.sum()),
        "stats": [
            float(y.sum()),
            float(np.abs(y).sum()),
            float((y * y).sum()),
            float((y * weights).sum()),
            *probes,
        ],
    }


def summarize_arrays(arrays) -> dict:
    """:func:`summarize` over arrays, with their shapes kept exactly."""
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
    out = summarize(np.concatenate([a.ravel() for a in arrays]))
    out["shapes"] = [list(a.shape) for a in arrays]
    return out


def digest(prior: GroupPrior) -> dict:
    """Digest of 8 groups' values, roles and recipes, and the prior fingerprint."""
    batch = prior.sample(8, seed=5, start_group=3, n_jobs=2)
    floats: list[float] = []
    skeleton = _split([g.recipe for g in batch], floats)
    recipes = hashlib.sha256(json.dumps(skeleton, sort_keys=True).encode())
    return {
        "values": summarize_arrays([g.values for g in batch]),
        "roles": [list(g.roles) for g in batch],
        "recipes": recipes.hexdigest(),
        "recipe_floats": summarize(np.array(floats)),
        "fingerprint": prior.fingerprint,
    }


def generator_digests() -> dict[str, dict]:
    """A short series of every native generator, which recipes replay too. Left
    out is the chaotic system, which amplifies the rounding of a platform."""
    prior = GroupPrior()
    out = {}
    for name in sorted(gen.__all__):
        generator = getattr(gen, name)
        if generator is gen.ChaoticSystemGenerator:
            continue
        spec = GeneratorSpec(generator=generator)
        if prior._source(spec).mode != "python":
            out[f"generator/{name}"] = summarize(prior.draw_channel(spec, 48, 7))
    return out


def digests() -> dict[str, dict]:
    """What the fixture pins, by name."""
    groups = {name: digest(prior) for name, prior in reference_priors().items()}
    return groups | generator_digests()


def same(got: Any, ref: Any, rtol: float = RTOL) -> bool:
    """Whether two digests agree: each ``stats`` entry within ``rtol`` (with an
    absolute floor of ``rtol * 1e-3`` times the list's largest magnitude, for
    sums that cancel to near zero), everything else exactly."""
    if isinstance(ref, dict):
        if not isinstance(got, dict) or got.keys() != ref.keys():
            return False
        for k in ref:
            if k == "stats":
                a, b = np.asarray(got[k]), np.asarray(ref[k])
                scale = max(float(np.abs(b).max(initial=0.0)), 1e-300)
                if a.shape != b.shape or not np.allclose(
                    a, b, rtol=rtol, atol=rtol * 1e-3 * scale
                ):
                    return False
            elif not same(got[k], ref[k], rtol):
                return False
        return True
    return got == ref


def write(path: str | Path = FIXTURE, unreleased: bool = False) -> None:
    """Regenerate the fixture. Other draws need another ``RECIPE_VERSION``, unless
    no release has the current one yet (``unreleased``)."""
    path, drawn = Path(path), digests()
    if path.exists() and not unreleased:
        old = json.loads(path.read_text())
        pinned = old["digests"]
        changed = [k for k in pinned if not same(drawn.get(k), pinned[k])]
        if changed and old["recipe_version"] == RECIPE_VERSION:
            raise ValueError(
                f"the draws of {changed} are not those of recipe version "
                f"{RECIPE_VERSION}: bump RECIPE_VERSION, or pass unreleased=True if "
                "no release has this version"
            )
    out = {"recipe_version": RECIPE_VERSION, "digests": drawn}
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
