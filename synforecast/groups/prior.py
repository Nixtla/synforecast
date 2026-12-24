from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from operator import index
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from synforecast.groups.base import (
    _DRAW_ERRORS,
    RECIPE_VERSION,
    _Spec,
    _Stream,
)
from synforecast.groups.containers import Group, GroupBatch, ObservationSpec
from synforecast.groups.coupled import CoupledSpec
from synforecast.groups.fixed import FixedRegressionSpec
from synforecast.groups.given import _given_base, _GivenBase, _rescale_truth
from synforecast.groups.mechanism import Plan
from synforecast.groups.overlays import (
    GroupOverlaySpec,
    overlay_emitted,
)
from synforecast.groups.regression import (
    RegressionSpec,
)
from synforecast.groups.sampling import draw_groups, draw_plans
from synforecast.groups.series import (
    GeneratorSpec,
    _resolve,
    _Source,
)
from synforecast.groups.simulation import SimulationSpec
from synforecast.groups.varx import VARXSpec
from synforecast.support import Support, SupportName

Mechanism = (
    RegressionSpec | FixedRegressionSpec | CoupledSpec | VARXSpec | SimulationSpec
)


class GroupPrior(_Spec):
    """Sample groups of aligned target and covariate channels.

    Every group is generated over ``burn_in + length`` steps. The first
    ``burn_in`` steps are a calibration and warm-up window: lags, distributed
    lags and AR filters read it, the standardization of drivers and the
    strength of the effect are fixed on it, and it is then discarded. No
    statistic of the emitted window feeds back into the composition, so the
    covariate effect at time ``t`` uses no later value, except for terms with
    a ``lead``, which read their covariate that many steps ahead. Latent
    series come from the wrapped generators as whole paths, and a series that
    follows another (:class:`Link`) is scaled on the steps before the forecast
    origin.

    Effect strength (``RegressionSpec``): under additive composition the
    centered effect is scaled so that its variance on the calibration window
    is ``share / (1 - share)`` times the base variance there; under
    multiplicative composition (non-negative targets only) its log-space std
    on the calibration window is set directly. Both apply before target AR
    feedback. If the effect or the base is constant on the calibration window,
    the degenerate std is replaced by 1 and the recipe's ``calibration`` is
    ``'nominal_effect'`` or ``'nominal_base'``. The recipe's ``realized`` is
    the emitted-window variance share (additive) or log-space std
    (multiplicative).

    Channels are shuffled after construction, so channel position carries no
    information. A group is redrawn with a new attempt seed (up to
    ``max_redraws``) when a latent series (including the burn-in) or the
    emitted target is not finite or exceeds 1e8 in magnitude, or when a draw
    raises; a failing multiplicative composition (a non-finite or too large
    target, or an applied log multiplier beyond ln(1e8) in magnitude on the
    emitted window, which would collapse the target toward zero by more than
    eight orders of magnitude) first falls back to additive, which the recipe
    records. Persistent failure raises with every
    attempt's reason. Generator noise fallbacks (KernelSynth) are recorded in
    the recipe's ``generator_fallbacks`` (indices into ``channels``), or
    redrawn with
    ``on_generator_fallback='redraw'``.

    Recipes share one layout: a header (``version``, ``prior`` fingerprint,
    ``seed``, ``group_id``, ``attempt``, ``mechanism``, ``failures``,
    ``generator_fallbacks``) and ``channels``, one entry per latent channel
    with its emitted ``channel`` index and ``role`` (regression targets come
    first). Regression ``terms`` reference drivers by their index in
    ``channels`` and by emitted channel (``driver_channel``). Covariates of
    :class:`LinkedDrivers` have a ``link``: what they follow and how. Series
    that they follow without a channel are in ``hidden``, and a term that reads
    one names it in its ``source`` and has no driver. Sampling with
    ``recipes=False`` keeps only the header fields :meth:`replay` needs.

    Sizes (lengths, burn-in, channel counts, VAR orders) are not capped; a
    prior built from untrusted configuration should bound them first.

    Seeding: group ``i`` of ``sample(n, seed, start_group)`` depends only on
    ``(seed, start_group + i)`` and the prior's configuration, never on ``n``,
    batching or ``n_jobs``, so groups can be sharded across workers and
    replayed individually with :meth:`replay`.

    Args:
        mechanism (RegressionSpec | FixedRegressionSpec | CoupledSpec | VARXSpec
            | SimulationSpec): How the channels are generated and related
            (default: ``RegressionSpec()``).
        length (tuple[int, int]): Inclusive range of emitted lengths
            (default: (256, 1024)).
        freq (str | int): Pandas offset alias or positive integer time step
            (default: 'h').
        start_datetime (str): First timestamp (default: '2000-01-01').
        burn_in (int): Calibration and warm-up steps; must exceed the
            mechanism's largest lag and be at least 16 (default: 128).
        max_redraws (int): Redraws allowed per group (default: 5).
        on_generator_fallback (str): 'record' or 'redraw' groups whose
            generator returned its noise fallback (default: 'record').
        overlays (GroupOverlaySpec | None): Shared events and local overlays
            on the channels (default: None, which draws exactly as a prior
            without the field: same values, recipes and fingerprint).
        horizon (tuple[int, int] | None): Inclusive range of forecast
            horizons. Every group then has an ``origin``, ``horizon`` steps
            before its end, that issued forecasts and future cuts refer to
            (default: None, no origin).

    Example:
        >>> prior = GroupPrior(length=(128, 128), freq="D")
        >>> batch = prior.sample(n_groups=4, seed=0)
        >>> arrays = batch.to_padded()
        >>> arrays["values"].shape[0]
        4
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mechanism: Mechanism = Field(default_factory=RegressionSpec, discriminator="kind")
    length: tuple[int, int] = (256, 1024)
    freq: str | int = "h"
    start_datetime: str = "2000-01-01"
    burn_in: int = Field(default=128, ge=16)
    max_redraws: int = Field(default=5, ge=0)
    on_generator_fallback: Literal["record", "redraw"] = "record"
    overlays: GroupOverlaySpec | None = None
    horizon: tuple[int, int] | None = None

    _optional: ClassVar[frozenset[str]] = frozenset({"overlays", "horizon"})

    _sources: dict[str, _Source] = PrivateAttr(default_factory=dict)
    _fingerprint: str = PrivateAttr(default="")
    _timestamps_cache: np.ndarray | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check(self) -> GroupPrior:
        lo, hi = self.length
        if not 2 <= lo <= hi:
            raise ValueError("length must satisfy 2 <= low <= high")
        if self.burn_in <= self.mechanism.largest_lag:
            raise ValueError(
                f"burn_in must exceed the largest lag ({self.mechanism.largest_lag})"
            )
        if self.burn_in - self._tail < 16:
            raise ValueError(
                f"burn_in must be at least 16 more than the largest lead ({self._tail})"
            )
        if (
            self.overlays is not None
            and self.overlays.apply_to == "drivers"
            and not self.mechanism._draws_series
        ):
            raise ValueError(
                "apply_to='drivers' needs drawn latent series (regression, fixed "
                "or coupled); VARX regressors are internal shocks and a "
                "simulation draws its own system"
            )
        if self.horizon is not None and not (
            1 <= self.horizon[0] <= self.horizon[1] < lo
        ):
            raise ValueError(
                "horizon must satisfy 1 <= low <= high < the shortest length"
            )
        self.mechanism._check_prior(self)
        return self

    @field_validator("freq")
    @classmethod
    def _check_freq(cls, freq: str | int) -> str | int:
        if isinstance(freq, int):
            if freq < 1:
                raise ValueError("an integer freq must be a positive step")
            return freq
        try:
            pd.tseries.frequencies.to_offset(freq)
        except ValueError as exc:
            raise ValueError(f"invalid freq {freq!r}") from exc
        return freq

    @field_validator("start_datetime")
    @classmethod
    def _check_start(cls, start: str) -> str:
        try:
            pd.Timestamp(start)
        except ValueError as exc:
            raise ValueError(f"invalid start_datetime {start!r}") from exc
        return start

    def model_post_init(self, __context: Any) -> None:
        from synforecast import __version__

        sources = {}
        for spec in self.mechanism.generator_specs():
            if spec._key not in sources:
                sources[spec._key] = _resolve(spec, self.freq)
        self._sources = sources
        dump = self.model_dump(mode="json")
        payload = json.dumps(
            {"prior": dump, "synforecast": __version__}, sort_keys=True
        )
        self._fingerprint = hashlib.sha256(payload.encode()).hexdigest()[:32]

    @property
    def _tail(self) -> int:
        """Steps drawn past the emitted window so that leads can read ahead."""
        return self.mechanism.largest_lead

    @property
    def fingerprint(self) -> str:
        """Hash of the configuration and SynForecast version, in every recipe."""
        return self._fingerprint

    def _timestamps(self, length: int) -> np.ndarray:
        cache = self._timestamps_cache
        if cache is None or cache.shape[0] < length:
            # Given series may be longer than the prior's own lengths
            periods = max(self.length[1], length)
            if isinstance(self.freq, int):
                cache = np.arange(periods, dtype=np.int64) * self.freq
            else:
                cache = pd.date_range(
                    pd.Timestamp(self.start_datetime), periods=periods, freq=self.freq
                ).values
            self._timestamps_cache = cache
        return cache[:length]

    @property
    def _time_dtype(self) -> str:
        return "int64" if isinstance(self.freq, int) else "datetime64[ns]"

    # -- public API -----------------------------------------------------------

    def sample(
        self,
        n_groups: int,
        seed: int,
        start_group: int = 0,
        *,
        n_jobs: int = 1,
        recipes: bool = True,
        components: bool = False,
    ) -> GroupBatch:
        """Sample ``n_groups`` groups with IDs ``start_group, start_group + 1, ...``.

        Args:
            n_groups (int): Number of groups.
            seed (int): Base seed.
            start_group (int): First group ID (default: 0).
            n_jobs (int): Native worker threads; 1 is single-threaded, as
                data-loader and distributed workers need, and -1 uses all
                cores. Results do not depend on it (default: 1).
            recipes (bool): Build full recipes. With False, recipes hold only
                what :meth:`replay` needs, which is faster (default: True).
            components (bool): Attach the target's base and applied effect to
                regression groups. The target is their additive or
                multiplicative composition, before any rule or count, brought
                to its support (default: False).
        """
        if n_groups < 0:
            raise ValueError("n_groups must be >= 0")
        ids = list(range(start_group, start_group + n_groups))
        groups = self._sample_ids(seed, ids, n_jobs, recipes, components)
        return GroupBatch(tuple(groups), self._time_dtype)

    def sample_onto(
        self,
        series: Sequence[np.ndarray],
        seed: int,
        start_group: int = 0,
        *,
        support: Support | SupportName | None = None,
        n_jobs: int = 1,
        recipes: bool = True,
        components: bool = False,
    ) -> GroupBatch:
        """Sample one group per given series, with the series as the target's
        base: known covariate effects on real dynamics.

        Only for :class:`RegressionSpec`. Group ``i`` keeps the length of
        ``series[i]`` (the prior's ``length`` and ``target_pool`` are unused),
        and depends only on ``(seed, start_group + i)`` and that series. The
        effect is sized on the first ``burn_in`` observed values of the series
        before the forecast origin, repeated if there are fewer, and leaving
        out a constant start (a product that is not sold yet). A series
        without two different values there is rejected.

        ``support`` states the values the series can take (see
        :class:`GeneratorSpec`), which their targets then keep. By default it
        is read off the values of each series before the last ``horizon``
        steps (at most): non-negative if none is below zero, and whole numbers
        if all are. A later value outside it ends its hold on the target from
        that step on. The target gets no AR feedback and no
        count noise, which would change the series' own dynamics. Missing
        values are interpolated for the composition and are missing in the
        target.

        Timestamps are the prior's, not those of the series. The recipes
        record ``base = 'given'``, and :meth:`replay` rejects them because
        they do not hold the series.
        """
        if not isinstance(self.mechanism, RegressionSpec):
            raise ValueError("sample_onto needs a RegressionSpec mechanism")
        ids = list(range(start_group, start_group + len(series)))
        support = (
            None if support is None else Support.model_validate(Support.named(support))
        )
        bases = {}
        for i, values in enumerate(series):
            base = _given_base(values, self.horizon, self.burn_in, support)
            if isinstance(base, str):
                raise ValueError(f"series {i} needs {base}")
            bases[start_group + i] = base
        groups = []
        for group, base in zip(
            self._sample_ids(seed, ids, n_jobs, True, components, bases),
            bases.values(),
            strict=True,
        ):
            unit = base.unit
            values = np.array(group.values)
            for entry in group.recipe["channels"]:
                if entry["kind"] in ("target", "target_forecast"):
                    values[entry["channel"]] *= unit
            values[group.target_index, ~base.observed] = np.nan
            parts = group.components
            additive = group.recipe["composition"] == "additive"
            if parts is not None:
                parts = {
                    "base": parts["base"] * unit,
                    "effect": parts["effect"] * (unit if additive else 1.0),
                }
            recipe = {**group.recipe, "base": "given"}
            _rescale_truth(recipe, unit, additive)
            if not recipes:
                recipe = {
                    k: recipe[k]
                    for k in (
                        "version",
                        "prior",
                        "seed",
                        "group_id",
                        "attempt",
                        "mechanism",
                        "base",
                    )
                }
            groups.append(
                replace(group, values=values, recipe=recipe, components=parts)
            )
        return GroupBatch(tuple(groups), self._time_dtype)

    def replay(self, recipe: dict, *, components: bool = False) -> Group:
        """Rebuild the group a recipe describes, with its full recipe; the
        prior must match the one that produced it. An ``observation`` record
        (:meth:`Group.observe`) is re-applied."""
        self._check_recipe(recipe)
        group = self._sample_ids(
            recipe["seed"], [recipe["group_id"]], -1, True, components
        )[0]
        if group.recipe["attempt"] != recipe["attempt"]:
            raise ValueError(
                "replay reached a different attempt than the recipe; the "
                "generators changed since the recipe was produced"
            )
        observed = recipe.get("observation")
        if observed is not None:
            spec = ObservationSpec.model_validate(observed["spec"])
            group = group.observe(spec, observed["seed"])
        return group

    def _check_recipe(self, recipe: dict) -> None:
        """Whether the group of a recipe can be drawn again from it."""
        if "control" in recipe:
            raise ValueError(
                "control groups cannot be replayed; replay recipe['source'] and "
                "the donor group instead"
            )
        if recipe.get("base") == "given":
            raise ValueError(
                "groups sampled onto given series cannot be replayed from their "
                "recipe; call sample_onto with the same series, seed and group ID"
            )
        if recipe.get("version") != RECIPE_VERSION:
            raise ValueError("recipe version does not match this SynForecast")
        if recipe.get("prior") != self.fingerprint:
            raise ValueError("recipe was produced by a different prior configuration")

    def draw_channel(self, spec: GeneratorSpec, length: int, seed: int) -> np.ndarray:
        """Draw one latent series exactly as sampling does.

        Recipes record every channel's spec and seed; with ``length`` equal to
        the recipe's ``burn_in + length`` this reproduces the channel's latent
        path, burn-in included. For a covariate of :class:`LinkedDrivers` that
        is the path before it follows its causes; :meth:`draw_covariates` has
        the final one.
        """
        # Sampling draws the steps that leads read too
        plan = Plan(
            group_id=-1,
            attempt=0,
            length=length,
            total=length + self._tail,
            requests=[(spec, int(seed))],
        )
        (draft,) = draw_plans(self, [plan], 1)
        if draft.error is not None:
            raise ValueError(draft.error)
        return draft.series[0][:length]

    def draw_covariates(
        self, recipe: dict
    ) -> tuple[dict[int, np.ndarray], list[np.ndarray]]:
        """Draw the covariates of a :class:`RegressionSpec` group again from its
        recipe, burn-in included, before forecast errors and overlays on the
        emitted channels.

        Returns the path of every covariate by its channel, and those of the
        series under ``hidden`` in the recipe: what linked covariates follow
        without a channel of its own.
        """
        self._check_recipe(recipe)
        mech = self.mechanism
        if not isinstance(mech, RegressionSpec):
            raise ValueError("only groups of a RegressionSpec have drawn covariates")
        key = [recipe["seed"], recipe["group_id"], recipe["attempt"]]
        plan = mech._plan(self, key)
        (draft,) = draw_groups(self, recipe["seed"], [plan], 1)
        if draft.error is not None:
            raise ValueError(draft.error)
        series = draft.series
        stop = self.burn_in + plan.length
        emitted, hidden = plan.linked_requests()
        return (
            {c: series[request][:stop] for request, c in emitted.items() if request},
            [series[request][:stop] for request in hidden],
        )

    def _source(self, spec: GeneratorSpec) -> _Source:
        source = self._sources.get(spec._key)
        if source is None:
            source = self._sources[spec._key] = _resolve(spec, self.freq)
        return source

    # -- batched sampling -------------------------------------------------------

    def _sample_ids(
        self,
        seed: int,
        ids: list[int],
        n_jobs: int,
        recipes: bool,
        components: bool,
        bases: dict[int, _GivenBase] | None = None,
    ) -> list[Group]:
        seed = index(seed)
        if seed < 0 or (ids and ids[0] < 0):
            raise ValueError("seed and start_group must be >= 0")
        workers = 0 if n_jobs == -1 else max(int(n_jobs), 1)
        pending = dict.fromkeys(ids, 0)
        failures: dict[int, list[str]] = {gid: [] for gid in ids}
        done: dict[int, Group] = {}
        mech = self.mechanism
        while pending:
            plans: list[Plan] = []
            retry: dict[int, int] = {}
            fail = self._failure_recorder(failures, retry)

            for gid, attempt in pending.items():
                try:
                    base = None if bases is None else bases[gid]
                    plans.append(mech._plan(self, [seed, gid, attempt], base))
                except _DRAW_ERRORS as exc:
                    fail(gid, attempt, f"plan: {exc}")

            for draft in draw_groups(self, seed, plans, workers):
                plan = draft.plan
                gid, attempt = plan.group_id, plan.attempt
                if draft.error is not None:
                    fail(gid, attempt, draft.error)
                    continue
                if any(draft.fallbacks) and self.on_generator_fallback == "redraw":
                    fail(gid, attempt, "generator noise fallback")
                    continue
                try:
                    result = mech._finish(
                        self, plan, draft.series, draft.composed, recipes, components
                    )
                except _DRAW_ERRORS as exc:
                    result = f"finish: {exc}"
                if isinstance(result, str):
                    fail(gid, attempt, result)
                    continue
                channels, roles, recipe, parts = result
                overlay_record = None
                if self.overlays is not None:
                    try:
                        overlaid = overlay_emitted(self, seed, plan, channels, roles)
                    except _DRAW_ERRORS as exc:
                        overlaid = f"overlays: {exc}"
                    if isinstance(overlaid, str):
                        fail(gid, attempt, overlaid)
                        continue
                    channels, overlay_record = overlaid
                self._keep_supports(plan, channels)
                plan.blank(channels)
                header = {
                    "version": RECIPE_VERSION,
                    "prior": self.fingerprint,
                    "seed": int(seed),
                    "group_id": int(gid),
                    "attempt": int(attempt),
                    "mechanism": mech.kind,
                }
                if recipes:
                    header["failures"] = list(failures[gid])
                    # Hidden series (modulators) have no channel
                    channel_of = dict(enumerate(plan.request_channels))
                    header["generator_fallbacks"] = [
                        channel_of[i]
                        for i, f in enumerate(draft.fallbacks)
                        if f and i in channel_of
                    ]
                    if plan.origin is not None:
                        header["origin"] = plan.origin
                    header.update(recipe)
                    if overlay_record is not None:
                        header["overlays"] = overlay_record
                done[gid] = Group(
                    group_id=gid,
                    timestamps=self._timestamps(channels.shape[1]),
                    values=channels,
                    roles=roles,
                    recipe=header,
                    components=parts,
                    origin=plan.origin,
                )
            pending = retry
        return [done[gid] for gid in ids]

    def _failure_recorder(
        self, failures: dict[int, list[str]], retry: dict[int, int]
    ) -> Any:
        """Record a failed attempt and schedule the next, or raise."""

        def fail(gid: int, attempt: int, reason: str) -> None:
            failures[gid].append(reason)
            if attempt + 1 > self.max_redraws:
                raise RuntimeError(
                    f"group {gid} failed after {attempt + 1} attempts: {failures[gid]}"
                )
            retry[gid] = attempt + 1

        return fail

    def _keep_supports(self, plan: Plan, channels: np.ndarray) -> None:
        """Bring every value of the emitted ``channels`` to its channel's
        support, in place. A given series that leaves the support its history
        shows is free from there on."""
        mech = self.mechanism
        # Drawn covariates are in their support; only overlays move them
        made = mech._made(plan) if self.overlays is None else None
        bounded = plan.bounded_steps - self.burn_in
        supports = mech._supports(plan)
        of_target = plan.of_target
        for row, i in zip(channels, plan.order, strict=True):
            if made is None or i in made:
                known = slice(bounded if i in of_target else None)
                row[known] = supports[i].project(row[known])

    def _emit(
        self, latent: np.ndarray, roles: list[str], order: np.ndarray, length: int
    ) -> tuple[np.ndarray, tuple[str, ...], list[int]]:
        """Cut to the emitted window and put the channels in the planned order.

        Returns the emitted channels, their roles and, for every latent
        channel, its emitted position.
        """
        channels = latent[order, self.burn_in : self.burn_in + length]
        position = np.empty(len(order), dtype=np.int64)
        position[order] = np.arange(len(order))
        return channels, tuple(roles[i] for i in order), position.tolist()

    def _frame(
        self,
        key: list[int],
        rng: _Stream | np.random.Generator,
        length: int | None = None,
    ) -> dict[str, Any]:
        """The fields every plan has: identity, emitted length (drawn unless
        given), drawn length and origin."""
        if length is None:
            length = int(rng.integers(self.length[0], self.length[1] + 1))
        origin = None
        if self.horizon is not None:
            origin = length - int(rng.integers(self.horizon[0], self.horizon[1] + 1))
        return {
            "group_id": key[1],
            "attempt": key[2],
            "length": length,
            "total": self.burn_in + length + self._tail,
            "origin": origin,
        }
