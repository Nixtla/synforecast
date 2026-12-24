from __future__ import annotations

from bisect import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

from synforecast._numeric import MIN_STD
from synforecast.groups.base import (
    _check_range,
    _log_uniform,
    _maybe,
    _ok,
    _Stream,
)
from synforecast.groups.compose import (
    Composed,
    ComposedPlan,
    _term_records,
)
from synforecast.groups.drivers import (
    _REST_KINDS,
    _SCALE_CODES,
    Capacity,
    Closure,
    DriverSpec,
    LateStart,
    LinkedDrivers,
    Response,
    _Covariate,
    _Driver,
    _wrap,
)
from synforecast.groups.forecasts import (
    _FORECAST_STREAM,
    ForecastSpec,
    _draw_forecast,
    _draw_issue,
    _issue_row,
)
from synforecast.groups.given import _GivenBase, _rescale_truth
from synforecast.groups.links import (
    _HIDDEN_RESPONSE,
    _LINK_STREAM,
    _fill_slots,
    _link_record,
)
from synforecast.groups.mechanism import Finished, MechanismSpec
from synforecast.groups.series import (
    GeneratorSpec,
    _pick,
    default_driver_pool,
    default_target_pool,
)
from synforecast.groups.terms import (
    _INTERACTION_KINDS,
    _THRESHOLD_RANGE,
    _draw_coef,
    _draw_lag,
    _TermPlan,
)
from synforecast.support import COUNT, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior

# Decay of the rebound after an effect
_REBOUND_DECAY = (0.5, 0.95)
# Largest expected count, and range of the shape of over-dispersed counts
_MAX_COUNT = 1e7
# Smallest mean of a count target on the calibration window, relative to the
# mean of its base.
_MIN_COUNT_SHARE = 0.1
_COUNT_SHAPE = (1.0, 50.0)
_EVENT_STREAM = 0x6576
_LATE_STREAM = 0x6C73


@dataclass(kw_only=True)
class _RegressionPlan(ComposedPlan):
    # The driver of every covariate, and its role
    drivers: list[DriverSpec]
    roles: list[str]
    # The covariate that a forecast of the target replaces
    target_forecast: int | None
    count: dict[str, Any] | None
    n_inf: int
    # Covariates the target responds to, and the row of the hidden cause of the
    # target that others share
    informative: set[int]
    exposed: dict[int, int]
    # None for a given target
    target_spec: GeneratorSpec | None
    # Of the target and every covariate
    seeds: list[int]
    # Steps before a target that starts late is at its level, and the seed of
    # its rounding on them
    ramp: int = 0
    ramp_seed: int = 0
    # Where a given target is observed
    observed: np.ndarray | None = None

    @property
    def of_target(self) -> set[int]:
        replaced = self.target_forecast
        return {0} if replaced is None else {0, 1 + replaced}

    def linked_requests(self) -> tuple[dict[int, int], list[int]]:
        """The emitted channel of the target and every covariate request, and the
        requests that linked covariates follow without a channel: the hidden
        drivers, and the covariate a forecast of the target replaced."""
        n_cov = len(self.roles)
        position = {row: channel for channel, row in enumerate(self.order)}
        replaced = None if self.target_forecast is None else 1 + self.target_forecast
        emitted = {r: position[r] for r in range(1 + n_cov) if r != replaced}
        hidden = list(range(1 + n_cov, 1 + n_cov + len(self.hidden)))
        followed = {c.parent for link in self.links.values() for c in link.causes}
        return emitted, hidden + ([replaced] if replaced in followed else [])

    def causal_labels(self, off: set[int]) -> dict[int, list[str]]:
        """What the links of a covariate make of its relation to the target,
        beside or instead of an effect of its own. ``off`` are the driver rows
        without an effect.

        - ``consequence``: the target causes it;
        - ``indirect``: it causes another series that the target responds to;
        - ``proxy``: neither, but it shares a hidden cause with the target;
        - ``confounded``: it is informative, and such a cause also reaches the
          target past it.
        """
        if not self.links:
            return {}
        parents = {r: [c.parent for c in k.causes] for r, k in self.links.items()}

        def causes_of(request: int, without: int = -1) -> set[int]:
            found: set[int] = set()
            todo = [request]
            while todo:
                new = {p for p in parents.get(todo.pop(), ()) if p != without}
                todo += new - found
                found |= new
            return found

        own = {j for j in self.informative - off if j != self.target_forecast}
        exposed = {j: 1 + row for j, row in self.exposed.items() if row not in off}
        indirect = set().union(
            *(causes_of(r) for r in {*(1 + j for j in own), *exposed.values()})
        )
        out: dict[int, list[str]] = {}
        for j in range(len(self.roles)):
            request, cause = 1 + j, exposed.get(j)
            if request in self.downstream:
                out[j] = ["consequence"]
                continue
            labels = ["indirect"] if request in indirect else []
            if cause is not None and j not in own and not labels:
                labels.append("proxy")
            elif cause is not None and j in own:
                around = {cause, *causes_of(cause, without=request)}
                if around & causes_of(request):
                    labels.append("confounded")
            if labels:
                out[j] = labels
        return out

    def base_row(self, series: list[np.ndarray]) -> np.ndarray:
        return series[0]

    def driver_rows(self, series: list[Any]) -> list[Any]:
        return series[1:]


class RegressionSpec(MechanismSpec):
    """Random structural regression of one target on sampled covariates.

    Per group: draw the covariate count, decide whether the group is null (no
    covariate carries information), draw informative covariates and
    distractors from the same ``driver_pool``, sample the response to every
    informative covariate plus an optional interaction and persistence of the
    summed effect, and compose the effect with a target base from
    ``target_pool``. A covariate is known in the future or past-only
    independently of whether it is informative. See :class:`GroupPrior` for
    the calibration of the effect strength.

    :class:`DriverSpec` describes one covariate of the pool: its series, the
    target's response to it (:class:`Response`, :class:`Closure` or
    :class:`Capacity`), and how it is observed. ``response``,
    ``p_known_future`` and ``forecast`` set here hold for the entries without
    their own. Every covariate draws from its own random stream, so a change
    to the settings of one leaves the others in place. :class:`LinkedDrivers`
    is an entry of several covariates that have a cause in common or cause each
    other. Drawn from other entries, covariates are independent.

    A covariate is informative if the target responds to it. One that is not
    can still help to predict the target through its links. The recipe marks a
    covariate as ``indirect`` if it causes another series that the target
    responds to, as ``proxy`` if it only shares a hidden cause with the target,
    and as ``consequence`` if the target causes it. An informative covariate is
    ``confounded`` if such a hidden cause also reaches the target past it.

    A forecast of the target (``target_forecast``) carries information about
    its future on purpose: it teaches a model to use such covariates.

    Args:
        target_pool (list[GeneratorSpec]): Target base dynamics (default:
            :func:`default_target_pool`).
        driver_pool (list[DriverSpec | LinkedDrivers | GeneratorSpec]):
            Covariates (default:
            :func:`default_driver_pool`).
        response (Response): Response to the covariates without their own
            (default: ``Response()``).
        p_known_future (float): Probability that a covariate is known in the
            future (default: 0.5).
        forecast (ForecastSpec | None): Known-future covariates that are
            forecasts of their driver, if that is measured rather than set in
            advance (see :class:`ForecastSpec`; default: None).
        target_forecast (ForecastSpec | None): A known-future forecast of the
            target, which takes the place of the last informative covariate
            with probability ``p`` (default: None).
        n_covariates (tuple[int, int]): Inclusive range of emitted covariates
            (default: (1, 6)).
        n_informative (tuple[int, int]): Inclusive range of informative
            covariates in a non-null group, capped at the covariate count
            (default: (1, 3)).
        p_null (float): Probability that every covariate is a distractor
            (default: 0.15).
        p_interaction (float): Probability of one product or gate interaction
            when at least two informative covariates have a
            :class:`Response` and no ``sign`` (default: 0.25).
        p_persistence (float): Probability of AR(1) persistence of the summed
            effect (default: 0.2).
        persistence_phi (tuple[float, float]): AR coefficient range of the
            persistence (default: (0.1, 0.9)).
        p_target_ar (float): Probability of AR(1) feedback of the target
            (default: 0.1).
        target_ar_phi (tuple[float, float]): AR coefficient range of the
            target feedback (default: (0.1, 0.9)).
        effect_share (tuple[float, float]): Range of the additive effect's
            variance share ``Var(effect) / (Var(effect) + Var(base))`` on the
            calibration window, before target AR feedback (default:
            (0.1, 0.9)).
        p_multiplicative (float): Probability of multiplicative composition
            ``base * exp(effect)`` for non-negative targets (default: 0.3).
        log_effect_std (tuple[float, float]): Range of the effect's standard
            deviation in log space under multiplicative composition, on the
            calibration window (default: (0.05, 0.7)).
        p_count (float): Probability that a non-negative target is observed
            as Poisson or negative-binomial counts, whatever the grid of its
            own support (default: 0).
        count_mean (tuple[float, float]): Range of the mean count on the
            calibration window, log-uniform (default: (0.5, 50)). A group
            whose effect leaves almost no demand there is redrawn.
        late_start (LateStart | None): Targets that start shortly before the
            forecast origin, with the covariates that have
            ``starts_with_target``. Needs a prior with a ``horizon``
            (default: None).
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {"forecast", "target_forecast", "p_count", "count_mean", "late_start"}
    )

    _composes: ClassVar[bool] = True
    _calibrates: ClassVar[bool] = True

    kind: Literal["regression"] = "regression"
    target_pool: tuple[GeneratorSpec, ...] = Field(
        default_factory=lambda: tuple(default_target_pool())
    )
    driver_pool: tuple[DriverSpec | LinkedDrivers, ...] = Field(
        default_factory=lambda: tuple(default_driver_pool()), validate_default=True
    )
    response: Response = Field(default_factory=Response)
    p_known_future: float = Field(default=0.5, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = None
    target_forecast: ForecastSpec | None = None
    n_covariates: tuple[int, int] = (1, 6)
    n_informative: tuple[int, int] = (1, 3)
    p_null: float = Field(default=0.15, ge=0.0, le=1.0)
    p_interaction: float = Field(default=0.25, ge=0.0, le=1.0)
    p_persistence: float = Field(default=0.2, ge=0.0, le=1.0)
    persistence_phi: tuple[float, float] = (0.1, 0.9)
    p_target_ar: float = Field(default=0.1, ge=0.0, le=1.0)
    target_ar_phi: tuple[float, float] = (0.1, 0.9)
    effect_share: tuple[float, float] = (0.1, 0.9)
    p_multiplicative: float = Field(default=0.3, ge=0.0, le=1.0)
    log_effect_std: tuple[float, float] = (0.05, 0.7)
    p_count: float = Field(default=0.0, ge=0.0, le=1.0)
    count_mean: tuple[float, float] = (0.5, 50.0)
    late_start: LateStart | None = None

    @field_validator("driver_pool", mode="before")
    @classmethod
    def _wrap_series(cls, pool: Any) -> Any:
        return _wrap(DriverSpec, pool)

    @model_validator(mode="after")
    def _check(self) -> RegressionSpec:
        if not self.target_pool or not self.driver_pool:
            raise ValueError("target_pool and driver_pool must not be empty")
        c_lo, c_hi = self.n_covariates
        if not 0 <= c_lo <= c_hi:
            raise ValueError("n_covariates must satisfy 0 <= low <= high")
        signed = [t.name for t in self.target_pool if not t.support.nonnegative]
        if signed and c_hi and not self._pools[False][0]:
            raise ValueError(
                "every entry of driver_pool has a capacity, which only "
                f"non-negative targets can have, not {', '.join(signed)}"
            )
        i_lo, i_hi = self.n_informative
        if not 1 <= i_lo <= i_hi:
            raise ValueError("n_informative must satisfy 1 <= low <= high")
        _check_range("persistence_phi", self.persistence_phi, 0.0, 0.99)
        _check_range("target_ar_phi", self.target_ar_phi, 0.0, 0.99)
        _check_range("effect_share", self.effect_share, 0.0, 0.99)
        for name in ("log_effect_std", "count_mean"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise ValueError(f"{name} must satisfy 0 < low <= high")
        return self

    def _check_prior(self, prior: GroupPrior) -> None:
        if self.late_start is not None and prior.horizon is None:
            raise ValueError("late_start needs a prior with a horizon")

    def response_of(self, driver: _Driver) -> Response | Closure | Capacity:
        """The response to ``driver``: its own, or the mechanism's."""
        return self.response if driver.response is None else driver.response

    @cached_property
    def _linked(self) -> tuple[LinkedDrivers, ...]:
        return tuple(e for e in self.driver_pool if isinstance(e, LinkedDrivers))

    @cached_property
    def _unlinked(self) -> tuple[DriverSpec, ...]:
        return tuple(e for e in self.driver_pool if isinstance(e, DriverSpec))

    @cached_property
    def _drivers(self) -> tuple[_Driver, ...]:
        """Every driver the target can respond to, hidden ones included."""
        return (
            *self._unlinked,
            *(driver for entry in self._linked for driver in entry.drivers),
            *(
                entry.source
                for entry in self._linked
                if entry.p_proxy + entry.p_confounded > 0
            ),
        )

    def _responses(self) -> list[Response]:
        found = [self.response_of(driver) for driver in self._drivers]
        return [response for response in found if isinstance(response, Response)]

    @property
    def largest_lag(self) -> int:
        """Largest lag on the way from a hidden source, through the target, to a
        covariate that follows it."""
        linked = self._linked
        return (
            max((entry.largest_lag for entry in linked), default=0)
            + max((r.largest_lag for r in self._responses()), default=0)
            + max((entry.largest_lag_behind_target for entry in linked), default=0)
        )

    @cached_property
    def largest_lead(self) -> int:
        """Largest lead any term can read."""
        return max((r.largest_lead for r in self._responses()), default=0)

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        modulators = [
            spec
            for response in self._responses()
            if response.p_modulation > 0
            for spec in response.modulator_pool
        ]
        return [
            *self.target_pool,
            *(driver.series for driver in self._drivers),
            *modulators,
            *(entry.source.series for entry in self._linked),
        ]

    @cached_property
    def _pools(
        self,
    ) -> dict[bool, tuple[tuple[DriverSpec | LinkedDrivers, ...], list[float]]]:
        """The pool entries a target can have, by whether it is non-negative,
        and their cumulative weights."""
        out = {}
        for nonnegative in (False, True):
            pool = tuple(
                entry
                for entry in self.driver_pool
                if nonnegative
                or not any(
                    isinstance(driver.response, Capacity)
                    for driver in (
                        entry.drivers if isinstance(entry, LinkedDrivers) else (entry,)
                    )
                )
            )
            out[nonnegative] = (pool, list(accumulate(entry.weight for entry in pool)))
        return out

    def _plan(
        self, prior: GroupPrior, key: list[int], given: _GivenBase | None = None
    ) -> _RegressionPlan:
        rng = _Stream(*key)
        frame = prior._frame(key, rng, None if given is None else given.values.shape[0])
        late = None
        if self.late_start is not None:
            late_rng = _Stream(*key, _LATE_STREAM)
            late = _draw_late_start(self.late_start, frame["origin"], late_rng)
        n_cov = rng.integers(self.n_covariates[0], self.n_covariates[1] + 1)
        is_null = rng.random() < self.p_null
        n_inf = rng.integers(self.n_informative[0], self.n_informative[1] + 1)
        n_inf = 0 if is_null else min(n_cov, n_inf)
        target_spec = _pick(self.target_pool, rng)
        support = target_spec.support if given is None else given.support
        pool, weights = self._pools[support.nonnegative]
        if not pool and n_cov:
            raise ValueError(
                "every entry of driver_pool has a capacity, which only "
                "non-negative targets can have"
            )
        picks = [bisect(weights, rng.random() * weights[-1]) for _ in range(n_cov)]
        seeds, streams = rng.seeds(1 + n_cov), rng.seeds(n_cov)
        count_seed, forecast_seed = rng.seeds(2)
        filled = _fill_slots(
            [pool[min(i, len(pool) - 1)] for i in picks], streams, n_inf
        )
        drivers, hidden = filled.drivers, filled.hidden
        persistence = _maybe(rng, self.p_persistence, self.persistence_phi) or 0.0
        target_ar = _maybe(rng, self.p_target_ar, self.target_ar_phi) or 0.0
        multiplicative = rng.random() < self.p_multiplicative and support.nonnegative
        share = rng.uniform(*self.effect_share)
        log_std = rng.uniform(*self.log_effect_std)
        order = rng.permutation(1 + n_cov)
        count = None
        if given is not None:
            target_ar = 0.0
        elif support.nonnegative and self.p_count > 0:
            count = _draw_count(self, _Stream(count_seed))

        # A forecast of the target takes the place of the last informative covariate
        target_forecast = None
        issued: dict[int, dict[str, Any]] = {}
        if n_inf and self.target_forecast is not None:
            config = _draw_forecast(self.target_forecast, _Stream(forecast_seed))
            if config is not None:
                target_forecast = n_inf - 1
                issued[target_forecast] = config
        # The linked entries with a hidden cause of the target, the covariates that
        # share it, and the ones the target responds to itself
        causes = [
            entry
            for entry in filled.linked
            if entry.effect is not None
            and set(entry.slots) & (set(range(n_inf)) - {target_forecast})
        ]
        exposed = {
            j: n_cov + entry.cause
            for entry in causes
            for j in entry.slots
            if j != target_forecast
        }
        causal = set(range(n_inf)) - {
            j for entry in causes if entry.effect == "proxy" for j in entry.slots
        }
        roles: list[str] = []
        edges: list[_TermPlan] = []
        rules: list[_TermPlan] = []
        modulators: list[tuple[GeneratorSpec, int]] = []

        def respond(
            row: int,
            driver: _Driver,
            role: str,
            own: _Stream,
            stream: tuple[int, ...],
        ) -> None:
            """Draw the target's response to the driver at ``row``."""
            response = self.response_of(driver)
            if isinstance(response, Closure):
                level = own.uniform(*response.level)
                rules.append(_TermPlan("switch", row, coef=level))
            elif isinstance(response, Capacity):
                ratio = own.uniform(*response.ratio)
                backlog = _maybe(own, response.p_backlog, response.backlog) or 0.0
                rules.append(_TermPlan("capacity", row, coef=ratio, backlog=backlog))
            else:
                free = n_cov + len(hidden) + len(modulators)
                terms, modulator = _draw_edge(response, driver, row, role, free, own)
                effect = _draw_event_effect(response, driver, stream)
                edges.extend(term._replace(event_effect=effect) for term in terms)
                modulators.extend(modulator)

        for j, (driver, stream) in enumerate(zip(drivers, streams, strict=True)):
            own = _Stream(stream)
            # What the target causes is only known in the future if it says so
            p_known = 0.0 if 1 + j in filled.downstream else self.p_known_future
            role, forecast = _draw_observation(self, driver, p_known, own, stream)
            if j == target_forecast:
                roles.append("future")
                continue
            roles.append(role)
            if forecast is not None:
                issued[j] = forecast
            if j in causal:
                respond(j, driver, role, own, (stream,))
        for entry in causes:
            key = (streams[entry.slots[0]], _LINK_STREAM, _HIDDEN_RESPONSE)
            own = _Stream(*key)
            respond(n_cov + entry.cause, hidden[entry.cause].driver, "past", own, key)
        # A closed target stays closed whatever the capacity: apply switches last
        rules.sort(key=lambda rule: rule.kind == "switch")
        edges += _draw_interaction(
            self, rng, {j: drivers[j] for j in sorted(causal - {target_forecast})}
        )

        requests = [
            (target_spec, seeds[0]),
            *((driver.series, seeds[1 + j]) for j, driver in enumerate(drivers)),
            *((h.driver.series, h.seed) for h in hidden),
            *modulators,
        ]

        if given is not None:
            window = given.calibration_window(prior.burn_in, frame["origin"])
            tail = (0, prior._tail)
            values = given.known_before(frame["origin"])
            path = np.concatenate([window, np.pad(values, tail, mode="edge")])
        opening: dict[str, Any] = {}
        if late is not None:
            of_target = np.nan if late["missing"] or support.low != 0 else 0.0
            opening = {
                "opening": late["opening"],
                "ramp": late["ramp"] if support.low == 0 else 0,
                "ramp_seed": late["seed"],
                "before": {
                    0: of_target,
                    **{
                        1 + j: of_target if j == target_forecast else d.before_opening
                        for j, d in enumerate(drivers)
                        if j == target_forecast or d.starts_with_target
                    },
                },
                "rests": {
                    1 + j: d.neutral
                    for j, d in enumerate([*drivers, *(h.driver for h in hidden)])
                    if isinstance(d, _Covariate) and d.starts_with_target
                },
            }
        return _RegressionPlan(
            **frame,
            **opening,
            requests=requests,
            request_channels=range(1 + n_cov),
            order=order,
            issued=issued,
            links=filled.links,
            downstream=frozenset(filled.downstream),
            given={} if given is None else {0: path},
            bounded=None if given is None else prior.burn_in + given.bounded,
            terms=[*edges, *rules],
            # Counts are drawn from what is composed, which has no grid
            support=support if count is None else support.continuous,
            target_seed=seeds[0],
            scales=[_SCALE_CODES[driver.scale] for driver in drivers]
            + [_SCALE_CODES[h.driver.scale] for h in hidden]
            + [_SCALE_CODES["window"]] * len(modulators),
            persistence=persistence if edges else 0.0,
            target_ar=target_ar,
            composition=int(multiplicative),
            share=share,
            log_std=log_std,
            hidden=hidden,
            modulators=modulators,
            drivers=drivers,
            roles=roles,
            target_forecast=target_forecast,
            count=count,
            n_inf=n_inf,
            informative=causal | ({target_forecast} - {None}),
            exposed=exposed,
            target_spec=target_spec if given is None else None,
            seeds=seeds,
            observed=None if given is None else given.observed,
        )

    def _observe(
        self, prior: GroupPrior, plan: _RegressionPlan, comp: Composed
    ) -> str | None:
        """Count the target, if it is, with the ``factor`` between its expectation
        and the composed one."""
        # Leads bring emitted driver values into the last burn-in steps of the target
        comp.window = prior.burn_in - max((t.lead for t in plan.terms), default=0)
        if plan.ramp:
            _ramp_up(prior, plan, comp)
        if plan.count is not None:
            counted = _counts(comp.y, comp.window, plan.count, comp.base)
            if counted is None:
                return "effect leaves no demand to count on the calibration window"
            comp.target, comp.factor = counted
        return None if plan.opening is None else _open_late(prior, plan, comp)

    def _finish(
        self,
        prior: GroupPrior,
        plan: _RegressionPlan,
        series: list[np.ndarray],
        comp: Composed | None,
        recipes: bool,
        components: bool,
    ) -> Finished | str:
        assert comp is not None
        b, length, n_cov = prior.burn_in, plan.length, len(plan.roles)
        multiplicative = comp.composition == "multiplicative"
        parts = comp.components(slice(b, b + length)) if components else None
        target, factor = comp.target, comp.factor
        window = comp.window
        if factor is not None and parts is not None:
            parts["base"] *= factor
            parts["effect"] *= 1.0 if multiplicative else factor
        latent = np.vstack([target[None], *[s[None] for s in series[1 : 1 + n_cov]]])
        for j, config in plan.issued.items():
            of_target = j == plan.target_forecast
            truth = comp.expected if of_target else series[1 + j]
            _issue_row(
                latent, 1 + j, truth, window if of_target else b, plan, b, config
            )
        if (plan.issued or factor is not None) and not _ok(latent[:, b : b + length]):
            return "observed channels not finite or too large"
        roles = ["target", *plan.roles]
        channels, out_roles, position = prior._emit(latent, roles, plan.order, length)
        if not recipes:
            return Finished(channels, out_roles, {}, parts)
        emitted, hidden = plan.linked_requests() if plan.links else ({}, [])
        # Rows of capacities that turned out to have no effect
        off = {
            term.driver
            for term, reference in zip(plan.terms, comp.reference, strict=True)
            if term.kind == "capacity" and not np.isfinite(reference)
        }
        labels = plan.causal_labels(off)
        informative = [j in plan.informative and j not in off for j in range(n_cov)]
        entries: list[dict[str, Any]] = [
            {
                "channel": position[0],
                "role": "target",
                "kind": "target",
                "spec": plan.target_spec and plan.target_spec.describe(),
                "seed": plan.seeds[0] if plan.target_spec else None,
            }
        ]
        for j in range(n_cov):
            entry = {
                "channel": position[1 + j],
                "role": plan.roles[j],
                "kind": "covariate",
                "informative": informative[j],
                "spec": plan.drivers[j].series.describe(),
                "seed": plan.seeds[1 + j],
                "calibration_mean": float(comp.cal_mean[j]),
                "calibration_std": float(comp.cal_std[j]),
            }
            if plan.drivers[j].scale != "window":
                entry["scale"] = plan.drivers[j].scale
            entry.update(dict.fromkeys(labels.get(j, ()), True))
            if 1 + j in plan.links:
                entry["link"] = _link_record(plan.links[1 + j], emitted, hidden)
            if j == plan.target_forecast:
                entry = {k: entry[k] for k in ("channel", "role", "informative")}
                entry["kind"] = "target_forecast"
            if j in plan.issued:
                entry["issued"] = plan.issued[j]
            entries.append(entry)
        calibration = comp.calibration
        if calibration == "null" and plan.n_inf:
            # Informative, but only through rules or a forecast of the target
            calibration = "no_effect"
        recipe = {
            "length": length,
            "burn_in": b,
            "null": plan.n_inf == 0,
            "driver_scale": "standardized",
            "channels": entries,
            "terms": _term_records(plan, comp, position, offset=1),
            "persistence": plan.persistence,
            "target_ar": plan.target_ar,
            "composition": comp.composition,
            "fallback": "additive"
            if plan.composition == 1 and not multiplicative
            else None,
            "calibration": calibration,
            "effect_center": comp.center,
            "effect_scale": comp.scale,
            "requested_share": None if multiplicative else plan.share,
            "requested_log_std": plan.log_std if multiplicative else None,
            "realized": comp.realized,
        }
        if hidden:
            recipe["hidden"] = []
            for request in hidden:
                series_spec, seed = plan.requests[request]
                record = {"spec": series_spec.describe(), "seed": seed}
                if request in plan.links:
                    link = plan.links[request]
                    record["link"] = _link_record(link, emitted, hidden)
                recipe["hidden"].append(record)
        if any(plan.scales):
            recipe["unit_effect_scale"] = comp.unit_scale
        if plan.opening is not None:
            assert plan.origin is not None
            recipe["late_start"] = {
                "opening": plan.opening,
                "observed": plan.origin - plan.opening,
                "ramp": plan.ramp,
                "channels": [
                    {
                        "channel": position[row],
                        "before": "zero" if value == 0 else "missing",
                    }
                    for row, value in plan.before.items()
                ],
            }
        if factor is not None:
            recipe["count"] = {**plan.count, "factor": factor}
            _rescale_truth(recipe, factor, not multiplicative)
        return Finished(channels, out_roles, recipe, parts)

    def _supports(self, plan: _RegressionPlan) -> list[Support]:
        target = plan.support if plan.count is None else COUNT
        out = plan.channel_supports(target, [driver.series for driver in plan.drivers])
        if plan.target_forecast is not None:
            out[1 + plan.target_forecast] = target.continuous
        return out

    def _made(self, plan: _RegressionPlan) -> set[int]:
        return {0, *(1 + j for j in plan.issued)}

    def _informative(self, plan: _RegressionPlan) -> set[int]:
        return plan.informative

    def _request_kinds(self, plan: _RegressionPlan) -> list[str]:
        n_cov = len(plan.roles)
        return [
            "target",
            # What follows the target gets its events from it
            *(
                "hidden"
                if 1 + j in plan.downstream
                else "informative"
                if j in plan.informative
                else "covariate"
                for j in range(n_cov)
            ),
            *["hidden"] * (len(plan.requests) - 1 - n_cov),
        ]


def _draw_event_effect(
    response: Response, driver: _Driver, stream: tuple[int, ...]
) -> dict[str, Any] | None:
    """How the effect varies between the events of ``driver``, from its own
    sub-stream."""
    if response.event_effect_std[1] <= 0 or not driver.series.is_events:
        return None
    rng = _Stream(*stream, _EVENT_STREAM)
    return {"std": rng.uniform(*response.event_effect_std), "seed": rng.seed()}


def _draw_late_start(
    spec: LateStart, origin: int, rng: _Stream
) -> dict[str, Any] | None:
    """The opening of a target that starts late, with probability ``spec.p``."""
    most = int(spec.max_share * origin)
    if rng.random() >= spec.p or most < spec.min_steps:
        return None
    steps = min(most, int(_log_uniform(rng, (spec.min_steps, most + 1))))
    return {
        "opening": origin - steps,
        "ramp": rng.integers(spec.ramp[0], spec.ramp[1] + 1),
        "missing": rng.random() < spec.p_missing,
        "seed": rng.seed(),
    }


def _ramp_up(prior: GroupPrior, plan: _RegressionPlan, comp: Composed) -> None:
    """Let a non-negative target approach its level after the opening."""
    assert plan.opening is not None
    start = prior.burn_in + plan.opening
    level = np.arange(1, plan.ramp + 1) / (plan.ramp + 1)
    steps = slice(start, min(start + plan.ramp, comp.y.shape[0]))
    comp.y, comp.target = comp.y.copy(), comp.target.copy()
    comp.y[steps] *= level[: steps.stop - start]
    comp.target[steps] = comp.y[steps]
    # A given target has no grid once it has left the support of its history
    on_grid = slice(start, max(start, min(steps.stop, plan.bounded_steps)))
    rng = np.random.default_rng(plan.ramp_seed)
    comp.target[on_grid] = plan.support.round_randomly(comp.y[on_grid], rng)


def _open_late(prior: GroupPrior, plan: _RegressionPlan, comp: Composed) -> str | None:
    """Empty a non-negative target before its opening, or say that nothing is
    left of the history."""
    assert plan.opening is not None and plan.origin is not None
    b = prior.burn_in
    sells = plan.support.low == 0
    if sells:
        comp.y, comp.target = comp.y.copy(), comp.target.copy()
        comp.y[b : b + plan.opening] = comp.target[b : b + plan.opening] = 0.0
    history = slice(plan.opening, plan.origin)
    seen = comp.target[b : b + plan.length][history]
    if plan.observed is not None:
        seen = seen[plan.observed[history]]
    if not (seen.any() if sells else seen.size):
        return "nothing observed between the opening and the forecast origin"
    return None


def _draw_count(spec: RegressionSpec, rng: _Stream) -> dict[str, Any] | None:
    """The count observation of a group, with probability ``p_count``."""
    if rng.random() >= spec.p_count:
        return None
    return {
        "mean": _log_uniform(rng, spec.count_mean),
        "shape": _log_uniform(rng, _COUNT_SHAPE) if rng.random() < 0.5 else None,
        "seed": rng.seed(),
    }


def _draw_observation(
    spec: RegressionSpec, driver: _Covariate, p_known: float, rng: _Stream, stream: int
) -> tuple[str, dict[str, Any] | None]:
    """A covariate's role and its forecast, if it is one; ``p_known`` holds for
    a driver without its own ``p_known_future``. Takes the same two
    draws from ``rng`` whatever the settings, and the forecast's own from a
    sub-stream, so that they leave the response in place."""
    known, chosen = rng.random(), rng.random()
    if driver.p_known_future is not None:
        p_known = driver.p_known_future
    if known >= p_known:
        return "past", None
    forecast = driver.forecast
    if (
        forecast is None
        and driver.series.is_measured
        and isinstance(spec.response_of(driver), Response)
    ):
        forecast = spec.forecast
    if forecast is None or chosen >= forecast.p:
        return "future", None
    return "future", _draw_issue(forecast, _Stream(stream, _FORECAST_STREAM))


def _draw_edge(
    response: Response,
    driver: _Driver,
    j: int,
    role: str,
    modulator_row: int,
    rng: _Stream,
) -> tuple[list[_TermPlan], list[tuple[GeneratorSpec, int]]]:
    """The terms of informative covariate ``j``, and the hidden series behind
    its coefficient, if any, at row ``modulator_row``."""
    kinds: Sequence[str] = response.edge_kinds
    if driver.scale != "window":
        kinds = [k for k in kinds if k in _REST_KINDS] or ["linear"]
    kind, param, lag, adstock = response._draw(rng, kinds)
    coef = _draw_coef(rng)
    if driver.sign is not None:
        coef = driver.sign * abs(coef)
    term = _TermPlan(kind, j, lag=lag, coef=coef, param=param, adstock=adstock)
    if role == "future" and rng.random() < response.p_lead:
        term = term._replace(lag=0, lead=rng.integers(1, response.max_lead + 1))
    if adstock is not None and rng.random() < response.p_oscillation:
        term = term._replace(period=_log_uniform(rng, response.oscillation_period))
    modulators = []
    if rng.random() < response.p_modulation:
        depth = rng.uniform(*response.modulation_depth)
        term = term._replace(modulator=modulator_row, depth=depth)
        modulators.append((_pick(response.modulator_pool, rng), rng.seed()))
    terms = [term]
    if rng.random() < response.p_rebound:
        terms.append(
            term._replace(
                coef=-rng.uniform(*response.rebound) * term.coef,
                lag=term.lag + 1,
                lead=0,
                adstock=rng.uniform(*_REBOUND_DECAY),
                period=None,
            )
        )
    return terms, modulators


def _draw_interaction(
    spec: RegressionSpec, rng: _Stream, drivers: dict[int, _Driver]
) -> list[_TermPlan]:
    """At most one interaction between two of the informative ``drivers``. A
    driver with a sign takes no part: the product could turn it around."""
    responses = {
        j: response
        for j, driver in drivers.items()
        if driver.sign is None
        and isinstance(response := spec.response_of(driver), Response)
    }
    if len(responses) < 2 or rng.random() >= spec.p_interaction:
        return []
    a, w = rng.permutation(list(responses))[:2]
    kind = _INTERACTION_KINDS[rng.integers(len(_INTERACTION_KINDS))]
    first = responses[a]
    return [
        _TermPlan(
            kind,
            a,
            w,
            lag=_draw_lag(first.max_lag, rng),
            partner_lag=_draw_lag(responses[w].max_lag, rng),
            coef=_draw_coef(rng),
            param=rng.uniform(*_THRESHOLD_RANGE) if kind == "gate" else None,
            adstock=_maybe(rng, first.p_adstock, first.adstock_decay),
        )
    ]


def _counts(
    y: np.ndarray, burn_in: int, count: dict[str, Any], base: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """Counts with expectation proportional to the non-negative ``y``, and the
    factor used; None if the effect leaves too little of the ``base`` on the
    calibration window to set a mean."""
    rng = np.random.default_rng(count["seed"])
    level = float(y[:burn_in].mean())
    if level < max(MIN_STD, _MIN_COUNT_SHARE * float(base[:burn_in].mean())):
        return None
    factor = count["mean"] / level
    expected = np.minimum(y * factor, _MAX_COUNT)
    if count["shape"] is not None:
        shape = count["shape"]
        expected = expected * rng.gamma(shape, 1.0 / shape, size=y.shape[0])
    expected = np.minimum(expected, _MAX_COUNT)
    return rng.poisson(expected).astype(np.float64), factor
