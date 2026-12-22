"""Grouped tasks: aligned target and covariate channels with known structure.

A :class:`GroupPrior` samples groups of aligned channels. Every channel is a
target or a covariate, and every covariate is either known in the future
(``"future"``) or observed only up to the forecast origin (``"past"``). The
mechanism decides how the channels relate:

- :class:`RegressionSpec`: one target caused by sampled covariates through a
  random structural regression, plus distractors from the same pool;
- :class:`FixedRegressionSpec`: an explicit regression (probes);
- :class:`CoupledSpec`: related channels from one base generator, coupled by
  mixing and lead-lag;
- :class:`VARXSpec`: a linear VAR panel of targets driven by regressors, with
  an oracle forecast (:class:`VARXTruth`);
- :class:`EnergySpec`: load, solar, wind or price driven by latent weather,
  with weather forecasts as covariates.

A prior with a ``horizon`` gives every group a forecast origin, which
covariates that are themselves forecasts and future cuts are relative to.

The ground truth of every group is returned with it as a versioned recipe.

Generation is batched: a :meth:`GroupPrior.sample` call plans every group in
Python, draws all channels of all groups in one parallel native call, composes
all regression targets in a second parallel native call, and only then
assembles the groups. Results depend only on ``(seed, group_id)``, never on
the batch size or the number of workers.

The idea of teaching a forecasting model to use covariates from synthetic
regression problems follows TabPFN (Hollmann et al., 2025,
https://doi.org/10.1038/s41586-024-08328-6) and the synthetic covariate data
of Chronos-2 (Ansari et al., 2025, https://arxiv.org/abs/2510.15821). The
range of covariate mechanisms (events with rebounds and anticipation, prices,
closures, capacities, issued forecasts, weather-driven energy) was informed by
the Simons TSFM recipe (https://github.com/Abel-ai-lab/Simons). The
term sampler, the edge functions, the calibration of the effect strength and
the role assignment are SynForecast's own design rather than a reproduction of
any reference.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import cache, cached_property
from typing import Annotated, Any, ClassVar, Literal, NamedTuple, get_args

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from synforecast._energy import (
    LoadResponse,
    PriceResponse,
    SiteCalendar,
    SolarResponse,
    Weather,
    WindResponse,
    draw_site,
)
from synforecast._energy import unit_ar1 as _unit_ar1
from synforecast._lib import groups as _rs_groups
from synforecast._numeric import (
    MAX_ABS,
    MIN_STD,
    VAR_STABILITY,
    companion_spectral_radius,
    stabilize,
    validate_covariance,
)
from synforecast.base import _GEN_TYPE_MAP, BaseGenerator
from synforecast.support import (
    BINARY,
    COUNT,
    FRACTION,
    NONNEGATIVE,
    REAL,
    Support,
    SupportName,
)

RECIPE_VERSION = 5

EdgeKind = Literal[
    "linear",
    "saturating",
    "quadratic",
    "signed_sqrt",
    "abs_sqrt",
    "threshold",
    "hinge",
    "vshape",
    "difference",
]
InteractionKind = Literal["product", "gate"]
RuleKind = Literal["switch", "capacity"]
Role = Literal["future", "past"]
DriverScale = Literal["window", "unit", "relative"]
EnergyTarget = Literal["load", "solar", "wind", "price"]

_EDGE_KINDS: tuple[EdgeKind, ...] = (
    "linear",
    "saturating",
    "quadratic",
    "signed_sqrt",
    "abs_sqrt",
    "threshold",
    "hinge",
)
_INTERACTION_KINDS: tuple[str, ...] = get_args(InteractionKind)
_RULE_KINDS: tuple[str, ...] = get_args(RuleKind)
# Codes of rust/src/groups.rs, in the order of its KIND_* constants
_KIND_CODES = {
    k: i
    for i, k in enumerate(
        (*_EDGE_KINDS, *_INTERACTION_KINDS, "vshape", "difference", *_RULE_KINDS)
    )
}
_SCALE_CODES = {k: i for i, k in enumerate(get_args(DriverScale))}
# Edges that vanish at rest: the only ones sampled for unit and relative drivers
_REST_KINDS = frozenset({"linear", "saturating"})
# Kinds that read ``Term.param``: softness (saturating) or threshold
_PARAM_KINDS = frozenset({"saturating", "threshold", "hinge", "vshape", "gate"})
_RESERVED_PARAMS = frozenset(
    {"min_length", "max_length", "freq", "seed", "engine", "exogenous", "overlays"}
)
_CALIBRATIONS = (
    "calibrated",
    "null",
    "nominal_effect",
    "nominal_base",
    "fixed",
    "unit",
)
_COMPOSITIONS = ("additive", "multiplicative")
# Softness range of saturating edges, log-uniform, on the standardized scale
_SOFTNESS_RANGE = (0.5, 4.0)
# Threshold range of threshold/hinge/gate edges, on the standardized scale
_THRESHOLD_RANGE = (-1.0, 1.0)
# Relative magnitude of a sampled term coefficient before strength calibration
_COEF_RANGE = (0.5, 1.0)
# Lag sampling: P(lag = 0), then P(1 <= lag <= 8), the rest up to max_lag
_P_LAG_ZERO = 0.5
_P_LAG_SHORT = 0.35
_SHORT_LAG = 8
# Decay of the rebound after an effect
_REBOUND_DECAY = (0.5, 0.95)
# Largest expected count, and range of the shape of over-dispersed counts
_MAX_COUNT = 1e7
# Smallest mean of a count target on the calibration window, relative to the
# mean of its base.
_MIN_COUNT_SHARE = 0.1
_COUNT_SHAPE = (1.0, 50.0)
# Template length used to resolve a generator's native parameters
_TEMPLATE_LENGTH = 64
# Errors a single draw may raise; they trigger a redraw instead of aborting
_DRAW_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)
# Stream tags: group overlays draw from (seed, group_id, attempt, _OVERLAY_STREAM, ...), observation plans from (seed, group_id, _OBSERVATION_STREAM)
_OVERLAY_STREAM = 0x6F76
_OBSERVATION_STREAM = 29
# Rounding of composed targets, with the target's own seed
_ROUNDING_STREAM = 0x726F
# Forecast settings of a covariate, and whether an energy group has forecasts
_FORECAST_STREAM = 0x6663
# How linked drivers follow their cause, and the size of each event's effect
_LINK_STREAM = 0x6C6B
_EVENT_STREAM = 0x6576
# Sub-streams of _LINK_STREAM: the link of a driver, the response to a hidden
# one, and the link of a hidden one
_LINK_DRAW = 1
_HIDDEN_RESPONSE = 2
_HIDDEN_DRAW = 3
# Sub-stream of an observation plan's future cuts, separate so other draws stay
_CUT_STREAM = 1
# Sub-streams of one channel's local overlays, as pretraining_pool's (overlay_seed, index[, stream])
_LOCAL_CALENDAR, _LOCAL_OBSERVABILITY, _LOCAL_SEEDS = 1, 2, 3


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """``value`` with specs replaced by their JSON content, for comparison."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class _Spec(BaseModel):
    """Base of the specs: options in ``_optional`` are left out of dumps (and
    so of recipes and fingerprints) while they are at their default, so a
    prior that does not use an option is described as if it did not exist."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    _optional: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _drop_unused(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        fields = type(self).model_fields
        for name in self._optional:
            default = fields[name].get_default(call_default_factory=True)
            if _plain(getattr(self, name)) == _plain(default):
                data.pop(name, None)
        return data


class GeneratorSpec(_Spec):
    """A generator class plus explicit parameters, built fresh for every draw.

    The prior draws every series with its own seed. Generators whose native
    parameters do not depend on the seed are resolved once into a template and
    drawn in parallel batches. Generators that randomize parameters in their
    constructor (SARIMA, ETS, GARCH, INAR and StateSpace without explicit
    parameters) are resolved into a template whose randomized parameters are
    re-sampled natively per draw, from the same distributions as their
    constructors; any other seed-dependent generator is rebuilt per draw.
    Either way each draw gets fresh parameters. The wrapped
    generator's own seed never affects the result. NumPy arrays and scalars
    in ``params`` are converted to lists and Python scalars, and ``params``
    are snapshotted at construction: later changes to the dict affect no draw,
    recipe or fingerprint. Specs with equal content are interchangeable.

    Args:
        generator (type[BaseGenerator]): Generator class.
        params (dict[str, Any]): Constructor keyword arguments, JSON
            serializable, other than ``min_length``, ``max_length``, ``freq``,
            ``seed``, ``engine``, ``exogenous`` and ``overlays`` (default:
            none).
        support (Support | str): The values the generator's series can take,
            as a :class:`~synforecast.Support` or a name: ``'real'``,
            ``'nonnegative'``, ``'fraction'``, ``'count'`` or ``'binary'``.
            Every channel made from it keeps them, whatever effects, noise and
            overlays do: values past a bound move to the bound, and values off
            the grid to the nearest grid value. A target is rounded up or down
            at random instead, so that its expectation stays the composed one.
            Issued forecasts keep the bounds but not the grid. With a
            non-negative support, regression targets may compose
            multiplicatively, and coupled channels are coupled in log space
            with their own zeros kept (default: 'real').

    Example:
        >>> from synforecast.generators import SARIMAGenerator
        >>> spec = GeneratorSpec(generator=SARIMAGenerator, params={"p": 1, "q": 0})
        >>> spec.draw(length=64, freq="D", seed=0).shape
        (64,)
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    _optional: ClassVar[frozenset[str]] = frozenset({"support"})

    generator: type[BaseGenerator]
    params: dict[str, Any] = Field(default_factory=dict)
    support: Support = REAL

    _params_json: str = PrivateAttr(default="{}")

    @field_validator("support", mode="before")
    @classmethod
    def _named_support(cls, support: Any) -> Any:
        return Support.named(support)

    @field_validator("params")
    @classmethod
    def _check_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(_RESERVED_PARAMS & set(params))
        if reserved:
            raise ValueError(f"params must not set {reserved}; the prior owns them")
        params = _jsonable(params)
        try:
            json.dumps(params, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"params must be JSON-serializable and finite: {exc}"
            ) from exc
        return params

    def model_post_init(self, __context: Any) -> None:
        # Snapshot params so later changes to the dict cannot change draws,
        # recipes or fingerprints; the key identifies the spec by content.
        self._params_json = json.dumps(self.params, sort_keys=True)

    @cached_property
    def _key(self) -> str:
        """Identifies the spec by content."""
        fields = [
            self._serialize_generator(self.generator),
            json.loads(self._params_json),
            self.support.model_dump(),
        ]
        return json.dumps(fields, sort_keys=True)

    @field_serializer("generator")
    def _serialize_generator(self, generator: type[BaseGenerator]) -> str:
        return f"{generator.__module__}.{generator.__qualname__}"

    @field_serializer("params")
    def _serialize_params(self, params: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        return json.loads(self._params_json)

    @property
    def name(self) -> str:
        """Name of the generator class."""
        return self.generator.__name__

    def build(self, length: int, freq: str | int, seed: int) -> BaseGenerator:
        """Build the generator for series of ``length`` steps."""
        params = json.loads(self._params_json)
        return self.generator(
            min_length=length, max_length=length, freq=freq, seed=seed, **params
        )

    def draw(self, length: int, freq: str | int, seed: int) -> np.ndarray:
        """Draw one series of ``length`` values with a freshly built generator
        (its Python ``generate_single_series`` path)."""
        gen = self.build(length, freq, seed)
        return np.asarray(gen.generate_single_series(length), dtype=np.float64)

    @cached_property
    def description(self) -> dict[str, Any]:
        """JSON-serializable description used in recipes."""
        return self.model_dump(mode="json")

    def describe(self) -> dict[str, Any]:
        """JSON-serializable description used in recipes."""
        return dict(self.description)

    @cached_property
    def _is_events(self) -> bool:
        """Whether the series is a series of events, zero at rest."""
        return self.generator is _event_generators()[0] or self.support == BINARY


class Term(_Spec):
    """One term of a regression: an additive effect, or a rule on the target.

    Main edges apply ``coef * f(x[t - lag])`` to one driver ``x``; ``param`` is
    the softness ``s`` of ``saturating`` (``s * tanh(x / s)``, default 1) or
    the threshold ``tau`` of ``threshold`` (``1[x > tau]``), ``hinge``
    (``max(x - tau, 0)``) and ``vshape`` (``|x - tau|``), default 0;
    ``difference`` is ``x[t] - x[t - 1]``. Interactions combine two drivers:
    ``product`` is ``coef * x[t - lag] * w[t - partner_lag]`` and ``gate`` is
    ``coef * x[t - lag] * 1[w[t - partner_lag] > tau]``. Lags read the
    burn-in, holding the first value before the start. A ``lead`` makes the
    target anticipate the driver, ``x[t + lead]``.

    ``adstock`` spreads a term over time with a geometric distributed lag of
    unit gain; with ``period`` the response oscillates around its new level
    with that period, damped by the same decay.

    Rules act on the target after the effect and any target AR feedback, in
    term order: ``switch`` closes the target while ``x > 0``, keeping the
    share ``coef`` of its distance to the rest level (the lower bound of its
    support, else the calibration-window minimum), and ``capacity`` caps it at
    ``coef * x``. The share ``backlog`` of what a capacity cuts off is not lost
    but adds to the target of the next step. Under :class:`RegressionSpec` both
    sides of a capacity are
    relative to their calibration-window means. The recipe's ``reference`` is
    the rest level, or the target units per driver unit, in the units of the
    emitted target.

    Scale: under :class:`RegressionSpec`, terms act on drivers standardized
    with calibration-window statistics and ``coef`` is a relative weight
    before strength calibration (the recipe's ``effect_scale`` applies on
    top). Under :class:`FixedRegressionSpec`, terms act on raw driver values
    with their literal coefficients. Recipes record this as
    ``driver_scale``.

    Args:
        kind (str): Edge, interaction or rule kind.
        driver (int): Index of the driver, in the mechanism's driver order.
        coef (float): Coefficient; for rules the kept share or the capacity
            per driver unit, non-negative.
        lag (int): Lag of the driver in time steps (default: 0).
        param (float | None): Softness or threshold, only for kinds that use
            one.
        partner (int | None): Second driver, required for interactions.
        partner_lag (int): Lag of the second driver, only for interactions
            (default: 0).
        lead (int): Steps by which the effect anticipates the driver, only
            for edges and rules without a lag (default: 0).
        adstock (float | None): Decay of the distributed lag, in [0, 1)
            (default: None).
        period (float | None): Oscillation period in steps, at least 2; needs
            ``adstock`` (default: None).
        backlog (float): Share of the demand above a capacity that waits for
            the next step, in [0, 1]; only for capacities (default: 0).
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {"lead", "adstock", "period", "backlog"}
    )

    kind: EdgeKind | InteractionKind | RuleKind
    driver: int = Field(ge=0)
    coef: float
    lag: int = Field(default=0, ge=0)
    param: float | None = None
    partner: int | None = Field(default=None, ge=0)
    partner_lag: int = Field(default=0, ge=0)
    lead: int = Field(default=0, ge=0)
    adstock: float | None = Field(default=None, ge=0.0, lt=1.0)
    period: float | None = Field(default=None, ge=2.0)
    backlog: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> Term:
        interaction = self.kind in _INTERACTION_KINDS
        if interaction != (self.partner is not None):
            raise ValueError("partner is required for, and only for, interactions")
        if not interaction and self.partner_lag:
            raise ValueError("partner_lag applies only to interactions")
        if self.param is not None and self.kind not in _PARAM_KINDS:
            raise ValueError(f"{self.kind} takes no param")
        if self.kind == "saturating" and self.param is not None and self.param <= 0:
            raise ValueError("saturating softness must be positive")
        if self.lead and (interaction or self.lag):
            raise ValueError("lead applies only to edges and rules without a lag")
        if self.period is not None and self.adstock is None:
            raise ValueError("period needs adstock, the decay of the oscillation")
        if self.backlog and self.kind != "capacity":
            raise ValueError("backlog applies only to capacities")
        if self.kind in _RULE_KINDS:
            if self.adstock is not None:
                raise ValueError(f"{self.kind} takes no adstock")
            if self.coef < 0 or (self.kind == "switch" and self.coef > 1):
                raise ValueError(
                    "a switch keeps a share in [0, 1]; a capacity is non-negative"
                )
        return self

    @property
    def max_lag(self) -> int:
        """Largest lag the term reads."""
        extra = 1 if self.kind == "difference" else 0
        return max(self.lag + extra, self.partner_lag)

    def drivers(self) -> tuple[int, ...]:
        """Indices of the drivers the term reads."""
        return (self.driver,) if self.partner is None else (self.driver, self.partner)


# Prices in cents
_CENTS = Support(low=0, step=0.01)


def default_driver_pool() -> list[GeneratorSpec]:
    """Generator pool for covariates: smooth, persistent, seasonal, regime and
    count-like drivers. Informative covariates and distractors share it.

    KernelSynth is left out because its exact sampler is quadratic in the
    series length; add it explicitly where long smooth compositions matter.
    """
    from synforecast import generators as g

    return [
        GeneratorSpec(generator=g.SARIMAGenerator),
        GeneratorSpec(generator=g.OrnsteinUhlenbeckGenerator),
        GeneratorSpec(generator=g.RandomWalkGenerator),
        GeneratorSpec(generator=g.SeasonalGenerator),
        GeneratorSpec(generator=g.GaussianProcessGenerator),
        GeneratorSpec(generator=g.RegimeSwitchingGenerator),
        GeneratorSpec(generator=g.TSIGenerator),
        GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
        GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
        GeneratorSpec(generator=g.EnergyLoadGenerator, support=NONNEGATIVE),
    ]


def default_target_pool() -> list[GeneratorSpec]:
    """Generator pool for the target's own dynamics (KernelSynth left out, as
    in :func:`default_driver_pool`)."""
    from synforecast import generators as g

    return [
        GeneratorSpec(generator=g.SARIMAGenerator),
        GeneratorSpec(generator=g.ETSGenerator),
        GeneratorSpec(generator=g.SeasonalGenerator),
        GeneratorSpec(generator=g.RandomWalkGenerator),
        GeneratorSpec(generator=g.OrnsteinUhlenbeckGenerator),
        GeneratorSpec(generator=g.TSIGenerator),
        GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
        GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
        GeneratorSpec(generator=g.DailyActiveUsersGenerator, support=NONNEGATIVE),
        GeneratorSpec(generator=g.EnergyLoadGenerator, support=NONNEGATIVE),
    ]


def event_driver_pool(period: int = 24) -> list[DriverSpec]:
    """Covariates that people set or schedule: events, setpoints, prices and
    schedules. Add it to :func:`default_driver_pool` for a broad mix. Pools of
    bare generators, as in :class:`CoupledSpec`, take the ``series`` of each.

    Args:
        period (int): Steps of the shortest calendar cycle, which recurring
            events and schedules follow (default: 24, for hourly data).
    """
    from synforecast import generators as g

    if period < 2:
        raise ValueError("period must be at least 2")

    def event(support: Support = BINARY, **params: Any) -> DriverSpec:
        series = GeneratorSpec(
            generator=g.EventGenerator, params=params, support=support
        )
        return DriverSpec(series=series, scale="unit")

    def steps(support: Support = REAL, **params: Any) -> DriverSpec:
        # Levels have unit std by construction, whatever the window shows
        series = GeneratorSpec(
            generator=g.StepGenerator, params=params, support=support
        )
        return DriverSpec(series=series, scale="unit")

    schedule = {"period": period, "peak": (4, 12)}
    return [
        event(),
        event(FRACTION, depth=(0.2, 1.0)),
        event(period=period, duration=(1.0, max(1.0, period / 4))),
        steps(),
        steps(ramp=(2, 32)),
        steps(BINARY, levels="binary", hold=(2.0, 200.0)),
        DriverSpec(
            series=GeneratorSpec(generator=g.PriceGenerator, support=_CENTS),
            scale="relative",
        ),
        DriverSpec(
            series=GeneratorSpec(
                generator=g.ScheduleGenerator, params=schedule, support=COUNT
            )
        ),
    ]


def constraint_driver_pool(weight: float = 0.5) -> list[DriverSpec]:
    """Covariates that limit the target: a closure flag that shuts it down and
    a capacity that caps it, sometimes with a backlog. Add it to another pool.

    Args:
        weight (float): Weight of each in the pool; other entries have 1 by
            default (default: 0.5).
    """
    from synforecast import generators as g

    closed = {"active_share": (0.01, 0.08), "duration": (1.0, 24.0)}
    levels = {"levels": "lognormal", "level_std": 0.3, "hold": (24.0, 200.0)}
    return [
        DriverSpec(
            series=GeneratorSpec(
                generator=g.EventGenerator, params=closed, support=BINARY
            ),
            response=Closure(),
            weight=weight,
        ),
        DriverSpec(
            series=GeneratorSpec(
                generator=g.StepGenerator, params=levels, support=NONNEGATIVE
            ),
            response=Capacity(p_backlog=0.3),
            weight=weight,
        ),
    ]


def linked_driver_pool(weight: float = 1.0) -> list[LinkedDrivers]:
    """Covariates that move together: groups of two to four that follow a
    hidden smooth, wandering or seasonal series, or hidden events, and
    sometimes each other or the target. In some groups the target responds to a
    hidden series, instead of to the covariates or as well. Add it to
    :func:`default_driver_pool`, whose covariates are independent.

    Args:
        weight (float): Weight of each of the four entries in the pool; other
            entries have 1 by default (default: 1).
    """
    from synforecast import generators as g

    events = [d for d in event_driver_pool() if _joins_events(d.series)]
    # Whatever happens on its own schedule follows nothing
    events = [d for d in events if "period" not in d.series.params]
    values = [DriverSpec(series=series) for series in default_driver_pool()]
    link = Link(
        share=(0.3, 0.95),
        edge_kinds=("linear", "saturating", "quadratic", "threshold", "vshape"),
        max_lag=6,
        p_adstock=0.25,
    )
    shared: dict[str, Any] = {
        "drivers": [*values, *events],
        "link": link,
        "n_drivers": (2, 4),
        "p_chain": 0.4,
        "n_causes": (1, 2),
        "n_hidden": (0, 1),
        "p_proxy": 0.2,
        "p_confounded": 0.2,
        "p_consequence": 0.2,
        "weight": weight,
    }
    smooth = (g.OrnsteinUhlenbeckGenerator, g.RandomWalkGenerator, g.SeasonalGenerator)
    return [
        *(
            LinkedDrivers(
                source=DriverSpec(series=GeneratorSpec(generator=s)), **shared
            )
            for s in smooth
        ),
        LinkedDrivers(
            source=DriverSpec(
                series=GeneratorSpec(generator=g.EventGenerator, support=BINARY),
                scale="unit",
            ),
            **shared,
        ),
    ]


def retail_regression(period: int = 7, **overrides: Any) -> RegressionSpec:
    """Sales driven by price and promotions, as a :class:`RegressionSpec`.

    Non-negative demand responds multiplicatively to a price (a higher price
    that lasts always lowers it, also net of a rebound), promotion flags of
    varying depth and recurring events, without interactions between them.
    A promotion usually shows in the price and in its flags at once
    (:class:`LinkedDrivers`), and some work better than others.
    Effects may anticipate a known event and rebound after it, closures stop
    sales, and most targets are observed as counts.

    Args:
        period (int): Steps of the shortest calendar cycle (default: 7, for
            daily data).
        **overrides: :class:`RegressionSpec` fields to replace.
    """
    from synforecast import generators as g

    if period < 2:
        raise ValueError("period must be at least 2")

    def event(
        sign: Literal[-1, 1] | None, support: Support = BINARY, **params: Any
    ) -> DriverSpec:
        series = GeneratorSpec(
            generator=g.EventGenerator, params=params, support=support
        )
        return DriverSpec(series=series, scale="unit", sign=sign)

    fields: dict[str, Any] = {
        "target_pool": [
            GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
            GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
            GeneratorSpec(generator=g.DailyActiveUsersGenerator, support=NONNEGATIVE),
        ],
        "driver_pool": [
            LinkedDrivers(
                source=DriverSpec(
                    series=GeneratorSpec(
                        generator=g.EventGenerator,
                        params={"active_share": (0.05, 0.3), "duration": (1.0, 7.0)},
                        support=BINARY,
                    )
                ),
                drivers=(
                    DriverSpec(
                        series=GeneratorSpec(
                            generator=g.PriceGenerator, support=_CENTS
                        ),
                        scale="relative",
                        sign=-1,
                    ),
                    event(1),
                    event(1, FRACTION, depth=(0.2, 1.0)),
                ),
                link=Link(share=(0.6, 1.0)),
                weight=2.0,
            ),
            event(None, period=4 * period, duration=(1.0, 3.0)),
            # Only the closure: a store has no known capacity
            constraint_driver_pool()[0],
        ],
        "response": Response(
            edge_kinds=("linear", "saturating"),
            max_lag=0,
            p_lead=0.15,
            max_lead=3,
            p_rebound=0.4,
            event_effect_std=(0.0, 0.6),
        ),
        "p_known_future": 0.9,
        "p_multiplicative": 1.0,
        "log_effect_std": (0.1, 0.7),
        "p_interaction": 0.0,
        "p_count": 0.7,
    }
    return RegressionSpec(**{**fields, **overrides})


def default_modulator_pool() -> list[GeneratorSpec]:
    """Hidden series behind time-varying coefficients: slow drifts and jumps."""
    from synforecast.generators import OrnsteinUhlenbeckGenerator, StepGenerator

    slow = {"theta": 0.02, "mu": 0.0, "sigma": 0.2, "dt": 1.0}
    return [
        GeneratorSpec(generator=OrnsteinUhlenbeckGenerator, params=slow),
        GeneratorSpec(generator=StepGenerator, params={"hold": (50.0, 500.0)}),
    ]


def _check_range(
    name: str, value: tuple[float, float], low: float, high: float
) -> None:
    lo, hi = value
    if not (low <= lo <= hi <= high):
        raise ValueError(f"{name} must satisfy {low} <= low <= high <= {high}")


class ForecastSpec(_Spec):
    """Known-future covariates that are forecasts, not the realized series.

    A model that is served weather or demand forecasts should be trained on
    them: their errors make a covariate less useful than its realized values
    suggest. Without a ``horizon`` on the prior, a forecast is an archive of
    forecasts at a fixed lead, with stationary AR(1) errors. With one, the
    errors after the forecast origin are those of a single forecast run: fresh,
    and growing with the lead time. The forecast replaces the emitted channel
    only; the target responds to the realized series.

    Used by ``forecast`` of :class:`RegressionSpec`, :class:`DriverSpec`,
    :class:`FixedRegressionSpec`, :class:`CoupledSpec` and :class:`EnergySpec`,
    and by ``target_forecast`` of :class:`RegressionSpec`. :class:`VARXSpec`
    has no forecasts: its oracle needs the realized regressors.

    Args:
        p (float): Probability that a covariate it can apply to is a forecast
            (default: 1).
        error (tuple[float, float]): Range of the error std relative to the
            std of the series on the calibration window, log-uniform
            (default: (0.05, 1)).
        persistence (tuple[float, float]): Range of the AR(1) coefficient of
            the errors (default: (0, 0.97)).
        growth (tuple[float, float]): Range of the growth of the error
            variance over the horizon: at its end the variance is
            ``1 + growth`` times that before the origin (default: (0, 4)).
        p_bias (float): Probability of a miscalibrated forecast, with a gain
            and an offset (default: 0.3).
        gain (tuple[float, float]): Range of the gain on the deviations from
            the mean (default: (0.8, 1.2)).
        offset (float): Std of the offset, relative to the std of the series
            (default: 0.3).

    Example:
        >>> weather = ForecastSpec(error=(0.1, 0.3), p_bias=0.0)
        >>> prior = GroupPrior(
        ...     mechanism=RegressionSpec(forecast=weather), horizon=(24, 24)
        ... )
    """

    p: float = Field(default=1.0, ge=0.0, le=1.0)
    error: tuple[float, float] = (0.05, 1.0)
    persistence: tuple[float, float] = (0.0, 0.97)
    growth: tuple[float, float] = (0.0, 4.0)
    p_bias: float = Field(default=0.3, ge=0.0, le=1.0)
    gain: tuple[float, float] = (0.8, 1.2)
    offset: float = Field(default=0.3, ge=0.0)

    @model_validator(mode="after")
    def _check(self) -> ForecastSpec:
        for name in ("error", "gain"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise ValueError(f"{name} must satisfy 0 < low <= high")
        _check_range("persistence", self.persistence, 0.0, 0.99)
        _check_range("growth", self.growth, 0.0, np.inf)
        return self


class Response(_Spec):
    """How a target responds to a covariate: the prior of one main edge.

    A covariate that informs the target gets one edge of a sampled kind and
    lag (see :class:`Term`), which may be spread over time, oscillate,
    anticipate the covariate, rebound, or change in strength.

    Args:
        edge_kinds (list[str]): Edge kinds (default: all but ``'vshape'`` and
            ``'difference'``).
        max_lag (int): Largest lag (default: 64).
        p_adstock (float): Probability of a geometric distributed lag
            (default: 0.25).
        adstock_decay (tuple[float, float]): Range of its decay (default:
            (0.3, 0.9)).
        p_lead (float): Probability that the target anticipates a
            known-future covariate, instead of lagging it (default: 0).
        max_lead (int): Largest lead in steps; at least 1 with ``p_lead``
            (default: 0).
        p_oscillation (float): Probability that a distributed lag oscillates,
            damped (default: 0).
        oscillation_period (tuple[float, float]): Range of its period in
            steps, log-uniform, at least 2 (default: (6, 48)).
        p_rebound (float): Probability of an opposite rebound after the effect
            (default: 0).
        rebound (tuple[float, float]): Range of its size relative to the
            effect (default: (0.1, 0.5)).
        p_modulation (float): Probability that a hidden series moves the
            coefficient over time (default: 0).
        modulation_depth (tuple[float, float]): Range of its relative
            amplitude, in [0, 1] (default: (0.3, 1)).
        modulator_pool (list[GeneratorSpec]): The hidden series (default:
            :func:`default_modulator_pool`).
        event_effect_std (tuple[float, float]): Range of the std of the log
            size of an event's effect, whose mean over events is that of the
            covariate: one promotion works better than another, for reasons no
            covariate shows. Only for drivers with ``scale='unit'``, whose
            events last as long as they are not zero (default: (0, 0), every
            event has the same effect).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"event_effect_std"})

    kind: Literal["response"] = "response"
    edge_kinds: tuple[EdgeKind, ...] = _EDGE_KINDS
    max_lag: int = Field(default=64, ge=0)
    p_adstock: float = Field(default=0.25, ge=0.0, le=1.0)
    adstock_decay: tuple[float, float] = (0.3, 0.9)
    p_lead: float = Field(default=0.0, ge=0.0, le=1.0)
    max_lead: int = Field(default=0, ge=0)
    p_oscillation: float = Field(default=0.0, ge=0.0, le=1.0)
    oscillation_period: tuple[float, float] = (6.0, 48.0)
    p_rebound: float = Field(default=0.0, ge=0.0, le=1.0)
    rebound: tuple[float, float] = (0.1, 0.5)
    p_modulation: float = Field(default=0.0, ge=0.0, le=1.0)
    modulation_depth: tuple[float, float] = (0.3, 1.0)
    modulator_pool: tuple[GeneratorSpec, ...] = Field(
        default_factory=lambda: tuple(default_modulator_pool())
    )
    event_effect_std: tuple[float, float] = (0.0, 0.0)

    @model_validator(mode="after")
    def _check(self) -> Response:
        if not self.edge_kinds or not self.modulator_pool:
            raise ValueError("edge_kinds and modulator_pool must not be empty")
        if self.p_lead > 0 and self.max_lead < 1:
            raise ValueError("p_lead needs max_lead >= 1")
        _check_range("adstock_decay", self.adstock_decay, 0.0, 0.99)
        _check_range("oscillation_period", self.oscillation_period, 2.0, np.inf)
        _check_range("rebound", self.rebound, 0.0, 1.0)
        _check_range("modulation_depth", self.modulation_depth, 0.0, 1.0)
        _check_range("event_effect_std", self.event_effect_std, 0.0, 3.0)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag any term can read."""
        extra = int("difference" in self.edge_kinds) + int(self.p_rebound > 0)
        return self.max_lag + extra

    @property
    def largest_lead(self) -> int:
        """Largest lead any term can read."""
        return self.max_lead if self.p_lead > 0 else 0


class Closure(_Spec):
    """A covariate that shuts the target down while it is above zero.

    Args:
        level (tuple[float, float]): Range of the share of the target that is
            left while closed, in [0, 1] (default: (0, 0.3)).
    """

    kind: Literal["closure"] = "closure"
    level: tuple[float, float] = (0.0, 0.3)

    @model_validator(mode="after")
    def _check(self) -> Closure:
        _check_range("level", self.level, 0.0, 1.0)
        return self


class Capacity(_Spec):
    """A covariate that caps a non-negative target. Other targets draw no
    covariate with this response.

    Args:
        ratio (tuple[float, float]): Range of the mean capacity relative to
            the mean target (default: (0.6, 1.6)).
        p_backlog (float): Probability that demand above the capacity waits
            instead of being lost, so that the target stays at its capacity
            after a peak (default: 0).
        backlog (tuple[float, float]): Range of the share that waits from one
            step to the next (default: (0.5, 1)).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"p_backlog", "backlog"})

    kind: Literal["capacity"] = "capacity"
    ratio: tuple[float, float] = (0.6, 1.6)
    p_backlog: float = Field(default=0.0, ge=0.0, le=1.0)
    backlog: tuple[float, float] = (0.5, 1.0)

    @model_validator(mode="after")
    def _check(self) -> Capacity:
        lo, hi = self.ratio
        if not 0 < lo <= hi:
            raise ValueError("ratio must satisfy 0 < low <= high")
        _check_range("backlog", self.backlog, 0.0, 1.0)
        return self


class Link(_Spec):
    """How a covariate follows its cause, or causes: the prior of the links of
    :class:`LinkedDrivers`.

    The covariate keeps dynamics of its own, and a ``share`` of it comes from
    its cause. What that means depends on the covariate:

    - A covariate drawn by an :class:`~synforecast.generators.EventGenerator`
      or :class:`~synforecast.generators.PriceGenerator` takes part in that
      share of the events of its cause: the flag is on, or the price is
      discounted. Its own settings for when events happen (share, duration,
      period) are not used. If the cause is not a series of events itself,
      its highest values are the events (``event_share``), or its lowest for a
      price.
    - Any other covariate gets that share of its variance from its cause, which
      enters through a sampled edge kind, lag and direction, as in
      :class:`Response`. The covariate keeps its own level, variance and
      support. Non-negative covariates without an upper bound follow in logs
      and keep their own zeros.

    A covariate with several causes takes part in the events of all of them, or
    gets the share from a sum of its causes with random weights.

    A random walk as the cause of stationary covariates makes them
    cointegrated.

    The scale of a cause, and how high its events are, come from the steps
    before the forecast origin, or from all steps in a prior without a
    ``horizon``.

    Args:
        share (tuple[float, float]): Range of the share of the covariate, of
            its events or its variance, that comes from the cause. At (1, 1)
            covariates with the same cause cannot be told apart by when their
            events happen (default: (0.3, 0.9)).
        edge_kinds (list[str]): How the cause enters; events only enter
            linearly (default: ``'linear'`` and ``'saturating'``).
        max_lag (int): Largest lag behind the cause (default: 0).
        p_adstock (float): Probability that the cause is spread over time by a
            geometric distributed lag (default: 0).
        adstock_decay (tuple[float, float]): Range of its decay (default:
            (0.3, 0.9)).
        sign (int | None): Direction, 1 or -1; None draws it. Covariates that
            take part in given events have none (default: None).
        event_share (tuple[float, float]): Range of the share of steps that
            count as events of a cause that is not a series of events. A cause
            that stays at its highest value for longer has all of those steps
            as events (default: (0.05, 0.3)).
    """

    share: tuple[float, float] = (0.3, 0.9)
    edge_kinds: tuple[EdgeKind, ...] = ("linear", "saturating")
    max_lag: int = Field(default=0, ge=0)
    p_adstock: float = Field(default=0.0, ge=0.0, le=1.0)
    adstock_decay: tuple[float, float] = (0.3, 0.9)
    sign: Literal[-1, 1] | None = None
    event_share: tuple[float, float] = (0.05, 0.3)

    @model_validator(mode="after")
    def _check(self) -> Link:
        if not self.edge_kinds:
            raise ValueError("edge_kinds must not be empty")
        _check_range("share", self.share, 0.0, 1.0)
        _check_range("adstock_decay", self.adstock_decay, 0.0, 0.99)
        _check_range("event_share", self.event_share, 0.0, 1.0)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag the link can read."""
        return self.max_lag + int("difference" in self.edge_kinds)


class DriverSpec(_Spec):
    """A covariate of :class:`RegressionSpec`: its series, how the target
    responds to it, and how it is observed.

    ``response``, ``p_known_future`` and ``forecast`` default to those of the
    :class:`RegressionSpec`, so a pool can hold bare :class:`GeneratorSpec`
    entries, which are drivers with every default. A driver can be drawn as a
    distractor too, whatever its response: a closure flag, say, that the
    target ignores.

    Args:
        series (GeneratorSpec): Dynamics of the covariate.
        response (Response | Closure | Capacity | None): How the target
            responds when the covariate is informative; None takes the
            mechanism's (default: None).
        scale (str): How the covariate enters its effect. ``'window'``
            standardizes it on the calibration window. Sparse covariates have
            no usable window statistics, so ``'unit'`` takes the values as
            they are (event flags) and ``'relative'`` takes relative
            deviations from the calibration-window mean, 20% being one unit
            (prices). One unit of these has the effect one standard deviation
            of a calibrated effect has; they get the linear and saturating
            kinds of ``edge_kinds``, or linear if it has neither
            (default: 'window').
        sign (int | None): Direction of the effect, 1 or -1, e.g. -1 for a
            price; None draws it. A covariate with a sign takes no part in
            interactions, which could turn its effect around (default: None).
        p_known_future (float | None): Probability that the covariate is known
            in the future; None takes the mechanism's (default: None).
        forecast (ForecastSpec | None): Forecasts of the covariate where it is
            known in the future. None takes the mechanism's, unless the
            covariate has another ``scale`` than ``'window'`` or is a closure
            or capacity: those are set in advance (default: None).
        weight (float): Chance of being drawn relative to the other entries of
            the pool (default: 1).
        link (Link | None): How the covariate follows its cause, as one of
            the drivers of :class:`LinkedDrivers`, whose ``link`` None takes
            (default: None).

    Example:
        >>> from synforecast.generators import PriceGenerator
        >>> price = DriverSpec(
        ...     series=GeneratorSpec(generator=PriceGenerator, support="nonnegative"),
        ...     response=Response(max_lag=0, p_rebound=0.4),
        ...     scale="relative",
        ...     sign=-1,
        ... )
        >>> prior = GroupPrior(mechanism=RegressionSpec(driver_pool=[price]))
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {
            "response",
            "scale",
            "sign",
            "p_known_future",
            "forecast",
            "weight",
            "link",
        }
    )

    series: GeneratorSpec
    response: Annotated[
        Response | Closure | Capacity | None, Field(discriminator="kind")
    ] = None
    scale: DriverScale = "window"
    sign: Literal[-1, 1] | None = None
    p_known_future: float | None = Field(default=None, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = None
    weight: float = Field(default=1.0, gt=0.0)
    link: Link | None = None

    @model_validator(mode="after")
    def _check(self) -> DriverSpec:
        if isinstance(self.response, (Closure, Capacity)) and (
            self.scale != "window" or self.sign is not None
        ):
            raise ValueError("a closure or capacity takes no scale and no sign")
        if isinstance(self.response, Capacity) and not self.series.support.nonnegative:
            raise ValueError("a capacity needs a series with a non-negative support")
        if (
            isinstance(self.response, Response)
            and self.response.event_effect_std[1] > 0
            and self.scale != "unit"
        ):
            raise ValueError("event_effect_std needs scale='unit'")
        return self


class LinkedDrivers(_Spec):
    """Covariates that move together because they have a cause in common, or
    cause each other: an entry of the ``driver_pool`` of
    :class:`RegressionSpec` that holds several.

    Real covariates are rarely independent. A promotion lowers the price,
    switches on a flag and is advertised; warm weather moves the irradiance,
    the humidity and the ice cream campaign. A model has to learn how to divide
    an effect between covariates that move together, and that a covariate may
    predict the target without causing anything.

    A group draws one hidden ``source``, and every driver follows it as its
    :class:`Link` says. With probability ``p_chain`` a driver follows an
    earlier driver instead, so that causes pass through covariates, and with
    ``n_causes`` it follows several of them. Some drivers can stay hidden
    (``n_hidden``): the next driver follows them, and nothing shows what it
    passes on. Apart from that the drivers are ordinary covariates, each with
    its own response and role, informative or not.

    The target can respond to a hidden series too, the source or a hidden
    driver, in groups where any of the drivers would be informative:

    - With probability ``p_proxy`` it responds to the hidden series instead of
      to the drivers. They are then proxies: noisy views of the real cause,
      which help to predict the target and have no effect of their own.
    - With probability ``p_confounded`` it responds to the hidden series and to
      the informative drivers. That confounds their effects: a holiday raises
      demand, and also brings a discount that raises it further.

    The target can also be a cause. With probability ``p_consequence`` a driver
    that is not informative follows the target, as returns follow sales, or
    follows it through another driver. It moves with the observed target, but
    has no effect on it. Such a driver is past-only unless it has a
    ``p_known_future`` of its own; then its future reveals that of the target.
    Groups in which the target responds to nothing have no consequences either.

    The entry fills one slot of the group per driver, in random order and until
    the covariates of the group are complete, so a group may hold some of them
    only.

    Args:
        source (DriverSpec | GeneratorSpec): The hidden cause. An
            :class:`~synforecast.generators.EventGenerator`, or a series with a
            binary support, is a series of events, which last as long as it is
            not zero. ``response``, ``scale`` and ``sign`` say how the target
            responds to it (``p_proxy``, ``p_confounded``).
        drivers (list[DriverSpec | GeneratorSpec]): The covariates, without a
            ``weight``. One with a binary support needs an ``EventGenerator``.
        link (Link): How the drivers without their own ``link`` follow their
            cause (default: ``Link()``).
        n_drivers (tuple[int, int] | None): Inclusive range of the number of
            drivers a group draws from ``drivers``; None takes all
            (default: None).
        n_hidden (tuple[int, int]): Inclusive range of the number of further
            drivers that stay hidden (default: (0, 0)).
        p_chain (float): Probability that a driver follows an earlier driver
            of the entry rather than the source (default: 0).
        n_causes (tuple[int, int]): Inclusive range of the number of causes of
            a driver: its first one, and others among the source and the
            earlier drivers, as far as there are (default: (1, 1)).
        p_proxy (float): Probability that the target responds to a hidden
            series instead of to the drivers (default: 0).
        p_confounded (float): Probability that the target responds to a hidden
            series as well as to the drivers; at most ``1 - p_proxy``
            (default: 0).
        p_consequence (float): Probability that a driver that is not
            informative follows the target (default: 0).
        weight (float): Chance of being drawn relative to the other entries of
            the pool (default: 1).

    Example:
        >>> from synforecast.generators import EventGenerator, PriceGenerator
        >>> price = GeneratorSpec(generator=PriceGenerator, support="nonnegative")
        >>> flag = GeneratorSpec(generator=EventGenerator, support="binary")
        >>> promotion = LinkedDrivers(
        ...     source=flag,
        ...     drivers=[
        ...         DriverSpec(series=price, scale="relative", sign=-1),
        ...         DriverSpec(series=flag, scale="unit", sign=1),
        ...     ],
        ...     link=Link(share=(0.6, 1.0)),
        ... )
        >>> prior = GroupPrior(mechanism=RegressionSpec(driver_pool=[promotion]))
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {
            "link",
            "n_drivers",
            "n_hidden",
            "p_chain",
            "n_causes",
            "p_proxy",
            "p_confounded",
            "p_consequence",
            "weight",
        }
    )

    source: DriverSpec
    drivers: tuple[DriverSpec, ...] = Field(min_length=2)
    link: Link = Field(default_factory=Link)
    n_drivers: tuple[int, int] | None = None
    n_hidden: tuple[int, int] = (0, 0)
    p_chain: float = Field(default=0.0, ge=0.0, le=1.0)
    n_causes: tuple[int, int] = (1, 1)
    p_proxy: float = Field(default=0.0, ge=0.0, le=1.0)
    p_confounded: float = Field(default=0.0, ge=0.0, le=1.0)
    p_consequence: float = Field(default=0.0, ge=0.0, le=1.0)
    weight: float = Field(default=1.0, gt=0.0)

    @field_validator("source", mode="before")
    @classmethod
    def _wrap_source(cls, source: Any) -> Any:
        return _as_drivers((source,))[0]

    @field_validator("drivers", mode="before")
    @classmethod
    def _wrap_series(cls, drivers: Any) -> Any:
        return _as_drivers(drivers)

    @model_validator(mode="after")
    def _check(self) -> LinkedDrivers:
        source = self.source
        if isinstance(source.response, Capacity):
            raise ValueError("the source cannot be a capacity")
        for name in ("p_known_future", "forecast", "link"):
            if getattr(source, name) is not None:
                raise ValueError(f"the source is hidden and takes no {name}")
        for driver in (source, *self.drivers):
            if driver.weight != 1.0:
                raise ValueError("set the weight on LinkedDrivers, not on its drivers")
        for driver in self.drivers:
            if driver.series.support == BINARY and not _joins_events(driver.series):
                raise ValueError(
                    "a linked driver with a binary support needs an "
                    f"EventGenerator, got {driver.series.name}"
                )
        if self.p_proxy + self.p_confounded > 1.0:
            raise ValueError("p_proxy and p_confounded must not exceed 1 together")
        if not 1 <= self.n_causes[0] <= self.n_causes[1]:
            raise ValueError("n_causes must satisfy 1 <= low <= high")
        if self.n_drivers is not None:
            lo, hi = self.n_drivers
            if not 1 <= lo <= hi <= len(self.drivers):
                raise ValueError(
                    "n_drivers must satisfy 1 <= low <= high <= the number of drivers"
                )
        shown = 1 if self.n_drivers is None else self.n_drivers[1]
        lo, hi = self.n_hidden
        if not 0 <= lo <= hi <= len(self.drivers) - shown:
            raise ValueError(
                "n_hidden must satisfy 0 <= low <= high <= the drivers that are left"
            )
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag behind the source, over a chain of drivers."""
        hidden = self.n_hidden[1]
        steps = 1
        if self._chains:
            steps = len(self.drivers) - hidden
            if self.n_drivers is not None:
                steps = min(steps, self.n_drivers[1])
        return (steps + hidden) * self._link_lag

    @property
    def largest_lag_behind_target(self) -> int:
        """Largest lag of a driver behind the target, over a chain of drivers."""
        if self.p_consequence == 0:
            return 0
        steps = 1
        if self._chains:
            # A driver that stays hidden never follows the target
            steps = len(self.drivers) - self.n_hidden[0]
            if self.n_drivers is not None:
                steps = min(steps, self.n_drivers[1])
        return steps * self._link_lag

    @property
    def _chains(self) -> bool:
        return self.p_chain > 0 or self.n_causes[1] > 1

    @property
    def _link_lag(self) -> int:
        return max((d.link or self.link).largest_lag for d in self.drivers)


@cache
def _event_generators() -> tuple[type[BaseGenerator], type[BaseGenerator]]:
    from synforecast.generators import EventGenerator, PriceGenerator

    return EventGenerator, PriceGenerator


def _joins_events(series: GeneratorSpec) -> bool:
    """Whether the series can take part in given events."""
    return series.generator in _event_generators()


def _as_drivers(entries: Any) -> Any:
    """``entries`` with bare generator specs made drivers with every default."""
    if not isinstance(entries, (list, tuple)):
        return entries
    return tuple(
        DriverSpec(series=entry) if isinstance(entry, GeneratorSpec) else entry
        for entry in entries
    )


class RegressionSpec(_Spec):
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
    can still help to predict the target when it is linked to one that is, or
    to a hidden cause of the target. The recipe marks the latter as ``proxy``,
    informative covariates with such a cause as ``confounded``, and covariates
    that the target causes as ``consequence``.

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
            forecasts of their driver (default: None).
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
            as Poisson or negative-binomial counts (default: 0).
        count_mean (tuple[float, float]): Range of the mean count on the
            calibration window, log-uniform (default: (0.5, 50)). A group
            whose effect leaves almost no demand there is redrawn.
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {"forecast", "target_forecast", "p_count", "count_mean"}
    )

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

    @field_validator("driver_pool", mode="before")
    @classmethod
    def _wrap_series(cls, pool: Any) -> Any:
        return _as_drivers(pool)

    @model_validator(mode="after")
    def _check(self) -> RegressionSpec:
        if not self.target_pool or not self.driver_pool:
            raise ValueError("target_pool and driver_pool must not be empty")
        if any(entry.link is not None for entry in self._unlinked):
            raise ValueError("only the drivers of LinkedDrivers take a link")
        c_lo, c_hi = self.n_covariates
        if not 0 <= c_lo <= c_hi:
            raise ValueError("n_covariates must satisfy 0 <= low <= high")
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

    def response_of(self, driver: DriverSpec) -> Response | Closure | Capacity:
        """The response to ``driver``: its own, or the mechanism's."""
        return self.response if driver.response is None else driver.response

    @cached_property
    def _linked(self) -> tuple[LinkedDrivers, ...]:
        return tuple(e for e in self.driver_pool if isinstance(e, LinkedDrivers))

    @cached_property
    def _unlinked(self) -> tuple[DriverSpec, ...]:
        return tuple(e for e in self.driver_pool if isinstance(e, DriverSpec))

    @cached_property
    def _drivers(self) -> tuple[DriverSpec, ...]:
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
    ) -> dict[bool, tuple[tuple[DriverSpec | LinkedDrivers, ...], np.ndarray]]:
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
            out[nonnegative] = (pool, np.cumsum([entry.weight for entry in pool]))
        return out


class FixedRegressionSpec(_Spec):
    """A fully specified regression: explicit drivers, terms and noise.

    The target is

        y[t] = target_ar * y[t-1] + intercept + base[t] + sum(terms)[t] + noise[t]

    on the raw (unstandardized) driver values, with ``base = 0`` when
    ``target`` is None and Gaussian ``noise`` of std ``noise_std``. Used for
    probes and controlled experiments. Rules (``switch``, ``capacity``) act on
    ``y`` in its own units, with 0 as the rest level. ``n_distractors`` extra covariates are
    drawn from the driver specs in turn and enter no term. All covariates get
    the same ``role``.

    Args:
        drivers (list[GeneratorSpec]): Informative drivers; terms index them.
        terms (list[Term]): Effect terms.
        intercept (float): Constant (default: 0).
        noise_std (float): Std of additive Gaussian noise (default: 0).
        target_ar (float): Target AR(1) coefficient in [0, 1) (default: 0).
        target (GeneratorSpec | None): Target base dynamics, or None for a
            zero base (default: None).
        n_distractors (int): Uninformative covariates (default: 0).
        role (str): Role of every covariate, 'future' or 'past'
            (default: 'future').
        forecast (ForecastSpec | None): Known-future covariates that are
            forecasts of their driver; needs ``role='future'`` (default: None).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"forecast"})

    kind: Literal["fixed"] = "fixed"
    drivers: tuple[GeneratorSpec, ...]
    terms: tuple[Term, ...]
    intercept: float = 0.0
    noise_std: float = Field(default=0.0, ge=0.0)
    target_ar: float = Field(default=0.0, ge=0.0, lt=1.0)
    target: GeneratorSpec | None = None
    n_distractors: int = Field(default=0, ge=0)
    role: Role = "future"
    forecast: ForecastSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> FixedRegressionSpec:
        if not self.drivers:
            raise ValueError("drivers must not be empty")
        if self.forecast is not None and self.role != "future":
            raise ValueError("forecast needs role='future'")
        for term in self.terms:
            if max(term.drivers()) >= len(self.drivers):
                raise ValueError("a term references a driver that does not exist")
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag any term reads."""
        return max((t.max_lag for t in self.terms), default=0)

    @property
    def largest_lead(self) -> int:
        """Largest lead any term reads."""
        return max((t.lead for t in self.terms), default=0)

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        return [*self.drivers, *([self.target] if self.target else [])]


class CoupledSpec(_Spec):
    """Related channels from one base generator, coupled cotemporaneously
    and by lead-lag (a Chronos-2-style multivariatizer).

    Per group, one spec from ``base_pool`` draws every channel. Channels are
    standardized with calibration-window statistics, coupled, then restored
    to each channel's calibration-window level and scale:

    - ``"mixing"``: channels become linear combinations ``L @ z`` where ``L``
      is the Cholesky factor of a random correlation target
      ``C = (1 - s) I + s Q`` (``Q`` the correlation matrix of a random
      Gaussian Gram matrix, ``s`` the mixing strength). ``C`` is the
      intended correlation for independent unit-variance inputs; shared
      trends or seasonality, finite windows, later lead-lag and log-space
      mapping make the emitted correlations differ.
    - ``"leadlag"``: with probability ``p_leadlag`` (at least once), a
      channel becomes ``sign * z_src[t - lag] + sigma * eps`` of an earlier
      channel. Lags read the burn-in, so nothing wraps around; the prior's
      ``burn_in`` must exceed the longest possible chain of lags,
      ``(n_channels[1] - 1) * lag_range[1]``.

    Positive base specs are coupled in log space and mapped back with
    ``exp``: each channel keeps exactly its own zeros (occurrence stays the
    channel's own) while the sizes of its positive values are coupled. Zeros
    enter the coupling at the channel's calibration-window mean log size.

    With ``targets='all'`` every channel is a target (multivariate
    forecasting). With ``targets='one'`` one random channel is the target and
    the others are covariates, known in the future with probability
    ``p_known_future``. A covariate whose lead-lag chain passes through the
    target is a lagged copy of it; its recipe entry has
    ``derived_from_target``. With ``targets='followers'`` the leaders are the
    covariates: channels some other channel follows and that follow none
    themselves, known in the future with probability ``p_known_future``; every
    other channel is a target.
    Coupling makes channels related, not causally informative.

    The recipe follows Chronos-2 (Ansari et al., 2025,
    https://arxiv.org/abs/2510.15821); the mixing construction, lag ranges
    and calibration are SynForecast's own design rather than a reproduction
    of the reference code.

    Args:
        base_pool (list[GeneratorSpec]): Base dynamics, one spec per group
            (default: :func:`default_target_pool`).
        n_channels (tuple[int, int]): Inclusive range of channels
            (default: (2, 6)).
        couplings (list[str]): Subset of ['mixing', 'leadlag'], applied in
            that order (default: both).
        mixing_strength (tuple[float, float]): Range of the mixing strength in
            [0, 1) (default: (0.2, 0.9)).
        lag_range (tuple[int, int]): Inclusive range of lead-lag offsets
            (default: (1, 24)).
        noise_scale (tuple[float, float]): Range of the lead-lag noise std,
            relative to unit-variance channels (default: (0.02, 0.2)).
        p_leadlag (float): Probability that a non-first channel becomes a
            lead-lag copy (default: 0.5).
        targets (str): 'all', 'one' or 'followers', which needs the
            'leadlag' coupling (default: 'all').
        p_known_future (float): Probability that a covariate is known in the
            future under ``targets='one'`` and ``'followers'`` (default: 0.5).
        forecast (ForecastSpec | None): Known-future covariates that are
            forecasts of their channel; needs covariates, so not
            ``targets='all'`` (default: None).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"forecast"})

    kind: Literal["coupled"] = "coupled"
    base_pool: tuple[GeneratorSpec, ...] = Field(
        default_factory=lambda: tuple(default_target_pool())
    )
    n_channels: tuple[int, int] = (2, 6)
    couplings: tuple[Literal["mixing", "leadlag"], ...] = ("mixing", "leadlag")
    mixing_strength: tuple[float, float] = (0.2, 0.9)
    lag_range: tuple[int, int] = (1, 24)
    noise_scale: tuple[float, float] = (0.02, 0.2)
    p_leadlag: float = Field(default=0.5, ge=0.0, le=1.0)
    targets: Literal["all", "one", "followers"] = "all"
    p_known_future: float = Field(default=0.5, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> CoupledSpec:
        if not self.base_pool:
            raise ValueError("base_pool must not be empty")
        if not self.couplings:
            raise ValueError("couplings must not be empty")
        if self.targets == "followers" and "leadlag" not in self.couplings:
            raise ValueError("targets='followers' needs the 'leadlag' coupling")
        if self.forecast is not None and self.targets == "all":
            raise ValueError("forecast needs targets='one' or 'followers'")
        lo, hi = self.n_channels
        if not 1 <= lo <= hi:
            raise ValueError("n_channels must satisfy 1 <= low <= high")
        _check_range("mixing_strength", self.mixing_strength, 0.0, 0.99)
        lag_lo, lag_hi = self.lag_range
        if not 1 <= lag_lo <= lag_hi:
            raise ValueError("lag_range must satisfy 1 <= low <= high")
        n_lo, n_hi = self.noise_scale
        if not 0 < n_lo <= n_hi:
            raise ValueError("noise_scale must satisfy 0 < low <= high")
        return self

    @property
    def largest_lag(self) -> int:
        """Largest accumulated lead-lag offset: a lead-lag source can itself be
        a lead-lag copy, so chains reach ``(n_channels - 1) * max lag``."""
        if "leadlag" not in self.couplings:
            return 0
        return (self.n_channels[1] - 1) * self.lag_range[1]

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        return list(self.base_pool)


class VARXSpec(_Spec):
    """A linear VAR panel of several targets driven by regressors with known
    effects, for benchmarking forecasters that use regressors.

    With ``N`` targets, ``p`` lags and ``S`` shared, ``F`` future-known and
    ``H`` past-only regressors::

        y[t] = intercept + sum_l A_l @ y[t - 1 - l]
               + B_shared @ shared[t]
               + sum_k B_future[k] @ future[t, :, k]
               + sum_k B_past[k] @ past[t - 1, :, k] + e[t]

    Every regressor is a unit-variance AR(1) with coefficient
    ``exog_persistence``. Shared regressors (one channel each, role
    'future') move every target, such as a promotion calendar; future-known
    regressors (one channel per target, role 'future') move their own target
    and, with ``exog_cross_scale > 0``, the others, such as a plan or price;
    past-only regressors (one channel per target, role 'past') move it one
    period later, such as an order book. ``e`` has covariance
    ``innovation_covariance`` (default: identity).

    Lag matrices are random with ``cross_structure`` ``'dense'``,
    ``'sparse'`` (each off-diagonal entry nonzero with probability
    ``sparsity``) or ``'clusters'`` (each target responds to its own lag and
    to the lagged mean of each of ``n_clusters`` contiguous clusters), and
    are rescaled to a stable process; ``coef_matrices`` overrides them.
    :meth:`VARXTruth.from_recipe` rebuilds the process of a group and its
    oracle forecast.

    Args:
        n_targets (tuple[int, int]): Inclusive range of targets
            (default: (2, 6)).
        lag_order (int): VAR lag order (default: 1).
        n_shared (int): Shared regressors (default: 0).
        n_future (int): Future-known regressors per target (default: 1).
        n_past (int): Past-only regressors per target (default: 0).
        exog_persistence (float): AR(1) coefficient of every regressor in
            [0, 1) (default: 0.5).
        exog_scale (float): Std of the shared effects and of a regressor's
            effect on its own target (default: 1.0).
        exog_cross_scale (float): Std of the total effect of the other
            targets' regressors on one target (default: 0.0).
        cross_structure (str): 'dense', 'sparse' or 'clusters'
            (default: 'dense').
        sparsity (float): Nonzero share of off-diagonal lags under 'sparse'
            (default: 0.1).
        n_clusters (int | None): Contiguous target clusters; required for
            'clusters' (default: None).
        coef_matrices (list | None): Fixed, stable lag matrices of shape
            ``(lag_order, N, N)``; ``n_targets`` must be ``(N, N)``
            (default: None).
        intercept (list[float] | None): Intercept of length ``N``;
            ``n_targets`` must be ``(N, N)`` (default: zeros).
        innovation_covariance (list | None): Symmetric positive-definite
            ``(N, N)`` innovation covariance; ``n_targets`` must be ``(N, N)``
            (default: identity).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["varx"] = "varx"
    n_targets: tuple[int, int] = (2, 6)
    lag_order: int = Field(default=1, ge=1)
    n_shared: int = Field(default=0, ge=0)
    n_future: int = Field(default=1, ge=0)
    n_past: int = Field(default=0, ge=0)
    exog_persistence: float = Field(default=0.5, ge=0.0, lt=1.0)
    exog_scale: float = Field(default=1.0, ge=0.0)
    exog_cross_scale: float = Field(default=0.0, ge=0.0)
    cross_structure: Literal["dense", "sparse", "clusters"] = "dense"
    sparsity: float = Field(default=0.1, gt=0.0, le=1.0)
    n_clusters: int | None = Field(default=None, ge=1)
    coef_matrices: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    intercept: tuple[float, ...] | None = None
    innovation_covariance: tuple[tuple[float, ...], ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> VARXSpec:
        lo, hi = self.n_targets
        if not 1 <= lo <= hi:
            raise ValueError("n_targets must satisfy 1 <= low <= high")
        if self.cross_structure == "clusters" and self.n_clusters is None:
            raise ValueError("cross_structure='clusters' requires n_clusters")
        if self.n_clusters is not None and self.n_clusters > lo:
            raise ValueError("n_clusters exceeds the smallest target count")
        fixed = {
            "coef_matrices": None
            if not self.coef_matrices
            else len(self.coef_matrices[0]),
            "intercept": None if self.intercept is None else len(self.intercept),
            "innovation_covariance": None
            if self.innovation_covariance is None
            else len(self.innovation_covariance),
        }
        for name, size in fixed.items():
            if size is not None and (lo, hi) != (size, size):
                raise ValueError(f"{name} fixes n_targets to ({size}, {size})")
        if self.coef_matrices is not None:
            mats = np.asarray(self.coef_matrices, dtype=np.float64)
            if mats.shape != (self.lag_order, lo, lo):
                raise ValueError(
                    f"coef_matrices must have shape (lag_order, N, N) = "
                    f"({self.lag_order}, {lo}, {lo}), got {mats.shape}"
                )
            if not np.isfinite(mats).all():
                raise ValueError("coef_matrices must be finite")
            if companion_spectral_radius(list(mats)) >= 1.0:
                raise ValueError("coef_matrices define an unstable VAR")
        if self.intercept is not None and not np.isfinite(self.intercept).all():
            raise ValueError("intercept must be finite")
        if self.innovation_covariance is not None:
            validate_covariance(self.innovation_covariance, lo)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag of the process."""
        return self.lag_order

    def generator_specs(self) -> list[GeneratorSpec]:
        """VARX draws no generator series."""
        return []


class EnergySpec(_Spec):
    """Load, solar, wind power or price driven by latent weather.

    Per group, one site's cloud cover, temperature and wind are drawn as
    latent processes on the prior's calendar, and one target responds to them:

    - ``"load"``: a workday/weekend demand profile raised by heating and
      cooling degrees with thermal inertia, sometimes net of embedded solar;
    - ``"solar"``: photovoltaic output with temperature losses and clipping;
    - ``"wind"``: a power curve with cut-in, rated and cut-out speeds;
    - ``"price"``: a convex supply curve on load net of wind and solar.

    A covariate known in the future is a *forecast*; one that is not
    (probability ``1 - p_known_future``) is the past-only measurement. One
    forecast system (:class:`ForecastSpec`) covers the group: errors enter the latent weather, and
    derived covariates (irradiance, wind speed, the load and renewables
    forecasts of a price group) follow from the forecast weather, so they are
    consistent with each other. With a ``horizon`` on the prior, errors after
    the origin are fresh and grow with the lead time. Distractors are weather
    of an unrelated site.

    Hours and weekdays follow the prior's timestamps, read as UTC and moved to
    the site's own whole-hour offset. The position in the year is drawn per
    group, since every group starts at the prior's ``start_datetime``. The
    prior needs a fixed sub-daily frequency that divides a day.

    Args:
        targets (list[str]): Target kinds, equally likely (default: all).
        n_covariates (tuple[int, int]): Inclusive range of the covariates of
            the target's own site, capped at the kinds a target has (load
            four, solar and price three, wind two); the first one always
            enters the target's response (default: (1, 3)).
        n_distractors (tuple[int, int]): Inclusive range of the covariates of
            an unrelated site (default: (0, 1)).
        p_known_future (float): Probability that a covariate is known in the
            future (default: 0.9).
        forecast (ForecastSpec | None): The group's forecast system. Its ``p``
            is per group; without forecasts, known-future covariates are the
            realized weather (default: ``ForecastSpec(error=(0.05, 0.6))``).
        noise (tuple[float, float]): Range of the target noise relative to its
            level (load, solar, wind) or std (price) (default: (0.005, 0.05)).
        log10_scale (tuple[float, float]): Range of the log10 unit of load,
            solar and wind targets (default: (0, 4)).
    """

    kind: Literal["energy"] = "energy"
    targets: tuple[EnergyTarget, ...] = get_args(EnergyTarget)
    n_covariates: tuple[int, int] = (1, 3)
    n_distractors: tuple[int, int] = (0, 1)
    p_known_future: float = Field(default=0.9, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = ForecastSpec(error=(0.05, 0.6))
    noise: tuple[float, float] = (0.005, 0.05)
    log10_scale: tuple[float, float] = (0.0, 4.0)

    @model_validator(mode="after")
    def _check(self) -> EnergySpec:
        if not self.targets:
            raise ValueError("targets must not be empty")
        if not 1 <= self.n_covariates[0] <= self.n_covariates[1]:
            raise ValueError("n_covariates must satisfy 1 <= low <= high")
        if not 0 <= self.n_distractors[0] <= self.n_distractors[1]:
            raise ValueError("n_distractors must satisfy 0 <= low <= high")
        _check_range("noise", self.noise, 0.0, 1.0)
        _check_range("log10_scale", self.log10_scale, -6.0, 7.0)
        return self

    @property
    def largest_lag(self) -> int:
        """The responses read no fixed lag."""
        return 0

    def generator_specs(self) -> list[GeneratorSpec]:
        """Energy groups draw no generator series."""
        return []


Mechanism = RegressionSpec | FixedRegressionSpec | CoupledSpec | VARXSpec | EnergySpec


class GroupOverlaySpec(BaseModel):
    """Overlays on the channels of every group: shared events and local effects.

    A group draws, from its own overlay streams of ``(seed, group_id,
    attempt)``:

    - **shared events** (probability ``shared_rate``): one event schedule,
      changepoints and/or anomalies drawn as :func:`~synforecast.presets.pretraining_overlays`
      draws them (conditioned on drawing at least one of the two), with one
      set of overlay seeds. Event locations and kinds depend only on those
      seeds and the length, so they coincide on every selected channel. Each
      selected channel gets the event's change, sized on its own scale
      (relative magnitudes) and multiplied by its own factor
      ``sign * U(shared_scale)`` with a random sign: common shocks;
    - **local overlays**, independently per emitted channel: with probability
      ``local_rate`` the changepoints, anomalies and missing values of a
      :func:`~synforecast.presets.pretraining_overlays` draw (its innovation
      settings do not apply to an already drawn series); with probability
      ``observability_rate`` the draw is replaced by an
      :func:`~synforecast.presets.observability_overlays` draw (periods up to
      a third of the length, between 12 and 720 steps); with probability
      ``calendar_rate`` a :func:`~synforecast.presets.calendar_overlays`
      calendar is added. Each draw has its own stream, as in
      :func:`~synforecast.presets.pretraining_pool`, so a rate of 0 leaves
      the other draws unchanged.

    ``apply_to='emitted'`` applies shared events to the emitted channels after
    composition. ``apply_to='drivers'`` applies them to the latent series
    before composition (regression and fixed regression: the target's base
    and its drivers; coupled: every base series), on the emitted window
    only, so calibration on the burn-in is untouched and the target inherits
    driver events through its edge functions. Local overlays always apply to
    the emitted channels, after shared events. Recipes record the drawn
    configurations, seeds, factors and event indices; :meth:`GroupPrior.replay`
    rebuilds them exactly. Regression ``components`` describe the composition
    before overlays.

    Overlaid channels keep the support of their :class:`GeneratorSpec`: values
    go to the nearest one in it, so a recorded change below half a grid step
    leaves no trace.

    Args:
        sampler (str): Overlay distribution; 'pretraining' (default).
        shared_rate (float): Probability that a group has shared events
            (default: 0.3).
        shared_channels (str): Channels that receive shared events: 'all',
            'target_and_informative' (targets and informative drivers; every
            channel of coupled and VARX groups) or 'covariates'
            (default: 'all').
        shared_scale (tuple[float, float]): Range of the per-channel factor
            of the shared change (default: (0.5, 1.5)).
        local_rate (float): Probability that a channel draws local
            changepoints, anomalies and missing values (default: 0.3).
        calendar_rate (float): Probability that a channel gets a calendar;
            cycles that cannot show at the prior's frequency are skipped
            (default: 0.0).
        observability_rate (float): Probability that a channel's local draw
            is an observability configuration (default: 0.0).
        apply_to (str): 'emitted' or 'drivers' (default: 'emitted').
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    sampler: Literal["pretraining"] = "pretraining"
    shared_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    shared_channels: Literal["all", "target_and_informative", "covariates"] = "all"
    shared_scale: tuple[float, float] = (0.5, 1.5)
    local_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    calendar_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    observability_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    apply_to: Literal["emitted", "drivers"] = "emitted"

    @model_validator(mode="after")
    def _check(self) -> GroupOverlaySpec:
        lo, hi = self.shared_scale
        if not 0.0 <= lo <= hi:
            raise ValueError("shared_scale must satisfy 0 <= low <= high")
        return self


class ObservationSpec(_Spec):
    """Which covariates of a group are available: drops and block missingness.

    The plan is a pure function of ``(seed, group_id)`` and covers ``slots``
    covariate positions (covariates in channel order): with probability
    ``p_drop_all`` every covariate is unavailable; each slot is unavailable
    with probability ``p_drop_channel``; each slot gets block missingness
    with probability ``p_missing_channel``, at a rate ``U(missing_rate)`` in
    blocks of ``missing_block`` steps (both ends inclusive). Unavailable
    covariates become all-NaN and missing steps NaN; targets are never
    touched and no value is synthesized. The random stream is
    ``numpy.random.default_rng([seed, group_id, 29])``, drawn in this order:
    the drop-all flag, the per-slot drop flags, then per slot its missingness
    flag, rate, block length and block starts (drawn for every slot, used
    only where the flag is set).

    A future cut makes a known-future covariate unknown from some step of the
    horizon on, as a forecast that does not reach the end of the horizon. It
    needs groups with a forecast origin (``GroupPrior(horizon=...)``) and has
    its own random stream.

    Args:
        p_drop_all (float): Probability that no covariate is available
            (default: 0.0).
        p_drop_channel (float): Per-slot probability of an unavailable
            covariate (default: 0.0).
        p_missing_channel (float): Per-slot probability of block missingness
            (default: 0.0).
        missing_rate (tuple[float, float]): Range of the missing share
            (default: (0.02, 0.2)).
        missing_block (tuple[int, int]): Range of the block length, inclusive
            (default: (2, 20)).
        p_future_cut (float): Per-slot probability that a known-future
            covariate ends at a uniform step after the origin (default: 0.0).
        slots (int): Covariate slots the plan covers; groups with more
            covariates are rejected.
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"p_future_cut"})

    p_drop_all: float = Field(default=0.0, ge=0.0, le=1.0)
    p_drop_channel: float = Field(default=0.0, ge=0.0, le=1.0)
    p_missing_channel: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_rate: tuple[float, float] = (0.02, 0.2)
    missing_block: tuple[int, int] = (2, 20)
    p_future_cut: float = Field(default=0.0, ge=0.0, le=1.0)
    slots: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> ObservationSpec:
        _check_range("missing_rate", self.missing_rate, 0.0, 1.0)
        lo, hi = self.missing_block
        if not 1 <= lo <= hi:
            raise ValueError("missing_block must satisfy 1 <= low <= high")
        return self

    def plan(
        self, seed: int, group_id: int, length: int
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """The plan of one group: drop-all flag, per-slot drop flags
        ``(slots,)`` and per-slot missing masks ``(slots, length)``."""
        rng = np.random.default_rng([int(seed), int(group_id), _OBSERVATION_STREAM])
        drop_all = bool(rng.random() < self.p_drop_all)
        dropped = rng.random(self.slots) < self.p_drop_channel
        missing = np.zeros((self.slots, int(length)), dtype=bool)
        lo, hi = self.missing_block
        for slot in range(self.slots):
            has_missing = rng.random() < self.p_missing_channel
            rate = float(rng.uniform(*self.missing_rate))
            block = int(rng.integers(lo, hi + 1))
            starts = rng.integers(
                0,
                max(int(length) - block, 1),
                size=max(int(np.ceil(rate * length / block)), 1),
            )
            if has_missing:
                for start in starts:
                    missing[slot, start : start + block] = True
        return drop_all, dropped, missing

    def cuts(self, seed: int, group_id: int, origin: int, length: int) -> np.ndarray:
        """Per slot, the first unknown step of a future cut ``(slots,)``;
        ``length`` where nothing is cut. At least the first step after the
        origin stays known."""
        rng = np.random.default_rng(
            [int(seed), int(group_id), _OBSERVATION_STREAM, _CUT_STREAM]
        )
        cut = rng.random(self.slots) < self.p_future_cut
        first = min(origin + 1, length)
        steps = first + np.floor(rng.random(self.slots) * (length - first))
        return np.where(cut, steps, length).astype(np.int64)


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """One sampled group of aligned channels.

    Attributes:
        group_id (int): Group identifier, unique within a sampling stream.
        timestamps (np.ndarray): Shared timestamps or integer time indices.
        values (np.ndarray): Channel values, shape ``(n_channels, length)``.
        roles (tuple[str, ...]): Role of every channel: 'target', 'future'
            or 'past'.
        recipe (dict): Versioned ground truth of the group, JSON-serializable.
        components (dict | None): For regression mechanisms sampled with
            ``components=True``: the target's ``base`` and the applied
            ``effect`` on the emitted window (additive, or log-space under
            multiplicative composition), before target AR feedback and rules.
        origin (int | None): First step after the forecast origin, for priors
            with a ``horizon``.
    """

    group_id: int
    timestamps: np.ndarray
    values: np.ndarray
    roles: tuple[str, ...]
    recipe: dict = field(repr=False)
    components: dict | None = field(default=None, repr=False)
    origin: int | None = None

    @property
    def target_indices(self) -> list[int]:
        """Channel indices of the targets."""
        return [i for i, role in enumerate(self.roles) if role == "target"]

    @property
    def target_index(self) -> int:
        """Channel index of the target, for groups with exactly one target."""
        targets = self.target_indices
        if len(targets) != 1:
            raise ValueError(
                f"group has {len(targets)} targets; use target_indices instead"
            )
        return targets[0]

    @property
    def covariate_indices(self) -> list[int]:
        """Channel indices of the covariates."""
        return [i for i, role in enumerate(self.roles) if role != "target"]

    @property
    def length(self) -> int:
        """Number of time steps."""
        return self.values.shape[1]

    def observe(self, spec: ObservationSpec, seed: int) -> Group:
        """This group under the observation plan of ``spec`` for
        ``(seed, group_id)``: unavailable covariates become all-NaN and missing
        steps NaN; targets, roles and timestamps are unchanged.

        Covariate ``k`` (in channel order) takes plan slot ``k``. The plan is
        keyed by this group's ID, so a control group from
        :meth:`GroupBatch.shuffle_covariates` gets its receiver's plan. The
        recipe gains an ``observation`` record (spec, seed, drop-all flag,
        ``unavailable`` channels, ``missing`` steps per channel, and with
        ``p_future_cut`` the first unknown step of every cut channel);
        :meth:`GroupPrior.replay` re-applies it.
        """
        if "observation" in self.recipe:
            raise ValueError("group is already observed")
        covariates = self.covariate_indices
        if len(covariates) > spec.slots:
            raise ValueError(
                f"group {self.group_id} has {len(covariates)} covariates > "
                f"{spec.slots} observation slots"
            )
        drop_all, dropped, missing = spec.plan(seed, self.group_id, self.length)
        cuts = None
        if spec.p_future_cut > 0:
            if self.origin is None:
                raise ValueError(
                    "p_future_cut needs a forecast origin; sample the group from "
                    "a GroupPrior with a horizon"
                )
            cuts = spec.cuts(seed, self.group_id, self.origin, self.length)
        future_cut = {}
        values = np.array(self.values, dtype=np.float64, copy=True)
        unavailable, missing_steps = [], {}
        for slot, channel in enumerate(covariates):
            if drop_all or dropped[slot]:
                values[channel] = np.nan
                unavailable.append(channel)
                continue
            values[channel] = np.where(missing[slot], np.nan, values[channel])
            missing_steps[str(channel)] = int(missing[slot].sum())
            if (
                cuts is not None
                and cuts[slot] < self.length
                and self.roles[channel] == "future"
            ):
                values[channel, cuts[slot] :] = np.nan
                future_cut[str(channel)] = int(cuts[slot])
        recipe = dict(self.recipe)
        recipe["observation"] = {
            "spec": spec.model_dump(mode="json"),
            "seed": int(seed),
            "drop_all": drop_all,
            "unavailable": unavailable,
            "missing": missing_steps,
        }
        if cuts is not None:
            recipe["observation"]["future_cut"] = future_cut
        return replace(self, values=values, recipe=recipe)


@dataclass(frozen=True)
class GroupBatch:
    """Groups sampled by one :meth:`GroupPrior.sample` call."""

    groups: tuple[Group, ...]
    time_dtype: str = "datetime64[ns]"

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[Group]:
        return iter(self.groups)

    def __getitem__(self, index: int) -> Group:
        return self.groups[index]

    @property
    def diagnostics(self) -> dict[str, int]:
        """Counts of null groups, redraws, composition fallbacks, generator
        noise fallbacks and shuffled controls (counted on their source
        groups)."""
        recipes = [g.recipe.get("source", g.recipe) for g in self.groups]
        return {
            "n_groups": len(self.groups),
            "n_null": sum(bool(r.get("null")) for r in recipes),
            "n_redrawn": sum(r["attempt"] > 0 for r in recipes),
            "n_fallback": sum(r.get("fallback") is not None for r in recipes),
            "n_generator_fallback": sum(
                bool(r.get("generator_fallbacks")) for r in recipes
            ),
            "n_controls": sum("control" in g.recipe for g in self.groups),
        }

    def to_padded(
        self,
        max_channels: int | None = None,
        max_length: int | None = None,
        align: Literal["end", "start"] = "end",
        dtype: Any = np.float32,
    ) -> dict[str, np.ndarray]:
        """Pad the batch into dense arrays for model training.

        Returns a dict with ``values`` ``(B, C, T)`` (padding is 0),
        ``observed`` ``(B, C, T)`` (False for padding and missing values),
        ``target_mask``, ``known_future_mask`` and ``channel_mask``
        ``(B, C)``, and ``lengths`` ``(B,)``. Groups with a forecast origin add
        ``horizon`` ``(B,)``, the forecast steps among the kept steps (0 for
        groups without an origin). ``align='end'`` right-aligns series (left
        padding) so the last observed steps line up; longer groups keep their
        last ``max_length`` steps (``'end'``) or first steps (``'start'``). On
        the time axis of the arrays the origin is therefore at ``T - horizon``
        with ``align='end'`` and at ``lengths - horizon`` with ``'start'``.
        Groups with more channels than ``max_channels`` raise.
        """
        if align not in ("end", "start"):
            raise ValueError("align must be 'end' or 'start'")
        if max_length is not None and max_length < 1:
            raise ValueError("max_length must be positive")
        if max_channels is not None and max_channels < 0:
            raise ValueError("max_channels must be non-negative")
        n = len(self.groups)
        c = max((g.values.shape[0] for g in self.groups), default=0)
        t = max((g.length for g in self.groups), default=0)
        c = c if max_channels is None else max_channels
        t = t if max_length is None else max_length
        values = np.zeros((n, c, t), dtype=dtype)
        observed = np.zeros((n, c, t), dtype=bool)
        target_mask = np.zeros((n, c), dtype=bool)
        known_future = np.zeros((n, c), dtype=bool)
        channel_mask = np.zeros((n, c), dtype=bool)
        lengths = np.zeros(n, dtype=np.int64)
        horizon = np.zeros(n, dtype=np.int64)
        for i, group in enumerate(self.groups):
            k = group.values.shape[0]
            if k > c:
                raise ValueError(f"group {group.group_id} has {k} > {c} channels")
            vals = group.values
            if vals.shape[1] > t:
                vals = vals[:, -t:] if align == "end" else vals[:, :t]
            length = vals.shape[1]
            span = slice(t - length, t) if align == "end" else slice(0, length)
            finite = np.isfinite(vals)
            values[i, :k, span] = np.where(finite, vals, 0.0)
            observed[i, :k, span] = finite
            roles = np.asarray(group.roles)
            target_mask[i, :k] = roles == "target"
            known_future[i, :k] = roles == "future"
            channel_mask[i, :k] = True
            lengths[i] = length
            if group.origin is not None:
                first = group.length - length if align == "end" else 0
                horizon[i] = max(first + length - max(group.origin, first), 0)
        out = {
            "values": values,
            "observed": observed,
            "target_mask": target_mask,
            "known_future_mask": known_future,
            "channel_mask": channel_mask,
            "lengths": lengths,
        }
        if any(g.origin is not None for g in self.groups):
            out["horizon"] = horizon
        return out

    def to_long(
        self,
        engine: Literal["pandas", "polars", "cudf", "modin", "pyarrow"] = "pandas",
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        group_col: str = "group_id",
        role_col: str = "role",
    ) -> Any:
        """Long format: one row per channel and time step.

        Columns are ``group_col``, ``id_col`` (``"{group}_{channel}"``),
        ``time_col``, ``target_col`` and ``role_col``. Ground truth stays in the
        recipes. Serialization consumes no random draws. For training, prefer
        :meth:`to_padded`, which avoids per-row strings; for covariate-aware
        forecasters that take exogenous columns, use :meth:`to_wide`.
        """
        names = [group_col, id_col, time_col, target_col, role_col]
        if len(set(names)) != len(names):
            raise ValueError("column names must be distinct")
        group_ids, ids, times, values, roles = [], [], [], [], []
        for group in self.groups:
            n_channels, length = group.values.shape
            group_ids.append(np.full(n_channels * length, group.group_id, np.int64))
            ids.append(
                np.repeat([f"{group.group_id}_{c}" for c in range(n_channels)], length)
            )
            times.append(np.tile(group.timestamps, n_channels))
            values.append(group.values.reshape(-1))
            roles.append(np.repeat(np.asarray(group.roles), length))
        result = {
            group_col: np.concatenate(group_ids)
            if group_ids
            else np.empty(0, np.int64),
            id_col: np.concatenate(ids) if ids else np.empty(0, str),
            time_col: np.concatenate(times) if times else np.empty(0, self.time_dtype),
            target_col: np.concatenate(values) if values else np.empty(0),
            role_col: np.concatenate(roles) if roles else np.empty(0, str),
        }
        return nw.DataFrame.from_dict(result, backend=engine).to_native()

    def to_wide(
        self,
        engine: Literal["pandas", "polars", "cudf", "modin", "pyarrow"] = "pandas",
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        group_col: str = "group_id",
        covariate_prefix: str = "exog_",
        past: Literal["keep", "drop"] | int = "keep",
    ) -> Any:
        """Wide format for covariate-aware forecasters: one row per target
        channel and time step, covariates as columns.

        Covariate ``k`` of a group (its k-th covariate in channel order, the
        slot :class:`ObservationSpec` uses) is column
        ``f"{covariate_prefix}{k}"``; groups with fewer covariates have NaN
        there. A group with several targets gives one series per target
        (``id_col`` ``"{group}_{channel}"``, as in :meth:`to_long`), each
        carrying all of the group's covariates; other targets are not added as
        covariates.

        ``past`` sets what happens to past-only covariates, which tools that
        take future exogenous values assume known through the horizon:
        ``"keep"`` emits them unchanged, ``"drop"`` blanks them to NaN (the
        column stays, so slots stay aligned across groups and with
        :class:`ObservationSpec`), and an int ``h >= 1`` lags them ``h`` steps
        (the first ``h`` steps NaN) so they are known ``h`` steps ahead.
        Future-known covariates are never changed.
        """
        if not (
            past in ("keep", "drop")
            or (isinstance(past, int) and not isinstance(past, bool) and past >= 1)
        ):
            raise ValueError("past must be 'keep', 'drop' or a positive int")
        n_cov = max((len(g.covariate_indices) for g in self.groups), default=0)
        cov_cols = [f"{covariate_prefix}{k}" for k in range(n_cov)]
        names = [group_col, id_col, time_col, target_col, *cov_cols]
        if len(set(names)) != len(names):
            raise ValueError("column names must be distinct")
        group_ids, ids, times, targets = [], [], [], []
        covs: list[list[np.ndarray]] = [[] for _ in cov_cols]
        for group in self.groups:
            length = group.length
            channels = [
                self._wide_covariate(group, c, past) for c in group.covariate_indices
            ]
            for t in group.target_indices:
                group_ids.append(np.full(length, group.group_id, np.int64))
                ids.append(np.full(length, f"{group.group_id}_{t}"))
                times.append(group.timestamps)
                targets.append(np.asarray(group.values[t], dtype=np.float64))
                for k in range(n_cov):
                    covs[k].append(
                        channels[k] if k < len(channels) else np.full(length, np.nan)
                    )
        result = {
            group_col: np.concatenate(group_ids)
            if group_ids
            else np.empty(0, np.int64),
            id_col: np.concatenate(ids) if ids else np.empty(0, str),
            time_col: np.concatenate(times) if times else np.empty(0, self.time_dtype),
            target_col: np.concatenate(targets) if targets else np.empty(0),
        }
        for name, parts in zip(cov_cols, covs, strict=True):
            result[name] = np.concatenate(parts)
        return nw.DataFrame.from_dict(result, backend=engine).to_native()

    @staticmethod
    def _wide_covariate(
        group: Group, channel: int, past: Literal["keep", "drop"] | int
    ) -> np.ndarray:
        """Covariate ``channel`` of ``group`` under the ``past`` policy of
        :meth:`to_wide`."""
        values = np.asarray(group.values[channel], dtype=np.float64)
        if group.roles[channel] != "past" or past == "keep":
            return values
        out = np.full(group.length, np.nan)
        if past != "drop" and past < group.length:
            out[past:] = values[: group.length - past]
        return out

    def observe(self, spec: ObservationSpec, seed: int) -> GroupBatch:
        """Every group under its own observation plan (:meth:`Group.observe`);
        apply it after :meth:`shuffle_covariates` so each control group keeps
        its receiver's plan."""
        return GroupBatch(
            tuple(g.observe(spec, seed) for g in self.groups), self.time_dtype
        )

    def shuffle_covariates(self, seed: int) -> GroupBatch:
        """Control batch: each target keeps its own values but gets the whole
        covariate set (values and roles) of another group.

        Donors are drawn among the other groups with the same target and
        covariate counts and at least the receiver's length; their covariates
        are cropped to the receiver's length (their first steps, which keeps
        the crop causal). If no donor is that long, the longest other group is
        used and the control group is cropped to its length (recorded as
        ``cropped_to``) and takes its forecast origin, which its issued
        forecasts are built around (recorded as ``origin``). Every (target count, covariate count) bucket needs at
        least two groups. Whole covariate sets move together, so relations
        between covariates are preserved while their relation to the targets
        is broken. Targets keep their channel positions; the donor's
        covariates fill the covariate positions in order, with their roles.

        A control group's recipe is a control record: ``source`` holds the
        receiving group's recipe, ``covariates_from`` the donor's group ID and
        ``covariate_sources`` which donor channel fills each covariate
        position. Control groups have no single generating process, so
        :meth:`GroupPrior.replay` and :meth:`VARXTruth.from_recipe` reject
        them; replay the source groups instead.
        """
        rng = np.random.default_rng(seed)
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, group in enumerate(self.groups):
            key = (len(group.target_indices), len(group.covariate_indices))
            buckets[key].append(i)
        for members in buckets.values():
            if len(members) < 2:
                raise ValueError(
                    "every (target count, covariate count) bucket needs at least "
                    "two groups"
                )
        shuffled = []
        for i, group in enumerate(self.groups):
            key = (len(group.target_indices), len(group.covariate_indices))
            others = [j for j in buckets[key] if j != i]
            eligible = [j for j in others if self.groups[j].length >= group.length]
            if eligible:
                donor = self.groups[eligible[int(rng.integers(len(eligible)))]]
                length = group.length
            else:
                donor = max((self.groups[j] for j in others), key=lambda g: g.length)
                length = donor.length
            values = group.values[:, :length].copy()
            roles = list(group.roles)
            sources = []
            for dst, src in zip(
                group.covariate_indices, donor.covariate_indices, strict=True
            ):
                values[dst] = donor.values[src, :length]
                roles[dst] = donor.roles[src]
                sources.append({"channel": dst, "donor_channel": src})
            recipe: dict[str, Any] = {
                "version": RECIPE_VERSION,
                "control": "shuffled_covariates",
                "source": group.recipe,
                "covariates_from": donor.group_id,
                "covariate_sources": sources,
            }
            origin = group.origin
            if length < group.length:
                recipe["cropped_to"] = length
                if origin is not None:
                    origin = donor.origin
                    recipe["origin"] = origin
            shuffled.append(
                replace(
                    group,
                    values=values,
                    timestamps=group.timestamps[:length],
                    roles=tuple(roles),
                    recipe=recipe,
                    components=None,
                    origin=origin,
                )
            )
        return GroupBatch(tuple(shuffled), self.time_dtype)


@dataclass(frozen=True)
class VARXTruth:
    """The process behind one :class:`VARXSpec` group.

    Shapes use ``N`` targets, ``p`` lags and ``S``/``F``/``H`` shared,
    future-known and past-only regressors. ``clusters`` holds every target's
    cluster (None without clusters).
    """

    lag_matrices: np.ndarray  # (p, N, N)
    intercept: np.ndarray  # (N,)
    shared_effects: np.ndarray  # (N, S)
    future_effects: np.ndarray  # (F, N, N)
    past_effects: np.ndarray  # (H, N, N)
    innovation_covariance: np.ndarray  # (N, N)
    exog_persistence: float
    clusters: np.ndarray | None  # (N,)

    @classmethod
    def from_recipe(cls, recipe: dict) -> VARXTruth:
        """Rebuild the truth of a VARX group from its full recipe, validating
        the recipe's version and array shapes."""
        if "control" in recipe:
            raise ValueError(
                "control groups have no single VARX process; use the source "
                "group's recipe"
            )
        if recipe.get("mechanism") != "varx":
            raise ValueError("recipe is not a VARX group")
        if recipe.get("overlays") is not None or "observation" in recipe:
            raise ValueError(
                "overlaid or observed groups no longer follow the VARX process; "
                "use a prior without overlays"
            )
        if recipe.get("version") != RECIPE_VERSION:
            raise ValueError("recipe version does not match this SynForecast")
        if "process" not in recipe:
            raise ValueError("recipe has no process; sample with recipes=True")
        process = recipe["process"]

        def arr(name: str, ndim: int) -> np.ndarray:
            a = np.asarray(process[name], dtype=np.float64)
            if a.ndim != ndim or not np.isfinite(a).all():
                raise ValueError(f"process['{name}'] must be a finite {ndim}-D array")
            return a

        lags = arr("lag_matrices", 3)
        p, n, _ = lags.shape
        intercept = arr("intercept", 1)
        shared = arr("shared_effects", 2)
        cov = arr("innovation_covariance", 2)
        # Effects of absent regressor kinds serialize as empty lists
        future, past = (
            np.zeros((0, n, n)) if not process[name] else arr(name, 3)
            for name in ("future_effects", "past_effects")
        )
        shapes_ok = (
            lags.shape == (p, n, n)
            and intercept.shape == (n,)
            and shared.shape[0] == n
            and future.shape[1:] == (n, n)
            and past.shape[1:] == (n, n)
            and cov.shape == (n, n)
        )
        if not shapes_ok:
            raise ValueError("recipe process arrays have inconsistent shapes")
        clusters = process["clusters"]
        if clusters is not None:
            clusters = np.asarray(clusters, dtype=np.int64)
            if clusters.shape != (n,):
                raise ValueError("process['clusters'] must have one entry per target")
        return cls(
            lag_matrices=lags,
            intercept=intercept,
            shared_effects=shared,
            future_effects=future,
            past_effects=past,
            innovation_covariance=cov,
            exog_persistence=float(process["exog_persistence"]),
            clusters=clusters,
        )

    @staticmethod
    def split(group: Group) -> dict[str, np.ndarray]:
        """Channels of a VARX group by kind, in target and regressor order:
        ``y`` ``(T, N)``, ``shared`` ``(T, S)``, ``future`` ``(T, N, F)`` and
        ``past`` ``(T, N, H)``."""
        recipe = group.recipe
        if recipe.get("mechanism") != "varx" or "channels" not in recipe:
            raise ValueError("split needs an unshuffled VARX group with its recipe")
        layout = recipe["channels"]
        if len(layout) != group.values.shape[0]:
            raise ValueError("recipe channel layout does not match the group")
        n = sum(c["kind"] == "target" for c in layout)
        counts = {
            kind: sum(c["kind"] == kind for c in layout)
            for kind in ("shared", "future", "past")
        }
        if n == 0 or counts["future"] % n or counts["past"] % n:
            raise ValueError("recipe channel layout is inconsistent")
        f, h = counts["future"] // n, counts["past"] // n
        length = group.length
        out = {
            "y": np.empty((length, n)),
            "shared": np.empty((length, counts["shared"])),
            "future": np.empty((length, n, f)),
            "past": np.empty((length, n, h)),
        }
        for c in layout:
            values = group.values[c["channel"]]
            if c["kind"] == "target":
                out["y"][:, c["series"]] = values
            elif c["kind"] == "shared":
                out["shared"][:, c["index"]] = values
            else:
                out[c["kind"]][:, c["series"], c["index"]] = values
        return out

    def forecast(
        self,
        y: np.ndarray,
        shared: np.ndarray,
        future: np.ndarray,
        past: np.ndarray,
        h: int,
    ) -> np.ndarray:
        """Conditional-mean forecast ``(h, N)`` after the last row of ``y``.

        The optimal squared-error forecast of the process, an oracle for
        benchmarking. ``y`` is the history ``(T, N)`` with ``T >= p``;
        ``shared`` ``(h, S)`` and ``future`` ``(h, N, F)`` hold the
        future-known regressors of the forecast periods; ``past`` ``(N, H)``
        holds the past-only regressors at the last observed period, whose
        later values are replaced by their AR(1) expectation.
        """
        p = self.lag_matrices.shape[0]
        if y.shape[0] < p:
            raise ValueError(f"y needs at least {p} rows, got {y.shape[0]}")
        state = list(y[-p:])
        past_now = np.asarray(past, dtype=np.float64)
        out = np.empty((h, y.shape[1]))
        for s in range(h):
            value = self.intercept + self.shared_effects @ shared[s]
            for lag in range(p):
                value = value + self.lag_matrices[lag] @ state[-1 - lag]
            for k in range(self.future_effects.shape[0]):
                value = value + self.future_effects[k] @ future[s, :, k]
            for k in range(self.past_effects.shape[0]):
                value = value + self.past_effects[k] @ past_now[:, k]
            past_now = past_now * self.exog_persistence
            out[s] = value
            state.append(value)
        return out

    def forecast_group(self, group: Group, origin: int, h: int) -> np.ndarray:
        """Oracle forecast ``(h, N)`` of a VARX group from ``origin``: the
        targets before ``origin`` are history and the future-known regressors
        of ``origin, ..., origin + h - 1`` are known."""
        if not 1 <= origin <= group.length - h:
            raise ValueError("origin must leave h periods inside the group")
        parts = self.split(group)
        return self.forecast(
            parts["y"][:origin],
            parts["shared"][origin : origin + h],
            parts["future"][origin : origin + h],
            parts["past"][origin - 1],
            h,
        )


# ---------------------------------------------------------------------------
# Sampling machinery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """How one GeneratorSpec draws: a shared native template ('batch'), a
    native template whose constructor-randomized slots are re-sampled natively
    per draw ('randomized'), a native kernel with parameters from a per-draw
    Python constructor ('per_draw'), or Python ('python')."""

    mode: Literal["batch", "randomized", "per_draw", "python"]
    gen_type: int = -1
    scalar: np.ndarray | None = None
    arrays: tuple[np.ndarray, ...] = ()
    randomizer: tuple | None = None


def _native_params(gen: BaseGenerator) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    scalar, arrays = gen._get_batch_params()  # type: ignore[misc]
    return (
        np.ascontiguousarray(scalar, dtype=np.float64),
        tuple(np.ascontiguousarray(a, dtype=np.float64) for a in arrays),
    )


def _same_params(a: tuple, b: tuple) -> bool:
    (sa, aa), (sb, ab) = a, b
    return (
        np.array_equal(sa, sb)
        and len(aa) == len(ab)
        and all(np.array_equal(x, y) for x, y in zip(aa, ab, strict=True))
    )


def _f64(values: Any) -> np.ndarray:
    return np.ascontiguousarray([] if values is None else values, dtype=np.float64)


def _randomizer(gen: BaseGenerator) -> tuple[tuple, set[int], set[int]] | None:
    """Native re-sampling of the parameters ``gen``'s constructor randomizes.

    Returns ``((kind, config, fixed), scalar_slots, array_slots)`` naming the
    template slots that are re-sampled per draw, or None when the generator
    has no native sampler (see ``rust/src/group_params.rs``).
    """
    name = type(gen).__name__
    g: Any = gen
    if name == "SARIMAGenerator":
        config = [
            g.p,
            g.q,
            g.P,
            g.Q,
            g.seasonal_period,
            g.ar_params is None,
            g.ma_params is None,
            g.seasonal_ar_params is None,
            g.seasonal_ma_params is None,
            np.nan if g.burn_in is None else g.burn_in,
        ]
        fixed = [
            _f64(g._ar_params_array),
            _f64(g._ma_params_array),
            _f64(g._seasonal_ar_params_array),
            _f64(g._seasonal_ma_params_array),
        ]
        return (1, _f64(config), fixed), {6}, {0, 1}
    if name == "ETSGenerator" and g.seasonal is None and g.seasonal_type is not None:
        kind = 1 if g.seasonal_type == "add" else 2
        return (2, _f64([kind, g.seasonal_period]), []), set(), {0}
    if name == "GARCHGenerator":
        config = [g.p, g.q, g.alpha is None, g.beta is None]
        fixed = [_f64(g._alpha_array), _f64(g._beta_array)]
        return (3, _f64(config), fixed), set(), {0, 1}
    if name == "INARGenerator" and g.alpha is None:
        return (4, _f64([g.p]), []), set(), {0}
    if (
        name == "StateSpaceGenerator"
        and g.transition_matrix is None
        and g.transition_fn is None
    ):
        return (5, _f64([g.state_dim]), []), set(), {0}
    return None


def _same_outside(
    a: tuple, b: tuple, scalar_slots: set[int], array_slots: set[int]
) -> bool:
    """Whether two parameter sets agree outside the given slots."""
    (sa, aa), (sb, ab) = a, b
    keep = [i for i in range(len(sa)) if i not in scalar_slots]
    return (
        len(sa) == len(sb)
        and np.array_equal(sa[keep], sb[keep])
        and len(aa) == len(ab)
        and all(
            np.array_equal(x, y)
            for i, (x, y) in enumerate(zip(aa, ab, strict=True))
            if i not in array_slots
        )
    )


def _resolve(spec: GeneratorSpec, freq: str | int) -> _Source:
    """Decide how ``spec`` draws; raises on parameters the generator or its
    native kernel rejects."""
    try:
        first = spec.build(_TEMPLATE_LENGTH, freq, 0)
        second = spec.build(_TEMPLATE_LENGTH, freq, 1)
    except Exception as exc:
        raise ValueError(f"{spec.name} rejects params {spec.params}: {exc}") from exc
    gen_type = _GEN_TYPE_MAP.get(spec.generator.__name__)
    library = spec.generator.__module__.startswith("synforecast.generators")
    if gen_type is None or not library or first._get_batch_params() is None:
        return _Source("python")
    params = _native_params(first)
    if _same_params(params, _native_params(second)):
        source = _Source("batch", gen_type, params[0], params[1])
    else:
        found = _randomizer(first)
        if found is not None and _same_outside(
            params, _native_params(second), found[1], found[2]
        ):
            source = _Source("randomized", gen_type, params[0], params[1], found[0])
        else:
            return _Source("per_draw", gen_type)
    # A tiny native draw validates the parameters (and the sampler) up front.
    _, status, messages = _rs_groups.draw_series(
        np.asarray([gen_type], dtype=np.int32),
        [source.scalar],
        [list(source.arrays)],
        np.zeros(1, dtype=np.uint32),
        np.asarray([_TEMPLATE_LENGTH], dtype=np.int64),
        np.zeros(1, dtype=np.uint64),
        1,
        [source.randomizer],
    )
    if status[0] == 2:
        raise ValueError(f"{spec.name} rejects params {spec.params}: {messages[0]}")
    return source


@dataclass
class _Plan:
    """Everything a group needs except its series values."""

    group_id: int
    attempt: int
    length: int
    total: int
    requests: list[tuple[GeneratorSpec, int]]
    data: dict[str, Any]
    origin: int | None = None
    # Series supplied by the caller, by request index: not drawn
    given: dict[int, np.ndarray] = field(default_factory=dict)
    # Requests that follow others, after the ones they follow; request 0 is the
    # target
    links: dict[int, _LinkPlan] = field(default_factory=dict)
    # Those that follow the target, directly or not: drawn after it is composed
    downstream: frozenset[int] = frozenset()

    def depths(self) -> dict[int, int]:
        """Links between a request and the source it follows, at most."""
        out: dict[int, int] = {}
        for request, link in self.links.items():
            out[request] = 1 + max(out.get(cause.parent, 0) for cause in link.causes)
        return out


class _CausePlan(NamedTuple):
    """One sampled cause: the request that is followed, and how (see
    :class:`Link`). What does not apply to the two series is None; without a
    ``kind`` the events of the cause are taken as they are."""

    parent: int
    lag: int = 0
    kind: str | None = None
    param: float | None = None
    adstock: float | None = None
    sign: int | None = None
    event_share: float | None = None
    weight: float | None = None


class _LinkPlan(NamedTuple):
    """How a request follows others: the share of it that comes from them."""

    share: float
    causes: tuple[_CausePlan, ...]

    def _native(self, series: Sequence[Any]) -> list[tuple]:
        """The causes as the native kernels take them, given all ``series``."""
        return [
            (
                np.ascontiguousarray(series[c.parent], dtype=np.float64),
                None if c.kind is None else _KIND_CODES[c.kind],
                c.lag,
                c.param,
                c.adstock,
                1.0 if c.sign is None else float(c.sign),
                1.0 if c.weight is None else c.weight,
                0.0 if c.event_share is None else c.event_share,
            )
            for c in self.causes
        ]

    def events(self, series: Sequence[Any], length: int, known: int) -> np.ndarray:
        """The events a follower takes part in, 1 while they last. What counts
        as one depends on the first ``known`` steps only."""
        return _rs_groups.linked_events(self._native(series), length, known)

    def follow(
        self, own: np.ndarray, series: Sequence[Any], support: Support, known: int
    ) -> np.ndarray:
        """``own`` with a share of its variance taken from its causes, which are
        scaled on their first ``known`` steps."""
        in_logs = support.nonnegative and support.high is None
        own = np.ascontiguousarray(own, dtype=np.float64)
        out = support.project(
            _rs_groups.follow(own, self._native(series), self.share, in_logs, known)
        )
        if in_logs and support.step is not None:
            # Zeros are the covariate's own
            out = np.where(own > 0, np.maximum(out, support.step), out)
        return out


class _TermPlan(NamedTuple):
    """One sampled term, by driver row; ``modulator`` and ``factor`` (the size of
    every event, as ``event_effect`` describes) are hidden driver rows."""

    kind: str
    driver: int
    partner: int | None = None
    lag: int = 0
    partner_lag: int = 0
    coef: float = 1.0
    param: float | None = None
    adstock: float | None = None
    lead: int = 0
    period: float | None = None
    modulator: int | None = None
    depth: float = 0.0
    factor: int | None = None
    event_effect: dict[str, Any] | None = None
    backlog: float = 0.0


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``x[t - lag]``, holding the first value before the start (no wrap)."""
    if lag == 0:
        return x
    out = np.empty_like(x)
    out[:lag] = x[0]
    out[lag:] = x[:-lag]
    return out


def _calibrated(
    x: np.ndarray, burn_in: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize rows with mean and std of the first ``burn_in`` steps."""
    mean = x[:, :burn_in].mean(axis=1, keepdims=True)
    std = x[:, :burn_in].std(axis=1, keepdims=True)
    std = np.where(std < MIN_STD, 1.0, std)
    return (x - mean) / std, mean[:, 0], std[:, 0]


def _ok(values: np.ndarray) -> bool:
    return bool(np.isfinite(values).all() and np.abs(values).max(initial=0.0) < MAX_ABS)


class GroupPrior(_Spec):
    """Sample groups of aligned target and covariate channels.

    Every group is generated over ``burn_in + length`` steps. The first
    ``burn_in`` steps are a calibration and warm-up window: lags, distributed
    lags and AR filters read it, the standardization of drivers and the
    strength of the effect are fixed on it, and it is then discarded. No
    statistic of the emitted window feeds back into the composition, so the
    covariate effect at time ``t`` uses no later value, except for terms with
    a ``lead``, which read their covariate that many steps ahead. Latent
    series come from the wrapped generators as whole paths.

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
    ``channels`` and by emitted channel (``driver_channel``). Sampling with
    ``recipes=False`` keeps only the header fields :meth:`replay` needs.

    Sizes (lengths, burn-in, channel counts, VAR orders) are not capped; a
    prior built from untrusted configuration should bound them first.

    Seeding: group ``i`` of ``sample(n, seed, start_group)`` depends only on
    ``(seed, start_group + i)`` and the prior's configuration, never on ``n``,
    batching or ``n_jobs``, so groups can be sharded across workers and
    replayed individually with :meth:`replay`.

    Args:
        mechanism (RegressionSpec | FixedRegressionSpec | CoupledSpec | VARXSpec | EnergySpec):
            How the channels are generated and related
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
            and self.mechanism.kind in ("varx", "energy")
        ):
            raise ValueError(
                "apply_to='drivers' needs drawn latent series (regression, fixed "
                "or coupled); VARX regressors are internal shocks and energy "
                "groups draw weather"
            )
        if self.horizon is not None and not (
            1 <= self.horizon[0] <= self.horizon[1] < lo
        ):
            raise ValueError(
                "horizon must satisfy 1 <= low <= high < the shortest length"
            )
        if self.mechanism.kind == "energy":
            from synforecast.presets import _steps_per_day

            if _steps_per_day(self.freq) is None:
                raise ValueError(
                    "energy groups need a fixed sub-daily freq that divides a day "
                    f"('h', '30min', '15min', ...), got {self.freq!r}"
                )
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
        return getattr(self.mechanism, "largest_lead", 0)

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
        if self.mechanism.kind != "regression":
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
        plan = _Plan(-1, 0, length, length + self._tail, [(spec, int(seed))], {})
        series, _, errors = self._draw([plan], 1)
        if errors[0] is not None:
            raise ValueError(errors[0])
        return series[0][0][:length]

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
        gid, attempt = recipe["group_id"], recipe["attempt"]
        rng = np.random.default_rng([recipe["seed"], gid, attempt])
        plan = _plan_regression(self, mech, rng, gid, attempt)
        (series,), _, (error,), _ = self._latent_paths(recipe["seed"], [plan], 1)
        if error is not None:
            raise ValueError(error)
        stop = self.burn_in + plan.length
        emitted, hidden = _linked_requests(plan)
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
        workers = 0 if n_jobs == -1 else max(int(n_jobs), 1)
        pending = dict.fromkeys(ids, 0)
        failures: dict[int, list[str]] = {gid: [] for gid in ids}
        done: dict[int, Group] = {}
        mech = self.mechanism
        while pending:
            plans: list[_Plan] = []
            retry: dict[int, int] = {}
            fail = self._failure_recorder(failures, retry)

            for gid, attempt in pending.items():
                rng = np.random.default_rng([seed, gid, attempt])
                try:
                    if bases is None:
                        plan = _PLANNERS[mech.kind](self, mech, rng, gid, attempt)
                    else:
                        plan = _plan_regression(
                            self, mech, rng, gid, attempt, bases[gid]
                        )
                    plans.append(plan)
                except _DRAW_ERRORS as exc:
                    fail(gid, attempt, f"plan: {exc}")

            series, flags, errors, composed = self._latent_paths(seed, plans, workers)
            for plan, ser, flag, err, comp in zip(
                plans, series, flags, errors, composed, strict=True
            ):
                gid, attempt = plan.group_id, plan.attempt
                if err is not None:
                    fail(gid, attempt, err)
                    continue
                if any(flag) and self.on_generator_fallback == "redraw":
                    fail(gid, attempt, "generator noise fallback")
                    continue
                try:
                    result = _FINISHERS[mech.kind](
                        self, mech, plan, ser, comp, recipes, components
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
                        overlaid = self._overlay_emitted(seed, plan, channels, roles)
                    except _DRAW_ERRORS as exc:
                        overlaid = f"overlays: {exc}"
                    if isinstance(overlaid, str):
                        fail(gid, attempt, overlaid)
                        continue
                    channels, overlay_record = overlaid
                channels = _keep_supports(
                    mech, plan, channels, self.burn_in, self.overlays is not None
                )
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
                    channel_of = dict(enumerate(plan.data.get("request_channels", [])))
                    header["generator_fallbacks"] = [
                        channel_of[i]
                        for i, f in enumerate(flag)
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

    def _latent_paths(
        self, seed: int, plans: list[_Plan], workers: int
    ) -> tuple[
        list[list[Any]], list[list[bool]], list[str | None], list[dict[str, Any] | None]
    ]:
        """Every series the plans request, their fallback flags and errors, and
        the composed targets of regressions."""
        series, flags, errors = self._draw(plans, workers)
        if self.overlays is not None and self.overlays.apply_to == "drivers":
            for pi, plan in enumerate(plans):
                if errors[pi] is not None:
                    continue
                try:
                    latent = self._overlay_latent(seed, plan, series[pi])
                except _DRAW_ERRORS as exc:
                    latent = f"overlays: {exc}"
                if isinstance(latent, str):
                    errors[pi] = latent
                else:
                    series[pi] = latent
        if self.mechanism.kind not in ("regression", "fixed"):
            return series, flags, errors, [None] * len(plans)
        composed = self._compose(plans, series, errors, workers)
        if self.mechanism.kind == "regression":
            for pi, plan in enumerate(plans):
                if errors[pi] is None:
                    try:
                        errors[pi] = _observe_target(self, plan, composed[pi])
                    except _DRAW_ERRORS as exc:
                        errors[pi] = f"target: {exc}"
            if any(plan.downstream for plan in plans):
                self._draw_consequences(plans, series, flags, errors, composed, workers)
        return series, flags, errors, composed

    def _draw(
        self, plans: list[_Plan], workers: int
    ) -> tuple[list[list[Any]], list[list[bool]], list[str | None]]:
        """Draw every series every plan requests, those that follow another one
        after it. Those that follow the target are drawn on their own here."""
        series: list[list[Any]] = [[None] * len(p.requests) for p in plans]
        flags: list[list[bool]] = [[False] * len(p.requests) for p in plans]
        errors: list[str | None] = [None] * len(plans)
        first: list[tuple[int, int]] = []
        for pi, plan in enumerate(plans):
            for ri, (spec, _) in enumerate(plan.requests):
                if ri in plan.given:
                    series[pi][ri] = plan.given[ri]
                elif (
                    ri not in plan.links
                    or ri in plan.downstream
                    or not _joins_events(spec)
                ):
                    first.append((pi, ri))
        self._draw_requests(plans, first, series, flags, errors, workers)
        links = [plan.links.keys() - plan.downstream for plan in plans]
        self._follow(plans, links, series, flags, errors, workers)
        return series, flags, errors

    def _draw_consequences(
        self,
        plans: list[_Plan],
        series: list[list[Any]],
        flags: list[list[bool]],
        errors: list[str | None],
        composed: list[dict[str, Any] | None],
        workers: int,
    ) -> None:
        """Let the covariates that follow the target do so, in ``series``."""
        bases = [ser[0] for ser in series]
        for pi, plan in enumerate(plans):
            comp = composed[pi]
            if plan.downstream and errors[pi] is None and comp is not None:
                # The steps that only leads read have no target
                stop = self.burn_in + plan.length
                target = np.array(comp["target"])
                target[stop:] = target[stop - 1]
                series[pi][0] = target
        links = [plan.downstream for plan in plans]
        self._follow(plans, links, series, flags, errors, workers)
        for pi, plan in enumerate(plans):
            series[pi][0] = bases[pi]
            comp = composed[pi]
            if errors[pi] is None and comp is not None:
                for ri in plan.downstream:
                    _, mean, std = _calibrated(series[pi][ri][None], self.burn_in)
                    comp["cal_mean"][ri - 1], comp["cal_std"][ri - 1] = mean[0], std[0]

    def _follow(
        self,
        plans: list[_Plan],
        links: Sequence[Set[int]],
        series: list[list[Any]],
        flags: list[list[bool]],
        errors: list[str | None],
        workers: int,
    ) -> None:
        """Let the requests in ``links``, per plan, follow their causes, each
        after the ones it follows."""
        waves: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for pi, plan in enumerate(plans):
            if links[pi]:
                for ri, depth in plan.depths().items():
                    if ri in links[pi]:
                        waves[depth].append((pi, ri))
        for depth in sorted(waves):
            events: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
            for pi, ri in waves[depth]:
                if errors[pi] is not None:
                    continue
                plan = plans[pi]
                link, spec = plan.links[ri], plan.requests[ri][0]
                # Nothing before the origin depends on what comes after it
                origin = plan.origin
                known = plan.total if origin is None else self.burn_in + origin
                if _joins_events(spec):
                    active = link.events(series[pi], plan.total, known)
                    events[pi, ri] = (active, link.share)
                    continue
                path = link.follow(series[pi][ri], series[pi], spec.support, known)
                series[pi][ri] = path
                if not _ok(path):
                    errors[pi] = "linked series not finite or too large"
            if events:
                self._draw_requests(
                    plans, list(events), series, flags, errors, workers, events
                )

    def _draw_requests(
        self,
        plans: list[_Plan],
        requests: list[tuple[int, int]],
        series: list[list[Any]],
        flags: list[list[bool]],
        errors: list[str | None],
        workers: int,
        events: dict[tuple[int, int], tuple[np.ndarray, float]] | None = None,
    ) -> None:
        """Draw the ``requests`` (plan, request), native ones in one call, into
        ``series``. With ``events``, each takes part in a share of its own."""
        gen_types: list[int] = []
        scalars: list[np.ndarray] = []
        arrays: list[list[np.ndarray]] = []
        randomizers: list[tuple | None] = []
        table: dict[str, int] = {}
        native_idx: list[int] = []
        native_len: list[int] = []
        native_seed: list[int] = []
        slots: list[tuple[int, int]] = []
        in_python: set[tuple[int, int]] = set()

        for pi, ri in requests:
            if errors[pi] is not None:
                continue
            plan = plans[pi]
            spec, rseed = plan.requests[ri]
            source = self._source(spec)
            try:
                if source.mode == "python":
                    series[pi][ri] = spec.draw(plan.total, self.freq, rseed)
                    in_python.add((pi, ri))
                    continue
                if source.mode in ("batch", "randomized"):
                    key = spec._key
                    k = table.get(key)
                    if k is None:
                        k = table[key] = len(gen_types)
                        gen_types.append(source.gen_type)
                        scalars.append(source.scalar)
                        arrays.append(list(source.arrays))
                        randomizers.append(source.randomizer)
                else:
                    gen = spec.build(plan.total, self.freq, rseed)
                    scalar, arr = _native_params(gen)
                    k = len(gen_types)
                    gen_types.append(source.gen_type)
                    scalars.append(scalar)
                    arrays.append(list(arr))
                    randomizers.append(None)
            except _DRAW_ERRORS as exc:
                errors[pi] = f"{spec.name}: {exc}"
                continue
            native_idx.append(k)
            native_len.append(plan.total)
            native_seed.append(rseed)
            slots.append((pi, ri))

        if slots:
            joined = None
            if events is not None:
                active, shares = zip(*(events[slot] for slot in slots), strict=True)
                joined = np.concatenate(active), np.asarray(shares, dtype=np.float64)
            values, status, messages = _rs_groups.draw_series(
                np.asarray(gen_types, dtype=np.int32),
                scalars,
                arrays,
                np.asarray(native_idx, dtype=np.uint32),
                np.asarray(native_len, dtype=np.int64),
                np.asarray(native_seed, dtype=np.uint64),
                workers,
                randomizers,
                joined,
            )
            offsets = np.concatenate([[0], np.cumsum(native_len)])
            with np.errstate(invalid="ignore"):
                bad = ~(np.abs(values) < MAX_ABS)  # also catches NaN and inf
            bad_series = np.add.reduceat(bad, offsets[:-1]) > 0
            for j, (pi, ri) in enumerate(slots):
                series[pi][ri] = values[offsets[j] : offsets[j + 1]]
                flags[pi][ri] = bool(status[j] == 1)
                if errors[pi] is not None:
                    continue
                if status[j] == 2:
                    spec = plans[pi].requests[ri][0]
                    errors[pi] = f"{spec.name}: {messages[j]}"
                elif bad_series[j]:
                    errors[pi] = "latent series not finite or too large"
        for pi, ri in requests:
            if errors[pi] is not None:
                continue
            spec = plans[pi].requests[ri][0]
            if (pi, ri) in in_python and not _ok(series[pi][ri]):
                errors[pi] = "latent series not finite or too large"
                continue
            series[pi][ri] = spec.support.project(series[pi][ri])

    def _compose(
        self,
        plans: list[_Plan],
        series: list[list[Any]],
        errors: list[str | None],
        workers: int,
    ) -> list[dict | None]:
        """Compose every regression target in one native call."""
        calibrate = self.mechanism.kind == "regression"
        keep = [i for i, e in enumerate(errors) if e is None]
        out: list[dict | None] = [None] * len(plans)
        if not keep:
            return out
        base, drivers, n_drivers, term_counts = [], [], [], []
        cols: dict[str, list] = defaultdict(list)
        per_group: dict[str, list] = defaultdict(list)
        for i in keep:
            d, ser = plans[i].data, series[i]
            base.append(d["base_fn"](ser))
            rows = d["driver_fn"](ser)
            drivers += rows
            n_drivers.append(len(rows))
            term_counts.append(len(d["terms"]))
            for t in d["terms"]:
                cols["kind"].append(_KIND_CODES[t.kind])
                cols["driver"].append(t.driver)
                cols["partner"].append(-1 if t.partner is None else t.partner)
                cols["lag"].append(t.lag)
                cols["partner_lag"].append(t.partner_lag)
                cols["coef"].append(t.coef)
                cols["param"].append(np.nan if t.param is None else t.param)
                cols["adstock"].append(np.nan if t.adstock is None else t.adstock)
                cols["lead"].append(t.lead)
                cols["period"].append(np.nan if t.period is None else t.period)
                cols["modulator"].append(-1 if t.modulator is None else t.modulator)
                cols["depth"].append(t.depth)
                cols["factor"].append(-1 if t.factor is None else t.factor)
                cols["backlog"].append(t.backlog)
            cols["scale"].extend(d.get("scales") or [0] * len(rows))
            for key in ("persistence", "target_ar", "share", "log_std", "composition"):
                per_group[key].append(d[key])
            low, high = d["support"].bounds
            per_group["low"].append(low)
            per_group["high"].append(high)
            per_group["bounded"].append(d.get("bounded", plans[i].total))
        lens = [b.shape[0] for b in base]
        t_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        res = _rs_groups.compose_batch(
            np.concatenate(base),
            t_off,
            np.concatenate(drivers) if drivers else np.empty(0),
            np.asarray(n_drivers, dtype=np.int64),
            np.concatenate([[0], np.cumsum(term_counts)]).astype(np.int64),
            np.asarray(cols["kind"], dtype=np.uint8),
            np.asarray(cols["driver"], dtype=np.int64),
            np.asarray(cols["partner"], dtype=np.int64),
            np.asarray(cols["lag"], dtype=np.int64),
            np.asarray(cols["partner_lag"], dtype=np.int64),
            np.asarray(cols["coef"], dtype=np.float64),
            np.asarray(cols["param"], dtype=np.float64),
            np.asarray(cols["adstock"], dtype=np.float64),
            np.asarray(cols["lead"], dtype=np.int64),
            np.asarray(cols["period"], dtype=np.float64),
            np.asarray(cols["modulator"], dtype=np.int64),
            np.asarray(cols["depth"], dtype=np.float64),
            np.asarray(cols["factor"], dtype=np.int64),
            np.asarray(cols["backlog"], dtype=np.float64),
            np.asarray(cols["scale"], dtype=np.uint8),
            np.asarray(per_group["persistence"], dtype=np.float64),
            np.asarray(per_group["target_ar"], dtype=np.float64),
            np.asarray(per_group["composition"], dtype=np.int32),
            np.asarray(per_group["share"], dtype=np.float64),
            np.asarray(per_group["log_std"], dtype=np.float64),
            np.asarray(per_group["low"], dtype=np.float64),
            np.asarray(per_group["high"], dtype=np.float64),
            np.asarray(per_group["bounded"], dtype=np.int64),
            np.full(len(keep), self._tail, dtype=np.int64),
            self.burn_in,
            calibrate,
            workers,
        )
        (
            y,
            effect,
            cal_mean,
            cal_std,
            center,
            scale,
            calib,
            comp,
            ok,
            realized,
            unit_scale,
            reference,
        ) = res
        d_off = np.concatenate([[0], np.cumsum(n_drivers)])
        r_off = np.concatenate([[0], np.cumsum(term_counts)])
        for j, i in enumerate(keep):
            out[i] = {
                "base": base[j],
                "y": y[t_off[j] : t_off[j + 1]],
                "effect": effect[t_off[j] : t_off[j + 1]],
                "cal_mean": cal_mean[d_off[j] : d_off[j + 1]],
                "cal_std": cal_std[d_off[j] : d_off[j + 1]],
                "center": float(center[j]),
                "scale": float(scale[j]),
                "calibration": _CALIBRATIONS[int(calib[j])],
                "composition": _COMPOSITIONS[int(comp[j])],
                "ok": bool(ok[j]),
                "realized": float(realized[j]),
                "unit_scale": float(unit_scale[j]),
                "reference": reference[r_off[j] : r_off[j + 1]].tolist(),
            }
        return out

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

    # -- overlays ------------------------------------------------------------------

    def _shared_overlay(self, seed: int, plan: _Plan, n_items: int) -> dict | None:
        """The group's shared event schedule, seeds and per-item factors, or None."""
        from synforecast.overlays import OverlayConfig
        from synforecast.presets import pretraining_overlays

        spec = self.overlays
        assert spec is not None
        rng = np.random.default_rng(
            [seed, plan.group_id, plan.attempt, _OVERLAY_STREAM, 0]
        )
        if rng.random() >= spec.shared_rate:
            return None
        while True:
            drawn = pretraining_overlays(rng).get("overlays")
            if drawn is not None and (
                drawn.changepoints is not None or drawn.anomalies is not None
            ):
                break
        config = OverlayConfig(
            changepoints=drawn.changepoints, anomalies=drawn.anomalies
        )
        seeds = _seeds(rng, 3)
        lo, hi = spec.shared_scale
        scales = [
            (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(lo, hi))
            for _ in range(n_items)
        ]
        return {"config": config, "seeds": seeds, "scales": scales}

    def _overlay_plan(self, config: Any, length: int) -> Any:
        from synforecast.overlays import native_plan

        return native_plan(
            config,
            self.freq,
            pd.Timestamp(self.start_datetime),
            self._timestamps(length),
            length,
        )

    def _apply_shared(
        self,
        values: list[np.ndarray],
        selected: list[int],
        shared: dict,
        length: int,
    ) -> tuple[list[np.ndarray], dict]:
        """Add the shared change to the emitted window of every selected series
        (steps past it, read by leads, keep the last change), scaled by its
        factor."""
        from synforecast.overlays import apply_plan

        plan = self._overlay_plan(shared["config"], length)
        out = list(values)
        indices: dict[str, np.ndarray] = {}
        for i in selected:
            series = np.asarray(values[i], dtype=np.float64)
            stop = series.shape[0] - (self._tail if series.shape[0] > length else 0)
            window = series[stop - length : stop]
            moved, indices = apply_plan(window, plan, shared["seeds"])
            new = series.copy()
            new[stop - length : stop] = window + shared["scales"][i] * (moved - window)
            if stop < series.shape[0]:
                new[stop:] += new[stop - 1] - window[-1]
            out[i] = new
        record = {
            "config": shared["config"].model_dump(mode="json", exclude_none=True),
            "seeds": shared["seeds"],
            "items": selected,
            "scales": [shared["scales"][i] for i in selected],
            "changepoints": [int(x) for x in indices.get("changepoints", [])],
            "anomalies": [int(x) for x in indices.get("anomalies", [])],
        }
        return out, record

    def _overlay_latent(
        self, seed: int, plan: _Plan, series: list[Any]
    ) -> list[Any] | str:
        """Shared events on the latent series before composition
        (``apply_to='drivers'``), on the emitted window only."""
        spec = self.overlays
        assert spec is not None
        kinds = _request_kinds(self.mechanism, plan)
        shared = self._shared_overlay(seed, plan, len(kinds))
        if shared is None:
            return series
        selected = [
            i for i, k in enumerate(kinds) if _receives(k, spec.shared_channels)
        ]
        out, record = self._apply_shared(series, selected, shared, plan.length)
        record["items_are"] = "latent requests"
        if not all(_ok(out[i]) for i in selected):
            return "overlaid latent series not finite or too large"
        for i in selected:
            # A given base replaces the draw its request describes
            if i in plan.given:
                known = slice(plan.data["bounded"])
                out[i][known] = plan.data["support"].project(out[i][known])
            else:
                out[i] = plan.requests[i][0].support.project(out[i])
        plan.data["shared_overlay"] = record
        return out

    def _overlay_emitted(
        self,
        seed: int,
        plan: _Plan,
        channels: np.ndarray,
        roles: tuple[str, ...],
    ) -> tuple[np.ndarray, dict] | str:
        """Shared events (``apply_to='emitted'``) and local overlays on the
        emitted channels; returns the channels and the overlay record."""
        from synforecast.overlays import apply_plan

        spec = self.overlays
        assert spec is not None
        n, length = channels.shape
        rows = [np.asarray(channels[c], dtype=np.float64) for c in range(n)]
        record: dict[str, Any] = {
            "spec": spec.model_dump(mode="json"),
            "shared": plan.data.get("shared_overlay"),
            "local": [],
        }
        if spec.apply_to == "emitted":
            shared = self._shared_overlay(seed, plan, n)
            if shared is not None:
                kinds = _channel_kinds(self.mechanism, plan, roles)
                selected = [
                    c for c in range(n) if _receives(kinds[c], spec.shared_channels)
                ]
                rows, record["shared"] = self._apply_shared(
                    rows, selected, shared, length
                )
                record["shared"]["items_are"] = "emitted channels"
        for c in range(n):
            config, seeds = _local_overlay(spec, seed, plan, c, length)
            if not config.active:
                continue
            rows[c], indices = apply_plan(
                rows[c], self._overlay_plan(config, length), seeds
            )
            record["local"].append(
                {
                    "channel": c,
                    "config": config.model_dump(mode="json", exclude_none=True),
                    "seeds": seeds,
                    "changepoints": [int(x) for x in indices["changepoints"]],
                    "anomalies": [int(x) for x in indices["anomalies"]],
                    "missing": int(indices["missing"].size),
                }
            )
        out = np.stack(rows)
        finite = np.isfinite(out)
        if (
            np.isinf(out).any()
            or not finite.any(axis=1).all()
            or np.abs(out[finite]).max(initial=0.0) >= MAX_ABS
        ):
            return "overlaid channels not finite or too large"
        return out, record

    def _draw_length(
        self, rng: np.random.Generator, length: int | None = None
    ) -> tuple[int, int, int | None]:
        """Emitted length (drawn unless given), drawn length and origin."""
        if length is None:
            length = int(rng.integers(self.length[0], self.length[1] + 1))
        origin = None
        if self.horizon is not None:
            origin = length - int(rng.integers(self.horizon[0], self.horizon[1] + 1))
        return length, self.burn_in + length + self._tail, origin


# ---------------------------------------------------------------------------
# Mechanisms: plan (all random choices) and finish (assemble the group)
# ---------------------------------------------------------------------------


def _draw_coef(rng: np.random.Generator) -> float:
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return sign * float(rng.uniform(*_COEF_RANGE))


def _draw_lag(max_lag: int, rng: np.random.Generator) -> int:
    if max_lag == 0:
        return 0
    u = rng.random()
    if u < _P_LAG_ZERO:
        return 0
    short = min(_SHORT_LAG, max_lag)
    if u < _P_LAG_ZERO + _P_LAG_SHORT or max_lag <= _SHORT_LAG:
        return int(rng.integers(1, short + 1))
    return int(rng.integers(_SHORT_LAG + 1, max_lag + 1))


def _seeds(rng: np.random.Generator, n: int) -> list[int]:
    return [int(s) for s in rng.integers(0, 2**63, size=n)]


@dataclass(frozen=True)
class _GivenBase:
    """A given target base, in units of ``unit``."""

    values: np.ndarray  # missing values interpolated
    observed: np.ndarray
    unit: float
    start: int  # observed values before the last one of the constant start
    support: Support  # in the same units
    bounded: int  # steps before the first value outside the support

    def calibration_window(self, burn_in: int, origin: int | None) -> np.ndarray:
        """``burn_in`` observed values from before the origin, which only
        serve to size the effect: the first ones after a constant start,
        repeated if there are fewer."""
        history = self.values[:origin][self.observed[:origin]][self.start :]
        # Symmetric padding keeps the first change inside the window
        return np.pad(history, (burn_in, 0), mode="symmetric")[:burn_in]


def _power_of_two(x: float) -> float:
    """Smallest power of two at or above ``x > 0``: an exact change of units."""
    return float(2.0 ** np.ceil(np.log2(x)))


def _infer_support(observed: np.ndarray) -> Support:
    """Non-negative and whole numbers if every value is."""
    return Support(
        low=0 if observed.min() >= 0 else None,
        step=1 if (observed == np.round(observed)).all() else None,
    )


def _given_base(
    values: Any,
    horizon: tuple[int, int] | None,
    burn_in: int,
    support: Support | None = None,
) -> _GivenBase | str:
    """Prepare a series for :meth:`GroupPrior.sample_onto`, or say what it
    lacks."""
    x = np.array(values, dtype=np.float64).reshape(-1)
    observed = np.isfinite(x)
    longest = 0 if horizon is None else horizon[1]
    shortest = max(2, longest + 1)
    if x.size < shortest or not observed.any():
        return f"at least {shortest} steps and one finite value"
    if support is not None and not support.contains(x[observed]):
        return "values in the given support"
    if not observed.all():
        steps = np.arange(x.size)
        x = np.interp(steps, steps[observed], x[observed])
    # Whether and from where the history is usable, the magnitude it is composed
    # at and its support must not depend on values after the origin
    known = slice(x.size - longest)
    history = x[known][observed[known]]
    level = float(np.abs(history).max(initial=0.0))
    unit = _power_of_two(level / 100.0) if level > 0 else 1.0
    # One change of this size in ``burn_in`` steps has a std above MIN_STD
    moved = np.flatnonzero(np.abs(history - history[:1]) > MIN_STD * burn_in * unit)
    if not moved.size:
        return "two different values before the forecast origin"
    # Only a peak near the magnitude limit asks for a larger unit
    unit = max(unit, _power_of_two(float(np.abs(x).max()) / (MAX_ABS / 100.0)))
    if support is None:
        support = _infer_support(history)
    outside = np.flatnonzero(observed & ~support.fits(x))
    return _GivenBase(
        x / unit,
        observed,
        unit,
        int(moved[0]) - 1,
        support.scaled(1.0 / unit),
        int(outside[0]) if outside.size else x.size,
    )


def _rescale_truth(recipe: dict[str, Any], unit: float, additive: bool) -> None:
    """Express a recipe's target-sized numbers in a target unit that is
    ``unit`` times smaller (replaces the entries, does not mutate them)."""
    if additive:
        for name in ("effect_scale", "unit_effect_scale"):
            if name in recipe:
                recipe[name] = recipe[name] * unit
    recipe["terms"] = [
        {**term, "reference": term["reference"] * unit}
        if term.get("reference") is not None
        else term
        for term in recipe["terms"]
    ]


def _plan_regression(
    prior: GroupPrior,
    spec: RegressionSpec,
    rng: np.random.Generator,
    gid: int,
    attempt: int,
    given: _GivenBase | None = None,
) -> _Plan:
    length, total, origin = prior._draw_length(
        rng, None if given is None else given.values.shape[0]
    )
    n_cov = int(rng.integers(spec.n_covariates[0], spec.n_covariates[1] + 1))
    is_null = bool(rng.random() < spec.p_null)
    n_inf = int(rng.integers(spec.n_informative[0], spec.n_informative[1] + 1))
    n_inf = 0 if is_null else min(n_cov, n_inf)
    target_spec = spec.target_pool[int(rng.integers(len(spec.target_pool)))]
    support = target_spec.support if given is None else given.support
    pool, weights = spec._pools[support.nonnegative]
    if not pool and n_cov:
        raise ValueError("driver_pool only has capacities, for a target that is signed")
    picks = rng.random(n_cov) * (weights[-1] if pool else 0.0)
    drawn = _seeds(rng, 3 + 2 * n_cov)
    seeds, streams = drawn[: 1 + n_cov], drawn[1 + n_cov : -2]
    filled = _fill_slots(
        [pool[i] for i in np.searchsorted(weights, picks, side="right")],
        streams,
        n_inf,
    )
    drivers, hidden = filled.drivers, filled.hidden
    count_seed, forecast_seed = drawn[-2:]
    persistence = _maybe(rng, spec.p_persistence, spec.persistence_phi) or 0.0
    target_ar = _maybe(rng, spec.p_target_ar, spec.target_ar_phi) or 0.0
    multiplicative = bool(rng.random() < spec.p_multiplicative and support.nonnegative)
    share = float(rng.uniform(*spec.effect_share))
    log_std = float(rng.uniform(*spec.log_effect_std))
    order = rng.permutation(1 + n_cov)
    count = None
    if given is not None:
        target_ar = 0.0
    elif support.nonnegative and spec.p_count > 0:
        count = _draw_count(spec, np.random.default_rng(count_seed))

    # A forecast of the target takes the place of the last informative covariate
    target_forecast = None
    issued: dict[int, dict[str, Any]] = {}
    if n_inf and spec.target_forecast is not None:
        config = _draw_forecast(
            spec.target_forecast, np.random.default_rng(forecast_seed)
        )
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
        driver: DriverSpec,
        role: str,
        own: np.random.Generator,
        stream: list[int],
    ) -> None:
        """Draw the target's response to the driver at ``row``."""
        response = spec.response_of(driver)
        if isinstance(response, Closure):
            level = float(own.uniform(*response.level))
            rules.append(_TermPlan("switch", row, coef=level))
        elif isinstance(response, Capacity):
            ratio = float(own.uniform(*response.ratio))
            backlog = _maybe(own, response.p_backlog, response.backlog) or 0.0
            rules.append(_TermPlan("capacity", row, coef=ratio, backlog=backlog))
        else:
            free = n_cov + len(hidden) + len(modulators)
            terms, modulator = _draw_edge(response, driver, row, role, free, own)
            effect = _draw_event_effect(response, driver, stream)
            edges.extend(term._replace(event_effect=effect) for term in terms)
            modulators.extend(modulator)

    for j, (driver, stream) in enumerate(zip(drivers, streams, strict=True)):
        own = np.random.default_rng(stream)
        # What the target causes is only known in the future if it says so
        p_known = 0.0 if 1 + j in filled.downstream else spec.p_known_future
        role, forecast = _draw_observation(spec, driver, p_known, own, stream)
        if j == target_forecast:
            roles.append("future")
            continue
        roles.append(role)
        if forecast is not None:
            issued[j] = forecast
        if j in causal:
            respond(j, driver, role, own, [stream])
    for entry in causes:
        key = [streams[entry.slots[0]], _LINK_STREAM, _HIDDEN_RESPONSE]
        own = np.random.default_rng(key)
        respond(n_cov + entry.cause, hidden[entry.cause].driver, "past", own, key)
    # A closed target stays closed whatever the capacity: apply switches last
    rules.sort(key=lambda rule: rule.kind == "switch")
    edges += _draw_interaction(
        spec, rng, {j: drivers[j] for j in sorted(causal - {target_forecast})}
    )

    # Rows of hidden series: causes, modulators, then the event sizes of a driver
    n_drawn = n_cov + len(hidden) + len(modulators)
    sized = {t.driver: t.event_effect for t in edges if t.event_effect is not None}
    factor_rows = {j: n_drawn + k for k, j in enumerate(sized)}
    edges = [
        t if t.event_effect is None else t._replace(factor=factor_rows[t.driver])
        for t in edges
    ]
    requests = [
        (target_spec, seeds[0]),
        *((driver.series, seeds[1 + j]) for j, driver in enumerate(drivers)),
        *((h.driver.series, h.seed) for h in hidden),
        *modulators,
    ]

    def driver_fn(ser: list[np.ndarray]) -> list[np.ndarray]:
        factors = [_event_factors(ser[1 + j], **sized[j]) for j in sized]
        return [*ser[1 : 1 + n_drawn], *factors]

    data = {
        "terms": [*edges, *rules],
        "drivers": drivers,
        "driver_specs": [driver.series for driver in drivers],
        "roles": roles,
        "hidden": hidden,
        "modulators": modulators,
        "issued": issued,
        "target_forecast": target_forecast,
        "count": count,
        "n_inf": n_inf,
        "informative": causal | ({target_forecast} - {None}),
        "exposed": exposed,
        "target_spec": None if given is not None else target_spec,
        "seeds": [None, *seeds[1:]] if given is not None else seeds,
        "persistence": persistence if edges else 0.0,
        "target_ar": target_ar,
        "composition": int(multiplicative),
        "share": share,
        "log_std": log_std,
        "order": order,
        "support": support,
        "rounding_seed": seeds[0],
        "bounded": total
        if given is None or given.bounded == length
        else prior.burn_in + given.bounded,
        "scales": [_SCALE_CODES[driver.scale] for driver in drivers]
        + [_SCALE_CODES[h.driver.scale] for h in hidden]
        + [_SCALE_CODES["window"]] * len(modulators)
        + [_SCALE_CODES["unit"]] * len(sized),
        "request_channels": list(range(1 + n_cov)),
        "base_fn": lambda ser: ser[0],
        "driver_fn": driver_fn,
    }
    plan = _Plan(
        gid,
        attempt,
        length,
        total,
        requests,
        data,
        origin,
        links=filled.links,
        downstream=frozenset(filled.downstream),
    )
    if given is not None:
        window = given.calibration_window(prior.burn_in, origin)
        plan.given[0] = np.concatenate(
            [window, np.pad(given.values, (0, prior._tail), mode="edge")]
        )
    return plan


class _HiddenDriver(NamedTuple):
    """A cause without a channel: the source of linked drivers, or one of them."""

    driver: DriverSpec
    seed: int


class _LinkedSlots(NamedTuple):
    """The covariate slots of linked drivers, the hidden driver the target can
    respond to, by index, and whether it does so instead of to them or as well."""

    slots: range
    cause: int
    effect: Literal["proxy", "confounded"] | None


@dataclass
class _Slots:
    """The driver of every covariate slot, and what linked ones follow. Links
    are between the requests of a plan: the target, then the covariates and then
    the hidden drivers."""

    drivers: list[DriverSpec] = field(default_factory=list)
    hidden: list[_HiddenDriver] = field(default_factory=list)
    linked: list[_LinkedSlots] = field(default_factory=list)
    links: dict[int, _LinkPlan] = field(default_factory=dict)
    downstream: set[int] = field(default_factory=set)


def _fill_slots(
    entries: Sequence[DriverSpec | LinkedDrivers], streams: Sequence[int], n_inf: int
) -> _Slots:
    """Fill the covariate slots, the first ``n_inf`` of them informative.
    ``entries`` holds one per slot; a linked entry takes the slots after it too,
    whose own entries are left out."""
    out = _Slots()
    while (slot := len(out.drivers)) < len(entries):
        entry = entries[slot]
        if isinstance(entry, LinkedDrivers):
            _fill_linked(out, entry, slot, streams, n_inf)
        else:
            out.drivers.append(entry)
    return out


def _fill_linked(
    out: _Slots, entry: LinkedDrivers, slot: int, streams: Sequence[int], n_inf: int
) -> None:
    """Draw the drivers of a linked entry from ``slot`` on, and their causes."""
    rng = np.random.default_rng([streams[slot], _LINK_STREAM])
    order = rng.permutation(len(entry.drivers)).tolist()
    u = rng.random()
    effect: Literal["proxy", "confounded"] | None = None
    if u < entry.p_proxy + entry.p_confounded:
        effect = "proxy" if u < entry.p_proxy else "confounded"
    n_hidden = int(rng.integers(entry.n_hidden[0], entry.n_hidden[1] + 1))
    shown = order[n_hidden:]
    if entry.n_drivers is not None:
        shown = shown[: rng.integers(entry.n_drivers[0], entry.n_drivers[1] + 1)]
    shown = shown[: len(streams) - slot]
    first_hidden = len(out.hidden)
    cause = first_hidden + int(rng.integers(1 + n_hidden))
    seeds = _seeds(rng, 1 + n_hidden)
    # Hidden drivers come anywhere but last, so that another one follows them
    is_hidden = rng.permutation([True] * n_hidden + [False] * (len(shown) - 1))
    kinds = [True, *is_hidden.tolist(), False]

    # In this order every driver follows the target or something before it
    nodes: list[tuple[int, DriverSpec]] = []
    hidden, slots = (
        iter([entry.source, *(entry.drivers[i] for i in order)]),
        iter(shown),
    )
    for i, unseen in enumerate(kinds):
        if unseen:
            driver = next(hidden)
            k = len(out.hidden) - first_hidden
            request = 1 + len(streams) + len(out.hidden)
            key = [streams[slot], _LINK_STREAM, _HIDDEN_DRAW, k]
            out.hidden.append(_HiddenDriver(driver, seeds[k]))
        else:
            driver = entry.drivers[next(slots)]
            j = len(out.drivers)
            request, key = 1 + j, [streams[j], _LINK_STREAM, _LINK_DRAW]
            out.drivers.append(driver)
        nodes.append((request, driver))
        if i == 0:
            continue  # the source
        own = np.random.default_rng(key)
        from_target, chained = own.random(2) < (entry.p_consequence, entry.p_chain)
        # The target may respond to hidden drivers: they never follow it
        before = [k for k in range(i) if not (unseen and nodes[k][0] in out.downstream)]
        pick = int(own.integers(max(len(before) - 1, 1)))
        earlier = before[1 + pick] if len(before) > 1 else 0
        causes: list[tuple[int, GeneratorSpec | None]] = []
        if i > 1 and kinds[i - 1]:
            picks = [i - 1]
        elif from_target and not unseen and 0 < n_inf < request:
            picks = []
            causes.append((0, None))
        else:
            picks = [earlier if chained else 0]
        if entry.n_causes[1] > 1:
            n = int(own.integers(entry.n_causes[0], entry.n_causes[1] + 1))
            others = [k for k in before if k not in picks]
            picks += own.permutation(others)[: n - 1].tolist()
        causes += [(nodes[k][0], nodes[k][1].series) for k in picks]
        out.links[request] = _draw_link(
            driver.link or entry.link, causes, driver.series, own
        )
        if any(parent == 0 or parent in out.downstream for parent, _ in causes):
            out.downstream.add(request)
    out.linked.append(_LinkedSlots(range(slot, len(out.drivers)), cause, effect))


def _draw_link(
    link: Link,
    causes: Sequence[tuple[int, GeneratorSpec | None]],
    follower: GeneratorSpec,
    rng: np.random.Generator,
) -> _LinkPlan:
    """How ``follower`` follows its ``causes``, requests with their series; None
    for the target."""
    share = float(rng.uniform(*link.share))
    joins = _joins_events(follower)
    plans = [_draw_cause(link, *cause, joins, rng) for cause in causes]
    if len(plans) > 1:
        weights = rng.dirichlet(np.ones(len(plans))).tolist()
        if not joins:
            plans = [p._replace(weight=w) for p, w in zip(plans, weights, strict=True)]
    return _LinkPlan(share, tuple(plans))


def _draw_cause(
    link: Link,
    parent: int,
    cause: GeneratorSpec | None,
    joins: bool,
    rng: np.random.Generator,
) -> _CausePlan:
    """How ``cause``, the request ``parent``, is followed; ``joins`` for a
    follower that takes part in events. Takes the same draws whatever the two
    series are."""
    event_share = float(rng.uniform(*link.event_share))
    sign = 1 if rng.random() < 0.5 else -1
    adstock = _maybe(rng, link.p_adstock, link.adstock_decay)
    lag = _draw_lag(link.max_lag, rng)
    kind, param = _draw_kind(link.edge_kinds, rng)
    has_events = cause is not None and cause._is_events
    if joins and has_events:
        return _CausePlan(parent, lag)
    if link.sign is not None:
        sign = link.sign
    if joins and cause is not None and _joins_events(cause):
        # The events of a price are its discounts
        kind, param, sign = "linear", None, -1
    elif has_events:
        kind, param = "linear", None
    return _CausePlan(
        parent, lag, kind, param, adstock, sign, event_share if joins else None
    )


def _draw_event_effect(
    response: Response, driver: DriverSpec, stream: list[int]
) -> dict[str, Any] | None:
    """How the effect varies between the events of ``driver``, from its own
    sub-stream."""
    if response.event_effect_std[1] <= 0 or driver.scale != "unit":
        return None
    rng = np.random.default_rng([*stream, _EVENT_STREAM])
    std = float(rng.uniform(*response.event_effect_std))
    return {"std": std, "seed": _seeds(rng, 1)[0]}


def _event_factors(x: np.ndarray, std: float, seed: int) -> np.ndarray:
    """A log-normal factor with mean 1 for every event of ``x``, which lasts as
    long as ``x`` is not zero; 1 at rest."""
    active = x != 0
    starts = active & ~np.concatenate([[False], active[:-1]])
    event = np.cumsum(starts)
    shocks = np.random.default_rng(seed).standard_normal(int(event[-1]) + 1)
    return np.where(active, np.exp(std * shocks[event] - 0.5 * std**2), 1.0)


def _maybe(
    rng: np.random.Generator, p: float, bounds: tuple[float, float]
) -> float | None:
    """A uniform value with probability ``p``, else None; always two draws."""
    chosen, value = rng.random() < p, float(rng.uniform(*bounds))
    return value if chosen else None


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))


def _draw_count(
    spec: RegressionSpec, rng: np.random.Generator
) -> dict[str, Any] | None:
    """The count observation of a group, with probability ``p_count``."""
    if rng.random() >= spec.p_count:
        return None
    return {
        "mean": _log_uniform(rng, spec.count_mean),
        "shape": _log_uniform(rng, _COUNT_SHAPE) if rng.random() < 0.5 else None,
        "seed": _seeds(rng, 1)[0],
    }


def _draw_observation(
    spec: RegressionSpec,
    driver: DriverSpec,
    p_known: float,
    rng: np.random.Generator,
    stream: int,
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
        and driver.scale == "window"
        and isinstance(spec.response_of(driver), Response)
    ):
        forecast = spec.forecast
    if forecast is None or chosen >= forecast.p:
        return "future", None
    own = np.random.default_rng([stream, _FORECAST_STREAM])
    return "future", _draw_issue(forecast, own)


def _draw_kind(
    kinds: Sequence[str], rng: np.random.Generator
) -> tuple[str, float | None]:
    """One of the edge ``kinds``, and its softness or threshold if it has one."""
    kind = kinds[int(rng.integers(len(kinds)))]
    if kind == "saturating":
        return kind, _log_uniform(rng, _SOFTNESS_RANGE)
    if kind in ("threshold", "hinge", "vshape"):
        return kind, float(rng.uniform(*_THRESHOLD_RANGE))
    return kind, None


def _draw_edge(
    response: Response,
    driver: DriverSpec,
    j: int,
    role: str,
    modulator_row: int,
    rng: np.random.Generator,
) -> tuple[list[_TermPlan], list[tuple[GeneratorSpec, int]]]:
    """The terms of informative covariate ``j``, and the hidden series behind
    its coefficient, if any, at row ``modulator_row``."""
    kinds: Sequence[str] = response.edge_kinds
    if driver.scale != "window":
        kinds = [k for k in kinds if k in _REST_KINDS] or ["linear"]
    kind, param = _draw_kind(kinds, rng)
    lag, coef = _draw_lag(response.max_lag, rng), _draw_coef(rng)
    if driver.sign is not None:
        coef = driver.sign * abs(coef)
    adstock = _maybe(rng, response.p_adstock, response.adstock_decay)
    term = _TermPlan(kind, j, lag=lag, coef=coef, param=param, adstock=adstock)
    if role == "future" and rng.random() < response.p_lead:
        lead = int(rng.integers(1, response.max_lead + 1))
        term = term._replace(lag=0, lead=lead)
    if adstock is not None and rng.random() < response.p_oscillation:
        term = term._replace(period=_log_uniform(rng, response.oscillation_period))
    modulators = []
    if rng.random() < response.p_modulation:
        depth = float(rng.uniform(*response.modulation_depth))
        term = term._replace(modulator=modulator_row, depth=depth)
        modulators.append((_pick(response.modulator_pool, rng), _seeds(rng, 1)[0]))
    terms = [term]
    if rng.random() < response.p_rebound:
        terms.append(
            term._replace(
                coef=-float(rng.uniform(*response.rebound)) * term.coef,
                lag=term.lag + 1,
                lead=0,
                adstock=float(rng.uniform(*_REBOUND_DECAY)),
                period=None,
            )
        )
    return terms, modulators


def _draw_interaction(
    spec: RegressionSpec, rng: np.random.Generator, drivers: dict[int, DriverSpec]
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
    a, w = (int(j) for j in rng.choice(list(responses), size=2, replace=False))
    kind = _INTERACTION_KINDS[int(rng.integers(len(_INTERACTION_KINDS)))]
    first = responses[a]
    return [
        _TermPlan(
            kind,
            a,
            w,
            lag=_draw_lag(first.max_lag, rng),
            partner_lag=_draw_lag(responses[w].max_lag, rng),
            coef=_draw_coef(rng),
            param=float(rng.uniform(*_THRESHOLD_RANGE)) if kind == "gate" else None,
            adstock=_maybe(rng, first.p_adstock, first.adstock_decay),
        )
    ]


def _pick(pool: Sequence[GeneratorSpec], rng: np.random.Generator) -> GeneratorSpec:
    return pool[int(rng.integers(len(pool)))]


def _draw_issue(spec: ForecastSpec, rng: np.random.Generator) -> dict[str, Any]:
    """Configuration of one issued forecast."""
    biased = rng.random() < spec.p_bias
    return {
        "error": float(np.exp(rng.uniform(*np.log(spec.error)))),
        "phi": float(rng.uniform(*spec.persistence)),
        "growth": float(rng.uniform(*spec.growth)),
        "gain": float(rng.uniform(*spec.gain)) if biased else 1.0,
        "offset": float(rng.normal(0.0, spec.offset)) if biased else 0.0,
        "seed": _seeds(rng, 1)[0],
    }


def _draw_forecast(
    spec: ForecastSpec | None, rng: np.random.Generator
) -> dict[str, Any] | None:
    """An issued forecast with the probability of ``spec``. Draws once without
    one, so that asking for forecasts leaves other draws in place."""
    chosen = rng.random()
    if spec is None or chosen >= spec.p:
        return None
    return _draw_issue(spec, rng)


def _draw_forecasts(
    spec: ForecastSpec | None,
    rng: np.random.Generator,
    known_future: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """The issued forecasts among the covariates ``known_future``."""
    drawn = {j: _draw_forecast(spec, rng) for j in known_future}
    return {j: config for j, config in drawn.items() if config is not None}


def _issue(
    truth: np.ndarray,
    mean: float,
    std: float,
    origin: int | None,
    config: dict[str, Any],
    stream: int = 0,
) -> np.ndarray:
    """An issued forecast of ``truth`` on the emitted window.

    Before the origin (everywhere without one) it is an archive of forecasts
    at a fixed lead: stationary AR(1) errors of relative std ``error``. After
    it, one forecast run: fresh errors whose variance grows with the lead by
    the factor ``1 + growth * lead / horizon``.
    """
    rng = np.random.default_rng([config["seed"], stream])
    n = truth.shape[0]
    errors = _unit_ar1(rng.standard_normal(n), config["phi"])
    if origin is not None:
        h = n - origin
        fresh = _unit_ar1(rng.standard_normal(h), config["phi"])
        lead = np.arange(1, h + 1) / h
        errors[origin:] = fresh * np.sqrt(1.0 + config["growth"] * lead)
    centered = config["gain"] * (truth - mean) + config["offset"] * std
    return mean + centered + config["error"] * std * errors


def _issue_row(
    latent: np.ndarray,
    row: int,
    truth: np.ndarray,
    window: int,
    plan: _Plan,
    burn_in: int,
    config: dict[str, Any],
) -> None:
    """Replace the emitted window of a latent channel by an issued forecast of
    ``truth``, sized on its first ``window`` steps."""
    mean, std = _window_stats(truth, window)
    emitted = slice(burn_in, burn_in + plan.length)
    latent[row, emitted] = _issue(truth[emitted], mean, std, plan.origin, config)


def _window_stats(x: np.ndarray, burn_in: int) -> tuple[float, float]:
    """Mean and std on the calibration window; a degenerate std becomes 1."""
    std = float(x[:burn_in].std())
    return float(x[:burn_in].mean()), std if std >= MIN_STD else 1.0


def _round_target(y: np.ndarray, support: Support, seed: int | None) -> np.ndarray:
    """A composed target on the grid of its support, with expectation ``y``."""
    if support.step is None:
        return y
    assert seed is not None
    return support.round_randomly(y, np.random.default_rng([seed, _ROUNDING_STREAM]))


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


def _plan_fixed(
    prior: GroupPrior,
    spec: FixedRegressionSpec,
    rng: np.random.Generator,
    gid: int,
    attempt: int,
) -> _Plan:
    length, total, origin = prior._draw_length(rng)
    n_inf = len(spec.drivers)
    specs = list(spec.drivers) + [
        spec.drivers[k % n_inf] for k in range(spec.n_distractors)
    ]
    n_drv = len(specs)
    seeds = _seeds(rng, n_drv)
    base_seed = int(rng.integers(0, 2**63)) if spec.target is not None else None
    noise = rng.normal(0.0, spec.noise_std, total) if spec.noise_std else None
    order = rng.permutation(1 + n_drv)
    requests = list(zip(specs, seeds, strict=True))
    if spec.target is not None:
        requests.append((spec.target, base_seed))

    def base_fn(ser: list[np.ndarray]) -> np.ndarray:
        base = ser[n_drv] if spec.target is not None else np.zeros(total)
        base = base + spec.intercept
        return base + noise if noise is not None else base

    terms = [_TermPlan(**t.__dict__) for t in spec.terms]
    data = {
        "specs": specs,
        "seeds": seeds,
        "base_seed": base_seed,
        "terms": terms,
        "persistence": 0.0,
        "target_ar": spec.target_ar,
        "composition": 0,
        "support": REAL if spec.target is None else spec.target.support,
        "share": 0.0,
        "log_std": 0.0,
        "order": order,
        "issued": _draw_forecasts(
            spec.forecast, rng, range(n_drv) if spec.role == "future" else ()
        ),
        "request_channels": list(range(1, n_drv + 1))
        + ([0] if spec.target is not None else []),
        "base_fn": base_fn,
        "driver_fn": lambda ser: ser[:n_drv],
    }
    return _Plan(gid, attempt, length, total, requests, data, origin)


def _linked_requests(plan: _Plan) -> tuple[dict[int, int], list[int]]:
    """The emitted channel of the target and every covariate request, and the
    requests that linked covariates follow without a channel: the hidden
    drivers, and the covariate a forecast of the target replaced."""
    d = plan.data
    n_cov = len(d["roles"])
    position = np.argsort(d["order"]).tolist()
    replaced = None if d["target_forecast"] is None else 1 + d["target_forecast"]
    emitted = {r: position[r] for r in range(1 + n_cov) if r != replaced}
    hidden = list(range(1 + n_cov, 1 + n_cov + len(d["hidden"])))
    followed = {c.parent for link in plan.links.values() for c in link.causes}
    return emitted, hidden + ([replaced] if replaced in followed else [])


def _link_record(
    link: _LinkPlan, emitted: dict[int, int], hidden: list[int]
) -> dict[str, Any]:
    """Recipe entry of a link. Every cause is a ``channel`` or, without one, an
    index of the recipe's ``hidden`` series."""
    causes = []
    for cause in link.causes:
        how = {k: v for k, v in cause._asdict().items() if v is not None}
        parent = how.pop("parent")
        where = (
            {"channel": emitted[parent]}
            if parent in emitted
            else {"hidden": hidden.index(parent)}
        )
        causes.append({**where, **how})
    return {"share": link.share, "causes": causes}


def _term_records(
    plan: _Plan, comp: dict, positions: list[int], offset: int
) -> list[dict[str, Any]]:
    """Recipe entries for terms whose drivers are recipe channels
    ``offset + driver``."""
    out = []
    hidden = plan.data.get("hidden", [])
    modulators = plan.data.get("modulators", [])
    n_drivers = len(positions) - offset

    def window_stats(row: int) -> dict[str, float]:
        return {
            "calibration_mean": float(comp["cal_mean"][row]),
            "calibration_std": float(comp["cal_std"][row]),
        }

    for term, reference in zip(plan.data["terms"], comp["reference"], strict=True):
        partner = term.partner
        shown = term.driver < n_drivers
        entry: dict[str, Any] = {
            "kind": term.kind,
            "driver": offset + term.driver if shown else None,
            "partner": None if partner is None else offset + partner,
            "lag": term.lag,
            "partner_lag": term.partner_lag,
            "coef": term.coef,
            "param": term.param,
            "adstock": term.adstock,
            "driver_channel": positions[offset + term.driver] if shown else None,
            "partner_channel": None if partner is None else positions[offset + partner],
        }
        if not shown:
            index = term.driver - n_drivers
            scale = hidden[index].driver.scale
            entry["source"] = {
                "hidden": index,
                **window_stats(term.driver),
                **({"scale": scale} if scale != "window" else {}),
            }
        if term.lead:
            entry["lead"] = term.lead
        if term.period is not None:
            entry["period"] = term.period
        if term.modulator is not None:
            spec, seed = modulators[term.modulator - n_drivers - len(hidden)]
            entry["modulator"] = {
                "spec": spec.describe(),
                "seed": seed,
                "depth": term.depth,
                **window_stats(term.modulator),
            }
        if term.event_effect is not None:
            entry["event_effect"] = term.event_effect
        if term.backlog:
            entry["backlog"] = term.backlog
        if term.kind in _RULE_KINDS:
            # A capacity without a usable level on the calibration window is off
            entry["reference"] = reference if np.isfinite(reference) else None
        out.append(entry)
    return out


def _regression_parts(
    comp: dict, burn_in: int, length: int, components: bool
) -> dict | None:
    if not components:
        return None
    window = slice(burn_in, burn_in + length)
    return {
        "base": comp["base"][window].copy(),
        "effect": comp["effect"][window].copy(),
    }


def _observe_target(
    prior: GroupPrior, plan: _Plan, comp: dict[str, Any] | None
) -> str | None:
    """Add the ``target`` that is observed to a composed one, with what it is
    ``expected`` to be and the ``factor`` between the two and the composed one,
    or say why it cannot be."""
    if comp is None or not comp["ok"]:
        return "composed target not finite or too large"
    d = plan.data
    # Leads bring emitted driver values into the last burn-in steps of the target
    window = prior.burn_in - max((t.lead for t in d["terms"]), default=0)
    expected, factor = comp["y"], None
    if d["count"] is not None:
        counted = _counts(expected, window, d["count"], comp["base"])
        if counted is None:
            return "effect leaves no demand to count on the calibration window"
        target, factor = counted
        expected = expected * factor
    else:
        target = _round_target(expected, d["support"], d["rounding_seed"])
        target = np.where(np.arange(plan.total) < d["bounded"], target, expected)
    comp.update(target=target, expected=expected, factor=factor, window=window)
    return None


def _finish_regression(
    prior: GroupPrior,
    spec: RegressionSpec,  # noqa: ARG001 (shared finisher signature)
    plan: _Plan,
    series: list[np.ndarray],
    comp: dict | None,
    recipes: bool,
    components: bool,
):
    assert comp is not None
    d = plan.data
    b, length, n_cov = prior.burn_in, plan.length, len(d["roles"])
    multiplicative = comp["composition"] == "multiplicative"
    parts = _regression_parts(comp, b, length, components)
    target, expected, factor = comp["target"], comp["expected"], comp["factor"]
    window = comp["window"]
    if factor is not None and parts is not None:
        parts["base"] *= factor
        parts["effect"] *= 1.0 if multiplicative else factor
    latent = np.vstack([target[None], *[s[None] for s in series[1 : 1 + n_cov]]])
    for j, config in d["issued"].items():
        of_target = j == d["target_forecast"]
        truth = expected if of_target else series[1 + j]
        _issue_row(latent, 1 + j, truth, window if of_target else b, plan, b, config)
    if (d["issued"] or factor is not None) and not _ok(latent[:, b : b + length]):
        return "observed channels not finite or too large"
    roles = ["target", *d["roles"]]
    channels, out_roles, position = prior._emit(latent, roles, d["order"], length)
    if not recipes:
        return channels, out_roles, {}, parts
    emitted, hidden = _linked_requests(plan) if plan.links else ({}, [])
    # Rows of capacities that turned out to have no effect
    off = {
        term.driver
        for term, reference in zip(d["terms"], comp["reference"], strict=True)
        if term.kind == "capacity" and not np.isfinite(reference)
    }
    informative = [j in d["informative"] and j not in off for j in range(n_cov)]
    entries: list[dict[str, Any]] = [
        {
            "channel": position[0],
            "role": "target",
            "kind": "target",
            "spec": d["target_spec"] and d["target_spec"].describe(),
            "seed": d["seeds"][0],
        }
    ]
    for j in range(n_cov):
        entry = {
            "channel": position[1 + j],
            "role": d["roles"][j],
            "kind": "covariate",
            "informative": informative[j],
            "spec": d["driver_specs"][j].describe(),
            "seed": d["seeds"][1 + j],
            "calibration_mean": float(comp["cal_mean"][j]),
            "calibration_std": float(comp["cal_std"][j]),
        }
        if d["drivers"][j].scale != "window":
            entry["scale"] = d["drivers"][j].scale
        if 1 + j in plan.downstream:
            entry["consequence"] = True
        elif j in d["exposed"] and d["exposed"][j] not in off:
            entry["confounded" if informative[j] else "proxy"] = True
        if 1 + j in plan.links:
            entry["link"] = _link_record(plan.links[1 + j], emitted, hidden)
        if j == d["target_forecast"]:
            entry = {k: entry[k] for k in ("channel", "role", "informative")}
            entry["kind"] = "target_forecast"
        if j in d["issued"]:
            entry["issued"] = d["issued"][j]
        entries.append(entry)
    calibration = comp["calibration"]
    if calibration == "null" and d["n_inf"]:
        # Informative, but only through rules or a forecast of the target
        calibration = "no_effect"
    recipe = {
        "length": length,
        "burn_in": b,
        "null": d["n_inf"] == 0,
        "driver_scale": "standardized",
        "channels": entries,
        "terms": _term_records(plan, comp, position, offset=1),
        "persistence": d["persistence"],
        "target_ar": d["target_ar"],
        "composition": comp["composition"],
        "fallback": "additive"
        if d["composition"] == 1 and not multiplicative
        else None,
        "calibration": calibration,
        "effect_center": comp["center"],
        "effect_scale": comp["scale"],
        "requested_share": None if multiplicative else d["share"],
        "requested_log_std": d["log_std"] if multiplicative else None,
        "realized": comp["realized"],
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
    if any(d["scales"]):
        recipe["unit_effect_scale"] = comp["unit_scale"]
    if factor is not None:
        recipe["count"] = {**d["count"], "factor": factor}
        _rescale_truth(recipe, factor, not multiplicative)
    return channels, out_roles, recipe, parts


def _finish_fixed(
    prior: GroupPrior,
    spec: FixedRegressionSpec,
    plan: _Plan,
    series: list[np.ndarray],
    comp: dict | None,
    recipes: bool,
    components: bool,
):
    if comp is None or not comp["ok"]:
        return "composed target not finite or too large"
    d = plan.data
    b = prior.burn_in
    n_drv = len(d["specs"])
    target = _round_target(comp["y"], d["support"], d["base_seed"])
    latent = np.vstack([target[None], *[s[None] for s in series[:n_drv]]])
    for j, config in d["issued"].items():
        _issue_row(latent, 1 + j, series[j], b, plan, b, config)
    if d["issued"] and not _ok(latent[:, b : b + plan.length]):
        return "observed channels not finite or too large"
    roles = ["target"] + [spec.role] * n_drv
    channels, out_roles, position = prior._emit(latent, roles, d["order"], plan.length)
    parts = _regression_parts(comp, b, plan.length, components)
    if not recipes:
        return channels, out_roles, {}, parts
    used = {i for t in spec.terms for i in t.drivers()}
    recipe = {
        "length": plan.length,
        "burn_in": b,
        "null": not spec.terms,
        "driver_scale": "raw",
        "channels": [
            {
                "channel": position[0],
                "role": "target",
                "kind": "target",
                "spec": None if spec.target is None else spec.target.describe(),
                "seed": d["base_seed"],
            },
            *[
                {
                    "channel": position[1 + j],
                    "role": spec.role,
                    "kind": "covariate",
                    "informative": j in used,
                    "spec": d["specs"][j].describe(),
                    "seed": d["seeds"][j],
                    **({"issued": d["issued"][j]} if j in d["issued"] else {}),
                }
                for j in range(n_drv)
            ],
        ],
        "terms": _term_records(plan, comp, position, offset=1),
        "intercept": spec.intercept,
        "noise_std": spec.noise_std,
        "target_ar": spec.target_ar,
        "fallback": None,
    }
    return channels, out_roles, recipe, parts


def _plan_coupled(
    prior: GroupPrior,
    spec: CoupledSpec,
    rng: np.random.Generator,
    gid: int,
    attempt: int,
) -> _Plan:
    length, total, origin = prior._draw_length(rng)
    n = int(rng.integers(spec.n_channels[0], spec.n_channels[1] + 1))
    base_spec = spec.base_pool[int(rng.integers(len(spec.base_pool)))]
    seeds = _seeds(rng, n)
    mixing = None
    if n >= 2 and "mixing" in spec.couplings:
        strength = float(rng.uniform(*spec.mixing_strength))
        mixing = (strength, rng.normal(0.0, 1.0, (n, n)))
    leadlag = []
    if n >= 2 and "leadlag" in spec.couplings:
        chosen = rng.random(n - 1) < spec.p_leadlag
        if not chosen.any():
            chosen[-1] = True
        for j in range(1, n):
            if not chosen[j - 1]:
                continue
            leadlag.append(
                {
                    "src": int(rng.integers(0, j)),
                    "dst": j,
                    "lag": int(rng.integers(spec.lag_range[0], spec.lag_range[1] + 1)),
                    "sign": 1.0 if rng.random() < 0.5 else -1.0,
                    "noise": float(rng.uniform(*spec.noise_scale)),
                    "eps": rng.normal(size=total),
                }
            )
    target = None
    if spec.targets == "all":
        roles = ["target"] * n
    elif spec.targets == "followers":
        followers = {pair["dst"] for pair in leadlag}
        leaders = {pair["src"] for pair in leadlag} - followers
        roles = ["target"] * n
        for j in sorted(leaders):
            roles[j] = "future" if rng.random() < spec.p_known_future else "past"
    else:
        target = int(rng.integers(n))
        roles = [
            "target"
            if j == target
            else ("future" if rng.random() < spec.p_known_future else "past")
            for j in range(n)
        ]
    order = rng.permutation(n)
    data = {
        "base_spec": base_spec,
        "seeds": seeds,
        "mixing": mixing,
        "leadlag": leadlag,
        "roles": roles,
        "target": target,
        "order": order,
        "issued": _draw_forecasts(
            spec.forecast,
            rng,
            [j for j, role in enumerate(roles) if role == "future"],
        ),
        "request_channels": list(range(n)),
    }
    return _Plan(
        gid, attempt, length, total, [(base_spec, s) for s in seeds], data, origin
    )


def _finish_coupled(
    prior: GroupPrior,
    spec: CoupledSpec,  # noqa: ARG001 (shared finisher signature)
    plan: _Plan,
    series: list[np.ndarray],
    comp: dict | None,  # noqa: ARG001 (shared finisher signature)
    recipes: bool,
    components: bool,  # noqa: ARG001 (shared finisher signature)
):
    d = plan.data
    b = prior.burn_in
    raw = np.stack(series)
    support = d["base_spec"].support
    logs_coupled = support.nonnegative
    if logs_coupled:
        # Couple log sizes; zeros take the calibration-window mean log size
        occurs = raw > 0
        logs = np.log(np.where(occurs, raw, 1.0))
        fill = np.array(
            [
                logs[i, :b][occurs[i, :b]].mean() if occurs[i, :b].any() else 0.0
                for i in range(raw.shape[0])
            ]
        )
        work = np.where(occurs, logs, fill[:, None])
    else:
        work = raw
    z, level, scale = _calibrated(work, b)
    n = raw.shape[0]
    coupling: dict[str, Any] = {}
    if d["mixing"] is not None:
        strength, a = d["mixing"]
        gram = a @ a.T
        diag = np.sqrt(np.diag(gram))
        target = (1.0 - strength) * np.eye(n) + strength * gram / np.outer(diag, diag)
        mix = np.linalg.cholesky(target)
        z = _calibrated(mix @ z, b)[0]
        coupling["mixing"] = {"strength": strength, "matrix": mix.tolist()}
    root = list(range(n))
    ancestors: list[set[int]] = [set() for _ in range(n)]
    if d["leadlag"]:
        pairs = []
        for pair in d["leadlag"]:
            src, dst, lag = pair["src"], pair["dst"], pair["lag"]
            lead = pair["sign"] * _lagged(z[src], lag) + pair["noise"] * pair["eps"]
            z[dst] = _calibrated(lead[None], b)[0][0]
            root[dst] = root[src]
            ancestors[dst] = ancestors[src] | {src}
            pairs.append({k: v for k, v in pair.items() if k != "eps"})
        coupling["leadlag"] = pairs
    out = z * scale[:, None] + level[:, None]
    if logs_coupled:
        with np.errstate(over="ignore"):
            out = np.where(occurs, np.exp(out), 0.0)
    if not _ok(out[:, b:]):
        return "coupled channels not finite or too large"
    out = support.project(out)
    if logs_coupled and support.step is not None:
        # Zeros are the channel's own
        out = np.where(occurs, np.maximum(out, support.step), out)
    for j, config in d["issued"].items():
        _issue_row(out, j, out[j].copy(), b, plan, b, config)
    if d["issued"] and not _ok(out[:, b:]):
        return "observed channels not finite or too large"
    channels, out_roles, position = prior._emit(
        out, d["roles"], d["order"], plan.length
    )
    if not recipes:
        return channels, out_roles, {}, None
    target = d["target"]
    entries = []
    for j in range(n):
        entry = {
            "channel": position[j],
            "role": d["roles"][j],
            "kind": "channel",
            "seed": d["seeds"][j],
            "calibration_mean": float(level[j]),
            "calibration_std": float(scale[j]),
            "leadlag_root": root[j],
        }
        if target is not None:
            entry["derived_from_target"] = target in ancestors[j]
        if j in d["issued"]:
            entry["issued"] = d["issued"][j]
        entries.append(entry)
    recipe = {
        "length": plan.length,
        "burn_in": b,
        "null": None,
        "spec": d["base_spec"].describe(),
        "space": "log" if logs_coupled else "level",
        "channels": entries,
        "coupling": coupling,
        "fallback": None,
    }
    return channels, out_roles, recipe, None


def _varx_lag_matrices(
    spec: VARXSpec, n: int, clusters: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """Random stable lag matrices of the configured structure."""
    mats = []
    for lag in range(spec.lag_order):
        if spec.cross_structure == "dense":
            mats.append(rng.uniform(-0.3, 0.3, (n, n)) * 0.7**lag)
            continue
        own = np.diag(rng.uniform(0.2, 0.6, n))
        if spec.cross_structure == "sparse":
            mask = rng.random((n, n)) < spec.sparsity
            np.fill_diagonal(mask, False)
            cross = mask * rng.uniform(-0.5, 0.5, (n, n))
        else:
            assert clusters is not None
            sizes = np.bincount(clusters)
            totals = rng.uniform(-0.5, 0.5, (n, len(sizes)))
            cross = (totals / sizes)[:, clusters]
        mats.append((own + cross) * 0.7**lag)
    return np.stack(stabilize(mats, VAR_STABILITY))


def _varx_effects(
    spec: VARXSpec, n_regressors: int, n: int, rng: np.random.Generator
) -> np.ndarray:
    """``(n_regressors, N, N)`` regressor effects: own effects on the
    diagonal, cross effects off it."""
    out = np.zeros((n_regressors, n, n))
    for k in range(n_regressors):
        if spec.exog_cross_scale > 0 and n > 1:
            scale = spec.exog_cross_scale / np.sqrt(n - 1)
            out[k] = rng.normal(0.0, scale, (n, n))
        np.fill_diagonal(out[k], rng.normal(0.0, spec.exog_scale, n))
    return out


def _plan_varx(
    prior: GroupPrior,
    spec: VARXSpec,
    rng: np.random.Generator,
    gid: int,
    attempt: int,
) -> _Plan:
    length, total, origin = prior._draw_length(rng)
    n = int(rng.integers(spec.n_targets[0], spec.n_targets[1] + 1))
    clusters = None if spec.n_clusters is None else np.arange(n) * spec.n_clusters // n
    if spec.coef_matrices is not None:
        lag_matrices = np.asarray(spec.coef_matrices, dtype=np.float64)
    else:
        lag_matrices = _varx_lag_matrices(spec, n, clusters, rng)
    data = {
        "n": n,
        "clusters": clusters,
        "lag_matrices": lag_matrices,
        "intercept": np.zeros(n)
        if spec.intercept is None
        else np.asarray(spec.intercept, dtype=np.float64),
        "covariance": np.eye(n)
        if spec.innovation_covariance is None
        else np.asarray(spec.innovation_covariance, dtype=np.float64),
        "shared_effects": rng.normal(0.0, spec.exog_scale, (n, spec.n_shared)),
        "future_effects": _varx_effects(spec, spec.n_future, n, rng),
        "past_effects": _varx_effects(spec, spec.n_past, n, rng),
        "shared_shocks": rng.standard_normal((total, spec.n_shared)),
        "future_shocks": rng.standard_normal((total, n, spec.n_future)),
        "past_shocks": rng.standard_normal((total, n, spec.n_past)),
        "innovations": rng.standard_normal((total, n)),
    }
    n_channels = n + spec.n_shared + n * (spec.n_future + spec.n_past)
    data["order"] = rng.permutation(n_channels)
    return _Plan(gid, attempt, length, total, [], data, origin)


def _finish_varx(
    prior: GroupPrior,
    spec: VARXSpec,
    plan: _Plan,
    series: list[np.ndarray],  # noqa: ARG001 (shared finisher signature)
    comp: dict | None,  # noqa: ARG001 (shared finisher signature)
    recipes: bool,
    components: bool,  # noqa: ARG001 (shared finisher signature)
):
    d = plan.data
    n, total, phi = d["n"], plan.total, spec.exog_persistence
    shared = _unit_ar1(d["shared_shocks"], phi)
    future = _unit_ar1(d["future_shocks"], phi)
    past = _unit_ar1(d["past_shocks"], phi)
    innovations = d["innovations"] @ np.linalg.cholesky(d["covariance"]).T
    drive = d["intercept"] + shared @ d["shared_effects"].T + innovations
    if spec.n_future:
        drive += np.einsum("kij,tjk->ti", d["future_effects"], future)
    if spec.n_past:
        drive[1:] += np.einsum("kij,tjk->ti", d["past_effects"], past[:-1])
    y = _rs_groups.var_filter(
        np.ascontiguousarray(drive).ravel(),
        n,
        np.ascontiguousarray(d["lag_matrices"]).ravel(),
        spec.lag_order,
    ).reshape(total, n)
    if not _ok(y[prior.burn_in :]):
        return "VARX targets not finite or too large"

    latent = [y[:, i] for i in range(n)]
    layout: list[dict[str, Any]] = [
        {"kind": "target", "series": i, "index": 0} for i in range(n)
    ]
    roles = ["target"] * n
    for k in range(spec.n_shared):
        latent.append(shared[:, k])
        layout.append({"kind": "shared", "series": None, "index": k})
        roles.append("future")
    for kind, values, role in (("future", future, "future"), ("past", past, "past")):
        for i in range(n):
            for k in range(values.shape[2]):
                latent.append(values[:, i, k])
                layout.append({"kind": kind, "series": i, "index": k})
                roles.append(role)
    channels, out_roles, position = prior._emit(
        np.stack(latent), roles, d["order"], plan.length
    )
    if not recipes:
        return channels, out_roles, {}, None
    for j, entry in enumerate(layout):
        entry["channel"] = position[j]
        entry["role"] = roles[j]
    recipe = {
        "length": plan.length,
        "burn_in": prior.burn_in,
        "null": spec.n_shared + spec.n_future + spec.n_past == 0,
        "channels": layout,
        "process": _jsonable(
            {
                "lag_matrices": d["lag_matrices"],
                "intercept": d["intercept"],
                "shared_effects": d["shared_effects"],
                "future_effects": d["future_effects"],
                "past_effects": d["past_effects"],
                "innovation_covariance": d["covariance"],
                "exog_persistence": phi,
                "clusters": d["clusters"],
            }
        ),
        "fallback": None,
    }
    return channels, out_roles, recipe, None


def _plan_energy(
    prior: GroupPrior,
    spec: EnergySpec,
    rng: np.random.Generator,
    gid: int,
    attempt: int,
) -> _Plan:
    """Lengths, roles and seeds; the weather itself is drawn at the finish."""
    length, total, origin = prior._draw_length(rng)
    target = spec.targets[int(rng.integers(len(spec.targets)))]
    kinds = _ENERGY_COVARIATES[target]
    lo, hi = spec.n_covariates
    n_cov = min(int(rng.integers(lo, hi + 1)), len(kinds))
    chosen = [kinds[0], *(kinds[1 + i] for i in rng.permutation(len(kinds) - 1))]
    lo, hi = spec.n_distractors
    n_far = int(rng.integers(lo, hi + 1))
    far = [
        _ENERGY_WEATHER[int(rng.integers(len(_ENERGY_WEATHER)))] for _ in range(n_far)
    ]
    layout = [(kind, False) for kind in chosen[:n_cov]] + [(k, True) for k in far]
    forecast = spec.forecast or ForecastSpec(p=0.0)
    data: dict[str, Any] = {
        "target": target,
        "layout": layout,
        "roles": [
            "future" if rng.random() < spec.p_known_future else "past" for _ in layout
        ],
        "issue": _draw_issue(forecast, rng),
        "noise": float(rng.uniform(*spec.noise)),
        "scale": float(10.0 ** rng.uniform(*spec.log10_scale)),
        "utc_offset": int(rng.integers(-11, 13)),
        "season_shift": int(rng.integers(365)),
        "order": rng.permutation(1 + len(layout)),
        "rng": rng,
    }
    draw = np.random.default_rng([data["issue"]["seed"], _FORECAST_STREAM]).random()
    if draw >= forecast.p:
        data["issue"] = None
    return _Plan(gid, attempt, length, total, [], data, origin)


# Covariates of each energy target; the first always enters its response
_ENERGY_COVARIATES: dict[str, tuple[str, ...]] = {
    "load": ("temperature", "irradiance", "cloud", "wind_speed"),
    "solar": ("irradiance", "cloud", "temperature"),
    "wind": ("wind_speed", "temperature"),
    "price": ("load", "renewables", "wind_speed"),
}
_ENERGY_WEATHER = ("temperature", "irradiance", "cloud", "wind_speed")
# Values the energy variables can take; solar and wind power are shares of the
# target's scale
_ENERGY_SUPPORTS: dict[str, Support] = {
    "load": NONNEGATIVE,
    "solar": FRACTION,
    "wind": FRACTION,
    "price": REAL,
    "renewables": NONNEGATIVE,
    "temperature": REAL,
    "irradiance": NONNEGATIVE,
    "cloud": FRACTION,
    "wind_speed": NONNEGATIVE,
}


def _finish_energy(
    prior: GroupPrior,
    spec: EnergySpec,  # noqa: ARG001 (shared finisher signature)
    plan: _Plan,
    series: list[np.ndarray],  # noqa: ARG001 (shared finisher signature)
    comp: dict | None,  # noqa: ARG001 (shared finisher signature)
    recipes: bool,
    components: bool,  # noqa: ARG001 (shared finisher signature)
):
    from synforecast.presets import _steps_per_day

    d, b, rng = plan.data, prior.burn_in, plan.data["rng"]
    steps_per_day = _steps_per_day(prior.freq)
    assert steps_per_day is not None
    start = pd.Timestamp(prior._timestamps(1)[0])
    calendar = SiteCalendar.build(
        start.hour + start.minute / 60.0 + start.second / 3600.0 + d["utc_offset"],
        start.day_of_week,
        start.day_of_year + d["season_shift"],
        steps_per_day,
        -b,
        plan.total,
    )
    weather, site = draw_site(rng, calendar)

    def issued(truth: Weather, stream: int) -> Weather:
        """The group's forecast system applied to a site's latent weather."""
        if d["issue"] is None:
            return truth
        fields = {}
        for k, name in enumerate(("cloud_z", "temperature", "wind_z")):
            x = getattr(truth, name)
            mean, std = _window_stats(x, b)
            fields[name] = x.copy()
            fields[name][b:] = _issue(
                x[b:], mean, std, plan.origin, d["issue"], stream + k
            )
        return replace(truth, **fields)

    forecast = issued(weather, 0)
    kind = d["target"]
    record: dict[str, Any]
    solar_share = 0.0
    response: Any
    if kind == "load":
        load = LoadResponse(rng, calendar)
        solar = SolarResponse(rng)
        if rng.random() < 0.3:
            solar_share = float(rng.uniform(0.05, 0.4))

        def response(w: Weather) -> np.ndarray:
            out = load(w)
            return out - solar_share * solar(w) if solar_share else out

        record = {**load.record, "embedded_solar_share": solar_share}
        d["net_load"] = solar_share > 0
        if solar_share:
            record["solar"] = solar.record
    elif kind == "solar":
        response = SolarResponse(rng)
        record = response.record
    elif kind == "wind":
        response = WindResponse(rng)
        record = response.record
    else:
        response = PriceResponse(rng, calendar, weather, b)
        record = response.record
    signal = response(weather)
    phi = calendar.per_step(float(rng.uniform(0.3, 0.9)))
    noise = d["noise"] * _unit_ar1(rng.standard_normal(plan.total), phi)
    if kind == "price":
        y = signal + noise * _window_stats(signal, b)[1]
        scale = 1.0
    else:
        y = signal * (1.0 + noise)
        scale = d["scale"]
    y = y * scale

    def covariate(name: str, w: Weather) -> np.ndarray:
        if name == "load":
            return response.load(w)
        if name == "renewables":
            return response.renewables(w)
        return getattr(w, name)

    relevant = {
        "load": {"temperature"} | ({"irradiance", "cloud"} if solar_share else set()),
        "solar": {"irradiance", "cloud", "temperature"},
        "wind": {"wind_speed"},
        "price": {"load", "renewables", "wind_speed"},
    }[kind]
    far = far_forecast = None
    far_site = None
    if any(distractor for _, distractor in d["layout"]):
        far, far_site = draw_site(rng, calendar)
        far_forecast = issued(far, 3)
    latent = [y]
    for (name, distractor), role in zip(d["layout"], d["roles"], strict=True):
        if distractor:
            source = far_forecast if role == "future" else far
        else:
            source = forecast if role == "future" else weather
        assert source is not None
        latent.append(covariate(name, source))
    values = np.stack(latent)
    if not _ok(values[:, b:]):
        return "energy channels not finite or too large"
    channels, out_roles, position = prior._emit(
        values, ["target", *d["roles"]], d["order"], plan.length
    )
    informative = [
        not distractor and name in relevant for name, distractor in d["layout"]
    ]
    d["informative"] = {j for j, used in enumerate(informative) if used}
    if not recipes:
        return channels, out_roles, {}, None
    entries: list[dict[str, Any]] = [
        {
            "channel": position[0],
            "role": "target",
            "kind": "target",
            "variable": kind,
        }
    ]
    for j, ((name, distractor), role) in enumerate(
        zip(d["layout"], d["roles"], strict=True)
    ):
        entries.append(
            {
                "channel": position[1 + j],
                "role": role,
                "kind": "covariate",
                "variable": name,
                "informative": informative[j],
                "site": "unrelated" if distractor else "target",
                "observed_as": "forecast"
                if role == "future" and d["issue"] is not None
                else "measurement",
            }
        )
    process = {
        "site": site,
        "response": record,
        "noise": d["noise"],
        "scale": scale,
        "utc_offset": d["utc_offset"],
        "season_shift": d["season_shift"],
        "issued": d["issue"],
    }
    if far_site is not None:
        process["unrelated_site"] = far_site
    recipe = {
        "length": plan.length,
        "burn_in": b,
        "null": False,
        "channels": entries,
        "process": _jsonable(process),
        "fallback": None,
    }
    return channels, out_roles, recipe, None


# ---------------------------------------------------------------------------
# Overlays: which channels receive shared events, and local draws
# ---------------------------------------------------------------------------


def _informative_drivers(mechanism: Mechanism, plan: _Plan) -> set[int]:
    """Driver indices (0-based) that enter the target, for regression mechanisms."""
    if mechanism.kind in ("regression", "energy"):
        return plan.data["informative"]
    used = set()
    for term in plan.data["terms"]:
        used.add(int(term.driver))
        if term.partner is not None:
            used.add(int(term.partner))
    return used


def _request_kinds(mechanism: Mechanism, plan: _Plan) -> list[str]:
    """'target', 'informative', 'covariate' or 'hidden' for every latent series a plan
    draws (shared events with ``apply_to='drivers'``)."""
    kind = mechanism.kind
    if kind == "regression":
        informative = _informative_drivers(mechanism, plan)
        n_cov = len(plan.data["roles"])
        return [
            "target",
            # What follows the target gets its events from it
            *(
                "hidden"
                if 1 + j in plan.downstream
                else "informative"
                if j in informative
                else "covariate"
                for j in range(n_cov)
            ),
            *["hidden"] * (len(plan.requests) - 1 - n_cov),
        ]
    if kind == "fixed":
        informative = _informative_drivers(mechanism, plan)
        n_drv = len(plan.data["specs"])
        kinds = [
            "informative" if j in informative else "covariate" for j in range(n_drv)
        ]
        return kinds + ["target"] * (len(plan.requests) - n_drv)
    if kind == "coupled":
        return [
            "target" if role == "target" else "informative"
            for role in plan.data["roles"]
        ]
    raise ValueError(f"{kind} groups have no drawn latent series to overlay")


def _supports(mechanism: Mechanism, plan: _Plan) -> list[Support]:
    """The support of every channel, in latent order (before the shuffle)."""
    d = plan.data
    if mechanism.kind == "coupled":
        support = d["base_spec"].support
        return [
            support.continuous if j in d["issued"] else support
            for j in range(len(d["roles"]))
        ]
    if mechanism.kind == "energy":
        target = _ENERGY_SUPPORTS[d["target"]].scaled(d["scale"])
        # Load net of the site's own solar generation can be negative
        return [
            REAL if d.get("net_load", False) else target,
            *(_ENERGY_SUPPORTS[name] for name, _ in d["layout"]),
        ]
    if mechanism.kind in ("regression", "fixed"):
        specs = d["driver_specs"] if mechanism.kind == "regression" else d["specs"]
        target = COUNT if d.get("count") is not None else d["support"]
        out = [target, *(spec.support for spec in specs)]
        for j in d.get("issued", {}):
            forecasts_target = j == d.get("target_forecast")
            out[1 + j] = (target if forecasts_target else out[1 + j]).continuous
        return out
    return [REAL] * len(d["order"])


def _keep_supports(
    mechanism: Mechanism,
    plan: _Plan,
    channels: np.ndarray,
    burn_in: int,
    overlaid: bool,
) -> np.ndarray:
    """The emitted channels with every value in its channel's support. A given
    series that leaves the support its history shows is free from there on."""
    d = plan.data
    supports = _supports(mechanism, plan)
    of_target = {0}
    if d.get("target_forecast") is not None:
        of_target.add(1 + d["target_forecast"])
    bounded = d.get("bounded", plan.total) - burn_in
    changed: Any = range(len(d["order"]))
    if mechanism.kind in ("regression", "fixed") and not overlaid:
        # Drawn covariates are in their support; only these are made from others
        changed = of_target | {1 + j for j in d["issued"]}
    out = np.array(channels)
    for row, i in zip(out, d["order"], strict=True):
        if i not in changed:
            continue
        known = slice(bounded if i in of_target else None)
        row[known] = supports[i].project(row[known])
    return out


def _channel_kinds(
    mechanism: Mechanism, plan: _Plan, roles: tuple[str, ...]
) -> list[str]:
    """'target', 'informative' or 'covariate' for every emitted channel;
    every covariate of coupled and VARX groups counts as informative."""
    if mechanism.kind not in ("regression", "fixed", "energy"):
        return ["target" if r == "target" else "informative" for r in roles]
    informative = _informative_drivers(mechanism, plan)
    order = np.asarray(plan.data["order"])
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    kinds = ["covariate"] * len(roles)
    kinds[int(position[0])] = "target"
    for j in informative:
        kinds[int(position[1 + j])] = "informative"
    return kinds


def _receives(kind: str, channels: str) -> bool:
    if kind == "hidden":
        return False
    if channels == "all":
        return True
    if channels == "covariates":
        return kind != "target"
    return kind in ("target", "informative")


def _local_overlay(
    spec: GroupOverlaySpec, seed: int, plan: _Plan, channel: int, length: int
) -> tuple[Any, list[int]]:
    """One channel's local overlay configuration and seeds, from its own
    streams (as pretraining_pool draws an entry's overlays)."""
    from synforecast.overlays import OverlayConfig
    from synforecast.presets import (
        calendar_overlays,
        observability_overlays,
        pretraining_overlays,
    )

    key = [seed, plan.group_id, plan.attempt, _OVERLAY_STREAM, 1 + channel]
    config = OverlayConfig()
    rng = np.random.default_rng(key)
    if rng.random() < spec.local_rate:
        drawn = pretraining_overlays(rng).get("overlays")
        if drawn is not None:
            config = drawn
    observability = np.random.default_rng([*key, _LOCAL_OBSERVABILITY])
    if spec.observability_rate > 0 and observability.random() < spec.observability_rate:
        config = observability_overlays(observability, min(720, max(12, length // 3)))
    calendar = np.random.default_rng([*key, _LOCAL_CALENDAR])
    if spec.calendar_rate > 0 and calendar.random() < spec.calendar_rate:
        config = config.model_copy(update={"calendar": calendar_overlays(calendar)})
    return config, _seeds(np.random.default_rng([*key, _LOCAL_SEEDS]), 3)


_PLANNERS = {
    "regression": _plan_regression,
    "fixed": _plan_fixed,
    "coupled": _plan_coupled,
    "varx": _plan_varx,
    "energy": _plan_energy,
}
_FINISHERS = {
    "regression": _finish_regression,
    "fixed": _finish_fixed,
    "coupled": _finish_coupled,
    "varx": _finish_varx,
    "energy": _finish_energy,
}


# ---------------------------------------------------------------------------
# Probe suite
# ---------------------------------------------------------------------------

_PROBE_RELATIONS: dict[str, tuple[int, list[tuple[str, int, float]]]] = {
    # name: (number of drivers, [(kind, driver, coef), ...])
    "identity": (1, [("linear", 0, 1.0)]),
    "sum": (2, [("linear", 0, 1.0), ("linear", 1, 1.0)]),
    "nonlinear": (
        3,
        [("abs_sqrt", 0, 1.0), ("linear", 1, 1.0), ("quadratic", 2, -1.0)],
    ),
    "quadratic": (1, [("quadratic", 0, 1.0)]),
}


def probe_suite(
    context: int = 24,
    horizon: int = 24,
    target_ar: tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    n_distractors: tuple[int, ...] = (0, 2, 4),
    noise_std: float = 0.1,
    freq: str | int = "h",
) -> dict[str, GroupPrior]:
    """Fixed covariate-extraction probes.

    Relations on unit-variance drivers, with a zero base and small Gaussian
    noise: ``identity`` (``y = x``), ``sum`` (``y = x + w``), ``nonlinear``
    (``y = sqrt|x| + w - z**2``) and ``quadratic`` (``y = x**2``), each with
    target AR feedback ``y[t] += phi * y[t-1]``. Covariates are either known
    in the future and act at lag 0, or observed only in the past and act at
    lag ``horizon``, so the information is available for every lead. Drivers
    are IID Gaussian (``iid``) or a unit-variance AR(1) with coefficient 0.9
    (``smooth``). Distractors are drawn from the same driver spec.

    The task design follows the style of the controlled covariate study of
    Berthelier et al. (2026), https://arxiv.org/abs/2605.12200 (TabPFN-TS vs
    Chronos-2); the exact relations, ranges and driver processes are
    SynForecast's own and not a reproduction of it.

    Pair each probe with :meth:`GroupBatch.shuffle_covariates` and a
    target-only forecast as controls.

    Args:
        context (int): Context length, at least ``horizon`` (default: 24).
        horizon (int): Forecast horizon (default: 24).
        target_ar (tuple[float, ...]): Target AR coefficients
            (default: (0.0, 0.3, 0.6, 0.9)).
        n_distractors (tuple[int, ...]): Distractor counts (default: (0, 2, 4)).
        noise_std (float): Std of the additive noise (default: 0.1).
        freq (str | int): Frequency (default: 'h').

    Returns:
        Dict from probe name ``"{relation}/phi{phi}/{role}/d{n}/{driver}"`` to
        its prior; every prior emits ``context + horizon`` steps.
    """
    from synforecast.generators import SARIMAGenerator

    if context < 1 or horizon < 1:
        raise ValueError("context and horizon must be positive")
    if context < horizon:
        raise ValueError(
            "past-only probes act at lag horizon, so context must be at least "
            "horizon for every lead to see its covariate value"
        )
    order = {"d": 0, "q": 0, "P": 0, "D": 0, "Q": 0}
    drivers = {
        "iid": GeneratorSpec(
            generator=SARIMAGenerator, params={**order, "p": 0, "noise_std": 1.0}
        ),
        "smooth": GeneratorSpec(
            generator=SARIMAGenerator,
            params={
                **order,
                "p": 1,
                "ar_params": [0.9],
                "noise_std": float(np.sqrt(1.0 - 0.81)),
            },
        ),
    }
    length = context + horizon
    probes: dict[str, GroupPrior] = {}
    for relation, (n_drivers, spec_terms) in _PROBE_RELATIONS.items():
        for phi in target_ar:
            for role in ("future", "past"):
                lag = 0 if role == "future" else horizon
                terms = [
                    Term(kind=kind, driver=d, coef=coef, lag=lag)
                    for kind, d, coef in spec_terms
                ]
                for n_dist in n_distractors:
                    for driver_name, driver in drivers.items():
                        mechanism = FixedRegressionSpec(
                            drivers=[driver] * n_drivers,
                            terms=terms,
                            noise_std=noise_std,
                            target_ar=phi,
                            n_distractors=n_dist,
                            role=role,
                        )
                        name = f"{relation}/phi{phi}/{role}/d{n_dist}/{driver_name}"
                        probes[name] = GroupPrior(
                            mechanism=mechanism,
                            length=(length, length),
                            freq=freq,
                            burn_in=max(64, lag + 64),
                        )
    return probes
