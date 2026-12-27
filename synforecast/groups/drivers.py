from __future__ import annotations

from typing import Any, ClassVar, Literal, get_args

import numpy as np
from pydantic import Field, field_validator, model_validator

from synforecast.groups.base import _check_range, _Spec
from synforecast.groups.forecasts import ForecastSpec
from synforecast.groups.series import GeneratorSpec, default_modulator_pool
from synforecast.groups.terms import EdgeKind, _EdgePrior

DriverScale = Literal["window", "unit", "relative"]
_SCALE_CODES = {k: i for i, k in enumerate(get_args(DriverScale))}
# Where a covariate rests until a target that starts late opens, for whatever
# responds to it: at zero, at its mean on the calibration window, or at zero only if
# that is a usual value of it, and at its mean otherwise
Rest = Literal["zero", "mean", "usual"]
# Edges that vanish at rest: the only ones sampled for unit and relative drivers
_REST_KINDS = frozenset({"linear", "saturating"})


class Response(_EdgePrior):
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
            damped; needs ``p_adstock`` (default: 0).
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
            covariate shows. Only for series of events, which last as long as
            they are not zero (default: (0, 0), every event has the same
            effect).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"event_effect_std"})

    kind: Literal["response"] = "response"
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
        if not self.modulator_pool:
            raise ValueError("modulator_pool must not be empty")
        if self.p_lead > 0 and self.max_lead < 1:
            raise ValueError("p_lead needs max_lead >= 1")
        if self.p_oscillation > 0 and self.p_adstock == 0:
            raise ValueError("p_oscillation needs p_adstock, whose decay damps it")
        _check_range("oscillation_period", self.oscillation_period, 2.0, np.inf)
        _check_range("rebound", self.rebound, 0.0, 1.0)
        _check_range("modulation_depth", self.modulation_depth, 0.0, 1.0)
        _check_range("event_effect_std", self.event_effect_std, 0.0, 3.0)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag any term can read."""
        return super().largest_lag + int(self.p_rebound > 0)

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
        backlog (tuple[float, float]): Range of the share of what waits that is
            still there at the next step, also while a :class:`Closure` shuts
            the target down; the rest gives up (default: (0.5, 1)).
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


class Link(_EdgePrior):
    """How a covariate follows its cause, or causes: the prior of the links of
    :class:`LinkedDrivers`.

    The covariate keeps dynamics of its own, and a ``share`` of it comes from
    its cause. What that means depends on the covariate:

    - A covariate drawn by an :class:`~synforecast.generators.EventGenerator`
      or :class:`~synforecast.generators.PriceGenerator` takes part in that
      share of the events of its cause: the flag is on, or the price is
      discounted. Its own settings for when events happen (share, duration,
      period) are not used. The events of a price are its promotions, not its
      regular changes. If the cause has no events, its highest values are the
      events (``event_share``), or its lowest for a price class that is not
      from this library.
    - Any other covariate gets that share of its variance from its cause, which
      enters through a sampled edge kind, lag and direction, as in
      :class:`Response`. The covariate keeps its own level, variance and
      support. Non-negative covariates without an upper bound follow in logs
      and keep their own zeros.

    A covariate with several causes takes part in the events of all of them, or
    gets the share from a sum of its causes with random weights.

    A random walk as the cause of stationary covariates makes them
    cointegrated.

    The scales of a covariate and its causes, and how high the events of a
    cause are, come from the steps before the forecast origin, or from all steps
    in a prior without a ``horizon``.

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
        sign (int | None): Direction, 1 or -1. A covariate that gets a share of
            its variance rises with its cause, or falls with -1, also if the
            cause is a series of events; None draws one of the two. For a
            covariate that takes part in events, the highest values of its cause
            are the events, or the lowest with -1; None is 1. It joins the
            events of a cause that has them whatever the sign (default: None).
        event_share (tuple[float, float]): Range of the share of steps that
            count as events of a cause that has none itself. A cause
            that stays at its highest value for longer has all of those steps
            as events. At 0 no step is an event, and at 1 every step is
            (default: (0.05, 0.3)).
    """

    edge_kinds: tuple[EdgeKind, ...] = ("linear", "saturating")
    max_lag: int = Field(default=0, ge=0)
    p_adstock: float = Field(default=0.0, ge=0.0, le=1.0)
    share: tuple[float, float] = (0.3, 0.9)
    sign: Literal[-1, 1] | None = None
    event_share: tuple[float, float] = (0.05, 0.3)

    @model_validator(mode="after")
    def _check(self) -> Link:
        _check_range("share", self.share, 0.0, 1.0)
        _check_range("event_share", self.event_share, 0.0, 1.0)
        return self


class LateStart(_Spec):
    """Targets that start shortly before the forecast origin: a new store, or a
    new product.

    Their history shows little of how they respond to covariates, and what is
    planned after the origin can lie far outside it. The strength of the effects
    is that of any other target: it is set on the calibration window, which
    comes before the opening and is never shown.

    A non-negative target is zero before its opening, or missing. Any other
    target is missing there: only its records start late. The demand itself
    runs on unseen before the opening, but none of it waits for a
    :class:`Capacity`. Covariates with ``starts_with_target`` are empty until then
    too, and that is what the target and the covariates that follow them respond
    to, so none of their earlier promotions has an effect after the opening. With
    ``scale='window'``, one whose mean is more than three stds above zero on the
    calibration window, such as a number of visitors, is at that mean for them
    instead: zero would be an extreme value of it, not the absence of an effect.
    The other covariates keep their history, and with it their effect.

    The hidden ``source`` of :class:`LinkedDrivers` cannot start with the target.
    Where the target responds to it (``p_proxy``, ``p_confounded``), its events
    from before the opening can still have an effect afterwards, through a lag, a
    distributed lag, a rebound or persistence, while the covariates that start
    with the target show none of them.

    A group in which nothing is sold, or shown, between the opening and the origin
    is redrawn, and does not start late on the last of the prior's
    ``max_redraws``. So slightly fewer than ``p`` of the groups start late if
    demand is sparse. Needs a prior with a ``horizon``.

    Args:
        p (float): Probability that a target starts late (default: 0.1).
        min_steps (int): Fewest steps between the opening and the origin
            (default: 1).
        max_share (float): Most of them, as a share of the history. The number
            is log-uniform in between; a history too short for ``min_steps``
            does not start late (default: 0.5).
        ramp (tuple[int, int]): Inclusive range of the number of steps before a
            non-negative target is at its full level, which it approaches in
            equal parts (default: (0, 8)).
        p_missing (float): Probability that a non-negative target is missing
            before the opening, instead of zero (default: 0.3).
    """

    p: float = Field(default=0.1, ge=0.0, le=1.0)
    min_steps: int = Field(default=1, ge=1)
    max_share: float = Field(default=0.5, gt=0.0, lt=1.0)
    ramp: tuple[int, int] = (0, 8)
    p_missing: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> LateStart:
        if not 0 <= self.ramp[0] <= self.ramp[1]:
            raise ValueError("ramp must satisfy 0 <= low <= high")
        return self


class _Driver(_Spec):
    """A series the target can respond to."""

    _optional: ClassVar[frozenset[str]] = frozenset({"response", "scale", "sign"})

    series: GeneratorSpec
    # No discriminator: pydantic 2.0 cannot nest a model with a discriminated field
    response: Response | Closure | Capacity | None = None
    scale: DriverScale = "window"
    sign: Literal[-1, 1] | None = None

    @model_validator(mode="after")
    def _check_response(self) -> _Driver:
        response = self.response
        if isinstance(response, (Closure, Capacity)) and (
            self.scale != "window" or self.sign is not None
        ):
            raise ValueError("a closure or capacity takes no scale and no sign")
        if isinstance(response, Capacity) and not self.series.support.nonnegative:
            raise ValueError("a capacity needs a series with a non-negative support")
        if (
            isinstance(response, Response)
            and response.event_effect_std[1] > 0
            and not self.series.is_events
        ):
            raise ValueError(
                "event_effect_std needs a series of events: an EventGenerator or "
                f"a binary support, got {self.series.name}"
            )
        return self


class _Covariate(_Driver):
    """A series with a channel."""

    _optional: ClassVar[frozenset[str]] = _Driver._optional | {
        "p_known_future",
        "forecast",
        "starts_with_target",
    }

    p_known_future: float | None = Field(default=None, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = None
    starts_with_target: bool = False

    @property
    def before_opening(self) -> float:
        """What the covariate holds before a target starts that it starts with:
        nothing is on promotion, but there is no price yet."""
        series = self.series
        rests = series.is_events or series.support.low == 0
        return 0.0 if rests and series.generator.nature != "price" else np.nan

    @property
    def neutral(self) -> Rest:
        """Where the target responds to it as if the covariate were not there."""
        if self.scale == "unit":
            return "zero"
        if (
            self.scale == "relative"
            or self.before_opening != 0
            or isinstance(self.response, Capacity)
        ):
            return "mean"
        # Zero is far outside the values of a series with a high level
        events = self.series.is_events or isinstance(self.response, Closure)
        return "zero" if events else "usual"


class DriverSpec(_Covariate):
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
        scale (str): The units in which the covariate enters its effect.
            ``'window'`` standardizes it on the calibration window. Sparse
            covariates have no usable window statistics, so ``'unit'`` takes the
            values as they are (event flags) and ``'relative'`` takes relative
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
            known in the future. None takes the mechanism's, unless the series
            is set in advance (see :class:`ForecastSpec`) or the covariate is a
            closure or capacity (default: None).
        starts_with_target (bool): Whether the covariate starts with a target
            that starts late (:class:`LateStart`), as the promotions of a store
            do, or has a full history, as the weather does. Until then events
            and series with a lower bound of zero are zero, and prices and other
            series are missing (default: False).
        weight (float): Chance of being drawn relative to the other entries of
            the pool (default: 1).

    Example:
        >>> from synforecast import GroupPrior, RegressionSpec
        >>> from synforecast.generators import PriceGenerator
        >>> price = DriverSpec(
        ...     series=GeneratorSpec(generator=PriceGenerator, support="nonnegative"),
        ...     response=Response(max_lag=0, p_rebound=0.4),
        ...     scale="relative",
        ...     sign=-1,
        ... )
        >>> prior = GroupPrior(mechanism=RegressionSpec(driver_pool=[price]))
    """

    _optional: ClassVar[frozenset[str]] = _Covariate._optional | {"weight"}

    weight: float = Field(default=1.0, gt=0.0)


class SourceSpec(_Driver):
    """The hidden cause of :class:`LinkedDrivers`.

    An :class:`~synforecast.generators.EventGenerator`, or a series with a
    binary support, is a series of events, which last as long as it is not zero.

    Args:
        series (GeneratorSpec): Dynamics of the cause.
        response (Response | Closure | Capacity | None): How the target responds
            to it, in groups where it does (``p_proxy``, ``p_confounded``); None
            takes the mechanism's (default: None).
        scale (str): The units of that response, as in :class:`DriverSpec`
            (default: 'window').
        sign (int | None): Its direction, as in :class:`DriverSpec`
            (default: None).

    It always has a full history, also when the target starts late (see
    :class:`LateStart`).
    """


class FollowerSpec(_Covariate):
    """A covariate of :class:`LinkedDrivers`, which follows a cause.

    Args:
        series (GeneratorSpec): Dynamics of its own. Events need an
            :class:`~synforecast.generators.EventGenerator`.
        response, scale, sign, p_known_future, forecast, starts_with_target:
            As in :class:`DriverSpec`.
        link (Link | None): How the covariate follows its cause; None takes the
            ``link`` of its :class:`LinkedDrivers` (default: None).
    """

    _optional: ClassVar[frozenset[str]] = _Covariate._optional | {"link"}

    link: Link | None = None

    @model_validator(mode="after")
    def _check(self) -> FollowerSpec:
        if self.series.is_events and not self.series.joins_events:
            raise ValueError(
                "a series of events that follows another needs an "
                f"EventGenerator, got {self.series.name}"
            )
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
      which help to predict the target and have no effect of their own. One that
      causes the hidden series has an indirect effect.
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
        source (SourceSpec | GeneratorSpec): The hidden cause, and how the
            target responds to it.
        drivers (list[FollowerSpec | GeneratorSpec]): The covariates.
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
        >>> from synforecast import GroupPrior, RegressionSpec
        >>> from synforecast.generators import EventGenerator, PriceGenerator
        >>> price = GeneratorSpec(generator=PriceGenerator, support="nonnegative")
        >>> flag = GeneratorSpec(generator=EventGenerator, support="binary")
        >>> promotion = LinkedDrivers(
        ...     source=flag,
        ...     drivers=[
        ...         FollowerSpec(series=price, scale="relative", sign=-1),
        ...         FollowerSpec(series=flag, scale="unit", sign=1),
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

    source: SourceSpec
    drivers: tuple[FollowerSpec, ...] = Field(min_length=2)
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
        return _wrap(SourceSpec, source)

    @field_validator("drivers", mode="before")
    @classmethod
    def _wrap_series(cls, drivers: Any) -> Any:
        return _wrap(FollowerSpec, drivers)

    @model_validator(mode="after")
    def _check(self) -> LinkedDrivers:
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


def _wrap(cls: type[_Driver], entries: Any) -> Any:
    """``entries`` with bare generator specs made a ``cls`` with every default."""
    if isinstance(entries, (list, tuple)):
        return tuple(_wrap(cls, entry) for entry in entries)
    return cls(series=entries) if isinstance(entries, GeneratorSpec) else entries
