"""Groups read off a simulated system, and what a domain has to supply for it."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pydantic import Field, SerializeAsAny, field_validator, model_validator

from synforecast.groups.base import (
    _check_range,
    _jsonable,
    _ok,
    _Spec,
    _Stream,
    _unit_ar1,
    _window_stats,
)
from synforecast.groups.forecasts import ForecastSpec, _draw_forecast, _issue
from synforecast.groups.mechanism import (
    Finished,
    MechanismSpec,
    Plan,
    _reject_latent_overlays,
)
from synforecast.groups.sampling import Draft
from synforecast.support import REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior


@lru_cache(maxsize=256)
def _step_hours(freq: str) -> float | None:
    """Hours between the steps of ``freq``; None if they can differ, as those of
    months, years and business days do."""
    step = pd.tseries.frequencies.to_offset(freq)
    if isinstance(step, offsets.Week):
        return 168.0 * step.n
    if isinstance(step, offsets.Day):
        return 24.0 * step.n
    if isinstance(step, offsets.Tick):
        return pd.Timedelta(step) / pd.Timedelta(hours=1)
    return None


@dataclass(frozen=True)
class Clock:
    """Local time of a system at every step of a path.

    Attributes:
        step_hours (float): Hours between two steps.
        hour (np.ndarray): Hour of the day, in [0, 24).
        day (np.ndarray): Whole days since the first step.
        weekday (np.ndarray): Day of the week; Monday is 0.
        day_of_year (np.ndarray): In [0, 365).
    """

    step_hours: float
    hour: np.ndarray
    day: np.ndarray
    weekday: np.ndarray
    day_of_year: np.ndarray

    @classmethod
    def build(
        cls,
        start_hour: float,
        start_weekday: int,
        start_day_of_year: float,
        step_hours: float,
        first: int,
        total: int,
    ) -> Clock:
        """Clock of steps ``first, ..., first + total - 1`` relative to the
        start, which may lie before it (burn-in)."""
        hours = start_hour + np.arange(first, first + total) * step_hours
        day = np.floor(hours / 24.0 + 1e-9)
        return cls(
            step_hours=step_hours,
            hour=np.clip(hours - 24.0 * day, 0.0, None),
            day=(day - day[0]).astype(np.int64),
            weekday=((start_weekday + day) % 7).astype(np.int64),
            day_of_year=(start_day_of_year + day) % 365.0,
        )

    def per_step(self, hourly_phi: float) -> float:
        """AR coefficient per step of a coefficient given per hour."""
        return float(hourly_phi**self.step_hours)


@dataclass(frozen=True)
class System:
    """One simulated system: its latent paths, and the variables that follow from
    them. Subclasses are frozen dataclasses with a field per latent path and a
    property for every variable derived from them.

    Attributes:
        states (ClassVar[tuple[str, ...]]): Names of the fields with the latent
            paths. The errors of a forecast enter these, and the derived
            variables follow. Needed for forecasts.
        record (dict): The parameters that define the system, for the recipe.
    """

    states: ClassVar[tuple[str, ...]] = ()
    record: dict[str, Any]


class SystemResponse:
    """How a target follows from a :class:`System`. Subclasses implement
    :meth:`__call__`.

    Attributes:
        record (dict): The parameters that define the response, for the recipe.
            Required.
        support (Support): The values of the target. Required.
        informative (frozenset[str]): The variables that enter the target, among
            them the first covariate of the target. Required.
        relative (bool): Whether the target is a share of some level. Then it gets
            a random unit, and noise relative to its level instead of its
            variation (default: True).
    """

    record: dict[str, Any]
    support: Support
    informative: frozenset[str] = frozenset()
    relative: bool = True

    def __call__(self, system: Any) -> np.ndarray:
        """The target without noise."""
        raise NotImplementedError

    def read(self, variable: str, system: Any) -> np.ndarray:
        """A covariate: a variable of the system unless a subclass has others."""
        return getattr(system, variable)


class Simulator(_Spec):
    """What a domain supplies to :class:`SimulationSpec`: its variables, a random
    system, and the response of a target to it.

    A subclass is all that another domain needs. It implements
    :meth:`draw_system`, which returns a :class:`System`, and
    :meth:`draw_response`, which returns a :class:`SystemResponse`, and defines
    the attributes below. Change the ``kind`` when the draws of a simulator change:
    recipes of the earlier one replay with any simulator of the same ``kind`` and
    settings.

    Attributes:
        kind (str): A field whose default is the simulator's own name, in the JSON
            of a prior and in recipes. Instances cannot change it. Required.
        targets (tuple[str, ...]): A field with the kinds of target, equally
            likely. Required.
        covariates (ClassVar[dict[str, tuple[str, ...]]]): The covariates of every
            target; the first is always among them, and enters its response.
            Required.
        supports (ClassVar[dict[str, Support]]): The values of every variable in
            ``covariates`` and ``surroundings``. Required.
        surroundings (ClassVar[tuple[str, ...]]): The variables an unrelated system
            can add as distractors (default: none).

    Example:
        >>> from dataclasses import dataclass
        >>> from typing import ClassVar
        >>> import numpy as np
        >>> from synforecast import GroupPrior, SimulationSpec, Support
        >>> @dataclass(frozen=True)
        ... class Tank(System):
        ...     states: ClassVar[tuple[str, ...]] = ("inflow",)
        ...     inflow: np.ndarray
        >>> class Level(SystemResponse):
        ...     informative = frozenset({"inflow"})
        ...     support = Support()
        ...     relative = False
        ...
        ...     def __init__(self, gain):
        ...         self.record = {"gain": gain}
        ...
        ...     def __call__(self, system):
        ...         return self.record["gain"] * system.inflow
        >>> class TankSimulator(Simulator):
        ...     kind: str = "example tank"
        ...     targets: tuple[str, ...] = ("level",)
        ...     covariates: ClassVar = {"level": ("inflow",)}
        ...     supports: ClassVar = {"inflow": Support()}
        ...
        ...     def draw_system(self, rng, clock):
        ...         return Tank({}, rng.standard_normal(len(clock.hour)))
        ...
        ...     def draw_response(self, target, system, clock, burn_in, rng):
        ...         return Level(gain=float(rng.uniform(1.0, 3.0)))
        >>> spec = SimulationSpec(simulator=TankSimulator(), n_distractors=(0, 0))
        >>> GroupPrior(mechanism=spec).sample(2, seed=0)[0].roles.count("target")
        1
    """

    _kinds: ClassVar[dict[str, type[Simulator]]] = {}

    kind: str
    covariates: ClassVar[dict[str, tuple[str, ...]]]
    surroundings: ClassVar[tuple[str, ...]] = ()
    supports: ClassVar[dict[str, Support]]

    targets: tuple[str, ...]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        kind = cls.model_fields["kind"].default
        if not isinstance(kind, str):
            return  # an abstract simulator
        for name in ("covariates", "supports"):
            if not hasattr(cls, name):
                raise TypeError(f"{cls.__name__} must define {name}")
        known = Simulator._kinds.get(kind, cls)
        # Running the definition of a class again replaces it
        if (known.__module__, known.__qualname__) != (cls.__module__, cls.__qualname__):
            raise TypeError(
                f"{cls.__name__} needs a kind of its own: {known.__name__} is "
                f"{kind!r}, and priors and recipes would confuse the two"
            )
        Simulator._kinds[kind] = cls

    @model_validator(mode="after")
    def _check(self) -> Self:
        cls = type(self)
        kind = cls.model_fields["kind"].default
        if self.kind != kind:
            raise ValueError(
                f"the kind of a {cls.__name__} is {kind!r}, not {self.kind!r}: it "
                "tells JSON and recipes which simulator to use"
            )
        if not self.targets:
            raise ValueError("targets must not be empty")
        if unknown := [t for t in self.targets if not self.covariates.get(t)]:
            raise ValueError(
                f"targets {unknown} have no covariates; {cls.__name__} has them for "
                f"{sorted(self.covariates)}"
            )
        read = {name for t in self.targets for name in self.covariates[t]}
        if missing := sorted((read | set(self.surroundings)) - set(self.supports)):
            raise ValueError(f"{cls.__name__} has no supports for {missing}")
        return self

    def step_hours(self, freq: str | int) -> float:
        """Hours between two steps at ``freq``. Raises if the simulator cannot
        use it: it needs steps of the same length."""
        hours = None if isinstance(freq, int) else _step_hours(freq)
        if hours is None:
            raise ValueError(
                f"the {self.kind} simulator needs a freq whose steps have the same "
                f"length ('h', 'D', 'W', ...), got {freq!r}"
            )
        return hours

    @abstractmethod
    def draw_system(self, rng: np.random.Generator, clock: Clock) -> System:
        """A random system at the times of ``clock``."""

    @abstractmethod
    def draw_response(
        self,
        target: str,
        system: Any,
        clock: Clock,
        burn_in: int,
        rng: np.random.Generator,
    ) -> SystemResponse:
        """A random response of ``target``, which may be sized on the first
        ``burn_in`` steps of the system."""


@dataclass(kw_only=True)
class _SimulationPlan(Plan):
    target: str
    # Variable of every covariate, and whether it is of the unrelated system
    layout: list[tuple[str, bool]]
    roles: list[str]
    # The group's forecast system, if it has one
    issue: dict[str, Any] | None
    noise_level: float
    noise_phi: float
    # The unit of a target that is a share of some level
    scale: float
    utc_offset: int
    season_shift: int
    # Of the generator that draws the systems, the response and the noise
    seed: int
    # Known once the group is simulated: the support of the target, and the
    # covariates that enter its response
    support: Support = REAL
    informative: set[int] = field(default_factory=set)


class SimulationSpec(MechanismSpec):
    """A target and covariates that are all read off one simulated system.

    A regression adds the effects of separate covariates to a base series. Here
    one latent system is simulated, and the target and its covariates are
    computed from it, so they have the shapes and the consistency that the
    system imposes. What is simulated comes from a ``simulator``, one per domain;
    this mechanism is the same for all: it picks the covariates, hides or issues
    their future, adds distractors and records the truth.

    A covariate known in the future is a *forecast*; one that is not
    (probability ``1 - p_known_future``) is the past-only measurement. One
    forecast system (:class:`ForecastSpec`) covers the group: errors enter the
    latent states of the system, and every variable derived from them follows, so
    that forecasts are consistent with each other. With a ``horizon`` on the
    prior, errors after the origin are fresh and grow with the lead time.
    Distractors are variables of an unrelated system.

    Hours and weekdays follow the prior's timestamps, read as UTC and moved to
    the system's own whole-hour offset. The position in the year is drawn per
    group, since every group starts at the prior's ``start_datetime``.

    Args:
        simulator (Simulator): What is simulated, such as an
            :class:`EnergySimulator`.
        n_covariates (tuple[int, int]): Inclusive range of the covariates of
            the target's own system, capped at those a target has; the first one
            always enters the target's response (default: (1, 3)).
        n_distractors (tuple[int, int]): Inclusive range of the covariates of
            an unrelated system (default: (0, 1)).
        p_known_future (float): Probability that a covariate is known in the
            future (default: 0.9).
        forecast (ForecastSpec | None): The group's forecast system. Its ``p``
            is per group; without forecasts, known-future covariates are the
            realized ones (default: ``ForecastSpec(error=(0.05, 0.6))``).
        noise (tuple[float, float]): Range of the target noise, relative to the
            target's level, or to its std if it has no natural level, such as a
            price (default: (0.005, 0.05)).
        log10_scale (tuple[float, float]): Range of the log10 unit of targets
            with a level (default: (0, 4)).
    """

    kind: Literal["simulation"] = "simulation"
    simulator: SerializeAsAny[Simulator]
    n_covariates: tuple[int, int] = (1, 3)
    n_distractors: tuple[int, int] = (0, 1)
    p_known_future: float = Field(default=0.9, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = ForecastSpec(error=(0.05, 0.6))
    noise: tuple[float, float] = (0.005, 0.05)
    log10_scale: tuple[float, float] = (0.0, 4.0)

    @field_validator("simulator", mode="before")
    @classmethod
    def _load_simulator(cls, value: Any) -> Any:
        """A dumped simulator is one of the class with its ``kind``."""
        if isinstance(value, Mapping):
            known = Simulator._kinds.get(str(value.get("kind")))
            if known is None:
                raise ValueError(f"unknown simulator {value.get('kind')!r}")
            return known.model_validate(value)
        return value

    @model_validator(mode="after")
    def _check(self) -> SimulationSpec:
        if not 1 <= self.n_covariates[0] <= self.n_covariates[1]:
            raise ValueError("n_covariates must satisfy 1 <= low <= high")
        if not 0 <= self.n_distractors[0] <= self.n_distractors[1]:
            raise ValueError("n_distractors must satisfy 0 <= low <= high")
        if self.n_distractors[1] > 0 and not self.simulator.surroundings:
            raise ValueError(
                f"{type(self.simulator).__name__} has no surroundings to draw "
                "distractors from: set n_distractors=(0, 0)"
            )
        _check_range("noise", self.noise, 0.0, 1.0)
        _check_range("log10_scale", self.log10_scale, -6.0, 7.0)
        return self

    def _check_prior(self, prior: GroupPrior) -> None:
        _reject_latent_overlays(prior)
        self.simulator.step_hours(prior.freq)

    def _plan(
        self, prior: GroupPrior, key: list[int], given: Any = None
    ) -> _SimulationPlan:
        rng, simulator = _Stream(*key), self.simulator
        frame = prior._frame(key, rng)
        target = simulator.targets[rng.integers(len(simulator.targets))]
        kinds = simulator.covariates[target]
        lo, hi = self.n_covariates
        n_cov = min(rng.integers(lo, hi + 1), len(kinds))
        chosen = [kinds[0], *(kinds[1 + i] for i in rng.permutation(len(kinds) - 1))]
        lo, hi = self.n_distractors
        n_far = rng.integers(lo, hi + 1)
        others = simulator.surroundings
        far = [others[rng.integers(len(others))] for _ in range(n_far)]
        layout = [(kind, False) for kind in chosen[:n_cov]] + [(k, True) for k in far]
        roles = [
            "future" if rng.random() < self.p_known_future else "past" for _ in layout
        ]
        return _SimulationPlan(
            **frame,
            target=target,
            layout=layout,
            roles=roles,
            issue=_draw_forecast(self.forecast, _Stream(rng.seed())),
            noise_level=rng.uniform(*self.noise),
            noise_phi=rng.uniform(0.3, 0.9),
            scale=float(10.0 ** rng.uniform(*self.log10_scale)),
            utc_offset=rng.integers(-11, 13),
            season_shift=rng.integers(365),
            order=rng.permutation(1 + len(layout)),
            seed=rng.seed(),
        )

    def _clock(self, prior: GroupPrior, plan: _SimulationPlan) -> Clock:
        start = pd.Timestamp(prior._timestamps(1)[0])
        hour = start.hour + start.minute / 60.0 + start.second / 3600.0
        return Clock.build(
            hour + plan.utc_offset,
            start.day_of_week,
            start.day_of_year + plan.season_shift,
            self.simulator.step_hours(prior.freq),
            -prior.burn_in,
            plan.total,
        )

    def _finish(
        self, prior: GroupPrior, draft: Draft, recipes: bool, components: bool
    ) -> Finished | str:
        plan = draft.plan
        assert isinstance(plan, _SimulationPlan)
        b, simulator = prior.burn_in, self.simulator
        # Simulated here, one group at a time: a batch of systems takes much memory
        clock, paths = self._clock(prior, plan), np.random.default_rng(plan.seed)
        system = simulator.draw_system(paths, clock)
        response = simulator.draw_response(plan.target, system, clock, b, paths)
        shocks = paths.standard_normal(plan.total)
        noise = plan.noise_level * _unit_ar1(shocks, clock.per_step(plan.noise_phi))
        has_far = any(unrelated for _, unrelated in plan.layout)
        other = simulator.draw_system(paths, clock) if has_far else None
        first = plan.layout[0][0]
        if first not in response.informative:
            raise TypeError(
                f"{type(response).__name__}.informative must name {first!r}, the first "
                f"covariate of {plan.target!r}, which always enters the response"
            )
        plan.informative = {
            j
            for j, (name, unrelated) in enumerate(plan.layout)
            if not unrelated and name in response.informative
        }
        scale = plan.scale if response.relative else 1.0
        plan.support = response.support.scaled(scale)

        # Whether a covariate shows the future of the unrelated system, of its own
        shows = {
            unrelated
            for (_, unrelated), role in zip(plan.layout, plan.roles, strict=True)
            if role == "future"
        }

        def issued(truth: System | None, unrelated: bool, stream: int) -> Any:
            """The group's forecast system applied to the states of a system, if
            a covariate shows it."""
            if plan.issue is None or truth is None or unrelated not in shows:
                return truth
            if not truth.states:
                raise TypeError(
                    f"{type(truth).__name__} must name its latent paths in states, "
                    "which the errors of a forecast enter; or set forecast=None"
                )
            fields: dict[str, Any] = {}
            for k, name in enumerate(truth.states):
                x = getattr(truth, name)
                emitted = _issue(x, b, plan, b, plan.issue, stream + k)
                fields[name] = np.concatenate([x[:b], emitted])
            return replace(truth, **fields)

        # By role: what is known in the future is the forecast system
        own = {"past": system, "future": issued(system, False, 0)}
        far = {"past": other, "future": issued(other, True, len(system.states))}
        signal = response(system)
        if response.relative:
            y = signal * (1.0 + noise) * scale
        else:
            y = signal + noise * _window_stats(signal, b)[1]
        latent = [y]
        for (name, unrelated), role in zip(plan.layout, plan.roles, strict=True):
            latent.append(response.read(name, (far if unrelated else own)[role]))
        channels, out_roles, position = prior._emit(
            latent, ["target", *plan.roles], plan.order, plan.length
        )
        if not _ok(channels):
            return "simulated channels not finite or too large"
        if not recipes:
            return Finished(channels, out_roles, {})
        entries: list[dict[str, Any]] = [
            {
                "channel": position[0],
                "role": "target",
                "kind": "target",
                "variable": plan.target,
            }
        ]
        for j, ((name, unrelated), role) in enumerate(
            zip(plan.layout, plan.roles, strict=True)
        ):
            forecast = role == "future" and plan.issue is not None
            entries.append(
                {
                    "channel": position[1 + j],
                    "role": role,
                    "kind": "covariate",
                    "variable": name,
                    "informative": j in plan.informative,
                    "system": "unrelated" if unrelated else "target",
                    "observed_as": "forecast" if forecast else "measurement",
                }
            )
        process = {
            "simulator": self.simulator.kind,
            "system": system.record,
            "response": response.record,
            "noise": plan.noise_level,
            "scale": scale,
            "utc_offset": plan.utc_offset,
            "season_shift": plan.season_shift,
            "issued": plan.issue,
        }
        if other is not None:
            process["unrelated_system"] = other.record
        recipe = {
            "length": plan.length,
            "burn_in": b,
            "null": False,
            "channels": entries,
            "process": _jsonable(process),
            "fallback": None,
        }
        return Finished(channels, out_roles, recipe)

    def _supports(self, plan: _SimulationPlan) -> list[Support]:
        supports = [self.simulator.supports[name] for name, _ in plan.layout]
        return [
            plan.support,
            *(
                s.continuous if role == "future" and plan.issue is not None else s
                for s, role in zip(supports, plan.roles, strict=True)
            ),
        ]

    def _informative(self, plan: _SimulationPlan) -> set[int]:
        return plan.informative
