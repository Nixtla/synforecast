"""Groups read off a simulated system, and what a domain has to supply for it."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar, Literal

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
from synforecast.support import Support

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
    """Local time of a system at every step of a path."""

    step_hours: float
    # Hour of the day, and days since the first step
    hour: np.ndarray
    day: np.ndarray
    # Monday is 0
    weekday: np.ndarray
    # In [0, 365)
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
    """One simulated system. Subclasses are frozen dataclasses: ``states`` names
    the fields with its latent paths, which the errors of a forecast enter, and
    every variable derived from them is a property."""

    states: ClassVar[tuple[str, ...]] = ()
    # The parameters that define the system
    record: dict[str, Any]


class SystemResponse:
    """How a target follows from a :class:`System`."""

    # The parameters that define it
    record: dict[str, Any]
    # The variables that enter it
    informative: frozenset[str] = frozenset()
    support: Support
    # Whether it is a share of some level: then the target gets a random unit,
    # and noise relative to its level instead of its variation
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

    A subclass is all that another domain needs. It gives its field ``kind`` a
    default of its own, which names it in the JSON of a prior and in recipes, and
    implements :meth:`draw_system`, which returns a :class:`System`, and
    :meth:`draw_response`, which returns a :class:`SystemResponse`. Change the
    ``kind`` when the draws of a simulator change: recipes of the earlier one
    replay with any simulator of the same ``kind`` and settings.
    """

    _kinds: ClassVar[dict[str, type[Simulator]]] = {}

    kind: str
    # The covariates of every target; the first is always among them
    covariates: ClassVar[dict[str, tuple[str, ...]]]
    # The variables an unrelated system can add as distractors
    surroundings: ClassVar[tuple[str, ...]]
    # The values every covariate can take
    supports: ClassVar[dict[str, Support]]

    targets: tuple[str, ...]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        kind = cls.model_fields["kind"].default
        if not isinstance(kind, str):
            return  # an abstract simulator
        known = Simulator._kinds.get(kind, cls)
        # Running the definition of a class again replaces it
        if (known.__module__, known.__qualname__) != (cls.__module__, cls.__qualname__):
            raise TypeError(
                f"{cls.__name__} needs a kind of its own: {known.__name__} is "
                f"{kind!r}, and priors and recipes would confuse the two"
            )
        Simulator._kinds[kind] = cls

    @field_validator("targets")
    @classmethod
    def _check_targets(cls, targets: tuple[str, ...]) -> tuple[str, ...]:
        if not targets:
            raise ValueError("targets must not be empty")
        return targets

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
    def draw_system(self, paths: np.random.Generator, clock: Clock) -> System:
        """A random system at the times of ``clock``."""

    @abstractmethod
    def draw_response(
        self,
        target: str,
        system: Any,
        clock: Clock,
        burn_in: int,
        rng: _Stream,
        paths: np.random.Generator,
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
    noise: np.ndarray
    scale: float
    utc_offset: int
    season_shift: int
    system: System
    unrelated: System | None
    response: SystemResponse

    @property
    def informative(self) -> set[int]:
        """The covariates that enter the target's response."""
        return {
            j
            for j, (name, unrelated) in enumerate(self.layout)
            if not unrelated and name in self.response.informative
        }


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
        b, total = prior.burn_in, frame["total"]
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
        issue = _draw_forecast(self.forecast, _Stream(rng.seed()))
        noise_level = rng.uniform(*self.noise)
        scale = float(10.0 ** rng.uniform(*self.log10_scale))
        utc_offset, season_shift = rng.integers(-11, 13), rng.integers(365)
        order = rng.permutation(1 + len(layout))

        # The system and the response draw whole paths
        paths = np.random.default_rng(rng.seed())
        start = pd.Timestamp(prior._timestamps(1)[0])
        clock = Clock.build(
            start.hour + start.minute / 60.0 + start.second / 3600.0 + utc_offset,
            start.day_of_week,
            start.day_of_year + season_shift,
            simulator.step_hours(prior.freq),
            -b,
            total,
        )
        system = simulator.draw_system(paths, clock)
        response = simulator.draw_response(target, system, clock, b, rng, paths)
        phi = clock.per_step(rng.uniform(0.3, 0.9))
        noise = noise_level * _unit_ar1(paths.standard_normal(total), phi)
        return _SimulationPlan(
            **frame,
            order=order,
            target=target,
            layout=layout,
            roles=roles,
            issue=issue,
            noise_level=noise_level,
            noise=noise,
            scale=scale if response.relative else 1.0,
            utc_offset=utc_offset,
            season_shift=season_shift,
            system=system,
            unrelated=simulator.draw_system(paths, clock) if far else None,
            response=response,
        )

    def _finish(
        self, prior: GroupPrior, draft: Draft, recipes: bool, components: bool
    ) -> Finished | str:
        plan = draft.plan
        assert isinstance(plan, _SimulationPlan)
        b, response = prior.burn_in, plan.response

        def issued(truth: System | None, stream: int) -> System | None:
            """The group's forecast system applied to the states of a system."""
            if plan.issue is None or truth is None:
                return truth
            fields: dict[str, Any] = {}
            for k, name in enumerate(truth.states):
                x = getattr(truth, name)
                emitted = _issue(x, b, plan, b, plan.issue, stream + k)
                fields[name] = np.concatenate([x[:b], emitted])
            return replace(truth, **fields)

        # By role: what is known in the future is the forecast system
        n_states = len(plan.system.states)
        own = {"past": plan.system, "future": issued(plan.system, 0)}
        far = {"past": plan.unrelated, "future": issued(plan.unrelated, n_states)}
        signal = response(plan.system)
        if response.relative:
            y = signal * (1.0 + plan.noise) * plan.scale
        else:
            y = signal + plan.noise * _window_stats(signal, b)[1]
        values = np.stack(
            [
                y,
                *(
                    response.read(name, (far if unrelated else own)[role])
                    for (name, unrelated), role in zip(
                        plan.layout, plan.roles, strict=True
                    )
                ),
            ]
        )
        if not _ok(values[:, b:]):
            return "simulated channels not finite or too large"
        channels, out_roles, position = prior._emit(
            values, ["target", *plan.roles], plan.order, plan.length
        )
        if not recipes:
            return Finished(channels, out_roles, {})
        informative = plan.informative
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
                    "informative": j in informative,
                    "system": "unrelated" if unrelated else "target",
                    "observed_as": "forecast" if forecast else "measurement",
                }
            )
        process = {
            "simulator": self.simulator.kind,
            "system": plan.system.record,
            "response": response.record,
            "noise": plan.noise_level,
            "scale": plan.scale,
            "utc_offset": plan.utc_offset,
            "season_shift": plan.season_shift,
            "issued": plan.issue,
        }
        if plan.unrelated is not None:
            process["unrelated_system"] = plan.unrelated.record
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
            plan.response.support.scaled(plan.scale),
            *(
                s.continuous if role == "future" and plan.issue is not None else s
                for s, role in zip(supports, plan.roles, strict=True)
            ),
        ]

    def _informative(self, plan: _SimulationPlan) -> set[int]:
        return plan.informative
