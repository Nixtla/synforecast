from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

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
from synforecast.groups.base import _check_range, _jsonable, _ok, _Stream, _window_stats
from synforecast.groups.compose import Composed
from synforecast.groups.forecasts import (
    ForecastSpec,
    _draw_forecast,
    _issue,
)
from synforecast.groups.mechanism import Finished, MechanismSpec, Plan
from synforecast.support import FRACTION, NONNEGATIVE, REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior

EnergyTarget = Literal["load", "solar", "wind", "price"]

# Covariates of each energy target; the first always enters its response
_ENERGY_COVARIATES: dict[str, tuple[str, ...]] = {
    "load": ("temperature", "irradiance", "cloud", "wind_speed"),
    "solar": ("irradiance", "cloud", "temperature"),
    "wind": ("wind_speed", "temperature"),
    "price": ("load", "renewables", "wind_speed"),
}
# Those that enter it always
_ENERGY_RELEVANT: dict[str, set[str]] = {
    "load": {"temperature"},
    "solar": {"irradiance", "cloud", "temperature"},
    "wind": {"wind_speed"},
    "price": {"load", "renewables", "wind_speed"},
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


@dataclass(frozen=True)
class _NetLoad:
    """Load, net of the site's own solar generation."""

    load: LoadResponse
    solar: SolarResponse
    solar_share: float

    @property
    def record(self) -> dict[str, Any]:
        out = {**self.load.record, "embedded_solar_share": self.solar_share}
        return {**out, "solar": self.solar.record} if self.solar_share else out

    def __call__(self, weather: Weather) -> np.ndarray:
        load = self.load(weather)
        if not self.solar_share:
            return load
        return load - self.solar_share * self.solar(weather)


@dataclass(kw_only=True)
class _EnergyPlan(Plan):
    target: EnergyTarget
    # Variable of every covariate, and whether it is of the unrelated site
    layout: list[tuple[str, bool]]
    roles: list[str]
    # The group's forecast system, if it has one
    issue: dict[str, Any] | None
    noise_level: float
    noise: np.ndarray
    scale: float
    utc_offset: int
    season_shift: int
    weather: Weather
    site: dict[str, Any]
    far_weather: Weather | None
    far_site: dict[str, Any] | None
    response: _NetLoad | SolarResponse | WindResponse | PriceResponse

    @property
    def net_load(self) -> bool:
        """Whether the target is net of solar generation, so can be negative."""
        return isinstance(self.response, _NetLoad) and self.response.solar_share > 0

    @property
    def informative(self) -> set[int]:
        """The covariates that enter the target's response."""
        relevant = _ENERGY_RELEVANT[self.target]
        if self.net_load:
            relevant = relevant | {"irradiance", "cloud"}
        return {
            j
            for j, (name, unrelated) in enumerate(self.layout)
            if not unrelated and name in relevant
        }


class EnergySimulation(MechanismSpec):
    """Load, solar, wind power or price driven by simulated weather: the
    mechanism behind :func:`energy_prior`.

    A regression adds the effects of separate covariates to a base series.
    Here the target and its covariates are computed from one simulated site
    instead, which gives them the shapes that physics and markets impose.

    Per group, one site's cloud cover, temperature and wind are drawn as
    latent processes on the prior's calendar, and one target responds to them:

    - ``"load"``: a workday/weekend demand profile raised by heating and
      cooling degrees with thermal inertia, sometimes net of embedded solar;
    - ``"solar"``: photovoltaic output with temperature losses and clipping;
    - ``"wind"``: a power curve with cut-in, rated and cut-out speeds;
    - ``"price"``: a convex supply curve on load net of wind and solar.

    A covariate known in the future is a *forecast*; one that is not
    (probability ``1 - p_known_future``) is the past-only measurement. One
    forecast system (:class:`ForecastSpec`) covers the group: errors enter the
    latent weather, and derived covariates (irradiance, wind speed, the load and
    renewables forecasts of a price group) follow from the forecast weather, so
    they are consistent with each other. With a ``horizon`` on the prior, errors after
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

    _draws_series: ClassVar[bool] = False

    kind: Literal["energy"] = "energy"
    targets: tuple[EnergyTarget, ...] = get_args(EnergyTarget)
    n_covariates: tuple[int, int] = (1, 3)
    n_distractors: tuple[int, int] = (0, 1)
    p_known_future: float = Field(default=0.9, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = ForecastSpec(error=(0.05, 0.6))
    noise: tuple[float, float] = (0.005, 0.05)
    log10_scale: tuple[float, float] = (0.0, 4.0)

    @model_validator(mode="after")
    def _check(self) -> EnergySimulation:
        if not self.targets:
            raise ValueError("targets must not be empty")
        if not 1 <= self.n_covariates[0] <= self.n_covariates[1]:
            raise ValueError("n_covariates must satisfy 1 <= low <= high")
        if not 0 <= self.n_distractors[0] <= self.n_distractors[1]:
            raise ValueError("n_distractors must satisfy 0 <= low <= high")
        _check_range("noise", self.noise, 0.0, 1.0)
        _check_range("log10_scale", self.log10_scale, -6.0, 7.0)
        return self

    def _check_prior(self, prior: GroupPrior) -> None:
        from synforecast.presets import _steps_per_day

        if _steps_per_day(prior.freq) is None:
            raise ValueError(
                "energy groups need a fixed sub-daily freq that divides a day "
                f"('h', '30min', '15min', ...), got {prior.freq!r}"
            )

    def _plan(
        self, prior: GroupPrior, key: list[int], given: Any = None
    ) -> _EnergyPlan:
        from synforecast.presets import _steps_per_day

        rng = _Stream(*key)
        frame = prior._frame(key, rng)
        b, total = prior.burn_in, frame["total"]
        target = self.targets[rng.integers(len(self.targets))]
        kinds = _ENERGY_COVARIATES[target]
        lo, hi = self.n_covariates
        n_cov = min(rng.integers(lo, hi + 1), len(kinds))
        chosen = [kinds[0], *(kinds[1 + i] for i in rng.permutation(len(kinds) - 1))]
        lo, hi = self.n_distractors
        n_far = rng.integers(lo, hi + 1)
        far = [
            _ENERGY_WEATHER[rng.integers(len(_ENERGY_WEATHER))] for _ in range(n_far)
        ]
        layout = [(kind, False) for kind in chosen[:n_cov]] + [(k, True) for k in far]
        roles = [
            "future" if rng.random() < self.p_known_future else "past" for _ in layout
        ]
        issue = _draw_forecast(self.forecast, _Stream(rng.seed()))
        noise_level = rng.uniform(*self.noise)
        scale = float(10.0 ** rng.uniform(*self.log10_scale))
        utc_offset, season_shift = rng.integers(-11, 13), rng.integers(365)
        order = rng.permutation(1 + len(layout))

        # The weather and the response draw whole paths
        paths = np.random.default_rng(rng.seed())
        steps_per_day = _steps_per_day(prior.freq)
        assert steps_per_day is not None
        start = pd.Timestamp(prior._timestamps(1)[0])
        calendar = SiteCalendar.build(
            start.hour + start.minute / 60.0 + start.second / 3600.0 + utc_offset,
            start.day_of_week,
            start.day_of_year + season_shift,
            steps_per_day,
            -b,
            total,
        )
        weather, site = draw_site(paths, calendar)
        response: _NetLoad | SolarResponse | WindResponse | PriceResponse
        if target == "load":
            load, solar = LoadResponse(paths, calendar), SolarResponse(paths)
            net = rng.random() < 0.3
            response = _NetLoad(load, solar, rng.uniform(0.05, 0.4) if net else 0.0)
        elif target == "solar":
            response = SolarResponse(paths)
        elif target == "wind":
            response = WindResponse(paths)
        else:
            response = PriceResponse(paths, calendar, weather, b)
        phi = calendar.per_step(rng.uniform(0.3, 0.9))
        noise = noise_level * _unit_ar1(paths.standard_normal(total), phi)
        far_weather, far_site = draw_site(paths, calendar) if far else (None, None)
        return _EnergyPlan(
            **frame,
            order=order,
            target=target,
            layout=layout,
            roles=roles,
            issue=issue,
            noise_level=noise_level,
            noise=noise,
            scale=1.0 if target == "price" else scale,
            utc_offset=utc_offset,
            season_shift=season_shift,
            weather=weather,
            site=site,
            far_weather=far_weather,
            far_site=far_site,
            response=response,
        )

    def _finish(
        self,
        prior: GroupPrior,
        plan: _EnergyPlan,
        series: list[np.ndarray],
        comp: Composed | None,
        recipes: bool,
        components: bool,
    ) -> Finished | str:
        b, response = prior.burn_in, plan.response

        def issued(truth: Weather | None, stream: int) -> Weather | None:
            """The group's forecast system applied to a site's latent weather."""
            if plan.issue is None or truth is None:
                return truth
            fields = {}
            for k, name in enumerate(("cloud_z", "temperature", "wind_z")):
                x = getattr(truth, name)
                emitted = _issue(x, b, plan, b, plan.issue, stream + k)
                fields[name] = np.concatenate([x[:b], emitted])
            return replace(truth, **fields)

        # By role: what is known in the future is the forecast weather
        site = {"past": plan.weather, "future": issued(plan.weather, 0)}
        far = {"past": plan.far_weather, "future": issued(plan.far_weather, 3)}
        signal = response(plan.weather)
        if plan.target == "price":
            y = signal + plan.noise * _window_stats(signal, b)[1]
        else:
            y = signal * (1.0 + plan.noise) * plan.scale
        latent = [y]
        for (name, unrelated), role in zip(plan.layout, plan.roles, strict=True):
            source = (far if unrelated else site)[role]
            assert source is not None
            if isinstance(response, PriceResponse) and name in ("load", "renewables"):
                latent.append(getattr(response, name)(source))
            else:
                latent.append(getattr(source, name))
        values = np.stack(latent)
        if not _ok(values[:, b:]):
            return "energy channels not finite or too large"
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
                    "site": "unrelated" if unrelated else "target",
                    "observed_as": "forecast" if forecast else "measurement",
                }
            )
        process = {
            "site": plan.site,
            "response": response.record,
            "noise": plan.noise_level,
            "scale": plan.scale,
            "utc_offset": plan.utc_offset,
            "season_shift": plan.season_shift,
            "issued": plan.issue,
        }
        if plan.far_site is not None:
            process["unrelated_site"] = plan.far_site
        recipe = {
            "length": plan.length,
            "burn_in": b,
            "null": False,
            "channels": entries,
            "process": _jsonable(process),
            "fallback": None,
        }
        return Finished(channels, out_roles, recipe)

    def _supports(self, plan: _EnergyPlan) -> list[Support]:
        # Load net of the site's own solar generation can be negative
        target = _ENERGY_SUPPORTS[plan.target].scaled(plan.scale)
        return [
            REAL if plan.net_load else target,
            *(_ENERGY_SUPPORTS[name] for name, _ in plan.layout),
        ]

    def _informative(self, plan: _EnergyPlan) -> set[int]:
        return plan.informative
