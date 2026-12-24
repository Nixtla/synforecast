"""The energy domain: weather, and the load, power and prices that follow.

One site's cloud cover, temperature and wind are latent AR processes on a
calendar. Load, solar, wind power and price are deterministic responses to
weather, so the same response evaluated on *forecast* weather gives a
physically consistent forecast of the target's drivers.

References: clear-sky irradiance after Haurwitz (1945) and its attenuation by
cloud cover after Kasten and Czeplak (1980).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, get_args

import numpy as np

from synforecast._lib import groups as _rs_groups
from synforecast.groups.base import _Stream, _unit_ar1
from synforecast.groups.simulation import Calendar, Response, Simulator, System
from synforecast.support import FRACTION, NONNEGATIVE, REAL, Support

EnergyTarget = Literal["load", "solar", "wind", "price"]

# Kasten-Czeplak attenuation of clear-sky irradiance by cloud cover
_CLOUD_LOSS, _CLOUD_POWER = 0.75, 3.4
_TAU = 2.0 * np.pi


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


@dataclass(frozen=True)
class Weather(System):
    """Weather of one site: the Gaussian latents and what they imply."""

    states: ClassVar[tuple[str, ...]] = ("cloud_z", "temperature", "wind_z")
    cloud_z: np.ndarray
    temperature: np.ndarray
    wind_z: np.ndarray
    site: Site

    @property
    def cloud(self) -> np.ndarray:
        """Cloud cover in [0, 1]."""
        return _logistic(self.site.cloud_gain * self.cloud_z + self.site.cloud_mean)

    @property
    def irradiance(self) -> np.ndarray:
        """Global horizontal irradiance in W/m^2."""
        return self.site.clear_sky * (1.0 - _CLOUD_LOSS * self.cloud**_CLOUD_POWER)

    @property
    def wind_speed(self) -> np.ndarray:
        """Weibull-distributed wind speed in m/s."""
        # Normal quantile to Weibull through a logistic approximation of the
        # normal CDF, which keeps the map monotone and cheap.
        survival = np.clip(_logistic(-1.702 * self.wind_z), 1e-9, 1.0)
        return self.site.wind_scale * (-np.log(survival)) ** (
            1.0 / self.site.wind_shape
        )


@dataclass(frozen=True)
class Site:
    """Fixed properties of a site."""

    clear_sky: np.ndarray
    cloud_gain: float
    cloud_mean: float
    wind_scale: float
    wind_shape: float
    latitude: float


def draw_weather(rng: np.random.Generator, calendar: Calendar) -> Weather:
    """Weather of a random site."""
    n = calendar.hour.shape[0]
    north = rng.random() < 0.75
    latitude = float(rng.uniform(25.0, 60.0) if north else rng.uniform(-45.0, -10.0))
    declination = np.deg2rad(23.45) * np.sin(
        _TAU * (284.0 + calendar.day_of_year) / 365.0
    )
    angle = np.deg2rad(15.0 * (calendar.hour - 12.0))
    lat = np.deg2rad(latitude)
    elevation = np.clip(
        np.sin(lat) * np.sin(declination)
        + np.cos(lat) * np.cos(declination) * np.cos(angle),
        0.0,
        None,
    )
    safe = np.maximum(elevation, 0.01)
    clear_sky = np.where(elevation > 0.01, 1098.0 * safe * np.exp(-0.057 / safe), 0.0)

    warmest = 200.0 if north else 20.0
    season = np.cos(
        _TAU * (calendar.day_of_year + calendar.hour / 24.0 - warmest) / 365.0
    )
    phi = {
        "cloud": float(rng.uniform(0.85, 0.97)),
        "temperature": float(rng.uniform(0.95, 0.99)),
        "wind": float(rng.uniform(0.85, 0.97)),
    }
    cloud_z = _unit_ar1(rng.standard_normal(n), calendar.per_step(phi["cloud"]))
    site = Site(
        clear_sky=clear_sky,
        cloud_gain=float(rng.uniform(1.5, 3.0)),
        cloud_mean=float(rng.normal(0.4, 1.0)),
        wind_scale=float(rng.uniform(5.0, 10.0)),
        wind_shape=float(rng.uniform(1.6, 2.6)),
        latitude=latitude,
    )
    mean = float(rng.uniform(-5.0, 25.0))
    yearly, daily, synoptic = (
        float(rng.uniform(*r)) for r in ((3.0, 13.0), (2.0, 8.0), (2.0, 6.0))
    )
    warmest_hour = float(rng.uniform(13.0, 16.0))
    cloud = _logistic(site.cloud_gain * cloud_z + site.cloud_mean)
    # Clouds damp the daily temperature cycle
    diurnal = np.cos(_TAU * (calendar.hour - warmest_hour) / 24.0) * (1 - 0.45 * cloud)
    temperature = (
        mean
        + yearly * season
        + daily * diurnal
        + synoptic
        * _unit_ar1(rng.standard_normal(n), calendar.per_step(phi["temperature"]))
    )
    wind_z = _unit_ar1(rng.standard_normal(n), calendar.per_step(phi["wind"]))
    record = {
        "latitude": latitude,
        "cloud_gain": site.cloud_gain,
        "cloud_mean": site.cloud_mean,
        "wind_scale": site.wind_scale,
        "wind_shape": site.wind_shape,
        "temperature_mean": mean,
        "temperature_yearly": yearly,
        "temperature_daily": daily,
        "temperature_synoptic": synoptic,
        "hourly_phi": phi,
    }
    return Weather(record, cloud_z, temperature, wind_z, site)


def _daily_profile(rng: np.random.Generator, hour: np.ndarray) -> np.ndarray:
    """A smooth daily profile with a night trough, standardized over a day."""
    grid = np.arange(96) * 0.25
    out, ref = np.zeros_like(hour), np.zeros_like(grid)
    trough = float(rng.uniform(2.0, 5.0))
    waves = [(1, -float(rng.uniform(0.5, 1.5)), trough)]
    for k in range(1, int(rng.integers(2, 5)) + 1):
        waves.append((k, float(rng.normal(0.0, 0.7 / k)), float(rng.uniform(0, 24))))
    for k, size, phase in waves:
        out += size * np.cos(_TAU * k * (hour - phase) / 24.0)
        ref += size * np.cos(_TAU * k * (grid - phase) / 24.0)
    return (out - ref.mean()) / max(float(ref.std()), 1e-9)


class LoadResponse(Response):
    """Demand: a day-type profile raised by heating and cooling degrees."""

    informative = frozenset({"temperature"})
    support = NONNEGATIVE

    def __init__(self, rng: np.random.Generator, calendar: Calendar) -> None:
        workday = _daily_profile(rng, calendar.hour)
        weekend = 0.5 * workday + 0.5 * _daily_profile(rng, calendar.hour)
        amplitude = float(rng.uniform(0.1, 0.35))
        saturday, sunday = float(rng.uniform(0.8, 0.97)), float(rng.uniform(0.7, 0.93))
        level = np.select(
            [calendar.weekday == 5, calendar.weekday == 6], [saturday, sunday], 1.0
        )
        profile = np.where(calendar.weekday >= 5, weekend, workday)
        self._base = level * np.maximum(1.0 + amplitude * profile, 0.05)
        half_life = float(np.exp(rng.uniform(0.0, np.log(24.0))))
        self._inertia = 0.5 ** (24.0 / calendar.steps_per_day / half_life)
        heating_below = float(rng.uniform(12.0, 18.0))
        cooling_above = heating_below + float(rng.uniform(0.0, 6.0))
        # Every site reacts to heat, cold or both
        reacts = rng.random()
        heating = float(rng.uniform(0.01, 0.05)) if reacts < 0.85 else 0.0
        cooling = float(rng.uniform(0.01, 0.07)) if reacts > 0.15 else 0.0
        self.record = {
            "profile_amplitude": amplitude,
            "saturday": saturday,
            "sunday": sunday,
            "thermal_half_life_hours": half_life,
            "heating_below": heating_below,
            "cooling_above": cooling_above,
            "heating_per_degree": heating,
            "cooling_per_degree": cooling,
        }

    def __call__(self, weather: Weather) -> np.ndarray:
        """Load relative to its workday mean."""
        r = self.record
        smoothed = (1.0 - self._inertia) * weather.temperature
        smoothed = _rs_groups.ar_columns(
            smoothed, 1, self._inertia, weather.temperature[:1].copy()
        )
        response = r["heating_per_degree"] * np.maximum(
            r["heating_below"] - smoothed, 0.0
        ) + r["cooling_per_degree"] * np.maximum(smoothed - r["cooling_above"], 0.0)
        return self._base * (1.0 + response)


class SolarResponse(Response):
    """Photovoltaic output as a share of inverter capacity."""

    informative = frozenset({"irradiance", "cloud", "temperature"})
    support = FRACTION

    def __init__(self, rng: np.random.Generator) -> None:
        self.record = {
            "loss_per_degree": float(rng.uniform(0.003, 0.0045)),
            "heating_by_sun": float(rng.uniform(0.02, 0.035)),
            "oversizing": float(rng.uniform(1.0, 1.4)),
        }

    def __call__(self, weather: Weather) -> np.ndarray:
        r = self.record
        sun = weather.irradiance
        cell = weather.temperature + r["heating_by_sun"] * sun
        power = r["oversizing"] * sun / 1000.0
        power *= 1.0 - r["loss_per_degree"] * (cell - 25.0)
        return np.clip(power, 0.0, 1.0)


class WindResponse(Response):
    """Wind output as a share of capacity: a smooth curve with a cut-out."""

    informative = frozenset({"wind_speed"})
    support = FRACTION

    def __init__(self, rng: np.random.Generator) -> None:
        self.record = {
            "cut_in": float(rng.uniform(2.5, 4.0)),
            "rated": float(rng.uniform(10.0, 14.0)),
            "cut_out": float(rng.uniform(20.0, 25.0)),
        }

    def __call__(self, weather: Weather) -> np.ndarray:
        r = self.record
        speed = weather.wind_speed
        ramp = np.clip((speed - r["cut_in"]) / (r["rated"] - r["cut_in"]), 0.0, 1.0)
        # Smooth step; the farm shuts down gradually around the cut-out speed
        power = ramp**2 * (3.0 - 2.0 * ramp)
        return power * _logistic((r["cut_out"] - speed) / 0.5)


class NetLoadResponse(Response):
    """Load net of the site's own solar generation, which can be negative."""

    informative = LoadResponse.informative | {"irradiance", "cloud"}
    support = REAL

    def __init__(self, load: LoadResponse, solar: SolarResponse, share: float) -> None:
        self._load, self._solar, self._share = load, solar, share
        self.record = {
            **load.record,
            "embedded_solar_share": share,
            "solar": solar.record,
        }

    def __call__(self, weather: Weather) -> np.ndarray:
        return self._load(weather) - self._share * self._solar(weather)


class PriceResponse(Response):
    """Price: a convex supply curve on load net of wind and solar."""

    informative = frozenset({"load", "renewables", "wind_speed"})
    support = REAL
    relative = False

    def __init__(
        self,
        rng: np.random.Generator,
        calendar: Calendar,
        weather: Weather,
        burn_in: int,
    ) -> None:
        self._load = LoadResponse(rng, calendar)
        self._solar = SolarResponse(rng)
        self._wind = WindResponse(rng)
        self._shares = float(rng.uniform(0.1, 0.6)), float(rng.uniform(0.0, 0.4))
        residual = self._load(weather) - self.renewables(weather)
        window = residual[:burn_in]
        self.record = {
            "load": self._load.record,
            "solar": self._solar.record,
            "wind": self._wind.record,
            "wind_share": self._shares[0],
            "solar_share": self._shares[1],
            "residual_mean": float(window.mean()),
            "residual_std": max(float(window.std()), 1e-6),
            "floor": float(rng.uniform(-20.0, 40.0)),
            "slope": float(rng.uniform(10.0, 40.0)),
            "convexity": float(rng.uniform(0.2, 0.8)),
        }

    def read(self, variable: str, system: Weather) -> np.ndarray:
        if variable == "load":
            return self._load(system)
        if variable == "renewables":
            return self.renewables(system)
        return super().read(variable, system)

    def renewables(self, weather: Weather) -> np.ndarray:
        """Wind and solar output, in units of the mean workday load."""
        wind, solar = self._shares
        return wind * self._wind(weather) + solar * self._solar(weather)

    def __call__(self, weather: Weather) -> np.ndarray:
        r = self.record
        residual = self._load(weather) - self.renewables(weather)
        z = np.clip((residual - r["residual_mean"]) / r["residual_std"], -5.0, 5.0)
        return r["floor"] + r["slope"] * np.exp(r["convexity"] * z)


class EnergySimulator(Simulator):
    """The weather of a site, and the load, solar power, wind power or price that
    follows from it: what :func:`energy_prior` simulates.

    One site's cloud cover, temperature and wind are drawn as latent processes on
    the calendar, and one target responds to them:

    - ``"load"``: a workday/weekend demand profile raised by heating and
      cooling degrees with thermal inertia, sometimes net of embedded solar;
    - ``"solar"``: photovoltaic output with temperature losses and clipping;
    - ``"wind"``: a power curve with cut-in, rated and cut-out speeds;
    - ``"price"``: a convex supply curve on load net of wind and solar.

    The covariates are the weather, and the load and renewable generation for a
    price. Needs a fixed sub-daily frequency that divides a day.

    Args:
        targets (list[str]): Target kinds, equally likely (default: all).
    """

    covariates: ClassVar[dict[str, tuple[str, ...]]] = {
        "load": ("temperature", "irradiance", "cloud", "wind_speed"),
        "solar": ("irradiance", "cloud", "temperature"),
        "wind": ("wind_speed", "temperature"),
        "price": ("load", "renewables", "wind_speed"),
    }
    surroundings: ClassVar[tuple[str, ...]] = (
        "temperature",
        "irradiance",
        "cloud",
        "wind_speed",
    )
    supports: ClassVar[dict[str, Support]] = {
        "load": NONNEGATIVE,
        "renewables": NONNEGATIVE,
        "temperature": REAL,
        "irradiance": NONNEGATIVE,
        "cloud": FRACTION,
        "wind_speed": NONNEGATIVE,
    }

    kind: Literal["energy"] = "energy"
    targets: tuple[EnergyTarget, ...] = get_args(EnergyTarget)

    def draw_system(self, paths: np.random.Generator, calendar: Calendar) -> Weather:
        return draw_weather(paths, calendar)

    def draw_response(
        self,
        target: str,
        system: Weather,
        calendar: Calendar,
        burn_in: int,
        rng: _Stream,
        paths: np.random.Generator,
    ) -> Response:
        if target == "solar":
            return SolarResponse(paths)
        if target == "wind":
            return WindResponse(paths)
        if target == "price":
            return PriceResponse(paths, calendar, system, burn_in)
        load, solar = LoadResponse(paths, calendar), SolarResponse(paths)
        if rng.random() < 0.3:
            return NetLoadResponse(load, solar, rng.uniform(0.05, 0.4))
        # Recipes tell a plain load from a net one
        load.record["embedded_solar_share"] = 0.0
        return load
