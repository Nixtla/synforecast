from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from pydantic import Field, model_validator

from synforecast._lib import groups as _rs_groups
from synforecast.groups.base import _check_range, _log_uniform, _Spec, _Stream
from synforecast.groups.mechanism import Plan
from synforecast.groups.series import GeneratorSpec

# Forecast settings of a covariate, and whether an energy group has forecasts
_FORECAST_STREAM = 0x6663


class ForecastSpec(_Spec):
    """Known-future covariates that are forecasts, not the realized series.

    A model that is served weather or demand forecasts should be trained on
    them: their errors make a covariate less useful than its realized values
    suggest. Without a ``horizon`` on the prior, a forecast is an archive of
    forecasts at a fixed lead, with stationary AR(1) errors. With one, the
    errors after the forecast origin are those of a single forecast run: fresh,
    and growing with the lead time. The forecast replaces the emitted channel
    only; the target responds to the realized series.

    Only what is measured has forecasts. Events, prices, setpoints and schedules
    are set in advance (:attr:`~synforecast.base.BaseGenerator.nature`), as is
    every series with a binary support: known in the future, they are known as
    they are, unless their :class:`DriverSpec` has a ``forecast`` of its own.

    Used by ``forecast`` of :class:`RegressionSpec`, :class:`DriverSpec`,
    :class:`FixedRegressionSpec`, :class:`CoupledSpec` and :func:`energy_prior`,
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
        >>> from synforecast import GroupPrior, RegressionSpec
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


def _draw_issue(spec: ForecastSpec, rng: _Stream) -> dict[str, Any]:
    """Configuration of one issued forecast."""
    biased = rng.random() < spec.p_bias
    return {
        "error": _log_uniform(rng, spec.error),
        "phi": rng.uniform(*spec.persistence),
        "growth": rng.uniform(*spec.growth),
        "gain": rng.uniform(*spec.gain) if biased else 1.0,
        "offset": spec.offset * rng.normal() if biased else 0.0,
        "seed": rng.seed(),
    }


def _draw_forecast(spec: ForecastSpec | None, rng: _Stream) -> dict[str, Any] | None:
    """An issued forecast with the probability of ``spec``. Draws once without
    one, so that asking for forecasts leaves other draws in place."""
    chosen = rng.random()
    if spec is None or chosen >= spec.p:
        return None
    return _draw_issue(spec, rng)


def _draw_forecasts(
    spec: ForecastSpec | None,
    rng: _Stream,
    known_future: Iterable[tuple[int, GeneratorSpec]],
) -> dict[int, dict[str, Any]]:
    """The issued forecasts among the covariates ``known_future``, by number and
    series. What is set in advance has none."""
    measured = [j for j, series in known_future if series.is_measured]
    drawn = {j: _draw_forecast(spec, rng) for j in measured}
    return {j: config for j, config in drawn.items() if config is not None}


def _issue(
    truth: np.ndarray,
    window: int,
    plan: Plan,
    burn_in: int,
    config: dict[str, Any],
    stream: int = 0,
) -> np.ndarray:
    """An issued forecast of ``truth`` on the emitted window, sized on its first
    ``window`` steps.

    Before the origin (everywhere without one) it is an archive of forecasts
    at a fixed lead: stationary AR(1) errors of relative std ``error``. After
    it, one forecast run: fresh errors whose variance grows with the lead by
    the factor ``1 + growth * lead / horizon``.
    """
    how = tuple(config[k] for k in ("error", "phi", "growth", "gain", "offset"))
    end = burn_in + plan.length
    return _rs_groups.issue(
        truth, window, burn_in, end, plan.origin, (*how, config["seed"]), stream
    )


def _issue_row(
    latent: np.ndarray,
    row: int,
    truth: np.ndarray,
    window: int,
    plan: Plan,
    burn_in: int,
    config: dict[str, Any],
) -> None:
    """Replace the emitted window of a latent channel by an issued forecast of
    ``truth``, sized on its first ``window`` steps."""
    emitted = slice(burn_in, burn_in + plan.length)
    latent[row, emitted] = _issue(truth, window, plan, burn_in, config)
