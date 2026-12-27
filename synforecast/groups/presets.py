"""Priors for a domain: a mechanism with the pools and settings that suit it.

A mechanism is a method, and responses, links and forecasts are properties of
covariates. A domain is neither: it is a choice of both, and of the frequency,
lengths and horizon that go with them. A domain with shapes that no regression
has brings a simulator for :class:`SimulationSpec`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, get_args

from synforecast.groups.drivers import (
    DriverSpec,
    FollowerSpec,
    LateStart,
    Link,
    LinkedDrivers,
    Response,
)
from synforecast.groups.energy import EnergySimulator, EnergyTarget
from synforecast.groups.forecasts import ForecastSpec
from synforecast.groups.pools import constraint_driver_pool
from synforecast.groups.prior import GroupPrior
from synforecast.groups.regression import RegressionSpec
from synforecast.groups.series import GeneratorSpec
from synforecast.groups.simulation import SimulationSpec
from synforecast.support import BINARY, COUNT, FRACTION, NONNEGATIVE, Support

# Prices in cents
_CENTS = Support(low=0, step=0.01)
_WEATHER_FORECAST = ForecastSpec(error=(0.05, 0.6))


def retail_prior(
    period: int = 7, *, late_start: LateStart | None = None, **settings: Any
) -> GroupPrior:
    """Sales driven by price and promotions.

    Non-negative demand responds multiplicatively to a price (a higher price
    that lasts always lowers it, also net of a rebound), promotion flags of
    varying depth and recurring events, without interactions between them.
    A promotion usually shows in the price and in its flags at once
    (:class:`LinkedDrivers`), and some work better than others. The number of
    items on promotion is another covariate, drawn independently of these, whose
    effect saturates.
    Effects may anticipate a known event and rebound after it, closures stop
    sales, and most targets are observed as counts.

    Groups are half a year to two years of days, with a horizon of one to four
    weeks.

    Args:
        period (int): Steps of the shortest calendar cycle (default: 7, for
            daily data). Lengths and horizons are multiples of it; set ``freq``
            to match.
        late_start (LateStart | None): Stores or products that open shortly
            before the forecast origin. Prices, promotions and the numbers of
            items on promotion start with them, and recurring events and closures
            do not (default: None).
        **settings: :class:`GroupPrior` fields to replace.

    Example:
        >>> batch = retail_prior().sample(n_groups=4, seed=0)
        >>> batch[0].roles.count("target")
        1
    """
    from synforecast import generators as g

    if period < 2:
        raise ValueError("period must be at least 2")

    def flag(support: Support = BINARY, **params: Any) -> GeneratorSpec:
        return GeneratorSpec(generator=g.EventGenerator, params=params, support=support)

    price = GeneratorSpec(generator=g.PriceGenerator, support=_CENTS)
    response = Response(
        edge_kinds=("linear", "saturating"),
        max_lag=0,
        p_lead=0.15,
        max_lead=3,
        p_rebound=0.4,
        event_effect_std=(0.0, 0.6),
    )
    promotion = LinkedDrivers(
        source=flag(active_share=(0.05, 0.3), duration=(1.0, 7.0)),
        drivers=(
            FollowerSpec(
                series=price, scale="relative", sign=-1, starts_with_target=True
            ),
            FollowerSpec(series=flag(), scale="unit", sign=1, starts_with_target=True),
            FollowerSpec(
                series=flag(FRACTION, depth=(0.2, 1.0)),
                scale="unit",
                sign=1,
                starts_with_target=True,
            ),
        ),
        link=Link(share=(0.6, 1.0)),
        weight=2.0,
    )
    # On the scale of its own window: ten items are many for one store only
    items = [
        DriverSpec(
            series=GeneratorSpec(
                generator=g.IntermittentDemandGenerator,
                params={
                    "demand_distribution": "negative_binomial",
                    "demand_mean": 20.0,
                    "demand_std": 30.0,
                    **pattern,
                },
                support=COUNT,
            ),
            response=response.model_copy(
                update={"edge_kinds": ("saturating",), "event_effect_std": (0.0, 0.0)}
            ),
            sign=1,
            starts_with_target=True,
        )
        for pattern in (
            {"demand_probability": 0.3},
            {
                "demand_probability": 0.1,
                "intermittent_pattern": "clustered",
                "cluster_size": period,
            },
        )
    ]
    recurring = DriverSpec(
        series=flag(period=4 * period, duration=(1.0, 3.0)), scale="unit"
    )
    mechanism = RegressionSpec(
        target_pool=(
            GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
            GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
            GeneratorSpec(generator=g.DailyActiveUsersGenerator, support=NONNEGATIVE),
        ),
        # Only the closure: a store has no known capacity
        driver_pool=(promotion, *items, recurring, constraint_driver_pool()[0]),
        response=response,
        p_known_future=0.9,
        p_multiplicative=1.0,
        log_effect_std=(0.1, 0.7),
        p_interaction=0.0,
        p_count=0.7,
        late_start=late_start,
    )
    fields: dict[str, Any] = {
        "mechanism": mechanism,
        "freq": "D",
        "length": (26 * period, 104 * period),
        "horizon": (period, 4 * period),
    }
    return GroupPrior(**{**fields, **settings})


def energy_prior(
    freq: str = "h",
    targets: Sequence[EnergyTarget] = get_args(EnergyTarget),
    *,
    p_known_future: float = 0.9,
    forecast: ForecastSpec | None = _WEATHER_FORECAST,
    **settings: Any,
) -> GroupPrior:
    """Electricity load, solar power, wind power or prices driven by the weather.

    Every group simulates the weather of one site, and one target follows from
    it: the load rises when it is cold or hot, solar power needs the sun, wind
    power follows a power curve with a cut-out, and the price is set by the load
    that wind and solar leave. The covariates are the weather, or the load and
    renewable generation for a price. Known in the future they are forecasts of
    one forecast system, so that they agree with each other; otherwise they are
    measurements. The mechanism is a :class:`SimulationSpec` of an
    :class:`EnergySimulator`.

    Groups are two to six weeks long, with a horizon of one or two days and a
    burn-in of a week (two weeks at '12h').

    Args:
        freq (str): Fixed sub-daily frequency that divides a day (default: 'h').
        targets (list[str]): Of ``'load'``, ``'solar'``, ``'wind'`` and
            ``'price'``, equally likely (default: all).
        p_known_future (float): Probability that a covariate is known in the
            future (default: 0.9).
        forecast (ForecastSpec | None): The forecast system of a group; None
            makes known-future covariates the realized ones
            (default: ``ForecastSpec(error=(0.05, 0.6))``).
        **settings: Other :class:`GroupPrior` fields to replace.

    Example:
        >>> batch = energy_prior(targets=["price"]).sample(n_groups=4, seed=0)
        >>> batch[0].roles.count("target")
        1
    """
    simulator = EnergySimulator(targets=tuple(targets))
    day = simulator.steps_per_day(freq)
    fields: dict[str, Any] = {
        "mechanism": SimulationSpec(
            simulator=simulator, p_known_future=p_known_future, forecast=forecast
        ),
        "length": (14 * day, 42 * day),
        "horizon": (day, 2 * day),
        # One week is too short to calibrate on with two steps per day
        "burn_in": 7 * day * (2 if day == 2 else 1),
    }
    return GroupPrior(**{**fields, **settings, "freq": freq})
