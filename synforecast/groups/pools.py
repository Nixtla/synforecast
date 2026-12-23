from __future__ import annotations

from typing import Any

from synforecast.groups.drivers import (
    Capacity,
    Closure,
    DriverSpec,
    FollowerSpec,
    Link,
    LinkedDrivers,
    Response,
    SourceSpec,
)
from synforecast.groups.regression import RegressionSpec
from synforecast.groups.series import GeneratorSpec, default_driver_pool
from synforecast.support import BINARY, COUNT, FRACTION, NONNEGATIVE, REAL, Support

# Prices in cents
_CENTS = Support(low=0, step=0.01)


def event_driver_pool(period: int = 24) -> list[DriverSpec]:
    """Covariates that people set or schedule: events, setpoints, prices and
    schedules. Add it to :func:`default_driver_pool` for a broad mix. Pools of
    bare generators take the ``series`` of each; :class:`CoupledSpec` only those
    without a binary support.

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

    events = [d for d in event_driver_pool() if d.series.joins_events]
    # Whatever happens on its own schedule follows nothing
    flags = [
        FollowerSpec(series=d.series, scale=d.scale)
        for d in events
        if "period" not in d.series.params
    ]
    link = Link(
        share=(0.3, 0.95),
        edge_kinds=("linear", "saturating", "quadratic", "threshold", "vshape"),
        max_lag=6,
        p_adstock=0.25,
    )
    shared: dict[str, Any] = {
        "drivers": [*default_driver_pool(), *flags],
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
        *(LinkedDrivers(source=GeneratorSpec(generator=s), **shared) for s in smooth),
        LinkedDrivers(
            source=SourceSpec(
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

    def flag(support: Support = BINARY, **params: Any) -> GeneratorSpec:
        return GeneratorSpec(generator=g.EventGenerator, params=params, support=support)

    fields: dict[str, Any] = {
        "target_pool": [
            GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
            GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
            GeneratorSpec(generator=g.DailyActiveUsersGenerator, support=NONNEGATIVE),
        ],
        "driver_pool": [
            LinkedDrivers(
                source=flag(active_share=(0.05, 0.3), duration=(1.0, 7.0)),
                drivers=(
                    FollowerSpec(
                        series=GeneratorSpec(
                            generator=g.PriceGenerator, support=_CENTS
                        ),
                        scale="relative",
                        sign=-1,
                    ),
                    FollowerSpec(series=flag(), scale="unit", sign=1),
                    FollowerSpec(
                        series=flag(FRACTION, depth=(0.2, 1.0)), scale="unit", sign=1
                    ),
                ),
                link=Link(share=(0.6, 1.0)),
                weight=2.0,
            ),
            DriverSpec(
                series=flag(period=4 * period, duration=(1.0, 3.0)), scale="unit"
            ),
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
