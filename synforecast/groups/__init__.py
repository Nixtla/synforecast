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
- :class:`SimulationSpec`: a target and covariates read off one simulated system,
  which a :class:`Simulator` such as :class:`EnergySimulator` supplies.

A mechanism is a method: how channels are generated. How one covariate behaves
is a property of its driver: its response, links and forecasts. A domain is a
choice of both, so it is a preset that returns a prior: :func:`retail_prior` is a
regression and :func:`energy_prior` a simulation.

A prior with a ``horizon`` gives every group a forecast origin, which
covariates that are themselves forecasts and future cuts are relative to.

The ground truth of every group is returned with it as a versioned recipe.

Generation is batched: a :meth:`GroupPrior.sample` call plans every group in
Python, draws all channels of all groups in one parallel native call, composes
all regression targets in another, and only then assembles the groups. Series
that follow others are drawn in waves, one per step of the longest chain of
causes, and those that follow the target after the composition. Results depend
only on ``(seed, group_id)``, never on the batch size or the number of workers.

The modules, from the specs up:

- ``series``, ``terms``, ``forecasts``: what a series is, how one enters
  another, and forecasts of it;
- ``drivers``: covariates, their responses and links; ``pools``: presets;
- ``mechanism``: the interface of a mechanism, which turns a random stream into
  a plan and a drawn plan into channels and a recipe; ``regression``,
  ``fixed``, ``coupled``, ``varx`` and ``simulation`` implement it;
- ``compose``: the base of the first two, whose targets are regressions;
  ``graph``: what causes what in a group, from which its draws, labels and
  recipe follow; ``links`` draws one;
- ``energy``: the simulator of a domain;
- ``sampling``: batched draws of many plans; ``overlays``: patterns on top;
- ``containers``: the groups that come out; ``prior``: the public entry
  point; ``presets``: priors for a domain.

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

from synforecast.groups.base import RECIPE_VERSION
from synforecast.groups.containers import Group, GroupBatch, ObservationSpec
from synforecast.groups.coupled import CoupledSpec
from synforecast.groups.drivers import (
    Capacity,
    Closure,
    DriverSpec,
    FollowerSpec,
    LateStart,
    Link,
    LinkedDrivers,
    Response,
    SourceSpec,
)
from synforecast.groups.energy import EnergySimulator
from synforecast.groups.fixed import FixedRegressionSpec
from synforecast.groups.forecasts import ForecastSpec
from synforecast.groups.overlays import GroupOverlaySpec
from synforecast.groups.pools import (
    constraint_driver_pool,
    event_driver_pool,
    linked_driver_pool,
)
from synforecast.groups.presets import energy_prior, retail_prior
from synforecast.groups.prior import GroupPrior
from synforecast.groups.probes import probe_suite
from synforecast.groups.regression import RegressionSpec
from synforecast.groups.series import (
    GeneratorSpec,
    default_driver_pool,
    default_target_pool,
)
from synforecast.groups.simulation import (
    Clock,
    SimulationSpec,
    Simulator,
    System,
    SystemResponse,
)
from synforecast.groups.terms import Term
from synforecast.groups.varx import VARXSpec, VARXTruth

__all__ = [
    "Capacity",
    "Clock",
    "Closure",
    "CoupledSpec",
    "DriverSpec",
    "EnergySimulator",
    "FixedRegressionSpec",
    "FollowerSpec",
    "ForecastSpec",
    "GeneratorSpec",
    "Group",
    "GroupBatch",
    "GroupOverlaySpec",
    "GroupPrior",
    "LateStart",
    "Link",
    "LinkedDrivers",
    "ObservationSpec",
    "RECIPE_VERSION",
    "RegressionSpec",
    "Response",
    "SimulationSpec",
    "Simulator",
    "SourceSpec",
    "System",
    "SystemResponse",
    "Term",
    "VARXSpec",
    "VARXTruth",
    "constraint_driver_pool",
    "default_driver_pool",
    "default_target_pool",
    "energy_prior",
    "event_driver_pool",
    "linked_driver_pool",
    "probe_suite",
    "retail_prior",
]
