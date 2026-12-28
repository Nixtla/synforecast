---
title: Covariate Groups
description: "Grouped targets and covariates with known structure: regression priors, coupled channels, VARX panels, domain priors and covariate-extraction probes"
---

::: synforecast.groups.GroupPrior
    options:
      members:
        - sample
        - sample_onto
        - replay
        - draw_channel
        - draw_covariates
        - fingerprint

::: synforecast.groups.RegressionSpec

::: synforecast.groups.DriverSpec

::: synforecast.groups.LinkedDrivers

::: synforecast.groups.SourceSpec

::: synforecast.groups.FollowerSpec

::: synforecast.groups.Link

::: synforecast.groups.Response

::: synforecast.groups.LateStart

::: synforecast.groups.Closure

::: synforecast.groups.Capacity

::: synforecast.groups.FixedRegressionSpec

::: synforecast.groups.CoupledSpec

::: synforecast.groups.VARXSpec

::: synforecast.groups.SimulationSpec

::: synforecast.groups.EnergySimulator

::: synforecast.groups.Simulator
    options:
      members:
        - draw_system
        - draw_response
        - step_hours

::: synforecast.groups.System

::: synforecast.groups.SystemResponse
    options:
      members:
        - __call__
        - read

::: synforecast.groups.Clock
    options:
      members:
        - per_step

::: synforecast.groups.ForecastSpec

::: synforecast.groups.GroupOverlaySpec

::: synforecast.groups.ObservationSpec
    options:
      members:
        - plan
        - cuts

::: synforecast.groups.VARXTruth
    options:
      members:
        - from_recipe
        - split
        - forecast
        - forecast_group

::: synforecast.groups.Term

::: synforecast.groups.GeneratorSpec

::: synforecast.support.Support
    options:
      members:
        - project
        - round_randomly
        - contains

::: synforecast.groups.default_target_pool

::: synforecast.groups.default_driver_pool

::: synforecast.groups.event_driver_pool

::: synforecast.groups.constraint_driver_pool

::: synforecast.groups.linked_driver_pool

::: synforecast.groups.retail_prior

::: synforecast.groups.energy_prior

::: synforecast.groups.GroupBatch
    options:
      members:
        - to_padded
        - to_long
        - to_wide
        - shuffle_covariates
        - observe
        - diagnostics

::: synforecast.groups.Group
    options:
      members:
        - observe
        - target_indices
        - target_index
        - covariate_indices
        - length

::: synforecast.groups.probe_suite
