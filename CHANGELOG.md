# Changelog

## 0.3.0 - 2026-12-28

### Added

- `GroupPrior` (`synforecast.groups`): grouped forecasting tasks of aligned
  target and covariate channels with known structure. `RegressionSpec`
  samples a random structural regression per group: informative covariates
  and distractors from one generator pool, edges (linear, saturating,
  quadratic, signed and absolute square root, threshold, hinge) at sampled
  lags, product and gate interactions, geometric distributed lags, effect
  persistence, target AR feedback, additive or multiplicative composition,
  null groups, and an effect strength calibrated on a discarded burn-in
  window, so that the effect at a step uses no later value of a covariate
  unless it has a lead. Every covariate is known in the
  future or past-only (`p_known_future`), independently of whether it is
  informative. `FixedRegressionSpec` gives explicit terms for controlled
  tasks. `GroupBatch` returns aligned channel arrays with versioned recipes,
  `to_padded()` dense training arrays with target and known-future masks,
  `to_long()`, `to_wide()` (one row per target and time step with covariate
  slots as `exog_{k}` columns, and past-only covariates kept, blanked or
  lagged `h` steps for tools that take future exogenous values) and a
  `shuffle_covariates()` control that works across lengths;
  `GroupPrior.replay()` rebuilds one group from its recipe, also in later
  releases with the same `RECIPE_VERSION`, and `draw_channel()` any latent
  channel, a linked covariate before it follows its causes. `GeneratorSpec` wraps a generator:
  seed-independent native parameters are cached as a template, constructor
  randomized generators are rebuilt per draw. `probe_suite()` returns fixed
  identity, sum, nonlinear and quadratic covariate-extraction probes with
  target AR, known-future and past-only covariates, distractors and IID or
  smooth drivers.
  - Batched native sampling for pretraining throughput: every channel of a
    `sample()` call is drawn in one parallel Rust call and every regression
    target is composed in another (`synforecast._lib.groups`); results depend
    only on `(seed, group_id)`, never on batch size or `n_jobs`. `n_jobs`
    defaults to 1 (single-threaded, as data-loader workers need); pass -1 for
    all cores.
    `recipes=False` skips full recipes, `components=True` returns the
    target's base and applied effect. Generator noise fallbacks (KernelSynth)
    are recorded per group or redrawn (`on_generator_fallback`). A failing
    or panicking native draw is reported for its own request and redraws
    only its group. Spec parameters are snapshotted at construction and
    pools are tuples, so cached templates, recipes and fingerprints cannot go
    stale; pickled or copied priors reuse their cached templates.
  - Native per-draw parameter sampling (`rust/src/group_params.rs`) for the
    generators that randomize parameters in their constructor (SARIMA, ETS,
    GARCH, INAR, StateSpace): their cached templates re-sample those
    parameters in Rust from the constructors' distributions instead of
    rebuilding a Python generator per draw (about 3x faster for SARIMA-heavy
    pools).
    `benchmarks/benchmark_groups.py` measures throughput and runs in CI.
  - `CoupledSpec`: related channels from one base generator, coupled by
    mixing and a causal lead-lag that reads the burn-in instead of wrapping
    around; positive generators are coupled in log space and keep their own
    zeros; all channels targets, or one target plus covariates, with lagged
    copies of the target labelled `derived_from_target`. Replaces
    `Multivariatizer`.
  - `VARXSpec`: a stable VAR panel of targets driven by shared, future-known
    and past-only AR(1) regressors with known effects, dense, sparse or
    cluster lag structures. `VARXTruth.from_recipe()` rebuilds the process and
    `forecast_group()` returns its conditional-mean (oracle) forecast.
  - Groups may hold several targets: `Group.target_indices`, and
    `shuffle_covariates()` keeps every target.

- Covariate mechanisms in `GroupPrior`, all off by default. Every covariate
  draws from its own random stream, so a change to one leaves the others in
  place.
  - `DriverSpec`: one covariate of a `RegressionSpec` pool, with its series, the
    target's response to it, how it is observed and its weight in the pool.
    `response`, `p_known_future` and `forecast` of the `RegressionSpec` hold for
    drivers without their own, and a bare `GeneratorSpec` is a driver with every
    default. `scale='unit'` and `'relative'` size the effect of flags and prices
    from their own units, so an event that never occurs in the calibration
    window keeps a sensible effect; `sign` fixes the direction of an effect and
    keeps the covariate out of interactions.
  - `Response`: edge kinds (also `vshape` and `difference`), lags and
    distributed lags, effects that anticipate a known-future covariate
    (`p_lead`), damped oscillations (`p_oscillation`), rebounds (`p_rebound`),
    time-varying coefficients (`p_modulation`) and effects that differ from
    event to event (`event_effect_std`).
  - `LinkedDrivers`: a pool entry of several covariates that follow a hidden
    `source`, such as a promotion that shows in a price and in a flag, or
    weather that moves several measurements. A `Link` sets how a covariate
    follows its cause: the share of its events or variance that comes from it,
    and the shape, lag and direction. The events of a price are its promotions.
    Covariates can follow each other
    (`p_chain`) and have several causes (`n_causes`), and the target can respond
    to a hidden series instead of to the covariates (`p_proxy`) or as well
    (`p_confounded`). Some drivers can stay hidden (`n_hidden`), and covariates
    without an effect can follow the target (`p_consequence`), as returns follow
    sales. Covariates of other entries stay independent. A `SourceSpec` describes
    the hidden cause and a `FollowerSpec` a covariate with a `link` of its own.
    Recipes label covariates that relate to the target in another way than
    through their own effect: `indirect`, `proxy`, `confounded` and
    `consequence`.
    `GroupPrior.draw_covariates()` draws the covariates and hidden series of a
    group again from its recipe.
  - `Closure` and `Capacity`: covariates that shut the target down or cap it.
    Demand above a capacity is lost, or waits for later steps
    (`Capacity(p_backlog=...)`), also while the target is shut down; a share
    of what waits gives up at each step (`backlog`). `Term` has the matching
    `switch` and `capacity` kinds, `lead`, `adstock`, `period` and `backlog`.
  - `RegressionSpec(p_count=...)`: non-negative targets observed as counts.
  - `RegressionSpec(late_start=LateStart(...))`: targets that open shortly before
    the forecast origin, such as a new store. Until then the target is zero or
    missing, and so are the covariates with `starts_with_target`, whose earlier
    values have no effect. The strength of the effects does not change, so what
    is planned after the origin can lie far outside the history. Recipes record
    the opening under `late_start`.
  - `ForecastSpec`: known-future covariates that are forecasts rather than the
    realized series, with the size, persistence, growth over the horizon and
    bias of their errors. Set as `forecast` of `RegressionSpec`, `DriverSpec`,
    `FixedRegressionSpec`, `CoupledSpec` and `SimulationSpec`;
    `RegressionSpec(target_forecast=...)` adds a forecast of the target. Only
    measured series have forecasts: what people set in advance, which
    `BaseGenerator.nature` tells, is known as it is unless its `DriverSpec` has a
    `forecast` of its own.
  - `GroupPrior(horizon=...)` draws a forecast origin per group
    (`Group.origin`, `horizon` in `to_padded()`). Errors of issued forecasts
    are fresh after it and grow with the lead time, and
    `ObservationSpec(p_future_cut=...)` ends known-future covariates between
    the origin and the last step.
  - `CoupledSpec(targets='followers')`: lead-lag roots are the covariates.
  - `GroupPrior.sample_onto(series, seed)`: known covariate effects on given
    series, sized on their first observed values before the forecast origin.
  - Pools `event_driver_pool()`, `constraint_driver_pool()` and
    `linked_driver_pool()`.
  - `SimulationSpec(simulator=...)`: a target and covariates read off one
    simulated system, so that they, and their forecasts, agree with each other.
    `EnergySimulator` simulates the weather of a site and the load, solar power,
    wind power or price that follows from it. Another domain subclasses
    `synforecast.groups.Simulator`, at any frequency with steps of the same
    length, and gives it a `kind` of its own. What a simulator lacks is an
    error: covariates or supports of a target, variables for distractors, and
    the `states` that forecast errors enter.
  - Priors for a domain, `retail_prior()` for sales and `energy_prior()` for
    load, solar power, wind power or prices driven by simulated weather, observed
    through consistent forecasts or measurements. They return a complete
    `GroupPrior`. `retail_prior()` also has the number of items on promotion as a
    covariate, and `retail_prior(late_start=...)` opens stores late.
- `GeneratorSpec(support=...)`: the values a generator's series can take, as a
  `Support` (bounds and the step of a grid) or one of `'nonnegative'`,
  `'fraction'`, `'count'` and `'binary'`. `CoupledSpec` takes no binary series,
  which it cannot couple. Every channel of a `GroupPrior` group made from that
  generator keeps them after effects, noise and overlays, so counts stay whole
  numbers and event flags stay 0 or 1.
  Targets on a grid are rounded up or down at random, which keeps their
  expectation; issued forecasts keep the bounds only. `sample_onto()` and
  `CovariateEffects` read the support off each series or take it as `support`.
- `EventGenerator`, `StepGenerator`, `PriceGenerator` and `ScheduleGenerator`:
  covariates that people set or schedule (promotions, setpoints, prices,
  staffing), native and usable in any pool.
- `CovariateEffects`: an augmenter that adds generated covariates with known
  effects to observed series, as `exog_{k}` columns.

- Group overlays and observation plans (`synforecast.groups`).
  `GroupPrior(overlays=GroupOverlaySpec(...))` draws, per group, shared
  events (one changepoint and anomaly schedule from the
  `pretraining_overlays` distribution, at the same locations on every
  selected channel, sized on each channel and scaled by a per-channel factor
  of random sign) and local overlays per channel (`pretraining_overlays`
  changepoints, anomalies and missing values; `observability_overlays`;
  `calendar_overlays`, each at its own rate and stream). Shared events apply
  to the emitted channels or, with `apply_to='drivers'`, to the latent
  series before composition so the target inherits them through its edges.
  Recipes record every configuration, seed, factor and event index, and
  `replay()` rebuilds them. `ObservationSpec` with `Group.observe()`
  and `GroupBatch.observe()` makes covariates unavailable (all, or per slot)
  or block-missing from a plan keyed by `(seed, group_id)`, never touching
  targets; applied after `shuffle_covariates()`, a control keeps its
  receiver's plan. `overlays.native_plan()` and `overlays.apply_plan()` run
  an `OverlayConfig` on series no generator drew.

- `overlays=OverlayConfig(...)` on every generator: one optional spec per
  stage (`Calendar`, `Waveform`, `Changepoints`, `Anomalies`, `Halt`,
  `Observation`, `Missing`, plus `base_weight`), all exported from
  `synforecast`. Stages run in a fixed order (base weight, calendar, waveform,
  changepoints, anomalies, halt, observation, missing) inside one native
  executor on every generation path: the Rust batch kernels (in parallel), the
  per-series path, `SynSet`, and generators with their own generation scheme.
  Each stage draws from its own stream of the series' seeds, so switching one
  on never moves another and no stage advances the generator's own random stream.
  - `scale="relative"` on `Changepoints`, `Anomalies`, `Calendar` and
    `Waveform`: magnitudes in standard deviations of the untouched base
    series, measured once.
  - `Calendar`: one or more `CalendarCycle`s (time of day, day of week,
    month of year, or every `period` steps), Fourier or per-bin levels,
    random per series or fixed with per-series jitter, additive or
    multiplicative. Phases follow the emitted timestamps, so business days
    and calendar months line up; cycles a frequency cannot show warn, skip
    or raise (`on_unsupported`).
  - `Waveform`: pulse, spike, sawtooth, trapezoid, level-switching and
    staircase templates with their period in steps, timed periodically,
    with per-cycle jitter, or as a gamma or lognormal renewal process.
  - `Observation`: saturation at a floor or cap, quantization,
    sample-and-hold and frozen windows; missing values never spread.
  - Multiplicative calendar and waveform stages keep zeros in count series;
    `fallback` decides what happens on series with negative values.
- `pretraining_overlays(rng)`: a documented random overlay prior
  (heavy-tailed innovations, relative changepoints and anomalies, missing
  data), and `pretraining_pool(overlay_seed=...)` applying one draw per built
  entry, keyed by `(overlay_seed, index)` so `members=` stays consistent.
- `calendar_overlays(rng)` and `observability_overlays(rng)`: documented
  calendar and waveform/observation priors, applied to a share of
  `pretraining_pool` entries by `calendar_rate` and `observability_rate`,
  each from its own `(overlay_seed, index)` stream so pools at rate 0 are
  unchanged.
- `Halt` overlay stage, between anomalies and observation: the signal stops
  at a random position (`start` range) and a steady state replaces it, either
  to the end of the series or for `duration` steps. States: `freeze` (the last
  reading repeats), `level` (a constant at a fraction of the series' range)
  and `calm` (the recent mean plus small noise). Missing values stay missing,
  and anomaly and changepoint labels inside the steady state are dropped;
  `level` sizes the series' range without the anomaly locations. Observation
  effects after it are sized on the whole series, so they can change before
  the stop as well.
- `halt_overlays(rng)`: a documented halt prior, applied to a share of
  `pretraining_pool` entries by `halt_rate` from its own `(overlay_seed,
  index)` stream, on top of any other drawn stages; pools at rate 0 are
  unchanged.
- `peak_calendar_overlays(rng, calendar, steps_per_day)`: replaces the
  time-of-day profile of a drawn calendar with a peaked one (one to three
  narrow bumps, averaged over each step so narrow peaks are never missed),
  optionally with weekends that change the shape of the day; applied to
  sub-daily `pretraining_pool` entries with a calendar by
  `peak_calendar_rate` from its own `(overlay_seed, index)` stream.
- `step_cycle_overlays(rng, calendar, length)`: a smooth cycle with its
  period in steps (96 to 400, at least four repeats before a 1,024-step
  horizon), weighted at two thirds of the calendar; applied to sub-daily
  `pretraining_pool` entries by `step_cycle_rate` from its own
  `(overlay_seed, index)` stream. Pools at rate 0 are unchanged for both.
- `pretraining_pool(include_extended=True)`: appends one default instance of
  each of the 11 univariate generators outside the interpretable and meta
  pools, after all existing entries.
- `FitAndSimulate`, `Mixup`, `MovingBlockBootstrap` and `DBA`: frozen
  augmentation specs run with `apply()`, plus `analyze` in
  `synforecast.augment`. `source_col` records provenance (`Mixup`: anchor,
  `DBA`: reference; other blended series still contribute values); `augment`
  and `mixup` keep extra columns.
- `BaseGenerator.generate_values(n_series, n_jobs)`: the series `generate`
  would draw, as value arrays without building a DataFrame (native Rust batch
  path where available). Both methods go through a new `_generate_metadata`
  hook, so a custom generator with its own generation scheme overrides that
  hook rather than `generate`.
- `members=` on `pretraining_pool`, `interpretable_pool` and `seasonal_pool`:
  build only the selected pool entries, each identical to the full pool's
  entry. Drawing one member per series no longer constructs the whole pool
  (0.11 ms instead of 3.6 ms per draw). Entry seeds are `seed` plus a fixed
  offset, so a stream of fresh draws should reuse built members or give each
  rebuild a random 64-bit seed. Consecutive seeds repeat series of other
  entries exactly (see the `members` docs).
- Python 3.15 support: CI tests it, and wheels are built for CPython 3.15.
  On 3.15 synforecast requires polars 2.0 or newer, the first release that
  works on Python 3.15.

### Changed

- The flat overlay arguments (`missing_data`, `missing_*`, `anomalies`,
  `anomaly_*`, `spike_magnitude`, `dip_magnitude`, `level_shift_*`,
  `changepoints`, `num_changepoints`, `changepoint_*`) are deprecated in
  favour of `overlays=OverlayConfig(...)`. They still work, warn with a
  `DeprecationWarning`, and draw exactly what the matching config draws;
  reading them from a generator also warns. See GENERATORS.md for the
  mapping.
- `StateSpaceGenerator.generate_with_states` applies every overlay to the
  observations, as `ETSGenerator.generate_with_states` and `generate()` do;
  it used to apply only missing data. The states are unchanged.
- The native batch functions take a parsed overlay plan instead of a dict,
  and malformed plans raise instead of falling back to defaults.
- `KernelSynthGenerator` writes each composition as a polynomial in `x x'`
  with stationary coefficients, `K = sum_d (x x')^d T_d(x - x')`, and samples
  it exactly as `sum_d x^d * f_d` from independent O(n^2) Durbin-Levinson
  draws. No composition forms a dense covariance or an O(n^3) Cholesky any
  more, including those with a linear kernel. Both bulk `generate()` (Rust
  batch path) and `generate_single_series` run the same Rust sampler, so
  `GroupPrior` and `SynAugment` get it too. `jitter` is now added to each
  polynomial term and escalated tenfold on a numerical breakdown, to at least
  1e-6 of the term's variance even with `jitter=0`.
- `KernelSynthGenerator.max_kernels` is now at most 64.
- `GaussianProcessGenerator(kernel="periodic")` samples exactly without an
  O(n^3) Cholesky, for any length scale. An integer period up to
  `4 * max(length, 1024)` samples one period by a circulant FFT and tiles it;
  any other period uses the kernel's
  cosine series in O(n J), or Durbin-Levinson in O(n^2) for length scales so
  short that J would exceed n. About 1 ms instead of 560 ms at length 2,273.
- A spec's `apply` returns identical output for the same spec, data and seed.
- Invalid arguments raise pydantic `ValidationError` (a `ValueError`, with
  pydantic's messages, including bounds and unknown generator names) when a
  spec is built; numeric fields reject bools and strings. Warnings log from
  `synforecast.augment`, and the AR(1) summary no longer starts with
  `SynAugment`.
- `generator_override` keys are stored and matched as `str(key)`, so a spec
  round-trips through `model_dump`/JSON to an equal spec. Integral floats are
  stored as integers, so `1`, `1.0` and `"1"` are one key and still match a
  `unique_id` upcast to float.
- `model_copy(update=...)` of an augmenter, `GroupPrior`, the specs it takes or
  a `Support` validates the update like constructor arguments. An updated
  `generator_override` stays read-only and hashable, and a changed copy equals
  a newly built spec, with a fingerprint of its own.
- `SynAugment.augment_single_series` validates `n_augment` (1 to 1000) like
  `FitAndSimulate`; `n_augment=0` used to return an empty list.
- pandas output of a spec's `apply` and of every `SynAugment` method has a
  fresh `RangeIndex`; synthetic rows used to repeat their source's row labels.

### Fixed

- Native calls no longer hang in a process forked after the parent had made one,
  such as the workers of a data loader. The threads of the parent do not exist
  there, and the process now starts its own. This holds for `generate()`,
  `GroupPrior`, the `DBA` augmenter, feature diagnostics and
  `MARGenerator.tune_to_features`, with any `n_jobs`; `n_jobs=1` uses the calling
  thread instead of a pool of one.
- Variance changepoints skip missing values in their rolling mean and leave
  them missing, instead of spreading NaN through the rest of the series
  (seen on IoTSensor series, whose failures leave gaps).
- `SynSet.generate` keeps a column that only some generators add (such as
  the `event` indicator of `DailyActiveUsersGenerator`, or exogenous
  columns), null for the other generators' series, instead of failing to
  concatenate. This made `SynSet(pretraining_pool(include_extended=True))`
  fail.
- `augment` is reproducible on polars input, `_aug_` ids no longer collide
  with existing ids, and unknown `generator_override` keys warn.
- `mixup(alpha=nan or inf)` is rejected.
- An explicit `engine` converts the input natively (pyarrow when available)
  and skips the conversion when it already matches the input library. pandas 3
  input with missing values in a string column no longer fails with
  `engine="polars"`; missing values arrive as nulls.
- `SynAugment(seed=...)` rejects bools and strings, like spec seeds. It now
  takes only a non-negative int or `None`; `np.random.SeedSequence` and array
  seeds are no longer accepted.
- `analyze` no longer averages an empty list (numpy `RuntimeWarning`) when
  every squared-return autocorrelation is undefined.
- `synforecast.__version__` falls back to `"0+unknown"` when package metadata
  is missing.

### Removed

- **Breaking:** `Multivariatizer`, including `apply_overlays` and
  `last_recipe`. Use `GroupPrior(mechanism=CoupledSpec(...))`; recipes come
  back with every group, and `overlays=GroupOverlaySpec(...)` replaces
  `apply_overlays=True`.
- Python 3.10 support (end of life 2026-10-31). synforecast now requires
  Python 3.11 or newer.

### Reproducibility

- Same-seed output of periodic `GaussianProcessGenerator` differs from 0.2.0;
  the sampled distribution is unchanged.
- Same-seed output of `KernelSynthGenerator` differs from 0.2.0; the sampled
  distribution is unchanged up to the jitter.
- `pretraining_pool` and `interpretable_pool` build the same generators with
  the same seeds as 0.2.0; only their KernelSynth and periodic
  `GaussianProcessGenerator` entries produce different output. Every other
  generator is bit-identical to 0.2.0.
- The released overlays (changepoints, anomalies, missing data) draw exactly
  as in 0.2.0 on every generation path, whether set through `overlays` or
  the deprecated flat arguments; `tests/test_overlay_parity.py` pins them.
  The exception is `StateSpaceGenerator.generate_with_states` with
  changepoints or anomalies on (see Changed).

## 0.2.0 - 2026-10-12

### Added

- `synforecast.evaluation`: `compute_features` (twelve scale-free features per
  series) and `feature_coverage` / `compare_feature_coverage`, which score how
  well a synthetic corpus covers real data.
- Opt-in `seasonal_pool(freq=...)` preset and
  `pretraining_pool(include_seasonal=...)` for strongly seasonal data.
- `MARGenerator` for GRATIS-style mixture-autoregressive simulation, with
  `tune_to_features` for feature-targeted generation. It is also part of
  `pretraining_pool`.
- `SynAugment.mbb` (moving-block bootstrap) and `SynAugment.dba` (DTW
  barycenter averaging).
- Native Rust paths for MAR generation, features, decomposition, MBB, DTW, and
  DBA.

### Changed

- Renamed `balanced_pool` to `interpretable_pool` and `include_balanced` to
  `include_interpretable`. The old names still work but warn.
- `interpretable_pool` derives its seasonal period from `freq` instead of
  hardcoding 12, and accepts a `seasonal_period` override. Its cyclic
  variants take their mean period from it instead of a fixed 50 steps.
- `SynAugment.mbb` and `SynAugment.dba` skip unusable series with a warning.
- Removed the unused dense pairwise-DTW API.

### Fixed

- `MARGenerator` validates parameters and stationarity, including mixtures
  above AR order 32, and raises instead of silently substituting noise.
- MAR fallback noise honors `standardize=True`.
- Native MAR coefficient-offset overflow.
- Overlays (changepoints, anomalies, missingness) no longer affect each
  other or the base series. Previously, enabling one could move another, and
  for IoTSensor and DailyActiveUsers change later series.

### Reproducibility

- Same-seed output differs from 0.1.0 for the cyclic pool variants,
  IoTSensor, DailyActiveUsers, and multi-series ETS/StateSpace
  `generate_with_states`; with overlays enabled also for KernelSynth, Copula,
  VAR and TCM.

## 0.1.0 - Initial release
