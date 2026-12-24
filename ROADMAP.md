# SynForecast Roadmap

## Augmentation

- **Optional moment matching** — augmented series are pinned to the source mean,
  std, and lag-1 ACF by construction; add `match_moments=False` and test whether
  unpinned should be the default. Highest priority here.
- **Strategy selection** — ~~unified API~~ — done: fit-and-simulate, mixup, MBB
  and DBA ship as frozen specs with `apply()`. Still open: the jitter/scale/warp
  baselines.
- **Wider fitter coverage** — 9 fitters against 36 generators, so only a quarter of
  the library is reachable; add ETS, StateSpace, INAR, multi-period seasonal.
- **Panel-aware augmentation** — augment jointly to preserve cross-series
  correlation instead of series-by-series.
- ~~**Exogenous passthrough**~~ — done: extra columns are carried through
  augmentation.
- **X-conditioned fit-and-simulate** — simulate the target driven by given
  exogenous inputs.
- **Fit diagnostics** — return ranked candidates with fit scores so a poor
  best-fit is visible rather than silent.
- **Rust batch path** — route fitted-generator simulation through it so
  augmentation scales like generation.

## Covariate groups

- ~~**Related covariates**~~ — done: `LinkedDrivers` holds covariates that follow
  a hidden cause, each other or the target, with one or more causes each. Series
  in between can stay hidden, and the target may respond to a hidden series as
  well or instead.
- **Causes that act together** — several causes of a covariate add up. One that
  only matters while another is active needs a product or gate between them, as
  the target's own response already has. Add it only if the comparison below
  shows that it matters.
- **More interactions per group** — a sampled `RegressionSpec` has at most one
  product or gate, between two covariates; only `FixedRegressionSpec` takes more,
  written out by hand. Sample several per group, also between more than two
  covariates.
- **Usefulness** — nothing shows yet that these mechanisms improve a trained
  model. Train with and without them and compare on real tasks with covariates,
  such as those in fev-bench. Do this before adding mechanisms.
- **Probes for linked covariates** — `probe_suite()` has no case that shows
  whether a model tells a cause from an indirect cause, a proxy, a confounded
  covariate or a consequence of the target. The recipes label them. The
  comparison above needs one.
- **Recommended prior** — every new mechanism is off by default, and a
  `GroupPrior` has one mechanism. Add a covariate counterpart of
  `pretraining_pool()` that mixes them, with weights that the comparison above
  supports. The default pool draws its covariates independently.
- **Fidelity to real covariates** — compare how covariates relate to the target
  and to each other in sampled groups and in real panels.
- **More domains** — a domain is a preset that returns a `GroupPrior`:
  `retail_prior()` is a regression and `energy_prior()` a simulation. Add a
  simulator, as `EnergySimulator` is, only where a regression cannot give the
  shapes. Candidates, in this order, each once the comparison above shows that
  the existing presets help:
  1. *Health and epidemics* (simulator) — infections lead to hospital
     admissions, then to intensive care, each with a delay; vaccinations and
     measures change the spread. Mostly past-only covariates, which the other
     two domains have few of. fev-bench: `uk_covid_nation`.
  2. *Air quality* (simulator) — pollutants from traffic and heating build up
     in calm, cold weather. The simulated weather of the energy domain can be
     reused. fev-bench: `uci_air_quality`.
  3. *Traffic and mobility* (simulator) — flow and speed collapse once demand
     passes capacity; weather, holidays and events move the demand. Real panels
     are common, but few have covariates.
  4. *IT operations* (simulator) — requests drive processor use, and latency
     rises steeply near saturation; deployments and incidents shift the level.
  5. *Travel and hospitality* (preset) — bookings made so far lead arrivals, with
     holidays, events and prices.

  Within retail, add availability: sales stop when stock runs out, and the
  number of customers is known only up to the origin. fev-bench: `rohlik`,
  `rossmann`. Macroeconomic panels need cointegration (below) rather than a
  domain.
- **Several targets per regression** — `RegressionSpec` has one target per group.
  Let one promotion move several stores or products, each with its own response,
  and let a product take sales from another. `CoupledSpec` and `VARXSpec` have
  several targets, but only lagged copies of a covariate or linear effects.
- **Categorical covariates** — only flags and numbers are generated.
- **Static covariates** — properties that do not change over time, such as the
  type of a store or its region, and that set the level of a target or its
  response to other covariates. Most useful with several targets per group.
- **Holiday calendars** — events come at random or every fixed number of steps.
  Add holidays on real dates, also ones that move, such as Easter, and that
  differ between countries.
- **Real series as covariates** — `sample_onto()` puts effects on real targets;
  also draw the covariates from given series.
- **Cointegration in `CoupledSpec`** — channels share short-run variation and
  lags, but no long-run equilibrium.
- **Interventions** — the same group with one covariate changed, to test whether
  a model learned an effect or a correlation.
- **Smaller gaps** — covariates that respond to the target and also change it,
  such as a price that follows demand; covariates whose history starts late while
  that of the target does not (`LateStart` starts them together); and several
  forecasts of the same covariate.

## Evaluation

- **Feature-space coverage** — shipped in `synforecast.evaluation`: a frozen
  twelve-feature `native_v1` schema and real-anchored PCA grid coverage. The
  benchmarks score coverage instead by full-feature nearest-neighbour distance
  at a radius calibrated on held-out real series; promote that score to the
  API so users can reproduce them. Then add tsfeatures/catch22 parity and
  per-feature attribution of uncovered regions. Benchmark scripts follow
  separately.
- **Seasonal coverage** — `seasonal_pool` is opt-in. Next: measure the
  forecasting utility of pool + `seasonal_pool` pretraining on a seasonal
  panel, and run a pre-declared test of a period-aware default (on only for
  periods 4 and 12).
- **Nearest-neighbour distance to real data** — promote the memorization check
  from notebook to API; it shares the machinery of calibrated coverage above.
- **Fidelity scores** — discriminative and predictive scores for comparing
  generation methods.
- **Wider benchmarks** — extend `when_synthetic_helps` beyond one model and
  dataset.

## Performance

- **`GroupPrior` kernels** — the default prior takes about 0.2 ms of CPU time
  per group of 1,024 steps, as before the covariate mechanisms, and groups of
  `linked_driver_pool()` about twice the time of the same covariates unlinked.
  The native kernels take about 70% of the time of the default prior and 60% of
  that of linked groups, and planning in Python 15% and 25%. `draw_series` and
  `follow` come first; planning matters for `retail_prior()`, where it takes 30%,
  and for `n_jobs`, since threads do not help it.
- **`energy_prior()` and group overlays** — energy groups are drawn at about 40% of
  the speed of the default prior, and overlays halve it. Over 80% of the time of an
  energy group is the simulation in NumPy.
- **Group benchmarks** — `benchmark_groups.py` leaves out energy, linked
  covariates, overlays and `to_padded()`. Cover them, store the results and
  check for regressions.
- **Rust SARIMA exogenous support**, then drop the Python SARIMA path.
- **Rust batch dispatch** for `Copula`, `VAR`, `DailyActiveUsers`, `IoTSensor`.
- **Streaming generation** — `generate_values` and `members=` give
  DataFrame-free, per-draw generation in memory; next is chunked Parquet/Arrow
  output for corpora larger than memory.
- **TCM cost** — TCM takes over 80% of `pretraining_pool` generation time at
  every length from 128 to 8,192 steps, with 3 of about 60 entries; speed up
  its causal-model simulation.
- **Fresh-seed draws** — rebuilding a pool member with a new seed costs more
  than drawing its series; make per-draw reseeding cheaper than a full rebuild.
- **Long-series KernelSynth** — sampling is O(n^2) per kernel term but only
  about 11% of pool time at 8,192 steps; sample fast-decaying terms by
  circulant embedding if corpora get longer.

## Integrations and docs

- **Hierarchical panels** — panels that aggregate coherently, across series
  (store, region, total) and over time (days to weeks), for testing
  reconciliation.
- **Streaming guide** — how to feed a data loader from `GroupPrior`: one shard
  per worker with `start_group`, `recipes=False` and `to_padded()`. Eight workers
  gave six times the throughput of one; sixteen gave no more, probably because of
  the transfer between processes.
- **Covariate guide** — which mechanism and spec to use when, with a section on
  `ObservationSpec`, which only the API page covers now. Split the one groups
  notebook along the way.
- ~~**Split `groups.py`**~~ — done: `synforecast.groups` is a package, and a
  mechanism implements one interface (`groups/mechanism.py`).
- **Generator selection guide** — a decision path to a generator or pool, instead
  of reading all 36 pages.

## Under consideration

- **Deep generative models** (GAN/VAE/diffusion) — heavy deps, GPU time, and
  per-dataset training conflict with cheap deterministic CPU generation;
- **Irregular sampling** — non-uniform time grids and channels observed at
  different times.
