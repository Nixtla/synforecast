//! Kernels behind `synforecast.groups`: pooled series draws, effect
//! composition, and the recursive filters of grouped tasks.
//!
//! Apart from terms with a lead, which read their driver ahead, every kernel is
//! causal: the output at time `t` reads inputs at or before `t`, plus
//! statistics of the first `burn_in` steps (the calibration window), which the
//! Python side discards.

use rayon::prelude::*;

use crate::batch::{dispatch_with_events, get_or_create_pool, GEN_KERNEL_SYNTH};
use crate::generators::covariates::SharedEvents;
use crate::generators::kernel_synth::kernel_synth_with_status;
use crate::group_params::{param_seed, randomize, Randomizer};
use crate::rng::SfRng;

/// Emitted values must stay finite and below this magnitude.
pub const MAX_ABS: f64 = 1e8;
/// Standard deviations below this on the calibration window are degenerate.
pub const MIN_STD: f64 = 1e-8;
/// Largest |log multiplier| of a multiplicative effect (ln MAX_ABS); beyond it the composition falls back to additive.
pub const MAX_LOG_MULTIPLIER: f64 = 18.420_680_743_952_367;

pub const KIND_LINEAR: u8 = 0;
pub const KIND_SATURATING: u8 = 1;
pub const KIND_QUADRATIC: u8 = 2;
pub const KIND_SIGNED_SQRT: u8 = 3;
pub const KIND_ABS_SQRT: u8 = 4;
pub const KIND_THRESHOLD: u8 = 5;
pub const KIND_HINGE: u8 = 6;
pub const KIND_PRODUCT: u8 = 7;
pub const KIND_GATE: u8 = 8;
pub const KIND_VSHAPE: u8 = 9;
pub const KIND_DIFFERENCE: u8 = 10;
/// Rules act on the composed target instead of adding to the effect.
pub const KIND_SWITCH: u8 = 11;
pub const KIND_CAPACITY: u8 = 12;

/// Drivers are standardized with calibration-window statistics.
pub const SCALE_WINDOW: u8 = 0;
/// Drivers enter terms as they are (events, indicators).
pub const SCALE_UNIT: u8 = 1;
/// Drivers enter as relative deviations from their calibration-window mean,
/// in units of [`RELATIVE_UNIT`].
pub const SCALE_RELATIVE: u8 = 2;
/// The relative change that counts as one unit under [`SCALE_RELATIVE`].
pub const RELATIVE_UNIT: f64 = 0.2;

pub const CAL_CALIBRATED: i32 = 0;
pub const CAL_NULL: i32 = 1;
pub const CAL_NOMINAL_EFFECT: i32 = 2;
pub const CAL_NOMINAL_BASE: i32 = 3;
pub const CAL_FIXED: i32 = 4;
/// Every term reads a unit or relative driver, so nothing was calibrated.
pub const CAL_UNIT: i32 = 5;

pub const COMP_ADDITIVE: i32 = 0;
pub const COMP_MULTIPLICATIVE: i32 = 1;

fn run<T: Send>(n_workers: usize, work: impl FnOnce() -> T + Send) -> Result<T, String> {
    if n_workers > 0 {
        Ok(get_or_create_pool(n_workers)?.install(work))
    } else {
        Ok(work())
    }
}

/// Split `flat` into consecutive mutable chunks of the given lengths.
fn chunks_mut<'a>(mut flat: &'a mut [f64], lengths: &[usize]) -> Vec<&'a mut [f64]> {
    let mut out = Vec::with_capacity(lengths.len());
    for &len in lengths {
        let (head, tail) = flat.split_at_mut(len);
        out.push(head);
        flat = tail;
    }
    out
}

/// One generator configuration: a batch type id with its parameters, and an
/// optional [`Randomizer`] that re-samples constructor-randomized parameters
/// per draw.
pub struct SeriesSpec {
    pub gen_type: i32,
    pub scalar_params: Vec<f64>,
    pub array_params: Vec<Vec<f64>>,
    pub randomizer: Option<Randomizer>,
}

/// Outcome of one draw request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrawStatus {
    Ok,
    /// The generator returned its white-noise fallback (KernelSynth).
    Fallback,
    /// The generator rejected its parameters or panicked; values are zeros.
    Error(String),
}

/// The parameters one draw uses: the template, re-sampled when randomized.
pub fn draw_params(spec: &SeriesSpec, seed: u64) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let mut sp = spec.scalar_params.clone();
    let mut ap = spec.array_params.clone();
    if let Some(r) = &spec.randomizer {
        let mut rng = SfRng::new(param_seed(seed));
        randomize(r, &mut sp, &mut ap, &mut rng)?;
    }
    Ok((sp, ap))
}

fn draw_one(
    spec: &SeriesSpec,
    out: &mut [f64],
    seed: u64,
    shared: Option<SharedEvents>,
) -> DrawStatus {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let owned;
        let (sp, ap) = if spec.randomizer.is_some() {
            owned = draw_params(spec, seed)?;
            (&owned.0, &owned.1)
        } else {
            (&spec.scalar_params, &spec.array_params)
        };
        if spec.gen_type == GEN_KERNEL_SYNTH && shared.is_none() {
            if ap.len() < 2 {
                return Err("kernel_synth: expected >= 2 array params".to_string());
            }
            kernel_synth_with_status(out, sp, &ap[0], &ap[1], seed)
        } else {
            dispatch_with_events(spec.gen_type, out, sp, ap, seed, shared).map(|()| false)
        }
    }));
    match result {
        Ok(Ok(false)) => DrawStatus::Ok,
        Ok(Ok(true)) => DrawStatus::Fallback,
        Ok(Err(msg)) => DrawStatus::Error(msg),
        Err(_) => DrawStatus::Error("generator panicked".to_string()),
    }
}

/// Draw one series per request in parallel into one flat buffer.
///
/// Request `i` draws `lengths[i]` values from `specs[spec_index[i]]` with
/// `seeds[i]`. Values are concatenated in request order; every request gets
/// its own [`DrawStatus`], so one failing draw never aborts the others.
/// Generator panics are caught and reported as errors.
///
/// With `events`, every request takes part in given events: `events.0` holds
/// their activity, laid out as the values, and `events.1` the share of them
/// each request joins. Only the event and price generators can.
pub fn draw_series(
    specs: &[SeriesSpec],
    spec_index: &[u32],
    lengths: &[usize],
    seeds: &[u64],
    events: Option<(&[f64], &[f64])>,
    n_workers: usize,
) -> Result<(Vec<f64>, Vec<DrawStatus>), String> {
    let n = lengths.len();
    if spec_index.len() != n || seeds.len() != n {
        return Err("spec_index, lengths and seeds must have equal lengths".into());
    }
    if let Some(&bad) = spec_index.iter().find(|&&i| i as usize >= specs.len()) {
        return Err(format!("spec index {bad} out of range"));
    }
    let total = lengths
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .ok_or("total length overflows")?;
    let shared: Vec<Option<SharedEvents>> = match events {
        None => vec![None; n],
        Some((active, share)) => {
            if active.len() != total || share.len() != n {
                return Err("events need one value per step and one share per series".into());
            }
            let mut rest = active;
            let joined = lengths.iter().zip(share).map(|(&len, &share)| {
                let (active, tail) = rest.split_at(len);
                rest = tail;
                Some(SharedEvents { active, share })
            });
            joined.collect()
        }
    };
    let mut flat: Vec<f64> = Vec::new();
    flat.try_reserve_exact(total)
        .map_err(|e| format!("cannot allocate {total} values: {e}"))?;
    flat.resize(total, 0.0);
    let chunks = chunks_mut(&mut flat, lengths);
    let statuses: Vec<DrawStatus> = run(n_workers, || {
        chunks
            .into_par_iter()
            .zip(spec_index.par_iter())
            .zip(seeds.par_iter())
            .zip(shared.par_iter())
            .map(|(((out, &si), &seed), &shared)| draw_one(&specs[si as usize], out, seed, shared))
            .collect()
    })?;
    Ok((flat, statuses))
}

/// `y[t] = phi * y[t-1] + x[t]` in place, with `y[-1] = init`.
#[inline]
pub fn ar_filter(x: &mut [f64], phi: f64, init: f64) {
    let mut prev = init;
    for v in x.iter_mut() {
        prev = phi * prev + *v;
        *v = prev;
    }
}

/// [`ar_filter`] started at the steady state of `x[0]`.
#[inline]
pub fn ar_filter_steady(x: &mut [f64], phi: f64) {
    if phi == 0.0 || x.is_empty() {
        return;
    }
    let init = x[0] / (1.0 - phi);
    ar_filter(x, phi, init);
}

fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Population standard deviation (two-pass, as numpy's `std`).
fn std(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

fn var(x: &[f64]) -> f64 {
    let s = std(x);
    s * s
}

fn ok(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite() && v.abs() < MAX_ABS)
}

/// Whether every applied log multiplier is within [-MAX_LOG_MULTIPLIER, MAX_LOG_MULTIPLIER].
fn multiplier_ok(applied: &[f64]) -> bool {
    applied.iter().all(|e| e.abs() <= MAX_LOG_MULTIPLIER)
}

/// Second-order filter with unit gain and poles `decay * exp(+-2 pi i / period)`,
/// started at the steady state of `x[0]`: a damped oscillation around the input.
pub fn oscillation_filter(x: &mut [f64], decay: f64, period: f64) {
    let Some(&first) = x.first() else { return };
    let a1 = 2.0 * decay * (std::f64::consts::TAU / period).cos();
    let a2 = -decay * decay;
    let gain = 1.0 - a1 - a2;
    let (mut y1, mut y2) = (first, first);
    for v in x.iter_mut() {
        let y = a1 * y1 + a2 * y2 + gain * *v;
        y2 = y1;
        y1 = y;
        *v = y;
    }
}

/// `x[t - lag]`, holding the first value before the start (no wrap-around).
#[inline]
fn lagged(x: &[f64], t: usize, lag: usize) -> f64 {
    x[t.saturating_sub(lag)]
}

/// `x[t - lag + lead]`, holding the first and last values outside the path.
#[inline]
fn shifted(x: &[f64], t: usize, lag: usize, lead: usize) -> f64 {
    x[(t + lead).saturating_sub(lag).min(x.len() - 1)]
}

/// One effect term (see `synforecast.groups.Term`).
#[derive(Clone, Copy)]
pub struct Term {
    pub kind: u8,
    pub driver: usize,
    pub partner: Option<usize>,
    pub lag: usize,
    pub partner_lag: usize,
    pub coef: f64,
    pub param: Option<f64>,
    pub adstock: Option<f64>,
    /// Steps by which the effect anticipates the driver.
    pub lead: usize,
    /// Period of a damped oscillation; needs `adstock` (the decay).
    pub period: Option<f64>,
    /// Hidden driver row and depth of a slowly varying coefficient,
    /// `coef * (1 + depth * tanh(z))`.
    pub modulator: Option<(usize, f64)>,
    /// Hidden driver row that multiplies the term where it reads its driver:
    /// the size of each event. Only for edges.
    pub factor: Option<usize>,
    /// Share of the demand above a capacity that waits for the next step.
    pub backlog: f64,
}

impl Term {
    /// Whether the term is a rule on the composed target.
    fn is_rule(&self) -> bool {
        matches!(self.kind, KIND_SWITCH | KIND_CAPACITY)
    }
}

/// Whether a kind maps one driver to an effect.
pub fn is_edge(kind: u8) -> bool {
    !matches!(kind, KIND_PRODUCT | KIND_GATE | KIND_SWITCH | KIND_CAPACITY) && kind <= KIND_CAPACITY
}

fn edge(kind: u8, x: f64, param: Option<f64>) -> f64 {
    match kind {
        KIND_LINEAR => x,
        KIND_SATURATING => {
            let s = param.unwrap_or(1.0);
            s * (x / s).tanh()
        }
        KIND_QUADRATIC => x * x,
        KIND_SIGNED_SQRT => x.signum() * x.abs().sqrt(),
        KIND_ABS_SQRT => x.abs().sqrt(),
        KIND_THRESHOLD => f64::from(u8::from(x > param.unwrap_or(0.0))),
        KIND_HINGE => (x - param.unwrap_or(0.0)).max(0.0),
        KIND_VSHAPE => (x - param.unwrap_or(0.0)).abs(),
        _ => f64::NAN,
    }
}

/// Values of one term over the whole path, drivers given row-major `(K, T)`.
fn term_values(term: &Term, z: &[f64], t_len: usize) -> Vec<f64> {
    let row = |i: usize| &z[i * t_len..(i + 1) * t_len];
    let x = row(term.driver);
    let mut out: Vec<f64> = match (term.kind, term.partner) {
        (KIND_PRODUCT, Some(p)) => {
            let w = row(p);
            (0..t_len)
                .map(|t| lagged(x, t, term.lag) * lagged(w, t, term.partner_lag))
                .collect()
        }
        (KIND_GATE, Some(p)) => {
            let w = row(p);
            let tau = term.param.unwrap_or(0.0);
            (0..t_len)
                .map(|t| {
                    let open = lagged(w, t, term.partner_lag) > tau;
                    if open {
                        lagged(x, t, term.lag)
                    } else {
                        0.0
                    }
                })
                .collect()
        }
        (KIND_DIFFERENCE, _) => (0..t_len)
            .map(|t| {
                let now = shifted(x, t, term.lag, term.lead);
                now - shifted(x, t, term.lag + 1, term.lead)
            })
            .collect(),
        _ => (0..t_len)
            .map(|t| edge(term.kind, shifted(x, t, term.lag, term.lead), term.param))
            .collect(),
    };
    out.iter_mut().for_each(|v| *v *= term.coef);
    if let Some(f) = term.factor {
        let f = row(f);
        for (t, v) in out.iter_mut().enumerate() {
            *v *= shifted(f, t, term.lag, term.lead);
        }
    }
    match (term.adstock, term.period) {
        (Some(decay), Some(period)) => oscillation_filter(&mut out, decay, period),
        (Some(decay), None) => {
            ar_filter_steady(&mut out, decay);
            out.iter_mut().for_each(|v| *v *= 1.0 - decay);
        }
        _ => {}
    }
    if let Some((m, depth)) = term.modulator {
        out.iter_mut()
            .zip(row(m))
            .for_each(|(v, z)| *v *= 1.0 + depth * z.tanh());
    }
    out
}

/// One cause of a linked series.
pub struct Cause<'a> {
    pub parent: &'a [f64],
    /// The edge, with its lag, distributed lag and direction, through which the
    /// standardized cause enters; `None` takes part in its events as they are.
    pub edge: Option<Term>,
    /// Lag behind the events, without an edge.
    pub lag: usize,
    /// Variance of the cause relative to the others.
    pub weight: f64,
    /// Share of the steps that count as events.
    pub event_share: f64,
}

impl Cause<'_> {
    /// What a follower sees of the cause: zero mean and unit variance over the
    /// first `known` steps, or all zeros if it is constant there.
    fn signal(&self, edge: &Term, known: usize) -> Vec<f64> {
        let mut z = self.parent.to_vec();
        standardize(&mut z, known);
        let mut out = term_values(edge, &z, z.len());
        standardize(&mut out, known);
        out
    }

    /// Mark the steps of `active` in which the cause has an event, by its first
    /// `known` steps.
    fn mark_events(&self, active: &mut [f64], known: usize) {
        let Some(edge) = &self.edge else {
            for (t, a) in active.iter_mut().enumerate() {
                if lagged(self.parent, t, self.lag) != 0.0 {
                    *a = 1.0;
                }
            }
            return;
        };
        let x = self.signal(edge, known);
        if x.iter().all(|v| *v == 0.0) {
            return;
        }
        let mut seen = x[..known].to_vec();
        let top = seen.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let rank = ((known - 1) as f64 * (1.0 - self.event_share)) as usize;
        let bar = *seen.select_nth_unstable_by(rank, f64::total_cmp).1;
        for (a, v) in active.iter_mut().zip(&x) {
            // A highest value that lasts longer than the share is all events
            if *v > bar || (bar == top && *v == top) {
                *a = 1.0;
            }
        }
    }
}

/// 1 while any of the `causes` has an event, over `t_len` steps. How high a
/// step must be for that depends on the first `known` ones only.
pub fn linked_events(causes: &[Cause], t_len: usize, known: usize) -> Vec<f64> {
    let mut active = vec![0.0; t_len];
    causes
        .iter()
        .for_each(|c| c.mark_events(&mut active, known));
    active
}

/// `own` with a `share` of its variance taken from its causes. It keeps its
/// mean and, as far as the two are uncorrelated, its variance. `in_logs` blends
/// the logs of the positive values and keeps the others. The causes are scaled
/// on their first `known` steps.
pub fn follow(own: &[f64], causes: &[Cause], share: f64, in_logs: bool, known: usize) -> Vec<f64> {
    let mut signal = vec![0.0; own.len()];
    for cause in causes {
        let Some(edge) = &cause.edge else { continue };
        let gain = cause.weight.sqrt();
        for (s, v) in signal.iter_mut().zip(cause.signal(edge, known)) {
            *s += gain * v;
        }
    }
    standardize(&mut signal, known);
    let sizes: Vec<f64> = if in_logs {
        own.iter().filter(|v| **v > 0.0).map(|v| v.ln()).collect()
    } else {
        own.to_vec()
    };
    let (level, scale) = (mean(&sizes), std(&sizes));
    if scale < MIN_STD || signal.iter().all(|v| *v == 0.0) {
        return own.to_vec();
    }
    let (kept, taken) = ((1.0 - share).sqrt(), share.sqrt() * scale);
    let blend = |x: f64, s: f64| level + kept * (x - level) + taken * s;
    own.iter()
        .zip(&signal)
        .map(|(&x, &s)| match in_logs {
            true if x > 0.0 => blend(x.ln(), s).exp(),
            true => x,
            false => blend(x, s),
        })
        .collect()
}

/// Zero mean and unit variance over the first `known` steps, in place; zeros if
/// `x` is constant there.
fn standardize(x: &mut [f64], known: usize) {
    let (m, s) = (mean(&x[..known]), std(&x[..known]));
    if s < MIN_STD {
        x.fill(0.0);
    } else {
        x.iter_mut().for_each(|v| *v = (*v - m) / s);
    }
}

/// Inputs of one group's composition.
pub struct ComposeInput<'a> {
    /// Target base, length `T` (fixed regressions include intercept and noise).
    pub base: &'a [f64],
    /// Raw drivers, row-major `(K, T)`.
    pub drivers: &'a [f64],
    pub n_drivers: usize,
    pub terms: &'a [Term],
    pub persistence: f64,
    pub target_ar: f64,
    pub composition: i32,
    pub share: f64,
    pub log_std: f64,
    /// Scale mode of every driver row; empty means [`SCALE_WINDOW`].
    pub driver_scale: &'a [u8],
    /// Bounds of the target, infinite where there is none: the composition is
    /// clipped to them, and a target bounded below rests there while closed.
    pub low: f64,
    pub high: f64,
    /// Steps from the start that the bounds hold for.
    pub bounded: usize,
    /// Trailing steps drawn for leads and discarded with the burn-in.
    pub tail: usize,
}

/// Outputs of one group's composition.
pub struct ComposeOutput {
    pub y: Vec<f64>,
    /// Applied effect: `scale * (effect - center)`, additive or log-space.
    pub effect: Vec<f64>,
    pub cal_mean: Vec<f64>,
    pub cal_std: Vec<f64>,
    pub center: f64,
    pub scale: f64,
    pub calibration: i32,
    pub composition: i32,
    pub ok: bool,
    pub realized: f64,
    /// Scale of the terms on unit and relative drivers.
    pub unit_scale: f64,
    /// Per term: the rest level of a switch, the target units per driver unit
    /// of a capacity (NaN when it could not be applied), NaN otherwise.
    pub rule_reference: Vec<f64>,
}

/// Apply switches and capacities to the composed target, in term order.
///
/// A switch closes the target while its driver is positive: `coef` is the
/// share of the distance to the rest level that is kept. A capacity caps the
/// target at `coef` times the driver; with `calibrate` both sides are first
/// expressed relative to their calibration-window means. The share `backlog` of
/// what a capacity cuts off waits, and adds to the next step.
fn apply_rules(input: &ComposeInput, y: &mut [f64], b: usize, calibrate: bool) -> Vec<f64> {
    let t_len = y.len();
    let mut reference = vec![f64::NAN; input.terms.len()];
    for (r, term) in reference.iter_mut().zip(input.terms) {
        let x = &input.drivers[term.driver * t_len..(term.driver + 1) * t_len];
        let at = |t: usize| shifted(x, t, term.lag, term.lead);
        match term.kind {
            KIND_SWITCH => {
                let rest = if input.low.is_finite() {
                    input.low
                } else if !calibrate {
                    0.0
                } else {
                    y[..b].iter().copied().fold(f64::INFINITY, f64::min)
                };
                for (t, v) in y.iter_mut().enumerate() {
                    if at(t) > 0.0 {
                        *v = rest + term.coef * (*v - rest);
                    }
                }
                *r = rest;
            }
            KIND_CAPACITY => {
                let mut units = term.coef;
                if calibrate {
                    let (my, mx) = (mean(&y[..b]), mean(&x[..b]));
                    if my < MIN_STD || mx < MIN_STD {
                        continue;
                    }
                    units *= my / mx;
                }
                let mut waiting = 0.0;
                for (t, v) in y.iter_mut().enumerate() {
                    let limit = units * at(t);
                    if term.backlog > 0.0 {
                        // What waits must not lift the target over its bound.
                        let bound = if t < input.bounded {
                            input.high
                        } else {
                            f64::INFINITY
                        };
                        let wanted = *v + waiting;
                        *v = wanted.min(limit).min(bound);
                        waiting = term.backlog * (wanted - *v);
                    } else {
                        *v = v.min(limit);
                    }
                }
                *r = units;
            }
            _ => {}
        }
    }
    reference
}

/// Compose one group's target from its base and drivers.
///
/// With `calibrate`, drivers are standardized with calibration-window
/// statistics, the summed effect is centered on that window and scaled to the
/// requested strength (see `GroupPrior`); a failing multiplicative
/// composition (a non-finite or too large target, or a multiplier outside
/// [1/MAX_ABS, MAX_ABS] on the emitted window) falls back to additive. Without `calibrate` (fixed
/// regressions), terms act on raw drivers with their literal coefficients.
///
/// Terms on unit or relative drivers are not calibrated: events are too sparse
/// for window statistics, so one unit of such a term has the size one standard
/// deviation of a calibrated effect has. The target is clipped to its bounds
/// after target AR feedback; rules then act on it.
pub fn compose(input: &ComposeInput, burn_in: usize, calibrate: bool) -> ComposeOutput {
    let t_len = input.base.len();
    let b = burn_in.min(t_len);
    let end = t_len.saturating_sub(input.tail).max(b);
    let k = input.n_drivers;
    let mode = |i: usize| input.driver_scale.get(i).copied().unwrap_or(SCALE_WINDOW);
    // Leads read ahead: keep statistics of the effect and of the composed
    // target off the emitted window.
    let ahead = input.terms.iter().map(|t| t.lead).max().unwrap_or(0);
    let eb = b.saturating_sub(ahead);

    let mut cal_mean = vec![0.0; k];
    let mut cal_std = vec![1.0; k];
    let z: Vec<f64> = if calibrate {
        let mut z = input.drivers.to_vec();
        for i in 0..k {
            if mode(i) == SCALE_UNIT {
                continue;
            }
            let row = &mut z[i * t_len..(i + 1) * t_len];
            let m = mean(&row[..b]);
            let mut s = std(&row[..b]);
            if mode(i) == SCALE_RELATIVE {
                s = RELATIVE_UNIT * m.abs();
            }
            if s < MIN_STD {
                s = 1.0;
            }
            cal_mean[i] = m;
            cal_std[i] = s;
            row.iter_mut().for_each(|v| *v = (*v - m) / s);
        }
        z
    } else {
        input.drivers.to_vec()
    };

    let mut effect = vec![0.0; t_len];
    let mut unit_effect: Option<Vec<f64>> = None;
    let mut calibrated_terms = 0usize;
    for term in input.terms.iter().filter(|t| !t.is_rule()) {
        let v = term_values(term, &z, t_len);
        let unit = calibrate
            && (mode(term.driver) != SCALE_WINDOW
                || term.partner.is_some_and(|p| mode(p) != SCALE_WINDOW));
        let sum = if unit {
            unit_effect.get_or_insert_with(|| vec![0.0; t_len])
        } else {
            calibrated_terms += 1;
            &mut effect
        };
        sum.iter_mut().zip(&v).for_each(|(e, x)| *e += x);
    }
    ar_filter_steady(&mut effect, input.persistence);
    if let Some(u) = unit_effect.as_mut() {
        ar_filter_steady(u, input.persistence);
        // Unit gain, so persistence spreads an event without inflating it.
        u.iter_mut().for_each(|v| *v *= 1.0 - input.persistence);
    }

    let (center, effect_std, base_calibration) = if calibrate {
        let center = mean(&effect[..eb]);
        effect.iter_mut().for_each(|v| *v -= center);
        let mut effect_std = std(&effect[..eb]);
        let mut calibration = CAL_CALIBRATED;
        if calibrated_terms == 0 {
            calibration = if unit_effect.is_some() {
                CAL_UNIT
            } else {
                CAL_NULL
            };
            effect_std = 1.0;
        } else if effect_std < MIN_STD {
            calibration = CAL_NOMINAL_EFFECT;
            effect_std = 1.0;
        }
        (center, effect_std, calibration)
    } else {
        (0.0, 1.0, CAL_FIXED)
    };

    // Returns (target, applied effect, scale, calibration) for one composition.
    let compose_with = |composition: i32| -> (Vec<f64>, Vec<f64>, f64, i32) {
        let mut calibration = base_calibration;
        let scale = if !calibrate {
            1.0
        } else if composition == COMP_MULTIPLICATIVE {
            input.log_std / effect_std
        } else {
            let mut base_std = std(&input.base[..b]);
            if base_std < MIN_STD {
                if calibration == CAL_CALIBRATED {
                    calibration = CAL_NOMINAL_BASE;
                }
                base_std = 1.0;
            }
            (input.share / (1.0 - input.share)).sqrt() * base_std / effect_std
        };
        let mut applied: Vec<f64> = effect.iter().map(|e| scale * e).collect();
        if let Some(u) = &unit_effect {
            let unit_scale = scale * effect_std;
            applied
                .iter_mut()
                .zip(u)
                .for_each(|(a, e)| *a += unit_scale * e);
        }
        let mut y: Vec<f64> = if composition == COMP_MULTIPLICATIVE {
            input
                .base
                .iter()
                .zip(&applied)
                .map(|(b, e)| b * e.exp())
                .collect()
        } else {
            input
                .base
                .iter()
                .zip(&applied)
                .map(|(b, e)| b + e)
                .collect()
        };
        ar_filter_steady(&mut y, input.target_ar);
        // Before the rules, whose references then describe the real target. NaN
        // and values past the limit stay, for the check to reject.
        for v in y.iter_mut().take(input.bounded) {
            if *v < input.low && *v > -MAX_ABS {
                *v = input.low;
            } else if *v > input.high && *v < MAX_ABS {
                *v = input.high;
            }
        }
        (y, applied, scale, calibration)
    };

    let mut composition = input.composition;
    let (mut y, mut applied, mut scale, mut calibration) = compose_with(composition);
    let mut good =
        ok(&y[b..end]) && (composition != COMP_MULTIPLICATIVE || multiplier_ok(&applied[b..end]));
    if !good && composition == COMP_MULTIPLICATIVE {
        composition = COMP_ADDITIVE;
        (y, applied, scale, calibration) = compose_with(composition);
        good = ok(&y[b..end]);
    }
    let rule_reference = apply_rules(input, &mut y, eb, calibrate);
    good = good && ok(&y[b..end]);

    let realized = if composition == COMP_MULTIPLICATIVE {
        std(&applied[b..end])
    } else {
        let ve = var(&applied[b..end]);
        let vb = var(&input.base[b..end]);
        if ve + vb > 0.0 {
            ve / (ve + vb)
        } else {
            0.0
        }
    };
    ComposeOutput {
        y,
        effect: applied,
        cal_mean,
        cal_std,
        center,
        scale,
        calibration,
        composition,
        ok: good,
        realized,
        unit_scale: scale * effect_std,
        rule_reference,
    }
}

/// Compose many groups in parallel.
pub fn compose_batch(
    inputs: &[ComposeInput],
    burn_in: usize,
    calibrate: bool,
    n_workers: usize,
) -> Result<Vec<ComposeOutput>, String> {
    run(n_workers, || {
        inputs
            .par_iter()
            .map(|input| compose(input, burn_in, calibrate))
            .collect()
    })
}

/// Column-wise AR(1) of a row-major `(T, M)` array: `y[t] = phi * y[t-1] + x[t]`
/// with `y[-1] = init`.
pub fn ar_columns(x: &mut [f64], m: usize, phi: f64, init: &[f64]) {
    if m == 0 || x.is_empty() {
        return;
    }
    let mut prev = init.to_vec();
    for row in x.chunks_mut(m) {
        for (v, p) in row.iter_mut().zip(prev.iter_mut()) {
            *p = phi * *p + *v;
            *v = *p;
        }
    }
}

/// VAR recursion: `y[t] = drive[t] + sum_l A_l y[t-1-l]` for `t >= p`, with
/// `y[t] = drive[t]` for `t < p`. `drive` is row-major `(T, N)`, `lags` is
/// `(p, N, N)` row-major.
pub fn var_filter(drive: &[f64], n: usize, lags: &[f64], p: usize) -> Vec<f64> {
    let t_len = drive.len().checked_div(n).unwrap_or(0);
    let mut y = drive.to_vec();
    for t in p..t_len {
        for l in 0..p {
            let a = &lags[l * n * n..(l + 1) * n * n];
            let src = (t - 1 - l) * n;
            for i in 0..n {
                let mut acc = 0.0;
                let row = &a[i * n..(i + 1) * n];
                for j in 0..n {
                    acc += row[j] * y[src + j];
                }
                y[t * n + i] += acc;
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(kind: u8) -> Term {
        Term {
            kind,
            driver: 0,
            partner: None,
            lag: 0,
            partner_lag: 0,
            coef: 1.0,
            param: None,
            adstock: None,
            lead: 0,
            period: None,
            modulator: None,
            factor: None,
            backlog: 0.0,
        }
    }

    /// An uncalibrated group: zero base, one driver, one term.
    fn fixed<'a>(base: &'a [f64], drivers: &'a [f64], terms: &'a [Term]) -> ComposeInput<'a> {
        ComposeInput {
            base,
            drivers,
            n_drivers: drivers.len() / base.len(),
            terms,
            persistence: 0.0,
            target_ar: 0.0,
            composition: COMP_ADDITIVE,
            share: 0.5,
            log_std: 0.2,
            driver_scale: &[],
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
            bounded: usize::MAX,
            tail: 0,
        }
    }

    #[test]
    fn clipping_keeps_invalid_targets_invalid() {
        let base = [1.0; 6];
        let drivers = [2.0; 6];
        let linear = |coef: f64| Term {
            coef,
            ..term(KIND_LINEAR)
        };
        let run = |terms: &[Term]| {
            let input = ComposeInput {
                low: 0.0,
                high: 1.5,
                bounded: usize::MAX,
                ..fixed(&base, &drivers, terms)
            };
            compose(&input, 2, false)
        };
        let floored = run(&[linear(-1.0)]);
        assert!(floored.ok && floored.y.iter().all(|v| *v == 0.0));
        let capped = run(&[linear(3.0)]);
        assert!(capped.ok && capped.y.iter().all(|v| *v == 1.5));
        // inf - inf, -inf and a value past the limit
        assert!(!run(&[linear(1e308), linear(-1e308)]).ok);
        assert!(!run(&[linear(-1e308)]).ok);
        assert!(!run(&[linear(-1e9)]).ok);
        assert!(!run(&[linear(1e9)]).ok);
    }

    #[test]
    fn leads_and_differences_read_the_right_steps() {
        let z: Vec<f64> = (0..6).map(|i| f64::from(i * i)).collect();
        let lead = Term {
            lead: 2,
            ..term(KIND_LINEAR)
        };
        assert_eq!(
            term_values(&lead, &z, 6),
            vec![4.0, 9.0, 16.0, 25.0, 25.0, 25.0]
        );
        let diff = term_values(&term(KIND_DIFFERENCE), &z, 6);
        assert_eq!(diff, vec![0.0, 1.0, 3.0, 5.0, 7.0, 9.0]);
    }

    #[test]
    fn oscillation_has_unit_gain_and_overshoots() {
        let t = Term {
            adstock: Some(0.9),
            period: Some(12.0),
            ..term(KIND_LINEAR)
        };
        let mut z = vec![0.0; 10];
        z.extend(vec![1.0; 390]);
        let v = term_values(&t, &z, 400);
        assert!(v[..10].iter().all(|x| x.abs() < 1e-12));
        assert!((v[399] - 1.0).abs() < 1e-9);
        assert!(v.iter().copied().fold(0.0, f64::max) > 1.3);
    }

    #[test]
    fn rule_references_ignore_the_emitted_window() {
        // A leading edge brings emitted driver values into the last burn-in
        // steps of the target; no rule reference may use them.
        let (b, n, lead) = (32, 64, 4);
        let base: Vec<f64> = (0..n).map(|t| 10.0 + (t as f64 * 0.7).sin()).collect();
        let terms = |kind| {
            let mut edge = term(KIND_LINEAR);
            edge.lead = lead;
            let mut rule = term(kind);
            rule.driver = 1;
            [edge, rule]
        };
        let mut drivers: Vec<f64> = (0..n).map(|t| (t as f64 * 1.3).cos()).collect();
        drivers.extend((0..n).map(|t| 1.0 + (t % 3) as f64));
        let mut changed = drivers.clone();
        changed[b..n].iter_mut().for_each(|v| *v -= 50.0);
        for kind in [KIND_SWITCH, KIND_CAPACITY] {
            let terms = terms(kind);
            let reference = |d: &[f64]| {
                let mut input = fixed(&base, d, &terms);
                input.share = 0.5;
                compose(&input, b, true).rule_reference[1]
            };
            let r = reference(&drivers);
            assert!(r.is_finite());
            assert_eq!(r, reference(&changed));
        }
    }

    #[test]
    fn switches_and_capacities_act_on_the_target() {
        let base = [4.0, 4.0, 4.0, 4.0];
        let drivers = [0.0, 1.0, 1.0, 0.0, 3.0, 3.0, 9.0, 9.0];
        let terms = [
            Term {
                coef: 0.25,
                ..term(KIND_SWITCH)
            },
            Term {
                driver: 1,
                ..term(KIND_CAPACITY)
            },
        ];
        let out = compose(&fixed(&base, &drivers, &terms), 1, false);
        assert_eq!(out.y, vec![3.0, 1.0, 1.0, 4.0]);
        assert_eq!(out.rule_reference, vec![0.0, 1.0]);
        assert!(out.effect.iter().all(|e| *e == 0.0));
    }

    #[test]
    fn unmet_demand_waits() {
        let base = [5.0, 5.0, 1.0, 1.0, 1.0, 1.0];
        let capacity = [3.0; 6];
        let run = |backlog: f64, high: f64| {
            let terms = [Term {
                backlog,
                ..term(KIND_CAPACITY)
            }];
            let input = ComposeInput {
                high,
                ..fixed(&base, &capacity, &terms)
            };
            compose(&input, 1, false).y
        };
        let none = f64::INFINITY;
        assert_eq!(run(0.0, none), vec![3.0, 3.0, 1.0, 1.0, 1.0, 1.0]);
        // Everything that waits is served in the end.
        assert_eq!(run(1.0, none), vec![3.0, 3.0, 3.0, 3.0, 1.0, 1.0]);
        // Half of what waits gives up at every step.
        assert_eq!(run(0.5, none), vec![3.0, 3.0, 2.5, 1.0, 1.0, 1.0]);
        assert!(run(1.0, 2.0).iter().all(|v| *v <= 2.0));
    }

    #[test]
    fn factors_scale_an_event_before_its_response_spreads() {
        // Two events of size 1; the second has three times the effect.
        let z = [
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0],
        ]
        .concat();
        let sized = Term {
            factor: Some(1),
            ..term(KIND_LINEAR)
        };
        assert_eq!(
            term_values(&Term { lag: 1, ..sized }, &z, 7),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0]
        );
        assert_eq!(
            term_values(&Term { lead: 1, ..sized }, &z, 7),
            vec![1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
        );
        let spread = Term {
            adstock: Some(0.5),
            ..sized
        };
        let v = term_values(&spread, &z, 7);
        assert!((v[5] - 0.5 * v[4]).abs() < 1e-12);
        assert!(v[5] > 2.0 * v[2]);
    }

    #[test]
    fn only_event_generators_take_shared_events() {
        let walk = SeriesSpec {
            gen_type: crate::batch::GEN_RANDOM_WALK,
            scalar_params: vec![0.0, 1.0, 0.0, 0.0, 0.0],
            array_params: vec![],
            randomizer: None,
        };
        let flag = SeriesSpec {
            gen_type: crate::batch::GEN_EVENT,
            scalar_params: vec![0.02, 0.15, 1.0, 24.0, 1.0, 1.0, 0.0],
            array_params: vec![],
            randomizer: None,
        };
        let active = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
        let specs = [walk, flag];
        let draw = |active, share| {
            draw_series(&specs, &[0, 1], &[3, 3], &[1, 2], Some((active, share)), 1)
        };
        let (values, statuses) = draw(&active, &[1.0, 1.0]).unwrap();
        assert!(matches!(statuses[0], DrawStatus::Error(_)));
        assert_eq!(statuses[1], DrawStatus::Ok);
        assert_eq!(values[3..], active[3..]);
        assert!(draw(&active[1..], &[1.0, 1.0]).is_err());
        assert!(draw(&active, &[1.0]).is_err());
    }

    #[test]
    fn events_keep_their_size_when_the_window_has_none() {
        let t_len = 200;
        let base: Vec<f64> = (0..t_len).map(|i| ((i as f64) * 0.3).sin()).collect();
        let mut event = vec![0.0; t_len];
        event[150..160].fill(1.0);
        let terms = [term(KIND_LINEAR)];
        let input = ComposeInput {
            driver_scale: &[SCALE_UNIT],
            ..fixed(&base, &event, &terms)
        };
        let out = compose(&input, 50, true);
        assert_eq!(out.calibration, CAL_UNIT);
        // share 0.5: one unit moves the target by one base standard deviation.
        let base_std = std(&base[..50]);
        assert!((out.effect[155] - base_std).abs() < 1e-12);
        assert_eq!(out.effect[100], 0.0);
    }

    #[test]
    fn draw_errors_are_per_request() {
        let specs = [
            SeriesSpec {
                gen_type: -42,
                scalar_params: vec![],
                array_params: vec![],
                randomizer: None,
            },
            SeriesSpec {
                gen_type: crate::batch::GEN_RANDOM_WALK,
                scalar_params: vec![0.0, 1.0, 0.0, 0.0, 0.0],
                array_params: vec![],
                randomizer: None,
            },
        ];
        let (values, statuses) = draw_series(&specs, &[0, 1], &[3, 4], &[1, 2], None, 1).unwrap();
        assert_eq!(values.len(), 7);
        assert!(matches!(statuses[0], DrawStatus::Error(_)));
        assert_eq!(statuses[1], DrawStatus::Ok);
    }

    #[test]
    fn overflowing_lengths_are_rejected() {
        let specs = [SeriesSpec {
            gen_type: crate::batch::GEN_RANDOM_WALK,
            scalar_params: vec![0.0, 1.0, 0.0, 0.0, 0.0],
            array_params: vec![],
            randomizer: None,
        }];
        assert!(draw_series(&specs, &[0, 0], &[usize::MAX, 2], &[1, 2], None, 1).is_err());
        assert!(draw_series(&specs, &[0], &[usize::MAX / 4], &[1], None, 1).is_err());
    }

    #[test]
    fn ar_filter_steady_state_keeps_constants() {
        let mut x = vec![2.0; 50];
        ar_filter_steady(&mut x, 0.5);
        assert!(x.iter().all(|v| (v - 4.0).abs() < 1e-12));
    }

    #[test]
    fn adstock_has_unit_gain() {
        let t = Term {
            adstock: Some(0.7),
            ..term(KIND_LINEAR)
        };
        let v = term_values(&t, &[1.0; 30], 30);
        assert!(v.iter().all(|x| (x - 1.0).abs() < 1e-12));
    }

    fn cause(parent: &[f64], edge: Option<Term>, event_share: f64) -> Cause<'_> {
        Cause {
            parent,
            edge,
            lag: 1,
            weight: 1.0,
            event_share,
        }
    }

    #[test]
    fn follow_takes_a_share_of_the_variance() {
        let parent: Vec<f64> = (0..400).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let own: Vec<f64> = (0..400)
            .map(|i| 5.0 + 2.0 * (f64::from(i) * 0.31).cos())
            .collect();
        let causes = [cause(&parent, Some(term(KIND_LINEAR)), 0.1)];
        let none = follow(&own, &causes, 0.0, false, 400);
        assert!(none.iter().zip(&own).all(|(a, b)| (a - b).abs() < 1e-12));
        let all = follow(&own, &causes, 1.0, false, 400);
        assert!((mean(&all) - mean(&own)).abs() < 1e-12);
        assert!((std(&all) - std(&own)).abs() < 1e-12);
        let mut z = parent.clone();
        standardize(&mut z, 400);
        let expected = |t: usize| mean(&own) + std(&own) * z[t];
        assert!((0..400).all(|t| (all[t] - expected(t)).abs() < 1e-12));
        // A constant cause has nothing to follow
        let flat = [cause(&[3.0; 400], Some(term(KIND_LINEAR)), 0.1)];
        assert_eq!(follow(&own, &flat, 0.8, false, 400), own);
        // Zeros stay in logs
        let sparse: Vec<f64> = own
            .iter()
            .map(|v| if *v > 5.0 { *v } else { 0.0 })
            .collect();
        let out = follow(&sparse, &causes, 0.8, true, 400);
        assert!(out
            .iter()
            .zip(&sparse)
            .all(|(a, b)| (*a == 0.0) == (*b == 0.0)));
    }

    #[test]
    fn linked_events_are_the_highest_steps_of_any_cause() {
        let ramp: Vec<f64> = (0..10).map(f64::from).collect();
        let flag = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let edge = || Some(term(KIND_LINEAR));
        let top = linked_events(&[cause(&ramp, edge(), 0.2)], 10, 10);
        assert_eq!(top, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        // The events of a flag as they are, behind a lag
        let both = linked_events(
            &[cause(&ramp, edge(), 0.2), cause(&flag, None, 0.2)],
            10,
            10,
        );
        assert_eq!(both, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        // A threshold that is exceeded for longer than the share
        let half = Term {
            param: Some(0.0),
            ..term(KIND_THRESHOLD)
        };
        let long = linked_events(&[cause(&ramp, Some(half), 0.1)], 10, 10);
        assert_eq!(long, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            linked_events(&[cause(&[2.0; 10], edge(), 0.2)], 10, 10),
            [0.0; 10]
        );
    }

    #[test]
    fn links_scale_on_the_known_steps_only() {
        let parent: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let own: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.31).cos()).collect();
        let mut changed = parent.clone();
        changed[150..].iter_mut().for_each(|v| *v = 9.0 - 40.0 * *v);
        let run = |x: &[f64], known: usize| {
            let causes = [cause(x, Some(term(KIND_LINEAR)), 0.1)];
            let path = follow(&own, &causes, 0.8, false, known);
            (path, linked_events(&causes, 200, known))
        };
        let ((a, on_a), (b, on_b)) = (run(&parent, 150), run(&changed, 150));
        assert_eq!((&a[..150], &on_a[..150]), (&b[..150], &on_b[..150]));
        assert_ne!(a[150..], b[150..]);
        assert_ne!(on_a[150..], on_b[150..]);
        assert_ne!(run(&changed, 200).0[..150], b[..150]);
    }

    #[test]
    fn lags_hold_the_first_value() {
        let z: Vec<f64> = (0..10).map(f64::from).collect();
        let t = Term {
            lag: 3,
            ..term(KIND_LINEAR)
        };
        let v = term_values(&t, &z, 10);
        assert_eq!(v, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn compose_is_prefix_invariant() {
        let t_len = 200;
        let base: Vec<f64> = (0..t_len).map(|i| ((i as f64) * 0.3).sin() + 2.0).collect();
        let drivers: Vec<f64> = (0..2 * t_len).map(|i| ((i as f64) * 0.17).cos()).collect();
        let terms = [
            Term {
                lag: 4,
                adstock: Some(0.5),
                ..term(KIND_SATURATING)
            },
            Term {
                kind: KIND_GATE,
                partner: Some(1),
                partner_lag: 2,
                param: Some(0.1),
                ..term(KIND_LINEAR)
            },
        ];
        let make = |base: &[f64], drivers: &[f64], composition| {
            compose(
                &ComposeInput {
                    base,
                    drivers,
                    n_drivers: 2,
                    terms: &terms,
                    persistence: 0.4,
                    target_ar: 0.3,
                    composition,
                    share: 0.6,
                    log_std: 0.2,
                    driver_scale: &[],
                    low: f64::NEG_INFINITY,
                    high: f64::INFINITY,
                    bounded: usize::MAX,
                    tail: 0,
                },
                50,
                true,
            )
        };
        for composition in [COMP_ADDITIVE, COMP_MULTIPLICATIVE] {
            let a = make(&base, &drivers, composition);
            let mut base2 = base.clone();
            let mut drivers2 = drivers.clone();
            for i in 120..t_len {
                base2[i] += 5.0;
                drivers2[i] -= 3.0;
                drivers2[t_len + i] += 3.0;
            }
            let b2 = make(&base2, &drivers2, composition);
            assert_eq!(a.y[..120], b2.y[..120]);
            assert_ne!(a.y[120..], b2.y[120..]);
        }
    }

    #[test]
    fn multiplier_outside_bound_falls_back_to_additive() {
        let t_len = 200;
        let burn_in = 50;
        let base: Vec<f64> = (0..t_len).map(|i| ((i as f64) * 0.3).sin() + 2.0).collect();
        let make = |level: f64| {
            let drivers: Vec<f64> = (0..t_len)
                .map(|i| {
                    if i < burn_in {
                        0.1 * ((i as f64) * 0.9).sin()
                    } else {
                        level
                    }
                })
                .collect();
            let terms = [term(KIND_LINEAR)];
            compose(
                &ComposeInput {
                    base: &base,
                    drivers: &drivers,
                    n_drivers: 1,
                    terms: &terms,
                    persistence: 0.0,
                    target_ar: 0.0,
                    composition: COMP_MULTIPLICATIVE,
                    share: 0.6,
                    log_std: 0.2,
                    driver_scale: &[],
                    low: f64::NEG_INFINITY,
                    high: f64::INFINITY,
                    bounded: usize::MAX,
                    tail: 0,
                },
                burn_in,
                true,
            )
        };
        // A small drift keeps |log multiplier| inside the bound: multiplicative, every value positive.
        let kept = make(-0.1);
        assert_eq!(kept.composition, COMP_MULTIPLICATIVE);
        assert!(kept.ok && kept.y[burn_in..].iter().all(|v| *v > 0.0));
        // A large drift drives the multiplier toward zero (finite, below MAX_ABS): previously kept, now additive.
        let collapsed = make(-10.0);
        assert_eq!(collapsed.composition, COMP_ADDITIVE);
        assert!(collapsed.ok);
    }

    #[test]
    fn var_filter_matches_manual_recursion() {
        let drive = vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5];
        let lags = vec![0.5, 0.0, 0.0, 0.25];
        let y = var_filter(&drive, 2, &lags, 1);
        assert_eq!(y, vec![1.0, 0.0, 0.5, 1.0, 0.75, 0.75]);
    }

    #[test]
    fn ar_columns_filters_each_column() {
        let mut x = vec![1.0, 2.0, 1.0, 2.0];
        ar_columns(&mut x, 2, 0.5, &[0.0, 0.0]);
        assert_eq!(x, vec![1.0, 2.0, 1.5, 3.0]);
    }
}
