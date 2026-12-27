//! Kernels behind `synforecast.groups`: pooled series draws, effect
//! composition, and the recursive filters of grouped tasks.
//!
//! Apart from terms with a lead, which read their driver ahead, every kernel is
//! causal: the output at time `t` reads inputs at or before `t`, plus
//! statistics of the first `burn_in` steps (the calibration window), which the
//! Python side discards, or of the steps before the forecast origin.

use crate::batch::{dispatch_with_events, map_items, GEN_KERNEL_SYNTH};
use crate::generators::covariates::SharedEvents;
use crate::generators::kernel_synth::kernel_synth_with_status;
use crate::group_params::{param_seed, randomize, Randomizer};
use crate::rng::{sub_seed, SfRng};
use crate::support::Support;

/// Streams of a target's seed besides its own draw: random rounding.
const ROUNDING_STREAM: u64 = 0x726F;

/// Emitted values must stay finite and below this magnitude.
pub const MAX_ABS: f64 = 1e8;
/// Where a linked series stops after the known steps, with room for a grid.
const LARGEST_LINKED: f64 = MAX_ABS / 2.0;
/// Standard deviations below this on the calibration window are degenerate.
pub const MIN_STD: f64 = 1e-8;
/// Values of a standardized signal this close are the same: a distributed lag
/// approaches a level that lasts, and rounding decides whether it gets there.
const TIE: f64 = 1e-9;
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

/// Zeros for series of the given lengths; an error if they do not fit.
fn zeros(lengths: &[usize]) -> Result<Vec<f64>, String> {
    let total = lengths
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .ok_or("total length overflows")?;
    let mut flat: Vec<f64> = Vec::new();
    flat.try_reserve_exact(total)
        .map_err(|e| format!("cannot allocate {total} values: {e}"))?;
    flat.resize(total, 0.0);
    Ok(flat)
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
    /// The values of the series: drawn ones move to the nearest, and invalid
    /// ones are errors. `None` leaves both unchecked.
    pub support: Option<Support>,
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
    if let (Some(support), Ok(Ok(_))) = (&spec.support, &result) {
        if !ok(out) {
            return DrawStatus::Error("series not finite or too large".to_string());
        }
        support.project(out);
    }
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
    let mut flat = zeros(lengths)?;
    let total = flat.len();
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
    let requests: Vec<_> = chunks_mut(&mut flat, lengths)
        .into_iter()
        .zip(spec_index)
        .zip(seeds)
        .zip(shared)
        .collect();
    let statuses = map_items(n_workers, requests, |(((out, &si), &seed), shared)| {
        draw_one(&specs[si as usize], out, seed, shared)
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

/// Sum of `f` over `x` in eight lanes, which compilers turn into vector
/// instructions; they must keep the order of a plain sum.
#[inline]
fn sum_of(x: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let mut lanes = [0.0; 8];
    let (blocks, rest) = x.as_chunks::<8>();
    let rest: f64 = rest.iter().map(|v| f(*v)).sum();
    for block in blocks {
        lanes.iter_mut().zip(block).for_each(|(l, v)| *l += f(*v));
    }
    lanes.iter().sum::<f64>() + rest
}

fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    sum_of(x, |v| v) / x.len() as f64
}

/// Mean and population standard deviation (two-pass, as numpy's `std`).
fn mean_std(x: &[f64]) -> (f64, f64) {
    if x.is_empty() {
        return (0.0, 0.0);
    }
    let m = mean(x);
    (
        m,
        (sum_of(x, |v| (v - m) * (v - m)) / x.len() as f64).sqrt(),
    )
}

fn std(x: &[f64]) -> f64 {
    mean_std(x).1
}

fn var(x: &[f64]) -> f64 {
    let s = std(x);
    s * s
}

fn ok(x: &[f64]) -> bool {
    within(x, MAX_ABS)
}

/// Whether every value is finite and below `limit` in magnitude.
fn within(x: &[f64], limit: f64) -> bool {
    x.iter().all(|v| v.is_finite() && v.abs() < limit)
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
    /// Std of the log size of an event's effect, and its seed: every event of
    /// the driver multiplies the term by a factor with mean 1. Only for edges.
    pub event_effect: Option<(f64, u64)>,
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

/// A log-normal factor with mean 1 for every event of `x`, which lasts as long
/// as `x` is not zero; 1 at rest.
fn event_factors(x: &[f64], std: f64, seed: u64) -> Vec<f64> {
    let mut rng = SfRng::new(seed);
    let (mut active, mut factor) = (false, 1.0);
    x.iter()
        .map(|v| {
            let now = *v != 0.0;
            if now && !active {
                factor = (std * rng.standard_normal() - 0.5 * std * std).exp();
            }
            active = now;
            if now {
                factor
            } else {
                1.0
            }
        })
        .collect()
}

/// Values of one term over the whole path. The drivers are row-major `(K, T)`:
/// `z` as terms read them and `raw` as they were drawn.
fn term_values(term: &Term, z: &[f64], raw: &[f64], t_len: usize) -> Vec<f64> {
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
    if let Some((std, seed)) = term.event_effect {
        let f = &event_factors(&raw[term.driver * t_len..][..t_len], std, seed);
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
    /// Every scale comes from this path.
    pub parent: &'a [f64],
    /// What the follower sees instead of it, on those scales.
    pub seen: Option<&'a [f64]>,
    /// Steps from the start in which what is `seen` rests at one value, which
    /// are no events.
    pub rests: usize,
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
    /// The cause through its edge: zero mean and unit variance over the first
    /// `known` steps, or all zeros if it is constant there. Then the same of
    /// `seen`, if there is one.
    fn signal(&self, edge: &Term, known: usize) -> (Vec<f64>, Option<Vec<f64>>) {
        let read = |x: &[f64], by: Option<(f64, f64)>| {
            let mut z = x.to_vec();
            rescale(&mut z, by);
            term_values(edge, &z, &z, z.len())
        };
        let by = scale_of(self.parent, known);
        let mut out = read(self.parent, by);
        let of_out = scale_of(&out, known);
        rescale(&mut out, of_out);
        let seen = self.seen.map(|x| {
            let mut out = read(x, by);
            rescale(&mut out, of_out);
            out
        });
        (out, seen)
    }

    /// Mark the steps of `active` in which the cause has an event, by its first
    /// `known` steps.
    fn mark_events(&self, active: &mut [f64], known: usize) {
        let Some(edge) = &self.edge else {
            for (t, a) in active.iter_mut().enumerate() {
                if lagged(self.seen.unwrap_or(self.parent), t, self.lag) != 0.0 {
                    *a = 1.0;
                }
            }
            return;
        };
        // Ties at the threshold below would leave some steps at 0, and drop some at 1
        if self.event_share <= 0.0 {
            return;
        }
        // The first step that reads the cause after its rest
        let start = match self.rests {
            0 => 0,
            rests => (rests + self.lag).min(active.len()),
        };
        if self.event_share >= 1.0 {
            active[start..].fill(1.0);
            return;
        }
        let (x, seen) = self.signal(edge, known);
        if x.iter().all(|v| *v == 0.0) {
            return;
        }
        let mut first = x[..known].to_vec();
        let top = first.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let rank = ((known - 1) as f64 * (1.0 - self.event_share)) as usize;
        let bar = *first.select_nth_unstable_by(rank, f64::total_cmp).1;
        // A highest value that lasts longer than the share is all events
        let bar = bar.min(top - 2.0 * TIE) + TIE;
        let x = seen.as_ref().unwrap_or(&x);
        // The rest counts as no more than what is just below an event, or it would
        // bring about events after it through the distributed lag
        let mut above = if self.rests > 0 {
            (x[0] - (bar - TIE)).max(0.0)
        } else {
            0.0
        };
        let decay = edge.adstock.unwrap_or(0.0);
        for (a, v) in active[start..].iter_mut().zip(&x[start..]) {
            above *= decay;
            if *v - above > bar {
                *a = 1.0;
            }
        }
    }
}

/// Set `active` to 1 while any of the `causes` has an event, else 0. How high a
/// step must be for that depends on the first `known` ones only.
pub fn linked_events(causes: &[Cause], active: &mut [f64], known: usize) {
    active.fill(0.0);
    causes.iter().for_each(|c| c.mark_events(active, known));
}

/// The causes of a follower, and the steps their scale comes from.
pub struct Link<'a> {
    pub causes: Vec<Cause<'a>>,
    pub known: usize,
}

/// [`linked_events`] of many followers in parallel, concatenated.
pub fn linked_events_batch(
    links: &[Link],
    lengths: &[usize],
    n_workers: usize,
) -> Result<Vec<f64>, String> {
    let mut flat = zeros(lengths)?;
    let chunks = chunks_mut(&mut flat, lengths);
    let links = chunks.into_iter().zip(links).collect();
    map_items(n_workers, links, |(active, link)| {
        linked_events(&link.causes, active, link.known);
    })
    .map(|()| flat)
}

/// `own` with a `share` of its variance taken from its causes. It keeps its
/// mean and, as far as the two are uncorrelated, its variance. A series that is
/// non-negative without an upper bound follows in logs and keeps its zeros.
/// Every scale comes from the first `known` steps, so that no step depends on
/// what follows them; without variation there, `own` stays as it is. Nor does a
/// later step make the path invalid, which would draw all of it again: it stops
/// at [`LARGEST_LINKED`].
pub fn follow(own: &[f64], link: &Link, share: f64, support: &Support) -> Vec<f64> {
    let (known, in_logs) = (link.known, support.in_logs());
    let mut signals = link.causes.iter().filter_map(|cause| {
        let (signal, seen) = cause.signal(cause.edge.as_ref()?, known);
        Some((cause.weight.sqrt(), signal, seen))
    });
    let Some((first, mut signal, mut seen)) = signals.next() else {
        return own.to_vec();
    };
    // The signal of a single cause is standardized as it is
    if link.causes.len() > 1 {
        let add = |sum: &mut [f64], gain: f64, x: &[f64]| {
            sum.iter_mut().zip(x).for_each(|(s, v)| *s += gain * v);
        };
        for x in std::iter::once(&mut signal).chain(&mut seen) {
            x.iter_mut().for_each(|s| *s *= first);
        }
        for (gain, other, changed) in signals {
            if changed.is_some() && seen.is_none() {
                seen = Some(signal.clone());
            }
            if let Some(seen) = seen.as_mut() {
                add(seen, gain, changed.as_ref().unwrap_or(&other));
            }
            add(&mut signal, gain, &other);
        }
        let by = scale_of(&signal, known);
        for x in std::iter::once(&mut signal).chain(&mut seen) {
            rescale(x, by);
        }
    }
    let (level, scale) = if in_logs {
        let positive = own[..known].iter().filter(|v| **v > 0.0);
        mean_std(&positive.map(|v| v.ln()).collect::<Vec<_>>())
    } else {
        mean_std(&own[..known])
    };
    let mut out = own.to_vec();
    if scale < MIN_STD || signal.iter().all(|v| *v == 0.0) {
        return out;
    }
    let signal = seen.unwrap_or(signal);
    let (kept, taken) = ((1.0 - share).sqrt(), share.sqrt() * scale);
    let blend = |x: f64, s: f64| level + kept * (x - level) + taken * s;
    for (x, &s) in out.iter_mut().zip(&signal) {
        if !in_logs {
            *x = blend(*x, s);
        } else if *x > 0.0 {
            *x = blend(x.ln(), s).exp();
        }
    }
    for x in &mut out[known..] {
        *x = x.clamp(-LARGEST_LINKED, LARGEST_LINKED);
    }
    support.project(&mut out);
    if let (true, Some(step)) = (in_logs, support.step) {
        // No positive value becomes a zero
        let kept = out.iter_mut().zip(own).filter(|(_, own)| **own > 0.0);
        kept.for_each(|(x, _)| *x = x.max(step));
    }
    out
}

/// One series that follows others: its own path, the share of its variance
/// that comes from them, and the values it can take.
pub struct Follower<'a> {
    pub own: &'a [f64],
    pub link: Link<'a>,
    pub share: f64,
    pub support: Support,
}

/// [`follow`] for many series in parallel; `None` for paths that are not valid.
pub fn follow_batch(
    followers: &[Follower],
    n_workers: usize,
) -> Result<Vec<Option<Vec<f64>>>, String> {
    map_items(n_workers, followers.iter().collect(), |f| {
        Some(follow(f.own, &f.link, f.share, &f.support)).filter(|x| ok(x))
    })
}

/// How a forecast of a series differs from it (see `synforecast.ForecastSpec`).
pub struct Issue {
    /// Std of the errors and of the offset are relative to the series' own.
    pub error: f64,
    pub phi: f64,
    pub growth: f64,
    pub gain: f64,
    pub offset: f64,
    pub seed: u64,
}

/// Unit-variance AR(1) from its stationary law.
fn unit_ar1(out: &mut [f64], phi: f64, rng: &mut SfRng) {
    let scale = (1.0 - phi * phi).sqrt();
    let mut last: Option<f64> = None;
    for v in out.iter_mut() {
        let shock = rng.standard_normal();
        *v = last.map_or(shock, |x| phi * x + scale * shock);
        last = Some(*v);
    }
}

/// The forecast of `truth[start..end]`, sized on the first `window` steps.
///
/// Before the `origin`, a step of the forecast, it is an archive of forecasts at
/// a fixed lead: stationary errors. After it, one forecast run: fresh errors
/// whose variance grows with the lead by the factor `1 + growth * lead / horizon`.
pub fn issue(
    truth: &[f64],
    window: usize,
    (start, end): (usize, usize),
    origin: Option<usize>,
    how: &Issue,
) -> Vec<f64> {
    let (m, mut s) = mean_std(&truth[..window]);
    if s < MIN_STD {
        s = 1.0;
    }
    let n = end - start;
    let mut rng = SfRng::new(how.seed);
    let mut errors = vec![0.0; n];
    unit_ar1(&mut errors, how.phi, &mut rng);
    if let Some(origin) = origin.filter(|o| *o < n) {
        let run = &mut errors[origin..];
        let horizon = run.len() as f64;
        unit_ar1(run, how.phi, &mut rng);
        for (lead, e) in run.iter_mut().enumerate() {
            *e *= (1.0 + how.growth * (lead + 1) as f64 / horizon).sqrt();
        }
    }
    let issued = truth[start..end].iter().zip(&errors);
    issued
        .map(|(x, e)| m + how.gain * (x - m) + s * (how.offset + how.error * e))
        .collect()
}

/// Mean and std over the first `known` steps; `None` if `x` is constant there.
fn scale_of(x: &[f64], known: usize) -> Option<(f64, f64)> {
    let (m, s) = mean_std(&x[..known]);
    if s < MIN_STD {
        None
    } else {
        Some((m, s))
    }
}

/// Relative to a mean, in units of a std, in place; zeros without them.
fn rescale(x: &mut [f64], by: Option<(f64, f64)>) {
    match by {
        Some((m, s)) => x.iter_mut().for_each(|v| *v = (*v - m) / s),
        None => x.fill(0.0),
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
    /// What the target sees of every driver row after the burn-in, if that is
    /// not the row itself: one that rested until a target that starts late did.
    /// The statistics are those of the row. Empty if there is none.
    pub seen: &'a [Option<&'a [f64]>],
    /// First step of a target that starts late, at which nothing waits for a
    /// capacity yet; 0 for any other.
    pub opening: usize,
    /// The values of the target: the composition is clipped to the bounds, a
    /// target bounded below rests there while closed, and what is observed is
    /// on the grid.
    pub support: Support,
    /// Seed of the target's draw, which rounding to the grid has a stream of.
    pub seed: u64,
    /// Steps from the start that the support holds for.
    pub bounded: usize,
    /// Trailing steps drawn for leads and discarded with the burn-in.
    pub tail: usize,
    /// The target must stay below this magnitude: [`MAX_ABS`], or more for a
    /// base that is itself larger after the forecast origin.
    pub limit: f64,
}

/// Outputs of one group's composition.
pub struct ComposeOutput {
    pub y: Vec<f64>,
    /// The target on the grid of its support, with expectation `y`; `None` if it
    /// has none.
    pub rounded: Option<Vec<f64>>,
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
/// what a capacity cuts off waits, and adds to the next step, as far as the
/// capacities before it leave room. While a switch closes the target, whatever
/// its place, nothing that waits is served or joins.
/// Returns the reference of every rule; with `known` they are given.
fn apply_rules(
    input: &ComposeInput,
    drivers: &[f64],
    y: &mut [f64],
    b: usize,
    calibrate: bool,
    known: Option<&[f64]>,
) -> Vec<f64> {
    let t_len = y.len();
    let row = |term: &Term| &drivers[term.driver * t_len..(term.driver + 1) * t_len];
    let is_switch = |t: &&Term| t.kind == KIND_SWITCH && t.coef < 1.0;
    let switches: Vec<&Term> = input.terms.iter().filter(is_switch).collect();
    let closed = |term: &Term, t: usize| shifted(row(term), t, term.lag, term.lead) > 0.0;
    let mut reference = vec![f64::NAN; input.terms.len()];
    // The lowest limit of the capacities so far, at every step
    let mut ceiling = Vec::new();
    for (i, (r, term)) in reference.iter_mut().zip(input.terms).enumerate() {
        match term.kind {
            KIND_SWITCH => {
                let rest = if let Some(known) = known {
                    known[i]
                } else if input.support.low.is_finite() {
                    input.support.low
                } else if !calibrate {
                    input.support.high.min(0.0)
                } else {
                    y[..b].iter().copied().fold(f64::INFINITY, f64::min)
                };
                for (t, v) in y.iter_mut().enumerate() {
                    if closed(term, t) {
                        *v = rest + term.coef * (*v - rest);
                    }
                }
                *r = rest;
            }
            KIND_CAPACITY => {
                let x = row(term);
                let mut units = term.coef;
                if let Some(known) = known {
                    units = known[i];
                    if units.is_nan() {
                        continue;
                    }
                } else if calibrate {
                    let (my, mx) = (mean(&y[..b]), mean(&x[..b]));
                    if my < MIN_STD || mx < MIN_STD {
                        continue;
                    }
                    units *= my / mx;
                }
                ceiling.resize(t_len, f64::INFINITY);
                let mut waiting = 0.0;
                for (t, (v, ceiling)) in y.iter_mut().zip(&mut ceiling).enumerate() {
                    if t == input.opening {
                        waiting = 0.0;
                    }
                    // Neither the cap nor what waits moves the target past its bounds
                    let (low, high) = if t < input.bounded {
                        (input.support.low, input.support.high)
                    } else {
                        (f64::NEG_INFINITY, f64::INFINITY)
                    };
                    let limit = (units * shifted(x, t, term.lag, term.lead)).max(low);
                    *ceiling = limit.min(*ceiling);
                    if term.backlog > 0.0 && !switches.iter().any(|s| closed(s, t)) {
                        let wanted = *v + waiting;
                        *v = wanted.min(*ceiling).min(high);
                        waiting = term.backlog * (wanted - *v);
                    } else {
                        *v = v.min(limit);
                        waiting *= term.backlog;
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
            let (m, mut s) = mean_std(&row[..b]);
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

    // Sums of the terms that are calibrated and of those that are not, and the
    // number of the former, for drivers as terms read them and as drawn.
    let sum_terms = |z: &[f64], raw: &[f64]| -> (Vec<f64>, Option<Vec<f64>>, usize) {
        let mut effect = vec![0.0; t_len];
        let mut unit_effect: Option<Vec<f64>> = None;
        let mut calibrated_terms = 0usize;
        for term in input.terms.iter().filter(|t| !t.is_rule()) {
            let v = term_values(term, z, raw, t_len);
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
        (effect, unit_effect, calibrated_terms)
    };
    let (mut effect, unit_effect, calibrated_terms) = sum_terms(&z, input.drivers);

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

    // The same for the drivers as they are seen.
    let resting = input.seen.iter().any(Option::is_some).then(|| {
        let (mut z, mut raw) = (z.clone(), input.drivers.to_vec());
        for (i, seen) in input.seen.iter().enumerate() {
            let Some(seen) = seen else { continue };
            let row = i * t_len..(i + 1) * t_len;
            raw[row.clone()].copy_from_slice(seen);
            // Neutral for a row that is not standardized
            let (m, s) = (cal_mean[i], cal_std[i]);
            z[row]
                .iter_mut()
                .zip(*seen)
                .for_each(|(z, v)| *z = (v - m) / s);
        }
        let (mut effect, unit_effect, _) = sum_terms(&z, &raw);
        effect.iter_mut().for_each(|v| *v -= center);
        (effect, unit_effect, raw)
    });

    // Returns (target, applied effect, scale, calibration) for one composition of
    // the summed terms.
    let compose_with = |composition: i32,
                        effect: &[f64],
                        unit_effect: &Option<Vec<f64>>|
     -> (Vec<f64>, Vec<f64>, f64, i32) {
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
        if let Some(u) = unit_effect {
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
            if *v < input.support.low && *v > -input.limit {
                *v = input.support.low;
            } else if *v > input.support.high && *v < input.limit {
                *v = input.support.high;
            }
        }
        (y, applied, scale, calibration)
    };

    // The calibration window as it was drawn, and from there on what follows a
    // history in which the drivers were as they are seen.
    let compose_all = |composition: i32| {
        let (mut y, mut applied, scale, calibration) =
            compose_with(composition, &effect, &unit_effect);
        let late = resting.as_ref().map(|(effect, unit_effect, _)| {
            let (late, seen, _, _) = compose_with(composition, effect, unit_effect);
            applied[b..].copy_from_slice(&seen[b..]);
            y[b..].copy_from_slice(&late[b..]);
            late
        });
        (y, applied, scale, calibration, late)
    };

    let mut composition = input.composition;
    let (mut y, mut applied, mut scale, mut calibration, mut late) = compose_all(composition);
    let valid = |y: &[f64]| within(&y[b..end], input.limit);
    let mut good =
        valid(&y) && (composition != COMP_MULTIPLICATIVE || multiplier_ok(&applied[b..end]));
    if !good && composition == COMP_MULTIPLICATIVE {
        composition = COMP_ADDITIVE;
        (y, applied, scale, calibration, late) = compose_all(composition);
        good = valid(&y);
    }
    let rule_reference = apply_rules(input, input.drivers, &mut y, eb, calibrate, None);
    if let (Some(late), Some((_, _, raw))) = (late.as_mut(), resting.as_ref()) {
        apply_rules(input, raw, late, eb, calibrate, Some(&rule_reference));
        y[b..].copy_from_slice(&late[b..]);
    }
    good = good && valid(&y);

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
    let rounded = input.support.step.filter(|_| good).map(|_| {
        let mut rounded = y.clone();
        let mut rng = SfRng::new(sub_seed(input.seed, ROUNDING_STREAM));
        let bounded = input.bounded.min(t_len);
        input
            .support
            .round_randomly(&mut rounded[..bounded], &mut rng);
        rounded
    });
    ComposeOutput {
        y,
        rounded,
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
    map_items(n_workers, inputs.iter().collect(), |input| {
        compose(input, burn_in, calibrate)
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
    use crate::support::REAL;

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
            event_effect: None,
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
            seen: &[],
            opening: 0,
            support: REAL,
            seed: 0,
            bounded: usize::MAX,
            tail: 0,
            limit: MAX_ABS,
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
                support: Support {
                    low: 0.0,
                    high: 1.5,
                    step: None,
                },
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
    fn a_relative_driver_counts_in_fifths_of_its_window_mean() {
        // Mean 10 on the window; 12 is one unit above it
        let drivers = [10.0, 10.0, 10.0, 10.0, 12.0, 8.0];
        let base = [0.0; 6];
        let terms = [term(KIND_LINEAR)];
        let input = ComposeInput {
            driver_scale: &[SCALE_RELATIVE],
            ..fixed(&base, &drivers, &terms)
        };
        let out = compose(&input, 4, true);
        assert_eq!(out.cal_std, vec![RELATIVE_UNIT * 10.0]);
        let window = out.effect[0];
        let (up, down) = (out.effect[4] - window, out.effect[5] - window);
        assert!(up > 0.0 && (up + down).abs() < 1e-12);
        let raw = compose(
            &ComposeInput {
                drivers: &[0.0, 0.0, 0.0, 0.0, 1.0, -1.0],
                driver_scale: &[SCALE_UNIT],
                ..input
            },
            4,
            true,
        );
        assert!((raw.effect[4] - raw.effect[0] - up).abs() < 1e-12);
    }

    #[test]
    fn a_late_target_never_sees_its_drivers_move_before_the_opening() {
        let (t_len, b, opening) = (60, 20, 23);
        let base: Vec<f64> = (0..t_len).map(|t| 5.0 + (t as f64).sin()).collect();
        let slow = Term {
            lag: 7,
            adstock: Some(0.9),
            ..term(KIND_LINEAR)
        };
        let waits = Term {
            driver: 1,
            coef: 0.9,
            backlog: 1.0,
            ..term(KIND_CAPACITY)
        };
        let terms = [slow, waits];
        let run = |event: f64, late: bool| {
            let mut drivers = vec![0.0; t_len];
            drivers[opening..opening + 2].fill(1.0);
            let seen = drivers.clone();
            let seen = [late.then_some(&seen[..]), None];
            drivers[b - 12..b].fill(event);
            drivers.extend(vec![1.0; t_len]);
            let input = ComposeInput {
                persistence: 0.5,
                target_ar: 0.5,
                driver_scale: &[SCALE_UNIT, SCALE_WINDOW],
                seen: &seen,
                opening,
                ..fixed(&base, &drivers, &terms)
            };
            compose(&input, b, true)
        };
        let (never, before) = (run(0.0, true), run(1.0, true));
        assert_eq!(never.effect[b..], before.effect[b..]);
        assert!(before.effect[b..opening + 7].iter().all(|v| *v == 0.0));
        assert!(before.effect[opening + 7] > 0.0);
        // The window itself keeps its events, for the statistics
        assert_ne!(never.effect[..b], before.effect[..b]);
        // As it was drawn, the event is still felt
        assert!(run(1.0, false).effect[opening] > 0.0);
        // A capacity is sized on the window; what waits there does not come along
        let units = |out: &ComposeOutput| out.rule_reference[1];
        assert!(before.y[b..].iter().all(|v| *v <= units(&before) + 1e-12));
    }

    /// The feedback of the target carries its own past on, not that of an effect
    /// from before the opening.
    #[test]
    fn a_late_target_feeds_back_no_effect_from_before_the_opening() {
        let (t_len, b, opening) = (60, 20, 23);
        let base: Vec<f64> = (0..t_len).map(|t| 5.0 + (t as f64).sin()).collect();
        let terms = [term(KIND_LINEAR)];
        let run = |event: f64, late: bool| {
            let mut drivers = vec![0.0; t_len];
            drivers[opening + 5..opening + 7].fill(1.0);
            let seen = drivers.clone();
            let seen = [late.then_some(&seen[..])];
            drivers[b - 6..opening].fill(event);
            let input = ComposeInput {
                target_ar: 0.8,
                driver_scale: &[SCALE_UNIT],
                seen: &seen,
                opening,
                ..fixed(&base, &drivers, &terms)
            };
            compose(&input, b, true).y
        };
        assert_eq!(run(0.0, true)[b..], run(1.0, true)[b..]);
        // As it was drawn, the promotion is still felt
        assert!(run(1.0, false)[opening + 1] > run(0.0, false)[opening + 1] + 0.1);
    }

    #[test]
    fn nothing_waits_when_a_late_target_opens() {
        let (t_len, b, opening) = (40, 10, 20);
        let base = vec![10.0; t_len];
        // Too little for the demand until the opening, and plenty from there on
        let mut drivers = vec![4.0; t_len];
        drivers[opening..].fill(100.0);
        let terms = [Term {
            backlog: 1.0,
            ..term(KIND_CAPACITY)
        }];
        let run = |opening: usize, calibrate: bool| {
            let input = ComposeInput {
                opening,
                ..fixed(&base, &drivers, &terms)
            };
            compose(&input, b, calibrate)
        };
        assert!(run(0, false).y[opening] > 10.0);
        let late = run(opening, false);
        assert_eq!(late.y[..opening], run(0, false).y[..opening]);
        assert!(late.y[opening..].iter().all(|v| *v == 10.0));
        // The size of the capacity still comes from the calibration window
        let (late, always) = (run(opening, true), run(0, true));
        assert_eq!(late.rule_reference, always.rule_reference);
    }

    #[test]
    fn a_follower_sees_its_cause_on_the_scale_of_its_whole_path() {
        let parent: Vec<f64> = (0..80).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let own: Vec<f64> = (0..80).map(|i| (f64::from(i) * 1.3).cos()).collect();
        let edge = Term {
            lag: 2,
            adstock: Some(0.8),
            ..term(KIND_LINEAR)
        };
        let mut rested = parent.clone();
        rested[..40].fill(0.0);
        let run = |parent: &[f64], seen: Option<&[f64]>| {
            let link = Link {
                causes: vec![Cause {
                    parent,
                    seen,
                    rests: 0,
                    edge: Some(edge),
                    lag: 0,
                    weight: 1.0,
                    event_share: 0.2,
                }],
                known: 60,
            };
            let mut active = vec![0.0; own.len()];
            linked_events(&link.causes, &mut active, link.known);
            (follow(&own, &link, 0.5, &REAL), active)
        };
        let plain = run(&parent, None);
        assert_eq!(run(&parent, Some(&parent)), plain);
        let late = run(&parent, Some(&rested));
        // At rest the own path is all there is
        let steps = 1..40;
        let gain = 0.5_f64.sqrt();
        for t in steps {
            let moved = (late.0[t] - late.0[0]) - gain * (own[t] - own[0]);
            assert!(moved.abs() < 1e-12);
        }
        assert!(late.1[..40].iter().all(|a| *a == 0.0));
        // The effect of what came before the rest ends wears off
        assert!((late.0[42] - plain.0[42]).abs() > 1e-3);
        assert!((late.0[79] - plain.0[79]).abs() < 1e-3);
    }

    #[test]
    fn leads_and_differences_read_the_right_steps() {
        let z: Vec<f64> = (0..6).map(|i| f64::from(i * i)).collect();
        let lead = Term {
            lead: 2,
            ..term(KIND_LINEAR)
        };
        assert_eq!(
            term_values(&lead, &z, &z, 6),
            vec![4.0, 9.0, 16.0, 25.0, 25.0, 25.0]
        );
        let diff = term_values(&term(KIND_DIFFERENCE), &z, &z, 6);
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
        let v = term_values(&t, &z, &z, 400);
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
        let run = |backlog: f64| {
            let terms = [Term {
                backlog,
                ..term(KIND_CAPACITY)
            }];
            compose(&fixed(&base, &capacity, &terms), 1, false).y
        };
        assert_eq!(run(0.0), vec![3.0, 3.0, 1.0, 1.0, 1.0, 1.0]);
        // Everything that waits is served in the end.
        assert_eq!(run(1.0), vec![3.0, 3.0, 3.0, 3.0, 1.0, 1.0]);
        // Half of what waits gives up at every step.
        assert_eq!(run(0.5), vec![3.0, 3.0, 2.5, 1.0, 1.0, 1.0]);
        // Nor does what waits take the target past its upper bound.
        let terms = [Term {
            backlog: 1.0,
            ..term(KIND_CAPACITY)
        }];
        let input = ComposeInput {
            support: Support { high: 2.0, ..REAL },
            ..fixed(&[2.0, 2.0, 0.0, 0.0], &[1.0, 3.0, 3.0, 3.0], &terms)
        };
        assert_eq!(compose(&input, 1, false).y, vec![1.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn queued_demand_stays_below_every_capacity() {
        let drivers = [3.0, 1.0, 1.0, 4.0, 2.0, 2.0, 2.0, 2.0];
        let run = |backlogs: [f64; 2]| {
            let terms = [0, 1].map(|driver| Term {
                driver,
                backlog: backlogs[driver],
                ..term(KIND_CAPACITY)
            });
            compose(&fixed(&[5.0, 1.0, 1.0, 1.0], &drivers, &terms), 1, false).y
        };
        // What the second one holds is served once the first leaves room
        assert_eq!(run([0.0, 1.0]), vec![2.0, 1.0, 1.0, 2.0]);
        assert_eq!(run([1.0, 1.0]), vec![2.0, 1.0, 1.0, 2.0]);
        assert_eq!(run([0.0, 0.0]), vec![2.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn queued_demand_is_not_served_while_closed() {
        let base = [5.0, 1.0, 1.0, 1.0, 1.0];
        let drivers = [3.0, 3.0, 3.0, 3.0, 3.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let capacity = Term {
            backlog: 1.0,
            ..term(KIND_CAPACITY)
        };
        let closure = Term {
            driver: 1,
            coef: 0.0,
            ..term(KIND_SWITCH)
        };
        for terms in [[capacity, closure], [closure, capacity]] {
            let y = compose(&fixed(&base, &drivers, &terms), 1, false).y;
            // The two that wait at first are sold on reopening
            assert_eq!(y, vec![3.0, 0.0, 0.0, 3.0, 1.0]);
        }
    }

    #[test]
    fn what_waits_gives_up_while_closed_too() {
        // Closed to a quarter at steps 2 and 3, one step behind the flag
        let base = [11.0, 1.0, 1.0, 1.0, 1.0];
        let drivers = [3.0, 3.0, 3.0, 3.0, 3.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let terms = [
            Term {
                backlog: 0.5,
                ..term(KIND_CAPACITY)
            },
            Term {
                driver: 1,
                coef: 0.25,
                lag: 1,
                ..term(KIND_SWITCH)
            },
        ];
        let y = compose(&fixed(&base, &drivers, &terms), 1, false).y;
        // Four wait, then one, a half and a quarter, which is sold on reopening
        assert_eq!(y, vec![3.0, 3.0, 0.25, 0.25, 1.25]);
    }

    #[test]
    fn a_target_can_have_a_limit_of_its_own() {
        let base = [1.0, 2.0, 1.0, 1e10];
        let input = fixed(&base, &[], &[]);
        assert!(!compose(&input, 1, false).ok);
        let limit = 1e12;
        let out = compose(&ComposeInput { limit, ..input }, 1, false);
        assert!(out.ok && out.y == base);
    }

    #[test]
    fn a_capacity_keeps_the_lower_bound() {
        let terms = [Term {
            backlog: 1.0,
            ..term(KIND_CAPACITY)
        }];
        let input = ComposeInput {
            support: Support { low: 2.0, ..REAL },
            ..fixed(&[4.0; 3], &[1.0; 3], &terms)
        };
        assert_eq!(compose(&input, 1, false).y, vec![2.0; 3]);
    }

    #[test]
    fn targets_are_rounded_with_a_stream_of_their_own_seed() {
        let base = [0.4; 400];
        let run = |seed: u64, bounded: usize| {
            let input = ComposeInput {
                support: Support {
                    low: 0.0,
                    high: f64::INFINITY,
                    step: Some(1.0),
                },
                seed,
                bounded,
                ..fixed(&base, &[], &[])
            };
            compose(&input, 10, false).rounded.unwrap()
        };
        let y = run(1, 300);
        assert!(y[..300].iter().all(|v| *v == 0.0 || *v == 1.0));
        assert!((mean(&y[..300]) - 0.4).abs() < 0.1);
        assert_eq!(y[300..], base[300..]);
        assert_eq!(run(1, 300), y);
        assert_ne!(run(2, 300), y);
        assert!(compose(&fixed(&base, &[], &[]), 10, false)
            .rounded
            .is_none());
    }

    #[test]
    fn events_differ_in_size_before_their_response_spreads() {
        let z = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let f = event_factors(&z, 0.5, 3);
        assert_eq!((f[0], f[3], f[5]), (1.0, 1.0, 1.0));
        assert!(f[1] == f[2] && f[1] != f[4] && f[1] != 1.0);
        let sized = Term {
            event_effect: Some((0.5, 3)),
            ..term(KIND_LINEAR)
        };
        let late = term_values(&Term { lag: 1, ..sized }, &z, &z, 7);
        assert_eq!(late, vec![0.0, 0.0, f[1], f[1], 0.0, f[4], 0.0]);
        let early = term_values(&Term { lead: 1, ..sized }, &z, &z, 7);
        assert_eq!(early, vec![f[1], f[1], 0.0, f[4], 0.0, 0.0, 0.0]);
        let spread = Term {
            adstock: Some(0.5),
            ..sized
        };
        let v = term_values(&spread, &z, &z, 7);
        assert!((v[5] - 0.5 * v[4]).abs() < 1e-12);
        let many: Vec<f64> = (0..20_000).map(|i| f64::from(i % 2)).collect();
        let sizes = event_factors(&many, 0.5, 1);
        let on: Vec<f64> = sizes.into_iter().skip(1).step_by(2).collect();
        assert!((mean(&on) - 1.0).abs() < 0.02);
    }

    #[test]
    fn forecasts_start_afresh_at_the_origin() {
        let truth: Vec<f64> = (0..300).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let how = |growth: f64, seed: u64| Issue {
            error: 0.5,
            phi: 0.8,
            growth,
            gain: 1.0,
            offset: 0.0,
            seed,
        };
        let run = |origin, how: Issue| issue(&truth, 100, (100, 300), origin, &how);
        let archive = run(None, how(0.0, 1));
        let served = run(Some(150), how(8.0, 1));
        assert_eq!(archive[..150], served[..150]);
        assert!(archive[150..]
            .iter()
            .zip(&served[150..])
            .all(|(a, b)| a != b));
        let flat = run(Some(150), how(0.0, 1));
        let error = |x: &[f64]| x[199] - truth[299];
        // At the end of the horizon the variance is 1 + growth times as large
        assert!((error(&served) - 3.0 * error(&flat)).abs() < 1e-12);
        let exact = Issue {
            error: 0.0,
            offset: 1.0,
            gain: 2.0,
            ..how(0.0, 1)
        };
        let (m, s) = (mean(&truth[..100]), std(&truth[..100]));
        let shifted = run(None, exact);
        assert!((shifted[7] - (m + 2.0 * (truth[107] - m) + s)).abs() < 1e-12);
    }

    #[test]
    fn only_event_generators_take_shared_events() {
        let walk = SeriesSpec {
            gen_type: crate::batch::GEN_RANDOM_WALK,
            scalar_params: vec![0.0, 1.0, 0.0, 0.0, 0.0],
            array_params: vec![],
            randomizer: None,
            support: None,
        };
        let flag = SeriesSpec {
            gen_type: crate::batch::GEN_EVENT,
            scalar_params: vec![0.02, 0.15, 1.0, 24.0, 1.0, 1.0, 0.0],
            array_params: vec![],
            randomizer: None,
            support: None,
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
                support: None,
            },
            SeriesSpec {
                gen_type: crate::batch::GEN_RANDOM_WALK,
                scalar_params: vec![0.0, 1.0, 0.0, 0.0, 0.0],
                array_params: vec![],
                randomizer: None,
                support: None,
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
            support: None,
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
        let v = term_values(&t, &[1.0; 30], &[], 30);
        assert!(v.iter().all(|x| (x - 1.0).abs() < 1e-12));
    }

    fn events(causes: Vec<Cause>, known: usize) -> Vec<f64> {
        let mut active = vec![0.0; causes[0].parent.len()];
        linked_events(&causes, &mut active, known);
        active
    }

    fn cause(parent: &[f64], edge: Option<Term>, event_share: f64) -> Cause<'_> {
        Cause {
            parent,
            seen: None,
            rests: 0,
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
        let run = |own: &[f64], parent: &[f64], share: f64, support: &Support| {
            let causes = vec![cause(parent, Some(term(KIND_LINEAR)), 0.1)];
            follow(own, &Link { causes, known: 400 }, share, support)
        };
        let none = run(&own, &parent, 0.0, &REAL);
        assert!(none.iter().zip(&own).all(|(a, b)| (a - b).abs() < 1e-12));
        let all = run(&own, &parent, 1.0, &REAL);
        assert!((mean(&all) - mean(&own)).abs() < 1e-12);
        assert!((std(&all) - std(&own)).abs() < 1e-12);
        let mut z = parent.clone();
        let by = scale_of(&z, 400);
        rescale(&mut z, by);
        let expected = |t: usize| mean(&own) + std(&own) * z[t];
        assert!((0..400).all(|t| (all[t] - expected(t)).abs() < 1e-12));
        // A constant cause has nothing to follow
        assert_eq!(run(&own, &[3.0; 400], 0.8, &REAL), own);
        // Zeros stay in logs, and nothing else becomes one
        let whole = Support {
            low: 0.0,
            high: f64::INFINITY,
            step: Some(1.0),
        };
        let sparse: Vec<f64> = own
            .iter()
            .map(|v| if *v > 5.0 { *v } else { 0.0 })
            .collect();
        let out = run(&sparse, &parent, 0.8, &whole);
        assert!(out
            .iter()
            .zip(&sparse)
            .all(|(a, b)| (*a == 0.0) == (*b == 0.0)));
    }

    #[test]
    fn statistics_match_a_plain_sum() {
        for n in [0, 1, 7, 8, 9, 1153] {
            let x: Vec<f64> = (0..n).map(|i| 3.0 + (f64::from(i) * 0.7).sin()).collect();
            let len = f64::from(n.max(1));
            let m = x.iter().sum::<f64>() / len;
            let v = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / len;
            let (a, b) = mean_std(&x);
            assert!((a - m).abs() < 1e-12 && (b - v.sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn a_level_that_a_distributed_lag_approaches_is_one_value() {
        let parent: Vec<f64> = (0..400).map(|t| f64::from(u8::from(t >= 100))).collect();
        let edge = Term {
            adstock: Some(0.5),
            ..term(KIND_LINEAR)
        };
        let active = events(vec![cause(&parent, Some(edge), 0.1)], 400);
        // 0.5^30 is the distance to the level after 30 steps
        assert!(active[135..].iter().all(|a| *a == 1.0));
        assert!(active[..120].iter().all(|a| *a == 0.0));
    }

    #[test]
    fn a_later_spike_does_not_invalidate_a_linked_series() {
        let own: Vec<f64> = (0..100).map(|i| 1.0 + f64::from(i % 3)).collect();
        let parent: Vec<f64> = (0..100).map(|i| f64::from(i % 5)).collect();
        let mut spike = parent.clone();
        spike[90] = 1e7;
        let whole = Support {
            low: 0.0,
            high: f64::INFINITY,
            step: Some(1.0),
        };
        for support in [REAL, Support { low: 0.0, ..REAL }, whole] {
            let run = |parent: &[f64], known: usize| {
                let follower = Follower {
                    own: &own,
                    link: Link {
                        causes: vec![cause(parent, Some(term(KIND_LINEAR)), 0.1)],
                        known,
                    },
                    share: 0.9,
                    support,
                };
                follow_batch(&[follower], 1).unwrap().remove(0)
            };
            let (before, after) = (run(&parent, 80).unwrap(), run(&spike, 80).unwrap());
            assert_eq!(before[..80], after[..80]);
            assert!(after[90] > 1e6 && after[90] <= LARGEST_LINKED);
        }
    }

    #[test]
    fn the_weight_of_a_single_cause_does_not_matter() {
        let parent: Vec<f64> = (0..50).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let own: Vec<f64> = (0..50).map(|i| (f64::from(i) * 0.3).cos()).collect();
        let run = |weight: f64| {
            let one = cause(&parent, Some(term(KIND_LINEAR)), 0.1);
            let causes = vec![Cause { weight, ..one }];
            follow(&own, &Link { causes, known: 50 }, 0.5, &REAL)
        };
        assert_eq!(run(1.0), run(0.2));
    }

    /// What rests until step 40 has no events there, however far its rest is above
    /// the threshold, nor through a lag after it; later events stay.
    #[test]
    fn a_cause_at_rest_has_no_events() {
        let mut parent: Vec<f64> = (0..60).map(|t| [0.0, 3.0, 5.0, 8.0][t % 4]).collect();
        parent[40..].fill(8.0);
        parent[50] = 0.0;
        let mut seen = parent.clone();
        seen[..40].fill(0.0);
        let run = |adstock, event_share, rests| {
            let edge = Term {
                coef: -1.0,
                lag: 4,
                adstock,
                ..term(KIND_LINEAR)
            };
            let cause = Cause {
                seen: Some(&seen),
                rests,
                lag: 4,
                ..cause(&parent, Some(edge), event_share)
            };
            let mut active = vec![0.0; 60];
            linked_events(&[cause], &mut active, 60);
            (0..60).filter(|&t| active[t] != 0.0).collect::<Vec<_>>()
        };
        assert_eq!(run(None, 0.2, 0), [(0..44).collect(), vec![54]].concat());
        assert_eq!(run(None, 0.2, 40), [54]);
        assert!(run(Some(0.9), 0.2, 0).contains(&46));
        assert!(run(Some(0.9), 0.2, 40).iter().all(|&t| t >= 54));
        assert_eq!(run(None, 1.0, 40), (44..60).collect::<Vec<_>>());
    }

    /// Prices of 90 are discounts from 100, but not the mean of both, at which a
    /// late price rests, once the regular price has risen to 120.
    #[test]
    fn a_price_at_rest_is_no_discount() {
        let mut parent: Vec<f64> = (0..80)
            .map(|t| [90.0, 100.0, 100.0, 100.0][t % 4])
            .collect();
        parent[40..].fill(120.0);
        let mut seen = parent.clone();
        seen[..48].fill(97.5);
        let run = |rests| {
            let edge = Term {
                coef: -1.0,
                lag: 4,
                ..term(KIND_LINEAR)
            };
            let cause = Cause {
                seen: Some(&seen),
                rests,
                lag: 4,
                ..cause(&parent, Some(edge), 0.2)
            };
            let mut active = vec![0.0; 80];
            linked_events(&[cause], &mut active, 80);
            (0..80).filter(|&t| active[t] != 0.0).collect::<Vec<_>>()
        };
        assert_eq!(run(0), (0..52).collect::<Vec<_>>());
        assert!(run(48).is_empty());
    }

    #[test]
    fn linked_events_are_the_highest_steps_of_any_cause() {
        let ramp: Vec<f64> = (0..10).map(f64::from).collect();
        let flag = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let edge = || Some(term(KIND_LINEAR));
        let top = events(vec![cause(&ramp, edge(), 0.2)], 10);
        assert_eq!(top, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        // The events of a flag as they are, behind a lag
        let both = events(vec![cause(&ramp, edge(), 0.2), cause(&flag, None, 0.2)], 10);
        assert_eq!(both, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        // A threshold that is exceeded for longer than the share
        let half = Term {
            param: Some(0.0),
            ..term(KIND_THRESHOLD)
        };
        let long = events(vec![cause(&ramp, Some(half), 0.1)], 10);
        assert_eq!(long, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(events(vec![cause(&[2.0; 10], edge(), 0.2)], 10), [0.0; 10]);
    }

    #[test]
    fn linked_events_can_be_none_or_all_steps() {
        let edge = || Some(term(KIND_LINEAR));
        let flag = [0.0, 1.0, 0.0, 0.0];
        for parent in [[0.0, 0.0, 1.0, 1.0], [2.0; 4]] {
            for known in [3, 4] {
                let run = |share| events(vec![cause(&parent, edge(), share)], known);
                assert_eq!(run(0.0), [0.0; 4]);
                assert_eq!(run(1.0), [1.0; 4]);
            }
            // The events of other causes stay
            let causes = vec![cause(&flag, None, 0.0), cause(&parent, edge(), 0.0)];
            assert_eq!(events(causes, 4), [0.0, 0.0, 1.0, 0.0]);
        }
        // Events are taken as they are, whatever the share
        assert_eq!(
            events(vec![cause(&flag, None, 1.0)], 4),
            [0.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn links_scale_on_the_known_steps_only() {
        let parent: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let own: Vec<f64> = (0..200)
            .map(|i| 3.0 + (f64::from(i) * 0.31).cos())
            .collect();
        let change = |x: &[f64]| {
            let mut x = x.to_vec();
            x[150..].iter_mut().for_each(|v| *v = 9.0 + 40.0 * v.abs());
            x
        };
        for support in [REAL, Support { low: 0.0, ..REAL }] {
            let run = |own: &[f64], parent: &[f64], known: usize| {
                let causes = vec![cause(parent, Some(term(KIND_LINEAR)), 0.1)];
                follow(own, &Link { causes, known }, 0.8, &support)
            };
            let before = run(&own, &parent, 150);
            for (own, parent) in [(&own, &change(&parent)), (&change(&own), &parent)] {
                let after = run(own, parent, 150);
                assert_eq!(after[..150], before[..150]);
                assert_ne!(after[150..], before[150..]);
                assert_ne!(run(own, parent, 200)[..150], before[..150]);
            }
        }
        let on = |parent: &[f64]| {
            let causes = vec![cause(parent, Some(term(KIND_LINEAR)), 0.1)];
            events(causes, 150)
        };
        let (a, b) = (on(&parent), on(&change(&parent)));
        assert_eq!(a[..150], b[..150]);
        assert_ne!(a[150..], b[150..]);
    }

    #[test]
    fn lags_hold_the_first_value() {
        let z: Vec<f64> = (0..10).map(f64::from).collect();
        let t = Term {
            lag: 3,
            ..term(KIND_LINEAR)
        };
        let v = term_values(&t, &z, &z, 10);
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
                    seen: &[],
                    opening: 0,
                    support: REAL,
                    seed: 0,
                    bounded: usize::MAX,
                    tail: 0,
                    limit: MAX_ABS,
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
                    seen: &[],
                    opening: 0,
                    support: REAL,
                    seed: 0,
                    bounded: usize::MAX,
                    tail: 0,
                    limit: MAX_ABS,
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
