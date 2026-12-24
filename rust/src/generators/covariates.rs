//! Covariate-shaped series: events, step levels, prices and schedules.
//!
//! Every kernel samples its own configuration (rates, durations, levels) from
//! the given ranges once per series, so one generator covers a family of
//! covariates.

use crate::rng::SfRng;

/// Uniform draw in `[lo, hi]`; `lo` when the range is a point.
fn uniform(rng: &mut SfRng, lo: f64, hi: f64) -> f64 {
    let u = rng.uniform01();
    lo + (hi - lo) * u
}

/// Log-uniform draw in `[lo, hi]`, both positive.
fn log_uniform(rng: &mut SfRng, lo: f64, hi: f64) -> f64 {
    uniform(rng, lo.ln(), hi.ln()).exp()
}

/// Uniform integer in `[lo, hi]`, both ends inclusive.
fn integer(rng: &mut SfRng, lo: usize, hi: usize) -> usize {
    lo + rng.below((hi - lo + 1) as u64) as usize
}

/// Geometric run length of at least one step with the given mean.
fn run_length(rng: &mut SfRng, mean: f64) -> usize {
    if mean <= 1.0 {
        return 1;
    }
    let u = 1.0 - rng.uniform01();
    let steps = (u.ln() / (-1.0 / mean).ln_1p()).ceil();
    // The outer max keeps callers advancing even on a NaN mean.
    (steps.clamp(1.0, 1e12) as usize).max(1)
}

/// Reject a range that is not finite, ordered and within `[min, max]`.
fn check_range(name: &str, (lo, hi): (f64, f64), min: f64, max: f64) -> Result<(), String> {
    if lo.is_finite() && hi.is_finite() && min <= lo && lo <= hi && hi <= max {
        Ok(())
    } else {
        Err(format!(
            "{name} must be a finite range within [{min:?}, {max:?}], got ({lo:?}, {hi:?})"
        ))
    }
}

/// Largest value below 1, for shares and rates in `[0, 1)`.
const BELOW_ONE: f64 = 1.0 - f64::EPSILON / 2.0;
/// Largest count or period a parameter may hold.
const MAX_COUNT: f64 = 1e12;
/// Longest schedule period: its cut points are drawn from an array of this size.
const MAX_SCHEDULE_PERIOD: f64 = 1e6;

/// Check the parameters of [`event`], in the batch dispatcher's layout.
pub fn check_event(sp: &[f64]) -> Result<(), String> {
    check_range("active_share", (sp[0], sp[1]), 0.0, BELOW_ONE)?;
    check_range("duration", (sp[2], sp[3]), 1.0, f64::MAX)?;
    check_range("depth", (sp[4], sp[5]), 0.0, f64::MAX)?;
    if sp[6] != 0.0 {
        check_range("period", (sp[6], sp[6]), 2.0, MAX_COUNT)?;
    }
    Ok(())
}

/// Check the parameters of [`step`], in the batch dispatcher's layout.
pub fn check_step(sp: &[f64]) -> Result<(), String> {
    check_range("hold", (sp[0], sp[1]), 1.0, f64::MAX)?;
    check_range("level_std", (sp[3], sp[3]), 0.0, f64::MAX)?;
    check_range("ramp", (sp[4], sp[5]), 1.0, MAX_COUNT)
}

/// Check the parameters of [`price`], in the batch dispatcher's layout.
pub fn check_price(sp: &[f64]) -> Result<(), String> {
    check_range("price", (sp[0], sp[1]), f64::MIN_POSITIVE, f64::MAX)?;
    check_range("change_rate", (sp[2], sp[3]), 0.0, BELOW_ONE)?;
    check_range("change_std", (sp[4], sp[4]), 0.0, f64::MAX)?;
    check_range("promo_share", (sp[5], sp[6]), 0.0, BELOW_ONE)?;
    check_range("promo_duration", (sp[7], sp[8]), 1.0, f64::MAX)?;
    check_range("discount", (sp[9], sp[10]), 0.0, BELOW_ONE)?;
    check_range("decimals", (sp[11], sp[11]), -1.0, 9.0)
}

/// Check the parameters of [`schedule`], in the batch dispatcher's layout.
pub fn check_schedule(sp: &[f64]) -> Result<(), String> {
    check_range("period", (sp[0], sp[0]), 1.0, MAX_SCHEDULE_PERIOD)?;
    check_range("segments", (sp[1], sp[2]), 1.0, MAX_COUNT)?;
    check_range("peak", (sp[3], sp[4]), 1.0, MAX_COUNT)?;
    check_range("p_closed", (sp[5], sp[5]), 0.0, 1.0)?;
    check_range("p_change", (sp[6], sp[6]), 0.0, 1.0)
}

/// Alternate off and on runs of geometric length, from the stationary state.
///
/// `share` is the long-run share of on steps and `duration` the mean on run.
/// `on(start, stop)` is called for every on run, clipped to the series.
fn alternate(
    rng: &mut SfRng,
    n: usize,
    share: f64,
    duration: f64,
    mut on: impl FnMut(&mut SfRng, usize, usize),
) {
    if share <= 0.0 {
        return;
    }
    let duration = duration.max(1.0);
    // An off run has at least one step, which bounds the share for short events.
    let gap = (duration * (1.0 - share) / share).max(1.0);
    // The share the runs really have, which that bound may have lowered.
    let mut active = rng.uniform01() < duration / (duration + gap);
    let mut t = 0usize;
    while t < n {
        let len = run_length(rng, if active { duration } else { gap });
        let stop = t.saturating_add(len).min(n);
        if active {
            on(rng, t, stop);
        }
        t = stop;
        active = !active;
    }
}

/// Events that several series share, instead of each drawing its own.
#[derive(Clone, Copy)]
pub struct SharedEvents<'a> {
    /// An event lasts as long as this series stays above zero; as long as the
    /// series drawn from it.
    pub active: &'a [f64],
    /// Probability that a series takes part in an event.
    pub share: f64,
}

impl SharedEvents<'_> {
    /// Call `on(start, stop)` for every event the series takes part in. Takes
    /// one draw per event, so `share` leaves the draws of `on` in place.
    fn join(&self, rng: &mut SfRng, mut on: impl FnMut(&mut SfRng, usize, usize, bool)) {
        let n = self.active.len();
        let mut t = 0;
        while t < n {
            if self.active[t] > 0.0 {
                let start = t;
                while t < n && self.active[t] > 0.0 {
                    t += 1;
                }
                let joins = rng.uniform01() < self.share;
                on(rng, start, t, joins);
            } else {
                t += 1;
            }
        }
    }
}

/// Events: 0 at rest, the event's depth while active.
///
/// `share` and `duration` are ranges; `depth` is drawn per event. With
/// `period > 0` events recur every `period` steps at a random phase and
/// `share` is not used; durations are then drawn below `period`, so every
/// period has a step at rest. With `shared` events, only `depth` is used.
pub fn event(
    out: &mut [f64],
    share: (f64, f64),
    duration: (f64, f64),
    depth: (f64, f64),
    period: usize,
    shared: Option<SharedEvents>,
    seed: u64,
) {
    let mut rng = SfRng::new(seed);
    out.fill(0.0);
    if let Some(shared) = shared {
        shared.join(&mut rng, |rng, start, stop, joins| {
            let size = uniform(rng, depth.0, depth.1);
            if joins {
                out[start..stop].fill(size);
            }
        });
        return;
    }
    let n = out.len();
    let share = uniform(&mut rng, share.0, share.1);
    let longest = if period > 0 {
        (period as f64 - 1.0).max(1.0)
    } else {
        f64::INFINITY
    };
    let duration = log_uniform(&mut rng, duration.0.min(longest), duration.1.min(longest));
    if period > 0 {
        let width = (duration.round() as usize).clamp(1, period);
        let phase = integer(&mut rng, 0, period - 1);
        let mut size = uniform(&mut rng, depth.0, depth.1);
        for (t, v) in out.iter_mut().enumerate() {
            let position = (t + phase) % period;
            if position == 0 {
                size = uniform(&mut rng, depth.0, depth.1);
            }
            if position < width {
                *v = size;
            }
        }
        return;
    }
    alternate(&mut rng, n, share, duration, |rng, start, stop| {
        let size = uniform(rng, depth.0, depth.1);
        out[start..stop].fill(size);
    });
}

pub const LEVELS_NORMAL: i32 = 0;
pub const LEVELS_BINARY: i32 = 1;
pub const LEVELS_WALK: i32 = 2;
pub const LEVELS_LOGNORMAL: i32 = 3;

/// Piecewise-constant levels held for geometric times.
///
/// `hold` is the range of the mean hold time. Levels are independent normal,
/// binary (0 or 1), a random walk, or independent log-normal, with standard
/// deviation `std` (of the step, for the walk; of the log, for log-normal).
/// A trailing mean over `ramp` steps turns jumps into ramps.
pub fn step(
    out: &mut [f64],
    hold: (f64, f64),
    levels: i32,
    std: f64,
    ramp: (usize, usize),
    seed: u64,
) {
    let mut rng = SfRng::new(seed);
    let n = out.len();
    let hold = log_uniform(&mut rng, hold.0, hold.1);
    let ramp = integer(&mut rng, ramp.0, ramp.1).max(1);
    let mut level = 0.0;
    let mut t = 0usize;
    while t < n {
        level = match levels {
            LEVELS_BINARY => f64::from(u8::from(rng.uniform01() < 0.5)),
            LEVELS_WALK => level + std * rng.standard_normal(),
            LEVELS_LOGNORMAL => (std * rng.standard_normal()).exp(),
            _ => std * rng.standard_normal(),
        };
        let stop = t.saturating_add(run_length(&mut rng, hold)).min(n);
        out[t..stop].fill(level);
        t = stop;
    }
    if ramp > 1 && n > 0 {
        let raw = out.to_vec();
        // Sums over a window that holds the first level before the start.
        let mut sum = raw[0] * ramp as f64;
        for t in 0..n {
            sum += raw[t] - raw[t.saturating_sub(ramp)];
            out[t] = sum / ramp as f64;
        }
    }
}

/// Configuration ranges of [`price`].
pub struct PriceRanges {
    pub price: (f64, f64),
    pub change_rate: (f64, f64),
    pub change_std: f64,
    pub promo_share: (f64, f64),
    pub promo_duration: (f64, f64),
    pub discount: (f64, f64),
    /// Decimals of the listed price; negative keeps it unrounded.
    pub decimals: i32,
}

/// A regular price with rare log-normal changes and temporary discounts. With
/// `shared` events, those are the promotions, and the share and duration of
/// the ranges are not used.
pub fn price(out: &mut [f64], ranges: &PriceRanges, shared: Option<SharedEvents>, seed: u64) {
    draw_price(out, None, ranges, shared, seed);
}

/// 1 during the promotions of the [`price`] with the same arguments, else 0. The
/// listed price does not tell them apart from changes of the regular one.
pub fn promotions(out: &mut [f64], ranges: &PriceRanges, shared: Option<SharedEvents>, seed: u64) {
    out.fill(0.0);
    draw_price(&mut vec![0.0; out.len()], Some(out), ranges, shared, seed);
}

fn draw_price(
    out: &mut [f64],
    mut promoted: Option<&mut [f64]>,
    ranges: &PriceRanges,
    shared: Option<SharedEvents>,
    seed: u64,
) {
    let mut rng = SfRng::new(seed);
    let n = out.len();
    let level = log_uniform(&mut rng, ranges.price.0, ranges.price.1);
    let rate = uniform(&mut rng, ranges.change_rate.0, ranges.change_rate.1);
    let share = uniform(&mut rng, ranges.promo_share.0, ranges.promo_share.1);
    let duration = log_uniform(&mut rng, ranges.promo_duration.0, ranges.promo_duration.1);
    let mut log_price = level.ln();
    for v in out.iter_mut() {
        if rng.uniform01() < rate {
            log_price += ranges.change_std * rng.standard_normal();
        }
        *v = log_price.exp();
    }
    let mut discount = |rng: &mut SfRng, start: usize, stop: usize, joins: bool| {
        let cut = uniform(rng, ranges.discount.0, ranges.discount.1);
        if joins {
            out[start..stop].iter_mut().for_each(|v| *v *= 1.0 - cut);
            if let Some(promoted) = promoted.as_deref_mut() {
                promoted[start..stop].fill(1.0);
            }
        }
    };
    match shared {
        Some(shared) => shared.join(&mut rng, discount),
        None => alternate(&mut rng, n, share, duration, |rng, start, stop| {
            discount(rng, start, stop, true);
        }),
    }
    if ranges.decimals >= 0 {
        let unit = 10f64.powi(ranges.decimals);
        // A listed price never rounds to zero.
        out.iter_mut()
            .for_each(|v| *v = ((*v * unit).round() / unit).max(1.0 / unit));
    }
}

/// A repeating schedule of integer levels: segments of a period, some closed.
///
/// The period is cut into `segments` pieces, each at `round(peak * share)`
/// with a uniform share, or closed (0) with probability `p_closed`; one
/// segment always runs at the peak. With probability `p_change` the peak is
/// redrawn once, at a uniform time.
pub fn schedule(
    out: &mut [f64],
    period: usize,
    segments: (usize, usize),
    peak: (usize, usize),
    p_closed: f64,
    p_change: f64,
    seed: u64,
) {
    let mut rng = SfRng::new(seed);
    let n = out.len();
    let period = period.max(1);
    let count = integer(&mut rng, segments.0, segments.1).clamp(1, period);
    // Distinct cut points in 1..period, by a partial Fisher-Yates shuffle.
    let mut points: Vec<usize> = (1..period).collect();
    for i in 0..count - 1 {
        let j = integer(&mut rng, i, points.len() - 1);
        points.swap(i, j);
    }
    let mut cuts = points[..count - 1].to_vec();
    cuts.sort_unstable();
    let mut shares: Vec<f64> = (0..count)
        .map(|_| {
            let share = rng.uniform01();
            if rng.uniform01() < p_closed {
                0.0
            } else {
                share
            }
        })
        .collect();
    let top = integer(&mut rng, 0, count - 1);
    shares[top] = 1.0;
    let phase = integer(&mut rng, 0, period - 1);
    let first = integer(&mut rng, peak.0, peak.1) as f64;
    let changes = rng.uniform01() < p_change;
    let at = (rng.uniform01() * n as f64) as usize;
    let second = integer(&mut rng, peak.0, peak.1) as f64;
    for (t, v) in out.iter_mut().enumerate() {
        let position = (t + phase) % period;
        let segment = cuts.partition_point(|&c| c <= position);
        let level = if changes && t >= at { second } else { first };
        *v = (level * shares[segment]).round();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_share_and_duration_match() {
        let mut out = vec![0.0; 400_000];
        event(&mut out, (0.1, 0.1), (8.0, 8.0), (1.0, 1.0), 0, None, 3);
        assert!(out.iter().all(|v| *v == 0.0 || *v == 1.0));
        let on: f64 = out.iter().sum();
        let runs = out
            .windows(2)
            .filter(|w| w[0] == 0.0 && w[1] == 1.0)
            .count();
        assert!((on / out.len() as f64 - 0.1).abs() < 0.01);
        assert!((on / runs as f64 - 8.0).abs() < 0.5);
    }

    #[test]
    fn periodic_events_repeat() {
        let mut out = vec![0.0; 96];
        event(&mut out, (0.1, 0.1), (3.0, 3.0), (1.0, 1.0), 24, None, 5);
        assert_eq!(out[..72], out[24..]);
        assert_eq!(out[..24].iter().sum::<f64>(), 3.0);
    }

    #[test]
    fn events_start_at_their_long_run_share() {
        // One-step events alternate with rests of at least one step.
        for (share, expected) in [(0.9, 0.5), (0.3, 0.3)] {
            let mut on = [0.0; 4];
            for seed in 0..20_000 {
                let mut out = [0.0; 4];
                event(
                    &mut out,
                    (share, share),
                    (1.0, 1.0),
                    (1.0, 1.0),
                    0,
                    None,
                    seed,
                );
                on.iter_mut().zip(out).for_each(|(a, v)| *a += v / 20_000.0);
            }
            assert!(
                on.iter().all(|p| (p - expected).abs() < 0.02),
                "{share}: {on:?}"
            );
        }
    }

    #[test]
    fn periodic_events_always_rest() {
        for seed in 0..200 {
            let mut out = vec![0.0; 70];
            event(&mut out, (0.1, 0.1), (1.0, 24.0), (1.0, 1.0), 7, None, seed);
            let on: f64 = out[..7].iter().sum();
            assert!((1.0..=6.0).contains(&on), "seed {seed}: {on}");
        }
    }

    #[test]
    fn run_lengths_always_advance() {
        let mut rng = SfRng::new(0);
        for mean in [f64::NAN, -1.0, 0.0, 1.0] {
            assert!(run_length(&mut rng, mean) >= 1);
        }
        // A huge mean gives long runs, not runs of one step.
        assert!((0..100).all(|_| run_length(&mut rng, 1e17) > 1_000_000));
    }

    #[test]
    fn parameter_checks_reject_bad_ranges() {
        let step = [20.0, 200.0, 0.0, 1.0, 1.0, 1.0];
        assert!(check_step(&step).is_ok());
        for (i, bad) in [
            (0, 0.0),
            (0, 300.0),
            (1, f64::NAN),
            (3, f64::INFINITY),
            (4, 5.0),
        ] {
            let mut sp = step;
            sp[i] = bad;
            assert!(check_step(&sp).is_err(), "step {i} = {bad}");
        }
        let schedule = [24.0, 2.0, 6.0, 1.0, 12.0, 0.3, 0.3];
        assert!(check_schedule(&schedule).is_ok());
        for (i, bad) in [(0, 1e10), (0, 0.0), (1, 7.0), (3, 13.0), (5, 1.5)] {
            let mut sp = schedule;
            sp[i] = bad;
            assert!(check_schedule(&sp).is_err(), "schedule {i} = {bad}");
        }
        assert!(check_event(&[0.02, 0.15, 1.0, 24.0, 1.0, 1.0, 0.0]).is_ok());
        assert!(check_event(&[0.02, 1.0, 1.0, 24.0, 1.0, 1.0, 0.0]).is_err());
        assert!(check_event(&[0.02, 0.15, 1.0, 24.0, 1.0, 1.0, 1.0]).is_err());
        let price = [
            1.0, 100.0, 0.002, 0.02, 0.05, 0.03, 0.2, 3.0, 14.0, 0.1, 0.4, -1.0,
        ];
        assert!(check_price(&price).is_ok());
        for (i, bad) in [(0, 0.0), (7, 0.5), (10, 1.0), (11, 400.0)] {
            let mut sp = price;
            sp[i] = bad;
            assert!(check_price(&sp).is_err(), "price {i} = {bad}");
        }
    }

    #[test]
    fn zero_share_has_no_events() {
        let mut out = vec![1.0; 100];
        event(&mut out, (0.0, 0.0), (1.0, 4.0), (1.0, 1.0), 0, None, 1);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn step_holds_and_ramps() {
        let mut jumps = vec![0.0; 5000];
        let mut ramps = vec![0.0; 5000];
        step(&mut jumps, (50.0, 50.0), LEVELS_NORMAL, 1.0, (1, 1), 7);
        step(&mut ramps, (50.0, 50.0), LEVELS_NORMAL, 1.0, (10, 10), 7);
        let changes = jumps.windows(2).filter(|w| w[0] != w[1]).count();
        assert!((60..140).contains(&changes), "{changes}");
        // Trailing mean of the held levels (same seed, same levels).
        let expected: f64 = jumps[991..1001].iter().sum::<f64>() / 10.0;
        assert!((ramps[1000] - expected).abs() < 1e-9);
        assert!((ramps[0] - jumps[0]).abs() < 1e-12);
    }

    #[test]
    fn price_is_positive_and_discounted() {
        let ranges = PriceRanges {
            price: (10.0, 10.0),
            change_rate: (0.0, 0.0),
            change_std: 0.1,
            promo_share: (0.2, 0.2),
            promo_duration: (5.0, 5.0),
            discount: (0.25, 0.25),
            decimals: 2,
        };
        let mut out = vec![0.0; 2000];
        price(&mut out, &ranges, None, 11);
        assert!(out.iter().all(|v| *v == 10.0 || *v == 7.5));
        assert!(out.contains(&7.5) && out.contains(&10.0));
    }

    #[test]
    fn promotions_are_the_discounted_steps_of_a_price() {
        let n = 5000;
        let active: Vec<f64> = (0..n).map(|t| f64::from(u8::from(t % 50 < 5))).collect();
        let shared = SharedEvents {
            active: &active,
            share: 0.5,
        };
        for shared in [None, Some(shared)] {
            // A cut of nothing leaves the same regular price
            let run = |cut: f64, share: f64| {
                let ranges = PriceRanges {
                    price: (1.0, 100.0),
                    change_rate: (0.02, 0.02),
                    change_std: 0.3,
                    promo_share: (share, share),
                    promo_duration: (4.0, 8.0),
                    discount: (cut, cut),
                    decimals: -1,
                };
                let (mut listed, mut promoted) = (vec![0.0; n], vec![2.0; n]);
                price(&mut listed, &ranges, shared, 9);
                promotions(&mut promoted, &ranges, shared, 9);
                (listed, promoted)
            };
            let ((listed, promoted), (regular, _)) = (run(0.25, 0.1), run(0.0, 0.1));
            assert!(promoted.contains(&1.0) && promoted.contains(&0.0));
            for t in 0..n {
                assert!((listed[t] / regular[t] - (1.0 - 0.25 * promoted[t])).abs() < 1e-12);
            }
            if shared.is_none() {
                assert!(run(0.25, 0.0).1.iter().all(|v| *v == 0.0));
            }
        }
    }

    #[test]
    fn shared_events_line_up() {
        let mut active = vec![0.0; 5000];
        event(&mut active, (0.2, 0.2), (4.0, 4.0), (1.0, 1.0), 0, None, 1);
        let shared = |share| {
            Some(SharedEvents {
                active: &active,
                share,
            })
        };
        let ranges = PriceRanges {
            price: (10.0, 10.0),
            change_rate: (0.0, 0.0),
            change_std: 0.0,
            promo_share: (0.0, 0.0),
            promo_duration: (1.0, 1.0),
            discount: (0.25, 0.25),
            decimals: 2,
        };
        let mut flag = vec![0.0; 5000];
        let mut listed = vec![0.0; 5000];
        event(
            &mut flag,
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            7,
            shared(1.0),
            2,
        );
        price(&mut listed, &ranges, shared(1.0), 3);
        assert_eq!(flag, active);
        assert!(listed
            .iter()
            .zip(&active)
            .all(|(p, a)| *p == if *a > 0.0 { 7.5 } else { 10.0 }));

        // A series takes part in whole events, in about `share` of them.
        let starts = |x: &[f64]| x.windows(2).filter(|w| w[0] == 0.0 && w[1] > 0.0).count();
        event(
            &mut flag,
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            0,
            shared(0.5),
            4,
        );
        assert!(flag.iter().zip(&active).all(|(f, a)| f <= a));
        assert!(
            (1..5000).all(|t| active[t] == 0.0 || active[t - 1] == 0.0 || flag[t] == flag[t - 1])
        );
        let joined = starts(&flag) as f64 / starts(&active) as f64;
        assert!((joined - 0.5).abs() < 0.12);
        event(
            &mut flag,
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            0,
            shared(0.0),
            4,
        );
        assert!(flag.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn schedule_repeats_and_reaches_its_peak() {
        for seed in 0..50 {
            let mut out = vec![0.0; 24 * 4];
            schedule(&mut out, 24, (2, 6), (1, 12), 0.3, 0.0, seed);
            assert_eq!(out[..72], out[24..]);
            assert!(out.iter().copied().fold(0.0, f64::max) >= 1.0);
            assert!(out.iter().all(|v| v.fract() == 0.0));
        }
        let mut out = vec![0.0; 10];
        schedule(&mut out, 1, (1, 6), (2, 2), 0.3, 0.0, 1);
        assert!(out.iter().all(|v| *v == 2.0));
    }
}
