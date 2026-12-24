//! Python bindings for the grouped-task kernels (`synforecast._lib.groups`).

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::group_params::Randomizer;
use crate::groups;
use crate::rng::sub_seed;
use crate::support::Support;

fn offsets_ok(offsets: &[i64], n: usize, total: usize, name: &str) -> PyResult<()> {
    if offsets.len() != n + 1
        || offsets.first() != Some(&0)
        || offsets.last().copied() != Some(total as i64)
        || offsets.windows(2).any(|w| w[1] < w[0])
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be {} non-decreasing offsets from 0 to {total}",
            n + 1
        )));
    }
    Ok(())
}

/// ``(low, high, step)``, NaN without a step.
type SupportArgs = (f64, f64, f64);

fn support_of((low, high, step): SupportArgs) -> PyResult<Support> {
    // Also false for NaN
    if !(low <= high && (step.is_nan() || (step > 0.0 && step.is_finite()))) {
        return Err(PyValueError::new_err(
            "a support must satisfy low <= high and step > 0",
        ));
    }
    Ok(Support {
        low,
        high,
        step: (!step.is_nan()).then_some(step),
    })
}

/// ``None`` or ``(kind, config, fixed)`` into a [`Randomizer`].
fn extract_randomizer(item: &Bound<'_, PyAny>) -> PyResult<Option<Randomizer>> {
    if item.is_none() {
        return Ok(None);
    }
    let (kind, config, fixed): (u8, PyReadonlyArray1<'_, f64>, Bound<'_, PyList>) =
        item.extract()?;
    Ok(Some(Randomizer {
        kind,
        config: config.as_slice()?.to_vec(),
        fixed: vec_f64(&fixed)?,
    }))
}

fn vec_f64(list: &Bound<'_, PyList>) -> PyResult<Vec<Vec<f64>>> {
    list.iter()
        .map(|item| {
            let arr: PyReadonlyArray1<'_, f64> = item.extract()?;
            Ok(arr.as_slice()?.to_vec())
        })
        .collect()
}

/// Draw one series per request from a list of generator configurations.
///
/// Returns ``(values, status, messages)``: the concatenated values in request
/// order, a ``uint8`` status per request (0 ok, 1 generator noise fallback,
/// 2 error) and the error message per request (empty unless status is 2).
/// ``events`` is ``(activity, share)``: given events that the requests take
/// part in, concatenated as the values, and the share of them each one joins.
/// ``supports`` holds ``(low, high, step)`` per configuration, NaN without a
/// step: values move to the nearest one, and a series that is not finite or too
/// large is an error. Without them neither is looked at.
#[pyfunction]
#[pyo3(signature = (gen_types, scalar_params, array_params, spec_index, lengths, seeds, n_workers=0, randomizers=None, events=None, supports=None))]
pub fn draw_series<'py>(
    py: Python<'py>,
    gen_types: PyReadonlyArray1<'py, i32>,
    scalar_params: &Bound<'py, PyList>,
    array_params: &Bound<'py, PyList>,
    spec_index: PyReadonlyArray1<'py, u32>,
    lengths: PyReadonlyArray1<'py, i64>,
    seeds: PyReadonlyArray1<'py, u64>,
    n_workers: usize,
    randomizers: Option<&Bound<'py, PyList>>,
    events: Option<(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>)>,
    supports: Option<Vec<SupportArgs>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let types = gen_types.as_slice()?;
    let randomizers = match randomizers {
        Some(list) => {
            if list.len() != types.len() {
                return Err(PyValueError::new_err(
                    "randomizers must have one entry per generator configuration",
                ));
            }
            list.iter()
                .map(|item| extract_randomizer(&item))
                .collect::<PyResult<Vec<_>>>()?
        }
        None => vec![None; types.len()],
    };
    if scalar_params.len() != types.len() || array_params.len() != types.len() {
        return Err(PyValueError::new_err(
            "gen_types, scalar_params and array_params must have equal lengths",
        ));
    }
    let supports: Vec<Option<Support>> = match supports {
        Some(all) if all.len() != types.len() => {
            return Err(PyValueError::new_err(
                "supports must have one entry per generator configuration",
            ));
        }
        Some(all) => all
            .into_iter()
            .map(|s| support_of(s).map(Some))
            .collect::<PyResult<_>>()?,
        None => vec![None; types.len()],
    };
    let scalars = vec_f64(scalar_params)?;
    let mut specs = Vec::with_capacity(types.len());
    for ((((gen_type, sp), ap), randomizer), support) in types
        .iter()
        .zip(scalars)
        .zip(array_params.iter())
        .zip(randomizers)
        .zip(supports)
    {
        let ap_list: Bound<'_, PyList> = ap.cast_into()?;
        specs.push(groups::SeriesSpec {
            gen_type: *gen_type,
            scalar_params: sp,
            array_params: vec_f64(&ap_list)?,
            randomizer,
            support,
        });
    }
    let lens: Vec<usize> = lengths
        .as_slice()?
        .iter()
        .map(|&l| usize::try_from(l).map_err(|_| PyValueError::new_err("negative length")))
        .collect::<PyResult<_>>()?;
    let si = spec_index.as_slice()?.to_vec();
    let sd = seeds.as_slice()?.to_vec();
    let events = match &events {
        Some((active, share)) => Some((active.as_slice()?, share.as_slice()?)),
        None => None,
    };
    let (values, statuses) = py
        .detach(|| groups::draw_series(&specs, &si, &lens, &sd, events, n_workers))
        .map_err(PyValueError::new_err)?;
    let codes: Vec<u8> = statuses
        .iter()
        .map(|s| match s {
            groups::DrawStatus::Ok => 0,
            groups::DrawStatus::Fallback => 1,
            groups::DrawStatus::Error(_) => 2,
        })
        .collect();
    let messages = PyList::empty(py);
    for status in &statuses {
        match status {
            groups::DrawStatus::Error(msg) => messages.append(msg)?,
            _ => messages.append("")?,
        }
    }
    PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, values).into_any(),
            PyArray1::from_vec(py, codes).into_any(),
            messages.into_any(),
        ],
    )
}

/// Compose many groups' targets in parallel (see ``groups::compose``).
///
/// Returns ``(y, target, effect, cal_mean, cal_std, center, scale, calibration,
/// composition, ok, realized, unit_scale, rule_reference)``; ``y``, its
/// ``target`` on the grid of the support, and ``effect`` follow ``base_offsets``, ``cal_mean`` and ``cal_std`` hold one
/// value per driver and ``rule_reference`` one per term, in group order.
#[pyfunction]
#[pyo3(signature = (
    base, base_offsets, drivers, n_drivers, term_offsets, kind, driver, partner, lag,
    partner_lag, coef, param, adstock, lead, period, modulator, depth, event_std, event_seed, backlog, driver_scale, seen, opening,
    persistence, target_ar, composition, share, log_std, supports, seeds, bounded, tail, limit, burn_in, calibrate,
    n_workers=0
))]
pub fn compose_batch<'py>(
    py: Python<'py>,
    base: PyReadonlyArray1<'py, f64>,
    base_offsets: PyReadonlyArray1<'py, i64>,
    drivers: PyReadonlyArray1<'py, f64>,
    n_drivers: PyReadonlyArray1<'py, i64>,
    term_offsets: PyReadonlyArray1<'py, i64>,
    kind: PyReadonlyArray1<'py, u8>,
    driver: PyReadonlyArray1<'py, i64>,
    partner: PyReadonlyArray1<'py, i64>,
    lag: PyReadonlyArray1<'py, i64>,
    partner_lag: PyReadonlyArray1<'py, i64>,
    coef: PyReadonlyArray1<'py, f64>,
    param: PyReadonlyArray1<'py, f64>,
    adstock: PyReadonlyArray1<'py, f64>,
    lead: PyReadonlyArray1<'py, i64>,
    period: PyReadonlyArray1<'py, f64>,
    modulator: PyReadonlyArray1<'py, i64>,
    depth: PyReadonlyArray1<'py, f64>,
    event_std: PyReadonlyArray1<'py, f64>,
    event_seed: PyReadonlyArray1<'py, u64>,
    backlog: PyReadonlyArray1<'py, f64>,
    driver_scale: PyReadonlyArray1<'py, u8>,
    seen: Vec<Option<Series>>,
    opening: PyReadonlyArray1<'py, i64>,
    persistence: PyReadonlyArray1<'py, f64>,
    target_ar: PyReadonlyArray1<'py, f64>,
    composition: PyReadonlyArray1<'py, i32>,
    share: PyReadonlyArray1<'py, f64>,
    log_std: PyReadonlyArray1<'py, f64>,
    supports: Vec<SupportArgs>,
    seeds: PyReadonlyArray1<'py, u64>,
    bounded: PyReadonlyArray1<'py, i64>,
    tail: PyReadonlyArray1<'py, i64>,
    limit: PyReadonlyArray1<'py, f64>,
    burn_in: usize,
    calibrate: bool,
    n_workers: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let base = base.as_slice()?;
    let bo = base_offsets.as_slice()?;
    let drivers = drivers.as_slice()?;
    let nd = n_drivers.as_slice()?;
    let to = term_offsets.as_slice()?;
    let g = nd.len();
    offsets_ok(bo, g, base.len(), "base_offsets")?;
    let n_terms = kind.len()?;
    offsets_ok(to, g, n_terms, "term_offsets")?;
    let per_group = [
        persistence.len()?,
        target_ar.len()?,
        composition.len()?,
        share.len()?,
        log_std.len()?,
        supports.len(),
        seeds.len()?,
        bounded.len()?,
        tail.len()?,
        opening.len()?,
        limit.len()?,
    ];
    if per_group.iter().any(|&n| n != g) {
        return Err(PyValueError::new_err(
            "per-group arrays must have one entry per group",
        ));
    }
    let per_term = [
        driver.len()?,
        partner.len()?,
        lag.len()?,
        partner_lag.len()?,
        coef.len()?,
        param.len()?,
        adstock.len()?,
        lead.len()?,
        period.len()?,
        modulator.len()?,
        depth.len()?,
        event_std.len()?,
        event_seed.len()?,
        backlog.len()?,
    ];
    if per_term.iter().any(|&n| n != n_terms) {
        return Err(PyValueError::new_err(
            "per-term arrays must have one entry per term",
        ));
    }

    // Driver offsets follow from per-group lengths and driver counts.
    let mut driver_offsets = Vec::with_capacity(g + 1);
    driver_offsets.push(0usize);
    let mut row_offsets = Vec::with_capacity(g + 1);
    row_offsets.push(0usize);
    for i in 0..g {
        let t_len = (bo[i + 1] - bo[i]) as usize;
        let k = usize::try_from(nd[i]).map_err(|_| PyValueError::new_err("negative n_drivers"))?;
        let next = k
            .checked_mul(t_len)
            .and_then(|size| driver_offsets[i].checked_add(size))
            .ok_or_else(|| PyValueError::new_err("driver sizes overflow"))?;
        driver_offsets.push(next);
        row_offsets.push(row_offsets[i] + k);
    }
    if driver_offsets[g] != drivers.len() {
        return Err(PyValueError::new_err(
            "drivers length does not match lengths x n_drivers",
        ));
    }

    let driver_scale = driver_scale.as_slice()?;
    if driver_scale.len() != row_offsets[g] {
        return Err(PyValueError::new_err(
            "driver_scale must have one entry per driver",
        ));
    }
    if seen.len() != row_offsets[g] {
        return Err(PyValueError::new_err("seen must have one entry per driver"));
    }
    let seen: Vec<Option<&[f64]>> = seen
        .iter()
        .map(|row| row.as_ref().map(|x| x.0.as_slice()))
        .collect();
    for i in 0..g {
        let t_len = (bo[i + 1] - bo[i]) as usize;
        let rows = &seen[row_offsets[i]..row_offsets[i + 1]];
        if rows.iter().flatten().any(|x| x.len() != t_len) {
            return Err(PyValueError::new_err(
                "what is seen of a driver must have its length",
            ));
        }
    }
    if driver_scale.iter().any(|&m| m > groups::SCALE_RELATIVE) {
        return Err(PyValueError::new_err("unknown driver scale"));
    }

    let (kind, driver, partner, lag, partner_lag) = (
        kind.as_slice()?,
        driver.as_slice()?,
        partner.as_slice()?,
        lag.as_slice()?,
        partner_lag.as_slice()?,
    );
    let (coef, param, adstock) = (coef.as_slice()?, param.as_slice()?, adstock.as_slice()?);
    let (lead, period, modulator, depth) = (
        lead.as_slice()?,
        period.as_slice()?,
        modulator.as_slice()?,
        depth.as_slice()?,
    );
    let (event_std, event_seed, backlog) = (
        event_std.as_slice()?,
        event_seed.as_slice()?,
        backlog.as_slice()?,
    );
    let mut terms = Vec::with_capacity(n_terms);
    for gi in 0..g {
        let k = nd[gi];
        for ti in to[gi] as usize..to[gi + 1] as usize {
            let in_range = |i: i64| i >= 0 && i < k;
            if !in_range(driver[ti])
                || (partner[ti] >= 0 && !in_range(partner[ti]))
                || (modulator[ti] >= 0 && !in_range(modulator[ti]))
            {
                return Err(PyValueError::new_err(format!(
                    "term {ti} references a driver outside its group"
                )));
            }
            if lag[ti] < 0 || partner_lag[ti] < 0 || lead[ti] < 0 {
                return Err(PyValueError::new_err("lags and leads must be non-negative"));
            }
            if !period[ti].is_nan() && (adstock[ti].is_nan() || period[ti] < 2.0) {
                return Err(PyValueError::new_err(
                    "an oscillation needs a period of at least 2 steps and a decay",
                ));
            }
            if !(0.0..=1.0).contains(&backlog[ti]) {
                return Err(PyValueError::new_err("backlog must be a share in [0, 1]"));
            }
            if !event_std[ti].is_finite() || event_std[ti] < 0.0 {
                return Err(PyValueError::new_err(
                    "event_std must be finite and non-negative",
                ));
            }
            if kind[ti] > groups::KIND_CAPACITY {
                return Err(PyValueError::new_err(format!(
                    "unknown term kind {}",
                    kind[ti]
                )));
            }
            let is_interaction = kind[ti] == groups::KIND_PRODUCT || kind[ti] == groups::KIND_GATE;
            if is_interaction != (partner[ti] >= 0) {
                return Err(PyValueError::new_err(
                    "partner is required for, and only for, interactions",
                ));
            }
            terms.push(groups::Term {
                kind: kind[ti],
                driver: driver[ti] as usize,
                partner: (partner[ti] >= 0).then_some(partner[ti] as usize),
                lag: lag[ti] as usize,
                partner_lag: partner_lag[ti] as usize,
                coef: coef[ti],
                param: (!param[ti].is_nan()).then_some(param[ti]),
                adstock: (!adstock[ti].is_nan()).then_some(adstock[ti]),
                lead: lead[ti] as usize,
                period: (!period[ti].is_nan()).then_some(period[ti]),
                modulator: (modulator[ti] >= 0).then_some((modulator[ti] as usize, depth[ti])),
                event_effect: (event_std[ti] > 0.0).then_some((event_std[ti], event_seed[ti])),
                backlog: backlog[ti],
            });
        }
    }

    let (persistence, target_ar, composition, share, log_std) = (
        persistence.as_slice()?,
        target_ar.as_slice()?,
        composition.as_slice()?,
        share.as_slice()?,
        log_std.as_slice()?,
    );
    let supports = supports
        .into_iter()
        .map(support_of)
        .collect::<PyResult<Vec<_>>>()?;
    let (seeds, tail) = (seeds.as_slice()?, tail.as_slice()?);
    let bounded = bounded.as_slice()?;
    if bounded.iter().any(|&n| n < 0) {
        return Err(PyValueError::new_err("bounded must be non-negative"));
    }
    let opening = opening.as_slice()?;
    if opening.iter().any(|&n| n < 0) {
        return Err(PyValueError::new_err("opening must be non-negative"));
    }
    if tail.iter().any(|&n| n < 0) {
        return Err(PyValueError::new_err("tail must be non-negative"));
    }
    let limit = limit.as_slice()?;
    // Also false for NaN
    if !limit.iter().all(|&x| x > 0.0) {
        return Err(PyValueError::new_err("limit must be positive"));
    }
    let inputs: Vec<groups::ComposeInput> = (0..g)
        .map(|gi| groups::ComposeInput {
            base: &base[bo[gi] as usize..bo[gi + 1] as usize],
            drivers: &drivers[driver_offsets[gi]..driver_offsets[gi + 1]],
            n_drivers: nd[gi] as usize,
            terms: &terms[to[gi] as usize..to[gi + 1] as usize],
            persistence: persistence[gi],
            target_ar: target_ar[gi],
            composition: composition[gi],
            share: share[gi],
            log_std: log_std[gi],
            driver_scale: &driver_scale[row_offsets[gi]..row_offsets[gi + 1]],
            seen: &seen[row_offsets[gi]..row_offsets[gi + 1]],
            opening: opening[gi] as usize,
            support: supports[gi],
            seed: seeds[gi],
            bounded: bounded[gi] as usize,
            tail: tail[gi] as usize,
            limit: limit[gi],
        })
        .collect();

    let outputs = py
        .detach(|| groups::compose_batch(&inputs, burn_in, calibrate, n_workers))
        .map_err(PyValueError::new_err)?;

    let mut y = Vec::with_capacity(base.len());
    let mut target = Vec::with_capacity(base.len());
    let mut effect = Vec::with_capacity(base.len());
    let mut cal_mean = Vec::new();
    let mut cal_std = Vec::new();
    let mut center = Vec::with_capacity(g);
    let mut scale = Vec::with_capacity(g);
    let mut calibration = Vec::with_capacity(g);
    let mut comp = Vec::with_capacity(g);
    let mut ok = Vec::with_capacity(g);
    let mut realized = Vec::with_capacity(g);
    let mut unit_scale = Vec::with_capacity(g);
    let mut rule_reference = Vec::with_capacity(n_terms);
    for out in outputs {
        y.extend_from_slice(&out.y);
        target.extend_from_slice(out.rounded.as_ref().unwrap_or(&out.y));
        effect.extend_from_slice(&out.effect);
        cal_mean.extend_from_slice(&out.cal_mean);
        cal_std.extend_from_slice(&out.cal_std);
        center.push(out.center);
        scale.push(out.scale);
        calibration.push(out.calibration);
        comp.push(out.composition);
        ok.push(u8::from(out.ok));
        realized.push(out.realized);
        unit_scale.push(out.unit_scale);
        rule_reference.extend_from_slice(&out.rule_reference);
    }
    PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, y).into_any(),
            PyArray1::from_vec(py, target).into_any(),
            PyArray1::from_vec(py, effect).into_any(),
            PyArray1::from_vec(py, cal_mean).into_any(),
            PyArray1::from_vec(py, cal_std).into_any(),
            PyArray1::from_vec(py, center).into_any(),
            PyArray1::from_vec(py, scale).into_any(),
            PyArray1::from_vec(py, calibration).into_any(),
            PyArray1::from_vec(py, comp).into_any(),
            PyArray1::from_vec(py, ok).into_any(),
            PyArray1::from_vec(py, realized).into_any(),
            PyArray1::from_vec(py, unit_scale).into_any(),
            PyArray1::from_vec(py, rule_reference).into_any(),
        ],
    )
}

/// A copy of a series. NumPy checks every borrowed array against all others that
/// share its memory, as the series of a batch do, so holding one borrow per series
/// takes time quadratic in their number.
pub struct Series(Vec<f64>);

impl<'a, 'py> FromPyObject<'a, 'py> for Series {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let array: PyReadonlyArray1<'py, f64> = obj.extract()?;
        Ok(Self(array.as_array().to_vec()))
    }
}

/// ``(parent, seen, rests, kind, lag, param, adstock, sign, weight, event_share)`` of
/// a cause. ``seen`` is what the follower sees of it, if not the ``parent`` that sets
/// the scale, and ``rests`` the number of steps from the start in which that is at
/// rest; ``kind`` the code of an edge, or ``None`` for events taken as they are.
type CauseArgs = (
    Series,
    Option<Series>,
    usize,
    Option<u8>,
    usize,
    Option<f64>,
    Option<f64>,
    f64,
    f64,
    f64,
);

fn extract_link(args: &[CauseArgs], t_len: usize, known: usize) -> PyResult<groups::Link<'_>> {
    if !(1..=t_len).contains(&known) {
        return Err(PyValueError::new_err("known must be in [1, length]"));
    }
    let causes = args
        .iter()
        .map(
            |(parent, seen, rests, kind, lag, param, adstock, sign, weight, event_share)| {
                let parent = parent.0.as_slice();
                let seen = seen.as_ref().map(|x| x.0.as_slice());
                if parent.len() != t_len || seen.is_some_and(|x| x.len() != t_len) {
                    return Err(PyValueError::new_err(
                        "a cause must have the length of the series",
                    ));
                }
                if *rests > seen.map_or(0, <[f64]>::len) {
                    return Err(PyValueError::new_err(
                        "only what is seen of a cause can rest, for at most its length",
                    ));
                }
                if kind.is_some_and(|k| !groups::is_edge(k)) {
                    return Err(PyValueError::new_err("the kind of a cause must be an edge"));
                }
                if adstock.is_some_and(|a| !(0.0..1.0).contains(&a)) {
                    return Err(PyValueError::new_err("adstock must be in [0, 1)"));
                }
                let saturates = *kind == Some(groups::KIND_SATURATING);
                if !sign.is_finite()
                    || param.is_some_and(|p| !p.is_finite() || (saturates && p <= 0.0))
                {
                    return Err(PyValueError::new_err(
                        "sign and param must be finite, and a softness positive",
                    ));
                }
                if !(0.0..=1.0).contains(event_share) || !(0.0..=1.0).contains(weight) {
                    return Err(PyValueError::new_err(
                        "weight and event_share must be in [0, 1]",
                    ));
                }
                let edge = kind.map(|kind| groups::Term {
                    kind,
                    driver: 0,
                    partner: None,
                    lag: *lag,
                    partner_lag: 0,
                    coef: *sign,
                    param: *param,
                    adstock: *adstock,
                    lead: 0,
                    period: None,
                    modulator: None,
                    event_effect: None,
                    backlog: 0.0,
                });
                Ok(groups::Cause {
                    parent,
                    seen,
                    rests: *rests,
                    edge,
                    lag: *lag,
                    weight: *weight,
                    event_share: *event_share,
                })
            },
        )
        .collect::<PyResult<_>>()?;
    Ok(groups::Link { causes, known })
}

/// ``(own, causes, share, known, support)`` of a series that follows others.
type FollowerArgs = (Series, Vec<CauseArgs>, f64, usize, SupportArgs);

/// Every series with a ``share`` of its variance taken from its causes (see
/// ``groups::follow``), each as ``(parent, seen, rests, kind, lag, param,
/// adstock, sign, weight, event_share)`` and scaled on the first ``known`` steps; ``None`` for
/// one that is not finite or too large.
#[pyfunction]
pub fn follow<'py>(
    py: Python<'py>,
    followers: Vec<FollowerArgs>,
    n_workers: usize,
) -> PyResult<Vec<Option<Bound<'py, PyArray1<f64>>>>> {
    let inputs = followers
        .iter()
        .map(|(own, causes, share, known, support)| {
            if !(0.0..=1.0).contains(share) {
                return Err(PyValueError::new_err("share must be in [0, 1]"));
            }
            let own = own.0.as_slice();
            Ok(groups::Follower {
                own,
                link: extract_link(causes, own.len(), *known)?,
                share: *share,
                support: support_of(*support)?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let paths = py
        .detach(|| groups::follow_batch(&inputs, n_workers))
        .map_err(PyValueError::new_err)?;
    Ok(paths
        .into_iter()
        .map(|path| path.map(|x| PyArray1::from_vec(py, x)))
        .collect())
}

/// 1 in the steps in which any of the causes of a series has an event, for
/// every ``(causes, length, known)`` (as in ``follow``), concatenated.
#[pyfunction]
pub fn linked_events<'py>(
    py: Python<'py>,
    links: Vec<(Vec<CauseArgs>, usize, usize)>,
    n_workers: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let lengths: Vec<usize> = links.iter().map(|l| l.1).collect();
    let inputs = links
        .iter()
        .map(|(causes, length, known)| extract_link(causes, *length, *known))
        .collect::<PyResult<Vec<_>>>()?;
    let active = py
        .detach(|| groups::linked_events_batch(&inputs, &lengths, n_workers))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, active))
}

/// ``(error, phi, growth, gain, offset, seed)`` of a forecast.
type IssueArgs = (f64, f64, f64, f64, f64, u64);

/// The forecast of ``truth[start:end]`` (see ``groups::issue``), sized on its
/// first ``window`` steps; ``origin`` counts from ``start``. The errors are those
/// of a ``stream`` of the seed.
#[pyfunction]
pub fn issue<'py>(
    py: Python<'py>,
    truth: PyReadonlyArray1<'py, f64>,
    window: usize,
    start: usize,
    end: usize,
    origin: Option<usize>,
    how: IssueArgs,
    stream: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let truth = truth.as_slice()?;
    if start > end || end > truth.len() || window > truth.len() {
        return Err(PyValueError::new_err("steps outside the series"));
    }
    let (error, phi, growth, gain, offset, seed) = how;
    if !(-1.0..=1.0).contains(&phi) || growth.is_nan() || growth < 0.0 {
        return Err(PyValueError::new_err(
            "phi must be in [-1, 1] and growth non-negative",
        ));
    }
    let how = groups::Issue {
        error,
        phi,
        growth,
        gain,
        offset,
        seed: sub_seed(seed, stream),
    };
    let path = py.detach(|| groups::issue(truth, window, (start, end), origin, &how));
    Ok(PyArray1::from_vec(py, path))
}

/// Column-wise AR(1) of a row-major ``(T, m)`` array with initial state ``init``.
#[pyfunction]
pub fn ar_columns<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    m: usize,
    phi: f64,
    init: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut v = x.as_slice()?.to_vec();
    let init = init.as_slice()?.to_vec();
    if m == 0 {
        if !v.is_empty() {
            return Err(PyValueError::new_err(
                "m must be positive for a non-empty array",
            ));
        }
    } else if v.len() % m != 0 || init.len() != m {
        return Err(PyValueError::new_err(
            "x must be (T, m) row-major and init must have m entries",
        ));
    }
    py.detach(|| groups::ar_columns(&mut v, m, phi, &init));
    Ok(PyArray1::from_vec(py, v))
}

/// VAR recursion of a row-major ``(T, n)`` drive with ``p`` row-major ``(n, n)`` lag matrices.
#[pyfunction]
pub fn var_filter<'py>(
    py: Python<'py>,
    drive: PyReadonlyArray1<'py, f64>,
    n: usize,
    lags: PyReadonlyArray1<'py, f64>,
    p: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let drive = drive.as_slice()?.to_vec();
    let lags = lags.as_slice()?.to_vec();
    let lag_size = n.checked_mul(n).and_then(|nn| nn.checked_mul(p));
    if n == 0 || drive.len() % n != 0 || lag_size != Some(lags.len()) {
        return Err(PyValueError::new_err(
            "drive must be (T, n) and lags (p, n, n)",
        ));
    }
    let y = py.detach(|| groups::var_filter(&drive, n, &lags, p));
    Ok(PyArray1::from_vec(py, y))
}

/// The parameters one draw of a randomized template uses (for inspection).
///
/// Returns ``(scalar_params, array_params)`` after re-sampling the slots the
/// randomizer ``(kind, config, fixed)`` describes with the draw's ``seed``.
#[pyfunction]
pub fn sample_params<'py>(
    py: Python<'py>,
    gen_type: i32,
    scalar_params: PyReadonlyArray1<'py, f64>,
    array_params: &Bound<'py, PyList>,
    randomizer: &Bound<'py, PyAny>,
    seed: u64,
) -> PyResult<Bound<'py, PyTuple>> {
    let spec = groups::SeriesSpec {
        gen_type,
        scalar_params: scalar_params.as_slice()?.to_vec(),
        array_params: vec_f64(array_params)?,
        randomizer: extract_randomizer(randomizer)?,
        support: None,
    };
    let (sp, ap) = groups::draw_params(&spec, seed).map_err(PyValueError::new_err)?;
    let arrays = PyList::empty(py);
    for a in ap {
        arrays.append(PyArray1::from_vec(py, a))?;
    }
    PyTuple::new(
        py,
        [PyArray1::from_vec(py, sp).into_any(), arrays.into_any()],
    )
}

/// Register the `groups` submodule under `synforecast._lib`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "groups")?;
    m.add_function(wrap_pyfunction!(draw_series, &m)?)?;
    m.add_function(wrap_pyfunction!(compose_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(follow, &m)?)?;
    m.add_function(wrap_pyfunction!(linked_events, &m)?)?;
    m.add_function(wrap_pyfunction!(issue, &m)?)?;
    m.add_function(wrap_pyfunction!(ar_columns, &m)?)?;
    m.add_function(wrap_pyfunction!(var_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(sample_params, &m)?)?;
    parent.add_submodule(&m)?;
    parent
        .py()
        .import("sys")?
        .getattr("modules")?
        .set_item("synforecast._lib.groups", &m)?;
    Ok(())
}
