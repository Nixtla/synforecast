"""Regression targets: what a plan says about them, their native composition
and the ground truth it leaves in a recipe."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from synforecast._lib import groups as _rs_groups
from synforecast._numeric import MIN_STD
from synforecast.groups.base import _DRAW_ERRORS, _window_stats
from synforecast.groups.drivers import DriverScale
from synforecast.groups.mechanism import MechanismSpec, Plan
from synforecast.groups.sampling import Draft, follow_causes
from synforecast.groups.series import GeneratorSpec
from synforecast.groups.terms import _KIND_CODES, _RULE_KINDS, _TermPlan
from synforecast.support import REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior

_CALIBRATIONS = (
    "calibrated",
    "null",
    "nominal_effect",
    "nominal_base",
    "fixed",
    "unit",
)
_COMPOSITIONS = ("additive", "multiplicative")
# The share of its mean that is one unit of a ``relative`` driver, as
# RELATIVE_UNIT of rust/src/groups.rs
_RELATIVE_UNIT = 0.2


@dataclass(kw_only=True)
class ComposedPlan(Plan):
    """A plan whose target is a regression on the rows of its drivers."""

    terms: list[_TermPlan]
    # Of the target, in the units it is composed in
    support: Support = REAL
    # Of the target's draw
    target_seed: int = 0
    # Codes of the scale of every driver row; empty for raw values
    scales: list[int] = field(default_factory=list)
    persistence: float = 0.0
    target_ar: float = 0.0
    composition: int = 0
    share: float = 0.0
    log_std: float = 0.0
    # Hidden series that terms read, after the rows of all nodes
    modulators: list[tuple[GeneratorSpec, int]] = field(default_factory=list)

    def base_row(self, series: list[np.ndarray]) -> np.ndarray:
        """The target's base, given the drawn ``series``."""
        raise NotImplementedError

    def driver_rows(self, series: list[Any]) -> list[Any]:
        """The rows that the terms refer to."""
        raise NotImplementedError

    def channel_supports(
        self, target: Support, specs: Sequence[GeneratorSpec]
    ) -> list[Support]:
        """The supports of the target and of covariates drawn from ``specs``;
        forecasts have no grid."""
        return [
            target,
            *(
                spec.support.continuous if j in self.issued else spec.support
                for j, spec in enumerate(specs)
            ),
        ]


@dataclass
class Composed:
    """A composed target on the drawn steps, and the statistics behind it."""

    base: np.ndarray
    y: np.ndarray
    # What is observed: ``y`` on the grid of the support, or counts of it
    target: np.ndarray
    effect: np.ndarray
    cal_mean: np.ndarray
    cal_std: np.ndarray
    center: float
    scale: float
    calibration: str
    composition: str
    ok: bool
    realized: float
    unit_scale: float
    reference: list[float]
    # The factor between the expected count and ``y``, for counts
    factor: float | None = None
    # Steps from the start that statistics of the target may use
    window: int = 0
    # The ``target`` before it was emptied until its opening, if it was
    drawn: np.ndarray | None = None

    @property
    def expected(self) -> np.ndarray:
        """What the target is expected to be: ``y``, in counts if it is one."""
        return self.y if self.factor is None else self.y * self.factor

    def components(self, window: slice) -> dict[str, np.ndarray]:
        """The target's base and the applied effect on ``window``."""
        return {
            "base": self.base[window].copy(),
            "effect": self.effect[window].copy(),
        }


def compose(
    plans: Sequence[ComposedPlan],
    series: Sequence[list[Any]],
    seen: Sequence[dict[int, np.ndarray]] | None = None,
    *,
    burn_in: int,
    tail: int,
    calibrate: bool,
    workers: int,
) -> list[Composed]:
    """Compose every regression target in one native call. ``seen`` holds, by
    request, what a target that starts late sees instead of its ``series``."""
    if not plans:
        return []
    base, drivers, n_drivers, term_counts = [], [], [], []
    cols: dict[str, list] = defaultdict(list)
    per_group: dict[str, list] = defaultdict(list)
    seen = [{}] * len(plans) if seen is None else seen
    for plan, ser, late in zip(plans, series, seen, strict=True):
        base.append(plan.base_row(ser))
        rows = plan.driver_rows(ser)
        drivers += rows
        n_drivers.append(len(rows))
        term_counts.append(len(plan.terms))
        for t in plan.terms:
            cols["kind"].append(_KIND_CODES[t.kind])
            cols["driver"].append(t.driver)
            cols["partner"].append(-1 if t.partner is None else t.partner)
            cols["lag"].append(t.lag)
            cols["partner_lag"].append(t.partner_lag)
            cols["coef"].append(t.coef)
            cols["param"].append(np.nan if t.param is None else t.param)
            cols["adstock"].append(np.nan if t.adstock is None else t.adstock)
            cols["lead"].append(t.lead)
            cols["period"].append(np.nan if t.period is None else t.period)
            cols["modulator"].append(-1 if t.modulator is None else t.modulator)
            cols["depth"].append(t.depth)
            varies = t.event_effect or {"std": 0.0, "seed": 0}
            cols["event_std"].append(varies["std"])
            cols["event_seed"].append(varies["seed"])
            cols["backlog"].append(t.backlog)
        cols["scale"].extend(plan.scales or [0] * len(rows))
        changed = [late.get(request) for request in range(len(ser))]
        cols["seen"].extend(plan.driver_rows(changed) if late else [None] * len(rows))
        start = 0 if plan.opening is None else burn_in + plan.opening
        per_group["opening"].append(start)
        for key in ("persistence", "target_ar", "share", "log_std", "composition"):
            per_group[key].append(getattr(plan, key))
        per_group["support"].append(plan.support.native)
        per_group["seed"].append(plan.target_seed)
        per_group["bounded"].append(plan.bounded_steps)
        per_group["limit"].append(plan.limit)
    lens = [b.shape[0] for b in base]
    t_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    res = _rs_groups.compose_batch(
        np.concatenate(base),
        t_off,
        np.concatenate(drivers) if drivers else np.empty(0),
        np.asarray(n_drivers, dtype=np.int64),
        np.concatenate([[0], np.cumsum(term_counts)]).astype(np.int64),
        np.asarray(cols["kind"], dtype=np.uint8),
        np.asarray(cols["driver"], dtype=np.int64),
        np.asarray(cols["partner"], dtype=np.int64),
        np.asarray(cols["lag"], dtype=np.int64),
        np.asarray(cols["partner_lag"], dtype=np.int64),
        np.asarray(cols["coef"], dtype=np.float64),
        np.asarray(cols["param"], dtype=np.float64),
        np.asarray(cols["adstock"], dtype=np.float64),
        np.asarray(cols["lead"], dtype=np.int64),
        np.asarray(cols["period"], dtype=np.float64),
        np.asarray(cols["modulator"], dtype=np.int64),
        np.asarray(cols["depth"], dtype=np.float64),
        np.asarray(cols["event_std"], dtype=np.float64),
        np.asarray(cols["event_seed"], dtype=np.uint64),
        np.asarray(cols["backlog"], dtype=np.float64),
        np.asarray(cols["scale"], dtype=np.uint8),
        cols["seen"],
        np.asarray(per_group["opening"], dtype=np.int64),
        np.asarray(per_group["persistence"], dtype=np.float64),
        np.asarray(per_group["target_ar"], dtype=np.float64),
        np.asarray(per_group["composition"], dtype=np.int32),
        np.asarray(per_group["share"], dtype=np.float64),
        np.asarray(per_group["log_std"], dtype=np.float64),
        per_group["support"],
        np.asarray(per_group["seed"], dtype=np.uint64),
        np.asarray(per_group["bounded"], dtype=np.int64),
        np.full(len(plans), tail, dtype=np.int64),
        np.asarray(per_group["limit"], dtype=np.float64),
        burn_in,
        calibrate,
        workers,
    )
    (
        y,
        target,
        effect,
        cal_mean,
        cal_std,
        center,
        scale,
        calib,
        comp,
        ok,
        realized,
        unit_scale,
        reference,
    ) = res
    d_off = np.concatenate([[0], np.cumsum(n_drivers)])
    r_off = np.concatenate([[0], np.cumsum(term_counts)])
    out = []
    for j in range(len(plans)):
        out.append(
            Composed(
                base=base[j],
                y=y[t_off[j] : t_off[j + 1]],
                target=target[t_off[j] : t_off[j + 1]],
                effect=effect[t_off[j] : t_off[j + 1]],
                cal_mean=cal_mean[d_off[j] : d_off[j + 1]],
                cal_std=cal_std[d_off[j] : d_off[j + 1]],
                center=float(center[j]),
                scale=float(scale[j]),
                calibration=_CALIBRATIONS[int(calib[j])],
                composition=_COMPOSITIONS[int(comp[j])],
                ok=bool(ok[j]),
                realized=float(realized[j]),
                unit_scale=float(unit_scale[j]),
                reference=reference[r_off[j] : r_off[j + 1]].tolist(),
            )
        )
    return out


class ComposedSpec(MechanismSpec):
    """A mechanism whose target is a regression: composed natively from the
    ``base_row`` and ``driver_rows`` of a :class:`ComposedPlan`."""

    # Whether the strength of the effect is calibrated
    _calibrates: ClassVar[bool] = False

    def _observe(self, prior: GroupPrior, plan: Any, comp: Composed) -> str | None:
        """Complete the ``target`` of a composed regression as it is observed, or
        say why it cannot be."""
        return None

    def _draw(
        self, prior: GroupPrior, seed: int, plans: Sequence[Any], workers: int
    ) -> list[Draft]:
        """The series, the targets, and then the series that follow a target."""
        drafts = super()._draw(prior, seed, plans, workers)
        ready = [draft for draft in drafts if draft.error is None]
        composed = compose(
            [draft.plan for draft in ready],  # type: ignore[misc]
            [draft.series for draft in ready],
            [draft.seen for draft in ready],
            burn_in=prior.burn_in,
            tail=prior._tail,
            calibrate=self._calibrates,
            workers=workers,
        )
        for draft, comp in zip(ready, composed, strict=True):
            draft.composed = comp
            if not comp.ok:
                draft.error = "composed target not finite or too large"
                continue
            try:
                draft.error = self._observe(prior, draft.plan, comp)
            except _DRAW_ERRORS as exc:
                draft.error = f"target: {exc}"
        _draw_consequences(prior, ready, workers)
        return drafts


def _draw_consequences(
    prior: GroupPrior, drafts: Sequence[Draft], workers: int
) -> None:
    """Let the covariates that follow the target do so."""
    caused = [
        draft
        for draft in drafts
        if draft.error is None and draft.plan.graph and draft.plan.graph.downstream
    ]
    targets = []
    for draft in caused:
        assert draft.composed is not None
        # The steps that only leads read have no target
        stop = prior.burn_in + draft.plan.length
        # Scales come from the target as it was drawn, not from an empty history
        drawn = draft.composed.drawn
        target = np.array(draft.composed.target if drawn is None else drawn)
        target[stop:] = target[stop - 1]
        targets.append(target)
        plan = draft.plan
        assert isinstance(plan, ComposedPlan)
        if plan.opening is not None and plan.support.low == 0:
            # Nothing follows what was never sold
            draft.seen[0] = target.copy()
            draft.seen[0][: prior.burn_in + plan.opening] = 0.0
    follow_causes(prior, caused, workers, targets)
    for draft in caused:
        draft.seen.pop(0, None)
        graph, comp = draft.plan.graph, draft.composed
        assert graph is not None and comp is not None
        for node in graph.downstream:
            scale = graph.drivers[node].scale
            stats = _calibration(draft.series[node], prior.burn_in, scale)
            comp.cal_mean[node - 1], comp.cal_std[node - 1] = stats


def _calibration(
    x: np.ndarray, burn_in: int, scale: DriverScale
) -> tuple[float, float]:
    """What a driver row is centered on and divided by, as in the native
    composition."""
    if scale == "unit":
        return 0.0, 1.0
    mean, std = _window_stats(x, burn_in)
    if scale == "relative":
        std = _RELATIVE_UNIT * abs(mean)
        std = std if std >= MIN_STD else 1.0
    return mean, std


def _term_records(
    plan: ComposedPlan, comp: Composed, positions: list[int], offset: int
) -> list[dict[str, Any]]:
    """Recipe entries for terms whose drivers are recipe channels
    ``offset + driver``."""
    out = []
    n_drivers = len(positions) - offset
    first_modulator = len(comp.cal_mean) - len(plan.modulators)

    def window_stats(row: int) -> dict[str, float]:
        return {
            "calibration_mean": float(comp.cal_mean[row]),
            "calibration_std": float(comp.cal_std[row]),
        }

    for term, reference in zip(plan.terms, comp.reference, strict=True):
        partner = term.partner
        shown = term.driver < n_drivers
        entry: dict[str, Any] = {
            "kind": term.kind,
            "driver": offset + term.driver if shown else None,
            "partner": None if partner is None else offset + partner,
            "lag": term.lag,
            "partner_lag": term.partner_lag,
            "coef": term.coef,
            "param": term.param,
            "adstock": term.adstock,
            "driver_channel": positions[offset + term.driver] if shown else None,
            "partner_channel": None if partner is None else positions[offset + partner],
        }
        if not shown:
            index = term.driver - n_drivers
            assert plan.graph is not None
            scale = plan.graph.drivers[1 + term.driver].scale
            entry["source"] = {
                "hidden": index,
                **window_stats(term.driver),
                **({"scale": scale} if scale != "window" else {}),
            }
        if term.lead:
            entry["lead"] = term.lead
        if term.period is not None:
            entry["period"] = term.period
        if term.modulator is not None:
            spec, seed = plan.modulators[term.modulator - first_modulator]
            entry["modulator"] = {
                "spec": spec.describe(),
                "seed": seed,
                "depth": term.depth,
                **window_stats(term.modulator),
            }
        if term.event_effect is not None:
            entry["event_effect"] = term.event_effect
        if term.backlog:
            entry["backlog"] = term.backlog
        if term.kind in _RULE_KINDS:
            # A capacity without a usable level on the calibration window is off
            entry["reference"] = reference if np.isfinite(reference) else None
        out.append(entry)
    return out
