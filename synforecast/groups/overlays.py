from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from synforecast._numeric import MAX_ABS
from synforecast.groups.base import _ok, _Stream

if TYPE_CHECKING:
    from synforecast.groups.mechanism import Plan
    from synforecast.groups.prior import GroupPrior

# Stream tags: group overlays draw from (seed, group_id, attempt, _OVERLAY_STREAM, ...), observation plans from (seed, group_id, _OBSERVATION_STREAM)
_OVERLAY_STREAM = 0x6F76
# Sub-streams of one channel's local overlays, as pretraining_pool's (overlay_seed, index[, stream])
_LOCAL_CALENDAR, _LOCAL_OBSERVABILITY, _LOCAL_SEEDS = 1, 2, 3


class GroupOverlaySpec(BaseModel):
    """Overlays on the channels of every group: shared events and local effects.

    A group draws, from its own overlay streams of ``(seed, group_id,
    attempt)``:

    - **shared events** (probability ``shared_rate``): one event schedule,
      changepoints and/or anomalies drawn as :func:`~synforecast.presets.pretraining_overlays`
      draws them (conditioned on drawing at least one of the two), with one
      set of overlay seeds. Event locations and kinds depend only on those
      seeds and the length, so they coincide on every selected channel. Each
      selected channel gets the event's change, sized on its own scale
      (relative magnitudes) and multiplied by its own factor
      ``sign * U(shared_scale)`` with a random sign: common shocks;
    - **local overlays**, independently per emitted channel: with probability
      ``local_rate`` the changepoints, anomalies and missing values of a
      :func:`~synforecast.presets.pretraining_overlays` draw (its innovation
      settings do not apply to an already drawn series); with probability
      ``observability_rate`` the draw is replaced by an
      :func:`~synforecast.presets.observability_overlays` draw (periods up to
      a third of the length, between 12 and 720 steps); with probability
      ``calendar_rate`` a :func:`~synforecast.presets.calendar_overlays`
      calendar is added. Each draw has its own stream, as in
      :func:`~synforecast.presets.pretraining_pool`, so a rate of 0 leaves
      the other draws unchanged.

    ``apply_to='emitted'`` applies shared events to the emitted channels after
    composition. ``apply_to='drivers'`` applies them to the latent series
    before composition (regression and fixed regression: the target's base
    and its drivers; coupled: every base series), on the emitted window
    only, so calibration on the burn-in is untouched and the target inherits
    driver events through its edge functions. Local overlays always apply to
    the emitted channels, after shared events. Recipes record the drawn
    configurations, seeds, factors and event indices; :meth:`GroupPrior.replay`
    rebuilds them exactly. Regression ``components`` describe the composition
    before overlays.

    Overlaid channels keep the support of their :class:`GeneratorSpec`: values
    go to the nearest one in it, so a recorded change below half a grid step
    leaves no trace.

    Args:
        sampler (str): Overlay distribution; 'pretraining' (default).
        shared_rate (float): Probability that a group has shared events
            (default: 0.3).
        shared_channels (str): Channels that receive shared events: 'all',
            'target_and_informative' (targets and informative drivers; every
            channel of coupled and VARX groups) or 'covariates'
            (default: 'all').
        shared_scale (tuple[float, float]): Range of the per-channel factor
            of the shared change (default: (0.5, 1.5)).
        local_rate (float): Probability that a channel draws local
            changepoints, anomalies and missing values (default: 0.3).
        calendar_rate (float): Probability that a channel gets a calendar;
            cycles that cannot show at the prior's frequency are skipped
            (default: 0.0).
        observability_rate (float): Probability that a channel's local draw
            is an observability configuration (default: 0.0).
        apply_to (str): 'emitted' or 'drivers' (default: 'emitted').
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    sampler: Literal["pretraining"] = "pretraining"
    shared_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    shared_channels: Literal["all", "target_and_informative", "covariates"] = "all"
    shared_scale: tuple[float, float] = (0.5, 1.5)
    local_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    calendar_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    observability_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    apply_to: Literal["emitted", "drivers"] = "emitted"

    @model_validator(mode="after")
    def _check(self) -> GroupOverlaySpec:
        lo, hi = self.shared_scale
        if not 0.0 <= lo <= hi:
            raise ValueError("shared_scale must satisfy 0 <= low <= high")
        return self


def _receives(kind: str, channels: str) -> bool:
    if kind == "hidden":
        return False
    if channels == "all":
        return True
    if channels == "covariates":
        return kind != "target"
    return kind in ("target", "informative")


def _local_overlay(
    spec: GroupOverlaySpec, seed: int, plan: Plan, channel: int, length: int
) -> tuple[Any, list[int]]:
    """One channel's local overlay configuration and seeds, from its own
    streams (as pretraining_pool draws an entry's overlays)."""
    from synforecast.overlays import OverlayConfig
    from synforecast.presets import (
        calendar_overlays,
        observability_overlays,
        pretraining_overlays,
    )

    key = [seed, plan.group_id, plan.attempt, _OVERLAY_STREAM, 1 + channel]
    config = OverlayConfig()
    rng = np.random.default_rng(key)
    if rng.random() < spec.local_rate:
        drawn = pretraining_overlays(rng).get("overlays")
        if drawn is not None:
            config = drawn
    if spec.observability_rate > 0:
        rng = np.random.default_rng([*key, _LOCAL_OBSERVABILITY])
        if rng.random() < spec.observability_rate:
            config = observability_overlays(rng, min(720, max(12, length // 3)))
    if spec.calendar_rate > 0:
        rng = np.random.default_rng([*key, _LOCAL_CALENDAR])
        if rng.random() < spec.calendar_rate:
            config = config.model_copy(update={"calendar": calendar_overlays(rng)})
    if not config.active:
        return config, []
    return config, _Stream(*key, _LOCAL_SEEDS).seeds(3)


def _shared_overlay(
    spec: GroupOverlaySpec, seed: int, plan: Plan, n_items: int
) -> dict | None:
    """The group's shared event schedule, seeds and per-item factors, or None."""
    from synforecast.overlays import OverlayConfig
    from synforecast.presets import pretraining_overlays

    rng = np.random.default_rng([seed, plan.group_id, plan.attempt, _OVERLAY_STREAM, 0])
    if rng.random() >= spec.shared_rate:
        return None
    while True:
        drawn = pretraining_overlays(rng).get("overlays")
        if drawn is not None and (
            drawn.changepoints is not None or drawn.anomalies is not None
        ):
            break
    config = OverlayConfig(changepoints=drawn.changepoints, anomalies=drawn.anomalies)
    seeds = rng.integers(0, 2**63, size=3).tolist()
    lo, hi = spec.shared_scale
    scales = [
        (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(lo, hi))
        for _ in range(n_items)
    ]
    return {"config": config, "seeds": seeds, "scales": scales}


def _overlay_plan(prior: GroupPrior, config: Any, length: int) -> Any:
    from synforecast.overlays import native_plan

    return native_plan(
        config,
        prior.freq,
        pd.Timestamp(prior.start_datetime),
        prior._timestamps(length),
        length,
    )


def _apply_shared(
    prior: GroupPrior,
    values: list[np.ndarray],
    selected: list[int],
    shared: dict,
    length: int,
) -> tuple[list[np.ndarray], dict]:
    """Add the shared change to the emitted window of every selected series
    (steps past it, read by leads, keep the last change), scaled by its
    factor."""
    from synforecast.overlays import apply_plan

    plan = _overlay_plan(prior, shared["config"], length)
    out = list(values)
    indices: dict[str, np.ndarray] = {}
    for i in selected:
        series = np.asarray(values[i], dtype=np.float64)
        stop = series.shape[0] - (prior._tail if series.shape[0] > length else 0)
        window = series[stop - length : stop]
        moved, indices = apply_plan(window, plan, shared["seeds"])
        new = series.copy()
        new[stop - length : stop] = window + shared["scales"][i] * (moved - window)
        if stop < series.shape[0]:
            new[stop:] += new[stop - 1] - window[-1]
        out[i] = new
    record = {
        "config": shared["config"].model_dump(mode="json", exclude_none=True),
        "seeds": shared["seeds"],
        "items": selected,
        "scales": [shared["scales"][i] for i in selected],
        "changepoints": [int(x) for x in indices.get("changepoints", [])],
        "anomalies": [int(x) for x in indices.get("anomalies", [])],
    }
    return out, record


def overlay_latent(
    prior: GroupPrior, seed: int, plan: Plan, series: list[Any]
) -> list[Any] | str:
    """Shared events on the latent series before composition
    (``apply_to='drivers'``), on the emitted window only."""
    spec = prior.overlays
    assert spec is not None
    kinds = prior.mechanism._request_kinds(plan)
    shared = _shared_overlay(spec, seed, plan, len(kinds))
    if shared is None:
        return series
    selected = [i for i, k in enumerate(kinds) if _receives(k, spec.shared_channels)]
    out, record = _apply_shared(prior, series, selected, shared, plan.length)
    record["items_are"] = "latent requests"
    if not all(
        _ok(out[i], plan.limit if i in plan.given else MAX_ABS) for i in selected
    ):
        return "overlaid latent series not finite or too large"
    for i in selected:
        # A given base replaces the draw its request describes
        if i in plan.given:
            known = slice(plan.bounded_steps)
            out[i][known] = plan.support.project(out[i][known])
        else:
            out[i] = plan.requests[i][0].support.project(out[i])
    plan.shared_overlay = record
    return out


def overlay_emitted(
    prior: GroupPrior,
    seed: int,
    plan: Plan,
    channels: np.ndarray,
    roles: tuple[str, ...],
) -> tuple[np.ndarray, dict] | str:
    """Shared events (``apply_to='emitted'``) and local overlays on the
    emitted channels; returns the channels and the overlay record."""
    from synforecast.overlays import apply_plan

    spec = prior.overlays
    assert spec is not None
    n, length = channels.shape
    rows = [np.asarray(channels[c], dtype=np.float64) for c in range(n)]
    record: dict[str, Any] = {
        "spec": spec.model_dump(mode="json"),
        "shared": plan.shared_overlay,
        "local": [],
    }
    if spec.apply_to == "emitted":
        shared = _shared_overlay(spec, seed, plan, n)
        if shared is not None:
            kinds = prior.mechanism._channel_kinds(plan, roles)
            selected = [
                c for c in range(n) if _receives(kinds[c], spec.shared_channels)
            ]
            rows, record["shared"] = _apply_shared(
                prior, rows, selected, shared, length
            )
            record["shared"]["items_are"] = "emitted channels"
    for c in range(n):
        config, seeds = _local_overlay(spec, seed, plan, c, length)
        if not config.active:
            continue
        rows[c], indices = apply_plan(
            rows[c], _overlay_plan(prior, config, length), seeds
        )
        record["local"].append(
            {
                "channel": c,
                "config": config.model_dump(mode="json", exclude_none=True),
                "seeds": seeds,
                "changepoints": [int(x) for x in indices["changepoints"]],
                "anomalies": [int(x) for x in indices["anomalies"]],
                "missing": int(indices["missing"].size),
            }
        )
    out = np.stack(rows)
    # Missing values are fine, but not a channel without any other
    if np.isnan(out).all(axis=1).any() or (np.abs(out) >= plan.limits).any():
        return "overlaid channels not finite or too large"
    return out, record
