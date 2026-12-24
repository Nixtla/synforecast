"""Draw the series of planned groups in batches, and compose their targets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from synforecast._lib import groups as _rs_groups
from synforecast.groups.base import _DRAW_ERRORS, _ok, _window_stats
from synforecast.groups.compose import Composed, compose
from synforecast.groups.mechanism import Plan
from synforecast.groups.overlays import overlay_latent
from synforecast.groups.series import _native_params

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior

# A plan's index and one of its requests
_Slot = tuple[int, int]


@dataclass
class Draft:
    """A planned group with what has been drawn of it so far."""

    plan: Plan
    series: list[Any] = field(default_factory=list)
    # Whether the generator of a series returned its noise fallback
    fallbacks: list[bool] = field(default_factory=list)
    composed: Composed | None = None
    # Why the group cannot be completed
    error: str | None = None


def draw_groups(
    prior: GroupPrior, seed: int, plans: Sequence[Plan], workers: int
) -> list[Draft]:
    """Every series the plans request, and the targets of regressions."""
    drafts = draw_plans(prior, plans, workers)
    mech = prior.mechanism
    if prior.overlays is not None and prior.overlays.apply_to == "drivers":
        for draft in drafts:
            if draft.error is None:
                try:
                    latent = overlay_latent(prior, seed, draft.plan, draft.series)
                except _DRAW_ERRORS as exc:
                    latent = f"overlays: {exc}"
                if isinstance(latent, str):
                    draft.error = latent
                else:
                    draft.series = latent
    if not mech._composes:
        return drafts
    ready = [draft for draft in drafts if draft.error is None]
    composed = compose(
        [draft.plan for draft in ready],  # type: ignore[misc]
        [draft.series for draft in ready],
        burn_in=prior.burn_in,
        tail=prior._tail,
        calibrate=mech._calibrates,
        workers=workers,
    )
    for draft, comp in zip(ready, composed, strict=True):
        draft.composed = comp
        if not comp.ok:
            draft.error = "composed target not finite or too large"
            continue
        try:
            draft.error = mech._observe(prior, draft.plan, comp)
        except _DRAW_ERRORS as exc:
            draft.error = f"target: {exc}"
    if any(draft.plan.downstream for draft in ready):
        _draw_consequences(prior, drafts, workers)
    return drafts


def draw_plans(prior: GroupPrior, plans: Sequence[Plan], workers: int) -> list[Draft]:
    """Draw every series every plan requests, those that follow another one
    after it. Those that follow the target are drawn on their own here."""
    drafts = [
        Draft(plan, [None] * len(plan.requests), [False] * len(plan.requests))
        for plan in plans
    ]
    first: list[_Slot] = []
    for i, plan in enumerate(plans):
        for request, (spec, _) in enumerate(plan.requests):
            if request in plan.given:
                drafts[i].series[request] = plan.given[request]
            elif (
                request not in plan.links
                or request in plan.downstream
                or not spec.joins_events
            ):
                first.append((i, request))
    _draw_requests(prior, drafts, first, workers)
    links = [plan.links.keys() - plan.downstream for plan in plans]
    _follow(prior, drafts, links, workers)
    return drafts


def _draw_consequences(prior: GroupPrior, drafts: list[Draft], workers: int) -> None:
    """Let the covariates that follow the target do so."""
    bases = [draft.series[0] for draft in drafts]
    for draft in drafts:
        plan, comp = draft.plan, draft.composed
        if plan.downstream and draft.error is None:
            assert comp is not None
            # The steps that only leads read have no target
            stop = prior.burn_in + plan.length
            target = np.array(comp.target)
            target[stop:] = target[stop - 1]
            draft.series[0] = target
    _follow(prior, drafts, [draft.plan.downstream for draft in drafts], workers)
    for draft, base in zip(drafts, bases, strict=True):
        draft.series[0] = base
        comp = draft.composed
        if draft.error is None and comp is not None:
            for request in draft.plan.downstream:
                stats = _window_stats(draft.series[request], prior.burn_in)
                comp.cal_mean[request - 1], comp.cal_std[request - 1] = stats


def _follow(
    prior: GroupPrior,
    drafts: list[Draft],
    links: Sequence[Iterable[int]],
    workers: int,
) -> None:
    """Let the requests in ``links``, per plan, follow their causes, each after
    the ones it follows."""
    waves: dict[int, list[_Slot]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        if chosen := set(links[i]):
            for request, depth in draft.plan.depths().items():
                if request in chosen:
                    waves[depth].append((i, request))
    for depth in sorted(waves):
        paths: list[_Slot] = []
        followers: list[tuple] = []
        flags: list[_Slot] = []
        events: list[tuple] = []
        for i, request in waves[depth]:
            draft = drafts[i]
            if draft.error is not None:
                continue
            plan, series = draft.plan, draft.series
            link, spec = plan.links[request], plan.requests[request][0]
            # Nothing before the origin depends on what comes after it
            known = plan.total if plan.origin is None else prior.burn_in + plan.origin
            causes = link.native(series)
            if spec.joins_events:
                flags.append((i, request))
                events.append((causes, plan.total, known))
            else:
                paths.append((i, request))
                followers.append(
                    (series[request], causes, link.share, known, spec.support.native)
                )
        if paths:
            followed = _rs_groups.follow(followers, workers)
            for (i, request), path in zip(paths, followed, strict=True):
                if path is None:
                    drafts[i].error = "linked series not finite or too large"
                else:
                    drafts[i].series[request] = path
        if flags:
            active = _rs_groups.linked_events(events, workers)
            joined: dict[_Slot, tuple[np.ndarray, float]] = {}
            start = 0
            for slot, (_, total, _) in zip(flags, events, strict=True):
                share = drafts[slot[0]].plan.links[slot[1]].share
                joined[slot] = (active[start : start + total], share)
                start += total
            _draw_requests(prior, drafts, flags, workers, joined)


def _draw_requests(
    prior: GroupPrior,
    drafts: list[Draft],
    requests: list[_Slot],
    workers: int,
    events: dict[_Slot, tuple[np.ndarray, float]] | None = None,
) -> None:
    """Draw the ``requests``, native ones in one call. With ``events``, each
    takes part in a share of its own."""
    gen_types: list[int] = []
    scalars: list[np.ndarray] = []
    arrays: list[list[np.ndarray]] = []
    randomizers: list[tuple | None] = []
    supports: list[tuple[float, float, float]] = []
    table: dict[str, int] = {}
    native_idx: list[int] = []
    native_len: list[int] = []
    native_seed: list[int] = []
    slots: list[_Slot] = []

    for i, request in requests:
        draft = drafts[i]
        if draft.error is not None:
            continue
        total = draft.plan.total
        spec, seed = draft.plan.requests[request]
        source = prior._source(spec)
        try:
            if source.mode == "python":
                path = spec.draw(total, prior.freq, seed)
                if not _ok(path):
                    raise ValueError("series not finite or too large")
                draft.series[request] = spec.support.project(path)
                continue
            if source.mode in ("batch", "randomized"):
                k = table.get(spec._key)
                if k is None:
                    k = table[spec._key] = len(gen_types)
                    gen_types.append(source.gen_type)
                    scalars.append(source.scalar)
                    arrays.append(list(source.arrays))
                    randomizers.append(source.randomizer)
                    supports.append(spec.support.native)
            else:
                scalar, arr = _native_params(spec.build(total, prior.freq, seed))
                k = len(gen_types)
                gen_types.append(source.gen_type)
                scalars.append(scalar)
                arrays.append(list(arr))
                randomizers.append(None)
                supports.append(spec.support.native)
        except _DRAW_ERRORS as exc:
            draft.error = f"{spec.name}: {exc}"
            continue
        native_idx.append(k)
        native_len.append(total)
        native_seed.append(seed)
        slots.append((i, request))

    if slots:
        joined = None
        if events is not None:
            active, shares = zip(*(events[slot] for slot in slots), strict=True)
            joined = np.concatenate(active), np.asarray(shares, dtype=np.float64)
        values, status, messages = _rs_groups.draw_series(
            np.asarray(gen_types, dtype=np.int32),
            scalars,
            arrays,
            np.asarray(native_idx, dtype=np.uint32),
            np.asarray(native_len, dtype=np.int64),
            np.asarray(native_seed, dtype=np.uint64),
            workers,
            randomizers,
            joined,
            supports,
        )
        start = 0
        for (i, request), length, code, message in zip(
            slots, native_len, status.tolist(), messages, strict=True
        ):
            draft = drafts[i]
            draft.series[request] = values[start : start + length]
            draft.fallbacks[request] = code == 1
            start += length
            if code == 2 and draft.error is None:
                draft.error = f"{draft.plan.requests[request][0].name}: {message}"
