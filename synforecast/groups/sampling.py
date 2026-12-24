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
    # For a target that starts late: the paths as they were drawn, which set every
    # scale; those of followers before they followed; and, for requests that are
    # at rest until the opening or follow one that is, what responds to them sees
    drawn: dict[int, np.ndarray] = field(default_factory=dict)
    own: dict[int, np.ndarray] = field(default_factory=dict)
    seen: dict[int, np.ndarray] = field(default_factory=dict)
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
                    _overlay_seen(prior, draft)
    if not mech._composes:
        return drafts
    ready = [draft for draft in drafts if draft.error is None]
    composed = compose(
        [draft.plan for draft in ready],  # type: ignore[misc]
        [draft.series for draft in ready],
        [draft.seen for draft in ready],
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
            if plan.opening is not None and plan.support.low == 0:
                # Nothing follows what was never sold
                draft.seen[0] = target.copy()
                draft.seen[0][: prior.burn_in + plan.opening] = 0.0
    _follow(prior, drafts, [draft.plan.downstream for draft in drafts], workers)
    for draft, base in zip(drafts, bases, strict=True):
        draft.series[0] = base
        draft.seen.pop(0, None)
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
    the ones it follows. With a target that starts late they do so twice: as they
    are drawn, for every scale, and with what rests until the opening at rest."""
    waves: dict[int, list[_Slot]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        if chosen := set(links[i]):
            for request, depth in draft.plan.depths().items():
                if request in chosen:
                    waves[depth].append((i, request))
    for depth in sorted(waves):
        _follow_causes(prior, drafts, waves[depth], workers)
    late = [d for d in drafts if d.plan.opening is not None and d.error is None]
    for draft in late:
        for request in draft.plan.rests.keys() - draft.plan.links.keys():
            if request not in draft.seen:
                _rest(prior, draft, request)
    for depth in sorted(waves):
        slots = [slot for slot in waves[depth] if _follows_late(drafts[slot[0]], slot)]
        _follow_causes(prior, drafts, slots, workers, late=True)
        for i, request in waves[depth]:
            if request in drafts[i].plan.rests and drafts[i].error is None:
                _rest(prior, drafts[i], request)
    b = prior.burn_in
    for draft in late:
        if draft.error is not None:
            continue
        for request in draft.seen.keys() - draft.drawn.keys() - {0}:
            # The calibration window as it was drawn, and then what is seen
            path = draft.drawn[request] = draft.series[request]
            merged = np.concatenate([path[:b], draft.seen[request][b:]])
            draft.series[request] = merged


def _follows_late(draft: Draft, slot: _Slot) -> bool:
    """Whether a request follows one that is not seen as it was drawn."""
    return any(c.parent in draft.seen for c in draft.plan.links[slot[1]].causes)


def _rest(prior: GroupPrior, draft: Draft, request: int) -> None:
    """Let the request be at rest until the opening for whatever responds to
    it."""
    plan, drawn = draft.plan, draft.series[request]
    assert plan.opening is not None
    b, value = prior.burn_in, plan.rests[request]
    path = np.array(draft.seen.get(request, drawn))
    path[: b + plan.opening] = drawn[:b].mean() if value is None else value
    draft.seen[request] = path


def _overlay_seen(prior: GroupPrior, draft: Draft) -> None:
    """Add shared events, which changed the series, to what is seen of them."""
    plan, b = draft.plan, prior.burn_in
    for request, path in draft.seen.items():
        changed = np.concatenate([path[:b], draft.series[request][b:]])
        if request in plan.rests:
            assert plan.opening is not None
            changed[: b + plan.opening] = path[0]
        draft.seen[request] = changed


def _follow_causes(
    prior: GroupPrior,
    drafts: list[Draft],
    slots: Iterable[_Slot],
    workers: int,
    late: bool = False,
) -> None:
    """Let requests whose causes are complete follow them; with ``late``, as
    these are seen, which gives what is seen of the requests."""
    paths: list[_Slot] = []
    followers: list[tuple] = []
    flags: list[_Slot] = []
    events: list[tuple] = []
    for i, request in slots:
        draft = drafts[i]
        if draft.error is not None:
            continue
        plan = draft.plan
        link, spec = plan.links[request], plan.requests[request][0]
        # Nothing before the origin depends on what comes after it
        known = plan.total if plan.origin is None else prior.burn_in + plan.origin
        series = draft.series
        if draft.drawn:
            series = [draft.drawn.get(r, x) for r, x in enumerate(series)]
        causes = link.native(series, draft.seen if late else None)
        if spec.joins_events:
            flags.append((i, request))
            events.append((causes, plan.total, known))
        else:
            if plan.opening is not None and not late:
                draft.own[request] = series[request]
            own = draft.own[request] if late else series[request]
            paths.append((i, request))
            followers.append((own, causes, link.share, known, spec.support.native))
    if paths:
        followed = _rs_groups.follow(followers, workers)
        for (i, request), path in zip(paths, followed, strict=True):
            if path is None:
                drafts[i].error = "linked series not finite or too large"
            elif late:
                drafts[i].seen[request] = path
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
        first = [(drafts[i].series[r], drafts[i].fallbacks[r]) for i, r in flags]
        _draw_requests(prior, drafts, flags, workers, joined)
        if late:
            for (i, request), (path, fallback) in zip(flags, first, strict=True):
                draft = drafts[i]
                draft.seen[request], draft.series[request] = draft.series[request], path
                draft.fallbacks[request] |= fallback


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
