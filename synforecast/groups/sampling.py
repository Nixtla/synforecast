"""Draw the series of planned groups in batches."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from synforecast._lib import groups as _rs_groups
from synforecast.groups.base import _DRAW_ERRORS, _ok
from synforecast.groups.overlays import overlay_latent
from synforecast.groups.series import _PROMOTIONS, _native_params
from synforecast.support import BINARY

if TYPE_CHECKING:
    from synforecast.groups.compose import Composed
    from synforecast.groups.mechanism import Plan
    from synforecast.groups.prior import GroupPrior

# A plan's index and one of its requests
_Slot = tuple[int, int]
# Zero is a usual value of a series whose mean is at most this many stds above it
_USUAL_STDS = 3.0


@dataclass
class Draft:
    """A planned group with what has been drawn of it so far."""

    plan: Plan
    series: list[Any] = field(default_factory=list)
    # Whether the generator of a series returned its noise fallback
    fallbacks: list[bool] = field(default_factory=list)
    # 1 during the promotions of a price that others take part in, else 0
    promotions: dict[int, np.ndarray] = field(default_factory=dict)
    # The target of a regression
    composed: Composed | None = None
    # For a target that starts late: the paths as they were drawn, which set every
    # scale; those of followers before they followed; and, for requests that are
    # at rest until the opening or follow one that is, what responds to them sees
    drawn: dict[int, np.ndarray] = field(default_factory=dict)
    own: dict[int, np.ndarray] = field(default_factory=dict)
    seen: dict[int, np.ndarray] = field(default_factory=dict)
    # The same of the promotions
    seen_promotions: dict[int, np.ndarray] = field(default_factory=dict)
    # Why the group cannot be completed
    error: str | None = None


def draw_plans(prior: GroupPrior, plans: Sequence[Plan], workers: int) -> list[Draft]:
    """Draw every series every plan requests, those that follow another one
    after it. Those that follow the target are drawn on their own here."""
    drafts = [
        Draft(plan, [None] * len(plan.requests), [False] * len(plan.requests))
        for plan in plans
    ]
    first: list[_Slot] = []
    for i, plan in enumerate(plans):
        graph = plan.graph
        # Events that follow others are drawn once those are known
        later = graph.links.keys() - graph.downstream if graph else ()
        for request, (spec, _) in enumerate(plan.requests):
            if request in plan.given:
                drafts[i].series[request] = plan.given[request]
            elif request not in later or not spec.joins_events:
                first.append((i, request))
    _draw_requests(prior, drafts, first, workers)
    follow_causes(prior, drafts, workers)
    return drafts


def overlay_drafts(prior: GroupPrior, seed: int, drafts: Sequence[Draft]) -> None:
    """Add shared events to the drawn series, if the prior has them there."""
    if prior.overlays is None or prior.overlays.apply_to != "drivers":
        return
    for draft in drafts:
        if draft.error is not None:
            continue
        try:
            latent = overlay_latent(prior, seed, draft.plan, draft.series)
        except _DRAW_ERRORS as exc:
            latent = f"overlays: {exc}"
        if isinstance(latent, str):
            draft.error = latent
        else:
            draft.series = latent
            _overlay_seen(prior, draft)


def follow_causes(
    prior: GroupPrior,
    drafts: Sequence[Draft],
    workers: int,
    targets: Sequence[np.ndarray | None] | None = None,
) -> None:
    """Let the series that follow others do so, each after the ones it follows.
    With ``targets``, those of the groups as they are observed, it is the turn of
    the series that follow the target; without, of all others. With a target that
    starts late they do so twice: as they are drawn, for every scale, and with what
    rests until the opening at rest."""
    waves: dict[int, list[_Slot]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        graph = draft.plan.graph
        if graph is not None and draft.error is None:
            for node, depth in graph.depth.items():
                if (node in graph.downstream) == (targets is not None):
                    waves[depth].append((i, node))
    for depth in sorted(waves):
        _follow_wave(prior, drafts, waves[depth], workers, targets)
    late = [d for d in drafts if d.plan.opening is not None and d.error is None]
    for draft in late:
        assert draft.plan.graph is not None
        for request in draft.plan.rests.keys() - draft.plan.graph.links.keys():
            if request not in draft.seen:
                _rest(prior, draft, request)
    for depth in sorted(waves):
        slots = [slot for slot in waves[depth] if _follows_late(drafts[slot[0]], slot)]
        _follow_wave(prior, drafts, slots, workers, targets, late=True)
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
    graph = draft.plan.graph
    assert graph is not None
    return any(c.parent in draft.seen for c in graph.links[slot[1]].causes)


def _rest(prior: GroupPrior, draft: Draft, request: int) -> None:
    """Let the request be at rest until the opening for whatever responds to
    it."""
    plan, drawn = draft.plan, draft.series[request]
    assert plan.opening is not None
    b, rest = prior.burn_in, plan.rests[request]
    mean, std = drawn[:b].mean(), drawn[:b].std()
    at_zero = rest == "zero" or (rest == "usual" and mean <= _USUAL_STDS * std)
    path = np.array(draft.seen.get(request, drawn))
    path[: b + plan.opening] = 0.0 if at_zero else mean
    draft.seen[request] = path
    if request in draft.promotions:
        drawn = draft.promotions[request]
        path = np.array(draft.seen_promotions.get(request, drawn))
        path[: b + plan.opening] = 0.0
        draft.seen_promotions[request] = path


def _overlay_seen(prior: GroupPrior, draft: Draft) -> None:
    """Add shared events, which changed the series, to what is seen of them."""
    plan, b = draft.plan, prior.burn_in
    for request, path in draft.seen.items():
        changed = np.concatenate([path[:b], draft.series[request][b:]])
        if request in plan.rests:
            assert plan.opening is not None
            changed[: b + plan.opening] = path[0]
        draft.seen[request] = changed


def _follow_wave(
    prior: GroupPrior,
    drafts: Sequence[Draft],
    slots: Sequence[_Slot],
    workers: int,
    targets: Sequence[np.ndarray | None] | None,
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
        plan = draft.plan
        if draft.error is not None or plan.graph is None:
            continue
        link, spec = plan.graph.links[request], plan.requests[request][0]
        # Nothing before the origin depends on what comes after it
        known = plan.total if plan.origin is None else prior.burn_in + plan.origin
        series = draft.series
        if draft.drawn:
            series = [draft.drawn.get(r, x) for r, x in enumerate(series)]
        target = None if targets is None else targets[i]
        seen: tuple = ()
        if late:
            assert plan.opening is not None
            # The target rests too, if something else is seen of it
            resting = draft.seen.keys() & {*plan.rests, 0}
            rests = dict.fromkeys(resting, prior.burn_in + plan.opening)
            seen = (draft.seen, draft.seen_promotions, rests)
        causes = link.native(series, draft.promotions, target, *seen)
        if spec.joins_events:
            flags.append((i, request))
            events.append((causes, plan.total, known, link.share))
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
        active = _rs_groups.linked_events([e[:3] for e in events], workers)
        joined: dict[_Slot, tuple[np.ndarray, float]] = {}
        start = 0
        for slot, (_, total, _, share) in zip(flags, events, strict=True):
            joined[slot] = (active[start : start + total], share)
            start += total
        first = [
            (d.series[r], d.promotions.get(r), d.fallbacks[r])
            for d, r in ((drafts[i], request) for i, request in flags)
        ]
        _draw_requests(prior, drafts, flags, workers, joined)
        if late:
            for (i, request), (path, promotions, fallback) in zip(
                flags, first, strict=True
            ):
                draft = drafts[i]
                draft.seen[request], draft.series[request] = draft.series[request], path
                draft.fallbacks[request] |= fallback
                if promotions is not None:
                    draft.seen_promotions[request] = draft.promotions[request]
                    draft.promotions[request] = promotions


def _draw_requests(
    prior: GroupPrior,
    drafts: Sequence[Draft],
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
    # Whether a draw is that of the promotions of a price, not of the price
    promotes: list[bool] = []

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
        slots.append((i, request))
        promotes.append(False)
        graph = draft.plan.graph
        if graph is not None and request in graph.promoted:
            key = f"promotions of {spec._key}"
            if key not in table:
                table[key] = len(gen_types)
                gen_types.append(_PROMOTIONS)
                scalars.append(scalars[k])
                arrays.append(arrays[k])
                randomizers.append(None)
                supports.append(BINARY.native)
            native_idx.append(table[key])
            slots.append((i, request))
            promotes.append(True)
        drawn = len(slots) - len(native_len)
        native_len += [total] * drawn
        native_seed += [seed] * drawn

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
        for (i, request), of_promotions, length, code, message in zip(
            slots, promotes, native_len, status.tolist(), messages, strict=True
        ):
            draft = drafts[i]
            path = values[start : start + length]
            start += length
            if of_promotions:
                draft.promotions[request] = path
            else:
                draft.series[request] = path
                draft.fallbacks[request] = code == 1
            if code == 2 and draft.error is None:
                draft.error = f"{draft.plan.requests[request][0].name}: {message}"
