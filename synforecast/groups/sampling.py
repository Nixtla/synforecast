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


def follow_causes(
    prior: GroupPrior,
    drafts: Sequence[Draft],
    workers: int,
    targets: Sequence[np.ndarray | None] | None = None,
) -> None:
    """Let the series that follow others do so, each after the ones it follows.
    With ``targets``, those of the groups as they are observed, it is the turn of
    the series that follow the target; without, of all others."""
    waves: dict[int, list[_Slot]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        graph = draft.plan.graph
        if graph is not None and draft.error is None:
            for node, depth in graph.depth.items():
                if (node in graph.downstream) == (targets is not None):
                    waves[depth].append((i, node))
    for depth in sorted(waves):
        paths: list[_Slot] = []
        followers: list[tuple] = []
        flags: list[_Slot] = []
        events: list[tuple] = []
        for i, node in waves[depth]:
            draft = drafts[i]
            plan, series = draft.plan, draft.series
            if draft.error is not None or plan.graph is None:
                continue
            link, spec = plan.graph.links[node], plan.requests[node][0]
            # Nothing before the origin depends on what comes after it
            known = plan.total if plan.origin is None else prior.burn_in + plan.origin
            target = None if targets is None else targets[i]
            causes = link.native(series, draft.promotions, target)
            if spec.joins_events:
                flags.append((i, node))
                events.append((causes, plan.total, known, link.share))
            else:
                paths.append((i, node))
                followers.append(
                    (series[node], causes, link.share, known, spec.support.native)
                )
        if paths:
            followed = _rs_groups.follow(followers, workers)
            for (i, node), path in zip(paths, followed, strict=True):
                if path is None:
                    drafts[i].error = "linked series not finite or too large"
                else:
                    drafts[i].series[node] = path
        if flags:
            active = _rs_groups.linked_events([e[:3] for e in events], workers)
            joined: dict[_Slot, tuple[np.ndarray, float]] = {}
            start = 0
            for slot, (_, total, _, share) in zip(flags, events, strict=True):
                joined[slot] = (active[start : start + total], share)
                start += total
            _draw_requests(prior, drafts, flags, workers, joined)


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
