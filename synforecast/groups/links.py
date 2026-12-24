from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from synforecast.groups.base import _Stream
from synforecast.groups.drivers import (
    DriverSpec,
    FollowerSpec,
    Link,
    LinkedDrivers,
    SourceSpec,
)
from synforecast.groups.series import GeneratorSpec
from synforecast.groups.terms import _KIND_CODES

# How linked drivers follow their cause, and the size of each event's effect
_LINK_STREAM = 0x6C6B
# Sub-streams of _LINK_STREAM: the link of a driver, the response to a hidden
# one, and the link of a hidden one
_LINK_DRAW = 1
_HIDDEN_RESPONSE = 2
_HIDDEN_DRAW = 3


class _CausePlan(NamedTuple):
    """One sampled cause: the request that is followed, and how (see
    :class:`Link`). What does not apply to the two series is None; without a
    ``kind`` the events of the cause are taken as they are."""

    parent: int
    lag: int = 0
    kind: str | None = None
    param: float | None = None
    adstock: float | None = None
    sign: int | None = None
    event_share: float | None = None
    weight: float | None = None


class _LinkPlan(NamedTuple):
    """How a request follows others: the share of it that comes from them."""

    share: float
    causes: tuple[_CausePlan, ...]

    def native(
        self, series: Sequence[Any], seen: Mapping[int, Any] | None = None
    ) -> list[tuple]:
        """The causes as the native kernels take them, given all ``series`` and,
        by request, what is ``seen`` instead of them."""
        seen = seen or {}
        return [
            (
                series[c.parent],
                seen.get(c.parent),
                None if c.kind is None else _KIND_CODES[c.kind],
                c.lag,
                c.param,
                c.adstock,
                1.0 if c.sign is None else c.sign,
                1.0 if c.weight is None else c.weight,
                0.0 if c.event_share is None else c.event_share,
            )
            for c in self.causes
        ]


class _HiddenDriver(NamedTuple):
    """A cause without a channel: the source of linked drivers, or one of them."""

    driver: SourceSpec | FollowerSpec
    seed: int


class _LinkedSlots(NamedTuple):
    """The covariate slots of linked drivers, the hidden driver the target can
    respond to, by index, and whether it does so instead of to them or as well."""

    slots: range
    cause: int
    effect: Literal["proxy", "confounded"] | None


@dataclass
class _Slots:
    """The driver of every covariate slot, and what linked ones follow. Links
    are between the requests of a plan: the target, then the covariates and then
    the hidden drivers."""

    drivers: list[DriverSpec | FollowerSpec] = field(default_factory=list)
    hidden: list[_HiddenDriver] = field(default_factory=list)
    linked: list[_LinkedSlots] = field(default_factory=list)
    links: dict[int, _LinkPlan] = field(default_factory=dict)
    downstream: set[int] = field(default_factory=set)


def _fill_slots(
    entries: Sequence[DriverSpec | LinkedDrivers], streams: Sequence[int], n_inf: int
) -> _Slots:
    """Fill the covariate slots, the first ``n_inf`` of them informative.
    ``entries`` holds one per slot; a linked entry takes the slots after it too,
    whose own entries are left out."""
    out = _Slots()
    while (slot := len(out.drivers)) < len(entries):
        entry = entries[slot]
        if isinstance(entry, LinkedDrivers):
            _fill_linked(out, entry, slot, streams, n_inf)
        else:
            out.drivers.append(entry)
    return out


def _fill_linked(
    out: _Slots, entry: LinkedDrivers, slot: int, streams: Sequence[int], n_inf: int
) -> None:
    """Draw the drivers of a linked entry from ``slot`` on, and their causes."""
    rng = _Stream(streams[slot], _LINK_STREAM)
    order = rng.permutation(len(entry.drivers))
    u = rng.random()
    effect: Literal["proxy", "confounded"] | None = None
    if u < entry.p_proxy + entry.p_confounded:
        effect = "proxy" if u < entry.p_proxy else "confounded"
    n_hidden = rng.integers(entry.n_hidden[0], entry.n_hidden[1] + 1)
    shown = order[n_hidden:]
    if entry.n_drivers is not None:
        shown = shown[: rng.integers(entry.n_drivers[0], entry.n_drivers[1] + 1)]
    shown = shown[: len(streams) - slot]
    first_hidden = len(out.hidden)
    cause = first_hidden + rng.integers(1 + n_hidden)
    seeds = rng.seeds(1 + n_hidden)
    # Hidden drivers come anywhere but last, so that another one follows them
    is_hidden = rng.permutation([True] * n_hidden + [False] * (len(shown) - 1))
    # Informative covariates have the first slots, but no place of their own
    slots = range(slot, slot + len(shown))
    places = iter(rng.permutation(slots))
    out.drivers += [entry.drivers[i] for i in shown]

    # In this order every driver follows the target or something before it
    nodes: list[tuple[int, SourceSpec | FollowerSpec]] = []
    unseen_drivers = iter([entry.source, *(entry.drivers[i] for i in order)])
    for i, unseen in enumerate([True, *is_hidden, False]):
        driver: SourceSpec | FollowerSpec
        if unseen:
            driver = next(unseen_drivers)
            k = len(out.hidden) - first_hidden
            request = 1 + len(streams) + len(out.hidden)
            key = (streams[slot], _LINK_STREAM, _HIDDEN_DRAW, k)
            out.hidden.append(_HiddenDriver(driver, seeds[k]))
        else:
            j = next(places)
            driver = out.drivers[j]  # type: ignore[assignment]
            request, key = 1 + j, (streams[j], _LINK_STREAM, _LINK_DRAW)
        nodes.append((request, driver))
        if isinstance(driver, SourceSpec):
            continue
        own = _Stream(*key)
        from_target = own.random() < entry.p_consequence
        chained = own.random() < entry.p_chain
        # What the target can respond to never follows it
        upstream = unseen or j < n_inf
        before = [
            k for k in range(i) if not (upstream and nodes[k][0] in out.downstream)
        ]
        pick = own.integers(max(len(before) - 1, 1))
        earlier = before[1 + pick] if len(before) > 1 else 0
        causes: list[tuple[int, GeneratorSpec | None]] = []
        if i > 1 and nodes[i - 1][0] > len(streams):
            # The last one is hidden: nothing shows what it passes on
            picks = [i - 1]
        elif from_target and not upstream and n_inf:
            picks = []
            causes.append((0, None))
        else:
            picks = [earlier if chained else 0]
        if entry.n_causes[1] > 1:
            n = own.integers(entry.n_causes[0], entry.n_causes[1] + 1)
            others = [k for k in before if k not in picks]
            picks += own.permutation(others)[: n - 1]
        causes += [(nodes[k][0], nodes[k][1].series) for k in picks]
        out.links[request] = _draw_link(
            driver.link or entry.link, causes, driver.series, own
        )
        if any(parent == 0 or parent in out.downstream for parent, _ in causes):
            out.downstream.add(request)
    out.linked.append(_LinkedSlots(slots, cause, effect))


def _draw_link(
    link: Link,
    causes: Sequence[tuple[int, GeneratorSpec | None]],
    follower: GeneratorSpec,
    rng: _Stream,
) -> _LinkPlan:
    """How ``follower`` follows its ``causes``, requests with their series; None
    for the target."""
    share = rng.uniform(*link.share)
    joins = follower.joins_events
    plans = [_draw_cause(link, *cause, joins, rng) for cause in causes]
    if len(plans) > 1:
        weights = rng.shares(len(plans))
        if not joins:
            plans = [p._replace(weight=w) for p, w in zip(plans, weights, strict=True)]
    return _LinkPlan(share, tuple(plans))


def _draw_cause(
    link: Link,
    parent: int,
    cause: GeneratorSpec | None,
    joins: bool,
    rng: _Stream,
) -> _CausePlan:
    """How ``cause``, the request ``parent``, is followed; ``joins`` for a
    follower that takes part in events."""
    has_events = cause is not None and cause.is_events
    discounts = joins and cause is not None and cause.generator.nature == "price"
    plain = has_events or discounts
    kind, param, lag, adstock = link._draw(rng, ("linear",) if plain else None)
    event_share = rng.uniform(*link.event_share)
    sign = 1 if rng.random() < 0.5 else -1
    if joins and has_events:
        return _CausePlan(parent, lag)
    if discounts:
        # The events of a price are its lowest values
        sign = -1
    elif link.sign is not None or joins:
        sign = link.sign or 1
    return _CausePlan(
        parent, lag, kind, param, adstock, sign, event_share if joins else None
    )


def _link_record(
    link: _LinkPlan, emitted: dict[int, int], hidden: list[int]
) -> dict[str, Any]:
    """Recipe entry of a link. Every cause is a ``channel`` or, without one, an
    index of the recipe's ``hidden`` series."""
    causes = []
    for cause in link.causes:
        how = {k: v for k, v in cause._asdict().items() if v is not None}
        parent = how.pop("parent")
        where = (
            {"channel": emitted[parent]}
            if parent in emitted
            else {"hidden": hidden.index(parent)}
        )
        causes.append({**where, **how})
    return {"share": link.share, "causes": causes}
