"""Draw the causal graph of a regression: which covariates it has, what they
follow, and what the target responds to."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from synforecast.groups.base import _Stream
from synforecast.groups.drivers import (
    DriverSpec,
    FollowerSpec,
    Link,
    LinkedDrivers,
    SourceSpec,
)
from synforecast.groups.graph import CausalGraph, Cause, Causes, Hidden
from synforecast.groups.series import GeneratorSpec

# How linked drivers follow their cause, and the size of each event's effect
_LINK_STREAM = 0x6C6B
# Sub-streams of _LINK_STREAM: the link of a driver, the response to a hidden
# one, and the link of a hidden one
_LINK_DRAW = 1
_HIDDEN_RESPONSE = 2
_HIDDEN_DRAW = 3


def _draw_graph(
    entries: Sequence[DriverSpec | LinkedDrivers],
    streams: Sequence[int],
    n_inf: int,
    replaced: int | None,
) -> CausalGraph:
    """The graph of a group with ``n_inf`` informative covariates, which come
    first; a forecast of the target takes the channel of the one that is
    ``replaced``. ``entries`` holds one per covariate; a linked entry takes the
    places after it too, whose own entries are left out."""
    graph = CausalGraph(n_covariates=len(entries), replaced=replaced)
    graph.effects = set(range(1, 1 + n_inf)) - {replaced}
    # Linked entries take effects away, but never the last one
    responds = bool(graph.effects)
    node = 1
    while node <= len(entries):
        entry = entries[node - 1]
        if isinstance(entry, LinkedDrivers):
            node += _draw_linked(graph, entry, node, streams, n_inf, responds)
        else:
            graph.drivers[node] = entry
            node += 1
    return graph


def _draw_linked(
    graph: CausalGraph,
    entry: LinkedDrivers,
    first: int,
    streams: Sequence[int],
    n_inf: int,
    responds: bool,
) -> int:
    """Draw the drivers of a linked entry from node ``first`` on, their causes,
    and whether the target responds to a hidden one. ``responds`` says whether it
    responds to anything in this group. Returns the number of covariates."""
    stream = streams[first - 1]
    rng = _Stream(stream, _LINK_STREAM)
    order = rng.permutation(len(entry.drivers))
    u = rng.random()
    effect: Literal["proxy", "confounded"] | None = None
    if u < entry.p_proxy + entry.p_confounded:
        effect = "proxy" if u < entry.p_proxy else "confounded"
    n_hidden = rng.integers(entry.n_hidden[0], entry.n_hidden[1] + 1)
    shown = order[n_hidden:]
    if entry.n_drivers is not None:
        shown = shown[: rng.integers(entry.n_drivers[0], entry.n_drivers[1] + 1)]
    shown = shown[: graph.n_covariates + 1 - first]
    chosen = rng.integers(1 + n_hidden)
    seeds = rng.seeds(1 + n_hidden)
    # Hidden drivers come anywhere but last, so that another one follows them
    is_hidden = rng.permutation([True] * n_hidden + [False] * (len(shown) - 1))
    # Informative covariates have the first nodes, but no place of their own
    covariates = range(first, first + len(shown))
    places = iter(rng.permutation(covariates))
    graph.drivers.update(
        zip(covariates, (entry.drivers[i] for i in shown), strict=True)
    )

    # In this order every driver follows the target or something before it
    nodes: list[int] = []
    hidden: list[int] = []
    unseen = iter([entry.source, *(entry.drivers[i] for i in order)])
    response_key = (stream, _LINK_STREAM, _HIDDEN_RESPONSE)
    for i, hides in enumerate([True, *is_hidden, False]):
        if hides:
            k = len(hidden)
            node = graph.hide(next(unseen), Hidden(seeds[k], response_key))
            hidden.append(node)
            key: tuple[int, ...] = (stream, _LINK_STREAM, _HIDDEN_DRAW, k)
        else:
            node = next(places)
            key = (streams[node - 1], _LINK_STREAM, _LINK_DRAW)
        nodes.append(node)
        driver = graph.drivers[node]
        if isinstance(driver, SourceSpec):
            continue
        assert isinstance(driver, FollowerSpec)
        own = _Stream(*key)
        from_target = own.random() < entry.p_consequence
        chained = own.random() < entry.p_chain
        # What the target can respond to never follows it
        can_cause = hides or node <= n_inf
        before = [n for n in nodes[:i] if not (can_cause and n in graph.downstream)]
        pick = own.integers(max(len(before) - 1, 1))
        earlier = before[1 + pick] if len(before) > 1 else nodes[0]
        if i > 1 and nodes[i - 1] in graph.hidden:
            # The last one is hidden: nothing shows what it passes on
            parents = [nodes[i - 1]]
        elif from_target and not can_cause and responds:
            parents = [0]
        else:
            parents = [earlier if chained else nodes[0]]
        if entry.n_causes[1] > 1:
            n_causes = own.integers(entry.n_causes[0], entry.n_causes[1] + 1)
            others = [n for n in before if n not in parents]
            parents += own.permutation(others)[: n_causes - 1]
        causes = [(p, graph.drivers[p].series if p else None) for p in parents]
        graph.follow(
            node, _draw_causes(driver.link or entry.link, causes, driver.series, own)
        )
    informative = graph.effects.intersection(covariates)
    if effect is not None and informative:
        graph.effects.add(hidden[chosen])
        if effect == "proxy":
            graph.effects -= informative
    return len(covariates)


def _draw_causes(
    link: Link,
    causes: Sequence[tuple[int, GeneratorSpec | None]],
    follower: GeneratorSpec,
    rng: _Stream,
) -> Causes:
    """How ``follower`` follows its ``causes``, nodes with their series; None for
    the target."""
    share = rng.uniform(*link.share)
    joins = follower.joins_events
    drawn = [_draw_cause(link, *cause, joins, rng) for cause in causes]
    if len(drawn) > 1:
        weights = rng.shares(len(drawn))
        if not joins:
            drawn = [c._replace(weight=w) for c, w in zip(drawn, weights, strict=True)]
    return Causes(share, tuple(drawn))


def _draw_cause(
    link: Link,
    parent: int,
    cause: GeneratorSpec | None,
    joins: bool,
    rng: _Stream,
) -> Cause:
    """How ``cause``, the node ``parent``, is followed; ``joins`` for a follower
    that takes part in events."""
    has_events = cause is not None and (
        cause.is_events or (joins and cause.has_promotions)
    )
    # Nothing tells the promotions of a price from outside the library
    is_price = cause is not None and cause.generator.nature == "price"
    discounts = joins and is_price and not has_events
    plain = has_events or discounts
    kind, param, lag, adstock = link._draw(rng, ("linear",) if plain else None)
    event_share = rng.uniform(*link.event_share)
    sign = 1 if rng.random() < 0.5 else -1
    if joins and has_events:
        return Cause(parent, lag)
    if discounts:
        # Its lowest values stand in for them
        sign = -1
    elif link.sign is not None or joins:
        sign = link.sign or 1
    return Cause(
        parent, lag, kind, param, adstock, sign, event_share if joins else None
    )
