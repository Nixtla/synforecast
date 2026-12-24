"""What causes what in a group."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from synforecast.groups.drivers import _Driver
from synforecast.groups.terms import _KIND_CODES


class Cause(NamedTuple):
    """One sampled cause: the node that is followed, and how (see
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


class Causes(NamedTuple):
    """How a node follows others: the share of it that comes from them."""

    share: float
    causes: tuple[Cause, ...]

    def native(
        self,
        series: Sequence[Any],
        promotions: Mapping[int, Any],
        target: Any = None,
        seen: Mapping[int, Any] | None = None,
        seen_promotions: Mapping[int, Any] | None = None,
        rests: Mapping[int, int] | None = None,
    ) -> list[tuple]:
        """The causes as the native kernels take them, given the ``series`` of
        every node, the ``promotions`` of prices, the ``target`` as it is
        observed and, by node, what is ``seen`` instead of the series and of
        the promotions, and for how many steps from the start that ``rests``."""
        seen, seen_promotions = seen or {}, seen_promotions or {}
        rests = rests or {}

        def paths(cause: Cause) -> tuple[Any, Any]:
            node = cause.parent
            if cause.kind is None and node in promotions:
                return promotions[node], seen_promotions.get(node)
            return series[node] if node else target, seen.get(node)

        return [
            (
                *paths(c),
                rests.get(c.parent, 0),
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


class Hidden(NamedTuple):
    """What a node without a channel needs beside its driver: the seed of its
    series, and the key of the stream of the target's response to it."""

    seed: int
    response_key: tuple[int, ...]


@dataclass
class CausalGraph:
    """The target, its covariates and hidden series, and what causes what.

    Node 0 is the target, nodes 1 to ``n_covariates`` are the covariates, and the
    hidden series come after them. The number of a node is that of its request in
    the plan, and one more than its driver row in the terms. Nothing the target
    responds to follows the target, so there are no loops.
    """

    n_covariates: int
    # The covariate whose channel shows a forecast of the target instead
    replaced: int | None = None
    # Of every node but the target
    drivers: dict[int, _Driver] = field(default_factory=dict)
    hidden: dict[int, Hidden] = field(default_factory=dict)
    # What every node that follows others does, and its longest way up
    links: dict[int, Causes] = field(default_factory=dict)
    depth: dict[int, int] = field(default_factory=dict)
    # What the target responds to, and what follows the target, directly or not
    effects: set[int] = field(default_factory=set)
    downstream: set[int] = field(default_factory=set)
    # The prices whose promotions others take part in
    promoted: set[int] = field(default_factory=set)

    def hide(self, driver: _Driver, hidden: Hidden) -> int:
        """Add a hidden node."""
        node = 1 + self.n_covariates + len(self.hidden)
        self.drivers[node] = driver
        self.hidden[node] = hidden
        return node

    def follow(self, node: int, link: Causes) -> None:
        """Let ``node`` follow nodes that are already in place."""
        parents = [cause.parent for cause in link.causes]
        self.links[node] = link
        self.depth[node] = 1 + max(self.depth.get(p, 0) for p in parents)
        if any(p == 0 or p in self.downstream for p in parents):
            self.downstream.add(node)
        self.promoted |= {
            c.parent
            for c in link.causes
            if c.kind is None and self.drivers[c.parent].series.has_promotions
        }

    @property
    def shown(self) -> list[int]:
        """The covariates with a channel of their own."""
        nodes = range(1, 1 + self.n_covariates)
        return [node for node in nodes if node != self.replaced]

    @property
    def unshown(self) -> list[int]:
        """The nodes that others follow without a channel, in the order of the
        recipe's ``hidden``: the hidden ones, and a replaced covariate."""
        followed = {c.parent for link in self.links.values() for c in link.causes}
        replaced = [self.replaced] if self.replaced in followed else []
        return [*self.hidden, *replaced]

    def upstream(
        self, node: int, effects: set[int], without: int | None = None
    ) -> set[int]:
        """Everything that causes ``node`` if the target responds to
        ``effects``, leaving out what only does so through ``without``."""
        found: set[int] = set()
        todo = [node]
        while todo:
            at = todo.pop()
            if at == 0:
                parents = effects
            else:
                link = self.links.get(at)
                parents = {c.parent for c in link.causes} if link else set()
            new = parents - found - {without}
            found |= new
            todo += new
        return found

    def labels(self, off: set[int]) -> dict[int, list[str]]:
        """How every covariate relates to the target, beside or instead of an
        effect of its own. ``off`` are the nodes whose effect came to nothing.

        - ``consequence``: the target causes it;
        - ``indirect``: it causes another series that the target responds to;
        - ``proxy``: neither, and it has no effect, but it shares a cause with the
          target;
        - ``confounded``: it has an effect, and one of its causes also reaches
          the target past it.
        """
        if not self.links:
            return {}
        effects = self.effects - off
        causes = self.upstream(0, effects)
        passing = set().union(*(self.upstream(e, effects) for e in effects))
        out: dict[int, list[str]] = {}
        for node in self.shown:
            if node in self.downstream:
                out[node] = ["consequence"]
                continue
            above = self.upstream(node, effects)
            labels = []
            if node in passing:
                labels.append("indirect")
            if node in effects:
                if above & self.upstream(0, effects, without=node):
                    labels.append("confounded")
            elif not labels and above & causes:
                labels.append("proxy")
            if labels:
                out[node] = labels
        return out

    def describe(
        self, node: int, channels: dict[int, int], unshown: list[int]
    ) -> dict[str, Any]:
        """Recipe entry of the link of ``node``. Every cause is a ``channel`` or,
        without one, an index of the recipe's ``hidden`` series, the ``unshown``
        ones."""
        link = self.links[node]
        causes = []
        for cause in link.causes:
            how = {k: v for k, v in cause._asdict().items() if v is not None}
            parent = how.pop("parent")
            where = (
                {"channel": channels[parent]}
                if parent in channels
                else {"hidden": unshown.index(parent)}
            )
            causes.append({**where, **how})
        return {"share": link.share, "causes": causes}
