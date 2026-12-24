"""What every mechanism implements, and the plan of a group."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np

from synforecast.groups.base import _Spec
from synforecast.groups.series import GeneratorSpec
from synforecast.support import REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.compose import Composed
    from synforecast.groups.links import _LinkPlan
    from synforecast.groups.prior import GroupPrior


@dataclass(kw_only=True)
class Plan:
    """Everything a group needs except its series values. Each mechanism adds
    its own fields."""

    group_id: int
    attempt: int
    length: int
    total: int
    origin: int | None = None
    # The latent row of every emitted channel; row 0 is the first target
    order: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    requests: Sequence[tuple[GeneratorSpec, int]] = ()
    # The recipe channel of every request; hidden series have none
    request_channels: Sequence[int] = ()
    # Series supplied by the caller, by request index: not drawn
    given: dict[int, np.ndarray] = field(default_factory=dict)
    # Requests that follow others, after the ones they follow
    links: dict[int, _LinkPlan] = field(default_factory=dict)
    # Those that follow the target, directly or not: drawn after it is composed
    downstream: frozenset[int] = frozenset()
    # Forecast settings of the covariates that are forecasts, by covariate
    issued: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Steps from the start in which the support holds; None for all
    bounded: int | None = None
    # The first step of a target that starts late, and what the latent rows that
    # start with it hold until then
    opening: int | None = None
    before: dict[int, float] = field(default_factory=dict)
    # The value at which requests rest until then, for whatever responds to them;
    # None for their mean on the calibration window
    rests: dict[int, float | None] = field(default_factory=dict)
    # Record of shared events that were added to the latent series
    shared_overlay: dict[str, Any] | None = None

    @property
    def bounded_steps(self) -> int:
        """Steps from the start in which the target's support holds."""
        return self.total if self.bounded is None else self.bounded

    @property
    def of_target(self) -> set[int]:
        """The latent rows whose support is that of the target."""
        return {0}

    def blank(self, channels: np.ndarray) -> None:
        """Empty the emitted ``channels`` that start late before the opening, in
        place."""
        for row, i in zip(channels, self.order, strict=True):
            if i in self.before:
                row[: self.opening] = self.before[i]

    def depths(self) -> dict[int, int]:
        """Links between a request and the source it follows, at most."""
        out: dict[int, int] = {}
        for request, link in self.links.items():
            out[request] = 1 + max(out.get(cause.parent, 0) for cause in link.causes)
        return out


class Finished(NamedTuple):
    """An assembled group: its channels, their roles, the mechanism's part of
    the recipe and, if asked for, the components of the target."""

    channels: np.ndarray
    roles: tuple[str, ...]
    recipe: dict[str, Any]
    components: dict[str, np.ndarray] | None = None


class MechanismSpec(_Spec):
    """How the channels of a group are generated and related.

    :class:`GroupPrior` knows mechanisms only through these methods. A plan
    holds all random choices of a group; ``finish`` assembles the group from the
    plan and its series, and says why if it cannot.
    """

    # Whether targets are regressions composed natively from ``base_row`` and
    # ``driver_rows``, and whether their effect is calibrated
    _composes: ClassVar[bool] = False
    _calibrates: ClassVar[bool] = False
    # Whether shared events can be added to drawn series before the group is made
    _draws_series: ClassVar[bool] = True

    @property
    def largest_lag(self) -> int:
        """Largest lag the mechanism can read."""
        return 0

    @property
    def largest_lead(self) -> int:
        """Largest lead the mechanism can read."""
        return 0

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        return []

    def _check_prior(self, prior: GroupPrior) -> None:
        """Raise if the prior's other settings do not suit the mechanism."""

    def _plan(self, prior: GroupPrior, key: list[int], given: Any = None) -> Plan:
        """All random choices of the group with this ``[seed, group ID,
        attempt]``."""
        raise NotImplementedError

    def _observe(self, prior: GroupPrior, plan: Any, comp: Composed) -> str | None:
        """Complete the ``target`` of a composed regression as it is observed, or
        say why it cannot be."""
        return None

    def _finish(
        self,
        prior: GroupPrior,
        plan: Any,
        series: list[np.ndarray],
        comp: Composed | None,
        recipes: bool,
        components: bool,
    ) -> Finished | str:
        raise NotImplementedError

    def _supports(self, plan: Any) -> list[Support]:
        """The support of every channel, in latent order (before the shuffle)."""
        return [REAL] * len(plan.order)

    def _made(self, plan: Any) -> set[int]:
        """The latent rows that are made from others and can leave their
        support, before overlays."""
        return set(range(len(plan.order)))

    def _informative(self, plan: Any) -> set[int] | None:
        """The covariates that enter the target; None if all channels are
        related."""
        return None

    def _request_kinds(self, plan: Any) -> list[str]:
        """'target', 'informative', 'covariate' or 'hidden' for every latent
        series a plan draws (shared events with ``apply_to='drivers'``)."""
        raise ValueError(f"{type(self).__name__} draws no latent series to overlay")

    def _channel_kinds(self, plan: Plan, roles: tuple[str, ...]) -> list[str]:
        """'target', 'informative' or 'covariate' for every emitted channel."""
        informative = self._informative(plan)
        if informative is None:
            return ["target" if r == "target" else "informative" for r in roles]
        kinds = [
            "target"
            if i == 0
            else "informative"
            if i - 1 in informative
            else "covariate"
            for i in range(len(roles))
        ]
        return [kinds[i] for i in plan.order]
