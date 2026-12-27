"""What every mechanism implements, and the plan of a group."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from synforecast._numeric import MAX_ABS
from synforecast.groups.base import _Spec
from synforecast.groups.sampling import Draft, draw_plans, overlay_drafts
from synforecast.groups.series import GeneratorSpec
from synforecast.support import REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.drivers import Rest
    from synforecast.groups.given import _GivenBase
    from synforecast.groups.graph import CausalGraph
    from synforecast.groups.prior import GroupPrior

_NO_HISTORY = "nothing observed between the opening and the forecast origin"


@dataclass(kw_only=True)
class Plan:
    """The random choices of a group: all it needs beside the series that are
    drawn or simulated from them. Each mechanism adds its own fields."""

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
    # What the requests follow, if any follow another
    graph: CausalGraph | None = None
    # Forecast settings of the covariates that are forecasts, by covariate
    issued: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Steps from the start in which the support holds; None for all
    bounded: int | None = None
    # The target and its forecasts must stay below this magnitude
    limit: float = MAX_ABS
    # The first step of a target that starts late, and what the latent rows that
    # start with it hold until then
    opening: int | None = None
    before: dict[int, float] = field(default_factory=dict)
    # Where requests rest until then, for whatever responds to them
    rests: dict[int, Rest] = field(default_factory=dict)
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

    @property
    def limits(self) -> float | np.ndarray:
        """The magnitude every emitted channel must stay below."""
        if self.limit == MAX_ABS:
            return MAX_ABS
        rows = self.of_target
        return np.array([[self.limit if i in rows else MAX_ABS] for i in self.order])

    def blank(self, channels: np.ndarray, value: float | None = None) -> None:
        """Empty the emitted ``channels`` that start late before the opening, in
        place; with a ``value``, fill them with that."""
        for row, i in zip(channels, self.order, strict=True):
            if i in self.before:
                row[: self.opening] = self.before[i] if value is None else value

    def lacks_history(self, target: np.ndarray) -> bool:
        """Whether an emitted ``target`` that starts late shows nothing between
        its opening and the forecast origin."""
        return False


class Finished(NamedTuple):
    """An assembled group: its channels, their roles, the mechanism's part of
    the recipe and, if asked for, the components of the target."""

    channels: np.ndarray
    roles: tuple[str, ...]
    recipe: dict[str, Any]
    components: dict[str, np.ndarray] | None = None


class MechanismSpec(_Spec):
    """How the channels of a group are generated and related.

    :class:`GroupPrior` knows mechanisms only through these methods. ``_plan``
    makes all random choices of a group, ``_draw`` draws the series of many plans
    in batches, and ``_finish`` assembles a group from its draft, or says why it
    cannot.
    """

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

    def _draw(
        self, prior: GroupPrior, seed: int, plans: Sequence[Any], workers: int
    ) -> list[Draft]:
        """Everything of the planned groups that is drawn in batches."""
        drafts = draw_plans(prior, plans, workers)
        overlay_drafts(prior, seed, drafts)
        return drafts

    def _finish(
        self, prior: GroupPrior, draft: Draft, recipes: bool, components: bool
    ) -> Finished | str:
        raise NotImplementedError

    def _given_bases(
        self, prior: GroupPrior, series: Sequence[np.ndarray], support: Support | None
    ) -> list[_GivenBase]:
        """The ``series`` as the bases of targets (``sample_onto``)."""
        raise ValueError("sample_onto needs a RegressionSpec mechanism")

    def _covariates(
        self, prior: GroupPrior, recipe: dict[str, Any]
    ) -> tuple[dict[int, np.ndarray], list[np.ndarray]]:
        """The covariates of a group by channel, and its hidden series
        (``draw_covariates``)."""
        raise ValueError("only groups of a RegressionSpec have drawn covariates")

    def _supports(self, plan: Any) -> list[Support]:
        """The support of every channel, in latent order (before the shuffle)."""
        return [REAL] * len(plan.order)

    def _made(self, plan: Any) -> set[int]:
        """The latent rows that can be outside their support, before overlays."""
        return set(range(len(plan.order)))

    def _informative(self, plan: Any) -> set[int] | None:
        """The covariates that enter the target; None if all channels are
        related."""
        return None

    def _request_kinds(self, plan: Any) -> list[str]:
        """'target', 'informative', 'covariate' or 'hidden' for every latent
        series a plan draws (shared events with ``apply_to='drivers'``)."""
        raise NotImplementedError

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


def _reject_latent_overlays(prior: GroupPrior) -> None:
    """Raise if ``prior`` overlays drawn series, for a mechanism without any."""
    if prior.overlays is not None and prior.overlays.apply_to == "drivers":
        raise ValueError(
            "apply_to='drivers' needs drawn latent series (regression, fixed "
            "or coupled); VARX regressors are internal shocks and a "
            "simulation draws its own system"
        )
