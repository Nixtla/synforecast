from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal, NamedTuple, get_args

from pydantic import Field, model_validator

from synforecast.groups.base import _check_range, _log_uniform, _maybe, _Spec, _Stream

EdgeKind = Literal[
    "linear",
    "saturating",
    "quadratic",
    "signed_sqrt",
    "abs_sqrt",
    "threshold",
    "hinge",
    "vshape",
    "difference",
]
InteractionKind = Literal["product", "gate"]
RuleKind = Literal["switch", "capacity"]
_EDGE_KINDS: tuple[EdgeKind, ...] = (
    "linear",
    "saturating",
    "quadratic",
    "signed_sqrt",
    "abs_sqrt",
    "threshold",
    "hinge",
)
_INTERACTION_KINDS: tuple[str, ...] = get_args(InteractionKind)
_RULE_KINDS: tuple[str, ...] = get_args(RuleKind)
# Codes of rust/src/groups.rs, in the order of its KIND_* constants
_KIND_CODES = {
    k: i
    for i, k in enumerate(
        (*_EDGE_KINDS, *_INTERACTION_KINDS, "vshape", "difference", *_RULE_KINDS)
    )
}
# Kinds that read ``Term.param``: softness (saturating) or threshold
_PARAM_KINDS = frozenset({"saturating", "threshold", "hinge", "vshape", "gate"})
# Softness range of saturating edges, log-uniform, on the standardized scale
_SOFTNESS_RANGE = (0.5, 4.0)
# Threshold range of threshold/hinge/gate edges, on the standardized scale
_THRESHOLD_RANGE = (-1.0, 1.0)
# Relative magnitude of a sampled term coefficient before strength calibration
_COEF_RANGE = (0.5, 1.0)
# Lag sampling: P(lag = 0), then P(1 <= lag <= 8), the rest up to max_lag
_P_LAG_ZERO = 0.5
_P_LAG_SHORT = 0.35
_SHORT_LAG = 8


class Term(_Spec):
    """One term of a regression: an additive effect, or a rule on the target.

    Main edges apply ``coef * f(x[t - lag])`` to one driver ``x``; ``param`` is
    the softness ``s`` of ``saturating`` (``s * tanh(x / s)``, default 1) or
    the threshold ``tau`` of ``threshold`` (``1[x > tau]``), ``hinge``
    (``max(x - tau, 0)``) and ``vshape`` (``|x - tau|``), default 0;
    ``difference`` is ``x[t] - x[t - 1]``. Interactions combine two drivers:
    ``product`` is ``coef * x[t - lag] * w[t - partner_lag]`` and ``gate`` is
    ``coef * x[t - lag] * 1[w[t - partner_lag] > tau]``. Lags read the
    burn-in, holding the first value before the start. A ``lead`` makes the
    target anticipate the driver, ``x[t + lead]``.

    ``adstock`` spreads a term over time with a geometric distributed lag of
    unit gain; with ``period`` the response oscillates around its new level
    with that period, damped by the same decay.

    Rules act on the target after the effect and any target AR feedback, in
    term order: ``switch`` closes the target while ``x > 0``, keeping the
    share ``coef`` of its distance to the rest level (the lower bound of its
    support, else the calibration-window minimum), and ``capacity`` caps it at
    ``coef * x``. The share ``backlog`` of what a capacity cuts off is not lost
    but adds to the target of the next step, as far as the capacities before it
    leave room. While the target is closed nothing that waits is served and
    nothing joins it, but the same share of it still waits at each next step.
    Under :class:`RegressionSpec` both sides of a capacity are relative to their
    calibration-window means. The recipe's ``reference`` is the rest level, or
    the target units per driver unit, in the units of the emitted target.

    Scale: under :class:`RegressionSpec`, terms act on drivers standardized
    with calibration-window statistics and ``coef`` is a relative weight
    before strength calibration (the recipe's ``effect_scale`` applies on
    top). Under :class:`FixedRegressionSpec`, terms act on raw driver values
    with their literal coefficients. Recipes record this as
    ``driver_scale``.

    Args:
        kind (str): Edge, interaction or rule kind.
        driver (int): Index of the driver, in the mechanism's driver order.
        coef (float): Coefficient; for rules the kept share or the capacity
            per driver unit, non-negative.
        lag (int): Lag of the driver in time steps (default: 0).
        param (float | None): Softness or threshold, only for kinds that use
            one.
        partner (int | None): Second driver, required for interactions.
        partner_lag (int): Lag of the second driver, only for interactions
            (default: 0).
        lead (int): Steps by which the effect anticipates the driver, only
            for edges and rules without a lag (default: 0).
        adstock (float | None): Decay of the distributed lag, in [0, 1)
            (default: None).
        period (float | None): Oscillation period in steps, at least 2; needs
            ``adstock`` (default: None).
        backlog (float): Share of the demand above a capacity, and of what
            already waits, that is still there at the next step, in [0, 1];
            only for capacities (default: 0).
    """

    _optional: ClassVar[frozenset[str]] = frozenset(
        {"lead", "adstock", "period", "backlog"}
    )

    kind: EdgeKind | InteractionKind | RuleKind
    driver: int = Field(ge=0)
    coef: float
    lag: int = Field(default=0, ge=0)
    param: float | None = None
    partner: int | None = Field(default=None, ge=0)
    partner_lag: int = Field(default=0, ge=0)
    lead: int = Field(default=0, ge=0)
    adstock: float | None = Field(default=None, ge=0.0, lt=1.0)
    period: float | None = Field(default=None, ge=2.0)
    backlog: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> Term:
        interaction = self.kind in _INTERACTION_KINDS
        if interaction != (self.partner is not None):
            raise ValueError("partner is required for, and only for, interactions")
        if not interaction and self.partner_lag:
            raise ValueError("partner_lag applies only to interactions")
        if self.param is not None and self.kind not in _PARAM_KINDS:
            raise ValueError(f"{self.kind} takes no param")
        if self.kind == "saturating" and self.param is not None and self.param <= 0:
            raise ValueError("saturating softness must be positive")
        if self.lead and (interaction or self.lag):
            raise ValueError("lead applies only to edges and rules without a lag")
        if self.period is not None and self.adstock is None:
            raise ValueError("period needs adstock, the decay of the oscillation")
        if self.backlog and self.kind != "capacity":
            raise ValueError("backlog applies only to capacities")
        if self.kind in _RULE_KINDS:
            if self.adstock is not None:
                raise ValueError(f"{self.kind} takes no adstock")
            if self.coef < 0 or (self.kind == "switch" and self.coef > 1):
                raise ValueError(
                    "a switch keeps a share in [0, 1]; a capacity is non-negative"
                )
        return self

    @property
    def max_lag(self) -> int:
        """Largest lag the term reads."""
        extra = 1 if self.kind == "difference" else 0
        return max(self.lag + extra, self.partner_lag)

    def drivers(self) -> tuple[int, ...]:
        """Indices of the drivers the term reads."""
        return (self.driver,) if self.partner is None else (self.driver, self.partner)


class _EdgePrior(_Spec):
    """The prior of one edge: its kind, lag and distributed lag."""

    edge_kinds: tuple[EdgeKind, ...] = _EDGE_KINDS
    max_lag: int = Field(default=64, ge=0)
    p_adstock: float = Field(default=0.25, ge=0.0, le=1.0)
    adstock_decay: tuple[float, float] = (0.3, 0.9)

    @model_validator(mode="after")
    def _check_edge(self) -> _EdgePrior:
        if not self.edge_kinds:
            raise ValueError("edge_kinds must not be empty")
        _check_range("adstock_decay", self.adstock_decay, 0.0, 0.99)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag the edge can read."""
        return self.max_lag + int("difference" in self.edge_kinds)

    def _draw(
        self, rng: _Stream, kinds: Sequence[str] | None = None
    ) -> tuple[str, float | None, int, float | None]:
        """The kind of an edge, one of ``kinds`` if given, its softness or
        threshold if it has one, its lag and its decay."""
        kinds = kinds or self.edge_kinds
        kind, param = kinds[rng.integers(len(kinds))], None
        if kind == "saturating":
            param = _log_uniform(rng, _SOFTNESS_RANGE)
        elif kind in ("threshold", "hinge", "vshape"):
            param = rng.uniform(*_THRESHOLD_RANGE)
        lag = _draw_lag(self.max_lag, rng)
        return kind, param, lag, _maybe(rng, self.p_adstock, self.adstock_decay)


class _TermPlan(NamedTuple):
    """One sampled term, by driver row; ``modulator`` is a hidden driver row, and
    ``event_effect`` how the effect varies between the events of the driver."""

    kind: str
    driver: int
    partner: int | None = None
    lag: int = 0
    partner_lag: int = 0
    coef: float = 1.0
    param: float | None = None
    adstock: float | None = None
    lead: int = 0
    period: float | None = None
    modulator: int | None = None
    depth: float = 0.0
    event_effect: dict[str, Any] | None = None
    backlog: float = 0.0


def _draw_coef(rng: _Stream) -> float:
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return sign * rng.uniform(*_COEF_RANGE)


def _draw_lag(max_lag: int, rng: _Stream) -> int:
    if max_lag == 0:
        return 0
    u = rng.random()
    if u < _P_LAG_ZERO:
        return 0
    short = min(_SHORT_LAG, max_lag)
    if u < _P_LAG_ZERO + _P_LAG_SHORT or max_lag <= _SHORT_LAG:
        return rng.integers(1, short + 1)
    return rng.integers(_SHORT_LAG + 1, max_lag + 1)
