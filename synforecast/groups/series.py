from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar, Literal, Self

import numpy as np
from pydantic import ConfigDict, Field, PrivateAttr, field_serializer, field_validator

from synforecast._lib import groups as _rs_groups
from synforecast.base import _GEN_TYPE_MAP, BaseGenerator
from synforecast.groups.base import _jsonable, _Spec, _Stream
from synforecast.support import COUNT, NONNEGATIVE, REAL, Support

_RESERVED_PARAMS = frozenset(
    {"min_length", "max_length", "freq", "seed", "engine", "exogenous", "overlays"}
)
# Template length used to resolve a generator's native parameters
_TEMPLATE_LENGTH = 64


class GeneratorSpec(_Spec):
    """A generator class plus explicit parameters, built fresh for every draw.

    The prior draws every series with its own seed. Generators whose native
    parameters do not depend on the seed are resolved once into a template and
    drawn in parallel batches. Generators that randomize parameters in their
    constructor (SARIMA, ETS, GARCH, INAR and StateSpace without explicit
    parameters) are resolved into a template whose randomized parameters are
    re-sampled natively per draw, from the same distributions as their
    constructors; any other seed-dependent generator is rebuilt per draw.
    Either way each draw gets fresh parameters. The wrapped
    generator's own seed never affects the result. NumPy arrays and scalars
    in ``params`` are converted to lists and Python scalars, and ``params``
    are snapshotted at construction: later changes to the dict affect no draw,
    recipe or fingerprint. Specs with equal content are interchangeable.

    Args:
        generator (type[BaseGenerator]): Generator class.
        params (dict[str, Any]): Constructor keyword arguments, JSON
            serializable, other than ``min_length``, ``max_length``, ``freq``,
            ``seed``, ``engine``, ``exogenous`` and ``overlays`` (default:
            none).
        support (Support | str): The values the generator's series can take,
            as a :class:`~synforecast.Support` or a name: ``'real'``,
            ``'nonnegative'``, ``'fraction'``, ``'count'`` or ``'binary'``.
            Every channel made from it keeps them, whatever effects, noise and
            overlays do: values past a bound move to the bound, and values off
            the grid to the nearest grid value. A target is rounded up or down
            at random instead, so that its expectation stays the composed one.
            Issued forecasts keep the bounds but not the grid. With a
            non-negative support, regression targets may compose
            multiplicatively, and coupled channels are coupled in log space
            with their own zeros kept (default: 'real').

    Example:
        >>> from synforecast.generators import SARIMAGenerator
        >>> spec = GeneratorSpec(generator=SARIMAGenerator, params={"p": 1, "q": 0})
        >>> spec.draw(length=64, freq="D", seed=0).shape
        (64,)
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    _optional: ClassVar[frozenset[str]] = frozenset({"support"})

    generator: type[BaseGenerator]
    params: dict[str, Any] = Field(default_factory=dict)
    support: Support = REAL

    _params_json: str = PrivateAttr(default="{}")

    @field_validator("support", mode="before")
    @classmethod
    def _named_support(cls, support: Any) -> Any:
        return Support.named(support)

    @field_validator("params")
    @classmethod
    def _check_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(_RESERVED_PARAMS & set(params))
        if reserved:
            raise ValueError(f"params must not set {reserved}; the prior owns them")
        params = _jsonable(params)
        try:
            json.dumps(params, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"params must be JSON-serializable and finite: {exc}"
            ) from exc
        return params

    def model_post_init(self, __context: Any) -> None:
        # Snapshot params so later changes to the dict cannot change draws,
        # recipes or fingerprints; the key identifies the spec by content.
        self._params_json = json.dumps(self.params, sort_keys=True)

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Self:
        """Copy the spec, validating ``update`` like constructor arguments."""
        if update:
            # The snapshot, not the dict, which may have changed since
            update = {"params": json.loads(self._params_json), **update}
        return super().model_copy(update=update, deep=deep)

    @cached_property
    def _key(self) -> str:
        """Identifies the spec by content."""
        fields = [
            self._serialize_generator(self.generator),
            json.loads(self._params_json),
            self.support.model_dump(),
        ]
        return json.dumps(fields, sort_keys=True)

    @field_serializer("generator")
    def _serialize_generator(self, generator: type[BaseGenerator]) -> str:
        return f"{generator.__module__}.{generator.__qualname__}"

    @field_serializer("params")
    def _serialize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        return json.loads(self._params_json)

    @property
    def name(self) -> str:
        """Name of the generator class."""
        return self.generator.__name__

    def build(self, length: int, freq: str | int, seed: int) -> BaseGenerator:
        """Build the generator for series of ``length`` steps."""
        params = json.loads(self._params_json)
        return self.generator(
            min_length=length, max_length=length, freq=freq, seed=seed, **params
        )

    def draw(self, length: int, freq: str | int, seed: int) -> np.ndarray:
        """Draw one series of ``length`` values with a freshly built generator
        (its Python ``generate_single_series`` path)."""
        gen = self.build(length, freq, seed)
        # Native kernels take contiguous arrays only
        return np.ascontiguousarray(
            gen.generate_single_series(length), dtype=np.float64
        )

    @cached_property
    def description(self) -> dict[str, Any]:
        """JSON-serializable description used in recipes."""
        return self.model_dump(mode="json")

    def describe(self) -> dict[str, Any]:
        """JSON-serializable description used in recipes."""
        return dict(self.description)

    @cached_property
    def is_events(self) -> bool:
        """Whether the series is a series of events, zero at rest."""
        return self.generator.nature == "events" or self.support.is_binary

    @cached_property
    def is_measured(self) -> bool:
        """Whether the series is only known once it is measured, rather than set
        or scheduled in advance: what can need a forecast."""
        return self.generator.nature == "measured" and not self.is_events

    @cached_property
    def joins_events(self) -> bool:
        """Whether the series can take part in given events: only the native
        generators of events and prices can."""
        nature = self.generator.nature
        return nature in ("events", "price") and _native_type(self.generator) >= 0

    @cached_property
    def has_promotions(self) -> bool:
        """Whether the series is a price whose promotions are known, which other
        series can take part in."""
        return self.generator.nature == "price" and self.joins_events


def default_driver_pool() -> list[GeneratorSpec]:
    """Generator pool for covariates: smooth, persistent, seasonal, regime and
    count-like drivers. Informative covariates and distractors share it.

    KernelSynth is left out because its exact sampler is quadratic in the
    series length; add it explicitly where long smooth compositions matter.
    """
    from synforecast import generators as g

    return [
        GeneratorSpec(generator=g.SARIMAGenerator),
        GeneratorSpec(generator=g.OrnsteinUhlenbeckGenerator),
        GeneratorSpec(generator=g.RandomWalkGenerator),
        GeneratorSpec(generator=g.SeasonalGenerator),
        GeneratorSpec(generator=g.GaussianProcessGenerator),
        GeneratorSpec(generator=g.RegimeSwitchingGenerator),
        GeneratorSpec(generator=g.TSIGenerator),
        GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
        GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
        GeneratorSpec(generator=g.EnergyLoadGenerator, support=NONNEGATIVE),
    ]


def default_target_pool() -> list[GeneratorSpec]:
    """Generator pool for the target's own dynamics (KernelSynth left out, as
    in :func:`default_driver_pool`)."""
    from synforecast import generators as g

    return [
        GeneratorSpec(generator=g.SARIMAGenerator),
        GeneratorSpec(generator=g.ETSGenerator),
        GeneratorSpec(generator=g.SeasonalGenerator),
        GeneratorSpec(generator=g.RandomWalkGenerator),
        GeneratorSpec(generator=g.OrnsteinUhlenbeckGenerator),
        GeneratorSpec(generator=g.TSIGenerator),
        GeneratorSpec(generator=g.IntermittentDemandGenerator, support=COUNT),
        GeneratorSpec(generator=g.PoissonProcessGenerator, support=COUNT),
        GeneratorSpec(generator=g.DailyActiveUsersGenerator, support=NONNEGATIVE),
        GeneratorSpec(generator=g.EnergyLoadGenerator, support=NONNEGATIVE),
    ]


def default_modulator_pool() -> list[GeneratorSpec]:
    """Hidden series behind time-varying coefficients: slow drifts and jumps."""
    from synforecast.generators import OrnsteinUhlenbeckGenerator, StepGenerator

    slow = {"theta": 0.02, "mu": 0.0, "sigma": 0.2, "dt": 1.0}
    return [
        GeneratorSpec(generator=OrnsteinUhlenbeckGenerator, params=slow),
        GeneratorSpec(generator=StepGenerator, params={"hold": (50.0, 500.0)}),
    ]


# Batch type of the promotions of a price, as GEN_PROMOTIONS of rust/src/batch.rs
_PROMOTIONS = 1034


def _native_type(generator: type[BaseGenerator]) -> int:
    """Batch type of a generator of the library, -1 without a native kernel."""
    if not generator.__module__.startswith("synforecast.generators"):
        return -1
    return _GEN_TYPE_MAP.get(generator.__name__, -1)


@dataclass(frozen=True)
class _Source:
    """How one GeneratorSpec draws: a shared native template ('batch'), a
    native template whose constructor-randomized slots are re-sampled natively
    per draw ('randomized'), a native kernel with parameters from a per-draw
    Python constructor ('per_draw'), or Python ('python')."""

    mode: Literal["batch", "randomized", "per_draw", "python"]
    gen_type: int = -1
    scalar: np.ndarray | None = None
    arrays: tuple[np.ndarray, ...] = ()
    randomizer: tuple | None = None


def _native_params(gen: BaseGenerator) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    scalar, arrays = gen._get_batch_params()  # type: ignore[misc]
    return (
        np.ascontiguousarray(scalar, dtype=np.float64),
        tuple(np.ascontiguousarray(a, dtype=np.float64) for a in arrays),
    )


def _same_params(a: tuple, b: tuple) -> bool:
    (sa, aa), (sb, ab) = a, b
    return (
        np.array_equal(sa, sb)
        and len(aa) == len(ab)
        and all(np.array_equal(x, y) for x, y in zip(aa, ab, strict=True))
    )


def _f64(values: Any) -> np.ndarray:
    return np.ascontiguousarray([] if values is None else values, dtype=np.float64)


def _randomizer(gen: BaseGenerator) -> tuple[tuple, set[int], set[int]] | None:
    """Native re-sampling of the parameters ``gen``'s constructor randomizes.

    Returns ``((kind, config, fixed), scalar_slots, array_slots)`` naming the
    template slots that are re-sampled per draw, or None when the generator
    has no native sampler (see ``rust/src/group_params.rs``).
    """
    name = type(gen).__name__
    g: Any = gen
    if name == "SARIMAGenerator":
        config = [
            g.p,
            g.q,
            g.P,
            g.Q,
            g.seasonal_period,
            g.ar_params is None,
            g.ma_params is None,
            g.seasonal_ar_params is None,
            g.seasonal_ma_params is None,
            np.nan if g.burn_in is None else g.burn_in,
        ]
        fixed = [
            _f64(g._ar_params_array),
            _f64(g._ma_params_array),
            _f64(g._seasonal_ar_params_array),
            _f64(g._seasonal_ma_params_array),
        ]
        return (1, _f64(config), fixed), {6}, {0, 1}
    if name == "ETSGenerator" and g.seasonal is None and g.seasonal_type is not None:
        kind = 1 if g.seasonal_type == "add" else 2
        return (2, _f64([kind, g.seasonal_period]), []), set(), {0}
    if name == "GARCHGenerator":
        config = [g.p, g.q, g.alpha is None, g.beta is None]
        fixed = [_f64(g._alpha_array), _f64(g._beta_array)]
        return (3, _f64(config), fixed), set(), {0, 1}
    if name == "INARGenerator" and g.alpha is None:
        return (4, _f64([g.p]), []), set(), {0}
    if (
        name == "StateSpaceGenerator"
        and g.transition_matrix is None
        and g.transition_fn is None
    ):
        return (5, _f64([g.state_dim]), []), set(), {0}
    return None


def _same_outside(
    a: tuple, b: tuple, scalar_slots: set[int], array_slots: set[int]
) -> bool:
    """Whether two parameter sets agree outside the given slots."""
    (sa, aa), (sb, ab) = a, b
    keep = [i for i in range(len(sa)) if i not in scalar_slots]
    return (
        len(sa) == len(sb)
        and np.array_equal(sa[keep], sb[keep])
        and len(aa) == len(ab)
        and all(
            np.array_equal(x, y)
            for i, (x, y) in enumerate(zip(aa, ab, strict=True))
            if i not in array_slots
        )
    )


def _resolve(spec: GeneratorSpec, freq: str | int) -> _Source:
    """Decide how ``spec`` draws; raises on parameters the generator or its
    native kernel rejects."""
    try:
        first = spec.build(_TEMPLATE_LENGTH, freq, 0)
        second = spec.build(_TEMPLATE_LENGTH, freq, 1)
    except Exception as exc:
        raise ValueError(f"{spec.name} rejects params {spec.params}: {exc}") from exc
    gen_type = _native_type(spec.generator)
    if gen_type < 0 or first._get_batch_params() is None:
        return _Source("python")
    params = _native_params(first)
    if _same_params(params, _native_params(second)):
        source = _Source("batch", gen_type, params[0], params[1])
    else:
        found = _randomizer(first)
        if found is not None and _same_outside(
            params, _native_params(second), found[1], found[2]
        ):
            source = _Source("randomized", gen_type, params[0], params[1], found[0])
        else:
            return _Source("per_draw", gen_type)
    # A tiny native draw validates the parameters (and the sampler) up front.
    _, status, messages = _rs_groups.draw_series(
        np.asarray([gen_type], dtype=np.int32),
        [source.scalar],
        [list(source.arrays)],
        np.zeros(1, dtype=np.uint32),
        np.asarray([_TEMPLATE_LENGTH], dtype=np.int64),
        np.zeros(1, dtype=np.uint64),
        1,
        [source.randomizer],
    )
    if status[0] == 2:
        raise ValueError(f"{spec.name} rejects params {spec.params}: {messages[0]}")
    return source


def _pick(pool: Sequence[GeneratorSpec], rng: _Stream) -> GeneratorSpec:
    return pool[rng.integers(len(pool))]
