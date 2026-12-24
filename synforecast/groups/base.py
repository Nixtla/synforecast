from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from hashlib import blake2b
from itertools import chain, count
from struct import Struct
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_serializer

from synforecast._lib import groups as _rs_groups
from synforecast._numeric import MAX_ABS, MIN_STD
from synforecast._spec import CheckedCopy

# Recipes replay across releases with the same version, so bump it whenever a
# recipe's layout or the draws of any group change, also through a generator.
RECIPE_VERSION = 6
Role = Literal["future", "past"]
# Errors a single draw may raise; they trigger a redraw instead of aborting
_DRAW_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _plain(value: Any) -> Any:
    """``value`` with specs replaced by their JSON content, for comparison."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class _Spec(CheckedCopy):
    """Base of the specs: options in ``_optional`` are left out of dumps (and
    so of recipes and fingerprints) while they are at their default, so a
    prior that does not use an option is described as if it did not exist."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    _optional: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _drop_unused(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        fields = type(self).model_fields
        for name in self._optional:
            default = fields[name].get_default(call_default_factory=True)
            if _plain(getattr(self, name)) == _plain(default):
                data.pop(name, None)
        return data


def _check_range(
    name: str, value: tuple[float, float], low: float, high: float
) -> None:
    lo, hi = value
    if not (low <= lo <= hi <= high):
        raise ValueError(f"{name} must satisfy {low} <= low <= high <= {high}")


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``x[t - lag]``, holding the first value before the start (no wrap)."""
    if lag == 0:
        return x
    out = np.empty_like(x)
    out[:lag] = x[0]
    out[lag:] = x[:-lag]
    return out


def _calibrated(
    x: np.ndarray, burn_in: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize rows with mean and std of the first ``burn_in`` steps."""
    mean = x[:, :burn_in].mean(axis=1, keepdims=True)
    std = x[:, :burn_in].std(axis=1, keepdims=True)
    std = np.where(std < MIN_STD, 1.0, std)
    return (x - mean) / std, mean[:, 0], std[:, 0]


def _ok(values: np.ndarray, limit: float | np.ndarray = MAX_ABS) -> bool:
    """Whether every value is finite and below ``limit`` in magnitude."""
    return bool((np.abs(values) < limit).all())


def _unit_ar1(shocks: np.ndarray, phi: float) -> np.ndarray:
    """Unit-variance AR(1) along axis 0 of ``shocks``, started from its
    stationary law."""
    if shocks.size == 0:
        return shocks
    shape = shocks.shape
    m = int(np.prod(shape[1:]))
    x = np.sqrt(1.0 - phi**2) * shocks.reshape(shape[0], m)
    x[0] = shocks.reshape(shape[0], m)[0]
    out = _rs_groups.ar_columns(x.ravel(), m, float(phi), np.zeros(m))
    return out.reshape(shape)


_WORDS = Struct("<8Q")


def _uniforms(key: bytes) -> Iterator[list[float]]:
    """Blocks of numbers in [0, 1): the hashes of ``key`` and a counter."""
    for block in count():
        digest = blake2b(key, salt=block.to_bytes(16, "little")).digest()
        yield [(word >> 11) * 2.0**-53 for word in _WORDS.unpack(digest)]


class _Stream:
    """The random choices of one key, made of whole numbers. A group makes a few
    dozen, each a scalar and many with a key of their own, for which generators
    with a large state, as those of NumPy and the standard library, take longer to
    set up than to use. Methods are named as NumPy's.
    """

    __slots__ = ("random",)

    # The next number in [0, 1)
    random: Callable[[], float]

    def __init__(self, *key: int) -> None:
        packed = 1
        for part in key:
            packed = packed << max(64, part.bit_length()) | part
        message = packed.to_bytes(packed.bit_length() // 8 + 1, "little")
        self.random = chain.from_iterable(_uniforms(message)).__next__

    def uniform(self, low: float, high: float) -> float:
        """A number in [low, high)."""
        return low + (high - low) * self.random()

    def integers(self, low: int, high: int | None = None) -> int:
        """A whole number in [low, high), or in [0, low)."""
        if high is None:
            low, high = 0, low
        return low + int(self.random() * (high - low))

    def normal(self) -> float:
        """A standard normal number."""
        size = math.sqrt(-2.0 * math.log(1.0 - self.random()))
        return size * math.cos(2.0 * math.pi * self.random())

    def permutation(self, items: int | Sequence[Any]) -> list[Any]:
        """The ``items``, or the numbers below it, in random order."""
        out = list(range(items) if isinstance(items, int) else items)
        for i in range(len(out) - 1, 0, -1):
            j = int(self.random() * (i + 1))
            out[i], out[j] = out[j], out[i]
        return out

    def shares(self, n: int) -> list[float]:
        """``n`` shares of one, uniform over all ways to divide it."""
        sizes = [-math.log(1.0 - self.random()) for _ in range(n)]
        total = math.fsum(sizes)
        return [size / total for size in sizes] if total else [1.0 / n] * n

    def seed(self) -> int:
        """A seed of 63 bits for another generator."""
        return int(self.random() * 2**32) << 31 | int(self.random() * 2**31)

    def seeds(self, n: int) -> list[int]:
        """``n`` seeds."""
        return [self.seed() for _ in range(n)]


def _maybe(rng: _Stream, p: float, bounds: tuple[float, float]) -> float | None:
    """A uniform value with probability ``p``, else None; always two draws."""
    chosen, value = rng.random() < p, rng.uniform(*bounds)
    return value if chosen else None


def _log_uniform(rng: _Stream, bounds: tuple[float, float]) -> float:
    return math.exp(rng.uniform(math.log(bounds[0]), math.log(bounds[1])))


def _window_stats(x: np.ndarray, burn_in: int) -> tuple[float, float]:
    """Mean and std on the calibration window; a degenerate std becomes 1."""
    std = float(x[:burn_in].std())
    return float(x[:burn_in].mean()), std if std >= MIN_STD else 1.0
