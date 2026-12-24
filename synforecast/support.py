"""The values a series can take, and how changed values return to them."""

from functools import cached_property
from typing import Any, Literal, get_args

import numpy as np
from pydantic import (
    ConfigDict,
    Field,
    model_serializer,
    model_validator,
)

from synforecast._spec import CheckedCopy

SupportName = Literal["real", "nonnegative", "fraction", "count", "binary"]

# Relative rounding error of a value that is on its grid value: a few units in the
# last place, so that a small effect on a large value still counts
_TOLERANCE = 16 * float(np.finfo(np.float64).eps)


class Support(CheckedCopy):
    """The values a series can take: bounds, and the step of its grid.

    Args:
        low (float | None): Smallest value (default: None, unbounded).
        high (float | None): Largest value (default: None, unbounded).
        step (float | None): The values are multiples of it: 1 for whole
            numbers, 0.01 for a price in cents. The bounds must be multiples
            too (default: None, any value).

    Common supports have names, accepted wherever a support is:
    ``'real'`` (no restriction), ``'nonnegative'`` (``low=0``), ``'fraction'``
    (0 to 1), ``'count'`` (whole numbers from 0) and ``'binary'`` (0 or 1).

    Example:
        >>> Support(low=0, high=10, step=1).project(np.array([-2.0, 3.4, 12.0]))
        array([ 0.,  3., 10.])
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    low: float | None = None
    high: float | None = None
    step: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "Support":
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError("low must be below high")
        if self.step is not None:
            for bound in (self.low, self.high):
                if bound is None:
                    continue
                cells = bound / self.step
                if abs(cells - round(cells)) > _TOLERANCE * max(1.0, abs(cells)):
                    raise ValueError("bounds must be multiples of step")
        return self

    @model_serializer(mode="wrap")
    def _drop_open(self, handler: Any) -> dict[str, Any]:
        return {k: v for k, v in handler(self).items() if v is not None}

    @classmethod
    def named(cls, value: Any) -> Any:
        """The support a name stands for; anything else unchanged."""
        if not isinstance(value, str):
            return value
        if value not in _NAMED:
            raise ValueError(f"support must be one of {list(_NAMED)} or a Support")
        return _NAMED[value]

    @property
    def nonnegative(self) -> bool:
        """Whether every value is at least 0."""
        return self.low is not None and self.low >= 0

    @property
    def is_binary(self) -> bool:
        """Whether the values are 0 and 1. Compares the fields: on pydantic 2.0
        two equal supports differ once one has cached a property."""
        return (self.low, self.high, self.step) == (0, 1, 1)

    @property
    def bounds(self) -> tuple[float, float]:
        """The bounds, infinite where there is none."""
        return (
            -np.inf if self.low is None else self.low,
            np.inf if self.high is None else self.high,
        )

    def scaled(self, factor: float) -> "Support":
        """The support of a series multiplied by ``factor > 0``."""
        return Support(**{k: v * factor for k, v in self.model_dump().items()})

    @cached_property
    def native(self) -> tuple[float, float, float]:
        """The bounds and the step as native kernels take them: NaN without a
        step."""
        return (*self.bounds, np.nan if self.step is None else self.step)

    @cached_property
    def continuous(self) -> "Support":
        """The same bounds without the grid: what a forecast of a series can be."""
        return Support(low=self.low, high=self.high)

    def contains(self, x: np.ndarray) -> bool:
        """Whether every value of ``x`` that is not NaN is in the support."""
        return bool(self.fits(x).all())

    def fits(self, x: np.ndarray) -> np.ndarray:
        """Which values of ``x`` are in the support, or NaN; infinities never are."""
        x = np.asarray(x, dtype=np.float64)
        finite = np.isfinite(x)
        known = np.where(finite, x, 0.0)
        gap = np.abs(self.project(known) - known)
        near = gap <= _TOLERANCE * np.maximum(np.abs(known), 1.0)
        return np.isnan(x) | (finite & near)

    def project(self, x: np.ndarray) -> np.ndarray:
        """The nearest values of the support. Keeps NaN, and leaves values that
        are in the support as they are."""
        if self.low is not None:
            x = np.maximum(x, self.low)
        if self.high is not None:
            x = np.minimum(x, self.high)
        return x if self.step is None else self._from_cells(np.round(self._cells(x)))

    def round_randomly(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Values of the support whose expectation is ``x`` within the bounds:
        each goes to one of the two grid values around it, in proportion to its
        distance from the other. Values on the grid do not move."""
        x = np.clip(x, *self.bounds)
        if self.step is None:
            return x
        cells = self._cells(x)
        below = np.floor(cells)
        rounded = below + (rng.random(x.shape) < cells - below)
        # Rounding errors do not move a value off its grid value
        nearest = np.round(cells)
        near = np.abs(cells - nearest) <= _TOLERANCE * np.maximum(np.abs(cells), 1.0)
        return self._from_cells(np.where(near, nearest, rounded))

    @property
    def _per_unit(self) -> float | None:
        """Grid values per unit when that is a whole number: decimal grids are
        exact to divide by, not to multiply with."""
        assert self.step is not None
        inverse = 1.0 / self.step
        whole = round(inverse)
        return (
            float(whole)
            if whole and abs(inverse - whole) < _TOLERANCE * whole
            else None
        )

    def _cells(self, x: np.ndarray) -> np.ndarray:
        return x / self.step if self._per_unit is None else x * self._per_unit

    def _from_cells(self, cells: np.ndarray) -> np.ndarray:
        return cells * self.step if self._per_unit is None else cells / self._per_unit


_NAMED: dict[str, Support] = {
    "real": Support(),
    "nonnegative": Support(low=0),
    "fraction": Support(low=0, high=1),
    "count": Support(low=0, step=1),
    "binary": Support(low=0, high=1, step=1),
}
assert set(_NAMED) == set(get_args(SupportName))
REAL, NONNEGATIVE, FRACTION, COUNT, BINARY = _NAMED.values()
