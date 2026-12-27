from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from synforecast._numeric import MAX_ABS, MIN_STD
from synforecast.groups.containers import Group
from synforecast.support import Support


@dataclass(frozen=True)
class _GivenBase:
    """A given target base, in units of ``unit``."""

    values: np.ndarray  # missing values interpolated
    observed: np.ndarray
    unit: float
    start: int  # observed values before the last one of the constant start
    support: Support  # in the same units
    bounded: int  # steps before the first value outside the support
    limit: float  # the magnitude the target must stay below, in the same units

    def calibration_window(self, burn_in: int, origin: int | None) -> np.ndarray:
        """``burn_in`` observed values from before the origin, which only
        serve to size the effect: the first ones after a constant start,
        repeated if there are fewer."""
        history = self.values[:origin][self.observed[:origin]][self.start :]
        # Symmetric padding keeps the first change inside the window
        return np.pad(history, (burn_in, 0), mode="symmetric")[:burn_in]

    def known_before(self, origin: int | None) -> np.ndarray:
        """The values, where a gap that reaches the origin holds the last one
        observed before it: interpolation would tell what comes after."""
        if origin is None:
            return self.values
        last = int(np.flatnonzero(self.observed[:origin])[-1])
        if last == origin - 1:
            return self.values
        out = self.values.copy()
        out[last + 1 : origin] = out[last]
        return out


def _power_of_two(x: float) -> float:
    """Smallest power of two at or above ``x > 0``: an exact change of units."""
    return float(2.0 ** np.ceil(np.log2(x)))


def _infer_support(observed: np.ndarray) -> Support:
    """Non-negative and whole numbers if every value is."""
    return Support(
        low=0 if observed.min() >= 0 else None,
        step=1 if (observed == np.round(observed)).all() else None,
    )


def _given_base(
    values: Any,
    horizon: tuple[int, int] | None,
    burn_in: int,
    support: Support | None = None,
) -> _GivenBase | str:
    """Prepare a series for :meth:`GroupPrior.sample_onto`, or say what it
    lacks."""
    x = np.array(values, dtype=np.float64).reshape(-1)
    observed = np.isfinite(x)
    longest = 0 if horizon is None else horizon[1]
    shortest = max(2, longest + 1)
    if x.size < shortest or not observed.any():
        return f"at least {shortest} steps and one finite value"
    if support is not None and not support.contains(x[observed]):
        return "values in the given support"
    if not observed.all():
        steps = np.arange(x.size)
        x = np.interp(steps, steps[observed], x[observed])
    # Whether and from where the history is usable, the magnitude it is composed
    # at and its support must not depend on values after the origin
    known = slice(x.size - longest)
    history = x[known][observed[known]]
    level = float(np.abs(history).max(initial=0.0))
    unit = _power_of_two(level / 100.0) if level > 0 else 1.0
    # One change of this size in ``burn_in`` steps has a std above MIN_STD
    moved = np.flatnonzero(np.abs(history - history[:1]) > MIN_STD * burn_in * unit)
    if not moved.size:
        return "two different values before the forecast origin"
    # The history is below 100 units. A later peak raises the limit, not the unit,
    # which everything before the origin is sized in
    peak = float(np.abs(x).max()) / unit
    limit = MAX_ABS * max(1.0, peak / 100.0)
    if support is None:
        support = _infer_support(history)
    outside = np.flatnonzero(observed & ~support.fits(x))
    return _GivenBase(
        x / unit,
        observed,
        unit,
        int(moved[0]) - 1,
        support.scaled(1.0 / unit),
        int(outside[0]) if outside.size else x.size,
        limit,
    )


def _rescale_truth(recipe: dict[str, Any], unit: float, additive: bool) -> None:
    """Express a recipe's target-sized numbers in a target unit that is
    ``unit`` times smaller (replaces the entries, does not mutate them)."""
    if additive:
        for name in ("effect_scale", "unit_effect_scale"):
            if name in recipe:
                recipe[name] = recipe[name] * unit
    recipe["terms"] = [
        {**term, "reference": term["reference"] * unit}
        if term.get("reference") is not None
        else term
        for term in recipe["terms"]
    ]


def _in_given_units(group: Group, base: _GivenBase, recipes: bool) -> Group:
    """A group composed onto ``base`` in the units of the given series, with its
    gaps, from the opening on if it starts late."""
    unit = base.unit
    values = np.array(group.values)
    for entry in group.recipe["channels"]:
        if entry["kind"] in ("target", "target_forecast"):
            values[entry["channel"]] *= unit
    gaps = ~base.observed
    gaps[: group.recipe.get("late_start", {}).get("opening", 0)] = False
    values[group.target_index, gaps] = np.nan
    parts = group.components
    additive = group.recipe["composition"] == "additive"
    if parts is not None:
        parts = {
            "base": parts["base"] * unit,
            "effect": parts["effect"] * (unit if additive else 1.0),
        }
    recipe = {**group.recipe, "base": "given"}
    _rescale_truth(recipe, unit, additive)
    if not recipes:
        kept = ("version", "prior", "seed", "group_id", "attempt", "mechanism", "base")
        recipe = {k: recipe[k] for k in kept}
    return replace(group, values=values, recipe=recipe, components=parts)
