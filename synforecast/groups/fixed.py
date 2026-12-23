from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator

from synforecast.groups.base import Role, _ok, _Stream
from synforecast.groups.compose import (
    Composed,
    ComposedPlan,
    _term_records,
)
from synforecast.groups.forecasts import ForecastSpec, _draw_forecasts, _issue_row
from synforecast.groups.mechanism import Finished, MechanismSpec
from synforecast.groups.series import GeneratorSpec
from synforecast.groups.terms import Term, _TermPlan
from synforecast.support import REAL, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior


@dataclass(kw_only=True)
class _FixedPlan(ComposedPlan):
    specs: list[GeneratorSpec]
    seeds: list[int]
    base_seed: int | None
    intercept: float
    noise: np.ndarray | None

    def base_row(self, series: list[np.ndarray]) -> np.ndarray:
        drawn = self.base_seed is not None
        base = series[len(self.specs)] if drawn else np.zeros(self.total)
        base = base + self.intercept
        return base if self.noise is None else base + self.noise

    def driver_rows(self, series: list[np.ndarray]) -> list[np.ndarray]:
        return series[: len(self.specs)]


class FixedRegressionSpec(MechanismSpec):
    """A fully specified regression: explicit drivers, terms and noise.

    The target is

        y[t] = target_ar * y[t-1] + intercept + base[t] + sum(terms)[t] + noise[t]

    on the raw (unstandardized) driver values, with ``base = 0`` when
    ``target`` is None and Gaussian ``noise`` of std ``noise_std``. Used for
    probes and controlled experiments. Rules (``switch``, ``capacity``) act on
    ``y`` in its own units, with 0 as the rest level. ``n_distractors`` extra covariates are
    drawn from the driver specs in turn and enter no term. All covariates get
    the same ``role``.

    Args:
        drivers (list[GeneratorSpec]): Informative drivers; terms index them.
        terms (list[Term]): Effect terms.
        intercept (float): Constant (default: 0).
        noise_std (float): Std of additive Gaussian noise (default: 0).
        target_ar (float): Target AR(1) coefficient in [0, 1) (default: 0).
        target (GeneratorSpec | None): Target base dynamics, or None for a
            zero base (default: None).
        n_distractors (int): Uninformative covariates (default: 0).
        role (str): Role of every covariate, 'future' or 'past'
            (default: 'future').
        forecast (ForecastSpec | None): Known-future covariates that are
            forecasts of their driver; needs ``role='future'`` (default: None).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"forecast"})

    _composes: ClassVar[bool] = True

    kind: Literal["fixed"] = "fixed"
    drivers: tuple[GeneratorSpec, ...]
    terms: tuple[Term, ...]
    intercept: float = 0.0
    noise_std: float = Field(default=0.0, ge=0.0)
    target_ar: float = Field(default=0.0, ge=0.0, lt=1.0)
    target: GeneratorSpec | None = None
    n_distractors: int = Field(default=0, ge=0)
    role: Role = "future"
    forecast: ForecastSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> FixedRegressionSpec:
        if not self.drivers:
            raise ValueError("drivers must not be empty")
        if self.forecast is not None and self.role != "future":
            raise ValueError("forecast needs role='future'")
        for term in self.terms:
            if max(term.drivers()) >= len(self.drivers):
                raise ValueError("a term references a driver that does not exist")
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag any term reads."""
        return max((t.max_lag for t in self.terms), default=0)

    @property
    def largest_lead(self) -> int:
        """Largest lead any term reads."""
        return max((t.lead for t in self.terms), default=0)

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        return [*self.drivers, *([self.target] if self.target else [])]

    def _plan(self, prior: GroupPrior, key: list[int], given: Any = None) -> _FixedPlan:
        rng = _Stream(*key)
        frame = prior._frame(key, rng)
        total = frame["total"]
        n_inf = len(self.drivers)
        specs = list(self.drivers) + [
            self.drivers[k % n_inf] for k in range(self.n_distractors)
        ]
        n_drv = len(specs)
        seeds = rng.seeds(n_drv)
        base_seed = rng.seed() if self.target is not None else None
        noise = None
        if self.noise_std:
            shocks = np.random.default_rng(rng.seed())
            noise = shocks.normal(0.0, self.noise_std, total)
        order = rng.permutation(1 + n_drv)
        requests = list(zip(specs, seeds, strict=True))
        if self.target is not None:
            requests.append((self.target, base_seed))

        support = REAL if self.target is None else self.target.support
        future = enumerate(specs) if self.role == "future" else ()
        return _FixedPlan(
            **frame,
            requests=requests,
            request_channels=[
                *range(1, n_drv + 1),
                *([0] if self.target is not None else []),
            ],
            order=order,
            issued=_draw_forecasts(self.forecast, rng, future),
            specs=specs,
            seeds=seeds,
            base_seed=base_seed,
            intercept=self.intercept,
            noise=noise,
            terms=[_TermPlan(**t.__dict__) for t in self.terms],
            target_ar=self.target_ar,
            support=support,
            target_seed=base_seed or 0,
        )

    def _finish(
        self,
        prior: GroupPrior,
        plan: _FixedPlan,
        series: list[np.ndarray],
        comp: Composed | None,
        recipes: bool,
        components: bool,
    ) -> Finished | str:
        assert comp is not None
        b = prior.burn_in
        n_drv = len(plan.specs)
        latent = np.vstack([comp.target[None], *[s[None] for s in series[:n_drv]]])
        for j, config in plan.issued.items():
            _issue_row(latent, 1 + j, series[j], b, plan, b, config)
        if plan.issued and not _ok(latent[:, b : b + plan.length]):
            return "observed channels not finite or too large"
        roles = ["target"] + [self.role] * n_drv
        channels, out_roles, position = prior._emit(
            latent, roles, plan.order, plan.length
        )
        parts = comp.components(slice(b, b + plan.length)) if components else None
        if not recipes:
            return Finished(channels, out_roles, {}, parts)
        used = self._informative(plan)
        recipe = {
            "length": plan.length,
            "burn_in": b,
            "null": not self.terms,
            "driver_scale": "raw",
            "channels": [
                {
                    "channel": position[0],
                    "role": "target",
                    "kind": "target",
                    "spec": None if self.target is None else self.target.describe(),
                    "seed": plan.base_seed,
                },
                *[
                    {
                        "channel": position[1 + j],
                        "role": self.role,
                        "kind": "covariate",
                        "informative": j in used,
                        "spec": plan.specs[j].describe(),
                        "seed": plan.seeds[j],
                        **({"issued": plan.issued[j]} if j in plan.issued else {}),
                    }
                    for j in range(n_drv)
                ],
            ],
            "terms": _term_records(plan, comp, position, offset=1),
            "intercept": self.intercept,
            "noise_std": self.noise_std,
            "target_ar": self.target_ar,
            "fallback": None,
        }
        return Finished(channels, out_roles, recipe, parts)

    def _supports(self, plan: _FixedPlan) -> list[Support]:
        return plan.channel_supports(plan.support, plan.specs)

    def _made(self, plan: _FixedPlan) -> set[int]:
        return {0, *(1 + j for j in plan.issued)}

    def _informative(self, plan: _FixedPlan) -> set[int]:
        return {i for term in self.terms for i in term.drivers()}

    def _request_kinds(self, plan: _FixedPlan) -> list[str]:
        informative = self._informative(plan)
        kinds = [
            "informative" if j in informative else "covariate"
            for j in range(len(plan.specs))
        ]
        return kinds + ["target"] * (len(plan.requests) - len(kinds))
