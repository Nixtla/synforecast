from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator

from synforecast.groups.base import (
    _calibrated,
    _check_range,
    _lagged,
    _ok,
    _Stream,
)
from synforecast.groups.forecasts import ForecastSpec, _draw_forecasts, _issue_row
from synforecast.groups.mechanism import Finished, MechanismSpec, Plan
from synforecast.groups.sampling import Draft
from synforecast.groups.series import GeneratorSpec, _pick, default_target_pool
from synforecast.support import BINARY, Support

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior


@dataclass(kw_only=True)
class _CoupledPlan(Plan):
    base_spec: GeneratorSpec
    seeds: list[int]
    # Strength and Gaussian matrix behind the correlations
    mixing: tuple[float, np.ndarray] | None
    leadlag: list[dict[str, Any]]
    roles: list[str]
    # The one target, if there is one
    target: int | None


class CoupledSpec(MechanismSpec):
    """Related channels from one base generator, coupled cotemporaneously
    and by lead-lag (a Chronos-2-style multivariatizer).

    Per group, one spec from ``base_pool`` draws every channel. Channels are
    standardized with calibration-window statistics, coupled, then restored
    to each channel's calibration-window level and scale:

    - ``"mixing"``: channels become linear combinations ``L @ z`` where ``L``
      is the Cholesky factor of a random correlation target
      ``C = (1 - s) I + s Q`` (``Q`` the correlation matrix of a random
      Gaussian Gram matrix, ``s`` the mixing strength). ``C`` is the
      intended correlation for independent unit-variance inputs; shared
      trends or seasonality, finite windows, later lead-lag and log-space
      mapping make the emitted correlations differ.
    - ``"leadlag"``: with probability ``p_leadlag`` (at least once), a
      channel becomes ``sign * z_src[t - lag] + sigma * eps`` of an earlier
      channel. Lags read the burn-in, so nothing wraps around; the prior's
      ``burn_in`` must exceed the longest possible chain of lags,
      ``(n_channels[1] - 1) * lag_range[1]``.

    Positive base specs are coupled in log space and mapped back with
    ``exp``: each channel keeps exactly its own zeros (occurrence stays the
    channel's own) while the sizes of its positive values are coupled. Zeros
    enter the coupling at the channel's calibration-window mean log size.

    With ``targets='all'`` every channel is a target (multivariate
    forecasting). With ``targets='one'`` one random channel is the target and
    the others are covariates, known in the future with probability
    ``p_known_future``. A covariate whose lead-lag chain passes through the
    target is a lagged copy of it; its recipe entry has
    ``derived_from_target``. With ``targets='followers'`` the leaders are the
    covariates: channels some other channel follows and that follow none
    themselves, known in the future with probability ``p_known_future``; every
    other channel is a target.
    Coupling makes channels related, not causally informative.

    The recipe follows Chronos-2 (Ansari et al., 2025,
    https://arxiv.org/abs/2510.15821); the mixing construction, lag ranges
    and calibration are SynForecast's own design rather than a reproduction
    of the reference code.

    Args:
        base_pool (list[GeneratorSpec]): Base dynamics, one spec per group
            (default: :func:`default_target_pool`).
        n_channels (tuple[int, int]): Inclusive range of channels
            (default: (2, 6)).
        couplings (list[str]): Subset of ['mixing', 'leadlag'], applied in
            that order (default: both).
        mixing_strength (tuple[float, float]): Range of the mixing strength in
            [0, 1) (default: (0.2, 0.9)).
        lag_range (tuple[int, int]): Inclusive range of lead-lag offsets
            (default: (1, 24)).
        noise_scale (tuple[float, float]): Range of the lead-lag noise std,
            relative to unit-variance channels (default: (0.02, 0.2)).
        p_leadlag (float): Probability that a non-first channel becomes a
            lead-lag copy (default: 0.5).
        targets (str): 'all', 'one' or 'followers', which needs the
            'leadlag' coupling (default: 'all').
        p_known_future (float): Probability that a covariate is known in the
            future under ``targets='one'`` and ``'followers'`` (default: 0.5).
        forecast (ForecastSpec | None): Known-future covariates that are
            forecasts of their channel; needs covariates, so not
            ``targets='all'`` (default: None).
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"forecast"})

    kind: Literal["coupled"] = "coupled"
    base_pool: tuple[GeneratorSpec, ...] = Field(
        default_factory=lambda: tuple(default_target_pool())
    )
    n_channels: tuple[int, int] = (2, 6)
    couplings: tuple[Literal["mixing", "leadlag"], ...] = ("mixing", "leadlag")
    mixing_strength: tuple[float, float] = (0.2, 0.9)
    lag_range: tuple[int, int] = (1, 24)
    noise_scale: tuple[float, float] = (0.02, 0.2)
    p_leadlag: float = Field(default=0.5, ge=0.0, le=1.0)
    targets: Literal["all", "one", "followers"] = "all"
    p_known_future: float = Field(default=0.5, ge=0.0, le=1.0)
    forecast: ForecastSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> CoupledSpec:
        if not self.base_pool:
            raise ValueError("base_pool must not be empty")
        if not self.couplings:
            raise ValueError("couplings must not be empty")
        binary = [spec.name for spec in self.base_pool if spec.support == BINARY]
        if binary:
            raise ValueError(
                "coupling mixes values, which a binary support has none of; got "
                f"{', '.join(binary)}. LinkedDrivers couples events"
            )
        if self.targets == "followers" and "leadlag" not in self.couplings:
            raise ValueError("targets='followers' needs the 'leadlag' coupling")
        if self.forecast is not None and self.targets == "all":
            raise ValueError("forecast needs targets='one' or 'followers'")
        lo, hi = self.n_channels
        if not 1 <= lo <= hi:
            raise ValueError("n_channels must satisfy 1 <= low <= high")
        _check_range("mixing_strength", self.mixing_strength, 0.0, 0.99)
        lag_lo, lag_hi = self.lag_range
        if not 1 <= lag_lo <= lag_hi:
            raise ValueError("lag_range must satisfy 1 <= low <= high")
        n_lo, n_hi = self.noise_scale
        if not 0 < n_lo <= n_hi:
            raise ValueError("noise_scale must satisfy 0 < low <= high")
        return self

    @property
    def largest_lag(self) -> int:
        """Largest accumulated lead-lag offset: a lead-lag source can itself be
        a lead-lag copy, so chains reach ``(n_channels - 1) * max lag``."""
        if "leadlag" not in self.couplings:
            return 0
        return (self.n_channels[1] - 1) * self.lag_range[1]

    def generator_specs(self) -> list[GeneratorSpec]:
        """Every generator spec the mechanism can draw from."""
        return list(self.base_pool)

    def _plan(
        self, prior: GroupPrior, key: list[int], given: Any = None
    ) -> _CoupledPlan:
        rng = _Stream(*key)
        noise = np.random.default_rng(rng.seed())
        frame = prior._frame(key, rng)
        n = rng.integers(self.n_channels[0], self.n_channels[1] + 1)
        base_spec = _pick(self.base_pool, rng)
        seeds = rng.seeds(n)
        mixing = None
        if n >= 2 and "mixing" in self.couplings:
            strength = rng.uniform(*self.mixing_strength)
            mixing = (strength, noise.standard_normal((n, n)))
        leadlag = []
        if n >= 2 and "leadlag" in self.couplings:
            chosen = [rng.random() < self.p_leadlag for _ in range(n - 1)]
            if not any(chosen):
                chosen[-1] = True
            for j in range(1, n):
                if not chosen[j - 1]:
                    continue
                leadlag.append(
                    {
                        "src": rng.integers(j),
                        "dst": j,
                        "lag": rng.integers(self.lag_range[0], self.lag_range[1] + 1),
                        "sign": 1.0 if rng.random() < 0.5 else -1.0,
                        "noise": rng.uniform(*self.noise_scale),
                        "eps": noise.standard_normal(frame["total"]),
                    }
                )
        target = None
        if self.targets == "all":
            roles = ["target"] * n
        elif self.targets == "followers":
            followers = {pair["dst"] for pair in leadlag}
            leaders = {pair["src"] for pair in leadlag} - followers
            roles = ["target"] * n
            for j in sorted(leaders):
                roles[j] = "future" if rng.random() < self.p_known_future else "past"
        else:
            target = rng.integers(n)
            roles = [
                "target"
                if j == target
                else ("future" if rng.random() < self.p_known_future else "past")
                for j in range(n)
            ]
        order = rng.permutation(n)
        known = [(j, base_spec) for j, role in enumerate(roles) if role == "future"]
        return _CoupledPlan(
            **frame,
            requests=[(base_spec, s) for s in seeds],
            request_channels=range(n),
            order=order,
            issued=_draw_forecasts(self.forecast, rng, known),
            base_spec=base_spec,
            seeds=seeds,
            mixing=mixing,
            leadlag=leadlag,
            roles=roles,
            target=target,
        )

    def _finish(
        self, prior: GroupPrior, draft: Draft, recipes: bool, components: bool
    ) -> Finished | str:
        plan, series = draft.plan, draft.series
        assert isinstance(plan, _CoupledPlan)
        b = prior.burn_in
        raw = np.stack(series)
        support = plan.base_spec.support
        logs_coupled = support.nonnegative
        if logs_coupled:
            # Couple log sizes; zeros take the calibration-window mean log size
            occurs = raw > 0
            logs = np.log(np.where(occurs, raw, 1.0))
            fill = np.array(
                [
                    logs[i, :b][occurs[i, :b]].mean() if occurs[i, :b].any() else 0.0
                    for i in range(raw.shape[0])
                ]
            )
            work = np.where(occurs, logs, fill[:, None])
        else:
            work = raw
        z, level, scale = _calibrated(work, b)
        n = raw.shape[0]
        coupling: dict[str, Any] = {}
        if plan.mixing is not None:
            strength, a = plan.mixing
            gram = a @ a.T
            diag = np.sqrt(np.diag(gram))
            target = (1.0 - strength) * np.eye(n) + strength * gram / np.outer(
                diag, diag
            )
            mix = np.linalg.cholesky(target)
            z = _calibrated(mix @ z, b)[0]
            coupling["mixing"] = {"strength": strength, "matrix": mix.tolist()}
        root = list(range(n))
        ancestors: list[set[int]] = [set() for _ in range(n)]
        if plan.leadlag:
            pairs = []
            for pair in plan.leadlag:
                src, dst, lag = pair["src"], pair["dst"], pair["lag"]
                lead = pair["sign"] * _lagged(z[src], lag) + pair["noise"] * pair["eps"]
                z[dst] = _calibrated(lead[None], b)[0][0]
                root[dst] = root[src]
                ancestors[dst] = ancestors[src] | {src}
                pairs.append({k: v for k, v in pair.items() if k != "eps"})
            coupling["leadlag"] = pairs
        out = z * scale[:, None] + level[:, None]
        if logs_coupled:
            with np.errstate(over="ignore"):
                out = np.where(occurs, np.exp(out), 0.0)
        if not _ok(out[:, b:]):
            return "coupled channels not finite or too large"
        out = support.project(out)
        if logs_coupled and support.step is not None:
            # Zeros are the channel's own
            out = np.where(occurs, np.maximum(out, support.step), out)
        for j, config in plan.issued.items():
            _issue_row(out, j, out[j].copy(), b, plan, b, config)
        if plan.issued and not _ok(out[:, b:]):
            return "observed channels not finite or too large"
        channels, out_roles, position = prior._emit(
            out, plan.roles, plan.order, plan.length
        )
        if not recipes:
            return Finished(channels, out_roles, {})
        target = plan.target
        entries = []
        for j in range(n):
            entry = {
                "channel": position[j],
                "role": plan.roles[j],
                "kind": "channel",
                "seed": plan.seeds[j],
                "calibration_mean": float(level[j]),
                "calibration_std": float(scale[j]),
                "leadlag_root": root[j],
            }
            if target is not None:
                entry["derived_from_target"] = target in ancestors[j]
            if j in plan.issued:
                entry["issued"] = plan.issued[j]
            entries.append(entry)
        recipe = {
            "length": plan.length,
            "burn_in": b,
            "null": None,
            "spec": plan.base_spec.describe(),
            "space": "log" if logs_coupled else "level",
            "channels": entries,
            "coupling": coupling,
            "fallback": None,
        }
        return Finished(channels, out_roles, recipe)

    def _supports(self, plan: _CoupledPlan) -> list[Support]:
        support = plan.base_spec.support
        return [
            support.continuous if j in plan.issued else support
            for j in range(len(plan.roles))
        ]

    def _request_kinds(self, plan: _CoupledPlan) -> list[str]:
        return ["target" if r == "target" else "informative" for r in plan.roles]
