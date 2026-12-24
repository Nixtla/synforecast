from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from synforecast._lib import groups as _rs_groups
from synforecast._numeric import (
    VAR_STABILITY,
    companion_spectral_radius,
    stabilize,
    validate_covariance,
)
from synforecast.groups.base import RECIPE_VERSION, _jsonable, _ok, _unit_ar1
from synforecast.groups.containers import Group
from synforecast.groups.mechanism import (
    Finished,
    MechanismSpec,
    Plan,
    _reject_latent_overlays,
)
from synforecast.groups.sampling import Draft
from synforecast.groups.series import GeneratorSpec

if TYPE_CHECKING:
    from synforecast.groups.prior import GroupPrior


@dataclass(kw_only=True)
class _VARXPlan(Plan):
    n: int
    clusters: np.ndarray | None
    lag_matrices: np.ndarray
    intercept: np.ndarray
    covariance: np.ndarray
    shared_effects: np.ndarray
    future_effects: np.ndarray
    past_effects: np.ndarray
    shared_shocks: np.ndarray
    future_shocks: np.ndarray
    past_shocks: np.ndarray
    innovations: np.ndarray


class VARXSpec(MechanismSpec):
    """A linear VAR panel of several targets driven by regressors with known
    effects, for benchmarking forecasters that use regressors.

    With ``N`` targets, ``p`` lags and ``S`` shared, ``F`` future-known and
    ``H`` past-only regressors::

        y[t] = intercept + sum_l A_l @ y[t - 1 - l]
               + B_shared @ shared[t]
               + sum_k B_future[k] @ future[t, :, k]
               + sum_k B_past[k] @ past[t - 1, :, k] + e[t]

    Every regressor is a unit-variance AR(1) with coefficient
    ``exog_persistence``. Shared regressors (one channel each, role
    'future') move every target, such as a promotion calendar; future-known
    regressors (one channel per target, role 'future') move their own target
    and, with ``exog_cross_scale > 0``, the others, such as a plan or price;
    past-only regressors (one channel per target, role 'past') move it one
    period later, such as an order book. ``e`` has covariance
    ``innovation_covariance`` (default: identity).

    Lag matrices are random with ``cross_structure`` ``'dense'``,
    ``'sparse'`` (each off-diagonal entry nonzero with probability
    ``sparsity``) or ``'clusters'`` (each target responds to its own lag and
    to the lagged mean of each of ``n_clusters`` contiguous clusters), and
    are rescaled to a stable process; ``coef_matrices`` overrides them.
    :meth:`VARXTruth.from_recipe` rebuilds the process of a group and its
    oracle forecast.

    Args:
        n_targets (tuple[int, int]): Inclusive range of targets
            (default: (2, 6)).
        lag_order (int): VAR lag order (default: 1).
        n_shared (int): Shared regressors (default: 0).
        n_future (int): Future-known regressors per target (default: 1).
        n_past (int): Past-only regressors per target (default: 0).
        exog_persistence (float): AR(1) coefficient of every regressor in
            [0, 1) (default: 0.5).
        exog_scale (float): Std of the shared effects and of a regressor's
            effect on its own target (default: 1.0).
        exog_cross_scale (float): Std of the total effect of the other
            targets' regressors on one target (default: 0.0).
        cross_structure (str): 'dense', 'sparse' or 'clusters'
            (default: 'dense').
        sparsity (float): Nonzero share of off-diagonal lags under 'sparse'
            (default: 0.1).
        n_clusters (int | None): Contiguous target clusters; required for
            'clusters' (default: None).
        coef_matrices (list | None): Fixed, stable lag matrices of shape
            ``(lag_order, N, N)``; ``n_targets`` must be ``(N, N)``
            (default: None).
        intercept (list[float] | None): Intercept of length ``N``;
            ``n_targets`` must be ``(N, N)`` (default: zeros).
        innovation_covariance (list | None): Symmetric positive-definite
            ``(N, N)`` innovation covariance; ``n_targets`` must be ``(N, N)``
            (default: identity).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["varx"] = "varx"
    n_targets: tuple[int, int] = (2, 6)
    lag_order: int = Field(default=1, ge=1)
    n_shared: int = Field(default=0, ge=0)
    n_future: int = Field(default=1, ge=0)
    n_past: int = Field(default=0, ge=0)
    exog_persistence: float = Field(default=0.5, ge=0.0, lt=1.0)
    exog_scale: float = Field(default=1.0, ge=0.0)
    exog_cross_scale: float = Field(default=0.0, ge=0.0)
    cross_structure: Literal["dense", "sparse", "clusters"] = "dense"
    sparsity: float = Field(default=0.1, gt=0.0, le=1.0)
    n_clusters: int | None = Field(default=None, ge=1)
    coef_matrices: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    intercept: tuple[float, ...] | None = None
    innovation_covariance: tuple[tuple[float, ...], ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> VARXSpec:
        lo, hi = self.n_targets
        if not 1 <= lo <= hi:
            raise ValueError("n_targets must satisfy 1 <= low <= high")
        if self.cross_structure == "clusters" and self.n_clusters is None:
            raise ValueError("cross_structure='clusters' requires n_clusters")
        if self.n_clusters is not None and self.n_clusters > lo:
            raise ValueError("n_clusters exceeds the smallest target count")
        fixed = {
            "coef_matrices": None
            if not self.coef_matrices
            else len(self.coef_matrices[0]),
            "intercept": None if self.intercept is None else len(self.intercept),
            "innovation_covariance": None
            if self.innovation_covariance is None
            else len(self.innovation_covariance),
        }
        for name, size in fixed.items():
            if size is not None and (lo, hi) != (size, size):
                raise ValueError(f"{name} fixes n_targets to ({size}, {size})")
        if self.coef_matrices is not None:
            mats = np.asarray(self.coef_matrices, dtype=np.float64)
            if mats.shape != (self.lag_order, lo, lo):
                raise ValueError(
                    f"coef_matrices must have shape (lag_order, N, N) = "
                    f"({self.lag_order}, {lo}, {lo}), got {mats.shape}"
                )
            if not np.isfinite(mats).all():
                raise ValueError("coef_matrices must be finite")
            if companion_spectral_radius(list(mats)) >= 1.0:
                raise ValueError("coef_matrices define an unstable VAR")
        if self.intercept is not None and not np.isfinite(self.intercept).all():
            raise ValueError("intercept must be finite")
        if self.innovation_covariance is not None:
            validate_covariance(self.innovation_covariance, lo)
        return self

    @property
    def largest_lag(self) -> int:
        """Largest lag of the process."""
        return self.lag_order

    def generator_specs(self) -> list[GeneratorSpec]:
        """VARX draws no generator series."""
        return []

    def _check_prior(self, prior: GroupPrior) -> None:
        _reject_latent_overlays(prior)

    def _plan(self, prior: GroupPrior, key: list[int], given: Any = None) -> _VARXPlan:
        rng = np.random.default_rng(key)
        frame = prior._frame(key, rng)
        total = frame["total"]
        n = int(rng.integers(self.n_targets[0], self.n_targets[1] + 1))
        clusters = (
            None if self.n_clusters is None else np.arange(n) * self.n_clusters // n
        )
        if self.coef_matrices is not None:
            lag_matrices = np.asarray(self.coef_matrices, dtype=np.float64)
        else:
            lag_matrices = _varx_lag_matrices(self, n, clusters, rng)
        fields: dict[str, Any] = {
            "n": n,
            "clusters": clusters,
            "lag_matrices": lag_matrices,
            "intercept": np.zeros(n)
            if self.intercept is None
            else np.asarray(self.intercept, dtype=np.float64),
            "covariance": np.eye(n)
            if self.innovation_covariance is None
            else np.asarray(self.innovation_covariance, dtype=np.float64),
            "shared_effects": rng.normal(0.0, self.exog_scale, (n, self.n_shared)),
            "future_effects": _varx_effects(self, self.n_future, n, rng),
            "past_effects": _varx_effects(self, self.n_past, n, rng),
            "shared_shocks": rng.standard_normal((total, self.n_shared)),
            "future_shocks": rng.standard_normal((total, n, self.n_future)),
            "past_shocks": rng.standard_normal((total, n, self.n_past)),
            "innovations": rng.standard_normal((total, n)),
        }
        n_channels = n + self.n_shared + n * (self.n_future + self.n_past)
        return _VARXPlan(**frame, **fields, order=rng.permutation(n_channels))

    def _finish(
        self, prior: GroupPrior, draft: Draft, recipes: bool, components: bool
    ) -> Finished | str:
        plan = draft.plan
        assert isinstance(plan, _VARXPlan)
        n, total, phi = plan.n, plan.total, self.exog_persistence
        shared = _unit_ar1(plan.shared_shocks, phi)
        future = _unit_ar1(plan.future_shocks, phi)
        past = _unit_ar1(plan.past_shocks, phi)
        innovations = plan.innovations @ np.linalg.cholesky(plan.covariance).T
        drive = plan.intercept + shared @ plan.shared_effects.T + innovations
        if self.n_future:
            drive += np.einsum("kij,tjk->ti", plan.future_effects, future)
        if self.n_past:
            drive[1:] += np.einsum("kij,tjk->ti", plan.past_effects, past[:-1])
        y = _rs_groups.var_filter(
            np.ascontiguousarray(drive).ravel(),
            n,
            np.ascontiguousarray(plan.lag_matrices).ravel(),
            self.lag_order,
        ).reshape(total, n)
        if not _ok(y[prior.burn_in :]):
            return "VARX targets not finite or too large"

        latent = [y[:, i] for i in range(n)]
        layout: list[dict[str, Any]] = [
            {"kind": "target", "series": i, "index": 0} for i in range(n)
        ]
        roles = ["target"] * n
        for k in range(self.n_shared):
            latent.append(shared[:, k])
            layout.append({"kind": "shared", "series": None, "index": k})
            roles.append("future")
        for kind, values, role in (
            ("future", future, "future"),
            ("past", past, "past"),
        ):
            for i in range(n):
                for k in range(values.shape[2]):
                    latent.append(values[:, i, k])
                    layout.append({"kind": kind, "series": i, "index": k})
                    roles.append(role)
        channels, out_roles, position = prior._emit(
            np.stack(latent), roles, plan.order, plan.length
        )
        if not recipes:
            return Finished(channels, out_roles, {})
        for j, entry in enumerate(layout):
            entry["channel"] = position[j]
            entry["role"] = roles[j]
        recipe = {
            "length": plan.length,
            "burn_in": prior.burn_in,
            "null": self.n_shared + self.n_future + self.n_past == 0,
            "channels": layout,
            "process": _jsonable(
                {
                    "lag_matrices": plan.lag_matrices,
                    "intercept": plan.intercept,
                    "shared_effects": plan.shared_effects,
                    "future_effects": plan.future_effects,
                    "past_effects": plan.past_effects,
                    "innovation_covariance": plan.covariance,
                    "exog_persistence": phi,
                    "clusters": plan.clusters,
                }
            ),
            "fallback": None,
        }
        return Finished(channels, out_roles, recipe)


@dataclass(frozen=True)
class VARXTruth:
    """The process behind one :class:`VARXSpec` group.

    Shapes use ``N`` targets, ``p`` lags and ``S``/``F``/``H`` shared,
    future-known and past-only regressors. ``clusters`` holds every target's
    cluster (None without clusters).
    """

    lag_matrices: np.ndarray  # (p, N, N)
    intercept: np.ndarray  # (N,)
    shared_effects: np.ndarray  # (N, S)
    future_effects: np.ndarray  # (F, N, N)
    past_effects: np.ndarray  # (H, N, N)
    innovation_covariance: np.ndarray  # (N, N)
    exog_persistence: float
    clusters: np.ndarray | None  # (N,)

    @classmethod
    def from_recipe(cls, recipe: dict) -> VARXTruth:
        """Rebuild the truth of a VARX group from its full recipe, validating
        the recipe's version and array shapes."""
        if "control" in recipe:
            raise ValueError(
                "control groups have no single VARX process; use the source "
                "group's recipe"
            )
        if recipe.get("mechanism") != "varx":
            raise ValueError("recipe is not a VARX group")
        if recipe.get("overlays") is not None or "observation" in recipe:
            raise ValueError(
                "overlaid or observed groups no longer follow the VARX process; "
                "use a prior without overlays"
            )
        if recipe.get("version") != RECIPE_VERSION:
            raise ValueError("recipe version does not match this SynForecast")
        if "process" not in recipe:
            raise ValueError("recipe has no process; sample with recipes=True")
        process = recipe["process"]

        def arr(name: str, ndim: int) -> np.ndarray:
            a = np.asarray(process[name], dtype=np.float64)
            if a.ndim != ndim or not np.isfinite(a).all():
                raise ValueError(f"process['{name}'] must be a finite {ndim}-D array")
            return a

        lags = arr("lag_matrices", 3)
        p, n, _ = lags.shape
        intercept = arr("intercept", 1)
        shared = arr("shared_effects", 2)
        cov = arr("innovation_covariance", 2)
        # Effects of absent regressor kinds serialize as empty lists
        future, past = (
            np.zeros((0, n, n)) if not process[name] else arr(name, 3)
            for name in ("future_effects", "past_effects")
        )
        shapes_ok = (
            lags.shape == (p, n, n)
            and intercept.shape == (n,)
            and shared.shape[0] == n
            and future.shape[1:] == (n, n)
            and past.shape[1:] == (n, n)
            and cov.shape == (n, n)
        )
        if not shapes_ok:
            raise ValueError("recipe process arrays have inconsistent shapes")
        clusters = process["clusters"]
        if clusters is not None:
            clusters = np.asarray(clusters, dtype=np.int64)
            if clusters.shape != (n,):
                raise ValueError("process['clusters'] must have one entry per target")
        return cls(
            lag_matrices=lags,
            intercept=intercept,
            shared_effects=shared,
            future_effects=future,
            past_effects=past,
            innovation_covariance=cov,
            exog_persistence=float(process["exog_persistence"]),
            clusters=clusters,
        )

    @staticmethod
    def split(group: Group) -> dict[str, np.ndarray]:
        """Channels of a VARX group by kind, in target and regressor order:
        ``y`` ``(T, N)``, ``shared`` ``(T, S)``, ``future`` ``(T, N, F)`` and
        ``past`` ``(T, N, H)``."""
        recipe = group.recipe
        if recipe.get("mechanism") != "varx" or "channels" not in recipe:
            raise ValueError("split needs an unshuffled VARX group with its recipe")
        layout = recipe["channels"]
        if len(layout) != group.values.shape[0]:
            raise ValueError("recipe channel layout does not match the group")
        n = sum(c["kind"] == "target" for c in layout)
        counts = {
            kind: sum(c["kind"] == kind for c in layout)
            for kind in ("shared", "future", "past")
        }
        if n == 0 or counts["future"] % n or counts["past"] % n:
            raise ValueError("recipe channel layout is inconsistent")
        f, h = counts["future"] // n, counts["past"] // n
        length = group.length
        out = {
            "y": np.empty((length, n)),
            "shared": np.empty((length, counts["shared"])),
            "future": np.empty((length, n, f)),
            "past": np.empty((length, n, h)),
        }
        for c in layout:
            values = group.values[c["channel"]]
            if c["kind"] == "target":
                out["y"][:, c["series"]] = values
            elif c["kind"] == "shared":
                out["shared"][:, c["index"]] = values
            else:
                out[c["kind"]][:, c["series"], c["index"]] = values
        return out

    def forecast(
        self,
        y: np.ndarray,
        shared: np.ndarray,
        future: np.ndarray,
        past: np.ndarray,
        h: int,
    ) -> np.ndarray:
        """Conditional-mean forecast ``(h, N)`` after the last row of ``y``.

        The optimal squared-error forecast of the process, an oracle for
        benchmarking. ``y`` is the history ``(T, N)`` with ``T >= p``;
        ``shared`` ``(h, S)`` and ``future`` ``(h, N, F)`` hold the
        future-known regressors of the forecast periods; ``past`` ``(N, H)``
        holds the past-only regressors at the last observed period, whose
        later values are replaced by their AR(1) expectation.
        """
        p = self.lag_matrices.shape[0]
        if y.shape[0] < p:
            raise ValueError(f"y needs at least {p} rows, got {y.shape[0]}")
        state = list(y[-p:])
        past_now = np.asarray(past, dtype=np.float64)
        out = np.empty((h, y.shape[1]))
        for s in range(h):
            value = self.intercept + self.shared_effects @ shared[s]
            for lag in range(p):
                value = value + self.lag_matrices[lag] @ state[-1 - lag]
            for k in range(self.future_effects.shape[0]):
                value = value + self.future_effects[k] @ future[s, :, k]
            for k in range(self.past_effects.shape[0]):
                value = value + self.past_effects[k] @ past_now[:, k]
            past_now = past_now * self.exog_persistence
            out[s] = value
            state.append(value)
        return out

    def forecast_group(self, group: Group, origin: int, h: int) -> np.ndarray:
        """Oracle forecast ``(h, N)`` of a VARX group from ``origin``: the
        targets before ``origin`` are history and the future-known regressors
        of ``origin, ..., origin + h - 1`` are known."""
        if not 1 <= origin <= group.length - h:
            raise ValueError("origin must leave h periods inside the group")
        parts = self.split(group)
        return self.forecast(
            parts["y"][:origin],
            parts["shared"][origin : origin + h],
            parts["future"][origin : origin + h],
            parts["past"][origin - 1],
            h,
        )


def _varx_lag_matrices(
    spec: VARXSpec, n: int, clusters: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """Random stable lag matrices of the configured structure."""
    mats = []
    for lag in range(spec.lag_order):
        if spec.cross_structure == "dense":
            mats.append(rng.uniform(-0.3, 0.3, (n, n)) * 0.7**lag)
            continue
        own = np.diag(rng.uniform(0.2, 0.6, n))
        if spec.cross_structure == "sparse":
            mask = rng.random((n, n)) < spec.sparsity
            np.fill_diagonal(mask, False)
            cross = mask * rng.uniform(-0.5, 0.5, (n, n))
        else:
            assert clusters is not None
            sizes = np.bincount(clusters)
            totals = rng.uniform(-0.5, 0.5, (n, len(sizes)))
            cross = (totals / sizes)[:, clusters]
        mats.append((own + cross) * 0.7**lag)
    return np.stack(stabilize(mats, VAR_STABILITY))


def _varx_effects(
    spec: VARXSpec, n_regressors: int, n: int, rng: np.random.Generator
) -> np.ndarray:
    """``(n_regressors, N, N)`` regressor effects: own effects on the
    diagonal, cross effects off it."""
    out = np.zeros((n_regressors, n, n))
    for k in range(n_regressors):
        if spec.exog_cross_scale > 0 and n > 1:
            scale = spec.exog_cross_scale / np.sqrt(n - 1)
            out[k] = rng.normal(0.0, scale, (n, n))
        np.fill_diagonal(out[k], rng.normal(0.0, spec.exog_scale, n))
    return out
