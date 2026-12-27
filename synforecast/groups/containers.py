from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

import narwhals.stable.v2 as nw
import numpy as np
from pydantic import Field, model_validator

from synforecast.groups.base import RECIPE_VERSION, _check_range, _Spec

_OBSERVATION_STREAM = 29
# Sub-stream of an observation plan's future cuts, separate so other draws stay
_CUT_STREAM = 1


class ObservationSpec(_Spec):
    """Which covariates of a group are available: drops and block missingness.

    The plan is a pure function of ``(seed, group_id)`` and covers ``slots``
    covariate positions (covariates in channel order): with probability
    ``p_drop_all`` every covariate is unavailable; each slot is unavailable
    with probability ``p_drop_channel``; each slot gets block missingness
    with probability ``p_missing_channel``, at a rate ``U(missing_rate)`` in
    blocks of ``missing_block`` steps (both ends inclusive). Unavailable
    covariates become all-NaN and missing steps NaN; targets are never
    touched and no value is synthesized. The random stream is
    ``numpy.random.default_rng([seed, group_id, 29])``, drawn in this order:
    the drop-all flag, the per-slot drop flags, then per slot its missingness
    flag, rate, block length and block starts (drawn for every slot, used
    only where the flag is set).

    A future cut makes a known-future covariate unknown from some step of the
    horizon on, as a forecast that does not reach the end of the horizon. It
    needs groups with a forecast origin (``GroupPrior(horizon=...)``) and has
    its own random stream.

    Args:
        p_drop_all (float): Probability that no covariate is available
            (default: 0.0).
        p_drop_channel (float): Per-slot probability of an unavailable
            covariate (default: 0.0).
        p_missing_channel (float): Per-slot probability of block missingness
            (default: 0.0).
        missing_rate (tuple[float, float]): Range of the missing share
            (default: (0.02, 0.2)).
        missing_block (tuple[int, int]): Range of the block length, inclusive
            (default: (2, 20)).
        p_future_cut (float): Per-slot probability that a known-future
            covariate ends at a uniform step after the origin (default: 0.0).
        slots (int): Covariate slots the plan covers; groups with more
            covariates are rejected.
    """

    _optional: ClassVar[frozenset[str]] = frozenset({"p_future_cut"})

    p_drop_all: float = Field(default=0.0, ge=0.0, le=1.0)
    p_drop_channel: float = Field(default=0.0, ge=0.0, le=1.0)
    p_missing_channel: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_rate: tuple[float, float] = (0.02, 0.2)
    missing_block: tuple[int, int] = (2, 20)
    p_future_cut: float = Field(default=0.0, ge=0.0, le=1.0)
    slots: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> ObservationSpec:
        _check_range("missing_rate", self.missing_rate, 0.0, 1.0)
        lo, hi = self.missing_block
        if not 1 <= lo <= hi:
            raise ValueError("missing_block must satisfy 1 <= low <= high")
        return self

    def plan(
        self, seed: int, group_id: int, length: int
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """The plan of one group: drop-all flag, per-slot drop flags
        ``(slots,)`` and per-slot missing masks ``(slots, length)``."""
        rng = np.random.default_rng([int(seed), int(group_id), _OBSERVATION_STREAM])
        drop_all = bool(rng.random() < self.p_drop_all)
        dropped = rng.random(self.slots) < self.p_drop_channel
        missing = np.zeros((self.slots, int(length)), dtype=bool)
        lo, hi = self.missing_block
        for slot in range(self.slots):
            has_missing = rng.random() < self.p_missing_channel
            rate = float(rng.uniform(*self.missing_rate))
            block = int(rng.integers(lo, hi + 1))
            starts = rng.integers(
                0,
                max(int(length) - block, 1),
                size=max(int(np.ceil(rate * length / block)), 1),
            )
            if has_missing:
                for start in starts:
                    missing[slot, start : start + block] = True
        return drop_all, dropped, missing

    def cuts(self, seed: int, group_id: int, origin: int, length: int) -> np.ndarray:
        """Per slot, the first unknown step of a future cut ``(slots,)``;
        ``length`` where nothing is cut. At least the first step after the
        origin stays known."""
        rng = np.random.default_rng(
            [int(seed), int(group_id), _OBSERVATION_STREAM, _CUT_STREAM]
        )
        cut = rng.random(self.slots) < self.p_future_cut
        first = min(origin + 1, length)
        steps = first + np.floor(rng.random(self.slots) * (length - first))
        return np.where(cut, steps, length).astype(np.int64)


@dataclass(frozen=True)
class Group:
    """One sampled group of aligned channels.

    Attributes:
        group_id (int): Group identifier, unique within a sampling stream.
        timestamps (np.ndarray): Shared timestamps or integer time indices.
        values (np.ndarray): Channel values, shape ``(n_channels, length)``.
        roles (tuple[str, ...]): Role of every channel: 'target', 'future'
            or 'past'.
        recipe (dict): Versioned ground truth of the group, JSON-serializable.
        components (dict | None): For regression mechanisms sampled with
            ``components=True``: the target's ``base`` and the applied
            ``effect`` on the emitted window (additive, or log-space under
            multiplicative composition), before target AR feedback, rules and
            a late start with its ramp.
        origin (int | None): First step after the forecast origin, for priors
            with a ``horizon``.
    """

    group_id: int
    timestamps: np.ndarray
    values: np.ndarray
    roles: tuple[str, ...]
    recipe: dict = field(repr=False)
    components: dict | None = field(default=None, repr=False)
    origin: int | None = None

    @property
    def target_indices(self) -> list[int]:
        """Channel indices of the targets."""
        return [i for i, role in enumerate(self.roles) if role == "target"]

    @property
    def target_index(self) -> int:
        """Channel index of the target, for groups with exactly one target."""
        targets = self.target_indices
        if len(targets) != 1:
            raise ValueError(
                f"group has {len(targets)} targets; use target_indices instead"
            )
        return targets[0]

    @property
    def covariate_indices(self) -> list[int]:
        """Channel indices of the covariates."""
        return [i for i, role in enumerate(self.roles) if role != "target"]

    @property
    def length(self) -> int:
        """Number of time steps."""
        return self.values.shape[1]

    def observe(self, spec: ObservationSpec, seed: int) -> Group:
        """This group under the observation plan of ``spec`` for
        ``(seed, group_id)``: unavailable covariates become all-NaN and missing
        steps NaN; targets, roles and timestamps are unchanged.

        Covariate ``k`` (in channel order) takes plan slot ``k``. The plan is
        keyed by this group's ID, so a control group from
        :meth:`GroupBatch.shuffle_covariates` gets its receiver's plan. The
        recipe gains an ``observation`` record (spec, seed, drop-all flag,
        ``unavailable`` channels, ``missing`` steps per channel, and with
        ``p_future_cut`` the first unknown step of every cut channel);
        :meth:`GroupPrior.replay` re-applies it.
        """
        if "observation" in self.recipe:
            raise ValueError("group is already observed")
        covariates = self.covariate_indices
        if len(covariates) > spec.slots:
            raise ValueError(
                f"group {self.group_id} has {len(covariates)} covariates > "
                f"{spec.slots} observation slots"
            )
        drop_all, dropped, missing = spec.plan(seed, self.group_id, self.length)
        cuts = None
        if spec.p_future_cut > 0:
            if self.origin is None:
                raise ValueError(
                    "p_future_cut needs a forecast origin; sample the group from "
                    "a GroupPrior with a horizon"
                )
            cuts = spec.cuts(seed, self.group_id, self.origin, self.length)
        future_cut = {}
        values = np.array(self.values, dtype=np.float64, copy=True)
        unavailable, missing_steps = [], {}
        for slot, channel in enumerate(covariates):
            if drop_all or dropped[slot]:
                values[channel] = np.nan
                unavailable.append(channel)
                continue
            values[channel] = np.where(missing[slot], np.nan, values[channel])
            missing_steps[str(channel)] = int(missing[slot].sum())
            if (
                cuts is not None
                and cuts[slot] < self.length
                and self.roles[channel] == "future"
            ):
                values[channel, cuts[slot] :] = np.nan
                future_cut[str(channel)] = int(cuts[slot])
        recipe = dict(self.recipe)
        recipe["observation"] = {
            "spec": spec.model_dump(mode="json"),
            "seed": int(seed),
            "drop_all": drop_all,
            "unavailable": unavailable,
            "missing": missing_steps,
        }
        if cuts is not None:
            recipe["observation"]["future_cut"] = future_cut
        return replace(self, values=values, recipe=recipe)


@dataclass(frozen=True)
class GroupBatch:
    """Groups sampled by one :meth:`GroupPrior.sample` call."""

    groups: tuple[Group, ...]
    time_dtype: str = "datetime64[ns]"

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[Group]:
        return iter(self.groups)

    def __getitem__(self, index: int) -> Group:
        return self.groups[index]

    @property
    def diagnostics(self) -> dict[str, int]:
        """Counts of null groups, redraws, composition fallbacks, generator
        noise fallbacks and shuffled controls (counted on their source
        groups)."""
        recipes = [g.recipe.get("source", g.recipe) for g in self.groups]
        return {
            "n_groups": len(self.groups),
            "n_null": sum(bool(r.get("null")) for r in recipes),
            "n_redrawn": sum(r["attempt"] > 0 for r in recipes),
            "n_fallback": sum(r.get("fallback") is not None for r in recipes),
            "n_generator_fallback": sum(
                bool(r.get("generator_fallbacks")) for r in recipes
            ),
            "n_controls": sum("control" in g.recipe for g in self.groups),
        }

    def to_padded(
        self,
        max_channels: int | None = None,
        max_length: int | None = None,
        align: Literal["end", "start"] = "end",
        dtype: Any = np.float32,
    ) -> dict[str, np.ndarray]:
        """Pad the batch into dense arrays for model training.

        Returns a dict with ``values`` ``(B, C, T)`` (padding is 0),
        ``observed`` ``(B, C, T)`` (False for padding and missing values),
        ``target_mask``, ``known_future_mask`` and ``channel_mask``
        ``(B, C)``, and ``lengths`` ``(B,)``. Groups with a forecast origin add
        ``horizon`` ``(B,)``, the forecast steps among the kept steps (0 for
        groups without an origin). ``align='end'`` right-aligns series (left
        padding) so the last observed steps line up; longer groups keep their
        last ``max_length`` steps (``'end'``) or first steps (``'start'``). On
        the time axis of the arrays the origin is therefore at ``T - horizon``
        with ``align='end'`` and at ``lengths - horizon`` with ``'start'``.
        Groups with more channels than ``max_channels`` raise.
        """
        if align not in ("end", "start"):
            raise ValueError("align must be 'end' or 'start'")
        if max_length is not None and max_length < 1:
            raise ValueError("max_length must be positive")
        if max_channels is not None and max_channels < 0:
            raise ValueError("max_channels must be non-negative")
        n = len(self.groups)
        c = max((g.values.shape[0] for g in self.groups), default=0)
        t = max((g.length for g in self.groups), default=0)
        c = c if max_channels is None else max_channels
        t = t if max_length is None else max_length
        values = np.zeros((n, c, t), dtype=dtype)
        observed = np.zeros((n, c, t), dtype=bool)
        target_mask = np.zeros((n, c), dtype=bool)
        known_future = np.zeros((n, c), dtype=bool)
        channel_mask = np.zeros((n, c), dtype=bool)
        lengths = np.zeros(n, dtype=np.int64)
        horizon = np.zeros(n, dtype=np.int64)
        for i, group in enumerate(self.groups):
            k = group.values.shape[0]
            if k > c:
                raise ValueError(f"group {group.group_id} has {k} > {c} channels")
            vals = group.values
            if vals.shape[1] > t:
                vals = vals[:, -t:] if align == "end" else vals[:, :t]
            length = vals.shape[1]
            span = slice(t - length, t) if align == "end" else slice(0, length)
            finite = np.isfinite(vals)
            values[i, :k, span] = np.where(finite, vals, 0.0)
            observed[i, :k, span] = finite
            roles = np.asarray(group.roles)
            target_mask[i, :k] = roles == "target"
            known_future[i, :k] = roles == "future"
            channel_mask[i, :k] = True
            lengths[i] = length
            if group.origin is not None:
                first = group.length - length if align == "end" else 0
                horizon[i] = max(first + length - max(group.origin, first), 0)
        out = {
            "values": values,
            "observed": observed,
            "target_mask": target_mask,
            "known_future_mask": known_future,
            "channel_mask": channel_mask,
            "lengths": lengths,
        }
        if any(g.origin is not None for g in self.groups):
            out["horizon"] = horizon
        return out

    def to_long(
        self,
        engine: Literal["pandas", "polars", "cudf", "modin", "pyarrow"] = "pandas",
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        group_col: str = "group_id",
        role_col: str = "role",
    ) -> Any:
        """Long format: one row per channel and time step.

        Columns are ``group_col``, ``id_col`` (``"{group}_{channel}"``),
        ``time_col``, ``target_col`` and ``role_col``. Ground truth stays in the
        recipes. Serialization consumes no random draws. For training, prefer
        :meth:`to_padded`, which avoids per-row strings; for covariate-aware
        forecasters that take exogenous columns, use :meth:`to_wide`.
        """
        names = [group_col, id_col, time_col, target_col, role_col]
        if len(set(names)) != len(names):
            raise ValueError("column names must be distinct")
        group_ids, ids, times, values, roles = [], [], [], [], []
        for group in self.groups:
            n_channels, length = group.values.shape
            group_ids.append(np.full(n_channels * length, group.group_id, np.int64))
            ids.append(
                np.repeat([f"{group.group_id}_{c}" for c in range(n_channels)], length)
            )
            times.append(np.tile(group.timestamps, n_channels))
            values.append(group.values.reshape(-1))
            roles.append(np.repeat(np.asarray(group.roles), length))
        result = {
            group_col: np.concatenate(group_ids)
            if group_ids
            else np.empty(0, np.int64),
            id_col: np.concatenate(ids) if ids else np.empty(0, str),
            time_col: np.concatenate(times) if times else np.empty(0, self.time_dtype),
            target_col: np.concatenate(values) if values else np.empty(0),
            role_col: np.concatenate(roles) if roles else np.empty(0, str),
        }
        return nw.DataFrame.from_dict(result, backend=engine).to_native()

    def to_wide(
        self,
        engine: Literal["pandas", "polars", "cudf", "modin", "pyarrow"] = "pandas",
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        group_col: str = "group_id",
        covariate_prefix: str = "exog_",
        past: Literal["keep", "drop"] | int = "keep",
    ) -> Any:
        """Wide format for covariate-aware forecasters: one row per target
        channel and time step, covariates as columns.

        Covariate ``k`` of a group (its k-th covariate in channel order, the
        slot :class:`ObservationSpec` uses) is column
        ``f"{covariate_prefix}{k}"``; groups with fewer covariates have NaN
        there. A group with several targets gives one series per target
        (``id_col`` ``"{group}_{channel}"``, as in :meth:`to_long`), each
        carrying all of the group's covariates; other targets are not added as
        covariates.

        ``past`` sets what happens to past-only covariates, which tools that
        take future exogenous values assume known through the horizon:
        ``"keep"`` emits them unchanged, ``"drop"`` blanks them to NaN (the
        column stays, so slots stay aligned across groups and with
        :class:`ObservationSpec`), and an int ``h >= 1`` lags them ``h`` steps
        (the first ``h`` steps NaN) so they are known ``h`` steps ahead.
        Future-known covariates are never changed.
        """
        if not (
            past in ("keep", "drop")
            or (isinstance(past, int) and not isinstance(past, bool) and past >= 1)
        ):
            raise ValueError("past must be 'keep', 'drop' or a positive int")
        n_cov = max((len(g.covariate_indices) for g in self.groups), default=0)
        cov_cols = [f"{covariate_prefix}{k}" for k in range(n_cov)]
        names = [group_col, id_col, time_col, target_col, *cov_cols]
        if len(set(names)) != len(names):
            raise ValueError("column names must be distinct")
        group_ids, ids, times, targets = [], [], [], []
        covs: list[list[np.ndarray]] = [[] for _ in cov_cols]
        for group in self.groups:
            length = group.length
            channels = [
                self._wide_covariate(group, c, past) for c in group.covariate_indices
            ]
            for t in group.target_indices:
                group_ids.append(np.full(length, group.group_id, np.int64))
                ids.append(np.full(length, f"{group.group_id}_{t}"))
                times.append(group.timestamps)
                targets.append(np.asarray(group.values[t], dtype=np.float64))
                for k in range(n_cov):
                    covs[k].append(
                        channels[k] if k < len(channels) else np.full(length, np.nan)
                    )
        result = {
            group_col: np.concatenate(group_ids)
            if group_ids
            else np.empty(0, np.int64),
            id_col: np.concatenate(ids) if ids else np.empty(0, str),
            time_col: np.concatenate(times) if times else np.empty(0, self.time_dtype),
            target_col: np.concatenate(targets) if targets else np.empty(0),
        }
        for name, parts in zip(cov_cols, covs, strict=True):
            result[name] = np.concatenate(parts)
        return nw.DataFrame.from_dict(result, backend=engine).to_native()

    @staticmethod
    def _wide_covariate(
        group: Group, channel: int, past: Literal["keep", "drop"] | int
    ) -> np.ndarray:
        """Covariate ``channel`` of ``group`` under the ``past`` policy of
        :meth:`to_wide`."""
        values = np.asarray(group.values[channel], dtype=np.float64)
        if group.roles[channel] != "past" or past == "keep":
            return values
        out = np.full(group.length, np.nan)
        if past != "drop" and past < group.length:
            out[past:] = values[: group.length - past]
        return out

    def observe(self, spec: ObservationSpec, seed: int) -> GroupBatch:
        """Every group under its own observation plan (:meth:`Group.observe`);
        apply it after :meth:`shuffle_covariates` so each control group keeps
        its receiver's plan."""
        return GroupBatch(
            tuple(g.observe(spec, seed) for g in self.groups), self.time_dtype
        )

    def shuffle_covariates(self, seed: int) -> GroupBatch:
        """Control batch: each target keeps its own values but gets the whole
        covariate set (values and roles) of another group.

        Donors are drawn among the other groups with the same target and
        covariate counts and at least the receiver's length; their covariates
        are cropped to the receiver's length (their first steps, which keeps
        the crop causal). If no donor is that long, the longest other group is
        used and the control group is cropped to its length (recorded as
        ``cropped_to``) and takes its forecast origin, which its issued
        forecasts are built around (recorded as ``origin``). Every (target count, covariate count) bucket needs at
        least two groups. Whole covariate sets move together, so relations
        between covariates are preserved while their relation to the targets
        is broken. Targets keep their channel positions; the donor's
        covariates fill the covariate positions in order, with their roles.

        A control group's recipe is a control record: ``source`` holds the
        receiving group's recipe, ``covariates_from`` the donor's group ID and
        ``covariate_sources`` which donor channel fills each covariate
        position. Control groups have no single generating process, so
        :meth:`GroupPrior.replay` and :meth:`VARXTruth.from_recipe` reject
        them; replay the source groups instead.
        """
        rng = np.random.default_rng(seed)
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, group in enumerate(self.groups):
            key = (len(group.target_indices), len(group.covariate_indices))
            buckets[key].append(i)
        for members in buckets.values():
            if len(members) < 2:
                raise ValueError(
                    "every (target count, covariate count) bucket needs at least "
                    "two groups"
                )
        shuffled = []
        for i, group in enumerate(self.groups):
            key = (len(group.target_indices), len(group.covariate_indices))
            others = [j for j in buckets[key] if j != i]
            eligible = [j for j in others if self.groups[j].length >= group.length]
            if eligible:
                donor = self.groups[eligible[int(rng.integers(len(eligible)))]]
                length = group.length
            else:
                donor = max((self.groups[j] for j in others), key=lambda g: g.length)
                length = donor.length
            values = group.values[:, :length].copy()
            roles = list(group.roles)
            sources = []
            for dst, src in zip(
                group.covariate_indices, donor.covariate_indices, strict=True
            ):
                values[dst] = donor.values[src, :length]
                roles[dst] = donor.roles[src]
                sources.append({"channel": dst, "donor_channel": src})
            recipe: dict[str, Any] = {
                "version": RECIPE_VERSION,
                "control": "shuffled_covariates",
                "source": group.recipe,
                "covariates_from": donor.group_id,
                "covariate_sources": sources,
            }
            origin = group.origin
            if length < group.length:
                recipe["cropped_to"] = length
                if origin is not None:
                    origin = donor.origin
                    recipe["origin"] = origin
            shuffled.append(
                replace(
                    group,
                    values=values,
                    timestamps=group.timestamps[:length],
                    roles=tuple(roles),
                    recipe=recipe,
                    components=None,
                    origin=origin,
                )
            )
        return GroupBatch(tuple(shuffled), self.time_dtype)
