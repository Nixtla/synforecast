"""Event generator: promotions, closures, holidays and other on/off covariates."""

from typing import ClassVar, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from synforecast._lib import covariates as _rs_cov
from synforecast.base import BaseGenerator, Nature


class EventGenerator(BaseGenerator):
    """Generate event series: 0 at rest, the event's depth while active.

    Off and on runs alternate with geometric lengths, started from the
    stationary state, so the long-run share of active steps is the series'
    active share (an off run has at least one step, which caps the share for
    short events). Each series draws its own active share and mean duration;
    each event draws its own depth. With ``period`` set, events recur every
    ``period`` steps at a random phase and last the drawn duration, which is
    then drawn below ``period`` so that every period has a step at rest.

    Args:
        min_length (int): Minimum length of each series.
        max_length (int): Maximum length of each series.
        freq (str | int): Pandas offset alias or an integer time step.
        active_share (tuple[float, float]): Range of the share of active
            steps, uniform; unused with ``period`` (default: (0.02, 0.15)).
        duration (tuple[float, float]): Range of the mean event length in
            steps, log-uniform, at least 1; with ``period`` the range ends at
            ``period - 1`` at the latest and must start below ``period``
            (default: (1, 24)).
        depth (tuple[float, float]): Range of the event size, uniform per
            event; (1, 1) gives a 0/1 flag (default: (1, 1)).
        period (int | None): Recurrence period in steps (default: None).
        seed (int | None): Random seed for reproducibility (default: None).
    """

    nature: ClassVar[Nature] = "events"

    active_share: tuple[float, float] = Field(
        default=(0.02, 0.15), description="Range of the share of active steps"
    )
    duration: tuple[float, float] = Field(
        default=(1.0, 24.0), description="Range of the mean event length"
    )
    depth: tuple[float, float] = Field(
        default=(1.0, 1.0), description="Range of the event size"
    )
    period: int | None = Field(default=None, ge=2, description="Recurrence period")

    @field_validator("active_share")
    @classmethod
    def _check_share(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 <= value[0] <= value[1] < 1.0:
            raise ValueError("active_share must satisfy 0 <= low <= high < 1")
        return value

    @field_validator("duration")
    @classmethod
    def _check_duration(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 1.0 <= value[0] <= value[1] < np.inf:
            raise ValueError("duration must satisfy 1 <= low <= high")
        return value

    @field_validator("depth")
    @classmethod
    def _check_depth(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 < value[0] <= value[1] < np.inf:
            raise ValueError("depth must satisfy 0 < low <= high")
        return value

    @model_validator(mode="after")
    def _check_period(self) -> Self:
        if self.period is not None and self.duration[0] > self.period - 1:
            raise ValueError("duration must start below period")
        return self

    def _get_batch_params(self) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array(
                [
                    *self.active_share,
                    *self.duration,
                    *self.depth,
                    float(self.period or 0),
                ]
            ),
            [],
        )

    def generate_single_series(self, length: int) -> np.ndarray:
        """Generate one event series of ``length`` steps."""
        seed = int(self.rng.integers(0, 2**63))
        return _rs_cov.event(length, self._get_batch_params()[0].tolist(), seed)
