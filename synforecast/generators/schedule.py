"""Schedule generator: repeating integer levels such as staffing or shifts."""

from typing import ClassVar

import numpy as np
from pydantic import Field, field_validator

from synforecast._lib import covariates as _rs_cov
from synforecast.base import BaseGenerator, Nature


class ScheduleGenerator(BaseGenerator):
    """Generate a schedule that repeats every ``period`` steps.

    The period is cut at random into segments. Each segment runs at a uniform
    share of the peak, rounded to an integer, or is closed (0) with
    probability ``p_closed``; one segment always runs at the peak. With
    probability ``p_change`` the peak is redrawn once, at a uniform time.

    Args:
        min_length (int): Minimum length of each series.
        max_length (int): Maximum length of each series.
        freq (str | int): Pandas offset alias or an integer time step.
        period (int): Period in steps (default: 24).
        segments (tuple[int, int]): Inclusive range of the segment count,
            capped at the period (default: (2, 6)).
        peak (tuple[int, int]): Inclusive range of the peak level
            (default: (1, 12)).
        p_closed (float): Probability that a segment is closed (default: 0.3).
        p_change (float): Probability of one peak change (default: 0.3).
        seed (int | None): Random seed for reproducibility (default: None).
    """

    nature: ClassVar[Nature] = "planned"

    period: int = Field(default=24, ge=1, le=1_000_000, description="Period in steps")
    segments: tuple[int, int] = Field(
        default=(2, 6), description="Range of the segment count"
    )
    peak: tuple[int, int] = Field(default=(1, 12), description="Range of the peak")
    p_closed: float = Field(
        default=0.3, ge=0, le=1, description="Probability of a closed segment"
    )
    p_change: float = Field(
        default=0.3, ge=0, le=1, description="Probability of a peak change"
    )

    @field_validator("segments", "peak")
    @classmethod
    def _check_count(cls, value: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= value[0] <= value[1]:
            raise ValueError("must satisfy 1 <= low <= high")
        return value

    def _get_batch_params(self) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array(
                [
                    float(self.period),
                    *map(float, self.segments),
                    *map(float, self.peak),
                    self.p_closed,
                    self.p_change,
                ]
            ),
            [],
        )

    def generate_single_series(self, length: int) -> np.ndarray:
        """Generate one schedule of ``length`` steps."""
        seed = int(self.rng.integers(0, 2**63))
        return _rs_cov.schedule(length, self._get_batch_params()[0].tolist(), seed)
