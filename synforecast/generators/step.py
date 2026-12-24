"""Step generator: piecewise-constant levels such as setpoints and capacities."""

from typing import ClassVar, Literal

import numpy as np
from pydantic import Field, field_validator

from synforecast._lib import covariates as _rs_cov
from synforecast.base import BaseGenerator, Nature

_LEVELS = {"normal": 0, "binary": 1, "walk": 2, "lognormal": 3}


class StepGenerator(BaseGenerator):
    """Generate levels that hold for geometric times, then jump.

    Each series draws its own mean hold time. Levels are:

    - ``"normal"``: independent ``N(0, level_std^2)`` (setpoints);
    - ``"binary"``: 0 or 1 with equal probability (switched inputs);
    - ``"walk"``: a random walk with ``N(0, level_std^2)`` steps;
    - ``"lognormal"``: independent ``exp(N(0, level_std^2))``, positive
      (capacities, staffing).

    A trailing mean over ``ramp`` steps turns the jumps into linear ramps.

    Args:
        min_length (int): Minimum length of each series.
        max_length (int): Maximum length of each series.
        freq (str | int): Pandas offset alias or an integer time step.
        hold (tuple[float, float]): Range of the mean hold time in steps,
            log-uniform, at least 1 (default: (20, 200)).
        levels (str): 'normal', 'binary', 'walk' or 'lognormal'
            (default: 'normal').
        level_std (float): Std of the levels, walk steps or log levels; unused
            by 'binary' (default: 1.0).
        ramp (tuple[int, int]): Inclusive range of the ramp length; (1, 1)
            jumps (default: (1, 1)).
        seed (int | None): Random seed for reproducibility (default: None).
    """

    nature: ClassVar[Nature] = "planned"

    hold: tuple[float, float] = Field(
        default=(20.0, 200.0), description="Range of the mean hold time"
    )
    levels: Literal["normal", "binary", "walk", "lognormal"] = Field(
        default="normal", description="Level distribution"
    )
    level_std: float = Field(
        default=1.0, gt=0, allow_inf_nan=False, description="Std of the levels"
    )
    ramp: tuple[int, int] = Field(default=(1, 1), description="Range of ramp lengths")

    @field_validator("hold")
    @classmethod
    def _check_hold(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 1.0 <= value[0] <= value[1] < np.inf:
            raise ValueError("hold must satisfy 1 <= low <= high")
        return value

    @field_validator("ramp")
    @classmethod
    def _check_ramp(cls, value: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= value[0] <= value[1]:
            raise ValueError("ramp must satisfy 1 <= low <= high")
        return value

    def _get_batch_params(self) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array(
                [
                    *self.hold,
                    float(_LEVELS[self.levels]),
                    self.level_std,
                    *map(float, self.ramp),
                ]
            ),
            [],
        )

    def generate_single_series(self, length: int) -> np.ndarray:
        """Generate one step series of ``length`` steps."""
        seed = int(self.rng.integers(0, 2**63))
        return _rs_cov.step(length, self._get_batch_params()[0].tolist(), seed)
