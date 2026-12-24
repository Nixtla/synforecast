"""Price generator: a regular price with rare changes and promotions."""

from typing import ClassVar

import numpy as np
from pydantic import Field, field_validator

from synforecast._lib import covariates as _rs_cov
from synforecast.base import BaseGenerator, Nature


class PriceGenerator(BaseGenerator):
    """Generate listed prices: a regular price, rare changes and promotions.

    The log regular price starts log-uniform in ``price`` and moves by
    ``N(0, change_std^2)`` at each change. Promotions alternate with regular
    periods as in :class:`EventGenerator` and cut the price by a discount
    drawn per promotion. Each series draws its own change rate, promotion
    share and mean promotion length.

    Args:
        min_length (int): Minimum length of each series.
        max_length (int): Maximum length of each series.
        freq (str | int): Pandas offset alias or an integer time step.
        price (tuple[float, float]): Range of the first regular price,
            log-uniform (default: (1, 100)).
        change_rate (tuple[float, float]): Range of the per-step probability
            of a regular price change (default: (0.002, 0.02)).
        change_std (float): Std of a change of the log price (default: 0.05).
        promo_share (tuple[float, float]): Range of the share of steps on
            promotion (default: (0.03, 0.2)).
        promo_duration (tuple[float, float]): Range of the mean promotion
            length in steps, log-uniform (default: (3, 14)).
        discount (tuple[float, float]): Range of the relative discount,
            uniform per promotion (default: (0.1, 0.4)).
        decimals (int | None): Decimals of the listed price, which never
            rounds to zero; None keeps it unrounded (default: 2).
        seed (int | None): Random seed for reproducibility (default: None).
    """

    nature: ClassVar[Nature] = "price"

    price: tuple[float, float] = Field(
        default=(1.0, 100.0), description="Range of the first regular price"
    )
    change_rate: tuple[float, float] = Field(
        default=(0.002, 0.02), description="Range of the price change probability"
    )
    change_std: float = Field(
        default=0.05, ge=0, allow_inf_nan=False, description="Std of a log change"
    )
    promo_share: tuple[float, float] = Field(
        default=(0.03, 0.2), description="Range of the share of promotion steps"
    )
    promo_duration: tuple[float, float] = Field(
        default=(3.0, 14.0), description="Range of the mean promotion length"
    )
    discount: tuple[float, float] = Field(
        default=(0.1, 0.4), description="Range of the relative discount"
    )
    decimals: int | None = Field(
        default=2, ge=0, le=9, description="Decimals of the listed price"
    )

    @field_validator("price")
    @classmethod
    def _check_price(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 < value[0] <= value[1] < np.inf:
            raise ValueError("price must satisfy 0 < low <= high")
        return value

    @field_validator("promo_duration")
    @classmethod
    def _check_duration(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 1.0 <= value[0] <= value[1] < np.inf:
            raise ValueError("promo_duration must satisfy 1 <= low <= high")
        return value

    @field_validator("change_rate", "promo_share", "discount")
    @classmethod
    def _check_fraction(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 <= value[0] <= value[1] < 1.0:
            raise ValueError("must satisfy 0 <= low <= high < 1")
        return value

    def _get_batch_params(self) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array(
                [
                    *self.price,
                    *self.change_rate,
                    self.change_std,
                    *self.promo_share,
                    *self.promo_duration,
                    *self.discount,
                    -1.0 if self.decimals is None else float(self.decimals),
                ]
            ),
            [],
        )

    def generate_single_series(self, length: int) -> np.ndarray:
        """Generate one price series of ``length`` steps."""
        seed = int(self.rng.integers(0, 2**63))
        return _rs_cov.price(length, self._get_batch_params()[0].tolist(), seed)
