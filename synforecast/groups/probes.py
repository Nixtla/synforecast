from __future__ import annotations

import numpy as np

from synforecast.groups.fixed import FixedRegressionSpec
from synforecast.groups.prior import GroupPrior
from synforecast.groups.series import GeneratorSpec
from synforecast.groups.terms import Term

_PROBE_RELATIONS: dict[str, tuple[int, list[tuple[str, int, float]]]] = {
    # name: (number of drivers, [(kind, driver, coef), ...])
    "identity": (1, [("linear", 0, 1.0)]),
    "sum": (2, [("linear", 0, 1.0), ("linear", 1, 1.0)]),
    "nonlinear": (
        3,
        [("abs_sqrt", 0, 1.0), ("linear", 1, 1.0), ("quadratic", 2, -1.0)],
    ),
    "quadratic": (1, [("quadratic", 0, 1.0)]),
}


def probe_suite(
    context: int = 24,
    horizon: int = 24,
    target_ar: tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    n_distractors: tuple[int, ...] = (0, 2, 4),
    noise_std: float = 0.1,
    freq: str | int = "h",
) -> dict[str, GroupPrior]:
    """Fixed covariate-extraction probes.

    Relations on unit-variance drivers, with a zero base and small Gaussian
    noise: ``identity`` (``y = x``), ``sum`` (``y = x + w``), ``nonlinear``
    (``y = sqrt|x| + w - z**2``) and ``quadratic`` (``y = x**2``), each with
    target AR feedback ``y[t] += phi * y[t-1]``. Covariates are either known
    in the future and act at lag 0, or observed only in the past and act at
    lag ``horizon``, so the information is available for every lead. Drivers
    are IID Gaussian (``iid``) or a unit-variance AR(1) with coefficient 0.9
    (``smooth``). Distractors are drawn from the same driver spec.

    The task design follows the style of the controlled covariate study of
    Berthelier et al. (2026), https://arxiv.org/abs/2605.12200 (TabPFN-TS vs
    Chronos-2); the exact relations, ranges and driver processes are
    SynForecast's own and not a reproduction of it.

    Pair each probe with :meth:`GroupBatch.shuffle_covariates` and a
    target-only forecast as controls.

    Args:
        context (int): Context length, at least ``horizon`` (default: 24).
        horizon (int): Forecast horizon (default: 24).
        target_ar (tuple[float, ...]): Target AR coefficients
            (default: (0.0, 0.3, 0.6, 0.9)).
        n_distractors (tuple[int, ...]): Distractor counts (default: (0, 2, 4)).
        noise_std (float): Std of the additive noise (default: 0.1).
        freq (str | int): Frequency (default: 'h').

    Returns:
        Dict from probe name ``"{relation}/phi{phi}/{role}/d{n}/{driver}"`` to
        its prior; every prior emits ``context + horizon`` steps.
    """
    from synforecast.generators import SARIMAGenerator

    if context < 1 or horizon < 1:
        raise ValueError("context and horizon must be positive")
    if context < horizon:
        raise ValueError(
            "past-only probes act at lag horizon, so context must be at least "
            "horizon for every lead to see its covariate value"
        )
    order = {"d": 0, "q": 0, "P": 0, "D": 0, "Q": 0}
    drivers = {
        "iid": GeneratorSpec(
            generator=SARIMAGenerator, params={**order, "p": 0, "noise_std": 1.0}
        ),
        "smooth": GeneratorSpec(
            generator=SARIMAGenerator,
            params={
                **order,
                "p": 1,
                "ar_params": [0.9],
                "noise_std": float(np.sqrt(1.0 - 0.81)),
            },
        ),
    }
    length = context + horizon
    probes: dict[str, GroupPrior] = {}
    for relation, (n_drivers, spec_terms) in _PROBE_RELATIONS.items():
        for phi in target_ar:
            for role in ("future", "past"):
                lag = 0 if role == "future" else horizon
                terms = [
                    Term(kind=kind, driver=d, coef=coef, lag=lag)
                    for kind, d, coef in spec_terms
                ]
                for n_dist in n_distractors:
                    for driver_name, driver in drivers.items():
                        mechanism = FixedRegressionSpec(
                            drivers=[driver] * n_drivers,
                            terms=terms,
                            noise_std=noise_std,
                            target_ar=phi,
                            n_distractors=n_dist,
                            role=role,
                        )
                        name = f"{relation}/phi{phi}/{role}/d{n_dist}/{driver_name}"
                        probes[name] = GroupPrior(
                            mechanism=mechanism,
                            length=(length, length),
                            freq=freq,
                            burn_in=max(64, lag + 64),
                        )
    return probes
