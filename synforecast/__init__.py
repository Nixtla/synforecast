"""SynForecast: Synthetic Time Series Generation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version(distribution_name="synforecast")
except PackageNotFoundError:
    __version__ = "0+unknown"

try:
    from synforecast import _lib as _lib
except ImportError as exc:
    raise ImportError(
        "SynForecast requires its native Rust extension. Reinstall the package "
        "using a supported wheel, or install a Rust toolchain before building "
        "from source."
    ) from exc

from synforecast.augment import (
    DBA,
    BaseAugmenter,
    CovariateEffects,
    FitAndSimulate,
    Mixup,
    MovingBlockBootstrap,
)
from synforecast.base import BaseGenerator
from synforecast.dataset import SynAugment, SynSet
from synforecast.evaluation import (
    CoverageDiagnostics,
    CoverageResult,
    compare_feature_coverage,
    compute_features,
    feature_coverage,
)
from synforecast.groups import (
    Capacity,
    Closure,
    CoupledSpec,
    DriverSpec,
    EnergySimulator,
    FixedRegressionSpec,
    FollowerSpec,
    ForecastSpec,
    GeneratorSpec,
    Group,
    GroupBatch,
    GroupOverlaySpec,
    GroupPrior,
    LateStart,
    Link,
    LinkedDrivers,
    ObservationSpec,
    RegressionSpec,
    Response,
    SimulationSpec,
    SourceSpec,
    Term,
    VARXSpec,
    VARXTruth,
    constraint_driver_pool,
    default_driver_pool,
    default_target_pool,
    energy_prior,
    event_driver_pool,
    linked_driver_pool,
    probe_suite,
    retail_prior,
)
from synforecast.overlays import (
    Anomalies,
    Calendar,
    CalendarCycle,
    Changepoints,
    Halt,
    Missing,
    Observation,
    OverlayConfig,
    Waveform,
)
from synforecast.presets import (
    balanced_pool,
    calendar_overlays,
    halt_overlays,
    interpretable_pool,
    observability_overlays,
    peak_calendar_overlays,
    pretraining_overlays,
    pretraining_pool,
    seasonal_pool,
    step_cycle_overlays,
)
from synforecast.support import Support
from synforecast.utils import generate_series

__all__ = [
    "DBA",
    "Anomalies",
    "BaseAugmenter",
    "BaseGenerator",
    "Calendar",
    "CalendarCycle",
    "Capacity",
    "Changepoints",
    "Closure",
    "CoupledSpec",
    "CovariateEffects",
    "CoverageDiagnostics",
    "CoverageResult",
    "DriverSpec",
    "EnergySimulator",
    "FitAndSimulate",
    "FixedRegressionSpec",
    "FollowerSpec",
    "ForecastSpec",
    "GeneratorSpec",
    "Group",
    "GroupBatch",
    "GroupOverlaySpec",
    "GroupPrior",
    "LateStart",
    "Link",
    "LinkedDrivers",
    "Halt",
    "Missing",
    "Mixup",
    "MovingBlockBootstrap",
    "Observation",
    "ObservationSpec",
    "OverlayConfig",
    "RegressionSpec",
    "SimulationSpec",
    "SourceSpec",
    "Response",
    "Support",
    "SynAugment",
    "SynSet",
    "Term",
    "VARXSpec",
    "VARXTruth",
    "Waveform",
    "balanced_pool",
    "calendar_overlays",
    "compare_feature_coverage",
    "compute_features",
    "constraint_driver_pool",
    "default_driver_pool",
    "default_target_pool",
    "energy_prior",
    "event_driver_pool",
    "linked_driver_pool",
    "feature_coverage",
    "generate_series",
    "halt_overlays",
    "interpretable_pool",
    "observability_overlays",
    "peak_calendar_overlays",
    "pretraining_overlays",
    "pretraining_pool",
    "probe_suite",
    "retail_prior",
    "seasonal_pool",
    "step_cycle_overlays",
]
