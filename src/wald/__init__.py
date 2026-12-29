from __future__ import annotations

from importlib.metadata import version as _version

from wald.client import (
    Client,
    ExperimentClient,
    RunHandle,
    dev,
    flush,
    flush_and_close,
    log,
    log_eval,
    log_summary,
    section,
)
from wald.spec import (
    SpecValidationError,
    SweepStrategy,
    build_strategy,
    generate_methods,
    load_experiment_yaml,
    parse_experiment_yaml,
    validate_entrypoint_kwargs,
)
from wald.types import (
    ExperimentSpec,
    HypothesisStatus,
    MethodConfig,
    MethodRef,
    MetricGoal,
    MetricSpec,
    Provenance,
    RunKind,
    RunStatus,
    SweepMethod,
    SweepSpec,
)

__version__ = _version("wald-ml")

__all__ = [
    "__version__",
    "Client",
    "ExperimentClient",
    "ExperimentSpec",
    "HypothesisStatus",
    "MethodConfig",
    "MethodRef",
    "MetricGoal",
    "MetricSpec",
    "Provenance",
    "RunHandle",
    "RunKind",
    "RunStatus",
    "SpecValidationError",
    "SweepMethod",
    "SweepSpec",
    "SweepStrategy",
    "build_strategy",
    "dev",
    "flush",
    "flush_and_close",
    "generate_methods",
    "load_experiment_yaml",
    "log",
    "log_eval",
    "log_summary",
    "parse_experiment_yaml",
    "section",
    "validate_entrypoint_kwargs",
]
