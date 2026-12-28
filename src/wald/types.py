from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

SYSTEM_METRIC_PREFIXES = ("sys/", "prof/")
DEFAULT_DEV_TTL_DAYS = 14
DEFAULT_MAX_CHART_POINTS = 800
DEFAULT_LEASE_SECONDS = 120
DEFAULT_CLUSTER_POLL_SECONDS = 120
MIN_CLUSTER_POLL_SECONDS = 10
MAX_CLUSTER_POLL_SECONDS = 86400
DEFAULT_RECENT_FINISHED_HOURS = 24.0
DEFAULT_CI_LEVEL = 0.95
MAX_EVAL_SAMPLES = 100_000


class ClusterStatus(StrEnum):
    ACTIVE = "active"
    IDLE = "idle"
    UNREACHABLE = "unreachable"
    NEVER_SEEN = "never_seen"


class SweepMethod(StrEnum):
    SINGLE = "single"
    OAT = "oat"
    GRID = "grid"
    RANDOM = "random"


class MetricGoal(StrEnum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class HypothesisStatus(StrEnum):
    VALIDATED = "validated"
    INCONCLUSIVE = "inconclusive"
    FALSE = "false"


class RunKind(StrEnum):
    ATTEMPT = "attempt"
    DEV = "dev"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    OOM = "oom"
    PREEMPTED = "preempted"


TERMINAL_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.OOM,
        RunStatus.PREEMPTED,
    }
)


class SearchDist(StrEnum):
    LINEAR = "linear"
    LOG = "log"
    QLINEAR = "qlinear"
    QLOG = "qlog"
    CATEGORICAL = "categorical"


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    goal: MetricGoal = MetricGoal.MAXIMIZE

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "goal": self.goal.value}


@dataclass(frozen=True, slots=True)
class ParamSpace:
    dist: SearchDist
    low: float | None = None
    high: float | None = None
    step: float | None = None
    choices: tuple[Any, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"dist": self.dist.value}
        if self.low is not None:
            data["low"] = self.low
        if self.high is not None:
            data["high"] = self.high
        if self.step is not None:
            data["step"] = self.step
        if self.choices is not None:
            data["choices"] = list(self.choices)
        return data


@dataclass(frozen=True, slots=True)
class SweepSpec:
    method: SweepMethod = SweepMethod.SINGLE
    factors: dict[str, list[Any]] = field(default_factory=dict)
    space: dict[str, ParamSpace] = field(default_factory=dict)
    n_samples: int = 1
    rng_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "factors": self.factors,
            "space": {k: v.to_dict() for k, v in self.space.items()},
            "n_samples": self.n_samples,
            "rng_seed": self.rng_seed,
        }


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    project: str
    experiment: str
    entrypoint: str
    metric: MetricSpec | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    seeds: tuple[int, ...] = (0,)
    sweep: SweepSpec = field(default_factory=SweepSpec)
    seed_kwarg: str | None = "seed"
    hypothesis: str | None = None
    raw_yaml: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "experiment": self.experiment,
            "entrypoint": self.entrypoint,
            "hypothesis": self.hypothesis,
            "metric": self.metric.to_dict() if self.metric else None,
            "kwargs": self.kwargs,
            "seeds": list(self.seeds),
            "sweep": self.sweep.to_dict(),
            "seed_kwarg": self.seed_kwarg,
        }


@dataclass(frozen=True, slots=True)
class ArmConfig:
    index: int
    resolved_kwargs: dict[str, Any]
    varying_kwargs: dict[str, Any]
    label: str
    is_baseline: bool = False
    oat_factor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Provenance:
    git_sha: str | None = None
    git_dirty: bool | None = None
    host: str | None = None
    cluster: str | None = None
    slurm_job_id: str | None = None
    slurm_array_task_id: str | None = None
    gpu_model: str | None = None
    gpu_count: int | None = None
    python_version: str | None = None
    platform: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def is_system_metric(key: str) -> bool:
    return key.startswith(SYSTEM_METRIC_PREFIXES)


def format_varying_label(varying_kwargs: dict[str, Any], is_baseline: bool = False) -> str:
    if not varying_kwargs:
        return "baseline" if is_baseline else "default"
    parts = []
    for k in sorted(varying_kwargs):
        v = varying_kwargs[k]
        if isinstance(v, float):
            formatted = f"{v:g}"
        else:
            formatted = str(v)
        parts.append(f"{k}={formatted}")
    return ", ".join(parts)
