from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        __str__ = str.__str__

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
MAX_DIFF_BYTES = 256 * 1024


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
    RUN = "run"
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
class MethodRef:
    """Reference to an existing Method (directly by method_id, or via an experiment)."""

    experiment: str | None = None
    method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.experiment is not None:
            out["experiment"] = self.experiment
        if self.method is not None:
            out["method"] = self.method
        return out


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
    baseline_from: MethodRef | None = None
    attach_methods: tuple[MethodRef, ...] = ()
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
            "baseline_from": self.baseline_from.to_dict() if self.baseline_from else None,
            "attach_methods": [m.to_dict() for m in self.attach_methods],
        }


@dataclass(frozen=True, slots=True)
class MethodConfig:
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
    git_branch: str | None = None
    git_remote: str | None = None
    git_dirty_diff_sha256: str | None = None
    env_fingerprint: str | None = None
    imported_files: list[str] | None = None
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


_MISSING = object()


def _values_equal(a: Any, b: Any) -> bool:
    if a is _MISSING or b is _MISSING:
        return a is b
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def compute_varying_keys(configs: Sequence[dict[str, Any]]) -> list[str]:
    """Return sorted kwarg keys that differ (or are absent on some methods) across configs."""
    if len(configs) <= 1:
        return []
    all_keys: set[str] = set()
    for cfg in configs:
        all_keys.update(cfg.keys())
    varying: list[str] = []
    for key in sorted(all_keys):
        first = configs[0].get(key, _MISSING)
        if any(not _values_equal(first, cfg.get(key, _MISSING)) for cfg in configs[1:]):
            varying.append(key)
    return varying


def canonical_config_hash(
    entrypoint: str, resolved_kwargs: dict[str, Any], seed_kwarg: str | None
) -> str:
    payload = json.dumps(
        {"entrypoint": entrypoint, "kwargs": resolved_kwargs, "seed_kwarg": seed_kwarg},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
