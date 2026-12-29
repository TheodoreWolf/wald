from __future__ import annotations

import importlib
import inspect
import itertools
import math
import random
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from wald.types import (
    ExperimentSpec,
    MethodConfig,
    MethodRef,
    MetricGoal,
    MetricSpec,
    ParamSpace,
    SearchDist,
    SweepMethod,
    SweepSpec,
    format_varying_label,
)


class SpecValidationError(ValueError):
    """Raised when an experiment YAML or its entrypoint kwargs fail validation."""


class _FloatSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that parses YAML 1.2 scientific floats like 1e-4 as float."""


_FLOAT_RE = re.compile(
    r"^(?:[-+]?(?:[0-9][0-9_]*\.[0-9_]*|\.[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)?|"
    r"[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+|"
    r"[-+]?\.(?:inf|Inf|INF)|"
    r"\.(?:nan|NaN|NAN))$"
)
_FloatSafeLoader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:float"]
    for k, v in _FloatSafeLoader.yaml_implicit_resolvers.items()
}
_FloatSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", _FLOAT_RE, list("-+0123456789.")
)

_TOP_LEVEL_KEYS = frozenset(
    {
        "project",
        "experiment",
        "name",
        "hypothesis",
        "entrypoint",
        "metric",
        "kwargs",
        "seeds",
        "seed_kwarg",
        "sweep",
        "baseline_from",
        "attach_methods",
    }
)
_SWEEP_KEYS = frozenset(
    {
        "method",
        "factors",
        "grid",
        "space",
        "parameters",
        "n_samples",
        "count",
        "rng_seed",
        "seed",
    }
)
_METHOD_REF_KEYS = frozenset({"experiment", "method"})


def validate_project_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise SpecValidationError("Project name must be non-empty.")
    if (
        "/" in cleaned
        or "\\" in cleaned
        or cleaned in (".", "..")
        or any(ord(c) < 32 for c in cleaned)
    ):
        raise SpecValidationError(
            f"Invalid project name '{cleaned}': must not contain '/', '\\\\', control characters, or be '.'/'..'."
        )
    return cleaned


def _parse_method_ref(raw: Any, field_name: str) -> MethodRef:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            raise SpecValidationError(f"'{field_name}' must not be empty.")
        if cleaned.startswith("mth_") or cleaned.startswith("arm_"):
            return MethodRef(method=cleaned)
        return MethodRef(experiment=cleaned)
    if isinstance(raw, dict):
        unknown = sorted(str(k) for k in set(raw.keys()) - _METHOD_REF_KEYS)
        if unknown:
            raise SpecValidationError(
                f"Unknown '{field_name}' key(s): {', '.join(unknown)}."
            )
        exp_raw = raw.get("experiment")
        mth_raw = raw.get("method")
        exp = str(exp_raw).strip() if exp_raw is not None else None
        mth = str(mth_raw).strip() if mth_raw is not None else None
        exp = exp or None
        mth = mth or None
        if exp is None and mth is None:
            raise SpecValidationError(
                f"'{field_name}' mapping requires 'experiment' and/or 'method'."
            )
        return MethodRef(experiment=exp, method=mth)
    raise SpecValidationError(
        f"'{field_name}' must be an experiment/method ID string or a {{experiment, method}} mapping."
    )


def _parse_metric(raw: Any) -> MetricSpec | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return MetricSpec(name=raw.strip(), goal=MetricGoal.MAXIMIZE)
    if not isinstance(raw, dict) or not raw.get("name"):
        raise SpecValidationError("'metric' must be a string or a mapping with 'name'.")
    goal_raw = str(raw.get("goal", MetricGoal.MAXIMIZE.value)).lower()
    try:
        goal = MetricGoal(goal_raw)
    except ValueError as exc:
        raise SpecValidationError(
            f"Invalid metric goal '{goal_raw}'. Expected 'minimize' or 'maximize'."
        ) from exc
    return MetricSpec(name=str(raw["name"]).strip(), goal=goal)


def _parse_param_space(name: str, raw: Any) -> ParamSpace:
    if isinstance(raw, list):
        if not raw:
            raise SpecValidationError(f"Sweep space '{name}' choices list must not be empty.")
        return ParamSpace(dist=SearchDist.CATEGORICAL, choices=tuple(raw))
    if not isinstance(raw, dict):
        raise SpecValidationError(
            f"Sweep space '{name}' must be a mapping or a list of categorical choices."
        )
    dist_raw = str(raw.get("dist", raw.get("type", ""))).lower()
    try:
        dist = SearchDist(dist_raw)
    except ValueError as exc:
        valid = ", ".join(d.value for d in SearchDist)
        raise SpecValidationError(
            f"Invalid distribution '{dist_raw}' for '{name}'. Expected one of: {valid}."
        ) from exc

    if dist is SearchDist.CATEGORICAL:
        choices = raw.get("choices", raw.get("values"))
        if not isinstance(choices, list) or not choices:
            raise SpecValidationError(
                f"Categorical space '{name}' requires a non-empty 'choices' list."
            )
        return ParamSpace(dist=dist, choices=tuple(choices))

    low = raw.get("low", raw.get("min"))
    high = raw.get("high", raw.get("max"))
    if low is None or high is None:
        raise SpecValidationError(f"Numeric space '{name}' requires 'low' and 'high'.")
    low_f = float(low)
    high_f = float(high)
    if not (low_f < high_f):
        raise SpecValidationError(f"Numeric space '{name}' requires low < high.")
    if dist in (SearchDist.LOG, SearchDist.QLOG) and low_f <= 0:
        raise SpecValidationError(f"Log space '{name}' requires low > 0.")

    step = raw.get("step", raw.get("q"))
    step_f: float | None = None
    if dist in (SearchDist.QLINEAR, SearchDist.QLOG):
        if step is None or float(step) <= 0:
            raise SpecValidationError(f"Quantized space '{name}' requires positive 'step'.")
        step_f = float(step)
    elif step is not None:
        step_f = float(step)

    return ParamSpace(dist=dist, low=low_f, high=high_f, step=step_f)


def _parse_sweep(raw: Any) -> SweepSpec:
    if raw is None:
        return SweepSpec(method=SweepMethod.SINGLE)
    if not isinstance(raw, dict):
        raise SpecValidationError("'sweep' must be a mapping.")

    unknown_sweep = sorted(str(k) for k in set(raw.keys()) - _SWEEP_KEYS)
    if unknown_sweep:
        raise SpecValidationError(f"Unknown 'sweep' key(s): {', '.join(unknown_sweep)}.")

    method_raw = str(raw.get("method", SweepMethod.SINGLE.value)).lower()
    try:
        method = SweepMethod(method_raw)
    except ValueError as exc:
        valid = ", ".join(m.value for m in SweepMethod)
        raise SpecValidationError(
            f"Unsupported sweep method '{method_raw}'. Supported MVP methods: {valid}."
        ) from exc

    rng_seed = int(raw.get("rng_seed", raw.get("seed", 0)))

    if method is SweepMethod.SINGLE:
        forbidden = [
            k for k in ("factors", "grid", "space", "parameters") if raw.get(k) is not None
        ]
        if forbidden:
            raise SpecValidationError(
                f"Sweep method 'single' does not accept {', '.join(forbidden)}. "
                "Specify an explicit 'method' (oat, grid, or random)."
            )
        return SweepSpec(method=method, rng_seed=rng_seed)

    if method in (SweepMethod.OAT, SweepMethod.GRID):
        if raw.get("space") is not None or raw.get("parameters") is not None:
            raise SpecValidationError(
                f"Sweep method '{method.value}' uses 'factors', not 'space'/'parameters'."
            )
        factors_raw = raw.get("factors", raw.get("grid"))
        if not isinstance(factors_raw, dict) or not factors_raw:
            raise SpecValidationError(
                f"Sweep method '{method.value}' requires a non-empty 'factors' mapping."
            )
        factors: dict[str, list[Any]] = {}
        for key, vals in factors_raw.items():
            if not isinstance(vals, list) or not vals:
                raise SpecValidationError(
                    f"Sweep factor '{key}' must be a non-empty list of values."
                )
            factors[str(key)] = list(vals)
        return SweepSpec(method=method, factors=factors, rng_seed=rng_seed)

    # RANDOM
    if raw.get("factors") is not None or raw.get("grid") is not None:
        raise SpecValidationError("Random sweep uses 'space', not 'factors'/'grid'.")
    space_raw = raw.get("space", raw.get("parameters"))
    if not isinstance(space_raw, dict) or not space_raw:
        raise SpecValidationError("Random sweep requires a non-empty 'space' mapping.")
    n_samples = int(raw.get("n_samples", raw.get("count", 0)))
    if n_samples < 1:
        raise SpecValidationError("Random sweep requires 'n_samples' >= 1.")
    space = {str(k): _parse_param_space(str(k), v) for k, v in space_raw.items()}
    return SweepSpec(method=method, space=space, n_samples=n_samples, rng_seed=rng_seed)


def parse_experiment_yaml(raw_yaml: str) -> ExperimentSpec:
    """Parse and strictly validate an Experiment YAML string.

    Experiments strictly require ``entrypoint: pkg.mod:fn`` (typed Python kwargs).
    Shell/CLI ``command:`` fields are explicitly forbidden for Experiments.
    """
    try:
        data = yaml.load(raw_yaml, Loader=_FloatSafeLoader)
    except yaml.YAMLError as exc:
        raise SpecValidationError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(data, dict):
        raise SpecValidationError("Experiment YAML must be a top-level mapping.")

    if "command" in data or "cmd" in data:
        raise SpecValidationError(
            "Experiments do not support 'command'/'cmd' CLI entrypoints. "
            "Expose a typed Python callable via 'entrypoint: module:fn', "
            "or use a Dev/Debug run ('wald dev -- <cmd>') for ad-hoc scripts."
        )

    unknown_top = sorted(str(k) for k in set(data.keys()) - _TOP_LEVEL_KEYS)
    if unknown_top:
        raise SpecValidationError(f"Unknown top-level YAML key(s): {', '.join(unknown_top)}.")

    project = validate_project_name(str(data.get("project", "")))

    experiment = str(data.get("experiment", data.get("name", ""))).strip()
    if not experiment:
        raise SpecValidationError("Experiment YAML requires a non-empty 'experiment' name.")

    hypothesis_raw = data.get("hypothesis")
    if hypothesis_raw is None:
        hypothesis = None
    elif isinstance(hypothesis_raw, str):
        hypothesis = hypothesis_raw.strip() or None
    else:
        raise SpecValidationError("'hypothesis' must be a string.")

    entrypoint = str(data.get("entrypoint", "")).strip()
    if not entrypoint or ":" not in entrypoint:
        raise SpecValidationError(
            "Experiment YAML requires 'entrypoint' in 'module.path:callable_name' format."
        )
    mod_part, fn_part = entrypoint.split(":", 1)
    if not mod_part.strip() or not fn_part.strip():
        raise SpecValidationError(
            f"Invalid entrypoint '{entrypoint}'. Expected 'module.path:callable_name'."
        )

    kwargs_raw = data.get("kwargs", {})
    if kwargs_raw is None:
        kwargs_raw = {}
    if not isinstance(kwargs_raw, dict):
        raise SpecValidationError("'kwargs' must be a mapping.")
    kwargs = {str(k): v for k, v in kwargs_raw.items()}

    seeds_raw = data.get("seeds", [0])
    if isinstance(seeds_raw, int) and not isinstance(seeds_raw, bool):
        seeds = (seeds_raw,)
    elif (
        isinstance(seeds_raw, list)
        and seeds_raw
        and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds_raw)
    ):
        seeds = tuple(dict.fromkeys(seeds_raw))
    else:
        raise SpecValidationError("'seeds' must be an int or a non-empty list of ints.")

    seed_kwarg_raw = data.get("seed_kwarg", "seed")
    seed_kwarg = None if seed_kwarg_raw in (None, False, "") else str(seed_kwarg_raw)

    metric = _parse_metric(data.get("metric"))
    sweep = _parse_sweep(data.get("sweep"))

    baseline_from_raw = data.get("baseline_from")
    baseline_from = (
        _parse_method_ref(baseline_from_raw, "baseline_from")
        if baseline_from_raw is not None
        else None
    )

    attach_raw = data.get("attach_methods")
    if attach_raw is None:
        attach_methods: tuple[MethodRef, ...] = ()
    elif isinstance(attach_raw, list):
        attach_methods = tuple(_parse_method_ref(item, "attach_methods") for item in attach_raw)
    else:
        raise SpecValidationError("'attach_methods' must be a list of experiment/method references.")

    if seed_kwarg is not None:
        if seed_kwarg in kwargs:
            raise SpecValidationError(
                f"'{seed_kwarg}' is managed by 'seeds' and cannot also appear in 'kwargs'. "
                "Set 'seeds: [...]' instead (or set 'seed_kwarg: null' to disable injection)."
            )
        if seed_kwarg in sweep.factors or seed_kwarg in sweep.space:
            raise SpecValidationError(
                f"'{seed_kwarg}' is managed by 'seeds' and cannot appear in sweep factors/space."
            )

    return ExperimentSpec(
        project=project,
        experiment=experiment,
        entrypoint=entrypoint,
        metric=metric,
        kwargs=kwargs,
        seeds=seeds,
        sweep=sweep,
        seed_kwarg=seed_kwarg,
        hypothesis=hypothesis,
        baseline_from=baseline_from,
        attach_methods=attach_methods,
        raw_yaml=raw_yaml,
    )


def load_experiment_yaml(path: str | Path) -> ExperimentSpec:
    text = Path(path).read_text(encoding="utf-8")
    return parse_experiment_yaml(text)


def resolve_entrypoint(entrypoint: str) -> Callable[..., Any]:
    """Import and return the callable referenced by 'module.path:attr'."""
    if ":" not in entrypoint:
        raise SpecValidationError(
            f"Invalid entrypoint '{entrypoint}'. Expected 'module.path:callable_name'."
        )
    cwd = str(Path.cwd())
    if cwd not in sys.path and "" not in sys.path:
        sys.path.insert(0, cwd)
    module_name, attr_path = entrypoint.split(":", 1)
    try:
        obj: Any = importlib.import_module(module_name)
    except Exception as exc:
        raise SpecValidationError(
            f"Failed to import entrypoint module '{module_name}': {exc}"
        ) from exc

    for attr in attr_path.split("."):
        if not hasattr(obj, attr):
            raise SpecValidationError(
                f"Entrypoint '{entrypoint}' not found: '{attr}' missing on {obj!r}."
            )
        obj = getattr(obj, attr)

    if not callable(obj):
        raise SpecValidationError(f"Entrypoint '{entrypoint}' is not callable.")
    return obj


def _inject_seed(kwargs: dict[str, Any], seed: int, seed_kwarg: str | None) -> dict[str, Any]:
    merged = dict(kwargs)
    if seed_kwarg is not None:
        merged[seed_kwarg] = seed
    return merged


def validate_entrypoint_kwargs(
    spec: ExperimentSpec,
    methods: list[MethodConfig] | None = None,
) -> Callable[..., Any]:
    """Import entrypoint and validate every generated (method, seed) kwargs dict via inspect.signature."""
    fn = resolve_entrypoint(spec.entrypoint)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise SpecValidationError(
            f"Cannot inspect signature of entrypoint '{spec.entrypoint}': {exc}"
        ) from exc

    methods_to_check = methods if methods is not None else generate_methods(spec)
    for method in methods_to_check:
        # When carrying over an existing baseline, that slot executes with the
        # carried-over method's own kwargs (or reuses completed runs).
        if spec.baseline_from is not None and method.is_baseline:
            continue
        for seed in spec.seeds:
            call_kwargs = _inject_seed(method.resolved_kwargs, seed, spec.seed_kwarg)
            try:
                sig.bind(**call_kwargs)
            except TypeError as exc:
                raise SpecValidationError(
                    f"Pre-flight signature check failed for entrypoint '{spec.entrypoint}' "
                    f"on method #{method.index} ({method.label}), seed={seed}: {exc}"
                ) from exc
    return fn


def resolve_run_kwargs(
    spec: ExperimentSpec, method: MethodConfig, seed: int
) -> dict[str, Any]:
    """Return the exact kwargs passed to entrypoint(**kwargs) for a given method and seed."""
    return _inject_seed(method.resolved_kwargs, seed, spec.seed_kwarg)


def _sample_param(rng: random.Random, space: ParamSpace) -> Any:
    if space.dist is SearchDist.CATEGORICAL:
        assert space.choices is not None
        return rng.choice(space.choices)

    assert space.low is not None and space.high is not None
    if space.dist is SearchDist.LINEAR:
        return rng.uniform(space.low, space.high)
    if space.dist is SearchDist.LOG:
        return math.exp(rng.uniform(math.log(space.low), math.log(space.high)))
    if space.dist is SearchDist.QLINEAR:
        assert space.step is not None
        raw = rng.uniform(space.low, space.high)
        q = round((raw - space.low) / space.step) * space.step + space.low
        q = min(max(q, space.low), space.high)
        if float(space.step).is_integer() and float(space.low).is_integer():
            return int(round(q))
        return round(q, 12)
    if space.dist is SearchDist.QLOG:
        assert space.step is not None
        raw = math.exp(rng.uniform(math.log(space.low), math.log(space.high)))
        q = round(raw / space.step) * space.step
        q = min(max(q, space.low), space.high)
        if float(space.step).is_integer() and float(space.low).is_integer():
            return int(round(q))
        return round(q, 12)
    raise SpecValidationError(f"Unhandled distribution: {space.dist}")


class SweepStrategy(ABC):
    """Minimal pluggable ask/tell interface for future adaptive/BO strategies."""

    @abstractmethod
    def ask(self, n: int | None = None) -> list[MethodConfig]:
        """Return up to ``n`` next MethodConfigs (or all remaining if ``n is None``)."""

    @abstractmethod
    def tell(self, method_id: str, objective: float) -> None:
        """Record an observed objective value for a completed method."""

    @abstractmethod
    def is_done(self) -> bool:
        """Return True when no further methods can be proposed."""

    @abstractmethod
    def varying_keys(self) -> list[str]:
        """Return sorted hyperparameter names varied by this sweep."""


class StaticSweepStrategy(SweepStrategy):
    """Deterministic strategy backed by a pre-generated sequence of methods."""

    def __init__(self, methods: list[MethodConfig], varying: list[str]) -> None:
        self._methods = list(methods)
        self._varying = sorted(varying)
        self._cursor = 0
        self._observations: dict[str, float] = {}

    def ask(self, n: int | None = None) -> list[MethodConfig]:
        if self._cursor >= len(self._methods):
            return []
        if n is None:
            out = self._methods[self._cursor :]
            self._cursor = len(self._methods)
            return out
        if n <= 0:
            return []
        out = self._methods[self._cursor : self._cursor + n]
        self._cursor += len(out)
        return out

    def tell(self, method_id: str, objective: float) -> None:
        self._observations[method_id] = objective

    def is_done(self) -> bool:
        return self._cursor >= len(self._methods)

    def varying_keys(self) -> list[str]:
        return list(self._varying)


def build_strategy(spec: ExperimentSpec) -> SweepStrategy:
    """Instantiate the deterministic MVP SweepStrategy for an ExperimentSpec."""
    method = spec.sweep.method
    base = dict(spec.kwargs)

    if method is SweepMethod.SINGLE:
        cfg = MethodConfig(
            index=0,
            resolved_kwargs=dict(base),
            varying_kwargs={},
            label=format_varying_label({}, is_baseline=True),
            is_baseline=True,
            oat_factor=None,
        )
        return StaticSweepStrategy([cfg], [])

    if method is SweepMethod.OAT:
        configs: list[MethodConfig] = [
            MethodConfig(
                index=0,
                resolved_kwargs=dict(base),
                varying_kwargs={},
                label="baseline",
                is_baseline=True,
                oat_factor=None,
            )
        ]
        varying = sorted(spec.sweep.factors.keys())
        idx = 1
        for factor in varying:
            for val in spec.sweep.factors[factor]:
                if factor in base and base[factor] == val:
                    continue
                resolved = dict(base)
                resolved[factor] = val
                varying_kw = {factor: val}
                configs.append(
                    MethodConfig(
                        index=idx,
                        resolved_kwargs=resolved,
                        varying_kwargs=varying_kw,
                        label=format_varying_label(varying_kw),
                        is_baseline=False,
                        oat_factor=factor,
                    )
                )
                idx += 1
        return StaticSweepStrategy(configs, varying)

    if method is SweepMethod.GRID:
        varying = sorted(spec.sweep.factors.keys())
        value_lists = [spec.sweep.factors[k] for k in varying]
        configs = []
        for idx, combo in enumerate(itertools.product(*value_lists)):
            varying_kw = dict(zip(varying, combo, strict=True))
            resolved = dict(base)
            resolved.update(varying_kw)
            configs.append(
                MethodConfig(
                    index=idx,
                    resolved_kwargs=resolved,
                    varying_kwargs=varying_kw,
                    label=format_varying_label(varying_kw),
                    is_baseline=(resolved == base),
                    oat_factor=None,
                )
            )
        return StaticSweepStrategy(configs, varying)

    if method is SweepMethod.RANDOM:
        varying = sorted(spec.sweep.space.keys())
        rng = random.Random(spec.sweep.rng_seed)
        configs = []
        for idx in range(spec.sweep.n_samples):
            varying_kw = {k: _sample_param(rng, spec.sweep.space[k]) for k in varying}
            resolved = dict(base)
            resolved.update(varying_kw)
            configs.append(
                MethodConfig(
                    index=idx,
                    resolved_kwargs=resolved,
                    varying_kwargs=varying_kw,
                    label=format_varying_label(varying_kw),
                    is_baseline=False,
                    oat_factor=None,
                )
            )
        return StaticSweepStrategy(configs, varying)

    raise SpecValidationError(f"Unsupported sweep method: {method}")


def generate_methods(spec: ExperimentSpec) -> list[MethodConfig]:
    """Return all deterministic MethodConfigs for an ExperimentSpec."""
    return build_strategy(spec).ask(None)


def get_varying_keys(spec: ExperimentSpec) -> list[str]:
    return build_strategy(spec).varying_keys()
