from __future__ import annotations

import json

import pytest

from wald.spec import (
    SpecValidationError,
    build_strategy,
    generate_methods,
    parse_experiment_yaml,
    validate_entrypoint_kwargs,
)
from wald.types import MethodRef, MetricGoal, SweepMethod


def test_enum_strings_use_wire_values() -> None:
    assert str(SweepMethod.OAT) == "oat"
    assert f"{SweepMethod.OAT:>5}" == "  oat"
    assert json.dumps(SweepMethod.OAT) == '"oat"'


def sample_train(lr: float, hidden_dim: int, clip_eps: float = 0.2, seed: int = 0) -> float:
    return lr * hidden_dim + clip_eps + seed


def test_parse_oat_and_generate_methods() -> None:
    raw = """
project: my-project
experiment: ppo-lr-ablation
entrypoint: tests.test_spec:sample_train
metric: { name: eval/return, goal: maximize }
kwargs:
  hidden_dim: 256
  lr: 3.0e-4
  clip_eps: 0.2
seeds: [0, 1, 2]
sweep:
  method: oat
  factors:
    lr: [1.0e-4, 3.0e-4, 1.0e-3]
    clip_eps: [0.1, 0.3]
"""
    spec = parse_experiment_yaml(raw)
    assert spec.project == "my-project"
    assert spec.sweep.method is SweepMethod.OAT
    assert spec.metric is not None
    assert spec.metric.goal is MetricGoal.MAXIMIZE

    methods = generate_methods(spec)
    # baseline + 2 non-baseline lr values + 2 clip_eps values = 5 methods
    assert len(methods) == 5
    assert methods[0].is_baseline is True
    assert methods[0].label == "baseline"
    assert methods[1].oat_factor == "clip_eps"
    assert {m.oat_factor for m in methods[1:]} == {"lr", "clip_eps"}

    fn = validate_entrypoint_kwargs(spec, methods)
    assert fn is sample_train


def test_forbids_cli_command_in_experiments() -> None:
    raw = """
project: test
experiment: bad-cli
command: "python train.py --lr 1e-3"
"""
    with pytest.raises(SpecValidationError, match="command"):
        parse_experiment_yaml(raw)


def test_signature_validation_catches_typo() -> None:
    raw = """
project: test
experiment: typo-check
entrypoint: tests.test_spec:sample_train
kwargs:
  hidden_dim: 64
  lr: 1.0e-3
  typo_param: 42
"""
    spec = parse_experiment_yaml(raw)
    with pytest.raises(SpecValidationError, match="Pre-flight signature check failed"):
        validate_entrypoint_kwargs(spec)


def test_grid_and_random_strategies_are_deterministic() -> None:
    grid_yaml = """
project: p
experiment: g
entrypoint: tests.test_spec:sample_train
kwargs: { hidden_dim: 64, lr: 1e-3 }
sweep:
  method: grid
  factors:
    lr: [1e-4, 1e-3]
    clip_eps: [0.1, 0.2]
"""
    grid_spec = parse_experiment_yaml(grid_yaml)
    grid_methods = generate_methods(grid_spec)
    assert len(grid_methods) == 4
    assert build_strategy(grid_spec).varying_keys() == ["clip_eps", "lr"]

    rand_yaml = """
project: p
experiment: r
entrypoint: tests.test_spec:sample_train
kwargs: { hidden_dim: 64 }
sweep:
  method: random
  rng_seed: 123
  n_samples: 6
  space:
    lr: { dist: log, low: 1e-5, high: 1e-2 }
    clip_eps: { dist: qlinear, low: 0.1, high: 0.5, step: 0.1 }
    hidden_dim: [32, 64, 128]
"""
    rand_spec = parse_experiment_yaml(rand_yaml)
    a1 = generate_methods(rand_spec)
    a2 = generate_methods(rand_spec)
    assert a1 == a2
    assert len(a1) == 6
    for method in a1:
        assert 1e-5 <= method.resolved_kwargs["lr"] <= 1e-2
        assert method.resolved_kwargs["hidden_dim"] in (32, 64, 128)
        assert 0.1 <= method.resolved_kwargs["clip_eps"] <= 0.5
    validate_entrypoint_kwargs(rand_spec, a1)


def test_scientific_notation_without_decimal_parses_as_float() -> None:
    raw = """
project: sci
experiment: floats
entrypoint: tests.test_spec:sample_train
kwargs:
  hidden_dim: 64
  lr: 1e-4
  data_dir: .
  dash_dot: -.
  dot_under: ._
sweep:
  method: grid
  factors:
    lr: [1e-5, 3e-4, 1e-3]
"""
    spec = parse_experiment_yaml(raw)
    assert isinstance(spec.kwargs["lr"], float)
    assert spec.kwargs["lr"] == pytest.approx(1e-4)
    assert spec.kwargs["data_dir"] == "."
    assert spec.kwargs["dash_dot"] == "-."
    assert spec.kwargs["dot_under"] == "._"
    assert all(isinstance(v, float) for v in spec.sweep.factors["lr"])


def test_non_string_unknown_yaml_keys_raise_spec_validation_error() -> None:
    raw_top = """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
123: bad
"""
    with pytest.raises(SpecValidationError, match="Unknown top-level YAML key"):
        parse_experiment_yaml(raw_top)

    raw_sweep = """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
sweep:
  method: single
  42: bad
"""
    with pytest.raises(SpecValidationError, match="Unknown 'sweep' key"):
        parse_experiment_yaml(raw_sweep)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            """
project: lab/plasma
experiment: slash
entrypoint: tests.test_spec:sample_train
""",
            "Invalid project name",
        ),
        (
            """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
seed: [1, 2, 3]
""",
            "Unknown top-level YAML key",
        ),
        (
            """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
kwargs: { lr: 1e-3, hidden_dim: 64, seed: 42 }
""",
            "managed by 'seeds'",
        ),
        (
            """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
kwargs: { lr: 1e-3, hidden_dim: 64 }
sweep:
  method: grid
  factors:
    seed: [1, 2, 3]
""",
            "managed by 'seeds'",
        ),
        (
            """
project: p
experiment: e
entrypoint: tests.test_spec:sample_train
kwargs: { lr: 1e-3, hidden_dim: 64 }
sweep:
  factors:
    lr: [1e-4, 1e-3]
""",
            "single",
        ),
    ],
)
def test_strict_yaml_rejects_silent_misconfigs(raw: str, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        parse_experiment_yaml(raw)


def test_parse_hypothesis_field() -> None:
    raw = """
project: my-project
experiment: lr-hypothesis
hypothesis: >
  Increasing learning rate from 3e-4 to 1e-3 improves final return
  without destabilizing policy updates.
entrypoint: tests.test_spec:sample_train
kwargs: { lr: 3e-4, hidden_dim: 64 }
"""
    spec = parse_experiment_yaml(raw)
    assert spec.hypothesis == (
        "Increasing learning rate from 3e-4 to 1e-3 improves final return "
        "without destabilizing policy updates."
    )
    assert spec.to_dict()["hypothesis"] == spec.hypothesis

    blank = parse_experiment_yaml(
        """
project: p
experiment: blank-hyp
hypothesis: "   "
entrypoint: tests.test_spec:sample_train
"""
    )
    assert blank.hypothesis is None

    with pytest.raises(SpecValidationError, match="hypothesis"):
        parse_experiment_yaml(
            """
project: p
experiment: bad-hyp
hypothesis: [not, a, string]
entrypoint: tests.test_spec:sample_train
"""
        )


def test_parse_baseline_from_and_attach_methods() -> None:
    s1 = parse_experiment_yaml(
        """
project: p
experiment: carry-exp
entrypoint: tests.test_spec:sample_train
baseline_from: exp_abc123
attach_methods:
  - mth_999
  - { experiment: exp_prev, method: lr=0.001 }
kwargs: { hidden_dim: 64, lr: 1e-3 }
sweep:
  method: oat
  factors:
    lr: [3e-4]
"""
    )
    assert s1.baseline_from == MethodRef(experiment="exp_abc123")
    assert s1.attach_methods == (
        MethodRef(method="mth_999"),
        MethodRef(experiment="exp_prev", method="lr=0.001"),
    )
    validate_entrypoint_kwargs(s1)

    s2 = parse_experiment_yaml(
        """
project: p
experiment: carry-method
entrypoint: tests.test_spec:sample_train
baseline_from: mth_direct
"""
    )
    assert s2.baseline_from == MethodRef(method="mth_direct")
    # Single sweep with baseline_from skips baseline kwargs validation (uses carried-over kwargs)
    validate_entrypoint_kwargs(s2)

    with pytest.raises(SpecValidationError, match="baseline_from"):
        parse_experiment_yaml(
            """
project: p
experiment: bad
entrypoint: tests.test_spec:sample_train
baseline_from: {}
"""
        )
