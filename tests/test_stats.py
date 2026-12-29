"""Golden numerical tests for Wald's statistical inference and eval decomposition engine."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from wald.client.read import format_results_table
from wald.server.stats import (
    EvalSnapshot,
    adjust_pvalues,
    aggregate_matrix,
    compare_arms_to_reference,
    difference_matrix,
    eval_arm_summary,
    iqm_bootstrap_ci,
    probability_of_improvement,
    sample_mean_std,
    student_t_ci,
    summarize_arm_metric,
    wilson_ci,
)


def test_sample_mean_std_and_student_t_ci_match_scipy() -> None:
    mean, std = sample_mean_std([5.0])
    assert mean == 5.0 and std is None

    for vals in ([1.0, 3.0], [2.0, 4.0, 6.0], [10.2, 11.5, 9.8, 12.1, 10.9]):
        res = student_t_ci(vals, ci_level=0.95)
        arr = np.asarray(vals, dtype=np.float64)
        expected_std = float(arr.std(ddof=1))
        lo, hi = scipy_stats.t.interval(
            0.95, df=len(vals) - 1, loc=float(arr.mean()), scale=expected_std / math.sqrt(len(vals))
        )
        assert res["mean"] == pytest.approx(float(arr.mean()))
        assert res["std"] == pytest.approx(expected_std)
        assert res["ci_low"] == pytest.approx(lo)
        assert res["ci_high"] == pytest.approx(hi)

    one = student_t_ci([4.2])
    assert one["mean"] == 4.2 and one["std"] is None and one["ci_low"] is None


def test_wilson_ci_boundaries_and_interior() -> None:
    p0, lo0, hi0 = wilson_ci(0, 100, 0.95)
    assert p0 == 0.0 and lo0 == 0.0 and 0.02 < hi0 < 0.05

    p1, lo1, hi1 = wilson_ci(100, 100, 0.95)
    assert p1 == 1.0 and hi1 == 1.0 and 0.95 < lo1 < 0.98

    p, lo, hi = wilson_ci(950, 1319, 0.95)
    assert p == pytest.approx(950 / 1319)
    assert 0.69 < lo < p < hi < 0.75


def test_iqm_bootstrap_ci_determinism_and_small_n_guard() -> None:
    assert iqm_bootstrap_ci([1.0, 2.0, 3.0]) == (None, None, None)

    vals = [0.0, 10.0, 10.5, 11.0, 11.2, 10.8, 10.9, 500.0]  # extreme outliers
    est1, lo1, hi1 = iqm_bootstrap_ci(vals, ci_level=0.95, seed=42)
    est2, lo2, hi2 = iqm_bootstrap_ci(vals, ci_level=0.95, seed=42)
    assert (est1, lo1, hi1) == (est2, lo2, hi2)
    assert est1 is not None and 10.0 < est1 < 11.5  # resists both 0 and 500
    assert lo1 is not None and hi1 is not None and lo1 <= est1 <= hi1

    # Constant values never fail or produce NaN
    assert iqm_bootstrap_ci([3.0, 3.0, 3.0, 3.0]) == (3.0, 3.0, 3.0)


def test_adjust_pvalues_holm_bh_and_none() -> None:
    pvals = [0.01, None, 0.04, 0.03, 0.20]
    holm = adjust_pvalues(pvals, "holm")
    assert holm[1] is None
    # Sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> step-down monotone 0.09, 0.20*1=0.20
    assert holm[0] == pytest.approx(0.04)
    assert holm[3] == pytest.approx(0.09)
    assert holm[2] == pytest.approx(0.09)
    assert holm[4] == pytest.approx(0.20)

    bh = adjust_pvalues(pvals, "bh")
    expected_bh = scipy_stats.false_discovery_control([0.01, 0.04, 0.03, 0.20], method="bh")
    assert bh[1] is None
    assert [bh[0], bh[2], bh[3], bh[4]] == pytest.approx(expected_bh.tolist())

    unadj = adjust_pvalues(pvals, "none")
    assert unadj == pvals


def test_paired_vs_unpaired_and_tests_and_goal_direction() -> None:
    # Large shared seed offset (10, 20, 30, 40, 50) with consistent +2.0 arm improvement
    base = {0: 10.0, 1: 20.0, 2: 30.0, 3: 40.0, 4: 50.0}
    arm = {0: 12.1, 1: 21.9, 2: 32.0, 3: 42.2, 4: 51.8}
    worse = {0: 8.0, 1: 18.1, 2: 27.9, 3: 38.0, 4: 48.0}

    paired_cmp = compare_arms_to_reference(
        {"ref": base, "arm": arm, "worse": worse},
        "ref",
        goal="maximize",
        paired=True,
        test="t",
        correction="holm",
    )
    unpaired_cmp = compare_arms_to_reference(
        {"ref": base, "arm": arm, "worse": worse},
        "ref",
        goal="maximize",
        paired=False,
        test="t",
        correction="holm",
    )

    # Paired cancels seed variance -> highly significant, tight CI, high power
    assert paired_cmp["arm"]["paired"] is True
    assert paired_cmp["arm"]["delta"] == pytest.approx(2.0)
    assert paired_cmp["arm"]["q_value"] < 0.001
    assert paired_cmp["arm"]["verdict"] == "better"
    assert paired_cmp["arm"]["paired_wins"] == 5 and paired_cmp["arm"]["paired_n"] == 5
    assert paired_cmp["worse"]["verdict"] == "worse"
    # Unpaired is swamped by between-seed variance (std ~15.8) -> ns & much wider CI
    assert unpaired_cmp["arm"]["paired"] is False
    assert unpaired_cmp["arm"]["verdict"] == "ns"
    paired_width = paired_cmp["arm"]["ci_high"] - paired_cmp["arm"]["ci_low"]
    unpaired_width = unpaired_cmp["arm"]["ci_high"] - unpaired_cmp["arm"]["ci_low"]
    assert paired_width < unpaired_width / 10.0

    # Minimizing goal flips verdicts & probability of improvement
    min_cmp = compare_arms_to_reference(
        {"ref": base, "arm": arm, "worse": worse},
        "ref",
        goal="minimize",
        paired=True,
    )
    assert min_cmp["arm"]["verdict"] == "worse"
    assert min_cmp["worse"]["verdict"] == "better"
    assert min_cmp["worse"]["paired_wins"] == 5

    # Exact paired sign-flip permutation at n=5 has min two-sided p = 2 / 2^5 = 0.0625
    perm_5 = compare_arms_to_reference(
        {"ref": base, "arm": arm}, "ref", paired=True, test="permutation", correction="none"
    )
    assert perm_5["arm"]["p_value"] == pytest.approx(2 / 32)
    assert perm_5["arm"]["small_n_warning"] is True

    # At n=6 exact sign-flip reaches 2 / 64 = 0.03125 < 0.05
    base6 = {**base, 5: 60.0}
    arm6 = {**arm, 5: 62.0}
    perm_6 = compare_arms_to_reference(
        {"ref": base6, "arm": arm6}, "ref", paired=True, test="permutation", correction="none"
    )
    assert perm_6["arm"]["p_value"] == pytest.approx(2 / 64)
    assert perm_6["arm"]["verdict"] == "better"

    # Bootstrap paired test works and flags small_n at n=5
    boot = compare_arms_to_reference(
        {"ref": base, "arm": arm}, "ref", paired=True, test="bootstrap", correction="none"
    )
    assert boot["arm"]["test_used"] == "paired_bootstrap"
    assert boot["arm"]["small_n_warning"] is True
    assert boot["arm"]["ci_low"] > 1.5 and boot["arm"]["ci_high"] < 2.5


def test_rope_and_mde_and_zero_variance_edge_cases() -> None:
    ref = {i: 10.0 + 0.01 * (i % 2) for i in range(8)}
    tiny_gain = {i: v + 0.05 for i, v in ref.items()}
    big_gain = {i: v + 5.0 for i, v in ref.items()}

    res = compare_arms_to_reference(
        {"ref": ref, "tiny": tiny_gain, "big": big_gain},
        "ref",
        paired=True,
        rope=0.5,
        correction="none",
    )
    assert res["tiny"]["verdict"] == "equivalent"
    assert res["big"]["verdict"] == "better"

    # Verify MDE & seeds_for_80pct_power directly via non-central t
    ref_n = {0: 10.0, 1: 11.0, 2: 12.0, 3: 13.0, 4: 14.0}
    arm_n = {0: 10.5, 1: 12.0, 2: 12.2, 3: 14.1, 4: 14.7}
    cmp = compare_arms_to_reference({"ref": ref_n, "arm": arm_n}, "ref", paired=True)["arm"]
    diffs = np.array([arm_n[i] - ref_n[i] for i in range(5)])
    se = float(diffs.std(ddof=1)) / math.sqrt(5)
    t_crit = float(scipy_stats.t.ppf(0.975, df=4))
    nc = cmp["mde"] / se
    achieved = float(scipy_stats.nct.sf(t_crit, 4, nc) + scipy_stats.nct.cdf(-t_crit, 4, nc))
    assert achieved == pytest.approx(0.80, abs=1e-3)
    assert isinstance(cmp["seeds_for_80pct_power"], int) and cmp["seeds_for_80pct_power"] >= 2

    # Single seed -> underpowered, zero NaN
    single = compare_arms_to_reference({"ref": {0: 1.0}, "arm": {0: 2.0}}, "ref")
    assert single["arm"]["verdict"] == "underpowered"
    assert single["arm"]["p_value"] is None


def test_single_seed_llm_item_paired_mcnemar_and_unpaired_fisher() -> None:
    # 200 shared questions: ref solves first 120, arm solves first 145 (25 wins, 0 losses)
    n_items = 200
    ids = tuple(f"q{i}" for i in range(n_items))
    ref_scores = np.array([1.0] * 120 + [0.0] * 80)
    arm_scores = np.array([1.0] * 145 + [0.0] * 55)

    ref_snap = EvalSnapshot(
        seed=0, n=n_items, mean=0.60, std=float(ref_scores.std(ddof=1)),
        is_binary=True, k=120, paired_items=True, scores=ref_scores, item_ids=ids,
    )
    arm_snap = EvalSnapshot(
        seed=0, n=n_items, mean=0.725, std=float(arm_scores.std(ddof=1)),
        is_binary=True, k=145, paired_items=True, scores=arm_scores, item_ids=ids,
    )
    # Scope='auto' with S=1 automatically uses eval-item inference (McNemar)
    cmp = compare_arms_to_reference(
        {"ref": {0: 0.60}, "arm": {0: 0.725}},
        "ref",
        arm_eval_snapshots={"ref": [ref_snap], "arm": [arm_snap]},
        scope="auto",
    )["arm"]
    assert cmp["scope_used"] == "eval"
    assert cmp["test_used"] == "mcnemar"
    assert cmp["paired_items"] is True
    assert cmp["n_items"] == 200
    assert cmp["p_value"] == pytest.approx(2 * (0.5**25))
    assert cmp["verdict"] == "better"

    # Unpaired binomial summary (k, n) uses Fisher exact + Newcombe-Wilson CI
    ref_sum = EvalSnapshot(seed=0, n=200, mean=0.60, std=None, is_binary=True, k=120, paired_items=False)
    arm_sum = EvalSnapshot(seed=0, n=200, mean=0.725, std=None, is_binary=True, k=145, paired_items=False)
    cmp_unpaired = compare_arms_to_reference(
        {"ref": {0: 0.60}, "arm": {0: 0.725}},
        "ref",
        arm_eval_snapshots={"ref": [ref_sum], "arm": [arm_sum]},
        scope="auto",
    )["arm"]
    assert cmp_unpaired["test_used"] == "fisher_exact"
    assert cmp_unpaired["paired_items"] is False
    # Item-paired McNemar is vastly sharper than unpaired Fisher here!
    assert cmp["p_value"] < cmp_unpaired["p_value"]
    assert (cmp["ci_high"] - cmp["ci_low"]) < (cmp_unpaired["ci_high"] - cmp_unpaired["ci_low"])


def test_two_way_variance_decomposition_and_lucky_seed_floor() -> None:
    rng = np.random.default_rng(7)
    N = 200
    ids = tuple(f"item-{j}" for j in range(N))

    # Case 1: Dominated by training-seed variance (seeds shifted by [-10, 0, +10], tiny item noise)
    item_eff = rng.normal(0.0, 0.2, size=N)
    seed_snaps = []
    for s, shift in enumerate([-10.0, 0.0, 10.0]):
        sc = shift + item_eff + rng.normal(0.0, 0.1, size=N)
        seed_snaps.append(
            EvalSnapshot(
                seed=s, n=N, mean=float(sc.mean()), std=float(sc.std(ddof=1)),
                is_binary=False, k=None, paired_items=True, scores=sc, item_ids=ids,
            )
        )
    ev_seed_dom = eval_arm_summary(seed_snaps)
    assert ev_seed_dom is not None
    assert ev_seed_dom["method"] == "two_way"
    assert ev_seed_dom["seed_variance_share"] > 0.95
    assert ev_seed_dom["eval_variance_share"] < 0.05
    assert ev_seed_dom["variance_floor_warning"] is False

    # Case 2: Pure eval-item difficulty + lucky identical seed means -> floor warning triggers!
    big_item_eff = rng.normal(0.0, 5.0, size=N)
    lucky_snaps = []
    for s in range(3):
        noise = rng.normal(0.0, 2.0, size=N)
        noise -= noise.mean()  # force identical seed means by luck!
        sc = big_item_eff + noise
        lucky_snaps.append(
            EvalSnapshot(
                seed=s, n=N, mean=float(sc.mean()), std=float(sc.std(ddof=1)),
                is_binary=False, k=None, paired_items=True, scores=sc, item_ids=ids,
            )
        )
    ev_lucky = eval_arm_summary(lucky_snaps)
    assert ev_lucky is not None
    assert ev_lucky["eval_variance_share"] == pytest.approx(1.0)
    assert ev_lucky["seed_variance_share"] == pytest.approx(0.0)
    assert ev_lucky["variance_floor_warning"] is True
    # Hierarchical SE stays nonzero even though between-seed variance is 0!
    assert ev_lucky["hierarchical_se"] > 0.2

    # Case 3: Unpaired RL rollouts (S=5 seeds, N=20 noisy episodes each, zero true seed shift)
    rl_snaps = []
    for s in range(5):
        ep = rng.normal(100.0, 20.0, size=20)
        ep -= ep.mean() - 100.0  # force nearly identical seed means
        rl_snaps.append(
            EvalSnapshot(
                seed=s, n=20, mean=float(ep.mean()), std=float(ep.std(ddof=1)),
                is_binary=False, k=None, paired_items=False, scores=ep,
            )
        )
    ev_rl = eval_arm_summary(rl_snaps)
    assert ev_rl is not None
    assert ev_rl["eval_variance_share"] == pytest.approx(1.0)
    assert ev_rl["variance_floor_warning"] is True


def test_curve_matrix_n_at_x_masking_and_difference_matrix() -> None:
    # Seed 0 reaches step 3; seed 1 stops at step 2 -> step 3 has n=1 -> CI band must be None!
    mat = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, np.nan]])
    y, lo, hi, n_at_x = aggregate_matrix(mat, "mean_ci", ci_level=0.95)
    assert n_at_x == [2, 2, 1]
    assert y == pytest.approx([2.0, 3.0, 3.0])
    assert lo[0] is not None and hi[0] is not None
    assert lo[2] is None and hi[2] is None

    # Difference matrix paired vs unpaired
    ref_mat = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    arm_mat = ref_mat + 5.0
    dy, dlo, dhi, dn, paired_used = difference_matrix(arm_mat, [0, 1, 2], ref_mat, [0, 1, 2], paired=True)
    assert paired_used is True
    assert dn == [3, 3]
    assert dy == pytest.approx([5.0, 5.0])
    assert dlo == pytest.approx([5.0, 5.0]) and dhi == pytest.approx([5.0, 5.0])


def test_probability_of_improvement_and_markdown_latex_formatting() -> None:
    poi, lo, hi = probability_of_improvement(
        np.array([10.0, 11.0, 12.0]), np.array([1.0, 2.0, 3.0]), goal="maximize", seed=1
    )
    assert poi == 1.0 and lo == 1.0 and hi == 1.0

    # Format a realistic results dict
    arm_m = summarize_arm_metric({0: 12.0, 1: 12.5, 2: 12.2}, n_expected=3)
    ref_m = summarize_arm_metric({0: 10.0, 1: 10.5, 2: 10.2}, n_expected=3)
    cmps = compare_arms_to_reference({"ref": {0: 10.0, 1: 10.5, 2: 10.2}, "arm": {0: 12.0, 1: 12.5, 2: 12.2}}, "ref")
    payload = {
        "varying_keys": ["lr"],
        "metric": {"name": "eval/return", "goal": "maximize"},
        "metric_keys": ["eval/return"],
        "reference_method_id": "ref",
        "rows": [
            {"method_id": "ref", "label": "baseline", "varying_kwargs": {"lr": 1e-4}, "metrics": {"eval/return": ref_m}, "comparisons": {}},
            {"method_id": "arm", "label": "lr=0.001", "varying_kwargs": {"lr": 1e-3}, "metrics": {"eval/return": arm_m}, "comparisons": {"eval/return": cmps["arm"]}},
        ],
    }
    md = format_results_table(payload, fmt="markdown")
    tex = format_results_table(payload, fmt="latex")
    assert "**12.23 [" in md
    assert "\\begin{tabular}" in tex and "\\textbf{" in tex
    assert "\\_" not in tex or "eval" in tex
