"""Statistical inference, confidence intervals, and eval variance decomposition."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize
from scipy import stats as scipy_stats

from wald.types import DEFAULT_CI_LEVEL

RESULTS_BOOTSTRAP_RESAMPLES = 2000
CURVE_BOOTSTRAP_RESAMPLES = 500
EXACT_PERMUTATION_MAX_N = 12
MC_PERMUTATION_RESAMPLES = 10_000
MAX_POWER_SEEDS = 1000


@dataclass(frozen=True, slots=True)
class EvalSnapshot:
    """One per-trial evaluation sample snapshot (raw scores or summary counts/moments)."""

    seed: int
    n: int
    mean: float
    std: float | None
    is_binary: bool
    k: int | None
    paired_items: bool
    scores: np.ndarray | None = None
    item_ids: tuple[str, ...] | None = None


def _clean(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _seed_from(*parts: Any) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest()[:8], "little")


def _validate_ci_level(ci_level: float) -> float:
    if not (0.5 <= ci_level < 1.0) or not math.isfinite(ci_level):
        raise ValueError("ci_level must be finite and in [0.5, 1.0)")
    return float(ci_level)


def sample_mean_std(values: Sequence[float]) -> tuple[float, float | None]:
    """Return (mean, sample_std with ddof=1). Returns std=None when n < 2."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute mean_std of empty sequence")
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, None
    return mean, float(arr.std(ddof=1))


def student_t_ci(
    values: Sequence[float] | np.ndarray, ci_level: float = DEFAULT_CI_LEVEL
) -> dict[str, float | int | None]:
    """Compute sample mean, sample std (ddof=1), SE, and Student-t CI."""
    ci_level = _validate_ci_level(ci_level)
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return dict(mean=None, std=None, se=None, ci_low=None, ci_high=None, n=0)
    mean = float(arr.mean())
    if n < 2:
        return dict(mean=mean, std=None, se=None, ci_low=None, ci_high=None, n=n)
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=n - 1))
    hw = t_crit * se
    return dict(
        mean=mean,
        std=std,
        se=se,
        ci_low=mean - hw,
        ci_high=mean + hw,
        n=n,
    )


def wilson_ci(k: int, n: int, ci_level: float = DEFAULT_CI_LEVEL) -> tuple[float, float, float]:
    """Wilson score interval for binomial proportion k / n."""
    ci_level = _validate_ci_level(ci_level)
    if n < 1 or not (0 <= k <= n):
        raise ValueError("Expected 0 <= k <= n with n >= 1")
    p = k / n
    z = float(scipy_stats.norm.ppf(0.5 + ci_level / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return p, lo, hi


def iqm_value(values: Sequence[float] | np.ndarray) -> float | None:
    """Interquartile mean (25% trimmed mean). Defined for n >= 4."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 4:
        return None
    return float(scipy_stats.trim_mean(arr, 0.25))


def iqm_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    ci_level: float = DEFAULT_CI_LEVEL,
    *,
    seed: int = 0,
    n_resamples: int = RESULTS_BOOTSTRAP_RESAMPLES,
) -> tuple[float | None, float | None, float | None]:
    """Deterministic vectorized bootstrap CI for the interquartile mean (n >= 4)."""
    ci_level = _validate_ci_level(ci_level)
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n < 4:
        return None, None, None
    est = float(scipy_stats.trim_mean(arr, 0.25))
    if float(np.ptp(arr)) == 0.0:
        return est, est, est
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    sampled = np.sort(arr[idx], axis=1)
    trim = int(n * 0.25)
    iqms = sampled[:, trim : n - trim].mean(axis=1)
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(iqms, [alpha / 2.0, 1.0 - alpha / 2.0])
    return est, float(lo), float(hi)


def _exact_t_mde(df: float, se: float, alpha: float, power: float = 0.80) -> float | None:
    """Minimum detectable effect at target two-sided power via non-central t."""
    if df < 1.0 or not math.isfinite(se) or se <= 0.0:
        return None
    t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df))

    def achieved_power(nc: float) -> float:
        # Two-sided power P(|T| > t_crit | ncp=nc)
        return float(
            scipy_stats.nct.sf(t_crit, df, nc) + scipy_stats.nct.cdf(-t_crit, df, nc)
        )

    # Normal/t upper bracket
    guess = t_crit + float(scipy_stats.t.ppf(power, df=df))
    hi = max(guess * 1.5, 1.0)
    while achieved_power(hi) < power and hi < 1e6:
        hi *= 2.0
    if achieved_power(hi) < power:
        return None
    try:
        nc_star = float(optimize.brentq(lambda nc: achieved_power(nc) - power, 0.0, hi, xtol=1e-4))
    except ValueError:
        return None
    return _clean(nc_star * se)


def _seeds_for_power(
    abs_delta: float,
    unit_sd: float,
    *,
    paired: bool,
    alpha: float,
    power: float = 0.80,
) -> int | None:
    """Smallest integer n per arm achieving >= target two-sided power."""
    if not (math.isfinite(abs_delta) and math.isfinite(unit_sd)) or abs_delta <= 0 or unit_sd <= 0:
        return None
    effect = abs_delta / unit_sd

    def power_at(n: int) -> float:
        df = n - 1 if paired else 2 * n - 2
        if df < 1:
            return 0.0
        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df))
        nc = effect * math.sqrt(n)
        return float(scipy_stats.nct.sf(t_crit, df, nc) + scipy_stats.nct.cdf(-t_crit, df, nc))

    if power_at(2) >= power:
        return 2
    if power_at(MAX_POWER_SEEDS) < power:
        return None
    lo, hi = 2, MAX_POWER_SEEDS
    while lo < hi:
        mid = (lo + hi) // 2
        if power_at(mid) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def adjust_pvalues(
    pvalues: Sequence[float | None], method: str = "holm"
) -> list[float | None]:
    """Adjust p-values for multiple comparisons ('holm', 'bh', or 'none')."""
    if method not in ("holm", "bh", "none"):
        raise ValueError(f"Unsupported correction method '{method}'")
    indexed = [(i, float(p)) for i, p in enumerate(pvalues) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvalues)
    m = len(indexed)
    if m == 0:
        return out
    if method == "none":
        for i, p in indexed:
            out[i] = min(1.0, max(0.0, p))
        return out
    order = sorted(indexed, key=lambda pair: pair[1])
    if method == "holm":
        running_max = 0.0
        for rank, (idx, p) in enumerate(order):
            adj = min(1.0, (m - rank) * p)
            running_max = max(running_max, adj)
            out[idx] = running_max
        return out
    # Benjamini-Hochberg (FDR)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx, p = order[rev_rank]
        adj = min(1.0, p * m / (rev_rank + 1))
        running_min = min(running_min, adj)
        out[idx] = running_min
    return out


def probability_of_improvement(
    arm_vals: np.ndarray,
    ref_vals: np.ndarray,
    *,
    goal: str = "maximize",
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = 0,
    n_resamples: int = 1000,
) -> tuple[float | None, float | None, float | None]:
    """rliable Probability of Improvement P(arm > ref) + 0.5 P(arm == ref) with bootstrap CI."""
    if arm_vals.size == 0 or ref_vals.size == 0:
        return None, None, None
    a = arm_vals if goal != "minimize" else -arm_vals
    r = ref_vals if goal != "minimize" else -ref_vals

    def _poi(x: np.ndarray, y: np.ndarray) -> float:
        diff = x[:, None] - y[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    est = _poi(a, r)
    if a.size < 2 or r.size < 2:
        return est, None, None
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, a.size, size=(n_resamples, a.size))
    idx_r = rng.integers(0, r.size, size=(n_resamples, r.size))
    sa = a[idx_a]
    sr = r[idx_r]
    diffs = sa[:, :, None] - sr[:, None, :]
    boots = ((diffs > 0) + 0.5 * (diffs == 0)).mean(axis=(1, 2))
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return est, float(lo), float(hi)


def _paired_sign_flip_pvalue(diffs: np.ndarray, seed: int = 0) -> float:
    n = int(diffs.size)
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0
    if n <= EXACT_PERMUTATION_MAX_N:
        # Enumerate all 2^n sign assignments deterministically
        patterns = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
        means = np.abs((patterns @ diffs) / n)
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(MC_PERMUTATION_RESAMPLES, n))
    means = np.abs((signs @ diffs) / n)
    return float((1 + np.sum(means >= obs - 1e-12)) / (MC_PERMUTATION_RESAMPLES + 1))


def _unpaired_permutation_pvalue(a: np.ndarray, r: np.ndarray, seed: int = 0) -> float:
    obs = abs(float(a.mean() - r.mean()))
    if obs == 0.0:
        return 1.0
    res = scipy_stats.permutation_test(
        (a, r),
        lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        vectorized=True,
        n_resamples=MC_PERMUTATION_RESAMPLES,
        alternative="two-sided",
        random_state=np.random.default_rng(seed),
    )
    return float(res.pvalue)


def _bootstrap_diff_test(
    a: np.ndarray,
    r: np.ndarray,
    *,
    paired: bool,
    ci_level: float,
    seed: int,
    n_resamples: int = RESULTS_BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float, bool]:
    """Return (ci_low, ci_high, p_value, small_n_warning) via shifted bootstrap."""
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci_level
    if paired:
        diffs = a - r
        n = int(diffs.size)
        obs = float(diffs.mean())
        small_n = n < 6
        if float(np.ptp(diffs)) == 0.0:
            return obs, obs, (1.0 if obs == 0.0 else 0.0), small_n
        idx = rng.integers(0, n, size=(n_resamples, n))
        boots = diffs[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
        centered = diffs - obs
        null_boots = centered[idx].mean(axis=1)
        pval = float((1 + np.sum(np.abs(null_boots) >= abs(obs) - 1e-12)) / (n_resamples + 1))
        return float(lo), float(hi), pval, small_n

    na, nr = int(a.size), int(r.size)
    obs = float(a.mean() - r.mean())
    small_n = min(na, nr) < 6
    if float(np.ptp(a)) == 0.0 and float(np.ptp(r)) == 0.0:
        return obs, obs, (1.0 if obs == 0.0 else 0.0), small_n
    idx_a = rng.integers(0, na, size=(n_resamples, na))
    idx_r = rng.integers(0, nr, size=(n_resamples, nr))
    boots = a[idx_a].mean(axis=1) - r[idx_r].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    ca = a - a.mean()
    cr = r - r.mean()
    null_boots = ca[idx_a].mean(axis=1) - cr[idx_r].mean(axis=1)
    pval = float((1 + np.sum(np.abs(null_boots) >= abs(obs) - 1e-12)) / (n_resamples + 1))
    return float(lo), float(hi), pval, small_n


def _welch_t_from_stats(
    mean_a: float,
    std_a: float,
    n_a: int,
    mean_r: float,
    std_r: float,
    n_r: int,
    ci_level: float,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Return (ci_low, ci_high, p_value, se, df) for Welch's two-sample t-test."""
    delta = mean_a - mean_r
    va = (std_a * std_a) / n_a
    vr = (std_r * std_r) / n_r
    se = math.sqrt(va + vr)
    if se == 0.0:
        return delta, delta, (1.0 if delta == 0.0 else 0.0), 0.0, float(n_a + n_r - 2)
    denom = (va * va) / (n_a - 1) + (vr * vr) / (n_r - 1)
    df = ((va + vr) ** 2) / denom if denom > 0 else float(n_a + n_r - 2)
    t_stat = delta / se
    pval = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df))
    t_crit = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=df))
    hw = t_crit * se
    return delta - hw, delta + hw, pval, se, df


def _eval_snapshot_ci(snap: EvalSnapshot, ci_level: float) -> dict[str, Any]:
    """Compute within-run eval CI for a single EvalSnapshot."""
    if snap.is_binary and snap.k is not None:
        mean, lo, hi = wilson_ci(snap.k, snap.n, ci_level)
        se = math.sqrt(mean * (1.0 - mean) / snap.n)
        return dict(
            n_items=snap.n,
            is_binary=True,
            k=snap.k,
            mean=mean,
            std=_clean(snap.std),
            se=_clean(se),
            ci_low=_clean(lo),
            ci_high=_clean(hi),
            method="wilson",
            paired_items=snap.paired_items,
        )
    if snap.scores is not None and snap.scores.size >= 2:
        res = student_t_ci(snap.scores, ci_level)
        return dict(
            n_items=snap.n,
            is_binary=False,
            k=None,
            mean=res["mean"],
            std=res["std"],
            se=res["se"],
            ci_low=res["ci_low"],
            ci_high=res["ci_high"],
            method="t",
            paired_items=snap.paired_items,
        )
    if snap.std is not None and snap.n >= 2:
        se = snap.std / math.sqrt(snap.n)
        t_crit = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=snap.n - 1))
        hw = t_crit * se
        return dict(
            n_items=snap.n,
            is_binary=False,
            k=None,
            mean=snap.mean,
            std=snap.std,
            se=se,
            ci_low=snap.mean - hw,
            ci_high=snap.mean + hw,
            method="t",
            paired_items=snap.paired_items,
        )
    return dict(
        n_items=snap.n,
        is_binary=snap.is_binary,
        k=snap.k,
        mean=snap.mean,
        std=_clean(snap.std),
        se=None,
        ci_low=None,
        ci_high=None,
        method="none",
        paired_items=snap.paired_items,
    )


def _align_eval_matrix(snapshots: Sequence[EvalSnapshot]) -> tuple[np.ndarray, list[str] | None] | None:
    """If all snapshots have paired_items scores over overlapping items, return (S x N) matrix."""
    if not snapshots:
        return None
    if any(s.scores is None or not s.paired_items for s in snapshots):
        return None
    with_ids = [s.item_ids is not None for s in snapshots]
    if all(with_ids):
        common = set(snapshots[0].item_ids or ())
        for s in snapshots[1:]:
            common.intersection_update(s.item_ids or ())
        if len(common) < 2:
            return None
        ordered_ids = [item for item in (snapshots[0].item_ids or ()) if item in common]
        rows = []
        for s in snapshots:
            lookup = {item: idx for idx, item in enumerate(s.item_ids or ())}
            rows.append(np.array([float(s.scores[lookup[item]]) for item in ordered_ids]))  # type: ignore[index]
        return np.vstack(rows), ordered_ids
    if not any(with_ids):
        lengths = {int(s.scores.size) for s in snapshots if s.scores is not None}
        if len(lengths) == 1 and next(iter(lengths)) >= 2:
            return np.vstack([s.scores for s in snapshots if s.scores is not None]), None
    return None


def eval_arm_summary(
    snapshots: Sequence[EvalSnapshot], ci_level: float = DEFAULT_CI_LEVEL
) -> dict[str, Any] | None:
    """Summarize eval_samples for one arm (single-seed CI or multi-seed variance decomposition)."""
    if not snapshots:
        return None
    ci_level = _validate_ci_level(ci_level)
    n_seeds = len(snapshots)
    total_items = sum(s.n for s in snapshots)
    all_binary = all(s.is_binary and s.k is not None for s in snapshots)

    if n_seeds == 1:
        single = _eval_snapshot_ci(snapshots[0], ci_level)
        single.update(
            n_seeds=1,
            total_items=total_items,
            seed_variance_share=None,
            eval_variance_share=None,
            variance_floor_warning=False,
            hierarchical_se=single["se"],
            hierarchical_ci_low=single["ci_low"],
            hierarchical_ci_high=single["ci_high"],
        )
        return single

    # Multi-seed: compute pooled eval-only CI + variance decomposition (two-way vs unpaired ANOVA)
    seed_means = np.array([s.mean for s in snapshots], dtype=np.float64)
    grand_mean = float(seed_means.mean())
    aligned = _align_eval_matrix(snapshots)

    if aligned is not None:
        mat, _ = aligned
        S, N = mat.shape
        row_means = mat.mean(axis=1)
        col_means = mat.mean(axis=0)
        mu = float(mat.mean())
        ms_seed = float(N * np.sum((row_means - mu) ** 2) / (S - 1))
        ms_item = float(S * np.sum((col_means - mu) ** 2) / (N - 1))
        resid = mat - row_means[:, None] - col_means[None, :] + mu
        ms_err = float(np.sum(resid * resid) / ((S - 1) * (N - 1)))

        v_seed = max(0.0, (ms_seed - ms_err) / (S * N))
        v_item = max(0.0, (ms_item - ms_err) / (S * N))
        v_err = ms_err / (S * N)
        v_total = v_seed + v_item + v_err
        seed_share = (v_seed / v_total) if v_total > 0 else None
        eval_share = ((v_item + v_err) / v_total) if v_total > 0 else None
        floor_warning = bool(ms_err > 0 and ms_seed < ms_err)

        # Eval-only CI (fixed seeds, across N items)
        eval_ci = student_t_ci(col_means, ci_level)
        # Hierarchical CI (fresh seeds + fresh items) via two-way SE + Satterthwaite df
        h_se = math.sqrt(v_total)
        num = (ms_seed + ms_item) ** 2
        den = (ms_seed**2) / (S - 1) + (ms_item**2) / (N - 1)
        h_df = max(float(S - 1), min(float(S * N - 1), num / den)) if den > 0 else float(S - 1)
        h_hw = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=h_df)) * h_se if h_se > 0 else 0.0
        return dict(
            n_seeds=n_seeds,
            n_items=N,
            total_items=total_items,
            is_binary=all_binary,
            k=sum(s.k or 0 for s in snapshots) if all_binary else None,
            mean=mu,
            std=eval_ci["std"],
            se=eval_ci["se"],
            ci_low=eval_ci["ci_low"],
            ci_high=eval_ci["ci_high"],
            method="two_way",
            paired_items=True,
            seed_variance_share=_clean(seed_share),
            eval_variance_share=_clean(eval_share),
            variance_floor_warning=floor_warning,
            hierarchical_se=_clean(h_se),
            hierarchical_ci_low=_clean(mu - h_hw),
            hierarchical_ci_high=_clean(mu + h_hw),
        )

    # Unpaired eval episodes/items across seeds (classic random-effects ANOVA)
    v_between = float(seed_means.var(ddof=1)) / n_seeds
    within_terms = []
    for s in snapshots:
        if s.std is not None and s.n >= 1:
            within_terms.append((s.std * s.std) / s.n)
        elif s.is_binary and s.k is not None and s.n >= 2:
            p = s.k / s.n
            within_terms.append((p * (1.0 - p)) / (s.n - 1))
    v_within = (sum(within_terms) / (n_seeds * n_seeds)) if len(within_terms) == n_seeds else None

    seed_share = None
    eval_share = None
    floor_warning = False
    h_se = math.sqrt(v_between)
    if v_within is not None:
        v_floor = max(v_between, v_within)
        if v_floor > 0:
            v_seed = max(0.0, v_between - v_within)
            seed_share = v_seed / v_floor
            eval_share = v_within / v_floor
        floor_warning = bool(v_within > 0 and v_between < 0.5 * v_within)
        h_se = math.sqrt(v_floor)

    # Eval-only CI (treating seeds as fixed, pooling independent eval samples)
    if all_binary:
        k_tot = sum(s.k or 0 for s in snapshots)
        p_pool, lo_pool, hi_pool = wilson_ci(k_tot, total_items, ci_level)
        eval_se = math.sqrt(p_pool * (1.0 - p_pool) / total_items)
        eval_method = "wilson"
    elif v_within is not None:
        eval_se = math.sqrt(v_within)
        df_pool = max(1, total_items - n_seeds)
        hw_pool = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=df_pool)) * eval_se
        lo_pool, hi_pool = grand_mean - hw_pool, grand_mean + hw_pool
        eval_method = "pooled_t"
    else:
        eval_se = lo_pool = hi_pool = None
        eval_method = "none"

    h_hw = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=n_seeds - 1)) * h_se
    return dict(
        n_seeds=n_seeds,
        n_items=round(total_items / n_seeds),
        total_items=total_items,
        is_binary=all_binary,
        k=sum(s.k or 0 for s in snapshots) if all_binary else None,
        mean=grand_mean,
        std=_clean(float(seed_means.std(ddof=1))),
        se=_clean(eval_se),
        ci_low=_clean(lo_pool),
        ci_high=_clean(hi_pool),
        method=eval_method,
        paired_items=False,
        seed_variance_share=_clean(seed_share),
        eval_variance_share=_clean(eval_share),
        variance_floor_warning=floor_warning,
        hierarchical_se=_clean(h_se),
        hierarchical_ci_low=_clean(grand_mean - h_hw),
        hierarchical_ci_high=_clean(grand_mean + h_hw),
    )


def _compare_eval_only(
    arm_snaps: Sequence[EvalSnapshot],
    ref_snaps: Sequence[EvalSnapshot],
    *,
    ci_level: float,
    goal: str,
) -> dict[str, Any] | None:
    """Compare two arms at the eval-item/episode level (fixed checkpoints)."""
    if not arm_snaps or not ref_snaps:
        return None
    # Try item-paired comparison if all snapshots support paired_items
    aligned_all = _align_eval_matrix([*arm_snaps, *ref_snaps])
    if aligned_all is not None:
        mat, _ = aligned_all
        na_s = len(arm_snaps)
        a_items = mat[:na_s].mean(axis=0)
        r_items = mat[na_s:].mean(axis=0)
        diffs = a_items - r_items
        n_items = int(diffs.size)
        delta = float(diffs.mean())
        single_binary = (
            na_s == 1
            and len(ref_snaps) == 1
            and arm_snaps[0].is_binary
            and ref_snaps[0].is_binary
        )
        t_res = student_t_ci(diffs, ci_level)
        if single_binary:
            b = int(np.sum((a_items == 1.0) & (r_items == 0.0)))
            c = int(np.sum((a_items == 0.0) & (r_items == 1.0)))
            pval = float(scipy_stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
            method = "mcnemar"
        else:
            se = t_res["se"]
            if se is None or se == 0.0:
                pval = 1.0 if delta == 0.0 else 0.0
            else:
                pval = float(2.0 * scipy_stats.t.sf(abs(delta / se), df=n_items - 1))
            method = "item_paired_t"
        alpha = 1.0 - ci_level
        mde = (
            _exact_t_mde(n_items - 1, float(t_res["se"]), alpha)
            if t_res["se"] is not None
            else None
        )
        return dict(
            delta=delta,
            ci_low=t_res["ci_low"],
            ci_high=t_res["ci_high"],
            p_value=_clean(pval),
            method=method,
            paired_items=True,
            n_items=n_items,
            mde=mde,
            prob_improvement=None,
            prob_improvement_ci_low=None,
            prob_improvement_ci_high=None,
        )

    # Unpaired binary: Newcombe-Wilson + Fisher exact / chi2
    if all(s.is_binary and s.k is not None for s in arm_snaps) and all(
        s.is_binary and s.k is not None for s in ref_snaps
    ):
        ka = sum(s.k or 0 for s in arm_snaps)
        na = sum(s.n for s in arm_snaps)
        kr = sum(s.k or 0 for s in ref_snaps)
        nr = sum(s.n for s in ref_snaps)
        pa, la, ua = wilson_ci(ka, na, ci_level)
        pr, lr, ur = wilson_ci(kr, nr, ci_level)
        delta = pa - pr
        lo = delta - math.sqrt((pa - la) ** 2 + (ur - pr) ** 2)
        hi = delta + math.sqrt((ua - pa) ** 2 + (pr - lr) ** 2)
        if na + nr <= 5000:
            pval = float(scipy_stats.fisher_exact([[ka, na - ka], [kr, nr - kr]]).pvalue)
            method = "fisher_exact"
        else:
            p_pool = (ka + kr) / (na + nr)
            se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / na + 1.0 / nr))
            pval = (
                float(2.0 * scipy_stats.norm.sf(abs(delta) / se_pool))
                if se_pool > 0
                else (1.0 if delta == 0 else 0.0)
            )
            method = "two_proportion_z"
        return dict(
            delta=delta,
            ci_low=max(-1.0, lo),
            ci_high=min(1.0, hi),
            p_value=_clean(pval),
            method=method,
            paired_items=False,
            n_items=min(na, nr),
            mde=None,
            prob_improvement=None,
            prob_improvement_ci_low=None,
            prob_improvement_ci_high=None,
        )

    # Unpaired continuous: pooled scores or summary Welch-t
    a_scores = [s.scores for s in arm_snaps if s.scores is not None]
    r_scores = [s.scores for s in ref_snaps if s.scores is not None]
    if len(a_scores) == len(arm_snaps) and len(r_scores) == len(ref_snaps):
        xa = np.concatenate(a_scores)
        xr = np.concatenate(r_scores)
        if xa.size >= 2 and xr.size >= 2:
            lo, hi, pval, se, df = _welch_t_from_stats(
                float(xa.mean()),
                float(xa.std(ddof=1)),
                int(xa.size),
                float(xr.mean()),
                float(xr.std(ddof=1)),
                int(xr.size),
                ci_level,
            )
            mde = _exact_t_mde(df, se, 1.0 - ci_level) if (df and se) else None
            poi, poi_lo, poi_hi = probability_of_improvement(
                xa, xr, goal=goal, ci_level=ci_level, seed=_seed_from("eval-poi", xa.size, xr.size)
            )
            return dict(
                delta=float(xa.mean() - xr.mean()),
                ci_low=_clean(lo),
                ci_high=_clean(hi),
                p_value=_clean(pval),
                method="eval_welch_t",
                paired_items=False,
                n_items=min(int(xa.size), int(xr.size)),
                mde=mde,
                prob_improvement=_clean(poi),
                prob_improvement_ci_low=_clean(poi_lo),
                prob_improvement_ci_high=_clean(poi_hi),
            )

    if len(arm_snaps) == 1 and len(ref_snaps) == 1:
        sa, sr = arm_snaps[0], ref_snaps[0]
        if sa.std is not None and sr.std is not None and sa.n >= 2 and sr.n >= 2:
            lo, hi, pval, se, df = _welch_t_from_stats(
                sa.mean, sa.std, sa.n, sr.mean, sr.std, sr.n, ci_level
            )
            mde = _exact_t_mde(df, se, 1.0 - ci_level) if (df and se) else None
            return dict(
                delta=sa.mean - sr.mean,
                ci_low=_clean(lo),
                ci_high=_clean(hi),
                p_value=_clean(pval),
                method="eval_welch_t",
                paired_items=False,
                n_items=min(sa.n, sr.n),
                mde=mde,
                prob_improvement=None,
                prob_improvement_ci_low=None,
                prob_improvement_ci_high=None,
            )
    return None


def _compare_hierarchical(
    arm_snaps: Sequence[EvalSnapshot],
    ref_snaps: Sequence[EvalSnapshot],
    *,
    paired_seeds: bool,
    ci_level: float,
) -> dict[str, Any] | None:
    """Two-way / variance-floored comparison accounting for BOTH seed and eval-item variance."""
    if len(arm_snaps) < 2 or len(ref_snaps) < 2:
        return None
    # If seeds AND items are both paired, apply two-way ANOVA to the difference matrix D_{s,j}
    by_seed_a = {s.seed: s for s in arm_snaps}
    by_seed_r = {s.seed: s for s in ref_snaps}
    shared_seeds = sorted(set(by_seed_a) & set(by_seed_r))
    if paired_seeds and len(shared_seeds) >= 2:
        pairs_a = [by_seed_a[s] for s in shared_seeds]
        pairs_r = [by_seed_r[s] for s in shared_seeds]
        aligned = _align_eval_matrix([*pairs_a, *pairs_r])
        if aligned is not None:
            mat, _ = aligned
            S = len(shared_seeds)
            diff_mat = mat[:S] - mat[S:]
            _, N = diff_mat.shape
            row_means = diff_mat.mean(axis=1)
            col_means = diff_mat.mean(axis=0)
            delta = float(diff_mat.mean())
            ms_seed = float(N * np.sum((row_means - delta) ** 2) / (S - 1))
            ms_item = float(S * np.sum((col_means - delta) ** 2) / (N - 1))
            resid = diff_mat - row_means[:, None] - col_means[None, :] + delta
            ms_err = float(np.sum(resid * resid) / ((S - 1) * (N - 1)))
            v_seed = max(0.0, (ms_seed - ms_err) / (S * N))
            v_item = max(0.0, (ms_item - ms_err) / (S * N))
            v_err = ms_err / (S * N)
            v_total = v_seed + v_item + v_err
            se = math.sqrt(v_total)
            num = (ms_seed + ms_item) ** 2
            den = (ms_seed**2) / (S - 1) + (ms_item**2) / (N - 1)
            df = max(float(S - 1), min(float(S * N - 1), num / den)) if den > 0 else float(S - 1)
            if se == 0.0:
                pval = 1.0 if delta == 0.0 else 0.0
                hw = 0.0
            else:
                pval = float(2.0 * scipy_stats.t.sf(abs(delta / se), df=df))
                hw = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=df)) * se
            return dict(
                delta=delta,
                ci_low=_clean(delta - hw),
                ci_high=_clean(delta + hw),
                p_value=_clean(pval),
                method="two_way_paired",
                paired=True,
                paired_items=True,
                n_items=N,
                mde=_exact_t_mde(df, se, 1.0 - ci_level) if se > 0 else None,
            )

    # Fallback: combine each arm's hierarchical SE via Welch-style combination
    ea = eval_arm_summary(arm_snaps, ci_level)
    er = eval_arm_summary(ref_snaps, ci_level)
    if not ea or not er or ea["hierarchical_se"] is None or er["hierarchical_se"] is None:
        return None
    va = float(ea["hierarchical_se"]) ** 2
    vr = float(er["hierarchical_se"]) ** 2
    se = math.sqrt(va + vr)
    delta = float(ea["mean"]) - float(er["mean"])
    df = float(min(len(arm_snaps), len(ref_snaps)) - 1)
    if se == 0.0:
        pval = 1.0 if delta == 0.0 else 0.0
        hw = 0.0
    else:
        pval = float(2.0 * scipy_stats.t.sf(abs(delta / se), df=df))
        hw = float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=df)) * se
    return dict(
        delta=delta,
        ci_low=_clean(delta - hw),
        ci_high=_clean(delta + hw),
        p_value=_clean(pval),
        method="hierarchical_welch",
        paired=False,
        paired_items=False,
        n_items=min(ea["n_items"], er["n_items"]),
        mde=_exact_t_mde(df, se, 1.0 - ci_level) if se > 0 else None,
    )


def summarize_arm_metric(
    seed_values: dict[int, float],
    *,
    n_expected: int,
    ci_level: float = DEFAULT_CI_LEVEL,
    eval_snapshots: Sequence[EvalSnapshot] | None = None,
    seed_salt: str = "",
) -> dict[str, Any]:
    """Build full per-arm summary statistics for one metric."""
    ci_level = _validate_ci_level(ci_level)
    ordered = [seed_values[s] for s in sorted(seed_values)]
    arr = np.asarray(ordered, dtype=np.float64)
    t_res = student_t_ci(arr, ci_level)
    iqm_est, iqm_lo, iqm_hi = iqm_bootstrap_ci(
        arr, ci_level, seed=_seed_from("iqm", seed_salt, ordered)
    )
    if arr.size > 0:
        q25, med, q75 = (float(x) for x in np.quantile(arr, [0.25, 0.5, 0.75]))
    else:
        q25 = med = q75 = None
    eval_info = eval_arm_summary(eval_snapshots or (), ci_level)
    return dict(
        mean=t_res["mean"],
        std=t_res["std"],
        se=t_res["se"],
        ci_low=t_res["ci_low"],
        ci_high=t_res["ci_high"],
        ci_level=ci_level,
        iqm=_clean(iqm_est),
        iqm_ci_low=_clean(iqm_lo),
        iqm_ci_high=_clean(iqm_hi),
        median=_clean(med),
        q25=_clean(q25),
        q75=_clean(q75),
        n=int(arr.size),
        n_expected=int(n_expected),
        eval=eval_info,
    )


def compare_arms_to_reference(
    arm_seed_values: dict[str, dict[int, float]],
    reference_arm_id: str,
    *,
    arm_eval_snapshots: dict[str, list[EvalSnapshot]] | None = None,
    arm_interim: dict[str, bool] | None = None,
    goal: str = "maximize",
    paired: bool = True,
    test: str = "t",
    correction: str = "holm",
    ci_level: float = DEFAULT_CI_LEVEL,
    rope: float | None = None,
    scope: str = "auto",
    metric_key: str = "",
) -> dict[str, dict[str, Any]]:
    """Compare every non-reference arm against reference_arm_id with multiplicity adjustment."""
    ci_level = _validate_ci_level(ci_level)
    if test not in ("t", "bootstrap", "permutation"):
        raise ValueError(f"Unsupported test '{test}'")
    if correction not in ("holm", "bh", "none"):
        raise ValueError(f"Unsupported correction '{correction}'")
    if scope not in ("auto", "seeds", "eval", "hierarchical"):
        raise ValueError(f"Unsupported scope '{scope}'")
    if rope is not None and (not math.isfinite(rope) or rope < 0):
        raise ValueError("rope must be finite and non-negative")

    alpha = 1.0 - ci_level
    ref_map = arm_seed_values.get(reference_arm_id, {})
    ref_snaps = (arm_eval_snapshots or {}).get(reference_arm_id, [])
    ref_interim = bool((arm_interim or {}).get(reference_arm_id, False))
    ref_arr = np.asarray([ref_map[s] for s in sorted(ref_map)], dtype=np.float64)
    ref_mean = float(ref_arr.mean()) if ref_arr.size > 0 else None

    arm_ids = [aid for aid in arm_seed_values if aid != reference_arm_id]
    raw_results: list[dict[str, Any]] = []

    for aid in arm_ids:
        a_map = arm_seed_values[aid]
        a_snaps = (arm_eval_snapshots or {}).get(aid, [])
        a_arr = np.asarray([a_map[s] for s in sorted(a_map)], dtype=np.float64)
        interim = ref_interim or bool((arm_interim or {}).get(aid, False))
        shared_seeds = sorted(set(a_map) & set(ref_map))

        # Determine effective scope
        can_seed_compare = (paired and len(shared_seeds) >= 2) or (
            a_arr.size >= 2 and ref_arr.size >= 2
        )
        effective_scope = scope
        if scope == "auto":
            if can_seed_compare:
                effective_scope = "seeds"
            elif a_snaps and ref_snaps:
                effective_scope = "eval"
            else:
                effective_scope = "seeds"

        entry: dict[str, Any] = dict(
            reference_method_id=reference_arm_id,
            scope_used=effective_scope,
            test_used=test,
            paired=False,
            paired_n=len(shared_seeds),
            paired_wins=None,
            paired_ties=None,
            paired_items=False,
            n_items=None,
            delta=None,
            delta_pct=None,
            ci_low=None,
            ci_high=None,
            p_value=None,
            q_value=None,
            correction=correction,
            prob_improvement=None,
            prob_improvement_ci_low=None,
            prob_improvement_ci_high=None,
            mde=None,
            seeds_for_80pct_power=None,
            small_n_warning=False,
            interim=interim,
            verdict="underpowered",
            eval_comparison=None,
        )

        # Always compute eval-level comparison when both arms have eval_samples (helpful secondary readout)
        eval_cmp = _compare_eval_only(a_snaps, ref_snaps, ci_level=ci_level, goal=goal)
        if eval_cmp is not None:
            entry["eval_comparison"] = dict(
                delta=_clean(eval_cmp["delta"]),
                ci_low=_clean(eval_cmp["ci_low"]),
                ci_high=_clean(eval_cmp["ci_high"]),
                p_value=_clean(eval_cmp["p_value"]),
                method=eval_cmp["method"],
                paired_items=eval_cmp["paired_items"],
                n_items=eval_cmp["n_items"],
            )

        if a_arr.size > 0 and ref_arr.size > 0:
            delta_raw = float(a_arr.mean() - ref_arr.mean())
            entry["delta"] = _clean(delta_raw)
            if ref_mean is not None and ref_mean != 0.0:
                entry["delta_pct"] = _clean(100.0 * delta_raw / abs(ref_mean))
            if shared_seeds:
                a_sh = np.array([a_map[s] for s in shared_seeds], dtype=np.float64)
                r_sh = np.array([ref_map[s] for s in shared_seeds], dtype=np.float64)
                sdiff = (a_sh - r_sh) if goal != "minimize" else (r_sh - a_sh)
                entry["paired_wins"] = int(np.sum(sdiff > 0))
                entry["paired_ties"] = int(np.sum(sdiff == 0))

        # Populate primary comparison according to effective_scope
        if effective_scope == "eval" and eval_cmp is not None:
            entry["delta"] = _clean(eval_cmp["delta"])
            if ref_mean is not None and ref_mean != 0.0 and entry["delta"] is not None:
                entry["delta_pct"] = _clean(100.0 * entry["delta"] / abs(ref_mean))
            entry["ci_low"] = _clean(eval_cmp["ci_low"])
            entry["ci_high"] = _clean(eval_cmp["ci_high"])
            entry["p_value"] = _clean(eval_cmp["p_value"])
            entry["test_used"] = eval_cmp["method"]
            entry["paired_items"] = bool(eval_cmp["paired_items"])
            entry["n_items"] = eval_cmp["n_items"]
            entry["mde"] = _clean(eval_cmp["mde"])
            entry["prob_improvement"] = _clean(eval_cmp["prob_improvement"])
            entry["prob_improvement_ci_low"] = _clean(eval_cmp["prob_improvement_ci_low"])
            entry["prob_improvement_ci_high"] = _clean(eval_cmp["prob_improvement_ci_high"])
            raw_results.append(entry)
            continue

        if effective_scope == "hierarchical":
            h_cmp = _compare_hierarchical(
                a_snaps, ref_snaps, paired_seeds=paired, ci_level=ci_level
            )
            if h_cmp is not None:
                entry["delta"] = _clean(h_cmp["delta"])
                if ref_mean is not None and ref_mean != 0.0 and entry["delta"] is not None:
                    entry["delta_pct"] = _clean(100.0 * entry["delta"] / abs(ref_mean))
                entry["ci_low"] = _clean(h_cmp["ci_low"])
                entry["ci_high"] = _clean(h_cmp["ci_high"])
                entry["p_value"] = _clean(h_cmp["p_value"])
                entry["test_used"] = h_cmp["method"]
                entry["paired"] = bool(h_cmp["paired"])
                entry["paired_items"] = bool(h_cmp["paired_items"])
                entry["n_items"] = h_cmp["n_items"]
                entry["mde"] = _clean(h_cmp["mde"])
                poi, poi_lo, poi_hi = probability_of_improvement(
                    a_arr, ref_arr, goal=goal, ci_level=ci_level, seed=_seed_from("poi", metric_key, aid)
                )
                entry["prob_improvement"] = _clean(poi)
                entry["prob_improvement_ci_low"] = _clean(poi_lo)
                entry["prob_improvement_ci_high"] = _clean(poi_hi)
                raw_results.append(entry)
                continue
            # Fall back cleanly to seeds scope if eval snapshots unavailable for hierarchical
            entry["scope_used"] = "seeds"

        # Across-seed comparison
        use_paired = bool(paired and len(shared_seeds) >= 2)
        if use_paired:
            a_use = np.array([a_map[s] for s in shared_seeds], dtype=np.float64)
            r_use = np.array([ref_map[s] for s in shared_seeds], dtype=np.float64)
            diffs = a_use - r_use
            delta = float(diffs.mean())
            entry["paired"] = True
            entry["delta"] = _clean(delta)
            if float(r_use.mean()) != 0.0:
                entry["delta_pct"] = _clean(100.0 * delta / abs(float(r_use.mean())))
            n_p = int(diffs.size)
            sd_d = float(diffs.std(ddof=1))
            se_d = sd_d / math.sqrt(n_p)
            df = n_p - 1
            entry["mde"] = _exact_t_mde(df, se_d, alpha)
            entry["seeds_for_80pct_power"] = _seeds_for_power(
                abs(delta), sd_d, paired=True, alpha=alpha
            )

            if test == "t":
                t_res = student_t_ci(diffs, ci_level)
                entry["ci_low"] = t_res["ci_low"]
                entry["ci_high"] = t_res["ci_high"]
                if se_d == 0.0:
                    entry["p_value"] = 1.0 if delta == 0.0 else 0.0
                else:
                    entry["p_value"] = _clean(2.0 * scipy_stats.t.sf(abs(delta / se_d), df=df))
                entry["test_used"] = "paired_t"
            elif test == "bootstrap":
                lo, hi, pval, small_n = _bootstrap_diff_test(
                    a_use, r_use, paired=True, ci_level=ci_level, seed=_seed_from("boot", metric_key, aid)
                )
                entry["ci_low"] = _clean(lo)
                entry["ci_high"] = _clean(hi)
                entry["p_value"] = _clean(pval)
                entry["small_n_warning"] = small_n
                entry["test_used"] = "paired_bootstrap"
            else:
                t_res = student_t_ci(diffs, ci_level)
                entry["ci_low"] = t_res["ci_low"]
                entry["ci_high"] = t_res["ci_high"]
                entry["p_value"] = _clean(
                    _paired_sign_flip_pvalue(diffs, seed=_seed_from("perm", metric_key, aid))
                )
                entry["small_n_warning"] = n_p <= 5
                entry["test_used"] = "paired_permutation"

            poi, poi_lo, poi_hi = probability_of_improvement(
                a_arr, ref_arr, goal=goal, ci_level=ci_level, seed=_seed_from("poi", metric_key, aid)
            )
            entry["prob_improvement"] = _clean(poi)
            entry["prob_improvement_ci_low"] = _clean(poi_lo)
            entry["prob_improvement_ci_high"] = _clean(poi_hi)

        elif a_arr.size >= 2 and ref_arr.size >= 2:
            delta = float(a_arr.mean() - ref_arr.mean())
            sd_a = float(a_arr.std(ddof=1))
            sd_r = float(ref_arr.std(ddof=1))
            lo_w, hi_w, pval_w, se_w, df_w = _welch_t_from_stats(
                float(a_arr.mean()), sd_a, int(a_arr.size), float(ref_arr.mean()), sd_r, int(ref_arr.size), ci_level
            )
            entry["mde"] = _exact_t_mde(df_w, se_w, alpha) if (df_w and se_w) else None
            entry["seeds_for_80pct_power"] = _seeds_for_power(
                abs(delta), math.sqrt(sd_a * sd_a + sd_r * sd_r), paired=False, alpha=alpha
            )

            if test == "t":
                entry["ci_low"] = _clean(lo_w)
                entry["ci_high"] = _clean(hi_w)
                entry["p_value"] = _clean(pval_w)
                entry["test_used"] = "welch_t"
            elif test == "bootstrap":
                lo, hi, pval, small_n = _bootstrap_diff_test(
                    a_arr, ref_arr, paired=False, ci_level=ci_level, seed=_seed_from("boot", metric_key, aid)
                )
                entry["ci_low"] = _clean(lo)
                entry["ci_high"] = _clean(hi)
                entry["p_value"] = _clean(pval)
                entry["small_n_warning"] = small_n
                entry["test_used"] = "unpaired_bootstrap"
            else:
                entry["ci_low"] = _clean(lo_w)
                entry["ci_high"] = _clean(hi_w)
                entry["p_value"] = _clean(
                    _unpaired_permutation_pvalue(a_arr, ref_arr, seed=_seed_from("perm", metric_key, aid))
                )
                entry["small_n_warning"] = min(a_arr.size, ref_arr.size) <= 4
                entry["test_used"] = "unpaired_permutation"

            poi, poi_lo, poi_hi = probability_of_improvement(
                a_arr, ref_arr, goal=goal, ci_level=ci_level, seed=_seed_from("poi", metric_key, aid)
            )
            entry["prob_improvement"] = _clean(poi)
            entry["prob_improvement_ci_low"] = _clean(poi_lo)
            entry["prob_improvement_ci_high"] = _clean(poi_hi)
        elif a_arr.size >= 1 and ref_arr.size >= 1:
            poi, _, _ = probability_of_improvement(a_arr, ref_arr, goal=goal, ci_level=ci_level)
            entry["prob_improvement"] = _clean(poi)

        raw_results.append(entry)

    # Apply multiple-testing adjustment across all compared arms
    q_values = adjust_pvalues([r["p_value"] for r in raw_results], method=correction)
    out: dict[str, dict[str, Any]] = {}
    for aid, entry, q in zip(arm_ids, raw_results, q_values, strict=True):
        entry["q_value"] = _clean(q)
        delta = entry["delta"]
        ci_lo = entry["ci_low"]
        ci_hi = entry["ci_high"]
        if q is None or delta is None:
            entry["verdict"] = "underpowered"
        else:
            sign = -1.0 if goal == "minimize" else 1.0
            s_delta = sign * delta
            s_lo = (sign * ci_lo if sign > 0 else sign * ci_hi) if (ci_lo is not None and ci_hi is not None) else None
            s_hi = (sign * ci_hi if sign > 0 else sign * ci_lo) if (ci_lo is not None and ci_hi is not None) else None
            if rope is not None and rope > 0:
                if q < alpha and s_delta > rope and (s_lo is None or s_lo > 0):
                    entry["verdict"] = "better"
                elif q < alpha and s_delta < -rope and (s_hi is None or s_hi < 0):
                    entry["verdict"] = "worse"
                elif s_lo is not None and s_hi is not None and abs(s_lo) <= rope and abs(s_hi) <= rope:
                    entry["verdict"] = "equivalent"
                else:
                    entry["verdict"] = "ns"
            else:
                if q < alpha and s_delta > 0:
                    entry["verdict"] = "better"
                elif q < alpha and s_delta < 0:
                    entry["verdict"] = "worse"
                else:
                    entry["verdict"] = "ns"
        out[aid] = entry

    return out


def aggregate_matrix(
    ys_mat: np.ndarray,
    mode: str,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = 0,
) -> tuple[list[float | None], list[float | None], list[float | None], list[int]]:
    """Aggregate an (n_curves, n_x) matrix (NaN for missing x) into (y, y_low, y_high, n_at_x)."""
    ci_level = _validate_ci_level(ci_level)
    if mode not in ("mean_ci", "iqm_ci", "mean_std", "median_iqr"):
        raise ValueError(f"Unknown aggregation mode '{mode}'")
    _, n_x = ys_mat.shape
    if n_x == 0:
        return [], [], [], []
    valid = ~np.isnan(ys_mat)
    counts = valid.sum(axis=0).astype(int)
    y_out: list[float | None] = [None] * n_x
    lo_out: list[float | None] = [None] * n_x
    hi_out: list[float | None] = [None] * n_x

    if mode in ("mean_ci", "mean_std"):
        has_any = counts >= 1
        means = np.full(n_x, np.nan)
        means[has_any] = np.nanmean(ys_mat[:, has_any], axis=0)
        has_two = counts >= 2
        stds = np.full(n_x, np.nan)
        if np.any(has_two):
            stds[has_two] = np.nanstd(ys_mat[:, has_two], axis=0, ddof=1)
        if mode == "mean_ci":
            half = np.full(n_x, np.nan)
            if np.any(has_two):
                t_crits = scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=counts[has_two] - 1)
                half[has_two] = t_crits * stds[has_two] / np.sqrt(counts[has_two])
            for i in range(n_x):
                if has_any[i]:
                    m = float(means[i])
                    y_out[i] = m
                    if has_two[i] and math.isfinite(half[i]):
                        lo_out[i] = m - float(half[i])
                        hi_out[i] = m + float(half[i])
        else:
            for i in range(n_x):
                if has_any[i]:
                    m = float(means[i])
                    y_out[i] = m
                    if has_two[i] and math.isfinite(stds[i]):
                        s = float(stds[i])
                        lo_out[i] = m - s
                        hi_out[i] = m + s
                    else:
                        lo_out[i] = m
                        hi_out[i] = m
        return y_out, lo_out, hi_out, counts.tolist()

    if mode == "median_iqr":
        for i in range(n_x):
            col = ys_mat[valid[:, i], i]
            if col.size == 0:
                continue
            q25, med, q75 = (float(v) for v in np.quantile(col, [0.25, 0.5, 0.75]))
            y_out[i] = med
            lo_out[i] = q25
            hi_out[i] = q75
        return y_out, lo_out, hi_out, counts.tolist()

    # iqm_ci (bootstrap IQM where n >= 4, fallback to Student-t CI where 2 <= n < 4)
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci_level
    for i in range(n_x):
        col = ys_mat[valid[:, i], i]
        n = int(col.size)
        if n == 0:
            continue
        if n >= 4:
            est = float(scipy_stats.trim_mean(col, 0.25))
            y_out[i] = est
            if float(np.ptp(col)) == 0.0:
                lo_out[i] = est
                hi_out[i] = est
            else:
                idx = rng.integers(0, n, size=(CURVE_BOOTSTRAP_RESAMPLES, n))
                sampled = np.sort(col[idx], axis=1)
                trim = int(n * 0.25)
                iqms = sampled[:, trim : n - trim].mean(axis=1)
                lo, hi = np.quantile(iqms, [alpha / 2.0, 1.0 - alpha / 2.0])
                lo_out[i] = float(lo)
                hi_out[i] = float(hi)
        elif n >= 2:
            res = student_t_ci(col, ci_level)
            y_out[i] = res["mean"]  # type: ignore[assignment]
            lo_out[i] = res["ci_low"]  # type: ignore[assignment]
            hi_out[i] = res["ci_high"]  # type: ignore[assignment]
        else:
            y_out[i] = float(col[0])
    return y_out, lo_out, hi_out, counts.tolist()


def difference_matrix(
    arm_mat: np.ndarray,
    arm_seeds: Sequence[int],
    ref_mat: np.ndarray,
    ref_seeds: Sequence[int],
    *,
    paired: bool = True,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> tuple[list[float | None], list[float | None], list[float | None], list[int], bool]:
    """Compute Delta(t) = Arm(t) - Ref(t) with paired t-CI (or Welch t-CI fallback)."""
    ci_level = _validate_ci_level(ci_level)
    n_x = arm_mat.shape[1]
    if n_x == 0:
        return [], [], [], [], False

    ref_by_seed = {s: idx for idx, s in enumerate(ref_seeds)}
    shared_pairs = [(i, ref_by_seed[s]) for i, s in enumerate(arm_seeds) if s in ref_by_seed]

    if paired and len(shared_pairs) >= 2:
        diff_rows = np.vstack([arm_mat[ai] - ref_mat[ri] for ai, ri in shared_pairs])
        y, lo, hi, n_at_x = aggregate_matrix(diff_rows, "mean_ci", ci_level=ci_level)
        return y, lo, hi, n_at_x, True

    # Unpaired Welch t-CI per x-coordinate
    valid_a = ~np.isnan(arm_mat)
    valid_r = ~np.isnan(ref_mat)
    na = valid_a.sum(axis=0).astype(int)
    nr = valid_r.sum(axis=0).astype(int)
    y_out: list[float | None] = [None] * n_x
    lo_out: list[float | None] = [None] * n_x
    hi_out: list[float | None] = [None] * n_x
    n_out: list[int] = [0] * n_x
    for i in range(n_x):
        if na[i] == 0 or nr[i] == 0:
            continue
        ca = arm_mat[valid_a[:, i], i]
        cr = ref_mat[valid_r[:, i], i]
        ma, mr = float(ca.mean()), float(cr.mean())
        y_out[i] = ma - mr
        n_out[i] = int(min(na[i], nr[i]))
        if na[i] >= 2 and nr[i] >= 2:
            lo, hi, _, _, _ = _welch_t_from_stats(
                ma, float(ca.std(ddof=1)), int(na[i]), mr, float(cr.std(ddof=1)), int(nr[i]), ci_level
            )
            lo_out[i] = _clean(lo)
            hi_out[i] = _clean(hi)
    return y_out, lo_out, hi_out, n_out, False
