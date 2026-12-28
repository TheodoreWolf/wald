"""Little-endian scalar blocks, eval sample codecs, and bounded chart reductions."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from itertools import islice
from struct import Struct

import numpy as np
import zstandard as zstd
from scipy import stats as scipy_stats

from wald.types import DEFAULT_CI_LEVEL, DEFAULT_MAX_CHART_POINTS

from .stats import aggregate_matrix, difference_matrix, sample_mean_std

CHUNK_SIZE = 512
_POINT = Struct("<ddd")
Point = tuple[float, float, float]


def encode_chunk(points: Sequence[Point]) -> bytes:
    if len(points) > CHUNK_SIZE:
        raise ValueError("Chunk too large")
    return zstd.compress(b"".join(_POINT.pack(*p) for p in points))


def decode_chunk(payload: bytes) -> list[Point]:
    return list(_POINT.iter_unpack(zstd.decompress(payload)))


def encode_scores(scores: Sequence[float]) -> bytes:
    arr = np.asarray(scores, dtype="<f8")
    return zstd.compress(arr.tobytes())


def decode_scores(payload: bytes) -> np.ndarray:
    return np.frombuffer(zstd.decompress(payload), dtype="<f8").copy()


def encode_item_ids(item_ids: Sequence[str]) -> bytes:
    raw = json.dumps(list(item_ids), separators=(",", ":")).encode("utf-8")
    return zstd.compress(raw)


def decode_item_ids(payload: bytes) -> tuple[str, ...]:
    return tuple(json.loads(zstd.decompress(payload).decode("utf-8")))


def append_points(conn, kind, run_id, key, points):
    """Called inside the writer transaction. Only rewrite the unfinished tail."""
    identity = kind, run_id, key
    tail = conn.execute(
        """SELECT chunk_seq, count, payload_zstd FROM metric_chunks
           WHERE run_kind=? AND run_id=? AND metric_key=? ORDER BY chunk_seq DESC LIMIT 1""",
        identity,
    ).fetchone()
    seq, block = 0, []
    if tail:
        seq = tail[0]
        if tail[1] < CHUNK_SIZE:
            block = decode_chunk(tail[2])
        else:
            seq += 1
    points = iter(points)
    while new := list(islice(points, CHUNK_SIZE - len(block))):
        block.extend(new)
        steps, walls, _ = zip(*block, strict=True)
        conn.execute(
            """INSERT INTO metric_chunks
               (run_kind, run_id, metric_key, chunk_seq, count, min_step, max_step,
                min_wall, max_wall, payload_zstd) VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(run_kind,run_id,metric_key,chunk_seq) DO UPDATE SET
                 count=excluded.count, min_step=excluded.min_step, max_step=excluded.max_step,
                 min_wall=excluded.min_wall, max_wall=excluded.max_wall,
                 payload_zstd=excluded.payload_zstd""",
            (
                *identity,
                seq,
                len(block),
                min(steps),
                max(steps),
                min(walls),
                max(walls),
                encode_chunk(block),
            ),
        )
        seq += 1
        block = []


def iter_points(conn, kind, run_id, key, *, start=None, end=None, x_axis="step"):
    """Inclusive ranges. Skip disjoint chunks even when WAL uploads arrive out of order."""
    axis, i = ("step", 0) if x_axis == "step" else ("wall", 1)
    lo = float("-inf") if start is None else start
    hi = float("inf") if end is None else end
    chunks = conn.execute(
        f"""SELECT payload_zstd FROM metric_chunks WHERE run_kind=? AND run_id=?
            AND metric_key=? AND max_{axis}>=? AND min_{axis}<=? ORDER BY chunk_seq""",
        (kind, run_id, key, lo, hi),
    )
    for (payload,) in chunks:
        for p in decode_chunk(payload):
            if lo <= p[i] <= hi:
                yield p


def read_tail_mean(
    conn, kind: str, run_id: str, key: str, *, tail_fraction: float = 0.1
) -> float | None:
    """Mean of the last tail_fraction (default 10%) of logged points ordered by step."""
    pts = [(step, value) for step, _, value in iter_points(conn, kind, run_id, key)]
    if not pts:
        return None
    pts.sort(key=lambda pair: pair[0])
    k = max(1, math.ceil(len(pts) * tail_fraction))
    tail = [v for _, v in pts[-k:]]
    return float(sum(tail) / len(tail))


def _smoothed(pairs, alpha):
    if not 0 <= alpha < 1:
        raise ValueError("Expected 0 <= ema < 1")
    previous = None
    for x, value in pairs:
        previous = value if previous is None else alpha * previous + (1 - alpha) * value
        yield x, previous


def apply_ema(ys, alpha):
    return [v for _, v in _smoothed(enumerate(ys), alpha)]


def reduce_curve(points: Iterable[tuple], count: int, max_points: int):
    """Stream extrema in input order, retaining any extra fields (e.g. bands, n_at_x)."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    if count <= max_points:
        return list(points)
    it = iter(points)
    first = next(it)
    if max_points == 1:
        return [first]
    out = [first]
    buckets = (max_points - 2) // 2
    if buckets == 0:
        middle = max(
            islice(it, count - 2),
            key=lambda p: abs((p[1] or 0.0) - (first[1] or 0.0)),
        )
        return [first, middle, next(it)] if max_points == 3 else [first, next(it)]
    previous = 0
    for b in range(1, buckets + 1):
        stop = (count - 2) * b // buckets
        low = high = (previous, next(it))
        for i in range(previous + 1, stop):
            p = next(it)
            pv = p[1]
            if pv is not None:
                if low[1][1] is None or pv < low[1][1]:
                    low = i, p
                if high[1][1] is None or pv >= high[1][1]:
                    high = i, p
        out.extend((low[1], high[1]) if low[0] < high[0] else (high[1], low[1]))
        previous = stop
    out.append(next(it))
    return out


def downsample_series(xs, ys, max_points=DEFAULT_MAX_CHART_POINTS):
    pairs = reduce_curve(zip(xs, ys, strict=True), len(xs), max_points)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _curve(conn, kind, run_id, key, x_axis, ema, x_offset: float = 0.0):
    points = iter_points(conn, kind, run_id, key)
    if x_axis == "wall_time":
        return _smoothed(((max(0.0, wall - x_offset), y) for _, wall, y in points), ema)
    return _smoothed(((step, y) for step, _, y in points), ema)


def read_curve(conn, kind, run_id, key, count, x_axis, ema, max_points, x_offset: float = 0.0):
    """Smooth at original resolution while holding just one block plus chart output."""
    points = _curve(conn, kind, run_id, key, x_axis, ema, x_offset)
    pairs = sorted(reduce_curve(points, count, max_points), key=lambda p: p[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def mean_std(values):
    """Sample mean and sample std (ddof=1). Returns (mean, None) for n < 2."""
    return sample_mean_std(values)


def _interpolate_curves(
    series_list: Sequence[tuple[Sequence[float], Sequence[float]]],
    grid: Sequence[float] | None = None,
) -> tuple[list[float], np.ndarray]:
    """Interpolate each curve onto the observed union grid without extrapolating past ends."""
    curves: list[tuple[list[float], list[float]]] = []
    grid_set: set[float] = set()
    for xs, ys in series_list:
        samples = dict(zip(xs, ys, strict=True))
        if samples:
            axes = sorted(samples)
            grid_set.update(axes)
            curves.append((axes, [samples[x] for x in axes]))
    if not curves:
        return [], np.empty((0, 0), dtype=np.float64)
    target_grid = list(grid) if grid is not None else sorted(grid_set)
    if not target_grid:
        return [], np.empty((len(curves), 0), dtype=np.float64)
    grid_arr = np.asarray(target_grid, dtype=np.float64)
    mat = np.full((len(curves), len(target_grid)), np.nan, dtype=np.float64)
    for idx, (xs, ys) in enumerate(curves):
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        in_range = (grid_arr >= x_arr[0]) & (grid_arr <= x_arr[-1])
        if np.any(in_range):
            mat[idx, in_range] = np.interp(grid_arr[in_range], x_arr, y_arr)
    return target_grid, mat


def aggregate_seed_series_detailed(
    series_list,
    mode: str = "mean_ci",
    max_points: int = DEFAULT_MAX_CHART_POINTS,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = 0,
):
    """Aggregate multiple seed curves and return (x, y, y_low, y_high, n_seeds, n_at_x)."""
    if mode not in ("mean_ci", "iqm_ci", "mean_std", "median_iqr"):
        raise ValueError(f"Unknown aggregation '{mode}'")
    grid, mat = _interpolate_curves(series_list)
    n_curves = int(mat.shape[0])
    if not grid:
        return [], [], [], [], 0, []
    ys, lo, hi, n_at_x = aggregate_matrix(mat, mode, ci_level=ci_level, seed=seed)
    combined = list(zip(grid, ys, lo, hi, n_at_x, strict=True))
    reduced = reduce_curve(combined, len(combined), max_points)
    return (
        [p[0] for p in reduced],
        [p[1] for p in reduced],
        [p[2] for p in reduced],
        [p[3] for p in reduced],
        n_curves,
        [p[4] for p in reduced],
    )


def aggregate_seed_series(
    series_list,
    mode: str = "mean_std",
    max_points: int = DEFAULT_MAX_CHART_POINTS,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
):
    """Backward-compatible 5-tuple wrapper returning (x, y, y_low, y_high, n_seeds)."""
    xs, ys, lo, hi, n_seeds, _ = aggregate_seed_series_detailed(
        series_list, mode, max_points, ci_level=ci_level
    )
    return xs, ys, lo, hi, n_seeds


def _band_stream(x: float, values: list[float], mode: str, t_crit: float | None):
    n = len(values)
    if mode in ("mean_ci", "mean_std"):
        mean = sum(values) / n
        if n < 2:
            if mode == "mean_ci":
                return x, mean, None, None, n
            return x, mean, mean, mean, n
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(var)
        if mode == "mean_ci":
            hw = (t_crit or 0.0) * std / math.sqrt(n)
            return x, mean, mean - hw, mean + hw, n
        return x, mean, mean - std, mean + std, n
    values.sort()
    pos_50 = (n - 1) * 0.5
    pos_25 = (n - 1) * 0.25
    pos_75 = (n - 1) * 0.75

    def _q(pos: float) -> float:
        i = int(pos)
        return values[i] if pos == i else values[i] + (pos - i) * (values[i + 1] - values[i])

    return x, _q(pos_50), _q(pos_25), _q(pos_75), n


class _DifferentGrid(Exception):
    pass


def _aligned(streams, mode: str, t_crit: float | None):
    for points in zip(*streams, strict=True):
        x = points[0][0]
        if any(p[0] != x for p in points):
            raise _DifferentGrid
        yield _band_stream(x, [p[1] for p in points], mode, t_crit)


def read_aggregate_detailed(
    conn,
    kind,
    runs,
    key,
    x_axis,
    ema,
    mode,
    max_points,
    x_offset: float = 0.0,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = 0,
):
    """Reduce aligned seeds in lockstep; interpolate bounded curves for unequal grids or iqm_ci."""
    if mode not in ("mean_ci", "iqm_ci", "mean_std", "median_iqr"):
        raise ValueError(f"Unknown aggregation '{mode}'")
    runs = [(*run, x_offset) if len(run) == 2 else run for run in runs]
    counts = {count for _, count, _ in runs}
    n_runs = len(runs)
    if len(counts) == 1 and mode != "iqm_ci":
        t_crit = (
            float(scipy_stats.t.ppf(0.5 + ci_level / 2.0, df=n_runs - 1))
            if mode == "mean_ci" and n_runs >= 2
            else None
        )
        streams = [
            _curve(conn, kind, run_id, key, x_axis, ema, offset) for run_id, _, offset in runs
        ]
        try:
            points = reduce_curve(_aligned(streams, mode, t_crit), counts.pop(), max_points)
            ordered = sorted(points, key=lambda p: p[0])
            return (
                [p[0] for p in ordered],
                [p[1] for p in ordered],
                [p[2] for p in ordered],
                [p[3] for p in ordered],
                n_runs,
                [p[4] for p in ordered],
            )
        except _DifferentGrid:
            pass
    curves = [
        read_curve(conn, kind, run_id, key, count, x_axis, ema, max_points, offset)
        for run_id, count, offset in runs
    ]
    return aggregate_seed_series_detailed(curves, mode, max_points, ci_level=ci_level, seed=seed)


def read_aggregate(
    conn,
    kind,
    runs,
    key,
    x_axis,
    ema,
    mode,
    max_points,
    x_offset: float = 0.0,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
):
    xs, ys, lo, hi, n_seeds, _ = read_aggregate_detailed(
        conn, kind, runs, key, x_axis, ema, mode, max_points, x_offset, ci_level=ci_level
    )
    return xs, ys, lo, hi, n_seeds


def read_difference_curve(
    conn,
    kind: str,
    arm_runs: Sequence[tuple[int, str, int, float]],
    ref_runs: Sequence[tuple[int, str, int, float]],
    key: str,
    x_axis: str,
    ema: float,
    max_points: int,
    *,
    paired: bool = True,
    ci_level: float = DEFAULT_CI_LEVEL,
):
    """Compute Delta(t) = Arm(t) - Ref(t) with paired (or Welch) t-CI band."""
    arm_curves = [
        (seed, *read_curve(conn, kind, run_id, key, count, x_axis, ema, max_points, offset))
        for seed, run_id, count, offset in arm_runs
    ]
    ref_curves = [
        (seed, *read_curve(conn, kind, run_id, key, count, x_axis, ema, max_points, offset))
        for seed, run_id, count, offset in ref_runs
    ]
    arm_curves = [(s, xs, ys) for s, xs, ys in arm_curves if xs]
    ref_curves = [(s, xs, ys) for s, xs, ys in ref_curves if xs]
    if not arm_curves or not ref_curves:
        return [], [], [], [], 0, [], False

    union_grid = sorted({x for _, xs, _ in [*arm_curves, *ref_curves] for x in xs})
    _, arm_mat = _interpolate_curves([(xs, ys) for _, xs, ys in arm_curves], grid=union_grid)
    _, ref_mat = _interpolate_curves([(xs, ys) for _, xs, ys in ref_curves], grid=union_grid)
    ys, lo, hi, n_at_x, paired_used = difference_matrix(
        arm_mat,
        [s for s, _, _ in arm_curves],
        ref_mat,
        [s for s, _, _ in ref_curves],
        paired=paired,
        ci_level=ci_level,
    )
    valid_rows = [
        (x, y, ylo, yhi, n)
        for x, y, ylo, yhi, n in zip(union_grid, ys, lo, hi, n_at_x, strict=True)
        if y is not None
    ]
    if not valid_rows:
        return [], [], [], [], 0, [], paired_used
    reduced = reduce_curve(valid_rows, len(valid_rows), max_points)
    n_seeds = max((p[4] for p in reduced), default=0)
    return (
        [p[0] for p in reduced],
        [p[1] for p in reduced],
        [p[2] for p in reduced],
        [p[3] for p in reduced],
        n_seeds,
        [p[4] for p in reduced],
        paired_used,
    )
