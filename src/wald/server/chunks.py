"""Little-endian scalar blocks and bounded chart reductions."""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from itertools import islice
from math import sqrt
from struct import Struct

import zstandard as zstd

from wald.types import DEFAULT_MAX_CHART_POINTS

CHUNK_SIZE = 512
_POINT = Struct("<ddd")
Point = tuple[float, float, float]


def encode_chunk(points: Sequence[Point]) -> bytes:
    if len(points) > CHUNK_SIZE:
        raise ValueError("Chunk too large")
    return zstd.compress(b"".join(_POINT.pack(*p) for p in points))


def decode_chunk(payload: bytes) -> list[Point]:
    return list(_POINT.iter_unpack(zstd.decompress(payload)))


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
    """Stream extrema in input order, retaining any extra fields (e.g. bands)."""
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
        middle = max(islice(it, count - 2), key=lambda p: abs(p[1] - first[1]))
        return [first, middle, next(it)] if max_points == 3 else [first, next(it)]
    previous = 0
    for b in range(1, buckets + 1):
        stop = (count - 2) * b // buckets
        low = high = (previous, next(it))
        for i in range(previous + 1, stop):
            p = next(it)
            if p[1] < low[1][1]:
                low = i, p
            if p[1] >= high[1][1]:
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


def _quantile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    i = int(pos)
    if pos == i:
        return sorted_values[i]
    return sorted_values[i] + (pos - i) * (sorted_values[i + 1] - sorted_values[i])


def mean_std(values):
    mean = sum(values) / len(values)
    return mean, sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def aggregate_seed_series(series_list, mode="mean_std", max_points=DEFAULT_MAX_CHART_POINTS):
    """Interpolate on observed coordinates without extrapolating past a run's ends."""
    if mode not in ("mean_std", "median_iqr"):
        raise ValueError("Unknown aggregation")
    curves = []
    grid = set()
    for xs, ys in series_list:
        samples = dict(zip(xs, ys, strict=True))
        if samples:
            grid.update(samples)
            axes = sorted(samples)
            curves.append((axes, [samples[x] for x in axes]))

    def aggregate():
        for x in sorted(grid):
            values = []
            for xs, ys in curves:
                if x < xs[0] or x > xs[-1]:
                    continue
                i = bisect_left(xs, x)
                if xs[i] == x:
                    values.append(ys[i])
                else:
                    t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                    values.append(ys[i - 1] + t * (ys[i] - ys[i - 1]))
            yield _band(x, values, mode)

    points = reduce_curve(aggregate(), len(grid), max_points)
    return _bands(points, len(curves))


def _band(x, values, mode):
    if mode == "mean_std":
        mean, std = mean_std(values)
        return x, mean, mean - std, mean + std
    values.sort()
    return x, _quantile(values, 0.5), _quantile(values, 0.25), _quantile(values, 0.75)


def _bands(points, n_seeds):
    return (*([p[i] for p in points] for i in range(4)), n_seeds)


class _DifferentGrid(Exception):
    pass


def _aligned(streams, mode):
    for points in zip(*streams, strict=True):
        x = points[0][0]
        if any(p[0] != x for p in points):
            raise _DifferentGrid
        yield _band(x, [p[1] for p in points], mode)


def read_aggregate(conn, kind, runs, key, x_axis, ema, mode, max_points, x_offset: float = 0.0):
    """Reduce aligned seeds in lockstep. For unequal grids, interpolate bounded curves."""
    runs = [(*run, x_offset) if len(run) == 2 else run for run in runs]
    counts = {count for _, count, _ in runs}
    if len(counts) == 1:
        streams = [
            _curve(conn, kind, run_id, key, x_axis, ema, offset) for run_id, _, offset in runs
        ]
        try:
            points = reduce_curve(_aligned(streams, mode), counts.pop(), max_points)
            return _bands(sorted(points, key=lambda p: p[0]), len(runs))
        except _DifferentGrid:
            pass
    curves = [
        read_curve(conn, kind, run_id, key, count, x_axis, ema, max_points, offset)
        for run_id, count, offset in runs
    ]
    return aggregate_seed_series(curves, mode, max_points)
