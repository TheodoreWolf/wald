"""Storage and transactional run lifecycle for Wald."""

import heapq
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from wald.spec import build_strategy, parse_experiment_yaml, validate_project_name
from wald.types import (
    DEFAULT_CI_LEVEL,
    DEFAULT_CLUSTER_POLL_SECONDS,
    DEFAULT_DEV_TTL_DAYS,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MAX_CHART_POINTS,
    DEFAULT_RECENT_FINISHED_HOURS,
    MAX_CLUSTER_POLL_SECONDS,
    MAX_EVAL_SAMPLES,
    MIN_CLUSTER_POLL_SECONDS,
    TERMINAL_STATUSES,
    ClusterStatus,
    HypothesisStatus,
    is_system_metric,
)

from .chunks import (
    append_points,
    decode_chunk,
    decode_item_ids,
    decode_scores,
    encode_item_ids,
    encode_scores,
    iter_points,
    read_aggregate_detailed,
    read_curve,
    read_difference_curve,
    read_tail_mean,
)
from .stats import (
    EvalSnapshot,
    compare_arms_to_reference,
    eval_arm_summary,
    summarize_arm_metric,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects, name TEXT NOT NULL,
    status TEXT NOT NULL, sweep_method TEXT, entrypoint TEXT, metric_name TEXT, metric_goal TEXT,
    raw_yaml TEXT, base_kwargs_json TEXT, varying_keys_json TEXT, seeds_json TEXT,
    sweep_spec_json TEXT, provenance_json TEXT, created_at TEXT, updated_at TEXT,
    seed_kwarg TEXT, hypothesis TEXT,
    hypothesis_status TEXT CHECK(hypothesis_status IS NULL OR hypothesis_status IN ('validated','inconclusive','false'))
);
CREATE INDEX IF NOT EXISTS by_project ON experiments(project_id, created_at);
CREATE TABLE IF NOT EXISTS arms (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments,
    arm_index INTEGER, label TEXT, varying_kwargs_json TEXT, resolved_kwargs_json TEXT,
    is_baseline INTEGER, oat_factor TEXT, UNIQUE(experiment_id,arm_index)
);
CREATE TABLE IF NOT EXISTS trials (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments,
    arm_id TEXT NOT NULL REFERENCES arms, trial_index INTEGER, seed INTEGER, status TEXT,
    summary_json TEXT DEFAULT '{}', objective_value REAL, latest_attempt_id TEXT REFERENCES attempts,
    UNIQUE(experiment_id,trial_index)
);
CREATE INDEX IF NOT EXISTS trial_queue ON trials(experiment_id,status,trial_index);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, trial_id TEXT NOT NULL REFERENCES trials,
    experiment_id TEXT NOT NULL REFERENCES experiments, attempt_number INTEGER, status TEXT,
    worker_id TEXT, lease_expires_at TEXT, exit_code INTEGER, stderr_tail TEXT, provenance_json TEXT,
    summary_json TEXT DEFAULT '{}', started_at TEXT, finished_at TEXT, updated_at TEXT,
    UNIQUE(trial_id,attempt_number)
);
CREATE INDEX IF NOT EXISTS attempt_leases ON attempts(status,lease_expires_at);
CREATE INDEX IF NOT EXISTS experiment_attempts ON attempts(experiment_id);
CREATE INDEX IF NOT EXISTS attempts_finished ON attempts(finished_at);
CREATE TABLE IF NOT EXISTS sweep_observations (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments,
    arm_id TEXT NOT NULL REFERENCES arms, params_json TEXT, objective REAL, status TEXT,
    rng_seed INTEGER, created_at TEXT, attempt_id TEXT UNIQUE REFERENCES attempts
);
CREATE TABLE IF NOT EXISTS dev_runs (
    id TEXT PRIMARY KEY, project_id TEXT REFERENCES projects, name TEXT, status TEXT,
    command_json TEXT, config_json TEXT, summary_json TEXT DEFAULT '{}', provenance_json TEXT,
    exit_code INTEGER, stderr_tail TEXT, pinned INTEGER DEFAULT 0, created_at TEXT, started_at TEXT,
    finished_at TEXT, expires_at TEXT, last_activity_at TEXT, stale_lost INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS dev_expiration ON dev_runs(pinned,expires_at);
CREATE INDEX IF NOT EXISTS dev_finished ON dev_runs(finished_at);
CREATE TABLE IF NOT EXISTS clusters (
    name TEXT PRIMARY KEY,
    health_url TEXT,
    poll_interval_seconds INTEGER NOT NULL DEFAULT 120,
    status TEXT NOT NULL DEFAULT 'never_seen',
    last_checked_at TEXT,
    last_seen_at TEXT,
    last_error TEXT,
    latency_ms REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metric_chunks (
    id INTEGER PRIMARY KEY, run_kind TEXT NOT NULL CHECK(run_kind IN ('attempt','dev')),
    run_id TEXT NOT NULL, metric_key TEXT NOT NULL, chunk_seq INTEGER NOT NULL, count INTEGER,
    min_step REAL, max_step REAL, min_wall REAL, max_wall REAL, payload_zstd BLOB NOT NULL,
    UNIQUE(run_kind,run_id,metric_key,chunk_seq)
);
CREATE TABLE IF NOT EXISTS ingest_streams (
    run_kind TEXT NOT NULL, run_id TEXT NOT NULL, stream_id TEXT NOT NULL, ack_offset INTEGER NOT NULL,
    PRIMARY KEY (run_kind, run_id, stream_id)
);
CREATE TABLE IF NOT EXISTS eval_samples (
    id INTEGER PRIMARY KEY,
    run_kind TEXT NOT NULL CHECK(run_kind IN ('attempt','dev')),
    run_id TEXT NOT NULL,
    metric_key TEXT NOT NULL,
    step REAL NOT NULL,
    wall_time REAL NOT NULL,
    n INTEGER NOT NULL,
    mean REAL NOT NULL,
    std REAL,
    is_binary INTEGER NOT NULL DEFAULT 0,
    k INTEGER,
    paired_items INTEGER NOT NULL DEFAULT 0,
    scores_zstd BLOB,
    item_ids_zstd BLOB,
    UNIQUE(run_kind, run_id, metric_key, step)
);
CREATE INDEX IF NOT EXISTS eval_samples_lookup
    ON eval_samples(run_kind, run_id, metric_key, step DESC);
DROP TRIGGER IF EXISTS delete_dev_chunks;
CREATE TRIGGER delete_dev_chunks AFTER DELETE ON dev_runs BEGIN
    DELETE FROM metric_chunks WHERE run_kind='dev' AND run_id=OLD.id;
    DELETE FROM eval_samples WHERE run_kind='dev' AND run_id=OLD.id;
    DELETE FROM ingest_streams WHERE run_kind='dev' AND run_id=OLD.id;
END;
"""

_EXPERIMENT = """SELECT e.*, p.name AS project FROM experiments e
                 JOIN projects p ON e.project_id=p.id"""
_DEV = """SELECT d.*, p.name AS project FROM dev_runs d LEFT JOIN projects p ON d.project_id=p.id"""
_ATTEMPT = """SELECT a.*, t.arm_id, t.seed, t.trial_index, t.latest_attempt_id,
                     t.status AS trial_status, e.metric_name, e.status AS experiment_status,
                     e.sweep_spec_json, p.name AS project, r.varying_kwargs_json
              FROM attempts a JOIN trials t ON a.trial_id=t.id
              JOIN experiments e ON a.experiment_id=e.id JOIN projects p ON e.project_id=p.id
              JOIN arms r ON t.arm_id=r.id"""


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def _id(prefix):
    return f"{prefix}_{uuid4().hex}"


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _time(seconds=0):
    return _iso(datetime.now(UTC) + timedelta(seconds=seconds))


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _max_iso(*values: str | None) -> str | None:
    best_ts: float | None = None
    best_iso: str | None = None
    for value in values:
        ts = _parse_ts(value)
        if ts is not None and (best_ts is None or ts > best_ts):
            best_ts = ts
            best_iso = value
    return best_iso


def _validate_cluster_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Cluster name must be a string.")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Cluster name must be non-empty.")
    if len(cleaned) > 64:
        raise ValueError("Cluster name must be at most 64 characters.")
    if (
        "/" in cleaned
        or "\\" in cleaned
        or cleaned in (".", "..")
        or any(ord(c) < 32 for c in cleaned)
    ):
        raise ValueError(
            f"Invalid cluster name '{cleaned}': must not contain '/', '\\\\', control characters, or be '.'/'..'."
        )
    return cleaned


def _validate_health_url(url: str | None) -> str | None:
    if url is None:
        return None
    if not isinstance(url, str):
        raise ValueError("Health URL must be a string or null.")
    cleaned = url.strip()
    if not cleaned:
        return None
    if any(ord(c) < 32 or c.isspace() for c in cleaned):
        raise ValueError("Health URL must not contain whitespace or control characters.")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Health URL must be a valid http:// or https:// URL.")
    return cleaned


def _validate_poll_interval(seconds: int) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise ValueError("poll_interval_seconds must be an integer.")
    if not MIN_CLUSTER_POLL_SECONDS <= seconds <= MAX_CLUSTER_POLL_SECONDS:
        raise ValueError(
            f"poll_interval_seconds must be between {MIN_CLUSTER_POLL_SECONDS} and {MAX_CLUSTER_POLL_SECONDS}."
        )
    return seconds


def _finite_positive(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val > 0 else None


_SUMMARY_TOTAL_STEP_KEYS = ("progress/total_steps", "total_steps", "max_steps", "num_steps")
_KWARG_TOTAL_STEP_KEYS = (
    "total_steps",
    "max_steps",
    "num_steps",
    "n_steps",
    "train_steps",
    "total_timesteps",
    "num_updates",
    "total_updates",
    "epochs",
    "num_epochs",
    "max_epochs",
    "n_epochs",
    "iterations",
    "max_iters",
    "num_iters",
)


def _schedule_eta(slots: list[float], pending: int, duration: float) -> float:
    if not slots:
        return 0.0
    if pending <= 0 or duration <= 0:
        return max(slots)
    heap = list(slots)
    if pending <= 500:
        heapq.heapify(heap)
        for _ in range(pending):
            earliest = heapq.heappop(heap)
            heapq.heappush(heap, earliest + duration)
        return max(heap)
    # Catch lagging slots up to the current peak, then distribute remainder evenly.
    peak = max(heap)
    remaining = pending
    for i, s in enumerate(heap):
        gap = int((peak - s) // duration)
        add = min(gap, remaining)
        heap[i] = s + add * duration
        remaining -= add
        if remaining == 0:
            break
    if remaining > 0:
        heap.sort()
        full, extra = divmod(remaining, len(heap))
        for i in range(len(heap)):
            heap[i] += (full + (1 if i < extra else 0)) * duration
    return max(heap)


def _latest_scalar_metric(summary: dict, target_metric: str | None) -> tuple[str | None, float | None]:
    if target_metric and target_metric in summary:
        val = summary[target_metric]
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
            return target_metric, float(val)
    for key in sorted(summary):
        if is_system_metric(key):
            continue
        val = summary[key]
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
            return key, float(val)
    return None, None


def _run_cluster_name(provenance: dict, registered_by_lower: dict[str, dict]) -> str:
    raw = (provenance.get("cluster") or provenance.get("host") or "local")
    cleaned = str(raw).strip() if raw is not None else "local"
    cleaned = cleaned or "local"
    matched = registered_by_lower.get(cleaned.lower())
    return matched["name"] if matched else cleaned


def _run_progress(
    conn,
    run_kind: str,
    run_id: str,
    summary: dict,
    params: dict,
    elapsed_seconds: float,
    fallback_duration: float | None,
) -> dict:
    rows = conn.execute(
        """SELECT metric_key, min(min_step) AS min_step, max(max_step) AS max_step,
                  min(min_wall) AS min_wall, max(max_wall) AS max_wall,
                  sum(count) AS total_count, count(*) AS chunk_count
           FROM metric_chunks WHERE run_kind=? AND run_id=? GROUP BY metric_key""",
        (run_kind, run_id),
    ).fetchall()
    last_metric_wall: float | None = None
    user_rows = []
    for row in rows:
        mw = row["max_wall"]
        if mw is not None and (last_metric_wall is None or mw > last_metric_wall):
            last_metric_wall = float(mw)
        if not is_system_metric(row["metric_key"]):
            user_rows.append(row)

    current_step: float | None = None
    steps_per_sec: float | None = None
    if user_rows:
        current_step = max(float(r["max_step"]) for r in user_rows if r["max_step"] is not None)
        primary = max(user_rows, key=lambda r: (r["total_count"] or 0, r["max_step"] or 0.0))
        if primary["chunk_count"] >= 2:
            tail = conn.execute(
                """SELECT min_step, max_step, min_wall, max_wall FROM metric_chunks
                   WHERE run_kind=? AND run_id=? AND metric_key=? ORDER BY chunk_seq DESC LIMIT 1""",
                (run_kind, run_id, primary["metric_key"]),
            ).fetchone()
            if tail and tail["max_step"] > tail["min_step"] and tail["max_wall"] > tail["min_wall"]:
                steps_per_sec = (tail["max_step"] - tail["min_step"]) / (
                    tail["max_wall"] - tail["min_wall"]
                )
        else:
            tail = conn.execute(
                """SELECT payload_zstd FROM metric_chunks
                   WHERE run_kind=? AND run_id=? AND metric_key=? ORDER BY chunk_seq DESC LIMIT 1""",
                (run_kind, run_id, primary["metric_key"]),
            ).fetchone()
            if tail:
                by_step: dict[float, float] = {}
                for step, wall, _ in decode_chunk(tail["payload_zstd"]):
                    by_step[step] = wall
                ordered = sorted(by_step.items())
                if len(ordered) >= 3:
                    # Skip step 0 so first-step XLA/JIT compile spikes do not skew ETA.
                    s0, w0 = ordered[1]
                    s1, w1 = ordered[-1]
                    if s1 > s0 and w1 > w0:
                        steps_per_sec = (s1 - s0) / (w1 - w0)
                elif len(ordered) == 2:
                    s0, w0 = ordered[0]
                    s1, w1 = ordered[1]
                    if s1 > s0 and w1 > w0:
                        steps_per_sec = (s1 - s0) / (w1 - w0)
    if steps_per_sec is None:
        steps_per_sec = _finite_positive(summary.get("prof/steps_per_sec"))

    total_steps: float | None = None
    progress_fraction: float | None = None
    eta_seconds: float | None = None
    eta_overtime_seconds: float | None = None
    eta_source: str | None = None

    # Priority 1: explicit progress fraction in summary (0 < frac <= 1).
    for key in ("progress/fraction", "progress"):
        frac = _finite_positive(summary.get(key))
        if frac is not None and frac <= 1.0:
            progress_fraction = frac
            if frac >= 1.0:
                eta_seconds = 0.0
                eta_source = "progress"
            elif elapsed_seconds > 0:
                eta_seconds = elapsed_seconds * (1.0 - frac) / frac
                eta_source = "progress"
            break

    # Priority 2: total steps from summary or resolved kwargs.
    if eta_seconds is None:
        candidates: list[float] = []
        for key in _SUMMARY_TOTAL_STEP_KEYS:
            val = _finite_positive(summary.get(key))
            if val is not None:
                candidates.append(val)
        for key in _KWARG_TOTAL_STEP_KEYS:
            val = _finite_positive(params.get(key))
            if val is not None:
                candidates.append(val)
        for candidate in candidates:
            if current_step is not None and current_step > candidate:
                continue
            total_steps = candidate
            break
        if total_steps is not None and current_step is not None and current_step >= 0:
            progress_fraction = min(1.0, max(0.0, current_step / total_steps))
            remaining = max(0.0, total_steps - current_step)
            if remaining == 0:
                eta_seconds = 0.0
                eta_source = "steps"
            elif steps_per_sec is not None and steps_per_sec > 0:
                eta_seconds = remaining / steps_per_sec
                eta_source = "steps"

    # Priority 3: historical completed trial duration fallback.
    if eta_seconds is None and fallback_duration is not None and fallback_duration > 0:
        eta_source = "trial_avg"
        if elapsed_seconds <= fallback_duration:
            eta_seconds = fallback_duration - elapsed_seconds
        else:
            eta_seconds = 0.0
            eta_overtime_seconds = elapsed_seconds - fallback_duration
        if progress_fraction is None:
            progress_fraction = min(0.99, max(0.0, elapsed_seconds / fallback_duration))

    return dict(
        last_metric_wall=last_metric_wall,
        current_step=current_step,
        total_steps=total_steps,
        progress_fraction=round(progress_fraction, 4) if progress_fraction is not None else None,
        steps_per_sec=round(steps_per_sec, 4) if steps_per_sec is not None else None,
        eta_seconds=round(eta_seconds, 1) if eta_seconds is not None else None,
        eta_overtime_seconds=(
            round(eta_overtime_seconds, 1) if eta_overtime_seconds is not None else None
        ),
        eta_source=eta_source,
    )


def _json(value):
    try:
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError("Expected JSON-compatible values") from exc


def _one(conn, query, params):
    row = conn.execute(query, params).fetchone()
    if row is None:
        raise NotFound("Unknown record")
    return row


def _record(row):
    result = {}
    for key, value in dict(row).items():
        if key.endswith("_json"):
            result[key[:-5]] = json.loads(value)
        elif key in ("pinned", "is_baseline"):
            result[key] = bool(value)
        else:
            result[key] = value
    return result


def _project_id(conn, name):
    if name is None:
        return None
    name = validate_project_name(name)
    conn.execute("INSERT OR IGNORE INTO projects VALUES (?,?,?)", (_id("prj"), name, _time()))
    return _one(conn, "SELECT id FROM projects WHERE name=?", (name,))[0]


def _metric(exp):
    if exp["metric_name"] is not None:
        return {"name": exp["metric_name"], "goal": exp["metric_goal"]}


def _progress(conn, exp):
    rows = conn.execute(
        """SELECT status, count(*), min(objective_value), max(objective_value)
                           FROM trials WHERE experiment_id=? GROUP BY status""",
        (exp["id"],),
    )
    counts = dict.fromkeys(("pending", "running", "completed", "failed"), 0)
    best = None
    for status, n, low, high in rows:
        counts[status] = n
        if status == "completed":
            best = low if exp["metric_goal"] == "minimize" else high
    return {"progress": counts, "trial_count": sum(counts.values()), "best_metric": best}


def _experiment_summary(conn, row):
    exp = _record(row)
    exp.update(_progress(conn, row), metric=_metric(exp))
    return exp


def _scope(row):
    if "experiment_id" in row.keys():
        return dict(
            project=row["project"], experiment_id=row["experiment_id"], attempt_id=row["id"]
        )
    return dict(project=row["project"], dev_run_id=row["id"])


def _status_events(events, scope, status):
    events.append(("run_status", dict(scope, status=status)))
    events.append(("dev_updated" if "dev_run_id" in scope else "experiment_updated", scope))


def _can_resume(row):
    return row["latest_attempt_id"] == row["id"] and (
        row["status"] == "running"
        or (row["status"] == "preempted" and row["trial_status"] == "pending")
    )


def _update_experiment_status(conn, eid, now):
    counts = dict(
        conn.execute(
            "SELECT status,count(*) FROM trials WHERE experiment_id=? GROUP BY status", (eid,)
        )
    )
    exp_status = "running"
    if not counts.get("running") and not counts.get("pending"):
        exp_status = "failed" if counts.get("failed") else "completed"
    conn.execute("UPDATE experiments SET status=?,updated_at=? WHERE id=?", (exp_status, now, eid))
    return exp_status


def _unacked_events(conn, kind, run_id, stream_id, events):
    # The cursor and all of the accepted events commit or roll back together.
    identity = kind, run_id, stream_id
    row = conn.execute(
        "SELECT ack_offset FROM ingest_streams WHERE run_kind=? AND run_id=? AND stream_id=?",
        identity,
    ).fetchone()
    ack = row[0] if row else -1
    latest = ack
    accepted = []
    for event in events:
        offset = event.get("wal_offset")
        if offset is not None:
            if offset <= ack:
                continue
            latest = max(latest, offset)
        accepted.append(event)
    if latest > ack:
        conn.execute(
            """INSERT INTO ingest_streams VALUES (?,?,?,?)
               ON CONFLICT(run_kind, run_id, stream_id) DO UPDATE SET ack_offset=excluded.ack_offset""",
            (*identity, latest),
        )
    return accepted


def _parse_events(events):
    points = defaultdict(list)
    eval_records = []
    summary = {}
    provenance = {}
    terminal = None
    for event in events:
        match event["type"]:
            case "metrics":
                step, wall = event["step"], event["wall_time"]
                for key, value in event["values"].items():
                    if not all(
                        isinstance(v, (int, float)) and math.isfinite(v)
                        for v in (step, wall, value)
                    ):
                        raise ValueError("Metrics must be finite numbers")
                    points[key].append((step, wall, value))
                    summary[key] = value
            case "eval_samples":
                key = event.get("key")
                step, wall = event.get("step"), event.get("wall_time")
                n = event.get("n")
                mean = event.get("mean")
                std = event.get("std")
                is_binary = bool(event.get("is_binary", False))
                k = event.get("k")
                paired_items = bool(event.get("paired_items", False))
                scores = event.get("scores")
                item_ids = event.get("item_ids")
                if not isinstance(key, str) or not key:
                    raise ValueError("Eval sample key must be a non-empty string")
                if not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in (step, wall, mean)
                ):
                    raise ValueError("Eval sample step, wall_time, and mean must be finite numbers")
                if (
                    not isinstance(n, int)
                    or isinstance(n, bool)
                    or n < 1
                    or n > MAX_EVAL_SAMPLES
                ):
                    raise ValueError(f"Eval sample n must be an integer in [1, {MAX_EVAL_SAMPLES}]")
                if std is not None and (
                    not isinstance(std, (int, float))
                    or isinstance(std, bool)
                    or not math.isfinite(std)
                    or std < 0
                ):
                    raise ValueError("Eval sample std must be finite and non-negative")
                if k is not None and (
                    not isinstance(k, int) or isinstance(k, bool) or not (0 <= k <= n)
                ):
                    raise ValueError("Eval sample k must be an integer in [0, n]")
                if scores is not None:
                    if not isinstance(scores, list) or len(scores) != n:
                        raise ValueError("Eval scores length must equal n")
                    if not all(
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(v)
                        for v in scores
                    ):
                        raise ValueError("Eval scores must be finite numbers")
                if item_ids is not None:
                    if not isinstance(item_ids, list) or len(item_ids) != n:
                        raise ValueError("Eval item_ids length must equal n")
                    if not all(isinstance(v, str) for v in item_ids) or len(set(item_ids)) != n:
                        raise ValueError("Eval item_ids must be unique strings")
                    paired_items = True
                eval_records.append(
                    dict(
                        key=key,
                        step=float(step),
                        wall_time=float(wall),
                        n=n,
                        mean=float(mean),
                        std=float(std) if std is not None else None,
                        is_binary=is_binary,
                        k=k,
                        paired_items=paired_items,
                        scores=scores,
                        item_ids=item_ids,
                    )
                )
                summary.setdefault(key, float(mean))
            case "summary":
                summary.update(event["values"])
            case "provenance":
                provenance.update(event["data"])
            case "status":
                if event["status"] in TERMINAL_STATUSES:
                    terminal = event
                elif event["status"] != "running":
                    raise ValueError("Invalid status")
            case _:
                raise ValueError("Unknown event type")
    return points, eval_records, summary, provenance, terminal


_DEV_STALE_MESSAGE = "Marked lost: no telemetry received before stale timeout"
_UNSET = object()


class Database:
    """One connection per transaction so long WAL readers do not block ingestion."""

    def __init__(
        self,
        path: str | Path,
        broker=None,
        *,
        dev_stale_seconds: float = 300.0,
        max_preempted_attempts: int = 5,
        extend_leases_on_startup: bool = True,
    ):
        self.dev_stale_seconds = dev_stale_seconds
        self.max_preempted_attempts = max_preempted_attempts
        self.path = str(path)
        self.broker = broker
        self._lock = Lock()
        self._memory = None
        if self.path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        conn.execute("PRAGMA journal_mode=WAL")
        # Upgrade the deletion trigger and legacy dev tables atomically.
        with conn:
            conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(dev_runs)")}
            if "last_activity_at" not in columns:
                conn.execute("ALTER TABLE dev_runs ADD COLUMN last_activity_at TEXT")
            if "stale_lost" not in columns:
                conn.execute("ALTER TABLE dev_runs ADD COLUMN stale_lost INTEGER DEFAULT 0")
            exp_columns = {row["name"] for row in conn.execute("PRAGMA table_info(experiments)")}
            if "hypothesis" not in exp_columns:
                conn.execute("ALTER TABLE experiments ADD COLUMN hypothesis TEXT")
            if "hypothesis_status" not in exp_columns:
                conn.execute(
                    "ALTER TABLE experiments ADD COLUMN hypothesis_status TEXT "
                    "CHECK(hypothesis_status IS NULL OR hypothesis_status IN ('validated','inconclusive','false'))"
                )
            if extend_leases_on_startup:
                # Give healthy workers one full lease window to heartbeat after a server restart.
                grace = _time(DEFAULT_LEASE_SECONDS)
                conn.execute(
                    "UPDATE attempts SET lease_expires_at=? WHERE status='running' AND lease_expires_at<?",
                    (grace, grace),
                )
        if self.path == ":memory:":
            self._memory = conn
        else:
            conn.close()

    def _connect(self):
        conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            PRAGMA synchronous=NORMAL;
            PRAGMA foreign_keys=ON;
            PRAGMA busy_timeout=10000;
        """)
        return conn

    def close(self):
        if self._memory:
            self._memory.close()

    @contextmanager
    def transaction(self, *, write=False):
        with self._lock if self._memory else nullcontext():
            conn = self._memory or self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                if not self._memory:
                    conn.close()

    @contextmanager
    def _write(self):
        events = []
        with self.transaction(write=True) as conn:
            yield conn, events
        if self.broker:
            for event, data in events:
                self.broker.publish(event, data)

    def create_experiment(self, raw_yaml, provenance=None):
        spec = parse_experiment_yaml(raw_yaml)
        strategy = build_strategy(spec)
        varying = strategy.varying_keys()
        arms = strategy.ask()
        eid = _id("exp")
        now = _time()
        with self._write() as (conn, events):
            pid = _project_id(conn, spec.project)
            conn.execute(
                """INSERT INTO experiments
                   (id,project_id,name,status,sweep_method,entrypoint,metric_name,metric_goal,
                    raw_yaml,base_kwargs_json,varying_keys_json,seeds_json,sweep_spec_json,
                    provenance_json,created_at,updated_at,seed_kwarg,hypothesis,hypothesis_status)
                   VALUES (?,?,?,'pending',?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)""",
                (
                    eid,
                    pid,
                    spec.experiment,
                    spec.sweep.method,
                    spec.entrypoint,
                    spec.metric.name if spec.metric else None,
                    spec.metric.goal if spec.metric else None,
                    raw_yaml,
                    _json(spec.kwargs),
                    _json(varying),
                    _json(spec.seeds),
                    _json(spec.sweep.to_dict()),
                    _json(provenance or {}),
                    now,
                    now,
                    spec.seed_kwarg,
                    spec.hypothesis,
                ),
            )
            for arm in arms:
                aid = _id("arm")
                conn.execute(
                    "INSERT INTO arms VALUES (?,?,?,?,?,?,?,?)",
                    (
                        aid,
                        eid,
                        arm.index,
                        arm.label,
                        _json(arm.varying_kwargs),
                        _json(arm.resolved_kwargs),
                        arm.is_baseline,
                        arm.oat_factor,
                    ),
                )
                conn.executemany(
                    """INSERT INTO trials
                    (id,experiment_id,arm_id,trial_index,seed,status) VALUES (?,?,?,?,?,'pending')""",
                    (
                        (_id("trial"), eid, aid, arm.index * len(spec.seeds) + i, seed)
                        for i, seed in enumerate(spec.seeds)
                    ),
                )
            events.append(("experiment_updated", dict(experiment_id=eid, project=spec.project)))
        return dict(
            experiment_id=eid,
            project=spec.project,
            name=spec.experiment,
            hypothesis=spec.hypothesis,
            sweep_method=spec.sweep.method,
            arm_count=len(arms),
            trial_count=len(arms) * len(spec.seeds),
            varying_keys=varying,
        )

    def update_experiment(self, experiment_id, *, hypothesis=_UNSET, hypothesis_status=_UNSET):
        if hypothesis is not _UNSET:
            if hypothesis is None:
                hypothesis = None
            elif isinstance(hypothesis, str):
                hypothesis = hypothesis.strip() or None
            else:
                raise ValueError("Hypothesis must be a string or null")
        if hypothesis_status is not _UNSET and hypothesis_status is not None:
            try:
                hypothesis_status = HypothesisStatus(hypothesis_status).value
            except ValueError as exc:
                valid = ", ".join(s.value for s in HypothesisStatus)
                raise ValueError(
                    f"Invalid hypothesis_status '{hypothesis_status}'. Expected one of: {valid}, or null."
                ) from exc
        with self._write() as (conn, events):
            row = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            updates = []
            params = []
            if hypothesis is not _UNSET:
                updates.append("hypothesis=?")
                params.append(hypothesis)
            if hypothesis_status is not _UNSET:
                updates.append("hypothesis_status=?")
                params.append(hypothesis_status)
            if updates:
                updates.append("updated_at=?")
                params.append(_time())
                params.append(experiment_id)
                conn.execute(f"UPDATE experiments SET {', '.join(updates)} WHERE id=?", params)
                events.append(
                    ("experiment_updated", dict(experiment_id=experiment_id, project=row["project"]))
                )
            return _experiment_summary(conn, _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,)))

    def _preempted_trial_status(self, conn, trial_id):
        count = conn.execute(
            "SELECT count(*) FROM attempts WHERE trial_id=? AND status='preempted'", (trial_id,)
        ).fetchone()[0]
        return "failed" if count >= self.max_preempted_attempts else "pending"

    def _expire(self, conn, events, now):
        expired = conn.execute(
            _ATTEMPT + " WHERE a.status='running' AND a.lease_expires_at<?", (now,)
        ).fetchall()
        for row in expired:
            conn.execute(
                """UPDATE attempts SET status='preempted', finished_at=?, updated_at=?
                            WHERE id=?""",
                (now, now, row["id"]),
            )
            trial_status = self._preempted_trial_status(conn, row["trial_id"])
            conn.execute(
                """UPDATE trials SET status=?,summary_json='{}'
                   WHERE id=? AND latest_attempt_id=? AND status='running'""",
                (trial_status, row["trial_id"], row["id"]),
            )
            _status_events(events, _scope(row), "preempted")
        for eid in {row["experiment_id"] for row in expired}:
            _update_experiment_status(conn, eid, now)

    def lease(
        self,
        experiment_id,
        worker_id,
        trial_index=None,
        lease_seconds=DEFAULT_LEASE_SECONDS,
        provenance=None,
    ):
        with self._write() as (conn, events):
            now = _time()
            self._expire(conn, events, now)
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            requested_status = None
            if trial_index is not None:
                requested = conn.execute(
                    "SELECT status FROM trials WHERE experiment_id=? AND trial_index=?",
                    (experiment_id, trial_index),
                ).fetchone()
                if requested is None:
                    raise NotFound(
                        f"Unknown trial_index {trial_index} for experiment {experiment_id}"
                    )
                requested_status = requested["status"]
            trial = conn.execute(
                """SELECT t.*,r.resolved_kwargs_json FROM trials t
                JOIN arms r ON r.id=t.arm_id WHERE t.experiment_id=? AND t.status='pending'
                AND (? IS NULL OR t.trial_index=?) ORDER BY t.trial_index LIMIT 1""",
                (experiment_id, trial_index, trial_index),
            ).fetchone()
            if trial is None:
                progress = _progress(conn, exp)["progress"]
                reply = dict(
                    leased=False,
                    experiment_done=not (progress["pending"] or progress["running"]),
                    pending_count=progress["pending"],
                    running_count=progress["running"],
                )
                if requested_status is not None:
                    reply["trial_status"] = requested_status
                return reply
            tid = trial["id"]
            number = conn.execute(
                "SELECT coalesce(max(attempt_number),0)+1 FROM attempts WHERE trial_id=?", (tid,)
            ).fetchone()[0]
            attempt = _id("att")
            expires = _time(lease_seconds)
            conn.execute(
                """INSERT INTO attempts
                (id,trial_id,experiment_id,attempt_number,status,worker_id,lease_expires_at,
                provenance_json,started_at,updated_at) VALUES (?,?,?,?,'running',?,?,?,?,?)""",
                (
                    attempt,
                    tid,
                    experiment_id,
                    number,
                    worker_id,
                    expires,
                    _json(provenance or {}),
                    now,
                    now,
                ),
            )
            conn.execute(
                """UPDATE trials SET status='running',latest_attempt_id=?,summary_json='{}',
                            objective_value=NULL WHERE id=?""",
                (attempt, tid),
            )
            conn.execute(
                "UPDATE experiments SET status='running',updated_at=? WHERE id=?",
                (now, experiment_id),
            )
            kwargs = json.loads(trial["resolved_kwargs_json"])
            if exp["seed_kwarg"] is not None:
                kwargs[exp["seed_kwarg"]] = trial["seed"]
            scope = dict(experiment_id=experiment_id, project=exp["project"], attempt_id=attempt)
            _status_events(events, scope, "running")
            return dict(
                leased=True,
                **scope,
                arm_id=trial["arm_id"],
                trial_id=tid,
                trial_index=trial["trial_index"],
                attempt_number=number,
                entrypoint=exp["entrypoint"],
                kwargs=kwargs,
                seed=trial["seed"],
                metric=_metric(exp),
                lease_expires_at=expires,
            )

    def heartbeat(self, attempt_id, worker_id, lease_seconds=DEFAULT_LEASE_SECONDS):
        with self._write() as (conn, events):
            now = _time()
            row = conn.execute(_ATTEMPT + " WHERE a.id=?", (attempt_id,)).fetchone()
            if row is None or row["worker_id"] != worker_id or not _can_resume(row):
                raise Conflict("Lease is no longer owned by this worker")
            expires = _time(lease_seconds)
            conn.execute(
                """UPDATE attempts SET status='running', finished_at=NULL,
                   lease_expires_at=?, updated_at=? WHERE id=?""",
                (expires, now, attempt_id),
            )
            if row["status"] == "preempted" or row["trial_status"] != "running":
                conn.execute(
                    "UPDATE trials SET status='running',summary_json=? WHERE id=?",
                    (row["summary_json"], row["trial_id"]),
                )
                _status_events(events, _scope(row), "running")
            if row["experiment_status"] != "running":
                conn.execute(
                    "UPDATE experiments SET status='running',updated_at=? WHERE id=?",
                    (now, row["experiment_id"]),
                )
        return dict(ok=True, lease_expires_at=expires)

    def _finish(
        self,
        conn,
        events,
        row,
        status,
        exit_code=None,
        stderr_tail=None,
        objective_value=None,
        finished_at=None,
    ):
        if status not in TERMINAL_STATUSES:
            raise ValueError("Expected a terminal status")
        if row["latest_attempt_id"] != row["id"] or (
            row["status"] != status and not _can_resume(row)
        ):
            raise Conflict("Attempt is superseded or already finished with another status")
        now = _time()
        if row["status"] == status:
            finished_at = row["finished_at"] or finished_at
        conn.execute(
            """UPDATE attempts SET status=?, exit_code=coalesce(?,exit_code),
            stderr_tail=coalesce(?,stderr_tail), finished_at=?, updated_at=?
            WHERE id=?""",
            (status, exit_code, stderr_tail, finished_at or now, now, row["id"]),
        )
        trial_status = "completed" if status == "completed" else "failed"
        if status == "preempted":
            trial_status = self._preempted_trial_status(conn, row["trial_id"])
        if status == "completed" and row["status"] != status and objective_value is None:
            objective_value = json.loads(row["summary_json"]).get(row["metric_name"])
            if not isinstance(objective_value, (int, float)):
                objective_value = None
        if status != "completed":
            objective_value = None
        eid = row["experiment_id"]
        conn.execute(
            """UPDATE trials SET status=?,summary_json=?,
                     objective_value=coalesce(?,objective_value) WHERE id=?""",
            (
                trial_status,
                row["summary_json"] if trial_status != "pending" else "{}",
                objective_value,
                row["trial_id"],
            ),
        )
        # Agent completion can follow a terminal WAL event. Keep one observation.
        conn.execute(
            """INSERT INTO sweep_observations
            (id,experiment_id,arm_id,params_json,objective,status,rng_seed,created_at,attempt_id)
            VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(attempt_id) DO UPDATE SET
            status=excluded.status, objective=coalesce(excluded.objective,objective)""",
            (
                _id("obs"),
                eid,
                row["arm_id"],
                row["varying_kwargs_json"],
                objective_value,
                status,
                json.loads(row["sweep_spec_json"])["rng_seed"],
                now,
                row["id"],
            ),
        )
        exp_status = _update_experiment_status(conn, eid, now)
        _status_events(events, _scope(row), status)
        return dict(ok=True, trial_status=trial_status, experiment_status=exp_status)

    def complete(self, attempt_id, status, exit_code=None, stderr_tail=None, objective_value=None):
        with self._write() as (conn, events):
            row = _one(conn, _ATTEMPT + " WHERE a.id=?", (attempt_id,))
            return self._finish(conn, events, row, status, exit_code, stderr_tail, objective_value)

    def ingest_batch(self, run_kind, run_id, events, stream_id=None):
        if run_kind not in ("attempt", "dev"):
            raise ValueError("Unknown run kind")
        dev = run_kind == "dev"
        with self._write() as (conn, notifications):
            query = _DEV + " WHERE d.id=?" if dev else _ATTEMPT + " WHERE a.id=?"
            row = _one(conn, query, (run_id,))
            if dev:
                conn.execute("UPDATE dev_runs SET last_activity_at=? WHERE id=?", (_time(), run_id))
            total = len(events)
            if stream_id is not None:
                events = _unacked_events(conn, run_kind, run_id, stream_id, events)
            result = dict(accepted=len(events), skipped=total - len(events), run_id=run_id)
            if not events:
                return result
            points, eval_records, summary, provenance, terminal = _parse_events(events)
            scope = _scope(row)
            for key, values in points.items():
                append_points(conn, run_kind, run_id, key, values)
            for rec in eval_records:
                conn.execute(
                    """INSERT INTO eval_samples
                       (run_kind, run_id, metric_key, step, wall_time, n, mean, std,
                        is_binary, k, paired_items, scores_zstd, item_ids_zstd)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(run_kind, run_id, metric_key, step) DO UPDATE SET
                         wall_time=excluded.wall_time, n=excluded.n, mean=excluded.mean,
                         std=excluded.std, is_binary=excluded.is_binary, k=excluded.k,
                         paired_items=excluded.paired_items,
                         scores_zstd=excluded.scores_zstd, item_ids_zstd=excluded.item_ids_zstd""",
                    (
                        run_kind,
                        run_id,
                        rec["key"],
                        rec["step"],
                        rec["wall_time"],
                        rec["n"],
                        rec["mean"],
                        rec["std"],
                        int(rec["is_binary"]),
                        rec["k"],
                        int(rec["paired_items"]),
                        encode_scores(rec["scores"]) if rec["scores"] is not None else None,
                        encode_item_ids(rec["item_ids"]) if rec["item_ids"] is not None else None,
                    ),
                )
            notified_keys = list(dict.fromkeys([*points, *(r["key"] for r in eval_records)]))
            if notified_keys:
                notifications.append(
                    ("metrics", dict(scope, run_kind=run_kind, run_id=run_id, keys=notified_keys))
                )
            merged = _json(json.loads(row["summary_json"]) | summary)
            meta = _json(json.loads(row["provenance_json"]) | provenance)
            now = _time()
            finished = now
            if terminal and terminal.get("wall_time") is not None:
                finished = (
                    datetime.fromtimestamp(terminal["wall_time"], UTC)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
            if dev:
                conn.execute(
                    "UPDATE dev_runs SET summary_json=?,provenance_json=? WHERE id=?",
                    (merged, meta, run_id),
                )
                if terminal:
                    conn.execute(
                        """UPDATE dev_runs SET status=?,exit_code=?,stderr_tail=?,finished_at=?,
                           stale_lost=0 WHERE id=?""",
                        (
                            terminal["status"],
                            terminal.get("exit_code"),
                            terminal.get("stderr_tail"),
                            finished,
                            run_id,
                        ),
                    )
                    _status_events(notifications, scope, terminal["status"])
                elif row["status"] == "failed" and row["stale_lost"]:
                    conn.execute(
                        """UPDATE dev_runs SET status='running',stale_lost=0,finished_at=NULL,
                           stderr_tail=CASE WHEN stderr_tail=? THEN NULL ELSE stderr_tail END
                           WHERE id=?""",
                        (_DEV_STALE_MESSAGE, run_id),
                    )
                    _status_events(notifications, scope, "running")
                else:
                    notifications.append(("dev_updated", scope))
            else:
                conn.execute(
                    "UPDATE attempts SET summary_json=?,provenance_json=?,updated_at=? WHERE id=?",
                    (merged, meta, now, run_id),
                )
                # A delayed WAL may populate the history of a superseded attempt only.
                if row["latest_attempt_id"] == run_id:
                    if terminal and _can_resume(row):
                        self._finish(
                            conn,
                            notifications,
                            _one(conn, query, (run_id,)),
                            terminal["status"],
                            terminal.get("exit_code"),
                            terminal.get("stderr_tail"),
                            finished_at=finished,
                        )
                    elif row["status"] != "preempted":
                        conn.execute(
                            "UPDATE trials SET summary_json=? WHERE id=?", (merged, row["trial_id"])
                        )
                        if row["status"] == "completed":
                            objective = summary.get(row["metric_name"])
                            if isinstance(objective, (float, int)):
                                conn.execute(
                                    """UPDATE trials SET objective_value=?
                                    WHERE id=? AND objective_value IS NULL""",
                                    (objective, row["trial_id"]),
                                )
                                conn.execute(
                                    """UPDATE sweep_observations SET objective=?
                                    WHERE attempt_id=? AND objective IS NULL""",
                                    (objective, run_id),
                                )
                        notifications.append(("experiment_updated", scope))
        return result

    @staticmethod
    def _remove_dev(conn, events, where, params):
        rows = conn.execute(
            """SELECT d.id,p.name AS project FROM dev_runs d
                            LEFT JOIN projects p ON d.project_id=p.id WHERE """
            + where,
            params,
        ).fetchall()
        conn.executemany("DELETE FROM dev_runs WHERE id=?", ((row["id"],) for row in rows))
        events.extend(("dev_updated", dict(_scope(row), deleted=True)) for row in rows)
        return len(rows)

    def clear_dev_runs(self, project=None, include_pinned=False, expired_only=False):
        with self._write() as (conn, events):
            return self._remove_dev(
                conn,
                events,
                "(? IS NULL OR p.name=?) AND (? OR d.pinned=0) AND (? OR d.expires_at<=?)",
                (project, project, include_pinned, not expired_only, _time()),
            )

    def prune_expired_dev_runs(self):
        return self.clear_dev_runs(expired_only=True)

    def start_dev_run(
        self,
        project=None,
        name=None,
        command=None,
        config=None,
        ttl_days=DEFAULT_DEV_TTL_DAYS,
        provenance=None,
    ):
        if project is not None:
            project = project.strip()
        self.prune_expired_dev_runs()
        run_id = _id("dev")
        now, expires = _time(), _time(ttl_days * 86400)
        with self._write() as (conn, events):
            conn.execute(
                """INSERT INTO dev_runs
                (id,project_id,name,status,command_json,config_json,provenance_json,created_at,started_at,last_activity_at,expires_at)
                VALUES (?,?,?,'running',?,?,?,?,?,?,?)""",
                (
                    run_id,
                    _project_id(conn, project),
                    name or run_id,
                    _json(command or []),
                    _json(config or {}),
                    _json(provenance or {}),
                    now,
                    now,
                    now,
                    expires,
                ),
            )
            _status_events(events, dict(project=project, dev_run_id=run_id), "running")
        return dict(dev_run_id=run_id, project=project, expires_at=expires)

    def list_dev_runs(self, project=None, status=None, include_expired=False):
        self._refresh(include_expired=include_expired)
        with self.transaction() as conn:
            return [
                _record(r)
                for r in conn.execute(
                    _DEV
                    + """ WHERE (? IS NULL OR p.name=?)
                AND (? IS NULL OR d.status=?) ORDER BY d.created_at DESC""",
                    (project, project, status, status),
                )
            ]

    def dev_run(self, dev_run_id):
        self._refresh()
        with self.transaction() as conn:
            dev = _record(_one(conn, _DEV + " WHERE d.id=?", (dev_run_id,)))
            dev["metric_keys"] = _keys(conn, "dev", dev_run_id)
            eval_rows = _latest_eval_samples(conn, "dev", [dev_run_id])
            dev["eval_stats"] = {
                key: eval_arm_summary([snap])
                for (_rid, key), snap in sorted(eval_rows.items())
            }
            return dev

    def update_dev_run(self, dev_run_id, pinned=None, name=None):
        with self._write() as (conn, events):
            row = _one(conn, _DEV + " WHERE d.id=?", (dev_run_id,))
            conn.execute(
                "UPDATE dev_runs SET pinned=coalesce(?,pinned), name=coalesce(?,name) WHERE id=?",
                (pinned, name, dev_run_id),
            )
            events.append(("dev_updated", _scope(row)))
            return _record(_one(conn, _DEV + " WHERE d.id=?", (dev_run_id,)))

    def delete_dev_run(self, dev_run_id):
        with self._write() as (conn, events):
            if not self._remove_dev(conn, events, "d.id=?", (dev_run_id,)):
                raise NotFound("Unknown dev run")
        return {"deleted": 1}

    def _refresh(self, *, include_expired=False):
        with self._write() as (conn, events):
            now = _time()
            self._expire(conn, events, now)
            if not include_expired:
                self._remove_dev(conn, events, "d.pinned=0 AND d.expires_at<=?", (now,))
            stale = conn.execute(
                """SELECT d.id,p.name AS project FROM dev_runs d LEFT JOIN projects p ON d.project_id=p.id
                   WHERE d.status='running' AND coalesce(d.last_activity_at,d.started_at)<?""",
                (_time(-self.dev_stale_seconds),),
            ).fetchall()
            for row in stale:
                conn.execute(
                    """UPDATE dev_runs SET status='failed',stale_lost=1,finished_at=?,
                       stderr_tail=coalesce(stderr_tail,?)
                       WHERE id=?""",
                    (now, _DEV_STALE_MESSAGE, row["id"]),
                )
                _status_events(events, _scope(row), "failed")

    def projects(self, project_name=None):
        self._refresh()
        with self.transaction() as conn:
            projects = [
                _record(r)
                for r in conn.execute(
                    """SELECT p.*,
                (SELECT count(*) FROM experiments WHERE project_id=p.id) AS experiment_count,
                (SELECT count(*) FROM attempts a JOIN experiments e ON a.experiment_id=e.id
                 WHERE e.project_id=p.id AND a.status='running') AS active_attempts,
                (SELECT count(*) FROM dev_runs WHERE project_id=p.id) AS dev_run_count,
                (SELECT count(*) FROM dev_runs WHERE project_id=p.id AND status='running') AS active_dev_runs
                FROM projects p WHERE (? IS NULL OR name=?) ORDER BY name""",
                    (project_name, project_name),
                )
            ]
            if project_name is None:
                return {"projects": projects}
            if not projects:
                raise NotFound("Unknown project")
            project = projects[0]
            project["experiments"] = [
                _experiment_summary(conn, r)
                for r in conn.execute(
                    _EXPERIMENT + " WHERE p.id=? ORDER BY e.created_at DESC", (project["id"],)
                )
            ]
            return project

    def active(self):
        self._refresh()
        with self.transaction() as conn:
            attempts = conn.execute("""SELECT a.*, t.seed,t.arm_id,t.trial_index,p.name AS project,
                e.name AS experiment_name FROM attempts a JOIN trials t ON t.id=a.trial_id
                JOIN experiments e ON e.id=a.experiment_id JOIN projects p ON p.id=e.project_id
                WHERE a.status='running' ORDER BY a.started_at DESC""")
            return dict(
                attempts=[_record(r) for r in attempts],
                dev_runs=[_record(r) for r in conn.execute(_DEV + " WHERE d.status='running'")],
            )

    def list_clusters(self):
        with self.transaction() as conn:
            return [
                _record(r)
                for r in conn.execute("SELECT * FROM clusters ORDER BY lower(name), name")
            ]

    def get_cluster(self, name: str):
        cleaned = _validate_cluster_name(name)
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM clusters WHERE lower(name)=lower(?)", (cleaned,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Unknown cluster '{cleaned}'")
            return _record(row)

    def register_cluster(
        self,
        name: str,
        *,
        health_url: str | None = None,
        poll_interval_seconds: int = DEFAULT_CLUSTER_POLL_SECONDS,
    ):
        cleaned = _validate_cluster_name(name)
        url = _validate_health_url(health_url)
        interval = _validate_poll_interval(poll_interval_seconds)
        now = _time()
        with self._write() as (conn, events):
            existing = conn.execute(
                "SELECT name FROM clusters WHERE lower(name)=lower(?)", (cleaned,)
            ).fetchone()
            if existing is not None:
                raise Conflict(f"Cluster '{existing['name']}' is already registered")
            conn.execute(
                """INSERT INTO clusters
                   (name, health_url, poll_interval_seconds, status, created_at)
                   VALUES (?,?,?,'never_seen',?)""",
                (cleaned, url, interval, now),
            )
            events.append(("clusters_updated", {"clusters": [cleaned]}))
            return _record(_one(conn, "SELECT * FROM clusters WHERE name=?", (cleaned,)))

    def update_cluster(
        self,
        name: str,
        *,
        health_url=_UNSET,
        poll_interval_seconds=_UNSET,
    ):
        cleaned = _validate_cluster_name(name)
        url = _validate_health_url(health_url) if health_url is not _UNSET else _UNSET
        interval = (
            _validate_poll_interval(poll_interval_seconds)
            if poll_interval_seconds is not _UNSET
            else _UNSET
        )
        with self._write() as (conn, events):
            row = conn.execute(
                "SELECT * FROM clusters WHERE lower(name)=lower(?)", (cleaned,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Unknown cluster '{cleaned}'")
            updates = []
            params = []
            if url is not _UNSET:
                updates.append("health_url=?")
                params.append(url)
                if url is None:
                    updates.extend(["last_error=NULL", "latency_ms=NULL"])
                    if row["status"] == ClusterStatus.UNREACHABLE:
                        updates.append("status=?")
                        params.append(
                            ClusterStatus.IDLE.value
                            if row["last_seen_at"]
                            else ClusterStatus.NEVER_SEEN.value
                        )
            if interval is not _UNSET:
                updates.append("poll_interval_seconds=?")
                params.append(interval)
            if updates:
                params.append(row["name"])
                conn.execute(f"UPDATE clusters SET {', '.join(updates)} WHERE name=?", params)
                events.append(("clusters_updated", {"clusters": [row["name"]]}))
            return _record(_one(conn, "SELECT * FROM clusters WHERE name=?", (row["name"],)))

    def delete_cluster(self, name: str):
        cleaned = _validate_cluster_name(name)
        with self._write() as (conn, events):
            row = conn.execute(
                "SELECT name FROM clusters WHERE lower(name)=lower(?)", (cleaned,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Unknown cluster '{cleaned}'")
            conn.execute("DELETE FROM clusters WHERE name=?", (row["name"],))
            events.append(("clusters_updated", {"clusters": [row["name"]]}))
        return {"deleted": 1}

    def record_cluster_probe(
        self,
        name: str,
        *,
        status: str,
        last_checked_at: str,
        last_seen_at: str | None = None,
        last_error: str | None = None,
        latency_ms: float | None = None,
    ) -> bool:
        """Persist cluster probe state. Returns True if status or error changed."""
        with self.transaction(write=True) as conn:
            row = conn.execute(
                "SELECT name, status, last_seen_at, last_error FROM clusters WHERE lower(name)=lower(?)",
                (name,),
            ).fetchone()
            if row is None:
                return False
            merged_seen = _max_iso(row["last_seen_at"], last_seen_at)
            changed = row["status"] != status or row["last_error"] != last_error
            conn.execute(
                """UPDATE clusters
                   SET status=?, last_checked_at=?, last_seen_at=?, last_error=?, latency_ms=?
                   WHERE name=?""",
                (status, last_checked_at, merged_seen, last_error, latency_ms, row["name"]),
            )
            return changed

    def cluster_telemetry_snapshot(self) -> dict[str, dict]:
        """Lightweight DB-only telemetry summary per cluster for background polling."""
        with self.transaction() as conn:
            registered = [
                _record(r) for r in conn.execute("SELECT name FROM clusters ORDER BY lower(name)")
            ]
            by_lower = {c["name"].lower(): c for c in registered}
            stats: dict[str, dict] = defaultdict(
                lambda: {"running": 0, "last_telemetry_at": None}
            )
            for row in conn.execute(
                """SELECT a.status, a.provenance_json, a.started_at, a.updated_at, a.finished_at
                   FROM attempts a"""
            ):
                prov = json.loads(row["provenance_json"])
                cname = _run_cluster_name(prov, by_lower)
                entry = stats[cname]
                if row["status"] == "running":
                    entry["running"] += 1
                entry["last_telemetry_at"] = _max_iso(
                    entry["last_telemetry_at"],
                    row["updated_at"],
                    row["finished_at"],
                    row["started_at"],
                )
            for row in conn.execute(
                """SELECT d.status, d.provenance_json, d.started_at, d.last_activity_at, d.finished_at
                   FROM dev_runs d"""
            ):
                prov = json.loads(row["provenance_json"])
                cname = _run_cluster_name(prov, by_lower)
                entry = stats[cname]
                if row["status"] == "running":
                    entry["running"] += 1
                entry["last_telemetry_at"] = _max_iso(
                    entry["last_telemetry_at"],
                    row["last_activity_at"],
                    row["finished_at"],
                    row["started_at"],
                )
            return dict(stats)

    def active_experiments(
        self,
        *,
        recent_hours: float = DEFAULT_RECENT_FINISHED_HOURS,
        cluster: str | None = None,
    ):
        if (
            isinstance(recent_hours, bool)
            or not isinstance(recent_hours, (int, float))
            or not math.isfinite(recent_hours)
            or recent_hours < 0
            or recent_hours > 24 * 90
        ):
            raise ValueError("recent_hours must be a finite number between 0 and 2160")
        cluster_filter = cluster.strip().lower() if cluster and cluster.strip() else None
        self._refresh()
        with self.transaction() as conn:
            now_dt = datetime.now(UTC)
            now_ts = now_dt.timestamp()
            now_iso = _iso(now_dt)
            cutoff_iso = _iso(now_dt - timedelta(hours=recent_hours))

            registered = [
                _record(r)
                for r in conn.execute("SELECT * FROM clusters ORDER BY lower(name), name")
            ]
            registered_by_lower = {c["name"].lower(): c for c in registered}

            # All-time latest telemetry per cluster (for idle vs never_seen accuracy).
            all_time_seen: dict[str, str] = {}
            for row in conn.execute(
                "SELECT provenance_json, updated_at, finished_at, started_at FROM attempts"
            ):
                cname = _run_cluster_name(json.loads(row["provenance_json"]), registered_by_lower)
                seen = _max_iso(
                    all_time_seen.get(cname),
                    row["updated_at"],
                    row["finished_at"],
                    row["started_at"],
                )
                if seen:
                    all_time_seen[cname] = seen
            for row in conn.execute(
                "SELECT provenance_json, last_activity_at, finished_at, started_at FROM dev_runs"
            ):
                cname = _run_cluster_name(json.loads(row["provenance_json"]), registered_by_lower)
                seen = _max_iso(
                    all_time_seen.get(cname),
                    row["last_activity_at"],
                    row["finished_at"],
                    row["started_at"],
                )
                if seen:
                    all_time_seen[cname] = seen

            attempt_rows = conn.execute(
                """SELECT a.*, t.arm_id, t.seed, t.trial_index, t.status AS trial_status,
                          t.objective_value, t.latest_attempt_id,
                          r.label AS arm_label, r.varying_kwargs_json, r.resolved_kwargs_json,
                          e.name AS experiment_name, e.status AS experiment_status,
                          e.sweep_method, e.metric_name, e.metric_goal,
                          p.name AS project
                   FROM attempts a
                   JOIN trials t ON a.trial_id=t.id
                   JOIN arms r ON t.arm_id=r.id
                   JOIN experiments e ON a.experiment_id=e.id
                   JOIN projects p ON e.project_id=p.id
                   WHERE a.status='running'
                      OR (a.finished_at IS NOT NULL AND a.finished_at >= ?)
                   ORDER BY CASE WHEN a.status='running' THEN 0 ELSE 1 END,
                            coalesce(a.finished_at, a.started_at) DESC,
                            t.trial_index ASC""",
                (cutoff_iso,),
            ).fetchall()

            running_exp_ids = {
                row["id"]
                for row in conn.execute("SELECT id FROM experiments WHERE status='running'")
            }
            exp_ids = running_exp_ids | {row["experiment_id"] for row in attempt_rows}

            exp_summaries: dict[str, dict] = {}
            exp_durations: dict[str, list[float]] = defaultdict(list)
            arm_durations: dict[tuple[str, str], list[float]] = defaultdict(list)
            if exp_ids:
                placeholders = ",".join("?" for _ in exp_ids)
                for row in conn.execute(
                    _EXPERIMENT + f" WHERE e.id IN ({placeholders})", tuple(exp_ids)
                ):
                    exp_summaries[row["id"]] = _experiment_summary(conn, row)
                for row in conn.execute(
                    f"""SELECT a.experiment_id, t.arm_id, a.started_at, a.finished_at
                        FROM attempts a JOIN trials t ON a.trial_id=t.id
                        WHERE a.experiment_id IN ({placeholders})
                          AND a.status='completed'
                          AND a.started_at IS NOT NULL AND a.finished_at IS NOT NULL""",
                    tuple(exp_ids),
                ):
                    start_ts = _parse_ts(row["started_at"])
                    end_ts = _parse_ts(row["finished_at"])
                    if start_ts is not None and end_ts is not None and end_ts > start_ts:
                        dur = end_ts - start_ts
                        exp_durations[row["experiment_id"]].append(dur)
                        arm_durations[(row["experiment_id"], row["arm_id"])].append(dur)

            exp_median_dur = {eid: median(durs) for eid, durs in exp_durations.items() if durs}
            arm_median_dur = {key: median(durs) for key, durs in arm_durations.items() if durs}

            runs_by_exp: dict[str, list[dict]] = defaultdict(list)
            for row in attempt_rows:
                rec = _record(row)
                prov = rec["provenance"]
                cname = _run_cluster_name(prov, registered_by_lower)
                if cluster_filter and cname.lower() != cluster_filter:
                    continue
                is_running = rec["status"] == "running"
                started_ts = _parse_ts(rec["started_at"])
                finished_ts = _parse_ts(rec["finished_at"])
                elapsed = (
                    max(0.0, (now_ts if is_running else (finished_ts or now_ts)) - started_ts)
                    if started_ts is not None
                    else 0.0
                )
                duration = (
                    max(0.0, finished_ts - started_ts)
                    if not is_running and started_ts is not None and finished_ts is not None
                    else None
                )
                finished_ago = (
                    max(0.0, now_ts - finished_ts)
                    if not is_running and finished_ts is not None
                    else None
                )

                prog = dict(
                    last_metric_wall=None,
                    current_step=None,
                    total_steps=None,
                    progress_fraction=None,
                    steps_per_sec=None,
                    eta_seconds=None,
                    eta_overtime_seconds=None,
                    eta_source=None,
                )
                if is_running:
                    fallback = arm_median_dur.get(
                        (rec["experiment_id"], rec["arm_id"])
                    ) or exp_median_dur.get(rec["experiment_id"])
                    prog = _run_progress(
                        conn,
                        "attempt",
                        rec["id"],
                        rec["summary"],
                        rec["resolved_kwargs"],
                        elapsed,
                        fallback,
                    )

                wall_iso = (
                    _iso(datetime.fromtimestamp(prog["last_metric_wall"], UTC))
                    if prog["last_metric_wall"] is not None
                    else None
                )
                last_activity_at = _max_iso(
                    rec["updated_at"], rec["finished_at"], rec["started_at"], wall_iso
                )
                lease_ts = _parse_ts(rec["lease_expires_at"])
                lease_remaining = (
                    round(max(0.0, lease_ts - now_ts), 1)
                    if is_running and lease_ts is not None
                    else None
                )
                health = None
                if is_running:
                    health = (
                        "expiring"
                        if lease_remaining is not None and lease_remaining <= 20.0
                        else "healthy"
                    )
                metric_name, metric_val = _latest_scalar_metric(rec["summary"], rec["metric_name"])
                if (
                    metric_val is None
                    and rec["metric_name"]
                    and rec["objective_value"] is not None
                    and rec["latest_attempt_id"] == rec["id"]
                ):
                    metric_name, metric_val = rec["metric_name"], float(rec["objective_value"])

                runs_by_exp[rec["experiment_id"]].append(
                    dict(
                        id=rec["id"],
                        trial_id=rec["trial_id"],
                        arm_id=rec["arm_id"],
                        experiment_id=rec["experiment_id"],
                        experiment_name=rec["experiment_name"],
                        project=rec["project"],
                        arm_label=rec["arm_label"],
                        varying_kwargs=rec["varying_kwargs"],
                        trial_index=rec["trial_index"],
                        seed=rec["seed"],
                        attempt_number=rec["attempt_number"],
                        status=rec["status"],
                        recently_finished=not is_running,
                        worker_id=rec["worker_id"],
                        cluster=cname,
                        host=prov.get("host"),
                        gpu_model=prov.get("gpu_model"),
                        gpu_count=prov.get("gpu_count"),
                        slurm_job_id=prov.get("slurm_job_id"),
                        started_at=rec["started_at"],
                        finished_at=rec["finished_at"],
                        elapsed_seconds=round(elapsed, 1),
                        duration_seconds=round(duration, 1) if duration is not None else None,
                        finished_ago_seconds=(
                            round(finished_ago, 1) if finished_ago is not None else None
                        ),
                        last_activity_at=last_activity_at,
                        lease_expires_at=rec["lease_expires_at"],
                        lease_remaining_seconds=lease_remaining,
                        health=health,
                        current_step=prog["current_step"],
                        total_steps=prog["total_steps"],
                        progress_fraction=prog["progress_fraction"],
                        steps_per_sec=prog["steps_per_sec"],
                        eta_seconds=prog["eta_seconds"],
                        eta_overtime_seconds=prog["eta_overtime_seconds"],
                        eta_source=prog["eta_source"],
                        latest_metric_name=metric_name,
                        latest_metric_value=metric_val,
                        exit_code=rec["exit_code"],
                    )
                )

            experiments_out = []
            cluster_acc: dict[str, dict] = {}

            def _cluster_slot(cname: str) -> dict:
                if cname not in cluster_acc:
                    reg = registered_by_lower.get(cname.lower())
                    cluster_acc[cname] = dict(
                        name=reg["name"] if reg else cname,
                        registered=reg is not None,
                        health_url=reg["health_url"] if reg else None,
                        poll_interval_seconds=reg["poll_interval_seconds"] if reg else None,
                        stored_status=reg["status"] if reg else None,
                        last_checked_at=reg["last_checked_at"] if reg else None,
                        last_seen_at=_max_iso(
                            reg["last_seen_at"] if reg else None,
                            all_time_seen.get(reg["name"] if reg else cname),
                        ),
                        last_error=reg["last_error"] if reg else None,
                        latency_ms=reg["latency_ms"] if reg else None,
                        running_attempts=0,
                        running_dev_runs=0,
                        recently_finished_attempts=0,
                        recently_finished_dev_runs=0,
                        recently_failed_count=0,
                        hosts=set(),
                        gpu_models=set(),
                        experiments={},
                    )
                return cluster_acc[cname]

            for reg in registered:
                if cluster_filter and reg["name"].lower() != cluster_filter:
                    continue
                _cluster_slot(reg["name"])

            for eid, exp in exp_summaries.items():
                runs = runs_by_exp.get(eid, [])
                if cluster_filter and not runs:
                    continue
                running_runs = [r for r in runs if not r["recently_finished"]]
                finished_runs = [r for r in runs if r["recently_finished"]]
                exp_running_count = exp["progress"]["running"]
                exp_pending_count = exp["progress"]["pending"]
                is_active_exp = exp_running_count > 0 or exp_pending_count > 0
                if not is_active_exp and not finished_runs:
                    continue

                # Experiment-level ETA estimation.
                exp_eta: float | None = None
                exp_eta_source: str | None = None
                if exp_running_count > 0:
                    step_implied_durs = [
                        r["elapsed_seconds"] + r["eta_seconds"]
                        for r in running_runs
                        if r["eta_source"] in ("steps", "progress")
                        and r["eta_seconds"] is not None
                        and (r["elapsed_seconds"] + r["eta_seconds"]) > 0
                    ]
                    hist_dur = exp_median_dur.get(eid)
                    unit_dur = hist_dur if hist_dur is not None else (
                        median(step_implied_durs) if step_implied_durs else None
                    )
                    sources = set()
                    slots: list[float] = []
                    missing_slot = False
                    for r in running_runs:
                        if r["eta_seconds"] is not None:
                            slots.append(float(r["eta_seconds"]))
                            if r["eta_source"]:
                                sources.add(r["eta_source"])
                        elif unit_dur is not None:
                            slots.append(max(0.0, unit_dur - r["elapsed_seconds"]))
                            sources.add("trial_avg" if hist_dur is not None else "steps")
                        else:
                            missing_slot = True
                    if not missing_slot and slots:
                        if exp_pending_count == 0:
                            exp_eta = round(max(slots), 1)
                        elif unit_dur is not None:
                            exp_eta = round(_schedule_eta(slots, exp_pending_count, unit_dur), 1)
                            sources.add("trial_avg" if hist_dur is not None else "steps")
                        if exp_eta is not None:
                            if len(sources) == 1:
                                exp_eta_source = next(iter(sources))
                            elif sources:
                                exp_eta_source = "mixed"

                exp_finished_at = (
                    None
                    if is_active_exp
                    else _max_iso(*(r["finished_at"] for r in finished_runs))
                )
                exp_finished_ts = _parse_ts(exp_finished_at)
                exp_finished_ago = (
                    round(max(0.0, now_ts - exp_finished_ts), 1)
                    if exp_finished_ts is not None
                    else None
                )

                exp_clusters: dict[str, dict] = {}
                for r in runs:
                    cname = r["cluster"]
                    ec = exp_clusters.setdefault(
                        cname, dict(name=cname, running=0, completed=0, failed=0)
                    )
                    slot = _cluster_slot(cname)
                    if r["host"]:
                        slot["hosts"].add(r["host"])
                    if r["gpu_model"]:
                        slot["gpu_models"].add(r["gpu_model"])
                    slot["last_seen_at"] = _max_iso(slot["last_seen_at"], r["last_activity_at"])
                    ce = slot["experiments"].setdefault(
                        eid,
                        dict(
                            experiment_id=eid,
                            experiment_name=exp["name"],
                            project=exp["project"],
                            status=exp["status"],
                            recently_finished=not is_active_exp,
                            running=0,
                            recently_finished_runs=0,
                            failed=0,
                            eta_seconds=exp_eta,
                        ),
                    )
                    if not r["recently_finished"]:
                        ec["running"] += 1
                        slot["running_attempts"] += 1
                        ce["running"] += 1
                    else:
                        slot["recently_finished_attempts"] += 1
                        ce["recently_finished_runs"] += 1
                        if r["status"] == "completed":
                            ec["completed"] += 1
                        else:
                            ec["failed"] += 1
                            slot["recently_failed_count"] += 1
                            ce["failed"] += 1

                experiments_out.append(
                    dict(
                        id=exp["id"],
                        project=exp["project"],
                        name=exp["name"],
                        status=exp["status"],
                        sweep_method=exp["sweep_method"],
                        hypothesis=exp.get("hypothesis"),
                        hypothesis_status=exp.get("hypothesis_status"),
                        metric=exp["metric"],
                        best_metric=exp["best_metric"],
                        varying_keys=exp["varying_keys"],
                        progress=exp["progress"],
                        trial_count=exp["trial_count"],
                        recently_finished=not is_active_exp,
                        finished_at=exp_finished_at,
                        finished_ago_seconds=exp_finished_ago,
                        eta_seconds=exp_eta,
                        eta_source=exp_eta_source,
                        clusters=sorted(exp_clusters.values(), key=lambda c: c["name"].lower()),
                        runs=runs,
                    )
                )

            experiments_out.sort(
                key=lambda e: (
                    1 if e["recently_finished"] else 0,
                    -(e["progress"]["running"]),
                    -(_parse_ts(e["finished_at"]) or _parse_ts(exp_summaries[e["id"]]["updated_at"]) or 0.0),
                )
            )

            dev_rows = conn.execute(
                _DEV
                + """ WHERE d.status='running'
                      OR (d.finished_at IS NOT NULL AND d.finished_at >= ?)
                   ORDER BY CASE WHEN d.status='running' THEN 0 ELSE 1 END,
                            coalesce(d.finished_at, d.started_at) DESC""",
                (cutoff_iso,),
            ).fetchall()
            dev_out = []
            for row in dev_rows:
                rec = _record(row)
                prov = rec["provenance"]
                cname = _run_cluster_name(prov, registered_by_lower)
                if cluster_filter and cname.lower() != cluster_filter:
                    continue
                is_running = rec["status"] == "running"
                started_ts = _parse_ts(rec["started_at"])
                finished_ts = _parse_ts(rec["finished_at"])
                elapsed = (
                    max(0.0, (now_ts if is_running else (finished_ts or now_ts)) - started_ts)
                    if started_ts is not None
                    else 0.0
                )
                duration = (
                    max(0.0, finished_ts - started_ts)
                    if not is_running and started_ts is not None and finished_ts is not None
                    else None
                )
                finished_ago = (
                    max(0.0, now_ts - finished_ts)
                    if not is_running and finished_ts is not None
                    else None
                )
                prog = (
                    _run_progress(conn, "dev", rec["id"], rec["summary"], rec["config"], elapsed, None)
                    if is_running
                    else dict(
                        last_metric_wall=None,
                        current_step=None,
                        total_steps=None,
                        progress_fraction=None,
                        steps_per_sec=None,
                        eta_seconds=None,
                        eta_overtime_seconds=None,
                        eta_source=None,
                    )
                )
                wall_iso = (
                    _iso(datetime.fromtimestamp(prog["last_metric_wall"], UTC))
                    if prog["last_metric_wall"] is not None
                    else None
                )
                last_activity_at = _max_iso(
                    rec["last_activity_at"], rec["finished_at"], rec["started_at"], wall_iso
                )
                slot = _cluster_slot(cname)
                if prov.get("host"):
                    slot["hosts"].add(prov["host"])
                if prov.get("gpu_model"):
                    slot["gpu_models"].add(prov["gpu_model"])
                slot["last_seen_at"] = _max_iso(slot["last_seen_at"], last_activity_at)
                if is_running:
                    slot["running_dev_runs"] += 1
                else:
                    slot["recently_finished_dev_runs"] += 1
                    if rec["status"] != "completed":
                        slot["recently_failed_count"] += 1
                dev_out.append(
                    dict(
                        id=rec["id"],
                        project=rec["project"],
                        name=rec["name"],
                        status=rec["status"],
                        recently_finished=not is_running,
                        command=rec["command"],
                        cluster=cname,
                        host=prov.get("host"),
                        gpu_model=prov.get("gpu_model"),
                        started_at=rec["started_at"],
                        finished_at=rec["finished_at"],
                        elapsed_seconds=round(elapsed, 1),
                        duration_seconds=round(duration, 1) if duration is not None else None,
                        finished_ago_seconds=(
                            round(finished_ago, 1) if finished_ago is not None else None
                        ),
                        last_activity_at=last_activity_at,
                        current_step=prog["current_step"],
                        total_steps=prog["total_steps"],
                        progress_fraction=prog["progress_fraction"],
                        eta_seconds=prog["eta_seconds"],
                        eta_source=prog["eta_source"],
                        exit_code=rec["exit_code"],
                    )
                )

            clusters_out = []
            for slot in cluster_acc.values():
                running_total = slot["running_attempts"] + slot["running_dev_runs"]
                if slot["health_url"] and slot["stored_status"] == ClusterStatus.UNREACHABLE:
                    status = ClusterStatus.UNREACHABLE.value
                elif running_total > 0:
                    status = ClusterStatus.ACTIVE.value
                elif slot["last_seen_at"] or (
                    slot["health_url"] and slot["last_checked_at"] and not slot["last_error"]
                ):
                    status = ClusterStatus.IDLE.value
                else:
                    status = ClusterStatus.NEVER_SEEN.value
                clusters_out.append(
                    dict(
                        name=slot["name"],
                        registered=slot["registered"],
                        health_url=slot["health_url"],
                        poll_interval_seconds=slot["poll_interval_seconds"],
                        status=status,
                        last_checked_at=slot["last_checked_at"] or now_iso,
                        last_seen_at=slot["last_seen_at"],
                        last_error=slot["last_error"],
                        latency_ms=slot["latency_ms"],
                        running_attempts=slot["running_attempts"],
                        running_dev_runs=slot["running_dev_runs"],
                        recently_finished_attempts=slot["recently_finished_attempts"],
                        recently_finished_dev_runs=slot["recently_finished_dev_runs"],
                        recently_failed_count=slot["recently_failed_count"],
                        hosts=sorted(slot["hosts"]),
                        gpu_models=sorted(slot["gpu_models"]),
                        experiments=sorted(
                            slot["experiments"].values(),
                            key=lambda item: (
                                -item["running"],
                                item["experiment_name"].lower(),
                            ),
                        ),
                    )
                )
            clusters_out.sort(
                key=lambda c: (
                    0 if c["registered"] else 1,
                    0 if c["status"] == ClusterStatus.ACTIVE else 1,
                    c["name"].lower(),
                )
            )

            summary = dict(
                running_experiments=sum(1 for e in experiments_out if not e["recently_finished"]),
                recently_finished_experiments=sum(
                    1 for e in experiments_out if e["recently_finished"]
                ),
                running_attempts=sum(
                    1 for e in experiments_out for r in e["runs"] if not r["recently_finished"]
                ),
                recently_finished_attempts=sum(
                    1 for e in experiments_out for r in e["runs"] if r["recently_finished"]
                ),
                running_dev_runs=sum(1 for d in dev_out if not d["recently_finished"]),
                recently_finished_dev_runs=sum(1 for d in dev_out if d["recently_finished"]),
                registered_clusters=sum(1 for c in clusters_out if c["registered"]),
                active_clusters=sum(
                    1 for c in clusters_out if c["status"] == ClusterStatus.ACTIVE
                ),
                unreachable_clusters=sum(
                    1 for c in clusters_out if c["status"] == ClusterStatus.UNREACHABLE
                ),
            )
            return dict(
                checked_at=now_iso,
                recent_hours=recent_hours,
                summary=summary,
                clusters=clusters_out,
                experiments=experiments_out,
                dev_runs=dev_out,
            )

    def experiment(self, experiment_id):
        with self.transaction() as conn:
            args = (experiment_id,)
            exp = _experiment_summary(conn, _one(conn, _EXPERIMENT + " WHERE e.id=?", args))
            for table, order in (
                ("arms", "arm_index"),
                ("trials", "trial_index"),
                ("attempts", "started_at"),
            ):
                exp[table] = [
                    _record(r)
                    for r in conn.execute(
                        f"SELECT * FROM {table} WHERE experiment_id=? ORDER BY {order}", args
                    )
                ]
            exp["metric_keys"] = _keys(conn, "attempt", experiment_id)
            return exp

    def results(
        self,
        experiment_id,
        *,
        reference: str | None = None,
        paired: bool = True,
        test: str = "t",
        correction: str = "holm",
        ci_level: float = DEFAULT_CI_LEVEL,
        reduction: str = "last",
        rope: float | None = None,
        scope: str = "auto",
    ):
        if reduction not in ("last", "tail_mean"):
            raise ValueError("reduction must be 'last' or 'tail_mean'")
        exp = self.experiment(experiment_id)
        arm_ids = [arm["id"] for arm in exp["arms"]]
        arm_by_id = {arm["id"]: arm for arm in exp["arms"]}
        if reference is None:
            baseline = next((arm["id"] for arm in exp["arms"] if arm["is_baseline"]), None)
            reference_arm_id = baseline
        elif reference in ("", "none"):
            reference_arm_id = None
        else:
            if reference not in arm_by_id:
                raise ValueError(f"Unknown reference arm '{reference}'")
            reference_arm_id = reference

        attempts = defaultdict(list)
        for attempt in exp["attempts"]:
            attempts[attempt["trial_id"]].append(attempt)
        trials = defaultdict(list)
        for trial in exp["trials"]:
            trial["attempts"] = attempts[trial["id"]]
            trials[trial["arm_id"]].append(trial)

        completed_attempt_ids = [
            t["latest_attempt_id"]
            for t in exp["trials"]
            if t["status"] == "completed" and t["latest_attempt_id"]
        ]
        with self.transaction() as conn:
            eval_by_attempt_key = _latest_eval_samples(conn, "attempt", completed_attempt_ids)
            tail_cache: dict[tuple[str, str], float | None] = {}
            if reduction == "tail_mean" and completed_attempt_ids:
                for aid in completed_attempt_ids:
                    for key, _ in _metric_counts(conn, "attempt", aid, None, "experiment"):
                        tail_cache[aid, key] = read_tail_mean(conn, "attempt", aid, key)

        all_keys: set[str] = set()
        arm_seed_values: dict[str, dict[str, dict[int, float]]] = defaultdict(
            lambda: {aid: {} for aid in arm_ids}
        )
        arm_eval_snaps: dict[str, dict[str, list[EvalSnapshot]]] = defaultdict(
            lambda: {aid: [] for aid in arm_ids}
        )
        arm_interim: dict[str, bool] = {}

        for arm in exp["arms"]:
            aid = arm["id"]
            members = trials[aid]
            arm_interim[aid] = any(t["status"] in ("pending", "running") for t in members)
            for trial in members:
                if trial["status"] != "completed":
                    continue
                seed = int(trial["seed"])
                att_id = trial["latest_attempt_id"]
                summary = trial["summary"].copy()
                if exp["metric_name"] and trial["objective_value"] is not None:
                    summary[exp["metric_name"]] = trial["objective_value"]
                trial_reduced: dict[str, float] = {}
                trial_keys = {
                    k
                    for k, v in summary.items()
                    if not is_system_metric(k)
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                }
                if att_id:
                    for (rid, ekey), snap in eval_by_attempt_key.items():
                        if rid == att_id and not is_system_metric(ekey):
                            trial_keys.add(ekey)
                            arm_eval_snaps[ekey][aid].append(
                                EvalSnapshot(
                                    seed=seed,
                                    n=snap.n,
                                    mean=snap.mean,
                                    std=snap.std,
                                    is_binary=snap.is_binary,
                                    k=snap.k,
                                    paired_items=snap.paired_items,
                                    scores=snap.scores,
                                    item_ids=snap.item_ids,
                                )
                            )
                for key in trial_keys:
                    val: float | None = None
                    if reduction == "tail_mean" and att_id and (att_id, key) in tail_cache:
                        val = tail_cache[att_id, key]
                    if val is None and key in summary:
                        raw = summary[key]
                        if (
                            isinstance(raw, (int, float))
                            and not isinstance(raw, bool)
                            and math.isfinite(raw)
                        ):
                            val = float(raw)
                    if val is None and att_id and (att_id, key) in eval_by_attempt_key:
                        val = eval_by_attempt_key[att_id, key].mean
                    if val is not None:
                        arm_seed_values[key][aid][seed] = val
                        trial_reduced[key] = val
                        all_keys.add(key)
                trial["reduced_values"] = trial_reduced

        metric_keys = sorted(all_keys)
        has_eval_samples = bool(eval_by_attempt_key)
        n_expected = len(exp["seeds"])

        comparisons_by_key: dict[str, dict[str, dict]] = {}
        if reference_arm_id is not None:
            for key in metric_keys:
                goal = (
                    exp["metric_goal"]
                    if key == exp["metric_name"] and exp["metric_goal"]
                    else "maximize"
                )
                comparisons_by_key[key] = compare_arms_to_reference(
                    arm_seed_values[key],
                    reference_arm_id,
                    arm_eval_snapshots=arm_eval_snaps.get(key),
                    arm_interim=arm_interim,
                    goal=goal,
                    paired=paired,
                    test=test,
                    correction=correction,
                    ci_level=ci_level,
                    rope=rope,
                    scope=scope,
                    metric_key=key,
                )

        rows = []
        for arm in exp["arms"]:
            aid = arm["id"]
            members = trials[aid]
            metrics_out = {}
            arm_cmps = {}
            for key in metric_keys:
                svals = arm_seed_values[key][aid]
                snaps = arm_eval_snaps[key][aid]
                if svals or snaps:
                    metrics_out[key] = summarize_arm_metric(
                        svals,
                        n_expected=n_expected,
                        ci_level=ci_level,
                        eval_snapshots=snaps,
                        seed_salt=f"{experiment_id}:{aid}:{key}",
                    )
                if key in comparisons_by_key and aid in comparisons_by_key[key]:
                    arm_cmps[key] = comparisons_by_key[key][aid]
            rows.append(
                dict(
                    arm_id=aid,
                    label=arm["label"],
                    is_baseline=arm["is_baseline"],
                    oat_factor=arm["oat_factor"],
                    trials=members,
                    metrics=metrics_out,
                    comparisons=arm_cmps,
                    varying_kwargs=_varying(exp, arm),
                    progress=Counter(t["status"] for t in members),
                )
            )

        # Headline readout for primary target metric (used by HypothesisBanner & read client)
        target = exp["metric_name"]
        headline = None
        if target and target in all_keys:
            any_floor = any(
                bool(((r["metrics"].get(target) or {}).get("eval") or {}).get("variance_floor_warning"))
                for r in rows
            )
            if reference_arm_id is not None and target in comparisons_by_key:
                cmps = comparisons_by_key[target]
                counts = Counter(c["verdict"] for c in cmps.values())
                better_arms = [
                    (aid, c) for aid, c in cmps.items() if c["verdict"] == "better" and c["delta"] is not None
                ]
                sign = -1.0 if exp["metric_goal"] == "minimize" else 1.0
                best_sig = (
                    max(better_arms, key=lambda item: sign * item[1]["delta"])
                    if better_arms
                    else None
                )
                headline = dict(
                    metric=target,
                    goal=exp["metric_goal"],
                    reference_arm_id=reference_arm_id,
                    reference_label=arm_by_id[reference_arm_id]["label"],
                    better=counts["better"],
                    worse=counts["worse"],
                    equivalent=counts["equivalent"],
                    ns=counts["ns"],
                    underpowered=counts["underpowered"],
                    interim=any(arm_interim.values()),
                    any_variance_floor_warning=any_floor,
                    best_significant=(
                        dict(
                            arm_id=best_sig[0],
                            label=arm_by_id[best_sig[0]]["label"],
                            delta=best_sig[1]["delta"],
                            ci_low=best_sig[1]["ci_low"],
                            ci_high=best_sig[1]["ci_high"],
                            q_value=best_sig[1]["q_value"],
                            scope_used=best_sig[1]["scope_used"],
                        )
                        if best_sig
                        else None
                    ),
                )
            else:
                headline = dict(
                    metric=target,
                    goal=exp["metric_goal"],
                    reference_arm_id=None,
                    reference_label=None,
                    better=0,
                    worse=0,
                    equivalent=0,
                    ns=0,
                    underpowered=0,
                    interim=any(arm_interim.values()),
                    any_variance_floor_warning=any_floor,
                    best_significant=None,
                )

        return dict(
            experiment_id=experiment_id,
            metric=exp["metric"],
            varying_keys=exp["varying_keys"],
            metric_keys=metric_keys,
            reference_arm_id=reference_arm_id,
            has_eval_samples=has_eval_samples,
            params=dict(
                paired=paired,
                test=test,
                correction=correction,
                ci_level=ci_level,
                reduction=reduction,
                rope=rope,
                scope=scope,
            ),
            headline=headline,
            rows=rows,
        )

    def metrics(
        self,
        *,
        experiment_id=None,
        dev_run_id=None,
        keys=None,
        group="experiment",
        x_axis="step",
        aggregate="none",
        max_points=DEFAULT_MAX_CHART_POINTS,
        ema=0,
        include_failed=False,
        ci_level: float = DEFAULT_CI_LEVEL,
        reference_arm_id: str | None = None,
        paired: bool = True,
    ):
        if dev_run_id:
            self.prune_expired_dev_runs()
        with self.transaction() as conn:
            if dev_run_id:
                dev = _one(conn, _DEV + " WHERE d.id=?", (dev_run_id,))
                identity = {"dev_run_id": dev_run_id}
                kind = "dev"
                members = [
                    dict(
                        id=dev_run_id,
                        label=dev["name"],
                        started_at=dev["started_at"],
                        arm_id=None,
                        seed=None,
                        is_baseline=False,
                        oat_factor=None,
                    )
                ]
            else:
                _one(conn, "SELECT id FROM experiments WHERE id=?", (experiment_id,))
                if reference_arm_id is not None:
                    ref_row = conn.execute(
                        "SELECT id FROM arms WHERE id=? AND experiment_id=?",
                        (reference_arm_id, experiment_id),
                    ).fetchone()
                    if ref_row is None:
                        raise ValueError(f"Unknown reference arm '{reference_arm_id}'")
                identity = {"experiment_id": experiment_id}
                kind = "attempt"
                members = conn.execute(
                    """SELECT a.id,a.started_at,t.seed,t.arm_id,r.label,r.is_baseline,r.oat_factor
                    FROM attempts a JOIN trials t ON a.trial_id=t.id JOIN arms r ON t.arm_id=r.id
                    WHERE a.experiment_id=? AND (? OR
                      (a.status IN ('completed','running') AND a.id=t.latest_attempt_id))
                    ORDER BY t.trial_index,a.attempt_number""",
                    (experiment_id, include_failed),
                )
            series = defaultdict(list)
            groups = defaultdict(list)
            for member in members:
                offset = _wall_origin(conn, kind, member) if x_axis == "wall_time" else 0.0
                for key, count in _metric_counts(conn, kind, member["id"], keys, group):
                    if aggregate == "none":
                        xs, ys = read_curve(
                            conn, kind, member["id"], key, count, x_axis, ema, max_points, offset
                        )
                        series[key].append(_series(member, xs, ys))
                    else:
                        groups[key, member["arm_id"]].append((member, count, offset))

            if reference_arm_id is not None and aggregate != "none" and not dev_run_id:
                by_key: dict[str, dict[str, list]] = defaultdict(dict)
                for (key, arm_id), curves in groups.items():
                    by_key[key][arm_id] = curves
                for key, arm_map in by_key.items():
                    ref_curves = arm_map.get(reference_arm_id)
                    if not ref_curves:
                        continue
                    ref_runs = [
                        (int(m["seed"]), m["id"], count, offset) for m, count, offset in ref_curves
                    ]
                    for arm_id, curves in arm_map.items():
                        if arm_id == reference_arm_id:
                            continue
                        arm_runs = [
                            (int(m["seed"]), m["id"], count, offset) for m, count, offset in curves
                        ]
                        xs, ys, lo, hi, n_seeds, n_at_x, paired_used = read_difference_curve(
                            conn,
                            kind,
                            arm_runs,
                            ref_runs,
                            key,
                            x_axis,
                            ema,
                            max_points,
                            paired=paired,
                            ci_level=ci_level,
                        )
                        if xs:
                            series[key].append(
                                _series(
                                    curves[0][0],
                                    xs,
                                    ys,
                                    lo,
                                    hi,
                                    n_seeds,
                                    aggregate=True,
                                    n_at_x=n_at_x,
                                    paired_used=paired_used,
                                )
                            )
            else:
                for (key, _arm_id), curves in groups.items():
                    runs = [(member["id"], count, offset) for member, count, offset in curves]
                    xs, ys, lo, hi, n_seeds, n_at_x = read_aggregate_detailed(
                        conn,
                        kind,
                        runs,
                        key,
                        x_axis,
                        ema,
                        aggregate,
                        max_points,
                        ci_level=ci_level,
                    )
                    series[key].append(
                        _series(
                            curves[0][0],
                            xs,
                            ys,
                            lo,
                            hi,
                            n_seeds,
                            aggregate=True,
                            n_at_x=n_at_x,
                        )
                    )
            return dict(
                **identity,
                x_axis=x_axis,
                aggregate=aggregate,
                ci_level=ci_level,
                reference_arm_id=reference_arm_id if aggregate != "none" else None,
                metric_keys=sorted(series),
                series=series,
            )

    def export(self, experiment_id, keys=None, include_system=False):
        """Stream tidy records in batches, retaining a consistent read snapshot."""
        with self.transaction() as conn:
            exp = _record(_one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,)))
        header = {k: exp[k] for k in ("project", "name", "varying_keys")}
        header["experiment_id"] = experiment_id
        return self._export_rows(exp, header, keys, include_system)

    def _export_rows(self, exp, header, keys, include_system):
        yield _json(header)[:-1] + ',"rows":['
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT a.id AS attempt_id,t.id AS trial_id,t.arm_id,t.seed,
                    r.resolved_kwargs_json,r.label FROM attempts a JOIN trials t ON t.latest_attempt_id=a.id
                    JOIN arms r ON t.arm_id=r.id WHERE a.experiment_id=?
                    AND a.status IN ('completed','running') ORDER BY t.trial_index""",
                (exp["id"],),
            )
            separator = ""
            buffer = []
            for row in rows:
                metadata = _record(row)
                varying = _varying(exp, metadata)
                del metadata["resolved_kwargs"]
                group = "all" if include_system else "experiment"
                for key, _ in _metric_counts(conn, "attempt", row["attempt_id"], keys, group):
                    for step, wall, value in iter_points(conn, "attempt", row["attempt_id"], key):
                        buffer.append(
                            separator
                            + _json(
                                dict(
                                    varying,
                                    **metadata,
                                    metric_key=key,
                                    step=step,
                                    wall_time=wall,
                                    value=value,
                                )
                            )
                        )
                        separator = ","
                        if len(buffer) >= 256:
                            yield "".join(buffer)
                            buffer.clear()
            yield "".join(buffer) + "]}"


def _varying(exp, arm):
    return {k: arm["resolved_kwargs"].get(k) for k in exp["varying_keys"]}


def _keys(conn, kind, identity):
    if kind == "dev":
        query = "SELECT DISTINCT metric_key FROM metric_chunks WHERE run_kind='dev' AND run_id=?"
    else:
        query = """SELECT DISTINCT metric_key FROM metric_chunks JOIN attempts ON run_id=attempts.id
                   WHERE run_kind='attempt' AND experiment_id=?"""
    return [r[0] for r in conn.execute(query + " ORDER BY metric_key", (identity,))]


def _wall_origin(conn, kind, member):
    # All keys share one origin, including when the client clock precedes the server's.
    earliest = conn.execute(
        "SELECT min(min_wall) FROM metric_chunks WHERE run_kind=? AND run_id=?",
        (kind, member["id"]),
    ).fetchone()[0]
    if not member["started_at"]:
        return earliest or 0.0
    started = datetime.fromisoformat(member["started_at"]).timestamp()
    return started if earliest is None else min(started, earliest)


def _metric_counts(conn, kind, run_id, keys, group):
    selected = {k.strip() for k in keys.split(",")} if keys else None
    for key, count in conn.execute(
        """SELECT metric_key,sum(count) FROM metric_chunks
                    WHERE run_kind=? AND run_id=? GROUP BY metric_key""",
        (kind, run_id),
    ):
        if selected is not None and key not in selected:
            continue
        if group == "all" or (group == "system") == is_system_metric(key):
            yield key, count


def _latest_eval_samples(
    conn, kind: str, run_ids: list[str]
) -> dict[tuple[str, str], EvalSnapshot]:
    """Return latest-step EvalSnapshot per (run_id, metric_key) for the given runs."""
    if not run_ids:
        return {}
    placeholders = ",".join("?" for _ in run_ids)
    rows = conn.execute(
        f"""SELECT e.run_id, e.metric_key, e.n, e.mean, e.std, e.is_binary, e.k,
                   e.paired_items, e.scores_zstd, e.item_ids_zstd
            FROM eval_samples e
            JOIN (
                SELECT run_id, metric_key, max(step) AS max_step
                FROM eval_samples
                WHERE run_kind=? AND run_id IN ({placeholders})
                GROUP BY run_id, metric_key
            ) latest
              ON e.run_kind=? AND e.run_id=latest.run_id
             AND e.metric_key=latest.metric_key AND e.step=latest.max_step""",
        (kind, *run_ids, kind),
    ).fetchall()
    out: dict[tuple[str, str], EvalSnapshot] = {}
    for r in rows:
        scores = decode_scores(r["scores_zstd"]) if r["scores_zstd"] is not None else None
        item_ids = decode_item_ids(r["item_ids_zstd"]) if r["item_ids_zstd"] is not None else None
        out[r["run_id"], r["metric_key"]] = EvalSnapshot(
            seed=0,
            n=int(r["n"]),
            mean=float(r["mean"]),
            std=float(r["std"]) if r["std"] is not None else None,
            is_binary=bool(r["is_binary"]),
            k=int(r["k"]) if r["k"] is not None else None,
            paired_items=bool(r["paired_items"]),
            scores=scores,
            item_ids=item_ids,
        )
    return out


def _series(
    member,
    x,
    y,
    y_low=None,
    y_high=None,
    n_seeds=1,
    aggregate=False,
    *,
    n_at_x=None,
    paired_used=None,
):
    out = dict(
        id=member["arm_id"] if aggregate else member["id"],
        arm_id=member["arm_id"],
        attempt_id=None if aggregate or not member["arm_id"] else member["id"],
        seed=None if aggregate else member["seed"],
        label=member["label"],
        is_baseline=bool(member["is_baseline"]),
        oat_factor=member["oat_factor"],
        n_seeds=n_seeds,
        x=x,
        y=y,
        y_low=y_low,
        y_high=y_high,
    )
    if n_at_x is not None:
        out["n_at_x"] = n_at_x
    if paired_used is not None:
        out["paired"] = paired_used
    return out
