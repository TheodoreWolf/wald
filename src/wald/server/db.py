"""Storage and transactional run lifecycle for Wald."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

import zstandard as zstd

from wald.spec import build_strategy, parse_experiment_yaml, validate_project_name
from wald.types import (
    DEFAULT_CI_LEVEL,
    DEFAULT_CLUSTER_POLL_SECONDS,
    DEFAULT_DEV_TTL_DAYS,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MAX_CHART_POINTS,
    DEFAULT_RECENT_FINISHED_HOURS,
    MAX_CLUSTER_POLL_SECONDS,
    MAX_DIFF_BYTES,
    MAX_EVAL_SAMPLES,
    MIN_CLUSTER_POLL_SECONDS,
    TERMINAL_STATUSES,
    ClusterStatus,
    HypothesisStatus,
    MethodRef,
    canonical_config_hash,
    compute_varying_keys,
    format_varying_label,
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

CREATE TABLE IF NOT EXISTS methods (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects,
    name TEXT,
    entrypoint TEXT NOT NULL,
    resolved_kwargs_json TEXT NOT NULL,
    seed_kwarg TEXT,
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS methods_by_project ON methods(project_id, created_at DESC);
CREATE INDEX IF NOT EXISTS methods_by_hash ON methods(project_id, config_hash);

CREATE TABLE IF NOT EXISTS experiment_methods (
    experiment_id TEXT NOT NULL REFERENCES experiments,
    method_id TEXT NOT NULL REFERENCES methods,
    position INTEGER NOT NULL,
    label TEXT,
    is_baseline INTEGER NOT NULL DEFAULT 0,
    oat_factor TEXT,
    carried_from_experiment_id TEXT REFERENCES experiments,
    created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, method_id),
    UNIQUE (experiment_id, position)
);
CREATE INDEX IF NOT EXISTS exp_methods_by_method ON experiment_methods(method_id);

CREATE TABLE IF NOT EXISTS experiment_method_seeds (
    experiment_id TEXT NOT NULL REFERENCES experiments,
    method_id TEXT NOT NULL REFERENCES methods,
    seed INTEGER NOT NULL,
    slot_index INTEGER NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, method_id, seed),
    UNIQUE (experiment_id, slot_index),
    FOREIGN KEY (experiment_id, method_id) REFERENCES experiment_methods(experiment_id, method_id)
);
CREATE INDEX IF NOT EXISTS exp_seeds_by_method_seed ON experiment_method_seeds(method_id, seed);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    method_id TEXT NOT NULL REFERENCES methods,
    seed INTEGER NOT NULL,
    retry_number INTEGER NOT NULL DEFAULT 1,
    is_latest INTEGER NOT NULL DEFAULT 1,
    seed_batch INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    lease_expires_at TEXT,
    exit_code INTEGER,
    stderr_tail TEXT,
    provenance_json TEXT NOT NULL DEFAULT '{}',
    summary_json TEXT NOT NULL DEFAULT '{}',
    objective_value REAL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE (method_id, seed, retry_number)
);
CREATE UNIQUE INDEX IF NOT EXISTS runs_latest_seed ON runs(method_id, seed) WHERE is_latest = 1;
CREATE INDEX IF NOT EXISTS runs_leases ON runs(status, lease_expires_at);
CREATE INDEX IF NOT EXISTS runs_finished ON runs(finished_at);
CREATE INDEX IF NOT EXISTS runs_by_method ON runs(method_id, seed, retry_number);

CREATE TABLE IF NOT EXISTS code_blobs (
    sha256 TEXT PRIMARY KEY,
    content_zstd BLOB NOT NULL,
    byte_size INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_diffs (
    id TEXT PRIMARY KEY,
    scope_kind TEXT NOT NULL CHECK(scope_kind IN ('method', 'experiment')),
    scope_id TEXT NOT NULL,
    base_method_id TEXT REFERENCES methods,
    target_method_id TEXT REFERENCES methods,
    base_sha TEXT,
    head_sha TEXT,
    changed_files_json TEXT NOT NULL DEFAULT '[]',
    diff_blob_sha256 TEXT REFERENCES code_blobs,
    truncated INTEGER NOT NULL DEFAULT 0,
    reviewed_at TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS code_diffs_scope ON code_diffs(scope_kind, scope_id);

CREATE TABLE IF NOT EXISTS sweep_observations (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments,
    method_id TEXT NOT NULL REFERENCES methods,
    params_json TEXT,
    objective REAL,
    status TEXT,
    rng_seed INTEGER,
    created_at TEXT,
    run_id TEXT NOT NULL REFERENCES runs,
    UNIQUE (experiment_id, run_id)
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
    id INTEGER PRIMARY KEY, run_kind TEXT NOT NULL CHECK(run_kind IN ('run','dev')),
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
    run_kind TEXT NOT NULL CHECK(run_kind IN ('run','dev')),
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
_RUN = """SELECT r.*, m.project_id, m.entrypoint, m.resolved_kwargs_json, m.seed_kwarg,
                 p.name AS project
          FROM runs r
          JOIN methods m ON r.method_id=m.id
          JOIN projects p ON m.project_id=p.id"""


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _time(seconds: float = 0) -> str:
    return _iso(datetime.now(timezone.utc) + timedelta(seconds=seconds))


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        # Python 3.10 requires an explicit offset for UTC timestamps.
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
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


def _latest_scalar_metric(
    summary: dict, target_metric: str | None
) -> tuple[str | None, float | None]:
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
    raw = provenance.get("cluster") or provenance.get("host") or "local"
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
            if (
                tail
                and tail["max_step"] > tail["min_step"]
                and tail["max_wall"] > tail["min_wall"]
            ):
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


def _json(value) -> str:
    try:
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError("Expected JSON-compatible values") from exc


def _one(conn, query, params):
    row = conn.execute(query, params).fetchone()
    if row is None:
        raise NotFound("Unknown record")
    return row


def _record(row) -> dict:
    result = {}
    for key, value in dict(row).items():
        if key.endswith("_json"):
            result[key[:-5]] = json.loads(value) if value is not None else None
        elif key in ("pinned", "is_baseline", "is_latest", "archived", "truncated", "stale_lost"):
            result[key] = bool(value)
        else:
            result[key] = value
    return result


def _project_id(conn, name: str | None) -> str | None:
    if name is None:
        return None
    name = validate_project_name(name)
    conn.execute("INSERT OR IGNORE INTO projects VALUES (?,?,?)", (_id("prj"), name, _time()))
    return _one(conn, "SELECT id FROM projects WHERE name=?", (name,))[0]


def _metric(exp) -> dict | None:
    if exp["metric_name"] is not None:
        return {"name": exp["metric_name"], "goal": exp["metric_goal"]}
    return None


def _store_code_blob(conn, text: str, now: str) -> tuple[str, bool]:
    """Compress and deduplicate a text diff blob. Returns (sha256, truncated)."""
    raw = text.encode("utf-8", errors="replace")
    truncated = False
    if len(raw) > MAX_DIFF_BYTES:
        raw = raw[:MAX_DIFF_BYTES].decode("utf-8", errors="ignore").encode("utf-8")
        truncated = True
    digest = hashlib.sha256(raw).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO code_blobs (sha256, content_zstd, byte_size, created_at) VALUES (?,?,?,?)",
        (digest, zstd.compress(raw), len(raw), now),
    )
    return digest, truncated


def _load_code_blob(conn, sha256: str | None) -> str | None:
    if not sha256:
        return None
    row = conn.execute("SELECT content_zstd FROM code_blobs WHERE sha256=?", (sha256,)).fetchone()
    if row is None:
        return None
    return zstd.decompress(row["content_zstd"]).decode("utf-8", errors="replace")


def _normalize_provenance(conn, prov: dict | None, now: str) -> dict:
    if not prov:
        return {}
    out = dict(prov)
    dirty_diff = out.pop("git_dirty_diff", None)
    if isinstance(dirty_diff, str) and dirty_diff.strip():
        digest, _ = _store_code_blob(conn, dirty_diff, now)
        out["git_dirty_diff_sha256"] = digest
    imported = out.get("imported_files")
    if isinstance(imported, list):
        cleaned = sorted({str(p).strip() for p in imported if isinstance(p, str) and p.strip()})
        out["imported_files"] = cleaned[:2000]
    return out


def _effective_slot_status(run_row, max_preempted: int) -> str:
    st = run_row["status"]
    if st == "preempted":
        return "pending" if int(run_row["retry_number"]) < max_preempted else "failed"
    if st == "oom":
        return "failed"
    return st


def _progress(conn, exp, max_preempted: int = 5) -> dict:
    rows = conn.execute(
        """SELECT r.status, r.retry_number, r.archived, r.objective_value
           FROM experiment_method_seeds ems
           JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed AND r.is_latest=1
           WHERE ems.experiment_id=?""",
        (exp["id"],),
    ).fetchall()
    counts = dict.fromkeys(("pending", "running", "completed", "failed"), 0)
    archived_count = 0
    best: float | None = None
    goal = exp["metric_goal"]
    for row in rows:
        if row["archived"]:
            archived_count += 1
            continue
        eff = _effective_slot_status(row, max_preempted)
        counts[eff] = counts.get(eff, 0) + 1
        if eff == "completed" and row["objective_value"] is not None:
            val = float(row["objective_value"])
            if best is None or (val < best if goal == "minimize" else val > best):
                best = val
    return {
        "progress": counts,
        "run_count": sum(counts.values()),
        "archived_run_count": archived_count,
        "best_metric": best,
    }


def _experiment_summary(conn, row, max_preempted: int = 5) -> dict:
    exp = _record(row)
    exp.update(_progress(conn, row, max_preempted), metric=_metric(exp))
    return exp


def _run_scopes(conn, method_id: str, seed: int, run_id: str, project: str) -> list[dict]:
    exp_rows = conn.execute(
        """SELECT ems.experiment_id, p.name AS project
           FROM experiment_method_seeds ems
           JOIN experiments e ON e.id=ems.experiment_id
           JOIN projects p ON p.id=e.project_id
           WHERE ems.method_id=? AND ems.seed=?""",
        (method_id, seed),
    ).fetchall()
    if not exp_rows:
        return [dict(project=project, method_id=method_id, run_id=run_id)]
    return [
        dict(project=r["project"], experiment_id=r["experiment_id"], method_id=method_id, run_id=run_id)
        for r in exp_rows
    ]


def _status_events(events: list, scopes: list[dict], status: str) -> None:
    for scope in scopes:
        events.append(("run_status", dict(scope, status=status)))
        events.append(("dev_updated" if "dev_run_id" in scope else "experiment_updated", scope))


def _update_experiment_status(conn, eid: str, now: str, max_preempted: int = 5) -> str:
    rows = conn.execute(
        """SELECT r.status, r.retry_number
           FROM experiment_method_seeds ems
           JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed AND r.is_latest=1
           WHERE ems.experiment_id=? AND r.archived=0""",
        (eid,),
    ).fetchall()
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[_effective_slot_status(r, max_preempted)] += 1
    if counts["running"]:
        exp_status = "running"
    elif counts["pending"]:
        exp_status = "running" if (counts["completed"] or counts["failed"]) else "pending"
    elif counts["failed"]:
        exp_status = "failed"
    elif counts["completed"]:
        exp_status = "completed"
    else:
        exp_status = "pending"
    conn.execute("UPDATE experiments SET status=?,updated_at=? WHERE id=?", (exp_status, now, eid))
    return exp_status


def _sweep_varying_keys(sweep_spec: dict | None) -> set[str]:
    if not isinstance(sweep_spec, dict):
        return set()
    keys: set[str] = set()
    for field in ("factors", "space"):
        mapping = sweep_spec.get(field)
        if isinstance(mapping, dict):
            keys.update(str(k) for k in mapping)
    return keys


def _experiment_varying_keys(sweep_spec: dict | None, configs: list[dict]) -> list[str]:
    return sorted(set(compute_varying_keys(configs)) | _sweep_varying_keys(sweep_spec))


def _recompute_experiment_varying(conn, eid: str) -> list[str]:
    exp_row = conn.execute("SELECT sweep_spec_json FROM experiments WHERE id=?", (eid,)).fetchone()
    sweep_spec = json.loads(exp_row["sweep_spec_json"] or "{}") if exp_row else {}
    rows = conn.execute(
        """SELECT m.resolved_kwargs_json
           FROM experiment_methods em
           JOIN methods m ON m.id=em.method_id
           WHERE em.experiment_id=?
           ORDER BY em.position""",
        (eid,),
    ).fetchall()
    configs = [json.loads(r["resolved_kwargs_json"]) for r in rows]
    varying = _experiment_varying_keys(sweep_spec, configs)
    conn.execute(
        "UPDATE experiments SET varying_keys_json=? WHERE id=?",
        (_json(varying), eid),
    )
    return varying


def _unacked_events(conn, kind: str, run_id: str, stream_id: str, events: list) -> list:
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


def _record_code_diff(
    conn,
    *,
    scope_kind: str,
    scope_id: str,
    base_method_id: str | None = None,
    target_method_id: str | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    changed_files: list[dict] | None = None,
    diff_text: str | None = None,
    truncated: bool = False,
    now: str | None = None,
) -> str:
    now = now or _time()
    did = _id("diff")
    blob_sha = None
    if isinstance(diff_text, str) and diff_text:
        blob_sha, clipped = _store_code_blob(conn, diff_text, now)
        truncated = bool(truncated or clipped)
    files_clean: list[dict] = []
    for item in changed_files or []:
        if isinstance(item, dict) and item.get("path"):
            files_clean.append(
                {
                    "path": str(item["path"]),
                    "status": str(item.get("status", "M")),
                    "imported_by_base": bool(item.get("imported_by_base", False)),
                }
            )
    conn.execute(
        """INSERT INTO code_diffs
           (id, scope_kind, scope_id, base_method_id, target_method_id, base_sha, head_sha,
            changed_files_json, diff_blob_sha256, truncated, reviewed_at, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,NULL,?)""",
        (
            did,
            scope_kind,
            scope_id,
            base_method_id,
            target_method_id,
            base_sha,
            head_sha,
            _json(files_clean),
            blob_sha,
            int(truncated),
            now,
        ),
    )
    return did


def _stage_v2_tables(conn: sqlite3.Connection, tables: set[str]) -> None:
    """Begin the migration transaction and stage the new tables through metric_chunks_v2."""
    if "methods" in tables:
        # Older builds committed each statement. A failed rename left metric_chunks_v2
        # populated and a subsequent startup may have created an empty metric_chunks.
        conn.execute("BEGIN IMMEDIATE")
        required = {
            "projects", "experiments", "trials", "attempts", "dev_runs", "ingest_streams",
            "runs", "experiment_methods", "experiment_method_seeds", "metric_chunks_v2",
        }
        sweep_cols = {row["name"] for row in conn.execute("PRAGMA table_info(sweep_observations)")}
        chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(metric_chunks_v2)")}
        if (
            not required <= tables
            or not {"method_id", "run_id"} <= sweep_cols
            or not {"run_kind", "run_id", "metric_key", "chunk_seq", "payload_zstd"} <= chunk_cols
        ):
            raise RuntimeError("Unrecognized partial v1->v2 migration. Database left unchanged.")
        if "metric_chunks" in tables and conn.execute(
            "SELECT 1 FROM metric_chunks LIMIT 1"
        ).fetchone():
            raise RuntimeError("Cannot safely merge metric_chunks and metric_chunks_v2 during migration.")
    else:
        now = _time()
        # executescript commits any pending transaction, so BEGIN belongs inside the script.
        conn.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE methods (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects,
                name TEXT,
                entrypoint TEXT NOT NULL,
                resolved_kwargs_json TEXT NOT NULL,
                seed_kwarg TEXT,
                config_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE experiment_methods (
                experiment_id TEXT NOT NULL REFERENCES experiments,
                method_id TEXT NOT NULL REFERENCES methods,
                position INTEGER NOT NULL,
                label TEXT,
                is_baseline INTEGER NOT NULL DEFAULT 0,
                oat_factor TEXT,
                carried_from_experiment_id TEXT REFERENCES experiments,
                created_at TEXT NOT NULL,
                PRIMARY KEY (experiment_id, method_id),
                UNIQUE (experiment_id, position)
            );
            CREATE TABLE experiment_method_seeds (
                experiment_id TEXT NOT NULL REFERENCES experiments,
                method_id TEXT NOT NULL REFERENCES methods,
                seed INTEGER NOT NULL,
                slot_index INTEGER NOT NULL,
                added_at TEXT NOT NULL,
                PRIMARY KEY (experiment_id, method_id, seed),
                UNIQUE (experiment_id, slot_index),
                FOREIGN KEY (experiment_id, method_id) REFERENCES experiment_methods(experiment_id, method_id)
            );
            CREATE TABLE runs (
                id TEXT PRIMARY KEY,
                method_id TEXT NOT NULL REFERENCES methods,
                seed INTEGER NOT NULL,
                retry_number INTEGER NOT NULL DEFAULT 1,
                is_latest INTEGER NOT NULL DEFAULT 1,
                seed_batch INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0,
                worker_id TEXT,
                lease_expires_at TEXT,
                exit_code INTEGER,
                stderr_tail TEXT,
                provenance_json TEXT NOT NULL DEFAULT '{}',
                summary_json TEXT NOT NULL DEFAULT '{}',
                objective_value REAL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE (method_id, seed, retry_number)
            );
            CREATE TABLE code_blobs (
                sha256 TEXT PRIMARY KEY,
                content_zstd BLOB NOT NULL,
                byte_size INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE code_diffs (
                id TEXT PRIMARY KEY,
                scope_kind TEXT NOT NULL CHECK(scope_kind IN ('method', 'experiment')),
                scope_id TEXT NOT NULL,
                base_method_id TEXT REFERENCES methods,
                target_method_id TEXT REFERENCES methods,
                base_sha TEXT,
                head_sha TEXT,
                changed_files_json TEXT NOT NULL DEFAULT '[]',
                diff_blob_sha256 TEXT REFERENCES code_blobs,
                truncated INTEGER NOT NULL DEFAULT 0,
                reviewed_at TEXT,
                created_at TEXT NOT NULL
            );
            """
        )

        # 1. arms -> methods + experiment_methods (preserving arm.id as method.id)
        arms = conn.execute(
            """SELECT a.*, e.project_id, e.entrypoint, e.seed_kwarg, e.created_at, e.updated_at
               FROM arms a JOIN experiments e ON e.id=a.experiment_id"""
        ).fetchall()
        for arm in arms:
            resolved = json.loads(arm["resolved_kwargs_json"] or "{}")
            cfg_hash = canonical_config_hash(
                arm["entrypoint"] or "", resolved, arm["seed_kwarg"]
            )
            created = arm["created_at"] or now
            updated = arm["updated_at"] or created
            conn.execute(
                """INSERT INTO methods
                   (id, project_id, name, entrypoint, resolved_kwargs_json, seed_kwarg,
                    config_hash, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    arm["id"],
                    arm["project_id"],
                    arm["label"],
                    arm["entrypoint"] or "",
                    arm["resolved_kwargs_json"] or "{}",
                    arm["seed_kwarg"],
                    cfg_hash,
                    created,
                    updated,
                ),
            )
            conn.execute(
                """INSERT INTO experiment_methods
                   (experiment_id, method_id, position, label, is_baseline, oat_factor,
                    carried_from_experiment_id, created_at)
                   VALUES (?,?,?,?,?,?,NULL,?)""",
                (
                    arm["experiment_id"],
                    arm["id"],
                    arm["arm_index"],
                    arm["label"],
                    int(bool(arm["is_baseline"])),
                    arm["oat_factor"],
                    created,
                ),
            )

        # 2. trials + attempts -> experiment_method_seeds + runs (preserving attempt.id as run.id)
        trials = conn.execute(
            """SELECT t.*, e.created_at AS exp_created_at, e.updated_at AS exp_updated_at
               FROM trials t JOIN experiments e ON e.id=t.experiment_id
               ORDER BY t.experiment_id, t.trial_index"""
        ).fetchall()
        attempts_by_trial: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for att in conn.execute("SELECT * FROM attempts ORDER BY trial_id, attempt_number"):
            attempts_by_trial[att["trial_id"]].append(att)

        for trial in trials:
            created = trial["exp_created_at"] or now
            updated = trial["exp_updated_at"] or created
            conn.execute(
                """INSERT INTO experiment_method_seeds
                   (experiment_id, method_id, seed, slot_index, added_at)
                   VALUES (?,?,?,?,?)""",
                (
                    trial["experiment_id"],
                    trial["arm_id"],
                    trial["seed"],
                    trial["trial_index"],
                    created,
                ),
            )
            atts = attempts_by_trial.get(trial["id"], [])
            if atts:
                latest_id = trial["latest_attempt_id"] or atts[-1]["id"]
                for att in atts:
                    is_latest = 1 if att["id"] == latest_id else 0
                    conn.execute(
                        """INSERT INTO runs
                           (id, method_id, seed, retry_number, is_latest, seed_batch, status,
                            archived, worker_id, lease_expires_at, exit_code, stderr_tail,
                            provenance_json, summary_json, objective_value,
                            created_at, started_at, finished_at, updated_at)
                           VALUES (?,?,?,?,?,0,?,0,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            att["id"],
                            trial["arm_id"],
                            trial["seed"],
                            att["attempt_number"],
                            is_latest,
                            att["status"],
                            att["worker_id"],
                            att["lease_expires_at"],
                            att["exit_code"],
                            att["stderr_tail"],
                            att["provenance_json"] or "{}",
                            att["summary_json"] or "{}",
                            trial["objective_value"] if is_latest else None,
                            att["started_at"] or created,
                            att["started_at"],
                            att["finished_at"],
                            att["updated_at"] or updated,
                        ),
                    )
            else:
                conn.execute(
                    """INSERT INTO runs
                       (id, method_id, seed, retry_number, is_latest, seed_batch, status,
                        archived, provenance_json, summary_json, objective_value,
                        created_at, updated_at)
                       VALUES (?,?,?,1,1,0,?,0,'{}',?,?,?,?)""",
                    (
                        _id("run"),
                        trial["arm_id"],
                        trial["seed"],
                        trial["status"] or "pending",
                        trial["summary_json"] or "{}",
                        trial["objective_value"],
                        created,
                        updated,
                    ),
                )

        # 3. Rebuild sweep_observations pointing to methods + runs
        conn.execute(
            """CREATE TABLE sweep_observations_v2 (
                id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL REFERENCES experiments,
                method_id TEXT NOT NULL REFERENCES methods,
                params_json TEXT,
                objective REAL,
                status TEXT,
                rng_seed INTEGER,
                created_at TEXT,
                run_id TEXT NOT NULL REFERENCES runs,
                UNIQUE (experiment_id, run_id)
            )"""
        )
        conn.execute(
            """INSERT INTO sweep_observations_v2
               (id, experiment_id, method_id, params_json, objective, status, rng_seed, created_at, run_id)
               SELECT id, experiment_id, arm_id, params_json, objective, status, rng_seed, created_at, attempt_id
               FROM sweep_observations
               WHERE attempt_id IS NOT NULL"""
        )
        conn.execute("DROP TABLE sweep_observations")
        conn.execute("ALTER TABLE sweep_observations_v2 RENAME TO sweep_observations")

        # 4. Rewrite metric_chunks, eval_samples, ingest_streams run_kind 'attempt' -> 'run'
        conn.execute(
            """CREATE TABLE metric_chunks_v2 (
                id INTEGER PRIMARY KEY, run_kind TEXT NOT NULL CHECK(run_kind IN ('run','dev')),
                run_id TEXT NOT NULL, metric_key TEXT NOT NULL, chunk_seq INTEGER NOT NULL, count INTEGER,
                min_step REAL, max_step REAL, min_wall REAL, max_wall REAL, payload_zstd BLOB NOT NULL,
                UNIQUE(run_kind,run_id,metric_key,chunk_seq)
            )"""
        )
        conn.execute(
            """INSERT INTO metric_chunks_v2
               (id, run_kind, run_id, metric_key, chunk_seq, count, min_step, max_step,
                min_wall, max_wall, payload_zstd)
               SELECT id, CASE WHEN run_kind='attempt' THEN 'run' ELSE run_kind END,
                      run_id, metric_key, chunk_seq, count, min_step, max_step,
                      min_wall, max_wall, payload_zstd
               FROM metric_chunks"""
        )


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Atomically migrate a v0.1 database (arms/trials/attempts) to v0.2 (methods/runs)."""
    tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "arms" not in tables:
        return

    # PRAGMA foreign_keys MUST be toggled outside a transaction in SQLite.
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        _stage_v2_tables(conn, tables)
        # SQLite validates triggers on ALTER TABLE. _SCHEMA restores this trigger after migration.
        conn.execute("DROP TRIGGER IF EXISTS delete_dev_chunks")
        conn.execute("DROP TABLE IF EXISTS metric_chunks")
        conn.execute("ALTER TABLE metric_chunks_v2 RENAME TO metric_chunks")

        conn.execute(
            """CREATE TABLE eval_samples_v2 (
                id INTEGER PRIMARY KEY,
                run_kind TEXT NOT NULL CHECK(run_kind IN ('run','dev')),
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
            )"""
        )
        # Early v0.1 databases did not yet store eval samples.
        if "eval_samples" in tables:
            conn.execute(
                """INSERT INTO eval_samples_v2
                   (id, run_kind, run_id, metric_key, step, wall_time, n, mean, std,
                    is_binary, k, paired_items, scores_zstd, item_ids_zstd)
                   SELECT id, CASE WHEN run_kind='attempt' THEN 'run' ELSE run_kind END,
                          run_id, metric_key, step, wall_time, n, mean, std,
                          is_binary, k, paired_items, scores_zstd, item_ids_zstd
                   FROM eval_samples"""
            )
            conn.execute("DROP TABLE eval_samples")
        conn.execute("ALTER TABLE eval_samples_v2 RENAME TO eval_samples")

        conn.execute(
            """UPDATE ingest_streams SET run_kind='run' WHERE run_kind='attempt'"""
        )

        # 5. Drop legacy tables
        conn.execute("DROP TABLE attempts")
        conn.execute("DROP TABLE trials")
        conn.execute("DROP TABLE arms")
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"Foreign key violations after v1->v2 migration: {violations[:5]}")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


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

        _migrate_v1_to_v2(conn)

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
                grace = _time(DEFAULT_LEASE_SECONDS)
                conn.execute(
                    "UPDATE runs SET lease_expires_at=? WHERE status='running' AND lease_expires_at<?",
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
    def transaction(self, *, write: bool = False):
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
        events: list = []
        with self.transaction(write=True) as conn:
            yield conn, events
        if self.broker:
            for event, data in events:
                self.broker.publish(event, data)

    def _can_resume(self, row) -> bool:
        if not row["is_latest"] or row["archived"]:
            return False
        if row["status"] == "running":
            return True
        if row["status"] == "preempted" and int(row["retry_number"]) < self.max_preempted_attempts:
            return True
        return False

    def _resolve_method_ref(
        self, conn, project_id: str, ref: MethodRef
    ) -> tuple[sqlite3.Row, str | None]:
        """Resolve a MethodRef within project_id to (method_row, source_experiment_id)."""
        if ref.experiment is None:
            if not ref.method:
                raise ValueError("Method reference requires 'method' or 'experiment'.")
            row = conn.execute("SELECT * FROM methods WHERE id=?", (ref.method,)).fetchone()
            if row is None:
                raise NotFound(f"Unknown method '{ref.method}'")
            if row["project_id"] != project_id:
                raise ValueError(f"Method '{ref.method}' belongs to a different project.")
            return row, None

        exp_row = conn.execute(
            "SELECT * FROM experiments WHERE id=? AND project_id=?",
            (ref.experiment, project_id),
        ).fetchone()
        if exp_row is None:
            exp_row = conn.execute(
                """SELECT * FROM experiments WHERE name=? AND project_id=?
                   ORDER BY created_at DESC LIMIT 1""",
                (ref.experiment, project_id),
            ).fetchone()
        if exp_row is None:
            raise NotFound(f"Unknown source experiment '{ref.experiment}' in this project")

        attached = conn.execute(
            """SELECT m.*, em.label, em.is_baseline
               FROM experiment_methods em
               JOIN methods m ON m.id=em.method_id
               WHERE em.experiment_id=?
               ORDER BY em.position""",
            (exp_row["id"],),
        ).fetchall()
        if not attached:
            raise NotFound(f"Experiment '{ref.experiment}' has no methods")

        if ref.method is None:
            baselines = [r for r in attached if r["is_baseline"]]
            if len(baselines) == 1:
                return baselines[0], exp_row["id"]
            if len(attached) == 1:
                return attached[0], exp_row["id"]
            raise ValueError(
                f"Experiment '{ref.experiment}' has {len(attached)} methods and no baseline; "
                "specify method ID or label in baseline_from."
            )

        target = ref.method.strip()
        for r in attached:
            if r["id"] == target:
                return r, exp_row["id"]
        for r in attached:
            if r["label"] == target:
                return r, exp_row["id"]
        if target.lower() == "baseline":
            baselines = [r for r in attached if r["is_baseline"]]
            if baselines:
                return baselines[0], exp_row["id"]
        raise NotFound(f"Method '{target}' not found in experiment '{ref.experiment}'")

    def resolve_method_ref_info(
        self, project_name: str, *, experiment: str | None = None, method: str | None = None
    ) -> dict:
        """Resolve a MethodRef and return provenance (git_sha, imported_files) for client-side git diff."""
        with self.transaction() as conn:
            prow = _one(conn, "SELECT id, name FROM projects WHERE name=?", (project_name,))
            mrow, src_eid = self._resolve_method_ref(
                conn, prow["id"], MethodRef(experiment=experiment, method=method)
            )
            return self._method_brief(conn, mrow, prow["name"], source_experiment_id=src_eid)

    def _method_brief(
        self, conn, mrow, project_name: str, *, source_experiment_id: str | None = None
    ) -> dict:
        runs = conn.execute(
            """SELECT id, seed, status, archived, provenance_json, finished_at, started_at, updated_at
               FROM runs WHERE method_id=? AND is_latest=1 ORDER BY seed""",
            (mrow["id"],),
        ).fetchall()
        latest_sha = None
        latest_ts = None
        imported: set[str] = set()
        gpu_models: set[str] = set()
        seeds: list[int] = []
        completed_seeds: list[int] = []
        archived_count = 0
        for r in runs:
            if r["archived"]:
                archived_count += 1
                continue
            seeds.append(int(r["seed"]))
            if r["status"] == "completed":
                completed_seeds.append(int(r["seed"]))
            prov = json.loads(r["provenance_json"] or "{}")
            if prov.get("gpu_model"):
                gpu_models.add(str(prov["gpu_model"]))
            for p in prov.get("imported_files") or []:
                if isinstance(p, str):
                    imported.add(p)
            sha = prov.get("git_sha")
            ts = _parse_ts(r["finished_at"] or r["started_at"] or r["updated_at"])
            if sha and (latest_ts is None or (ts is not None and ts >= latest_ts)):
                latest_sha = sha
                latest_ts = ts
        out = dict(
            id=mrow["id"],
            project_id=mrow["project_id"],
            project=project_name,
            name=mrow["name"],
            entrypoint=mrow["entrypoint"],
            resolved_kwargs=json.loads(mrow["resolved_kwargs_json"]),
            seed_kwarg=mrow["seed_kwarg"],
            config_hash=mrow["config_hash"],
            created_at=mrow["created_at"],
            updated_at=mrow["updated_at"],
            seeds=seeds,
            completed_seeds=completed_seeds,
            archived_run_count=archived_count,
            latest_git_sha=latest_sha,
            gpu_models=sorted(gpu_models),
            imported_files=sorted(imported),
        )
        if source_experiment_id is not None:
            out["source_experiment_id"] = source_experiment_id
        return out

    def get_method(self, method_id: str) -> dict:
        with self.transaction() as conn:
            row = _one(
                conn,
                """SELECT m.*, p.name AS project
                   FROM methods m JOIN projects p ON p.id=m.project_id
                   WHERE m.id=?""",
                (method_id,),
            )
            brief = self._method_brief(conn, row, row["project"])
            exps = conn.execute(
                """SELECT em.experiment_id, e.name, em.is_baseline, em.label, e.status
                   FROM experiment_methods em
                   JOIN experiments e ON e.id=em.experiment_id
                   WHERE em.method_id=? ORDER BY e.created_at DESC""",
                (method_id,),
            ).fetchall()
            brief["experiments"] = [_record(r) for r in exps]
            brief["runs"] = [
                _record(r)
                for r in conn.execute(
                    "SELECT * FROM runs WHERE method_id=? ORDER BY seed, retry_number",
                    (method_id,),
                )
            ]
            return brief

    def list_project_methods(
        self,
        project_name: str,
        *,
        entrypoint: str | None = None,
        experiment_id: str | None = None,
    ) -> list[dict]:
        with self.transaction() as conn:
            prow = _one(conn, "SELECT id, name FROM projects WHERE name=?", (project_name,))
            target_entrypoint = entrypoint
            target_kwargs: dict | None = None
            attached_ids: set[str] = set()
            if experiment_id is not None:
                exp = _one(
                    conn,
                    "SELECT * FROM experiments WHERE id=? AND project_id=?",
                    (experiment_id, prow["id"]),
                )
                target_entrypoint = target_entrypoint or exp["entrypoint"]
                target_kwargs = json.loads(exp["base_kwargs_json"] or "{}")
                attached_ids = {
                    r["method_id"]
                    for r in conn.execute(
                        "SELECT method_id FROM experiment_methods WHERE experiment_id=?",
                        (experiment_id,),
                    )
                }

            method_rows = conn.execute(
                "SELECT * FROM methods WHERE project_id=? ORDER BY created_at DESC",
                (prow["id"],),
            ).fetchall()
            exp_links: dict[str, list[dict]] = defaultdict(list)
            for link in conn.execute(
                """SELECT em.method_id, em.experiment_id, e.name, em.is_baseline, em.label
                   FROM experiment_methods em
                   JOIN experiments e ON e.id=em.experiment_id
                   WHERE e.project_id=?
                   ORDER BY e.created_at DESC""",
                (prow["id"],),
            ):
                exp_links[link["method_id"]].append(
                    dict(
                        experiment_id=link["experiment_id"],
                        name=link["name"],
                        is_baseline=bool(link["is_baseline"]),
                        label=link["label"],
                    )
                )

            out: list[dict] = []
            for mrow in method_rows:
                item = self._method_brief(conn, mrow, prow["name"])
                item["experiments"] = exp_links[mrow["id"]]
                item["attached"] = mrow["id"] in attached_ids
                score = 0.0
                if target_entrypoint and mrow["entrypoint"] == target_entrypoint:
                    score += 1.0
                if target_kwargs is not None:
                    mkw = item["resolved_kwargs"]
                    union = set(target_kwargs) | set(mkw)
                    if union:
                        shared = sum(
                            1 for k in set(target_kwargs) & set(mkw) if target_kwargs[k] == mkw[k]
                        )
                        score += shared / len(union)
                item["suggestion_score"] = round(score, 3)
                out.append(item)

            if experiment_id is not None or entrypoint is not None:
                out.sort(
                    key=lambda m: (
                        1 if m["attached"] else 0,
                        -m["suggestion_score"],
                        -len(m["completed_seeds"]),
                    )
                )
            return out

    def _queue_seeds_for_method(
        self,
        conn,
        *,
        experiment_id: str | None,
        method_id: str,
        seeds: list[int],
        now: str,
        next_slot_index: int | None = None,
    ) -> tuple[int, int, list[int]]:
        """Attach seeds to experiment_method_seeds (if experiment_id given) and queue missing Runs.

        Returns (queued_count, reused_count, assigned_slot_indices).
        """
        existing_max_batch = conn.execute(
            "SELECT max(seed_batch) FROM runs WHERE method_id=?", (method_id,)
        ).fetchone()[0]
        batch_for_new = 0 if existing_max_batch is None else int(existing_max_batch) + 1
        slot_cursor = next_slot_index
        if experiment_id is not None and slot_cursor is None:
            max_slot = conn.execute(
                "SELECT coalesce(max(slot_index), -1) FROM experiment_method_seeds WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()[0]
            slot_cursor = int(max_slot) + 1

        queued = 0
        reused = 0
        slots: list[int] = []
        for seed in seeds:
            if experiment_id is not None:
                already_pinned = conn.execute(
                    """SELECT slot_index FROM experiment_method_seeds
                       WHERE experiment_id=? AND method_id=? AND seed=?""",
                    (experiment_id, method_id, seed),
                ).fetchone()
                if already_pinned is None:
                    assert slot_cursor is not None
                    conn.execute(
                        """INSERT INTO experiment_method_seeds
                           (experiment_id, method_id, seed, slot_index, added_at)
                           VALUES (?,?,?,?,?)""",
                        (experiment_id, method_id, seed, slot_cursor, now),
                    )
                    slots.append(slot_cursor)
                    slot_cursor += 1
            existing_run = conn.execute(
                "SELECT id FROM runs WHERE method_id=? AND seed=? AND is_latest=1",
                (method_id, seed),
            ).fetchone()
            if existing_run is not None:
                reused += 1
            else:
                conn.execute(
                    """INSERT INTO runs
                       (id, method_id, seed, retry_number, is_latest, seed_batch, status,
                        archived, provenance_json, summary_json, created_at, updated_at)
                       VALUES (?,?,?,1,1,?,'pending',0,'{}','{}',?,?)""",
                    (_id("run"), method_id, seed, batch_for_new, now, now),
                )
                queued += 1
        return queued, reused, slots

    def create_experiment(
        self,
        raw_yaml: str,
        provenance: dict | None = None,
        code_diffs: list[dict] | None = None,
    ) -> dict:
        spec = parse_experiment_yaml(raw_yaml)
        strategy = build_strategy(spec)
        generated = strategy.ask()
        eid = _id("exp")
        now = _time()
        with self._write() as (conn, events):
            pid = _project_id(conn, spec.project)
            assert pid is not None
            norm_prov = _normalize_provenance(conn, provenance, now)

            carried_baseline: tuple[sqlite3.Row, str | None] | None = None
            if spec.baseline_from is not None:
                carried_baseline = self._resolve_method_ref(conn, pid, spec.baseline_from)

            extra_attached: list[tuple[sqlite3.Row, str | None]] = []
            for ref in spec.attach_methods:
                extra_attached.append(self._resolve_method_ref(conn, pid, ref))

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
                    "[]",
                    _json(list(spec.seeds)),
                    _json(spec.sweep.to_dict()),
                    _json(norm_prov),
                    now,
                    now,
                    spec.seed_kwarg,
                    spec.hypothesis,
                ),
            )

            # Build ordered attachment list: (method_id, label, is_baseline, oat_factor, carried_from_exp_id)
            attached_order: list[tuple[str, str | None, bool, str | None, str | None]] = []
            seen_method_ids: set[str] = set()

            if carried_baseline is not None:
                base_mrow, base_src_eid = carried_baseline
                has_generated_baseline = any(cfg.is_baseline for cfg in generated)
                if not has_generated_baseline:
                    attached_order.append((base_mrow["id"], "baseline", True, None, base_src_eid))
                    seen_method_ids.add(base_mrow["id"])

            for cfg in generated:
                if carried_baseline is not None and cfg.is_baseline:
                    base_mrow, base_src_eid = carried_baseline
                    if base_mrow["id"] not in seen_method_ids:
                        attached_order.append(
                            (base_mrow["id"], "baseline", True, cfg.oat_factor, base_src_eid)
                        )
                        seen_method_ids.add(base_mrow["id"])
                    continue
                mid = _id("mth")
                cfg_hash = canonical_config_hash(
                    spec.entrypoint, cfg.resolved_kwargs, spec.seed_kwarg
                )
                conn.execute(
                    """INSERT INTO methods
                       (id, project_id, name, entrypoint, resolved_kwargs_json, seed_kwarg,
                        config_hash, created_at, updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        mid,
                        pid,
                        cfg.label,
                        spec.entrypoint,
                        _json(cfg.resolved_kwargs),
                        spec.seed_kwarg,
                        cfg_hash,
                        now,
                        now,
                    ),
                )
                attached_order.append((mid, cfg.label, cfg.is_baseline, cfg.oat_factor, None))
                seen_method_ids.add(mid)

            for mrow, src_eid in extra_attached:
                if mrow["id"] in seen_method_ids:
                    continue
                attached_order.append((mrow["id"], mrow["name"], False, None, src_eid))
                seen_method_ids.add(mrow["id"])

            slot_cursor = 0
            queued_total = 0
            reused_total = 0
            for pos, (mid, label, is_base, oat_factor, carried_from) in enumerate(attached_order):
                conn.execute(
                    """INSERT INTO experiment_methods
                       (experiment_id, method_id, position, label, is_baseline, oat_factor,
                        carried_from_experiment_id, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (eid, mid, pos, label, int(is_base), oat_factor, carried_from, now),
                )
                queued, reused, slots = self._queue_seeds_for_method(
                    conn,
                    experiment_id=eid,
                    method_id=mid,
                    seeds=list(spec.seeds),
                    now=now,
                    next_slot_index=slot_cursor,
                )
                slot_cursor += len(slots)
                queued_total += queued
                reused_total += reused

            varying = _recompute_experiment_varying(conn, eid)

            recorded_base_ids: set[str] = set()
            for diff in code_diffs or []:
                if not isinstance(diff, dict):
                    continue
                if diff.get("base_method_id"):
                    recorded_base_ids.add(str(diff["base_method_id"]))
                _record_code_diff(
                    conn,
                    scope_kind="experiment",
                    scope_id=eid,
                    base_method_id=diff.get("base_method_id"),
                    target_method_id=diff.get("target_method_id"),
                    base_sha=diff.get("base_sha"),
                    head_sha=diff.get("head_sha"),
                    changed_files=diff.get("changed_files"),
                    diff_text=diff.get("diff_text"),
                    truncated=bool(diff.get("truncated", False)),
                    now=now,
                )

            # Auto-record lightweight SHA diff if carried-over baseline SHA differs from current provenance
            head_sha = norm_prov.get("git_sha")
            if carried_baseline is not None and head_sha:
                base_id = carried_baseline[0]["id"]
                if base_id not in recorded_base_ids:
                    brief = self._method_brief(conn, carried_baseline[0], spec.project)
                    if brief["latest_git_sha"] and brief["latest_git_sha"] != head_sha:
                        _record_code_diff(
                            conn,
                            scope_kind="experiment",
                            scope_id=eid,
                            base_method_id=base_id,
                            base_sha=brief["latest_git_sha"],
                            head_sha=head_sha,
                            changed_files=[],
                            diff_text=None,
                            now=now,
                        )

            _update_experiment_status(conn, eid, now, self.max_preempted_attempts)
            events.append(("experiment_updated", dict(experiment_id=eid, project=spec.project)))
        return dict(
            experiment_id=eid,
            project=spec.project,
            name=spec.experiment,
            hypothesis=spec.hypothesis,
            sweep_method=spec.sweep.method,
            method_count=len(attached_order),
            run_count=slot_cursor,
            queued_run_count=queued_total,
            reused_run_count=reused_total,
            varying_keys=varying,
        )

    def attach_method_to_experiment(
        self,
        experiment_id: str,
        method_id: str,
        *,
        is_baseline: bool = False,
        label: str | None = None,
        seeds: list[int] | None = None,
        carried_from_experiment_id: str | None = None,
        code_diff: dict | None = None,
    ) -> dict:
        now = _time()
        with self._write() as (conn, events):
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            mrow = _one(conn, "SELECT * FROM methods WHERE id=?", (method_id,))
            if mrow["project_id"] != exp["project_id"]:
                raise ValueError("Method belongs to a different project.")
            existing = conn.execute(
                "SELECT 1 FROM experiment_methods WHERE experiment_id=? AND method_id=?",
                (experiment_id, method_id),
            ).fetchone()
            if existing is not None:
                raise Conflict("Method is already attached to this experiment")

            if is_baseline:
                conn.execute(
                    "UPDATE experiment_methods SET is_baseline=0 WHERE experiment_id=?",
                    (experiment_id,),
                )
            max_pos = conn.execute(
                "SELECT coalesce(max(position), -1) FROM experiment_methods WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()[0]
            pos = int(max_pos) + 1

            # Determine seeds to snapshot (Option B): explicit > method's existing non-archived seeds > exp.seeds
            if seeds is not None:
                if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
                    raise ValueError("'seeds' must be a non-empty list of ints.")
                chosen_seeds = list(dict.fromkeys(seeds))
            else:
                existing_seeds = [
                    int(r["seed"])
                    for r in conn.execute(
                        """SELECT seed FROM runs WHERE method_id=? AND is_latest=1 AND archived=0
                           ORDER BY seed""",
                        (method_id,),
                    )
                ]
                chosen_seeds = existing_seeds or list(json.loads(exp["seeds_json"] or "[0]"))

            # Infer carried_from_experiment_id if omitted (most recent other experiment with this method)
            if carried_from_experiment_id is None:
                src = conn.execute(
                    """SELECT em.experiment_id FROM experiment_methods em
                       JOIN experiments e ON e.id=em.experiment_id
                       WHERE em.method_id=? AND em.experiment_id<>?
                       ORDER BY e.created_at DESC LIMIT 1""",
                    (method_id, experiment_id),
                ).fetchone()
                if src is not None:
                    carried_from_experiment_id = src["experiment_id"]

            conn.execute(
                """INSERT INTO experiment_methods
                   (experiment_id, method_id, position, label, is_baseline, oat_factor,
                    carried_from_experiment_id, created_at)
                   VALUES (?,?,?,?,?,NULL,?,?)""",
                (
                    experiment_id,
                    method_id,
                    pos,
                    label if label is not None else mrow["name"],
                    int(is_baseline),
                    carried_from_experiment_id,
                    now,
                ),
            )
            queued, reused, slots = self._queue_seeds_for_method(
                conn,
                experiment_id=experiment_id,
                method_id=method_id,
                seeds=chosen_seeds,
                now=now,
            )
            _recompute_experiment_varying(conn, experiment_id)

            if code_diff:
                _record_code_diff(
                    conn,
                    scope_kind="experiment",
                    scope_id=experiment_id,
                    base_method_id=method_id,
                    base_sha=code_diff.get("base_sha"),
                    head_sha=code_diff.get("head_sha"),
                    changed_files=code_diff.get("changed_files"),
                    diff_text=code_diff.get("diff_text"),
                    truncated=bool(code_diff.get("truncated", False)),
                    now=now,
                )
            else:
                # Auto-record a lightweight SHA diff record if SHAs differ across attached methods
                # so the user can inspect and "Mark compatible" even after a Web UI attach.
                self._maybe_record_sha_diff(conn, experiment_id, method_id, now)

            _update_experiment_status(conn, experiment_id, now, self.max_preempted_attempts)
            events.append(
                ("experiment_updated", dict(experiment_id=experiment_id, project=exp["project"]))
            )
        return dict(
            experiment_id=experiment_id,
            method_id=method_id,
            pinned_seeds=chosen_seeds,
            queued_run_count=queued,
            reused_run_count=reused,
            slot_indices=slots,
        )

    def _maybe_record_sha_diff(self, conn, experiment_id: str, attached_method_id: str, now: str) -> None:
        def _latest_sha(mid: str) -> str | None:
            row = conn.execute(
                """SELECT provenance_json FROM runs
                   WHERE method_id=? AND is_latest=1 AND archived=0
                   ORDER BY coalesce(finished_at, started_at, updated_at) DESC LIMIT 1""",
                (mid,),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["provenance_json"] or "{}").get("git_sha")

        attached_sha = _latest_sha(attached_method_id)
        if not attached_sha:
            return
        others = conn.execute(
            "SELECT method_id FROM experiment_methods WHERE experiment_id=? AND method_id<>?",
            (experiment_id, attached_method_id),
        ).fetchall()
        for other in others:
            other_sha = _latest_sha(other["method_id"])
            if other_sha and other_sha != attached_sha:
                _record_code_diff(
                    conn,
                    scope_kind="experiment",
                    scope_id=experiment_id,
                    base_method_id=attached_method_id,
                    target_method_id=other["method_id"],
                    base_sha=attached_sha,
                    head_sha=other_sha,
                    changed_files=[],
                    diff_text=None,
                    now=now,
                )
                return

    def update_experiment_method(
        self,
        experiment_id: str,
        method_id: str,
        *,
        label=_UNSET,
        is_baseline=_UNSET,
    ) -> dict:
        with self._write() as (conn, events):
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            _one(
                conn,
                "SELECT * FROM experiment_methods WHERE experiment_id=? AND method_id=?",
                (experiment_id, method_id),
            )
            updates = []
            params = []
            if label is not _UNSET:
                cleaned = label.strip() if isinstance(label, str) else None
                updates.append("label=?")
                params.append(cleaned or None)
            if is_baseline is not _UNSET:
                if is_baseline:
                    conn.execute(
                        "UPDATE experiment_methods SET is_baseline=0 WHERE experiment_id=?",
                        (experiment_id,),
                    )
                updates.append("is_baseline=?")
                params.append(int(bool(is_baseline)))
            if updates:
                params.extend([experiment_id, method_id])
                conn.execute(
                    f"UPDATE experiment_methods SET {', '.join(updates)} WHERE experiment_id=? AND method_id=?",
                    params,
                )
                conn.execute(
                    "UPDATE experiments SET updated_at=? WHERE id=?", (_time(), experiment_id)
                )
                events.append(
                    ("experiment_updated", dict(experiment_id=experiment_id, project=exp["project"]))
                )
            row = _one(
                conn,
                "SELECT * FROM experiment_methods WHERE experiment_id=? AND method_id=?",
                (experiment_id, method_id),
            )
            return _record(row)

    def add_seeds(
        self,
        target_id: str,
        seeds: list[int],
        *,
        method_selector: str | None = None,
        code_diff: dict | None = None,
    ) -> dict:
        """Add new seed Runs to an Experiment (all or one method) or directly to a Method."""
        if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
            raise ValueError("'seeds' must be a non-empty list of integers.")
        unique_seeds = list(dict.fromkeys(seeds))
        now = _time()
        with self._write() as (conn, events):
            exp_row = conn.execute(_EXPERIMENT + " WHERE e.id=?", (target_id,)).fetchone()
            if exp_row is not None:
                attached = conn.execute(
                    """SELECT em.method_id, em.label, em.is_baseline
                       FROM experiment_methods em
                       WHERE em.experiment_id=?
                       ORDER BY em.position""",
                    (target_id,),
                ).fetchall()
                if not attached:
                    raise NotFound(f"Experiment '{target_id}' has no methods")
                if method_selector is not None:
                    sel = method_selector.strip()
                    matched = [
                        r
                        for r in attached
                        if r["method_id"] == sel
                        or r["label"] == sel
                        or (sel.lower() == "baseline" and r["is_baseline"])
                    ]
                    if not matched:
                        raise NotFound(
                            f"Method '{method_selector}' not found in experiment '{target_id}'"
                        )
                    target_mids = [r["method_id"] for r in matched]
                else:
                    target_mids = [r["method_id"] for r in attached]

                total_queued = 0
                total_reused = 0
                all_slots: list[int] = []
                for mid in target_mids:
                    q, r_cnt, slots = self._queue_seeds_for_method(
                        conn,
                        experiment_id=target_id,
                        method_id=mid,
                        seeds=unique_seeds,
                        now=now,
                    )
                    total_queued += q
                    total_reused += r_cnt
                    all_slots.extend(slots)
                    if code_diff:
                        _record_code_diff(
                            conn,
                            scope_kind="method",
                            scope_id=mid,
                            base_method_id=mid,
                            base_sha=code_diff.get("base_sha"),
                            head_sha=code_diff.get("head_sha"),
                            changed_files=code_diff.get("changed_files"),
                            diff_text=code_diff.get("diff_text"),
                            truncated=bool(code_diff.get("truncated", False)),
                            now=now,
                        )

                # Update experiment seeds_json union for display
                old_seeds = json.loads(exp_row["seeds_json"] or "[]")
                merged_seeds = list(dict.fromkeys([*old_seeds, *unique_seeds]))
                conn.execute(
                    "UPDATE experiments SET seeds_json=?, updated_at=? WHERE id=?",
                    (_json(merged_seeds), now, target_id),
                )
                _update_experiment_status(conn, target_id, now, self.max_preempted_attempts)
                # Notify this experiment + any other experiment sharing these methods (so Pull +N badge updates)
                other_exps = conn.execute(
                    f"""SELECT DISTINCT em.experiment_id, p.name AS project
                        FROM experiment_methods em
                        JOIN experiments e ON e.id=em.experiment_id
                        JOIN projects p ON p.id=e.project_id
                        WHERE em.method_id IN ({','.join('?' for _ in target_mids)})""",
                    tuple(target_mids),
                ).fetchall()
                for oe in other_exps:
                    events.append(
                        (
                            "experiment_updated",
                            dict(experiment_id=oe["experiment_id"], project=oe["project"]),
                        )
                    )
                return dict(
                    target_id=target_id,
                    experiment_id=target_id,
                    method_ids=target_mids,
                    seeds=unique_seeds,
                    added_runs=total_queued,
                    reused_runs=total_reused,
                    run_indices=all_slots,
                )

            # Otherwise target_id is a method_id
            _one(
                conn,
                """SELECT m.*, p.name AS project
                   FROM methods m JOIN projects p ON p.id=m.project_id
                   WHERE m.id=?""",
                (target_id,),
            )
            q, r_cnt, _ = self._queue_seeds_for_method(
                conn,
                experiment_id=None,
                method_id=target_id,
                seeds=unique_seeds,
                now=now,
            )
            if code_diff:
                _record_code_diff(
                    conn,
                    scope_kind="method",
                    scope_id=target_id,
                    base_method_id=target_id,
                    base_sha=code_diff.get("base_sha"),
                    head_sha=code_diff.get("head_sha"),
                    changed_files=code_diff.get("changed_files"),
                    diff_text=code_diff.get("diff_text"),
                    truncated=bool(code_diff.get("truncated", False)),
                    now=now,
                )
            conn.execute("UPDATE methods SET updated_at=? WHERE id=?", (now, target_id))
            # Notify referencing experiments so their Option B "Pull +N seeds" badge updates
            for oe in conn.execute(
                """SELECT em.experiment_id, p.name AS project
                   FROM experiment_methods em
                   JOIN experiments e ON e.id=em.experiment_id
                   JOIN projects p ON p.id=e.project_id
                   WHERE em.method_id=?""",
                (target_id,),
            ):
                events.append(
                    (
                        "experiment_updated",
                        dict(experiment_id=oe["experiment_id"], project=oe["project"]),
                    )
                )
            return dict(
                target_id=target_id,
                experiment_id=None,
                method_ids=[target_id],
                seeds=unique_seeds,
                added_runs=q,
                reused_runs=r_cnt,
                run_indices=[],
            )

    def sync_experiment_method_seeds(
        self, experiment_id: str, method_id: str, *, seeds: list[int] | None = None
    ) -> dict:
        """Option B: pull newer seeds from a shared Method into an Experiment's seed snapshot."""
        now = _time()
        with self._write() as (conn, events):
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            _one(
                conn,
                "SELECT 1 FROM experiment_methods WHERE experiment_id=? AND method_id=?",
                (experiment_id, method_id),
            )
            pinned = {
                int(r["seed"])
                for r in conn.execute(
                    """SELECT seed FROM experiment_method_seeds
                       WHERE experiment_id=? AND method_id=?""",
                    (experiment_id, method_id),
                )
            }
            available = [
                int(r["seed"])
                for r in conn.execute(
                    """SELECT seed FROM runs
                       WHERE method_id=? AND is_latest=1 AND archived=0
                       ORDER BY seed""",
                    (method_id,),
                )
                if int(r["seed"]) not in pinned
            ]
            if seeds is not None:
                allowed = set(seeds)
                to_pull = [s for s in available if s in allowed]
            else:
                to_pull = available

            max_slot = conn.execute(
                "SELECT coalesce(max(slot_index), -1) FROM experiment_method_seeds WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()[0]
            slot_cursor = int(max_slot) + 1
            assigned: list[int] = []
            for seed in to_pull:
                conn.execute(
                    """INSERT INTO experiment_method_seeds
                       (experiment_id, method_id, seed, slot_index, added_at)
                       VALUES (?,?,?,?,?)""",
                    (experiment_id, method_id, seed, slot_cursor, now),
                )
                assigned.append(slot_cursor)
                slot_cursor += 1

            if to_pull:
                old_seeds = json.loads(exp["seeds_json"] or "[]")
                merged_seeds = list(dict.fromkeys([*old_seeds, *to_pull]))
                conn.execute(
                    "UPDATE experiments SET seeds_json=?, updated_at=? WHERE id=?",
                    (_json(merged_seeds), now, experiment_id),
                )
                _update_experiment_status(conn, experiment_id, now, self.max_preempted_attempts)
                events.append(
                    ("experiment_updated", dict(experiment_id=experiment_id, project=exp["project"]))
                )
        return dict(
            experiment_id=experiment_id,
            method_id=method_id,
            pulled_seeds=to_pull,
            slot_indices=assigned,
        )

    def archive_run(self, run_id: str, *, archived: bool = True) -> dict:
        """Archive or restore a single Run."""
        now = _time()
        with self._write() as (conn, events):
            row = _one(conn, _RUN + " WHERE r.id=?", (run_id,))
            conn.execute(
                "UPDATE runs SET archived=?, updated_at=? WHERE id=?",
                (int(bool(archived)), now, run_id),
            )
            scopes = _run_scopes(conn, row["method_id"], row["seed"], run_id, row["project"])
            for scope in scopes:
                if "experiment_id" in scope:
                    _update_experiment_status(
                        conn, scope["experiment_id"], now, self.max_preempted_attempts
                    )
                    events.append(("experiment_updated", scope))
            return _record(_one(conn, _RUN + " WHERE r.id=?", (run_id,)))

    def archive_method_runs(
        self,
        method_id: str,
        *,
        archived: bool = True,
        experiment_id: str | None = None,
        seeds: list[int] | None = None,
    ) -> dict:
        """Archive or restore a collection of Runs belonging to a Method."""
        now = _time()
        with self._write() as (conn, events):
            _one(conn, "SELECT id FROM methods WHERE id=?", (method_id,))
            if seeds is not None:
                target_seeds = [int(s) for s in seeds]
            elif experiment_id is not None:
                target_seeds = [
                    int(r["seed"])
                    for r in conn.execute(
                        """SELECT seed FROM experiment_method_seeds
                           WHERE experiment_id=? AND method_id=?""",
                        (experiment_id, method_id),
                    )
                ]
            else:
                target_seeds = None

            if target_seeds is not None:
                if not target_seeds:
                    return dict(method_id=method_id, archived=bool(archived), updated_count=0)
                placeholders = ",".join("?" for _ in target_seeds)
                cur = conn.execute(
                    f"""UPDATE runs SET archived=?, updated_at=?
                        WHERE method_id=? AND seed IN ({placeholders})""",
                    (int(bool(archived)), now, method_id, *target_seeds),
                )
            else:
                cur = conn.execute(
                    "UPDATE runs SET archived=?, updated_at=? WHERE method_id=?",
                    (int(bool(archived)), now, method_id),
                )
            updated_count = cur.rowcount

            affected_exps = conn.execute(
                """SELECT DISTINCT em.experiment_id, p.name AS project
                   FROM experiment_methods em
                   JOIN experiments e ON e.id=em.experiment_id
                   JOIN projects p ON p.id=e.project_id
                   WHERE em.method_id=?""",
                (method_id,),
            ).fetchall()
            for ae in affected_exps:
                _update_experiment_status(
                    conn, ae["experiment_id"], now, self.max_preempted_attempts
                )
                events.append(
                    (
                        "experiment_updated",
                        dict(experiment_id=ae["experiment_id"], project=ae["project"]),
                    )
                )
        return dict(method_id=method_id, archived=bool(archived), updated_count=updated_count)

    def get_code_diff(self, diff_id: str) -> dict:
        with self.transaction() as conn:
            row = _one(conn, "SELECT * FROM code_diffs WHERE id=?", (diff_id,))
            rec = _record(row)
            rec["diff_text"] = _load_code_blob(conn, row["diff_blob_sha256"])
            return rec

    def get_code_blob(self, sha256: str) -> dict:
        with self.transaction() as conn:
            text = _load_code_blob(conn, sha256)
            if text is None:
                raise NotFound("Unknown code blob")
            return {"sha256": sha256, "content": text}

    def review_code_diff(self, diff_id: str, *, reviewed: bool = True) -> dict:
        now = _time()
        with self._write() as (conn, events):
            row = _one(conn, "SELECT * FROM code_diffs WHERE id=?", (diff_id,))
            reviewed_at = now if reviewed else None
            conn.execute("UPDATE code_diffs SET reviewed_at=? WHERE id=?", (reviewed_at, diff_id))
            if row["scope_kind"] == "experiment":
                exp = conn.execute(_EXPERIMENT + " WHERE e.id=?", (row["scope_id"],)).fetchone()
                if exp:
                    events.append(
                        (
                            "experiment_updated",
                            dict(experiment_id=exp["id"], project=exp["project"]),
                        )
                    )
            else:
                for ae in conn.execute(
                    """SELECT em.experiment_id, p.name AS project
                       FROM experiment_methods em
                       JOIN experiments e ON e.id=em.experiment_id
                       JOIN projects p ON p.id=e.project_id
                       WHERE em.method_id=?""",
                    (row["scope_id"],),
                ):
                    events.append(
                        (
                            "experiment_updated",
                            dict(experiment_id=ae["experiment_id"], project=ae["project"]),
                        )
                    )
            updated = _record(_one(conn, "SELECT * FROM code_diffs WHERE id=?", (diff_id,)))
            updated["diff_text"] = _load_code_blob(conn, row["diff_blob_sha256"])
            return updated

    def review_method_drift(
        self, experiment_id: str, method_id: str, *, reviewed: bool = True
    ) -> dict:
        """Mark all code diffs (or detected SHA drift) for a method in an experiment as reviewed."""
        now = _time()
        with self._write() as (conn, events):
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            _one(
                conn,
                "SELECT 1 FROM experiment_methods WHERE experiment_id=? AND method_id=?",
                (experiment_id, method_id),
            )
            existing = conn.execute(
                """SELECT id FROM code_diffs
                   WHERE (scope_kind='method' AND scope_id=?)
                      OR (scope_kind='experiment' AND scope_id=?
                          AND (base_method_id=? OR target_method_id=? OR (base_method_id IS NULL AND target_method_id IS NULL)))""",
                (method_id, experiment_id, method_id, method_id),
            ).fetchall()
            reviewed_at = now if reviewed else None
            diff_ids = [r["id"] for r in existing]
            if diff_ids:
                placeholders = ",".join("?" for _ in diff_ids)
                conn.execute(
                    f"UPDATE code_diffs SET reviewed_at=? WHERE id IN ({placeholders})",
                    (reviewed_at, *diff_ids),
                )
            elif reviewed:
                # Create an explicit acknowledgement record when drift came purely from runtime SHAs/config/hardware
                did = _record_code_diff(
                    conn,
                    scope_kind="experiment",
                    scope_id=experiment_id,
                    base_method_id=method_id,
                    now=now,
                )
                conn.execute("UPDATE code_diffs SET reviewed_at=? WHERE id=?", (now, did))
                diff_ids = [did]
            events.append(
                ("experiment_updated", dict(experiment_id=experiment_id, project=exp["project"]))
            )
            return dict(
                experiment_id=experiment_id,
                method_id=method_id,
                reviewed=bool(reviewed),
                diff_ids=diff_ids,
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
            return _experiment_summary(
                conn, _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,)), self.max_preempted_attempts
            )

    def _expire(self, conn, events, now: str) -> None:
        expired = conn.execute(
            _RUN + " WHERE r.status='running' AND r.lease_expires_at<?", (now,)
        ).fetchall()
        affected_eids: set[str] = set()
        for row in expired:
            conn.execute(
                "UPDATE runs SET status='preempted', finished_at=?, updated_at=? WHERE id=?",
                (now, now, row["id"]),
            )
            scopes = _run_scopes(conn, row["method_id"], row["seed"], row["id"], row["project"])
            _status_events(events, scopes, "preempted")
            for scope in scopes:
                if "experiment_id" in scope:
                    affected_eids.add(scope["experiment_id"])
        for eid in affected_eids:
            _update_experiment_status(conn, eid, now, self.max_preempted_attempts)

    def lease(
        self,
        experiment_id: str,
        worker_id: str,
        run_index: int | None = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        provenance: dict | None = None,
        started_at: datetime | None = None,
    ) -> dict:
        with self._write() as (conn, events):
            now = _time()
            # Backfills change the run's execution time only, never the lease clock.
            try:
                started = _iso(started_at) if started_at is not None else now
            except OverflowError as exc:
                raise ValueError("started_at is outside the supported UTC range") from exc
            self._expire(conn, events, now)
            exp = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
            requested_status: str | None = None
            if run_index is not None:
                requested = conn.execute(
                    """SELECT r.status, r.retry_number, r.archived
                       FROM experiment_method_seeds ems
                       JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed AND r.is_latest=1
                       WHERE ems.experiment_id=? AND ems.slot_index=?""",
                    (experiment_id, run_index),
                ).fetchone()
                if requested is None:
                    raise NotFound(
                        f"Unknown run_index {run_index} for experiment {experiment_id}"
                    )
                requested_status = (
                    "archived"
                    if requested["archived"]
                    else _effective_slot_status(requested, self.max_preempted_attempts)
                )

            slot = conn.execute(
                """SELECT ems.slot_index, ems.method_id, ems.seed,
                          m.entrypoint, m.resolved_kwargs_json, m.seed_kwarg,
                          r.id AS run_id, r.status AS run_status, r.retry_number, r.seed_batch
                   FROM experiment_method_seeds ems
                   JOIN methods m ON m.id=ems.method_id
                   JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed AND r.is_latest=1
                   WHERE ems.experiment_id=?
                     AND r.archived=0
                     AND (r.status='pending' OR (r.status='preempted' AND r.retry_number<?))
                     AND (? IS NULL OR ems.slot_index=?)
                   ORDER BY ems.slot_index LIMIT 1""",
                (experiment_id, self.max_preempted_attempts, run_index, run_index),
            ).fetchone()

            if slot is None:
                prog = _progress(conn, exp, self.max_preempted_attempts)["progress"]
                reply: dict = dict(
                    leased=False,
                    experiment_done=not (prog["pending"] or prog["running"]),
                    pending_count=prog["pending"],
                    running_count=prog["running"],
                )
                if requested_status is not None:
                    reply["run_status"] = requested_status
                return reply

            norm_prov = _normalize_provenance(conn, provenance, now)
            expires = _time(lease_seconds)

            if slot["run_status"] == "pending":
                run_id = slot["run_id"]
                retry_number = int(slot["retry_number"])
                conn.execute(
                    """UPDATE runs
                       SET status='running', worker_id=?, lease_expires_at=?,
                           provenance_json=?, summary_json='{}', objective_value=NULL,
                           started_at=?, finished_at=NULL, updated_at=?
                       WHERE id=?""",
                    (worker_id, expires, _json(norm_prov), started, now, run_id),
                )
            else:
                # Re-leasing a preempted run creates a new retry Run row
                retry_number = int(slot["retry_number"]) + 1
                run_id = _id("run")
                conn.execute("UPDATE runs SET is_latest=0 WHERE id=?", (slot["run_id"],))
                conn.execute(
                    """INSERT INTO runs
                       (id, method_id, seed, retry_number, is_latest, seed_batch, status,
                        archived, worker_id, lease_expires_at, provenance_json, summary_json,
                        created_at, started_at, updated_at)
                       VALUES (?,?,?,?,1,?,'running',0,?,?,?,'{}',?,?,?)""",
                    (
                        run_id,
                        slot["method_id"],
                        slot["seed"],
                        retry_number,
                        slot["seed_batch"],
                        worker_id,
                        expires,
                        _json(norm_prov),
                        now,
                        started,
                        now,
                    ),
                )

            scopes = _run_scopes(conn, slot["method_id"], slot["seed"], run_id, exp["project"])
            for sc in scopes:
                if "experiment_id" in sc:
                    conn.execute(
                        "UPDATE experiments SET status='running', updated_at=? WHERE id=?",
                        (now, sc["experiment_id"]),
                    )
            _status_events(events, scopes, "running")

            kwargs = json.loads(slot["resolved_kwargs_json"])
            seed_kw = slot["seed_kwarg"]
            if seed_kw is not None:
                kwargs[seed_kw] = slot["seed"]
            return dict(
                leased=True,
                experiment_id=experiment_id,
                project=exp["project"],
                method_id=slot["method_id"],
                run_id=run_id,
                run_index=slot["slot_index"],
                retry_number=retry_number,
                entrypoint=slot["entrypoint"],
                kwargs=kwargs,
                seed=slot["seed"],
                metric=_metric(exp),
                lease_expires_at=expires,
            )

    def heartbeat(
        self, run_id: str, worker_id: str, lease_seconds: int = DEFAULT_LEASE_SECONDS
    ) -> dict:
        with self._write() as (conn, events):
            now = _time()
            row = conn.execute(_RUN + " WHERE r.id=?", (run_id,)).fetchone()
            if row is None or row["worker_id"] != worker_id or not self._can_resume(row):
                raise Conflict("Lease is no longer owned by this worker")
            expires = _time(lease_seconds)
            conn.execute(
                """UPDATE runs SET status='running', finished_at=NULL,
                   lease_expires_at=?, updated_at=? WHERE id=?""",
                (expires, now, run_id),
            )
            scopes = _run_scopes(conn, row["method_id"], row["seed"], run_id, row["project"])
            if row["status"] == "preempted":
                _status_events(events, scopes, "running")
            for sc in scopes:
                if "experiment_id" in sc:
                    conn.execute(
                        "UPDATE experiments SET status='running', updated_at=? WHERE id=? AND status<>'running'",
                        (now, sc["experiment_id"]),
                    )
        return dict(ok=True, lease_expires_at=expires)

    def _finish(
        self,
        conn,
        events,
        row,
        status: str,
        exit_code: int | None = None,
        stderr_tail: str | None = None,
        objective_value: float | None = None,
        finished_at: str | None = None,
    ) -> dict:
        if status not in TERMINAL_STATUSES:
            raise ValueError("Expected a terminal status")
        if not row["is_latest"] or (row["status"] != status and not self._can_resume(row)):
            raise Conflict("Run is superseded or already finished with another status")
        now = _time()
        if row["status"] == status:
            finished_at = row["finished_at"] or finished_at

        # Find referencing experiments for metric_name lookup and sweep_observations
        exp_rows = conn.execute(
            """SELECT e.id, e.metric_name, e.sweep_spec_json, e.varying_keys_json, p.name AS project
               FROM experiment_method_seeds ems
               JOIN experiments e ON e.id=ems.experiment_id
               JOIN projects p ON p.id=e.project_id
               WHERE ems.method_id=? AND ems.seed=?""",
            (row["method_id"], row["seed"]),
        ).fetchall()

        if status == "completed" and row["status"] != status and objective_value is None:
            summary_map = json.loads(row["summary_json"] or "{}")
            for er in exp_rows:
                mname = er["metric_name"]
                if mname and mname in summary_map:
                    val = summary_map[mname]
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        objective_value = float(val)
                        break
        if status != "completed":
            objective_value = None

        conn.execute(
            """UPDATE runs SET status=?, exit_code=coalesce(?,exit_code),
               stderr_tail=coalesce(?,stderr_tail),
               objective_value=CASE WHEN ?='completed' THEN coalesce(?,objective_value) ELSE NULL END,
               finished_at=?, updated_at=?
               WHERE id=?""",
            (
                status,
                exit_code,
                stderr_tail,
                status,
                objective_value,
                finished_at or now,
                now,
                row["id"],
            ),
        )

        slot_status = (
            "completed"
            if status == "completed"
            else (
                "pending"
                if status == "preempted" and int(row["retry_number"]) < self.max_preempted_attempts
                else "failed"
            )
        )

        resolved_kwargs = json.loads(row["resolved_kwargs_json"] or "{}")
        exp_status = "completed"
        for er in exp_rows:
            varying_keys = json.loads(er["varying_keys_json"] or "[]")
            varying_params = {k: resolved_kwargs[k] for k in varying_keys if k in resolved_kwargs}
            rng_seed = json.loads(er["sweep_spec_json"] or "{}").get("rng_seed", 0)
            conn.execute(
                """INSERT INTO sweep_observations
                   (id, experiment_id, method_id, params_json, objective, status, rng_seed, created_at, run_id)
                   VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(experiment_id, run_id) DO UPDATE SET
                     status=excluded.status, objective=coalesce(excluded.objective, objective)""",
                (
                    _id("obs"),
                    er["id"],
                    row["method_id"],
                    _json(varying_params),
                    objective_value,
                    status,
                    rng_seed,
                    now,
                    row["id"],
                ),
            )
            exp_status = _update_experiment_status(
                conn, er["id"], now, self.max_preempted_attempts
            )

        scopes = _run_scopes(conn, row["method_id"], row["seed"], row["id"], row["project"])
        _status_events(events, scopes, status)
        return dict(ok=True, run_status=slot_status, experiment_status=exp_status)

    def complete(
        self,
        run_id: str,
        status: str,
        exit_code: int | None = None,
        stderr_tail: str | None = None,
        objective_value: float | None = None,
    ) -> dict:
        with self._write() as (conn, events):
            row = _one(conn, _RUN + " WHERE r.id=?", (run_id,))
            return self._finish(conn, events, row, status, exit_code, stderr_tail, objective_value)

    def ingest_batch(
        self, run_kind: str, run_id: str, events: list[dict], stream_id: str | None = None
    ) -> dict:
        if run_kind not in ("run", "dev"):
            raise ValueError("Unknown run kind")
        dev = run_kind == "dev"
        with self._write() as (conn, notifications):
            query = _DEV + " WHERE d.id=?" if dev else _RUN + " WHERE r.id=?"
            row = _one(conn, query, (run_id,))
            now = _time()
            if dev:
                conn.execute("UPDATE dev_runs SET last_activity_at=? WHERE id=?", (now, run_id))
            total = len(events)
            if stream_id is not None:
                events = _unacked_events(conn, run_kind, run_id, stream_id, events)
            result = dict(accepted=len(events), skipped=total - len(events), run_id=run_id)
            if not events:
                return result
            points, eval_records, summary, provenance, terminal = _parse_events(events)
            scopes = (
                [dict(project=row["project"], dev_run_id=row["id"])]
                if dev
                else _run_scopes(conn, row["method_id"], row["seed"], run_id, row["project"])
            )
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
                for sc in scopes:
                    notifications.append(
                        ("metrics", dict(sc, run_kind=run_kind, run_id=run_id, keys=notified_keys))
                    )
            merged_summary = _json(json.loads(row["summary_json"] or "{}") | summary)
            norm_prov = _normalize_provenance(conn, provenance, now)
            merged_prov = _json(json.loads(row["provenance_json"] or "{}") | norm_prov)
            finished = now
            if terminal and terminal.get("wall_time") is not None:
                finished = (
                    datetime.fromtimestamp(terminal["wall_time"], timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
            if dev:
                conn.execute(
                    "UPDATE dev_runs SET summary_json=?,provenance_json=? WHERE id=?",
                    (merged_summary, merged_prov, run_id),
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
                    _status_events(notifications, scopes, terminal["status"])
                elif row["status"] == "failed" and row["stale_lost"]:
                    conn.execute(
                        """UPDATE dev_runs SET status='running',stale_lost=0,finished_at=NULL,
                           stderr_tail=CASE WHEN stderr_tail=? THEN NULL ELSE stderr_tail END
                           WHERE id=?""",
                        (_DEV_STALE_MESSAGE, run_id),
                    )
                    _status_events(notifications, scopes, "running")
                else:
                    notifications.append(("dev_updated", scopes[0]))
            else:
                conn.execute(
                    "UPDATE runs SET summary_json=?,provenance_json=?,updated_at=? WHERE id=?",
                    (merged_summary, merged_prov, now, run_id),
                )
                if row["is_latest"]:
                    if terminal and self._can_resume(row):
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
                        if row["status"] == "completed":
                            exp_rows = conn.execute(
                                """SELECT e.id, e.metric_name FROM experiment_method_seeds ems
                                   JOIN experiments e ON e.id=ems.experiment_id
                                   WHERE ems.method_id=? AND ems.seed=?""",
                                (row["method_id"], row["seed"]),
                            ).fetchall()
                            for er in exp_rows:
                                objective = summary.get(er["metric_name"]) if er["metric_name"] else None
                                if isinstance(objective, (float, int)) and not isinstance(
                                    objective, bool
                                ):
                                    conn.execute(
                                        "UPDATE runs SET objective_value=? WHERE id=? AND objective_value IS NULL",
                                        (float(objective), run_id),
                                    )
                                    conn.execute(
                                        """UPDATE sweep_observations SET objective=?
                                           WHERE experiment_id=? AND run_id=? AND objective IS NULL""",
                                        (float(objective), er["id"], run_id),
                                    )
                        for sc in scopes:
                            notifications.append(("experiment_updated", sc))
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
        events.extend(
            ("dev_updated", dict(project=row["project"], dev_run_id=row["id"], deleted=True))
            for row in rows
        )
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
            norm_prov = _normalize_provenance(conn, provenance, now)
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
                    _json(norm_prov),
                    now,
                    now,
                    now,
                    expires,
                ),
            )
            _status_events(events, [dict(project=project, dev_run_id=run_id)], "running")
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
                key: eval_arm_summary([snap]) for (_rid, key), snap in sorted(eval_rows.items())
            }
            return dev

    def update_dev_run(self, dev_run_id, pinned=None, name=None):
        with self._write() as (conn, events):
            row = _one(conn, _DEV + " WHERE d.id=?", (dev_run_id,))
            conn.execute(
                "UPDATE dev_runs SET pinned=coalesce(?,pinned), name=coalesce(?,name) WHERE id=?",
                (pinned, name, dev_run_id),
            )
            events.append(("dev_updated", dict(project=row["project"], dev_run_id=row["id"])))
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
                _status_events(events, [dict(project=row["project"], dev_run_id=row["id"])], "failed")

    def projects(self, project_name=None):
        self._refresh()
        with self.transaction() as conn:
            projects = [
                _record(r)
                for r in conn.execute(
                    """SELECT p.*,
                (SELECT count(*) FROM experiments WHERE project_id=p.id) AS experiment_count,
                (SELECT count(*) FROM methods WHERE project_id=p.id) AS method_count,
                (SELECT count(*) FROM runs r JOIN methods m ON r.method_id=m.id
                 WHERE m.project_id=p.id AND r.status='running' AND r.archived=0) AS active_runs,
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
                _experiment_summary(conn, r, self.max_preempted_attempts)
                for r in conn.execute(
                    _EXPERIMENT + " WHERE p.id=? ORDER BY e.created_at DESC", (project["id"],)
                )
            ]
            return project

    def active(self):
        self._refresh()
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT r.*, p.name AS project,
                          ems.experiment_id, ems.slot_index AS run_index,
                          e.name AS experiment_name
                   FROM runs r
                   JOIN methods m ON m.id=r.method_id
                   JOIN projects p ON p.id=m.project_id
                   LEFT JOIN experiment_method_seeds ems ON ems.method_id=r.method_id AND ems.seed=r.seed
                   LEFT JOIN experiments e ON e.id=ems.experiment_id
                   WHERE r.status='running' AND r.archived=0
                   ORDER BY r.started_at DESC, e.created_at DESC"""
            ).fetchall()
            seen: set[str] = set()
            runs_out = []
            for row in rows:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                runs_out.append(_record(row))
            return dict(
                runs=runs_out,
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

    def update_cluster(self, name: str, *, health_url=_UNSET, poll_interval_seconds=_UNSET):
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
        with self.transaction() as conn:
            registered = [
                _record(r) for r in conn.execute("SELECT name FROM clusters ORDER BY lower(name)")
            ]
            by_lower = {c["name"].lower(): c for c in registered}
            stats: dict[str, dict] = defaultdict(
                lambda: {"running": 0, "last_telemetry_at": None}
            )
            for row in conn.execute(
                """SELECT r.status, r.provenance_json, r.started_at, r.updated_at, r.finished_at
                   FROM runs r WHERE r.status <> 'pending' AND r.archived=0"""
            ):
                prov = json.loads(row["provenance_json"] or "{}")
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
                prov = json.loads(row["provenance_json"] or "{}")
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
            now_dt = datetime.now(timezone.utc)
            now_ts = now_dt.timestamp()
            now_iso = _iso(now_dt)
            cutoff_iso = _iso(now_dt - timedelta(hours=recent_hours))

            registered = [
                _record(r)
                for r in conn.execute("SELECT * FROM clusters ORDER BY lower(name), name")
            ]
            registered_by_lower = {c["name"].lower(): c for c in registered}

            all_time_seen: dict[str, str] = {}
            for row in conn.execute(
                "SELECT provenance_json, updated_at, finished_at, started_at FROM runs WHERE status<>'pending'"
            ):
                cname = _run_cluster_name(
                    json.loads(row["provenance_json"] or "{}"), registered_by_lower
                )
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
                cname = _run_cluster_name(
                    json.loads(row["provenance_json"] or "{}"), registered_by_lower
                )
                seen = _max_iso(
                    all_time_seen.get(cname),
                    row["last_activity_at"],
                    row["finished_at"],
                    row["started_at"],
                )
                if seen:
                    all_time_seen[cname] = seen

            run_rows = conn.execute(
                """SELECT r.*, ems.experiment_id, ems.slot_index AS run_index,
                          em.label AS method_label, em.is_baseline,
                          m.resolved_kwargs_json,
                          e.name AS experiment_name, e.status AS experiment_status,
                          e.sweep_method, e.metric_name, e.metric_goal, e.varying_keys_json,
                          p.name AS project
                   FROM runs r
                   JOIN methods m ON m.id=r.method_id
                   JOIN experiment_method_seeds ems ON ems.method_id=r.method_id AND ems.seed=r.seed
                   JOIN experiment_methods em ON em.experiment_id=ems.experiment_id AND em.method_id=ems.method_id
                   JOIN experiments e ON e.id=ems.experiment_id
                   JOIN projects p ON p.id=e.project_id
                   WHERE r.archived=0
                     AND (r.status='running' OR (r.finished_at IS NOT NULL AND r.finished_at >= ?))
                   ORDER BY CASE WHEN r.status='running' THEN 0 ELSE 1 END,
                            coalesce(r.finished_at, r.started_at) DESC,
                            ems.slot_index ASC""",
                (cutoff_iso,),
            ).fetchall()

            running_exp_ids = {
                row["id"]
                for row in conn.execute("SELECT id FROM experiments WHERE status='running'")
            }
            exp_ids = running_exp_ids | {row["experiment_id"] for row in run_rows}

            exp_summaries: dict[str, dict] = {}
            exp_durations: dict[str, list[float]] = defaultdict(list)
            method_durations: dict[tuple[str, str], list[float]] = defaultdict(list)
            if exp_ids:
                placeholders = ",".join("?" for _ in exp_ids)
                for row in conn.execute(
                    _EXPERIMENT + f" WHERE e.id IN ({placeholders})", tuple(exp_ids)
                ):
                    exp_summaries[row["id"]] = _experiment_summary(
                        conn, row, self.max_preempted_attempts
                    )
                for row in conn.execute(
                    f"""SELECT ems.experiment_id, r.method_id, r.started_at, r.finished_at
                        FROM experiment_method_seeds ems
                        JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed
                        WHERE ems.experiment_id IN ({placeholders})
                          AND r.status='completed' AND r.archived=0
                          AND r.started_at IS NOT NULL AND r.finished_at IS NOT NULL""",
                    tuple(exp_ids),
                ):
                    start_ts = _parse_ts(row["started_at"])
                    end_ts = _parse_ts(row["finished_at"])
                    if start_ts is not None and end_ts is not None and end_ts > start_ts:
                        dur = end_ts - start_ts
                        exp_durations[row["experiment_id"]].append(dur)
                        method_durations[(row["experiment_id"], row["method_id"])].append(dur)

            exp_median_dur = {eid: median(durs) for eid, durs in exp_durations.items() if durs}
            method_median_dur = {
                key: median(durs) for key, durs in method_durations.items() if durs
            }

            runs_by_exp: dict[str, list[dict]] = defaultdict(list)
            for row in run_rows:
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
                    fallback = method_median_dur.get(
                        (rec["experiment_id"], rec["method_id"])
                    ) or exp_median_dur.get(rec["experiment_id"])
                    prog = _run_progress(
                        conn,
                        "run",
                        rec["id"],
                        rec["summary"],
                        rec["resolved_kwargs"],
                        elapsed,
                        fallback,
                    )

                wall_iso = (
                    _iso(datetime.fromtimestamp(prog["last_metric_wall"], timezone.utc))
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
                    and rec["is_latest"]
                ):
                    metric_name, metric_val = rec["metric_name"], float(rec["objective_value"])

                varying_keys = rec["varying_keys"] or []
                varying_kwargs = {
                    k: rec["resolved_kwargs"][k]
                    for k in varying_keys
                    if k in rec["resolved_kwargs"]
                }
                label = rec["method_label"] or format_varying_label(
                    varying_kwargs, is_baseline=rec["is_baseline"]
                )

                runs_by_exp[rec["experiment_id"]].append(
                    dict(
                        id=rec["id"],
                        method_id=rec["method_id"],
                        experiment_id=rec["experiment_id"],
                        experiment_name=rec["experiment_name"],
                        project=rec["project"],
                        method_label=label,
                        varying_kwargs=varying_kwargs,
                        run_index=rec["run_index"],
                        seed=rec["seed"],
                        retry_number=rec["retry_number"],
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
            seen_cluster_runs: dict[str, set[str]] = defaultdict(set)
            unique_running_run_ids: set[str] = set()
            unique_recent_run_ids: set[str] = set()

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
                        running_runs=0,
                        running_dev_runs=0,
                        recently_finished_runs=0,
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
                    unit_dur = (
                        hist_dur
                        if hist_dur is not None
                        else (median(step_implied_durs) if step_implied_durs else None)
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
                    first_on_cluster = r["id"] not in seen_cluster_runs[cname]
                    seen_cluster_runs[cname].add(r["id"])
                    if not r["recently_finished"]:
                        unique_running_run_ids.add(r["id"])
                        ec["running"] += 1
                        ce["running"] += 1
                        if first_on_cluster:
                            slot["running_runs"] += 1
                    else:
                        unique_recent_run_ids.add(r["id"])
                        ce["recently_finished_runs"] += 1
                        if first_on_cluster:
                            slot["recently_finished_runs"] += 1
                        if r["status"] == "completed":
                            ec["completed"] += 1
                        else:
                            ec["failed"] += 1
                            ce["failed"] += 1
                            if first_on_cluster:
                                slot["recently_failed_count"] += 1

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
                        run_count=exp["run_count"],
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
                    -(
                        _parse_ts(e["finished_at"])
                        or _parse_ts(exp_summaries[e["id"]]["updated_at"])
                        or 0.0
                    ),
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
                    _run_progress(
                        conn, "dev", rec["id"], rec["summary"], rec["config"], elapsed, None
                    )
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
                    _iso(datetime.fromtimestamp(prog["last_metric_wall"], timezone.utc))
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
                running_total = slot["running_runs"] + slot["running_dev_runs"]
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
                        running_runs=slot["running_runs"],
                        running_dev_runs=slot["running_dev_runs"],
                        recently_finished_runs=slot["recently_finished_runs"],
                        recently_finished_dev_runs=slot["recently_finished_dev_runs"],
                        recently_failed_count=slot["recently_failed_count"],
                        hosts=sorted(slot["hosts"]),
                        gpu_models=sorted(slot["gpu_models"]),
                        experiments=sorted(
                            slot["experiments"].values(),
                            key=lambda item: (-item["running"], item["experiment_name"].lower()),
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
                running_runs=len(unique_running_run_ids),
                recently_finished_runs=len(unique_recent_run_ids),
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

    def _load_experiment_structure(self, conn, experiment_id: str) -> tuple[dict, list[dict], list[dict]]:
        """Load experiment summary, enriched methods (with Option B seeds & drift), and pinned runs."""
        exp_row = _one(conn, _EXPERIMENT + " WHERE e.id=?", (experiment_id,))
        exp = _experiment_summary(conn, exp_row, self.max_preempted_attempts)

        m_rows = conn.execute(
            """SELECT m.*, em.position, em.label, em.is_baseline, em.oat_factor,
                      em.carried_from_experiment_id, ce.name AS carried_from_experiment_name
               FROM experiment_methods em
               JOIN methods m ON m.id=em.method_id
               LEFT JOIN experiments ce ON ce.id=em.carried_from_experiment_id
               WHERE em.experiment_id=?
               ORDER BY em.position""",
            (experiment_id,),
        ).fetchall()

        seed_rows = conn.execute(
            """SELECT method_id, seed, slot_index
               FROM experiment_method_seeds
               WHERE experiment_id=?
               ORDER BY slot_index""",
            (experiment_id,),
        ).fetchall()
        pinned_by_method: dict[str, list[int]] = defaultdict(list)
        slot_by_method_seed: dict[tuple[str, int], int] = {}
        for sr in seed_rows:
            pinned_by_method[sr["method_id"]].append(int(sr["seed"]))
            slot_by_method_seed[(sr["method_id"], int(sr["seed"]))] = int(sr["slot_index"])

        run_rows = conn.execute(
            """SELECT r.*, ems.slot_index AS run_index
               FROM experiment_method_seeds ems
               JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed
               WHERE ems.experiment_id=?
               ORDER BY ems.slot_index, r.retry_number""",
            (experiment_id,),
        ).fetchall()
        runs = [_record(r) for r in run_rows]
        for r in runs:
            r["effective_status"] = (
                "archived"
                if r["archived"]
                else _effective_slot_status(r, self.max_preempted_attempts)
            )

        # Compute Option B available_new_seeds per method
        method_ids = [r["id"] for r in m_rows]
        available_by_method: dict[str, list[int]] = defaultdict(list)
        if method_ids:
            placeholders = ",".join("?" for _ in method_ids)
            for ar in conn.execute(
                f"""SELECT method_id, seed FROM runs
                    WHERE method_id IN ({placeholders}) AND is_latest=1 AND archived=0
                    ORDER BY seed""",
                tuple(method_ids),
            ):
                mid = ar["method_id"]
                seed = int(ar["seed"])
                if (mid, seed) not in slot_by_method_seed:
                    available_by_method[mid].append(seed)

        # Load relevant code_diffs (experiment-level and method-level)
        diffs_raw: list[dict] = []
        if method_ids:
            placeholders = ",".join("?" for _ in method_ids)
            for dr in conn.execute(
                f"""SELECT * FROM code_diffs
                    WHERE (scope_kind='experiment' AND scope_id=?)
                       OR (scope_kind='method' AND scope_id IN ({placeholders}))
                    ORDER BY created_at DESC""",
                (experiment_id, *method_ids),
            ):
                rec = _record(dr)
                rec["has_patch"] = bool(dr["diff_blob_sha256"])
                diffs_raw.append(rec)

        # Dynamic varying_keys across all attached methods (plus explicit sweep keys)
        resolved_list = [json.loads(r["resolved_kwargs_json"]) for r in m_rows]
        varying_keys = _experiment_varying_keys(exp.get("sweep_spec"), resolved_list)
        exp["varying_keys"] = varying_keys

        # Group runs by method for drift calculation
        runs_by_method: dict[str, list[dict]] = defaultdict(list)
        for r in runs:
            runs_by_method[r["method_id"]].append(r)

        # Aggregate experiment-wide reference/config/hardware sets
        all_kwarg_keys: set[str] = set()
        for cfg in resolved_list:
            all_kwarg_keys.update(cfg.keys())
        base_method_id = next((r["id"] for r in m_rows if r["is_baseline"]), None)

        all_exp_gpus: set[str] = set()
        all_exp_shas: set[str] = set()
        all_exp_envs: set[str] = set()
        method_prov_stats: dict[str, dict] = {}
        for mrow in m_rows:
            mid = mrow["id"]
            m_latest = [r for r in runs_by_method[mid] if r["is_latest"]]
            active_runs = [r for r in m_latest if not r["archived"]]
            inspect_runs = active_runs or m_latest
            shas: list[str] = []
            dirty_blobs: list[str] = []
            gpus: list[str] = []
            envs: list[str] = []
            any_dirty = False
            topped_up = False
            for r in inspect_runs:
                if r["seed_batch"] > 0:
                    topped_up = True
                prov = r["provenance"] or {}
                if prov.get("git_sha") and prov["git_sha"] not in shas:
                    shas.append(prov["git_sha"])
                if prov.get("git_dirty"):
                    any_dirty = True
                if prov.get("git_dirty_diff_sha256") and prov["git_dirty_diff_sha256"] not in dirty_blobs:
                    dirty_blobs.append(prov["git_dirty_diff_sha256"])
                if prov.get("gpu_model") and prov["gpu_model"] not in gpus:
                    gpus.append(prov["gpu_model"])
                if prov.get("env_fingerprint") and prov["env_fingerprint"] not in envs:
                    envs.append(prov["env_fingerprint"])
            all_exp_gpus.update(gpus)
            all_exp_shas.update(shas)
            all_exp_envs.update(envs)
            method_prov_stats[mid] = dict(
                shas=shas,
                any_dirty=any_dirty,
                dirty_blobs=dirty_blobs,
                gpus=gpus,
                envs=envs,
                topped_up=topped_up,
                active_count=len(active_runs),
                archived_count=sum(1 for r in m_latest if r["archived"]),
            )

        base_shas = method_prov_stats.get(base_method_id, {}).get("shas", []) if base_method_id else []
        exp_hardware_drift = len(all_exp_gpus) > 1
        exp["hardware_drift"] = exp_hardware_drift
        exp["gpu_models"] = sorted(all_exp_gpus)
        exp["diffs"] = diffs_raw

        methods_out: list[dict] = []
        for mrow, resolved in zip(m_rows, resolved_list, strict=True):
            mid = mrow["id"]
            st = method_prov_stats[mid]
            varying_kwargs = {k: resolved[k] for k in varying_keys if k in resolved}
            label = mrow["label"] or format_varying_label(
                varying_kwargs, is_baseline=bool(mrow["is_baseline"])
            )
            missing_keys = sorted(all_kwarg_keys - set(resolved.keys()))

            m_diffs = [
                d
                for d in diffs_raw
                if (d["scope_kind"] == "method" and d["scope_id"] == mid)
                or (
                    d["scope_kind"] == "experiment"
                    and (d["base_method_id"] == mid or d["target_method_id"] == mid or (d["base_method_id"] is None and d["target_method_id"] is None))
                )
            ]
            code_intra = len(st["shas"]) > 1 or len(st["dirty_blobs"]) > 1
            code_vs_other = (
                (bool(st["shas"]) and len(all_exp_shas) > 1 and (not base_shas or st["shas"] != base_shas or mid == base_method_id))
                or any(d["scope_kind"] == "experiment" for d in m_diffs)
            )
            hw_drift = len(st["gpus"]) > 1 or (exp_hardware_drift and bool(st["gpus"]))
            env_drift = len(st["envs"]) > 1 or (len(all_exp_envs) > 1 and bool(st["envs"]))
            touched_imported = sorted(
                {
                    f["path"]
                    for d in m_diffs
                    for f in (d.get("changed_files") or [])
                    if f.get("imported_by_base")
                }
            )
            unreviewed_diffs = [d["id"] for d in m_diffs if not d.get("reviewed_at")]
            all_diffs_reviewed = bool(m_diffs) and not unreviewed_diffs
            has_warning = bool(
                code_intra
                or code_vs_other
                or st["any_dirty"]
                or missing_keys
                or hw_drift
                or env_drift
                or st["topped_up"]
            )
            drift = dict(
                has_warning=has_warning,
                reviewed=all_diffs_reviewed,
                code_intra=code_intra,
                code_vs_other=code_vs_other,
                git_shas=st["shas"],
                any_dirty=st["any_dirty"],
                dirty_diff_shas=st["dirty_blobs"],
                config_missing_keys=missing_keys,
                hardware_drift=hw_drift,
                gpu_models=st["gpus"],
                env_drift=env_drift,
                topped_up=st["topped_up"],
                touched_imported_files=touched_imported,
                diff_ids=[d["id"] for d in m_diffs],
                unreviewed_diff_ids=unreviewed_diffs,
                diffs=m_diffs,
            )

            methods_out.append(
                dict(
                    id=mid,
                    project_id=mrow["project_id"],
                    name=mrow["name"],
                    entrypoint=mrow["entrypoint"],
                    position=mrow["position"],
                    label=label,
                    is_baseline=bool(mrow["is_baseline"]),
                    oat_factor=mrow["oat_factor"],
                    carried_from_experiment_id=mrow["carried_from_experiment_id"],
                    carried_from_experiment_name=mrow["carried_from_experiment_name"],
                    varying_kwargs=varying_kwargs,
                    resolved_kwargs=resolved,
                    pinned_seeds=pinned_by_method[mid],
                    available_new_seeds=available_by_method[mid],
                    active_run_count=st["active_count"],
                    archived_run_count=st["archived_count"],
                    all_runs_archived=st["active_count"] == 0 and st["archived_count"] > 0,
                    drift=drift,
                )
            )
        return exp, methods_out, runs

    def experiment(self, experiment_id: str) -> dict:
        with self.transaction() as conn:
            exp, methods, runs = self._load_experiment_structure(conn, experiment_id)
            exp["methods"] = methods
            exp["runs"] = runs
            exp["metric_keys"] = _keys(conn, "run", experiment_id)
            return exp

    def results(
        self,
        experiment_id: str,
        *,
        reference: str | None = None,
        paired: bool = True,
        test: str = "t",
        correction: str = "holm",
        ci_level: float = DEFAULT_CI_LEVEL,
        reduction: str = "last",
        rope: float | None = None,
        scope: str = "auto",
        include_archived: bool = False,
    ) -> dict:
        if reduction not in ("last", "tail_mean"):
            raise ValueError("reduction must be 'last' or 'tail_mean'")
        with self.transaction() as conn:
            exp, methods, all_runs = self._load_experiment_structure(conn, experiment_id)
            method_by_id = {m["id"]: m for m in methods}
            active_methods = [m for m in methods if not m["all_runs_archived"]]
            active_method_ids = [m["id"] for m in active_methods]

            if reference is None:
                baseline = next((m["id"] for m in active_methods if m["is_baseline"]), None)
                reference_method_id = baseline
            elif reference in ("", "none"):
                reference_method_id = None
            else:
                if reference not in method_by_id:
                    raise ValueError(f"Unknown reference method '{reference}'")
                reference_method_id = reference

            # Organize runs by (method_id, seed) -> latest + retries
            runs_by_method_seed: dict[tuple[str, int], list[dict]] = defaultdict(list)
            for r in all_runs:
                runs_by_method_seed[(r["method_id"], int(r["seed"]))].append(r)

            completed_run_ids = [
                r["id"]
                for r in all_runs
                if r["is_latest"] and not r["archived"] and r["status"] == "completed"
            ]
            eval_by_run_key = _latest_eval_samples(conn, "run", completed_run_ids)
            tail_cache: dict[tuple[str, str], float | None] = {}
            if reduction == "tail_mean" and completed_run_ids:
                for rid in completed_run_ids:
                    for key, _ in _metric_counts(conn, "run", rid, None, "experiment"):
                        tail_cache[rid, key] = read_tail_mean(conn, "run", rid, key)

        all_keys: set[str] = set()
        method_seed_values: dict[str, dict[str, dict[int, float]]] = defaultdict(
            lambda: {mid: {} for mid in active_method_ids}
        )
        method_eval_snaps: dict[str, dict[str, list[EvalSnapshot]]] = defaultdict(
            lambda: {mid: [] for mid in active_method_ids}
        )
        method_interim: dict[str, bool] = {}
        method_run_entries: dict[str, list[dict]] = {}

        for m in methods:
            mid = m["id"]
            seed_entries: list[dict] = []
            interim = False
            for seed in m["pinned_seeds"]:
                group = runs_by_method_seed.get((mid, seed), [])
                if not group:
                    continue
                latest = next((r for r in group if r["is_latest"]), group[-1])
                retries = [r for r in group if r["id"] != latest["id"]]
                entry = dict(latest, retries=retries, reduced_values={})
                if not latest["archived"]:
                    eff = latest["effective_status"]
                    if eff in ("pending", "running"):
                        interim = True
                    if latest["status"] == "completed":
                        rid = latest["id"]
                        summary = dict(latest["summary"] or {})
                        if exp["metric_name"] and latest["objective_value"] is not None:
                            summary[exp["metric_name"]] = latest["objective_value"]
                        run_reduced: dict[str, float] = {}
                        run_keys = {
                            k
                            for k, v in summary.items()
                            if not is_system_metric(k)
                            and isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            and math.isfinite(v)
                        }
                        for (erid, ekey), snap in eval_by_run_key.items():
                            if erid == rid and not is_system_metric(ekey):
                                run_keys.add(ekey)
                                if mid in method_eval_snaps[ekey]:
                                    method_eval_snaps[ekey][mid].append(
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
                        for key in run_keys:
                            val: float | None = None
                            if reduction == "tail_mean" and (rid, key) in tail_cache:
                                val = tail_cache[rid, key]
                            if val is None and key in summary:
                                raw = summary[key]
                                if (
                                    isinstance(raw, (int, float))
                                    and not isinstance(raw, bool)
                                    and math.isfinite(raw)
                                ):
                                    val = float(raw)
                            if val is None and (rid, key) in eval_by_run_key:
                                val = eval_by_run_key[rid, key].mean
                            if val is not None:
                                if mid in method_seed_values[key]:
                                    method_seed_values[key][mid][seed] = val
                                run_reduced[key] = val
                                all_keys.add(key)
                        entry["reduced_values"] = run_reduced
                if include_archived or not latest["archived"]:
                    seed_entries.append(entry)
            method_interim[mid] = interim
            method_run_entries[mid] = seed_entries

        metric_keys = sorted(all_keys)
        has_eval_samples = bool(eval_by_run_key)

        comparisons_by_key: dict[str, dict[str, dict]] = {}
        if reference_method_id is not None and reference_method_id in active_method_ids:
            for key in metric_keys:
                goal = (
                    exp["metric_goal"]
                    if key == exp["metric_name"] and exp["metric_goal"]
                    else "maximize"
                )
                comparisons_by_key[key] = compare_arms_to_reference(
                    method_seed_values[key],
                    reference_method_id,
                    arm_eval_snapshots=method_eval_snaps.get(key),
                    arm_interim=method_interim,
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
        for m in methods:
            if m["all_runs_archived"] and not include_archived:
                continue
            mid = m["id"]
            members = method_run_entries[mid]
            n_expected = m["active_run_count"] or len(m["pinned_seeds"])
            metrics_out = {}
            method_cmps = {}
            if not m["all_runs_archived"]:
                for key in metric_keys:
                    svals = method_seed_values[key].get(mid, {})
                    snaps = method_eval_snaps[key].get(mid, [])
                    if svals or snaps:
                        metrics_out[key] = summarize_arm_metric(
                            svals,
                            n_expected=n_expected,
                            ci_level=ci_level,
                            eval_snapshots=snaps,
                            seed_salt=f"{experiment_id}:{mid}:{key}",
                        )
                    if key in comparisons_by_key and mid in comparisons_by_key[key]:
                        method_cmps[key] = comparisons_by_key[key][mid]
            prog = Counter(
                r["effective_status"] for r in members if not r["archived"]
            )
            rows.append(
                dict(
                    method_id=mid,
                    label=m["label"],
                    is_baseline=m["is_baseline"],
                    oat_factor=m["oat_factor"],
                    carried_from_experiment_id=m["carried_from_experiment_id"],
                    carried_from_experiment_name=m["carried_from_experiment_name"],
                    pinned_seeds=m["pinned_seeds"],
                    available_new_seeds=m["available_new_seeds"],
                    active_run_count=m["active_run_count"],
                    archived_run_count=m["archived_run_count"],
                    all_runs_archived=m["all_runs_archived"],
                    drift=m["drift"],
                    runs=members,
                    metrics=metrics_out,
                    comparisons=method_cmps,
                    varying_kwargs=m["varying_kwargs"],
                    resolved_kwargs=m["resolved_kwargs"],
                    progress=prog,
                )
            )

        target = exp["metric_name"]
        headline = None
        if target and target in all_keys:
            any_floor = any(
                bool(
                    ((r["metrics"].get(target) or {}).get("eval") or {}).get(
                        "variance_floor_warning"
                    )
                )
                for r in rows
            )
            if reference_method_id is not None and target in comparisons_by_key:
                cmps = comparisons_by_key[target]
                counts = Counter(c["verdict"] for c in cmps.values())
                better_methods = [
                    (mid, c)
                    for mid, c in cmps.items()
                    if c["verdict"] == "better" and c["delta"] is not None
                ]
                sign = -1.0 if exp["metric_goal"] == "minimize" else 1.0
                best_sig = (
                    max(better_methods, key=lambda item: sign * item[1]["delta"])
                    if better_methods
                    else None
                )
                headline = dict(
                    metric=target,
                    goal=exp["metric_goal"],
                    reference_method_id=reference_method_id,
                    reference_label=method_by_id[reference_method_id]["label"],
                    better=counts["better"],
                    worse=counts["worse"],
                    equivalent=counts["equivalent"],
                    ns=counts["ns"],
                    underpowered=counts["underpowered"],
                    interim=any(method_interim.get(mid, False) for mid in active_method_ids),
                    any_variance_floor_warning=any_floor,
                    best_significant=(
                        dict(
                            method_id=best_sig[0],
                            label=method_by_id[best_sig[0]]["label"],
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
                    reference_method_id=None,
                    reference_label=None,
                    better=0,
                    worse=0,
                    equivalent=0,
                    ns=0,
                    underpowered=0,
                    interim=any(method_interim.get(mid, False) for mid in active_method_ids),
                    any_variance_floor_warning=any_floor,
                    best_significant=None,
                )

        return dict(
            experiment_id=experiment_id,
            metric=exp["metric"],
            varying_keys=exp["varying_keys"],
            metric_keys=metric_keys,
            reference_method_id=reference_method_id,
            has_eval_samples=has_eval_samples,
            archived_run_count=exp["archived_run_count"],
            archived_method_count=sum(1 for m in methods if m["all_runs_archived"]),
            hardware_drift=exp["hardware_drift"],
            gpu_models=exp["gpu_models"],
            params=dict(
                paired=paired,
                test=test,
                correction=correction,
                ci_level=ci_level,
                reduction=reduction,
                rope=rope,
                scope=scope,
                include_archived=include_archived,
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
        include_archived=False,
        ci_level: float = DEFAULT_CI_LEVEL,
        reference_method_id: str | None = None,
        paired: bool = True,
    ):
        if dev_run_id:
            self.prune_expired_dev_runs()
        with self.transaction() as conn:
            hardware_drift = False
            gpu_models: list[str] = []
            if dev_run_id:
                dev = _one(conn, _DEV + " WHERE d.id=?", (dev_run_id,))
                identity = {"dev_run_id": dev_run_id}
                kind = "dev"
                members = [
                    dict(
                        id=dev_run_id,
                        label=dev["name"],
                        started_at=dev["started_at"],
                        method_id=None,
                        seed=None,
                        retry_number=1,
                        archived=False,
                        is_baseline=False,
                        oat_factor=None,
                    )
                ]
            else:
                exp, methods_meta, _ = self._load_experiment_structure(conn, experiment_id)
                label_by_method = {m["id"]: m["label"] for m in methods_meta}
                hardware_drift = exp["hardware_drift"]
                gpu_models = exp["gpu_models"]
                if reference_method_id is not None:
                    if reference_method_id not in label_by_method:
                        raise ValueError(f"Unknown reference method '{reference_method_id}'")
                identity = {"experiment_id": experiment_id}
                kind = "run"
                # In aggregated modes, archived runs are always excluded so means/CIs stay pure.
                allow_archived = include_archived and aggregate == "none"
                rows = conn.execute(
                    """SELECT r.id, r.started_at, r.seed, r.method_id, r.retry_number, r.archived,
                              em.is_baseline, em.oat_factor
                       FROM experiment_method_seeds ems
                       JOIN experiment_methods em
                         ON em.experiment_id=ems.experiment_id AND em.method_id=ems.method_id
                       JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed
                       WHERE ems.experiment_id=?
                         AND (? OR r.archived=0)
                         AND (? OR (r.status IN ('completed','running') AND r.is_latest=1))
                       ORDER BY ems.slot_index, r.retry_number""",
                    (experiment_id, int(allow_archived), int(include_failed)),
                ).fetchall()
                members = [
                    dict(
                        id=r["id"],
                        started_at=r["started_at"],
                        seed=r["seed"],
                        method_id=r["method_id"],
                        retry_number=r["retry_number"],
                        archived=bool(r["archived"]),
                        label=label_by_method[r["method_id"]],
                        is_baseline=bool(r["is_baseline"]),
                        oat_factor=r["oat_factor"],
                    )
                    for r in rows
                ]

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
                        groups[key, member["method_id"]].append((member, count, offset))

            if reference_method_id is not None and aggregate != "none" and not dev_run_id:
                by_key: dict[str, dict[str, list]] = defaultdict(dict)
                for (key, mid), curves in groups.items():
                    by_key[key][mid] = curves
                for key, method_map in by_key.items():
                    ref_curves = method_map.get(reference_method_id)
                    if not ref_curves:
                        continue
                    ref_runs = [
                        (int(m["seed"]), m["id"], count, offset) for m, count, offset in ref_curves
                    ]
                    for mid, curves in method_map.items():
                        if mid == reference_method_id:
                            continue
                        method_runs = [
                            (int(m["seed"]), m["id"], count, offset) for m, count, offset in curves
                        ]
                        xs, ys, lo, hi, n_seeds, n_at_x, paired_used = read_difference_curve(
                            conn,
                            kind,
                            method_runs,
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
                for (key, _mid), curves in groups.items():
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
                reference_method_id=reference_method_id if aggregate != "none" else None,
                hardware_drift=hardware_drift,
                gpu_models=gpu_models,
                metric_keys=sorted(series),
                series=series,
            )

    def export(self, experiment_id, keys=None, include_system=False):
        """Stream tidy records in batches, retaining a consistent read snapshot."""
        with self.transaction() as conn:
            exp, methods, _ = self._load_experiment_structure(conn, experiment_id)
        header = {k: exp[k] for k in ("project", "name", "varying_keys")}
        header["experiment_id"] = experiment_id
        label_by_method = {m["id"]: m["label"] for m in methods}
        return self._export_rows(exp, header, label_by_method, keys, include_system)

    def _export_rows(self, exp, header, label_by_method, keys, include_system):
        yield _json(header)[:-1] + ',"rows":['
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT r.id AS run_id, r.method_id, r.seed, m.resolved_kwargs_json
                   FROM experiment_method_seeds ems
                   JOIN runs r ON r.method_id=ems.method_id AND r.seed=ems.seed AND r.is_latest=1
                   JOIN methods m ON m.id=ems.method_id
                   WHERE ems.experiment_id=?
                     AND r.archived=0
                     AND r.status IN ('completed','running')
                   ORDER BY ems.slot_index""",
                (exp["id"],),
            )
            separator = ""
            buffer = []
            for row in rows:
                metadata = _record(row)
                metadata["label"] = label_by_method.get(row["method_id"], "")
                varying = {
                    k: metadata["resolved_kwargs"].get(k) for k in exp["varying_keys"]
                }
                del metadata["resolved_kwargs"]
                group = "all" if include_system else "experiment"
                for key, _ in _metric_counts(conn, "run", row["run_id"], keys, group):
                    for step, wall, value in iter_points(conn, "run", row["run_id"], key):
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


def _keys(conn, kind: str, identity: str) -> list[str]:
    if kind == "dev":
        query = "SELECT DISTINCT metric_key FROM metric_chunks WHERE run_kind='dev' AND run_id=?"
    else:
        query = """SELECT DISTINCT mc.metric_key
                   FROM metric_chunks mc
                   JOIN runs r ON mc.run_id=r.id
                   JOIN experiment_method_seeds ems ON ems.method_id=r.method_id AND ems.seed=r.seed
                   WHERE mc.run_kind='run' AND ems.experiment_id=?"""
    return [r[0] for r in conn.execute(query + " ORDER BY metric_key", (identity,))]


def _wall_origin(conn, kind: str, member: dict) -> float:
    earliest = conn.execute(
        "SELECT min(min_wall) FROM metric_chunks WHERE run_kind=? AND run_id=?",
        (kind, member["id"]),
    ).fetchone()[0]
    started = _parse_ts(member["started_at"])
    if started is None:
        return earliest or 0.0
    return started if earliest is None else min(started, earliest)


def _metric_counts(conn, kind: str, run_id: str, keys: str | None, group: str):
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
    member: dict,
    x,
    y,
    y_low=None,
    y_high=None,
    n_seeds=1,
    aggregate=False,
    *,
    n_at_x=None,
    paired_used=None,
) -> dict:
    out = dict(
        id=member["method_id"] if aggregate else member["id"],
        method_id=member["method_id"],
        run_id=None if aggregate or not member["method_id"] else member["id"],
        seed=None if aggregate else member["seed"],
        retry_number=None if aggregate else member.get("retry_number"),
        archived=False if aggregate else bool(member.get("archived", False)),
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
