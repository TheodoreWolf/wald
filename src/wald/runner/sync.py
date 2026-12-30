"""Replay local WAL streams, registering offline runs once per local ID."""

from __future__ import annotations

import json
import socket
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wald.runner._http import (
    NETWORK_ERRORS,
    atomic_write,
    read_cursor,
    request_json,
    resolve_api_key,
    resolve_ingest_url,
    resolve_wal_dir,
    send_batch,
)
from wald.types import DEFAULT_LEASE_SECONDS, TERMINAL_STATUSES

_SYNC_ERRORS = (*NETWORK_ERRORS, KeyError, TypeError)


def _clean_size(path: Path) -> int:
    """Return the ending byte offset of the last complete newline-terminated line."""
    raw_size = path.stat().st_size
    end = raw_size
    with path.open("rb") as stream:
        while end:
            start = max(0, end - 8192)
            stream.seek(start)
            newline = stream.read(end - start).rfind(b"\n")
            if newline >= 0:
                end = start + newline + 1
                break
            end = start
    if end < raw_size:
        print(
            f"wald: warning: ignoring {raw_size - end} unterminated trailing bytes in {path}",
            file=sys.stderr,
        )
    return end


@dataclass
class _Stream:
    path: Path
    meta: dict[str, Any]
    offset: int
    size: int

    @property
    def pending(self) -> bool:
        return self.offset < self.size or bool(self.meta.get("completion_pending"))

    def save(self) -> None:
        atomic_write(Path(f"{self.path}.meta.json"), self.meta)

    def run_start(self) -> float | None:
        """Read the supervisor's initial running event, even for pre-existing WALs."""
        with self.path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Invalid WAL event")
                if event.get("type") == "provenance":
                    continue
                if event.get("type") == "status" and event.get("status") == "running":
                    return event.get("wall_time")
                break
        return None

    @classmethod
    def load(cls, path: Path) -> _Stream:
        run_id = path.name.split(".", 1)[0]
        try:
            meta = json.loads(Path(f"{path}.meta.json").read_text())
        except FileNotFoundError:
            meta = {}
        if not isinstance(meta, dict):
            raise ValueError("Invalid WAL metadata")
        meta.setdefault("run_id", run_id)
        kind = meta.get("run_kind")
        if kind == "attempt":
            meta["run_kind"] = "run"
        elif kind is None:
            meta["run_kind"] = "dev" if run_id.startswith("dev_") else "run"
        meta.setdefault("stream_id", path.stem)
        meta.setdefault("registered", True)
        if "offline_experiment" in meta and not isinstance(meta["offline_experiment"], dict):
            raise ValueError("Invalid offline experiment metadata")
        size = _clean_size(path)
        offset = min(read_cursor(path), size)
        return cls(path, meta, offset, size)


def _register_run(
    stream: _Stream, experiments: dict[str, str], url: str, key: str | None
) -> str:
    info = stream.meta["offline_experiment"]
    if info.get("final_status") not in TERMINAL_STATUSES:
        raise ValueError("Offline run has no final status")
    local_id = info["experiment_id"]
    provenance = info["provenance"]
    if local_id not in experiments:
        created = request_json(
            f"{url}/api/v1/agent/experiments",
            {"raw_yaml": info["raw_yaml"], "provenance": provenance},
            api_key=key,
        )
        experiments[local_id] = created["experiment_id"]
    info["server_experiment_id"] = experiments[local_id]
    stream.save()
    run_index = info.get("run_index", info.get("trial_index"))
    job = request_json(
        f"{url}/api/v1/agent/lease",
        {
            "experiment_id": experiments[local_id],
            "run_index": run_index,
            "worker_id": f"wald-sync-{socket.gethostname()}",
            "lease_seconds": DEFAULT_LEASE_SECONDS,
            "started_at": stream.run_start(),
            "provenance": provenance,
        },
        api_key=key,
    )
    if not job["leased"]:
        raise ValueError(f"Could not lease run {run_index}")
    stream.meta["completion_pending"] = True
    return job["run_id"]


def _sync_run(
    streams: list[_Stream], experiments: dict[str, str], url: str, key: str | None
) -> None:
    streams.sort(key=lambda s: not s.path.name.endswith(".sys.wal.jsonl"))
    owner = streams[0]
    meta = owner.meta
    run_id = meta["run_id"]
    if not meta["registered"]:
        if meta["run_kind"] == "dev":
            started = request_json(
                f"{url}/api/v1/ingest/dev/start", meta.get("dev_start", {}), api_key=key
            )
            run_id = started["dev_run_id"]
        else:
            run_id = _register_run(owner, experiments, url, key)
    for stream in streams:
        if not stream.meta["registered"] or stream.meta["run_id"] != run_id:
            stream.meta.update(registered=True, run_id=run_id)
            stream.save()

    renew_at = time.monotonic() + DEFAULT_LEASE_SECONDS / 3
    for stream in reversed(streams):
        while stream.offset < stream.size:
            if meta.get("completion_pending") and time.monotonic() >= renew_at:
                request_json(
                    f"{url}/api/v1/agent/heartbeat",
                    {
                        "run_id": run_id,
                        "worker_id": f"wald-sync-{socket.gethostname()}",
                        "lease_seconds": DEFAULT_LEASE_SECONDS,
                    },
                    api_key=key,
                )
                renew_at = time.monotonic() + DEFAULT_LEASE_SECONDS / 3
            offset = send_batch(stream.path, stream.offset, stream.meta, url, key)
            if offset == stream.offset:
                raise ValueError(f"Incomplete WAL record in {stream.path}")
            stream.offset = offset

    if meta.get("completion_pending"):
        info = meta["offline_experiment"]
        request_json(
            f"{url}/api/v1/agent/complete",
            {
                "run_id": run_id,
                "status": info["final_status"],
                "exit_code": info["exit_code"],
                "stderr_tail": info["stderr_tail"],
                "objective_value": info["objective_value"],
            },
            api_key=key,
        )
        del meta["completion_pending"]
        owner.save()


def sync_wals(path: Path | None = None) -> int:
    root = resolve_wal_dir(path)
    url = resolve_ingest_url()
    key = resolve_api_key()
    if root.is_file():
        if not root.name.endswith(".wal.jsonl"):
            raise ValueError(f"Expected a WAL file or directory: {root}")
        local_id = root.name.split(".", 1)[0]
        paths = [p for p in root.parent.glob("*.wal.jsonl") if p.name.split(".", 1)[0] == local_id]
    else:
        paths = sorted(root.rglob("*.wal.jsonl"))
    runs: dict[str, list[_Stream]] = defaultdict(list)
    experiments: dict[str, str] = {}
    synced = skipped = failed = 0
    for wal in paths:
        try:
            stream = _Stream.load(wal)
            info = stream.meta.get("offline_experiment")
            if info and info.get("server_experiment_id"):
                experiments[info["experiment_id"]] = info["server_experiment_id"]
            runs[wal.name.split(".", 1)[0]].append(stream)
        except _SYNC_ERRORS as exc:
            print(f"wald: {wal}: {exc}", file=sys.stderr)
            failed += 1
    for local_id, streams in runs.items():
        pending = [s for s in streams if s.pending]
        skipped += len(streams) - len(pending)
        if not pending:
            continue
        try:
            _sync_run(streams, experiments, url, key)
        except _SYNC_ERRORS as exc:
            print(f"wald: {local_id}: {exc}", file=sys.stderr)
            remaining = max(1, sum(s.pending for s in pending))
            failed += remaining
            synced += len(pending) - remaining
        else:
            synced += len(pending)
    print(f"synced={synced} skipped={skipped} failed={failed}")
    return int(failed > 0)
