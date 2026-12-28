"""Runner transport and local-first parent event log, independent of the SDK."""

from __future__ import annotations

import gzip
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import suppress
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wald.runner.profiler import visible_gpus

NETWORK_ERRORS = (OSError, HTTPException, ValueError)


def resolve_server_url(server_url: str | None = None) -> str:
    return (server_url or os.getenv("WALD_SERVER_URL") or "http://127.0.0.1:8000").rstrip("/")


def resolve_ingest_url(ingest_url: str | None = None, server_url: str | None = None) -> str:
    return (ingest_url or os.getenv("WALD_INGEST_URL") or resolve_server_url(server_url)).rstrip(
        "/"
    )


def resolve_api_key(api_key: str | None = None) -> str | None:
    return api_key or os.getenv("WALD_API_KEY")


def resolve_wal_dir(wal_dir: Path | None = None) -> Path:
    return Path(wal_dir or os.getenv("WALD_DIR") or "~/.wald").expanduser().resolve()


def request_json(
    url: str,
    body: dict[str, Any] | None = None,
    *,
    api_key: str | None = None,
    compress: bool = False,
    timeout: float = 10,
    method: str | None = None,
) -> dict[str, Any]:
    request = Request(url, method=method)
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    if body is not None:
        data = json.dumps(body, allow_nan=False).encode()
        request.data = gzip.compress(data) if compress else data
        request.add_header("Content-Type", "application/json")
        if compress:
            request.add_header("Content-Encoding", "gzip")
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def transient_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPError):
        return 500 <= exc.code < 600
    return isinstance(exc, (OSError, HTTPException))


def atomic_write(path: Path, value: Any) -> None:
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w")
    try:
        with temporary:
            json.dump(value, temporary, allow_nan=False)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def read_cursor(path: Path) -> int:
    try:
        offset = int(Path(f"{path}.cursor").read_text(encoding="ascii"))
    except (FileNotFoundError, ValueError):
        return 0
    if 0 < offset <= path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(offset - 1)
            if stream.read(1) == b"\n":
                return offset
    return 0


def send_batch(
    path: Path, offset: int, meta: dict[str, Any], ingest_url: str, api_key: str | None
) -> int:
    """Send one bounded prefix and checkpoint only a full acknowledgement."""
    events = []
    with path.open("rb") as reader:
        reader.seek(offset)
        for line in reader.readlines(128 * 1024):
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("Invalid WAL event")
            event["wal_offset"] = offset
            events.append(event)
    if not events:
        return offset
    reply = request_json(
        f"{ingest_url.rstrip('/')}/api/v1/ingest/batch",
        {
            "run_id": meta["run_id"],
            "run_kind": meta["run_kind"],
            "stream_id": meta["stream_id"],
            "events": events,
        },
        api_key=api_key,
        compress=True,
        timeout=15,
    )
    accepted, skipped = reply.get("accepted"), reply.get("skipped", 0)
    if (
        not isinstance(accepted, int)
        or not isinstance(skipped, int)
        or min(accepted, skipped) < 0
        or accepted + skipped != len(events)
        or reply.get("run_id", meta["run_id"]) != meta["run_id"]
    ):
        raise ValueError("Incomplete WAL acknowledgement")
    atomic_write(Path(f"{path}.cursor"), offset)
    return offset


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], stderr=subprocess.DEVNULL, text=True, errors="replace", timeout=2
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_provenance() -> dict[str, Any]:
    dirty = _git("status", "--porcelain")
    model = None
    with visible_gpus() as (nvml, devices):
        if devices:
            with suppress(Exception):
                model = nvml.nvmlDeviceGetName(next(iter(devices.values())))
                if isinstance(model, bytes):
                    model = model.decode(errors="replace")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "host": socket.gethostname(),
        "cluster": os.getenv("WALD_CLUSTER") or os.getenv("SLURM_CLUSTER_NAME"),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
        "gpu_model": model,
        "gpu_count": len(devices),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


class ParentWAL:
    """Append raw events first. Drain from disk so outages cannot grow a RAM queue."""

    def __init__(
        self,
        directory: Path,
        run_id: str,
        run_kind: str,
        ingest_url: str | None,
        api_key: str | None,
        *,
        registered: bool | None = None,
        dev_start: dict[str, Any] | None = None,
        offline_experiment: dict[str, Any] | None = None,
    ):
        if not run_id or Path(run_id).name != run_id:
            raise ValueError("Invalid run ID")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{run_id}.sys.wal.jsonl"
        self.meta_path = Path(f"{self.path}.meta.json")
        existing_meta: dict[str, Any] = {}
        try:
            loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("run_id") == run_id:
                existing_meta = loaded
        except (FileNotFoundError, OSError, ValueError):
            pass
        stream_id = (
            existing_meta.get("stream_id")
            if isinstance(existing_meta.get("stream_id"), str) and existing_meta.get("stream_id")
            else f"{self.path.stem}-{uuid.uuid4().hex[:12]}"
        )
        self.meta = dict(existing_meta)
        self.meta.update(
            {
                "run_id": run_id,
                "run_kind": run_kind,
                "stream_id": stream_id,
                "registered": bool(ingest_url) if registered is None else registered,
            }
        )
        if dev_start is not None:
            self.meta["dev_start"] = dev_start
        if offline_experiment is not None:
            self.meta["offline_experiment"] = offline_experiment
        atomic_write(self.meta_path, self.meta)
        self._stream = self.path.open("ab", buffering=0)
        self._end = self._stream.tell()
        self._write_failed = False
        self._warned_write = False
        self._offset = read_cursor(self.path)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closing = threading.Event()
        self._deadline: float | None = None
        self._sender = None
        if ingest_url and self.meta["registered"]:
            self._wake.set()
            self._sender = threading.Thread(
                target=self._send,
                args=(ingest_url, api_key),
                name="wald-ingest",
                daemon=True,
            )
            self._sender.start()

    def append(self, event: dict[str, Any]) -> None:
        line = (json.dumps(event, allow_nan=False) + "\n").encode()
        with self._lock:
            try:
                if self._write_failed:
                    self._stream.truncate(self._end)
                self._stream.write(line)
                self._stream.flush()
                self._end = self._stream.tell()
                self._write_failed = False
            except OSError as exc:
                self._write_failed = True
                if not self._warned_write:
                    print(f"wald: warning: WAL append failed for {self.path}: {exc}", file=sys.stderr)
                    self._warned_write = True
                return
        self._wake.set()

    def _send(self, url: str, key: str | None) -> None:
        delay = 0.25
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._deadline is None or time.monotonic() < self._deadline:
                closing = self._closing.is_set()
                try:
                    offset = send_batch(self.path, self._offset, self.meta, url, key)
                except NETWORK_ERRORS as exc:
                    if isinstance(exc, HTTPError) and not transient_error(exc) and exc.code != 429:
                        print(f"wald: ingest failed: {exc}", file=sys.stderr)
                        return
                    if self._deadline is None:
                        self._closing.wait(delay)
                        delay = min(30, delay * 2)
                    else:
                        time.sleep(max(0, min(0.25, self._deadline - time.monotonic())))
                    continue
                if offset == self._offset:
                    if closing:
                        return
                    break
                self._offset = offset
                delay = 0.25
            else:
                return

    def close(self, timeout: float = 8.0) -> None:
        with self._lock:
            try:
                self._stream.close()
            except OSError as exc:
                if not self._warned_write:
                    print(f"wald: warning: WAL close failed for {self.path}: {exc}", file=sys.stderr)
                    self._warned_write = True
                raw = getattr(self._stream, "raw", None)
                if raw is not None:
                    with suppress(OSError):
                        raw.close()
            finally:
                self._deadline = time.monotonic() + timeout
                self._closing.set()
        self._wake.set()
        if self._sender:
            self._sender.join(timeout=timeout)
            with suppress(OSError):
                if self._offset < self.path.stat().st_size:
                    print(f"wald: unsent events retained in {self.path}", file=sys.stderr)
