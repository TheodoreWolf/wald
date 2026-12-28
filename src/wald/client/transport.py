"""WAL-backed delivery. Network I/O never runs on the recording thread."""

from __future__ import annotations

import gzip
import json
import logging
import os
import signal
import threading
import time
import uuid
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.request import HTTPRedirectHandler, Request, build_opener
from weakref import WeakSet

from wald.client.wal import LocalWAL


class _NoRedirect(HTTPRedirectHandler):
    # A redirect to a login page must never count as an ingest acknowledgement.
    def redirect_request(self, *args, **kwargs):
        return None


def http_json(
    method: str,
    url: str,
    payload: Any = None,
    api_key: str | None = None,
    gzip_body: bool = False,
    timeout: float = 15.0,
) -> Any:
    """Issue a JSON request, raising HTTPError for non-2xx responses."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = None
    if payload is not None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        headers["Content-Type"] = "application/json"
        if gzip_body:
            body = gzip.compress(body, compresslevel=1)
            headers["Content-Encoding"] = "gzip"
    request = Request(url, data=body, headers=headers, method=method)
    with build_opener(_NoRedirect).open(request, timeout=timeout) as response:
        data = response.read()
        return json.loads(data) if data else {}


# Process-wide handlers allow nested runs and out-of-order transport closes.
_transports: WeakSet[BatchTransport] = WeakSet()
_previous: dict[int, Any] = {}

if hasattr(os, "register_at_fork"):
    # The parent's delivery threads do not survive fork.
    os.register_at_fork(after_in_child=_transports.clear)


def _preempt(signum: int, frame: FrameType | None) -> None:
    previous = _previous[signum]
    try:
        if callable(previous):
            previous(signum, frame)
    finally:
        # Checkpoint first. Pending events are already replayable from disk.
        deadline = time.monotonic() + 1.0
        for transport in list(_transports):
            transport.flush(timeout=max(0, deadline - time.monotonic()))
    if previous == signal.SIG_DFL:
        raise SystemExit(128 + signum)


def _register(transport: BatchTransport) -> None:
    if threading.current_thread() is not threading.main_thread():
        return
    _transports.add(transport)
    for name in ("SIGTERM", "SIGUSR1"):
        sig = getattr(signal, name, None)
        if sig is not None and sig not in _previous:
            _previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _preempt)


def _unregister(transport: BatchTransport) -> None:
    _transports.discard(transport)
    if _transports or threading.current_thread() is not threading.main_thread():
        return
    for sig, previous in _previous.items():
        if signal.getsignal(sig) is _preempt:
            signal.signal(sig, previous)
    _previous.clear()


class BatchTransport:
    """Send ordered batches from a local WAL, replaying pending data on startup."""

    def __init__(
        self,
        run_id: str,
        run_kind: str,
        wal_path: str | Path,
        ingest_url: str | None = None,
        api_key: str | None = None,
        flush_interval: float = 1.0,
        max_batch_size: int = 200,
        *,
        stream_id: str | None = None,
        dev_start: dict[str, Any] | None = None,
        lock: bool = True,
    ):
        if flush_interval <= 0 or max_batch_size <= 0:
            raise ValueError("flush_interval and max_batch_size must be positive")
        self.run_id = run_id
        self.run_kind = run_kind
        self.wal = LocalWAL(wal_path, lock=lock)
        existing_meta = self._read_metadata()
        self.stream_id = (
            stream_id
            or (
                existing_meta.get("stream_id")
                if isinstance(existing_meta.get("stream_id"), str) and existing_meta.get("stream_id")
                else None
            )
            or f"{self.wal.path.stem}-{uuid.uuid4().hex[:12]}"
        )
        self.ingest_url = None if os.getenv("WALD_MODE") == "offline" else ingest_url
        self.dev_start = dev_start
        self._write_metadata(dev_start, existing_meta)
        self._api_key = api_key
        self._interval = flush_interval
        self._limit = max_batch_size
        self._progress = threading.Condition()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._closed = False
        self._warned_write = False
        self._new_events = 0
        self._thread = None
        if self.ingest_url:
            if self.wal.cursor < self.wal.end:
                self._wake.set()
            self._thread = threading.Thread(target=self._run, name=f"wald-{run_id}", daemon=True)
            self._thread.start()
        _register(self)

    def _read_metadata(self) -> dict[str, Any]:
        path = Path(f"{self.wal.path}.meta.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("run_id") == self.run_id:
                return data
            return {}
        except (FileNotFoundError, OSError, ValueError):
            return {}

    def _write_metadata(
        self, dev_start: dict[str, Any] | None, existing: dict[str, Any] | None = None
    ) -> None:
        metadata = dict(existing or {})
        metadata.update(
            {
                "run_id": self.run_id,
                "run_kind": self.run_kind,
                "stream_id": self.stream_id,
                "registered": (
                    bool(metadata.get("registered"))
                    if self.run_kind == "dev" and not self.ingest_url and "registered" in metadata
                    else (self.run_kind != "dev" or bool(self.ingest_url))
                ),
            }
        )
        if self.run_kind == "dev" and (dev_start is not None or "dev_start" not in metadata):
            metadata["dev_start"] = dev_start or {}
        path = Path(f"{self.wal.path}.meta.json")
        temporary = Path(f"{path}.tmp")
        try:
            temporary.write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
        except (OSError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).warning("Could not write WAL metadata %s: %s", path, exc)

    def record(self, event: dict[str, Any]) -> None:
        with self._progress:
            if self._closed:
                raise RuntimeError("Cannot record to a closed transport")
            try:
                if self.wal.append(event) is None:
                    return
            except OSError as exc:
                if not self._warned_write:
                    logging.getLogger(__name__).warning(
                        "WAL append failed for %s: %s", self.wal.path, exc
                    )
                    self._warned_write = True
                return
            self._new_events += 1
            if self._thread and self._new_events >= self._limit:
                self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._interval)
            with self._progress:
                self._wake.clear()
                self._new_events = 0
            self._drain()

    def _drain(self) -> None:
        delay = 0.25
        pending = None
        while not self._stop.is_set() and self.wal.cursor < self.wal.end:
            try:
                # Keep a failed batch stable even if new records arrive during backoff.
                if pending is None:
                    records, offset = self.wal.read_batch_with_offsets(self._limit)
                    pending = ([{**event, "wal_offset": end} for event, end in records], offset)
                events, offset = pending
                result = http_json(
                    "POST",
                    f"{self.ingest_url.rstrip('/')}/api/v1/ingest/batch",
                    {
                        "run_id": self.run_id,
                        "run_kind": self.run_kind,
                        "stream_id": self.stream_id,
                        "events": events,
                    },
                    api_key=self._api_key,
                    gzip_body=True,
                )
                acknowledged = result.get("accepted", len(events)) + result.get("skipped", 0)
                if result.get("run_id", self.run_id) != self.run_id or acknowledged != len(events):
                    raise ValueError("Invalid batch acknowledgement")
                with self._progress:
                    # A timed-out close may already have handed the WAL to a new owner.
                    if self._stop.is_set():
                        return
                    self.wal.ack(offset)
                    self._progress.notify_all()
                pending = None
                delay = 0.25
            except Exception as exc:
                # Leave the entire batch pending, including on malformed responses
                # or failed cursor writes. New records must not bypass backoff.
                if delay == 0.25:
                    logging.getLogger(__name__).warning(
                        "Batch delivery failed (%s), retrying from %s",
                        type(exc).__name__,
                        self.wal.path,
                    )
                self._stop.wait(delay)
                delay = min(delay * 2, 30.0)

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait for the current WAL prefix. Local-only writes are already flushed."""
        if not self._thread:
            return True
        with self._progress:
            target = self.wal.end
            self._wake.set()
            self._progress.wait_for(
                lambda: self.wal.cursor >= target or self._stop.is_set(), timeout
            )
            return self.wal.cursor >= target

    def close(self, timeout: float = 10.0) -> bool:
        """Stop accepting events, drain up to the deadline, and leave any backlog on disk."""
        deadline = time.monotonic() + timeout
        with self._progress:
            self._closed = True
        delivered = self.flush(timeout)
        if self._thread:
            with self._progress:
                self._stop.set()
                self._wake.set()
                self._progress.notify_all()
            self._thread.join(max(0, deadline - time.monotonic()))
        _unregister(self)
        self.wal.close()
        return delivered
