"""Single-process, thread-safe JSONL event log with at-least-once replay."""

from __future__ import annotations

import errno
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, BinaryIO
from weakref import WeakSet

_writers: WeakSet[BinaryIO] = WeakSet()


def _after_fork() -> None:
    # A fork duplicates the open file description. Close the child's copy
    # without LOCK_UN, which would release the parent's lock too.
    for writer in list(_writers):
        writer.close()
    _writers.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


class WALBusyError(BlockingIOError):
    """Another writer owns this WAL and its cursor."""


class WALLockUnsupportedError(OSError):
    """Filesystem does not support advisory file locking (e.g., Lustre without flock)."""


_UNSUPPORTED_LOCK_ERRNOS = frozenset(
    code
    for name in ("ENOSYS", "ENOTSUP", "EOPNOTSUPP", "ENOLCK")
    if (code := getattr(errno, name, None)) is not None
)


def _lock_writer(stream: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


class LocalWAL:
    """Use one file per writer process (the runner owns a separate system WAL)."""

    def __init__(self, path: str | Path, *, fsync: bool = False, lock: bool = True):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cursor_path = Path(f"{self.path}.cursor")
        self._fsync = fsync
        self._lock = threading.RLock()
        self._write_failed = False
        self._warned = False
        self._closed = False
        self._pid = os.getpid()
        self._writer: BinaryIO | None = None
        if lock:
            self._writer = Path(f"{self.path}.lock").open("a+b")
            try:
                _writers.add(self._writer)
                try:
                    _lock_writer(self._writer)
                except (BlockingIOError, PermissionError) as exc:
                    raise WALBusyError(f"WAL already in use: {self.path}") from exc
                except OSError as exc:
                    if exc.errno in _UNSUPPORTED_LOCK_ERRNOS:
                        raise WALLockUnsupportedError(
                            f"Advisory locking unsupported for {self.path}: {exc}"
                        ) from exc
                    raise
                self._recover()
            except BaseException:
                self._writer.close()
                self._closed = True
                raise
        else:
            self._recover()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._writer is not None:
                self._writer.close()

    def _recover(self) -> None:
        with self.path.open("a+b") as stream:
            # A crash can leave a torn write. Only newline-terminated records
            # are committed, so remove any fragment before appending again.
            end = stream.tell()
            while end:
                start = max(0, end - 8192)
                stream.seek(start)
                newline = stream.read(end - start).rfind(b"\n")
                if newline >= 0:
                    end = start + newline + 1
                    break
                end = start
            if end != stream.seek(0, os.SEEK_END):
                stream.truncate(end)
        self._end = end
        try:
            offset = int(self.cursor_path.read_text(encoding="ascii"))
        except (FileNotFoundError, ValueError):
            offset = 0
        # An invalid cursor may cause a replay, but must never skip data.
        self._cursor = offset if self._boundary(offset) else 0

    def _boundary(self, offset: int) -> bool:
        if offset == 0 or offset == self._end:
            return True
        if not 0 < offset < self._end:
            return False
        with self.path.open("rb") as stream:
            stream.seek(offset - 1)
            return stream.read(1) == b"\n"

    @property
    def cursor(self) -> int:
        with self._lock:
            return self._cursor

    @property
    def end(self) -> int:
        with self._lock:
            return self._end

    def _ensure_open(self, action: str) -> None:
        if (
            self._closed
            or (self._writer is not None and self._writer.closed)
            or self._pid != os.getpid()
        ):
            raise RuntimeError(f"Cannot {action} on a closed or inherited WAL")

    def append(self, event: dict[str, Any]) -> int | None:
        """Commit one event and return its ending byte offset, or None on I/O failure."""
        line = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self._lock:
            self._ensure_open("append")
            try:
                with self.path.open("ab") as stream:
                    # A short write must not corrupt the next JSON record.
                    if self._write_failed:
                        stream.truncate(self._end)
                    stream.write(line.encode("utf-8") + b"\n")
                    stream.flush()
                    if self._fsync:
                        os.fsync(stream.fileno())
                    end = stream.tell()
            except OSError as exc:
                self._write_failed = True
                if not self._warned:
                    logging.getLogger(__name__).warning(
                        "WAL append failed for %s: %s", self.path, exc
                    )
                    self._warned = True
                return None
            self._write_failed = False
            self._end = end
            return self._end

    def read_batch(self, limit: int = 200) -> tuple[list[dict[str, Any]], int]:
        """Peek at unacknowledged events and return the offset to acknowledge."""
        records, offset = self.read_batch_with_offsets(limit)
        return [event for event, _ in records], offset

    def read_batch_with_offsets(
        self, limit: int = 200
    ) -> tuple[list[tuple[dict[str, Any], int]], int]:
        """Pair each event with its ending byte offset for idempotent replay."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self._lock, self.path.open("rb") as stream:
            offset = stream.seek(self._cursor)
            lines = []
            for _ in range(limit):
                if offset >= self._end:
                    break
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                lines.append((line, offset))
        return [(json.loads(line), end) for line, end in lines], offset

    def ack(self, offset: int) -> None:
        """Atomically checkpoint a delivered prefix, keeping the log intact."""
        with self._lock:
            self._ensure_open("acknowledge")
            if offset < self._cursor or not self._boundary(offset):
                raise ValueError("Expected a forward WAL record boundary")
            temporary = Path(f"{self.cursor_path}.tmp")
            with temporary.open("w", encoding="ascii") as stream:
                stream.write(str(offset))
                stream.flush()
                if self._fsync:
                    os.fsync(stream.fileno())
            temporary.replace(self.cursor_path)
            self._cursor = offset
