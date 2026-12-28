"""Ambient logging, lightweight section timings, and standalone Dev runs."""

from __future__ import annotations

import atexit
import logging
import math
import operator
import os
import signal
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from http.client import HTTPException
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from urllib.parse import quote

from wald.client.read import DEFAULT_SERVER_URL
from wald.client.transport import BatchTransport, http_json
from wald.client.wal import WALBusyError, WALLockUnsupportedError
from wald.types import DEFAULT_DEV_TTL_DAYS, MAX_EVAL_SAMPLES, RunKind, RunStatus


def _unbox(value: Any) -> Any:
    """Extract a native scalar without importing an array framework."""
    if type(value) in (int, float, str, bool):
        return value
    try:
        item = getattr(value, "item", None)
        return item() if callable(item) else value
    except Exception:
        # Frameworks raise different exceptions on non-scalar or unavailable tensors.
        return value


def _number(value: Any, *, integer: bool = False) -> int | float | None:
    try:
        if isinstance(value, bool):
            return None
        if integer:
            try:
                number = operator.index(value)
            except TypeError:
                if not isinstance(value, Real) or int(value) != value:
                    return None
                number = int(value)
        elif isinstance(value, Integral):
            number = int(value)
        elif isinstance(value, Real):
            number = float(value)
        else:
            return None
        return number if math.isfinite(number) else None
    except Exception:
        return None


def _clean_json(values: dict[str, Any], warn: Callable[[str], None]) -> dict[str, Any]:
    """Keep valid fields and list positions when a summary or Dev config is malformed."""
    ancestors: set[int] = set()

    def clean(value: Any, key: str) -> Any:
        value = _unbox(value)
        if value is None or isinstance(value, (str, bool)):
            return value
        if not isinstance(value, (dict, list, tuple)):
            number = _number(value)
            if number is None:
                warn(key)
            return number
        if id(value) in ancestors or len(ancestors) >= 128:
            warn(key)
            return None
        ancestors.add(id(value))
        try:
            if isinstance(value, (list, tuple)):
                return [clean(child, key) for child in value]
            result = {}
            for name, child in value.items():
                if not isinstance(name, str):
                    warn(str(name))
                    continue
                result[name] = clean(child, f"{key}.{name}" if key else name)
            return result
        finally:
            ancestors.remove(id(value))

    return clean(values, "")


class RunHandle:
    def __init__(self, transport: BatchTransport, *, owned: bool = False):
        self.transport = transport
        self.run_id = transport.run_id
        self.run_kind = transport.run_kind
        self.wal_path = transport.wal.path
        self._owned = owned
        self._lock = threading.RLock()
        self._next_step = 0
        self._seen: set[str] = set()
        self._warned: set[tuple[str, str]] = set()

    def _warn_once(self, kind: str, key: str) -> None:
        with self._lock:
            if (kind, key) in self._warned:
                return
            self._warned.add((kind, key))
        logging.getLogger(__name__).warning("Ignoring invalid %s %r", kind, key)

    def log(
        self,
        metrics: dict[str, int | float],
        step: int | None = None,
        wall_time: float | None = None,
    ) -> None:
        """Drop invalid scalars without discarding valid metrics from the same step."""
        values = {}
        for key, value in metrics.items():
            number = _number(_unbox(value))
            if not isinstance(key, str) or not key or number is None:
                self._warn_once("metric", str(key))
                continue
            values[key] = number
        if values:
            self._record_metrics(values, step, wall_time, advance=True)

    def _record_metrics(self, values: dict, step: Any, wall_time: Any, *, advance: bool) -> None:
        index = _number(_unbox(step), integer=True) if step is not None else None
        if step is not None and index is None:
            self._warn_once("step", "step")
        timestamp = _number(_unbox(wall_time)) if wall_time is not None else None
        if wall_time is not None and timestamp is None:
            self._warn_once("timestamp", "wall_time")
        with self._lock:
            if index is None:
                index = self._next_step
                if advance:
                    self._next_step += 1
            elif advance:
                self._next_step = max(self._next_step, index + 1)
            self.transport.record(
                {
                    "type": "metrics",
                    "step": index,
                    "wall_time": time.time() if timestamp is None else timestamp,
                    "values": values,
                }
            )

    def log_summary(self, values: dict[str, Any]) -> None:
        if not isinstance(values, dict):
            self._warn_once("summary", "values")
            return
        cleaned = _clean_json(values, lambda key: self._warn_once("summary", key))
        self.transport.record({"type": "summary", "values": cleaned})

    def log_eval(
        self,
        key: str,
        scores: Sequence[int | float | bool] | None = None,
        *,
        item_ids: Sequence[str | int] | None = None,
        paired_items: bool = False,
        k: int | None = None,
        n: int | None = None,
        mean: float | None = None,
        std: float | None = None,
        step: int | None = None,
        wall_time: float | None = None,
        log_scalar: bool = True,
    ) -> None:
        """Log per-item/per-episode evaluation samples or summary counts for eval-level CIs."""
        if not isinstance(key, str) or not key:
            raise ValueError("Eval metric key must be a non-empty string")
        modes = sum(x is not None for x in (scores, k, mean))
        if modes != 1:
            raise ValueError("Provide exactly one of 'scores', 'k' (with 'n'), or 'mean' (with 'n')")

        cleaned_scores: list[int | float] | None = None
        cleaned_ids: list[str] | None = None
        is_binary = False
        k_val: int | None = None

        if scores is not None:
            if n is not None or std is not None:
                raise ValueError("Do not pass 'n' or 'std' when logging raw 'scores'")
            raw_scores = scores.tolist() if hasattr(scores, "tolist") and callable(scores.tolist) else list(scores)
            raw_ids: list[Any] | None = None
            if item_ids is not None:
                raw_ids = (
                    item_ids.tolist()
                    if hasattr(item_ids, "tolist") and callable(item_ids.tolist)
                    else list(item_ids)
                )
                if len(raw_ids) != len(raw_scores):
                    raise ValueError("Length of 'item_ids' must match length of 'scores'")
            vals: list[float] = []
            ids_out: list[str] = []
            for idx, item in enumerate(raw_scores):
                unboxed = _unbox(item)
                if isinstance(unboxed, bool):
                    num: float | None = 1.0 if unboxed else 0.0
                else:
                    parsed = _number(unboxed)
                    num = float(parsed) if parsed is not None else None
                if num is None:
                    self._warn_once("eval_score", key)
                    continue
                vals.append(num)
                if raw_ids is not None:
                    ids_out.append(str(_unbox(raw_ids[idx])))
            if not vals:
                self._warn_once("eval_empty", key)
                return
            if len(vals) > MAX_EVAL_SAMPLES:
                raise ValueError(f"Eval sample count {len(vals)} exceeds maximum {MAX_EVAL_SAMPLES}")
            if raw_ids is not None:
                if len(set(ids_out)) != len(ids_out):
                    raise ValueError("'item_ids' must be unique within a single log_eval call")
                cleaned_ids = ids_out
                paired_items = True
            n_val = len(vals)
            mean_val = sum(vals) / n_val
            if n_val >= 2:
                ss = sum((v - mean_val) ** 2 for v in vals)
                std_val: float | None = math.sqrt(ss / (n_val - 1))
            else:
                std_val = None
            is_binary = all(v in (0.0, 1.0) for v in vals)
            if is_binary:
                k_val = int(sum(1 for v in vals if v == 1.0))
                cleaned_scores = [1 if v == 1.0 else 0 for v in vals]
            else:
                cleaned_scores = vals
        elif k is not None:
            if item_ids is not None or paired_items or std is not None:
                raise ValueError("Binomial summary mode accepts 'k' and 'n' only")
            k_num = _number(_unbox(k), integer=True)
            n_num = _number(_unbox(n), integer=True) if n is not None else None
            if k_num is None or n_num is None or n_num < 1 or n_num > MAX_EVAL_SAMPLES or not (0 <= k_num <= n_num):
                raise ValueError(f"Expected integers 0 <= k <= n <= {MAX_EVAL_SAMPLES} with n >= 1")
            k_val = int(k_num)
            n_val = int(n_num)
            is_binary = True
            mean_val = k_val / n_val
            std_val = math.sqrt((k_val * (n_val - k_val)) / (n_val * (n_val - 1))) if n_val >= 2 else None
        else:
            if item_ids is not None or paired_items:
                raise ValueError("Summary mode does not accept 'item_ids' or 'paired_items'")
            mean_num = _number(_unbox(mean))
            n_num = _number(_unbox(n), integer=True) if n is not None else None
            std_num = _number(_unbox(std)) if std is not None else None
            if mean_num is None or n_num is None or n_num < 1 or n_num > MAX_EVAL_SAMPLES:
                raise ValueError(f"Expected finite 'mean' and integer 1 <= n <= {MAX_EVAL_SAMPLES}")
            if std is not None and (std_num is None or std_num < 0):
                raise ValueError("Expected finite non-negative 'std'")
            n_val = int(n_num)
            mean_val = float(mean_num)
            std_val = float(std_num) if std_num is not None else None

        index = _number(_unbox(step), integer=True) if step is not None else None
        if step is not None and index is None:
            self._warn_once("step", "step")
        timestamp = _number(_unbox(wall_time)) if wall_time is not None else None
        if wall_time is not None and timestamp is None:
            self._warn_once("timestamp", "wall_time")
        with self._lock:
            if index is None:
                index = self._next_step
                self._next_step += 1
            else:
                self._next_step = max(self._next_step, index + 1)
            wall = time.time() if timestamp is None else float(timestamp)
            if log_scalar:
                self.transport.record(
                    {
                        "type": "metrics",
                        "step": index,
                        "wall_time": wall,
                        "values": {key: mean_val},
                    }
                )
            event: dict[str, Any] = {
                "type": "eval_samples",
                "key": key,
                "step": index,
                "wall_time": wall,
                "n": n_val,
                "mean": mean_val,
                "std": std_val,
                "is_binary": is_binary,
                "k": k_val,
                "paired_items": bool(paired_items),
            }
            if cleaned_scores is not None:
                event["scores"] = cleaned_scores
            if cleaned_ids is not None:
                event["item_ids"] = cleaned_ids
            self.transport.record(event)

    @contextmanager
    def section(
        self, name: str, *, step: int | None = None, track_jit: bool | None = None
    ) -> Iterator[None]:
        if track_jit is None:
            track_jit = name == "step"
        with self._lock:
            first = name not in self._seen
            self._seen.add(name)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = max(1, time.perf_counter_ns() - start)
            ms = elapsed / 1e6
            values = {f"prof/section/{name}_ms": ms}
            if track_jit and first:
                values["prof/jit_compile_ms"] = ms
            elif name == "step":
                values["prof/step_ms"] = ms
                values["prof/steps_per_sec"] = 1e9 / elapsed
            self._record_metrics(values, step, None, advance=False)

    def flush(self, timeout: float = 10.0) -> None:
        self.transport.flush(timeout)

    def _finish(self, error: BaseException | None = None, timeout: float = 10.0) -> None:
        # The runner owns terminal status for injected attempts and CLI Dev runs.
        if self._owned:
            status, exit_code = RunStatus.COMPLETED, 0
            tail = None
            if isinstance(error, SystemExit):
                code = error.code
                if code not in (None, 0):
                    exit_code = code if isinstance(code, int) else 1
                    if exit_code in (128 + signal.SIGTERM, 128 + getattr(signal, "SIGUSR1", -999)):
                        status = RunStatus.PREEMPTED
                    else:
                        status = RunStatus.FAILED
            elif error is not None:
                status, exit_code = RunStatus.FAILED, 1
            if status == RunStatus.FAILED:
                tail = "".join(traceback.format_exception(error))[-8192:]
            self.transport.record(
                {
                    "type": "status",
                    "status": status,
                    "exit_code": exit_code,
                    "stderr_tail": tail,
                    "wall_time": time.time(),
                }
            )
        self.transport.close(timeout)


_active: RunHandle | None = None
_inherited: RunHandle | None = None
_runtime_lock = threading.RLock()


def _after_fork() -> None:
    # Defer creating a new worker and claiming a WAL until the child logs.
    global _active, _inherited, _runtime_lock
    _runtime_lock = threading.RLock()
    if _active is not None:
        _inherited, _active = _active, None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _ingest_url() -> str | None:
    if os.getenv("WALD_MODE") == "offline":
        return None
    return os.getenv("WALD_INGEST_URL") or os.getenv("WALD_SERVER_URL") or DEFAULT_SERVER_URL


def _make_run(
    run_id: str,
    kind: str,
    url: str | None,
    *,
    owned: bool,
    wal_path: str | None = None,
    dev_start: dict[str, Any] | None = None,
) -> RunHandle:
    if not wal_path:
        root = Path(os.getenv("WALD_DIR") or "~/.wald").expanduser()
        wal_path = str(root / "wal" / f"{quote(run_id, safe='')}.wal.jsonl")

    def open_transport(path: Path, *, lock: bool = True) -> BatchTransport:
        return BatchTransport(
            run_id, kind, path, url, os.getenv("WALD_API_KEY"), dev_start=dev_start, lock=lock
        )

    path = Path(wal_path)
    base = path.name.removesuffix(".wal.jsonl")
    try:
        transport = open_transport(path)
    except WALBusyError:
        transport = open_transport(path.with_name(f"{base}.p{os.getpid()}.wal.jsonl"))
    except WALLockUnsupportedError as exc:
        logging.getLogger(__name__).warning(
            "WAL locking unavailable (%s); falling back to unlocked per-process WAL", exc
        )
        unique = path.with_name(f"{base}.p{os.getpid()}.{uuid.uuid4().hex[:8]}.wal.jsonl")
        transport = open_transport(unique, lock=False)
    return RunHandle(transport, owned=owned)


def _start_dev(
    project: str | None = None,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    command: list[str] | None = None,
    ttl_days: int = DEFAULT_DEV_TTL_DAYS,
) -> RunHandle:
    url = _ingest_url()
    run_id = f"dev_{uuid.uuid4().hex}"
    dev_start = {
        "project": project or os.getenv("WALD_PROJECT"),
        "name": name,
        "config": _clean_json(
            config or {},
            lambda key: logging.getLogger(__name__).warning("Ignoring invalid Dev config %r", key),
        ),
        # Only send explicitly supplied arguments. Script argv can contain secrets.
        "command": command or [],
        "ttl_days": ttl_days,
        "provenance": {},
    }
    if url:
        try:
            response = http_json(
                "POST",
                f"{url.rstrip('/')}/api/v1/ingest/dev/start",
                dev_start,
                api_key=os.getenv("WALD_API_KEY"),
                timeout=3.0,
            )
            registered = response["dev_run_id"]
            if not isinstance(registered, str) or not registered:
                raise ValueError("Missing Dev run ID")
            run_id = registered
        except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
            # A locally generated ID has no matching server row.
            logging.getLogger(__name__).warning(
                "Dev registration failed (%s), logging %s locally", type(exc).__name__, run_id
            )
            url = None
    # A nested Dev run must never append to the runner's or outer run's WAL.
    path = None if _active or os.getenv("WALD_RUN_ID") else os.getenv("WALD_WAL_PATH")
    return _make_run(run_id, RunKind.DEV, url, owned=True, wal_path=path, dev_start=dev_start)


def _current() -> RunHandle:
    global _active, _inherited
    with _runtime_lock:
        if _active is None:
            if _inherited is not None:
                _active = _make_run(
                    _inherited.run_id,
                    _inherited.run_kind,
                    _inherited.transport.ingest_url,
                    owned=False,
                    wal_path=str(_inherited.wal_path),
                    dev_start=_inherited.transport.dev_start,
                )
                _inherited = None
            elif run_id := os.getenv("WALD_RUN_ID"):
                _active = _make_run(
                    run_id,
                    os.getenv("WALD_RUN_KIND") or RunKind.ATTEMPT,
                    _ingest_url(),
                    owned=False,
                    wal_path=os.getenv("WALD_WAL_PATH"),
                )
            elif os.getenv("WALD_MODE") in {"dev", "offline"}:
                _active = _start_dev()
            else:
                raise RuntimeError(
                    "No active Wald run. Use 'wald run' or 'wald agent', wrap your code "
                    "in 'with wald.dev(...):', or set WALD_MODE=dev."
                )
        return _active


@contextmanager
def dev(
    project: str | None = None,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    command: list[str] | None = None,
    ttl_days: int = DEFAULT_DEV_TTL_DAYS,
) -> Iterator[RunHandle]:
    global _active
    with _runtime_lock:
        previous = _active
        run = _start_dev(project, name, config, command, ttl_days)
        _active = run
    error = None
    try:
        yield run
    except BaseException as exc:
        error = exc
        raise
    finally:
        with _runtime_lock:
            finish = _active is run
            _active = previous
        if finish:
            run._finish(error)


def log(
    metrics: dict[str, int | float], step: int | None = None, wall_time: float | None = None
) -> None:
    _current().log(metrics, step, wall_time)


def log_summary(values: dict[str, Any]) -> None:
    _current().log_summary(values)


def log_eval(
    key: str,
    scores: Sequence[int | float | bool] | None = None,
    *,
    item_ids: Sequence[str | int] | None = None,
    paired_items: bool = False,
    k: int | None = None,
    n: int | None = None,
    mean: float | None = None,
    std: float | None = None,
    step: int | None = None,
    wall_time: float | None = None,
    log_scalar: bool = True,
) -> None:
    _current().log_eval(
        key,
        scores,
        item_ids=item_ids,
        paired_items=paired_items,
        k=k,
        n=n,
        mean=mean,
        std=std,
        step=step,
        wall_time=wall_time,
        log_scalar=log_scalar,
    )


@contextmanager
def section(name: str, *, step: int | None = None, track_jit: bool | None = None) -> Iterator[None]:
    with _current().section(name, step=step, track_jit=track_jit):
        yield


def flush(timeout: float = 10.0) -> None:
    run = _active
    if run is not None:
        run.flush(timeout)


def flush_and_close(timeout: float = 10.0) -> None:
    global _active, _inherited
    with _runtime_lock:
        _inherited = None
        run, _active = _active, None
    if run is not None:
        run._finish(timeout=timeout)


def reset_runtime() -> None:
    """Clear ambient state without waiting for an unavailable server."""
    flush_and_close(timeout=0.0)


@atexit.register
def _on_exit() -> None:
    if _active is not None:
        # CPython retains the uncaught exception at interpreter shutdown.
        error = getattr(sys, "last_exc", getattr(sys, "last_value", None))
        _active._finish(error)
