"""Shared process supervisor for Python experiment runs and arbitrary dev commands."""

from __future__ import annotations

import json
import math
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wald.runner._http import ParentWAL, atomic_write, collect_provenance, git_root
from wald.runner.profiler import ProcessTreeProfiler
from wald.types import RunKind, RunStatus

_TAIL_BYTES = 8192
_OOM = (b"OutOfMemoryError", b"CUDA out of memory", b"RESOURCE_EXHAUSTED", b"MemoryError")
_PREEMPT = (signal.SIGTERM, signal.SIGUSR1)


@dataclass(frozen=True, slots=True)
class SubprocessResult:
    exit_code: int
    status: RunStatus
    stderr_tail: str
    objective_value: float | None = None


@dataclass
class Shutdown:
    signum: int | None = None

    def handle(self, signum: int, frame: Any) -> None:
        self.signum = signum


@contextmanager
def handle_shutdown(shutdown: Shutdown | None = None) -> Iterator[Shutdown]:
    """Keep handlers active across leasing, child supervision and completion."""
    if shutdown is not None or threading.current_thread() is not threading.main_thread():
        yield shutdown or Shutdown()
        return
    state = Shutdown()
    previous = {sig: signal.signal(sig, state.handle) for sig in (*_PREEMPT, signal.SIGINT)}
    try:
        yield state
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def classify_exit(exit_code: int, stderr_tail: str) -> RunStatus:
    if exit_code == 0:
        return RunStatus.COMPLETED
    if exit_code in (-9, 137) or any(token in stderr_tail.encode() for token in _OOM):
        return RunStatus.OOM
    return RunStatus.FAILED


def _signal_group(pid: int, sig: int) -> None:
    with suppress(ProcessLookupError):
        os.killpg(pid, sig)


def _supervise(
    child: subprocess.Popen[bytes],
    shutdown: Shutdown,
    cancel_event: threading.Event | None = None,
    preempt_grace_seconds: float | None = None,
) -> SubprocessResult:
    assert child.stderr is not None
    if preempt_grace_seconds is None and "WALD_PREEMPT_GRACE_SECONDS" in os.environ:
        preempt_grace_seconds = float(os.environ["WALD_PREEMPT_GRACE_SECONDS"])
    if preempt_grace_seconds is not None and (
        not math.isfinite(preempt_grace_seconds) or preempt_grace_seconds < 0
    ):
        raise ValueError("Expected a finite, non-negative preemption grace period")
    tail = b""
    saw_oom = False
    deadline = None
    done = False
    with selectors.DefaultSelector() as selector:
        selector.register(child.stderr, selectors.EVENT_READ)
        while True:
            cancelled = cancel_event is not None and cancel_event.is_set()
            if deadline is None and (shutdown.signum is not None or cancelled):
                sig = shutdown.signum or signal.SIGTERM
                _signal_group(child.pid, sig)
                grace = preempt_grace_seconds
                if grace is None:
                    grace = 60.0 if sig == signal.SIGUSR1 else 15.0
                deadline = time.monotonic() + grace
            if deadline is not None and time.monotonic() >= deadline:
                _signal_group(child.pid, signal.SIGKILL)
            if not done and child.poll() is not None:
                done = True
                _signal_group(child.pid, signal.SIGKILL)
            if selector.get_map() and selector.select(0 if done else 0.1):
                data = os.read(child.stderr.fileno(), _TAIL_BYTES)
                if not data:
                    selector.unregister(child.stderr)
                else:
                    block = tail + data
                    saw_oom |= any(token in block for token in _OOM)
                    tail = block[-_TAIL_BYTES:]
                    with suppress(OSError, ValueError):
                        if hasattr(sys.stderr, "buffer"):
                            sys.stderr.buffer.write(data)
                        else:
                            sys.stderr.write(data.decode(errors="replace"))
                        sys.stderr.flush()
                    continue
            if done:
                break
            if not selector.get_map():
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=0.1)

    stderr = tail.decode(errors="replace")
    status = classify_exit(child.returncode, stderr)
    if child.returncode and shutdown.signum is not None:
        status = RunStatus.PREEMPTED
    elif child.returncode and cancelled:
        status = RunStatus.FAILED
    elif status == RunStatus.FAILED and saw_oom:
        status = RunStatus.OOM
    return SubprocessResult(child.returncode, status, stderr)


def _execute(
    command: list[str],
    *,
    dev_start: dict[str, Any] | None = None,
    run_id: str,
    kind: RunKind,
    project: str | None,
    wal_dir: Path,
    ingest_url: str | None,
    api_key: str | None,
    sample_interval: float,
    experiment_id: str | None = None,
    method_id: str | None = None,
    output_path: Path | None = None,
    imported_files_path: Path | None = None,
    metric_name: str | None = None,
    shutdown: Shutdown | None = None,
    provenance: dict[str, Any] | None = None,
    preempt_grace_seconds: float | None = None,
    cancel_event: threading.Event | None = None,
    offline_experiment: dict[str, Any] | None = None,
) -> SubprocessResult:
    if not command or sample_interval <= 0:
        raise ValueError("Expected a command and positive sample interval")
    wal_dir = wal_dir.resolve()
    env = os.environ.copy()
    context = {
        "WALD_RUN_ID": run_id,
        "WALD_RUN_KIND": kind.value,
        "WALD_PROJECT": project,
        "WALD_EXPERIMENT_ID": experiment_id,
        "WALD_METHOD_ID": method_id,
        "WALD_WAL_PATH": str(wal_dir / f"{run_id}.child.wal.jsonl"),
        "WALD_INGEST_URL": ingest_url,
        "WALD_API_KEY": api_key if ingest_url else None,
        "WALD_MODE": None if ingest_url else "offline",
    }
    if not ingest_url:
        env.pop("WALD_SERVER_URL", None)
    for key, value in context.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value

    step = 0

    def sample(values: dict[str, float]) -> None:
        nonlocal step
        wal.append({"type": "metrics", "step": step, "wall_time": time.time(), "values": values})
        step += 1

    with handle_shutdown(shutdown) as state:
        wal = ParentWAL(
            wal_dir,
            run_id,
            kind,
            ingest_url,
            api_key,
            dev_start=dev_start,
            offline_experiment=offline_experiment,
        )
        try:
            wal.append({"type": "provenance", "data": provenance or collect_provenance()})
            wal.append({"type": "status", "status": "running", "wall_time": time.time()})
            try:
                child = subprocess.Popen(
                    command, env=env, start_new_session=True, stderr=subprocess.PIPE
                )
            except OSError as exc:
                print(f"wald: {exc}", file=sys.stderr)
                result = SubprocessResult(127, RunStatus.FAILED, str(exc))
            else:
                with child:
                    try:
                        profiler = ProcessTreeProfiler(child.pid, sample, sample_interval)
                        profiler.start()
                        try:
                            result = _supervise(child, state, cancel_event, preempt_grace_seconds)
                        finally:
                            profiler.stop()
                    except BaseException:
                        _signal_group(child.pid, signal.SIGKILL)
                        raise

            if imported_files_path and imported_files_path.exists():
                with suppress(OSError, ValueError):
                    imported = json.loads(imported_files_path.read_text(encoding="utf-8"))
                    if isinstance(imported, list) and imported:
                        wal.append({"type": "provenance", "data": {"imported_files": imported}})

            if result.status == RunStatus.COMPLETED and output_path and output_path.exists():
                objective = json.loads(output_path.read_text(encoding="utf-8"))
                result = SubprocessResult(
                    result.exit_code, result.status, result.stderr_tail, objective
                )
                if metric_name:
                    wal.append({"type": "summary", "values": {metric_name: objective}})
            if offline_experiment is not None:
                offline_experiment.update(
                    final_status=result.status,
                    exit_code=result.exit_code,
                    stderr_tail=result.stderr_tail or None,
                    objective_value=result.objective_value,
                )
                try:
                    atomic_write(wal.meta_path, wal.meta)
                except OSError as exc:
                    print(
                        f"wald: warning: could not update {wal.meta_path}: {exc}",
                        file=sys.stderr,
                    )
            wal.append(
                {
                    "type": "status",
                    "status": result.status,
                    "exit_code": result.exit_code,
                    "stderr_tail": result.stderr_tail or None,
                    "wall_time": time.time(),
                }
            )
            return result
        finally:
            wal.close()


def run_experiment_subprocess(
    *,
    run_id: str,
    experiment_id: str,
    method_id: str,
    project: str,
    entrypoint: str,
    kwargs: dict[str, Any],
    wal_dir: Path,
    ingest_url: str | None,
    api_key: str | None,
    metric_name: str | None = None,
    sample_interval: float = 2.0,
    shutdown: Shutdown | None = None,
    provenance: dict[str, Any] | None = None,
    preempt_grace_seconds: float | None = None,
    cancel_event: threading.Event | None = None,
    offline_experiment: dict[str, Any] | None = None,
) -> SubprocessResult:
    with tempfile.TemporaryDirectory(prefix="wald-") as directory:
        payload = Path(directory) / "payload.json"
        output = Path(directory) / "objective.json"
        imported = Path(directory) / "imported_files.json"
        repo_root = git_root()
        payload.write_text(
            json.dumps(
                {
                    "entrypoint": entrypoint,
                    "kwargs": kwargs,
                    "metric_name": metric_name,
                    "output_path": str(output),
                    "imported_files_path": str(imported),
                    "git_root": str(repo_root) if repo_root else None,
                }
            ),
            encoding="utf-8",
        )
        return _execute(
            [sys.executable, "-m", "wald.runner._child_entry", str(payload)],
            run_id=run_id,
            kind=RunKind.RUN,
            project=project,
            wal_dir=wal_dir,
            ingest_url=ingest_url,
            api_key=api_key,
            sample_interval=sample_interval,
            experiment_id=experiment_id,
            method_id=method_id,
            output_path=output,
            imported_files_path=imported,
            metric_name=metric_name,
            shutdown=shutdown,
            provenance=provenance,
            preempt_grace_seconds=preempt_grace_seconds,
            cancel_event=cancel_event,
            offline_experiment=offline_experiment,
        )


def run_dev_subprocess(
    command: list[str],
    *,
    dev_run_id: str,
    project: str | None,
    wal_dir: Path,
    ingest_url: str | None,
    api_key: str | None,
    sample_interval: float = 2.0,
    preempt_grace_seconds: float | None = None,
    dev_start: dict[str, Any] | None = None,
) -> SubprocessResult:
    return _execute(
        command,
        run_id=dev_run_id,
        dev_start=dev_start,
        provenance=dev_start.get("provenance") if dev_start else None,
        preempt_grace_seconds=preempt_grace_seconds,
        kind=RunKind.DEV,
        project=project,
        wal_dir=wal_dir,
        ingest_url=ingest_url,
        api_key=api_key,
        sample_interval=sample_interval,
    )
