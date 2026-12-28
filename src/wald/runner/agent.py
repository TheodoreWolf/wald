"""Pull-based worker and direct arm-major, seed-minor experiment dispatch."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import uuid
from itertools import chain, repeat
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

from wald.runner._http import (
    NETWORK_ERRORS,
    collect_provenance,
    request_json,
    resolve_api_key,
    resolve_ingest_url,
    resolve_wal_dir,
    transient_error,
)
from wald.runner.subprocess_exec import (
    Shutdown,
    SubprocessResult,
    handle_shutdown,
    run_attempt_subprocess,
)
from wald.spec import (
    generate_arms,
    load_experiment_yaml,
    resolve_trial_kwargs,
    validate_entrypoint_kwargs,
)
from wald.types import DEFAULT_LEASE_SECONDS, RunStatus


def _heartbeat(
    stop: threading.Event,
    lease_lost: threading.Event,
    url: str,
    key: str | None,
    worker_id: str,
    attempt: str,
    seconds: int,
) -> None:
    body = {"attempt_id": attempt, "worker_id": worker_id, "lease_seconds": seconds}
    while not stop.wait(seconds / 3):
        try:
            request_json(url, body, api_key=key, timeout=min(10, seconds / 3))
        except NETWORK_ERRORS as exc:
            if isinstance(exc, HTTPError) and exc.code == 409:
                lease_lost.set()
                print(f"wald: lease lost for {attempt}, stopping child", file=sys.stderr)
                return
            print(f"wald: heartbeat for {attempt} failed: {exc}", file=sys.stderr)


def _pause(seconds: float, shutdown: Shutdown) -> None:
    until = time.monotonic() + seconds
    while not shutdown.signum and (remaining := until - time.monotonic()) > 0:
        time.sleep(min(remaining, 0.2))


def _agent_post(
    url: str,
    body: dict[str, Any],
    key: str | None,
    shutdown: Shutdown,
    max_retry_seconds: float | None = None,
) -> dict[str, Any]:
    deadline = None if max_retry_seconds is None else time.monotonic() + max_retry_seconds
    delays = chain((0.5, 1, 2, 4, 8, 15), repeat(30))
    while True:
        try:
            return request_json(url, body, api_key=key)
        except NETWORK_ERRORS as exc:
            if not transient_error(exc) and not (isinstance(exc, HTTPError) and exc.code == 429):
                raise
            delay = next(delays)
            if deadline is not None:
                delay = min(delay, deadline - time.monotonic())
            if shutdown.signum or delay <= 0:
                raise
            _pause(delay, shutdown)
            if shutdown.signum or (deadline is not None and time.monotonic() >= deadline):
                raise


def _report(index: int, result: SubprocessResult) -> None:
    value = "-" if result.objective_value is None else f"{result.objective_value:g}"
    print(f"{index:>6}  {result.status:<10}  {result.exit_code:>4}  {value}", flush=True)


def run_agent(
    experiment_id: str,
    *,
    ingest_url: str,
    api_key: str | None,
    worker_id: str | None = None,
    max_trials: int | None = None,
    poll_interval: float = 5.0,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    sample_interval: float = 2.0,
    preempt_grace_seconds: float | None = None,
    wal_dir: Path | None = None,
    trial_index: int | None = None,
) -> list[SubprocessResult]:
    if min(lease_seconds, sample_interval) <= 0 or poll_interval < 0:
        raise ValueError("Invalid lease, sample, or polling interval")
    directory = resolve_wal_dir(wal_dir)
    worker = worker_id or f"{socket.gethostname()}-{os.getpid()}"
    url = f"{ingest_url.rstrip('/')}/api/v1/agent"
    provenance = collect_provenance()
    lease = {
        "experiment_id": experiment_id,
        "worker_id": worker,
        "trial_index": trial_index,
        "lease_seconds": lease_seconds,
        "provenance": provenance,
    }
    results = []
    print(" trial  status      exit  objective")
    with handle_shutdown() as shutdown:
        while not shutdown.signum and (max_trials is None or len(results) < max_trials):
            job = _agent_post(f"{url}/lease", lease, api_key, shutdown)
            if not job["leased"]:
                if trial_index is not None:
                    status = job.get("trial_status")
                    if status == "running":
                        _pause(poll_interval, shutdown)
                        continue
                    if status == "failed":
                        raise ValueError(f"Trial {trial_index} already failed")
                    break
                if job.get("experiment_done"):
                    break
                _pause(poll_interval, shutdown)
                continue
            attempt = job["attempt_id"]
            stop = threading.Event()
            lease_lost = threading.Event()
            heartbeat = threading.Thread(
                target=_heartbeat,
                name="wald-heartbeat",
                daemon=True,
                args=(
                    stop,
                    lease_lost,
                    f"{url}/heartbeat",
                    api_key,
                    worker,
                    attempt,
                    lease_seconds,
                ),
            )
            heartbeat.start()
            try:
                try:
                    result = run_attempt_subprocess(
                        attempt_id=attempt,
                        trial_id=job["trial_id"],
                        arm_id=job["arm_id"],
                        experiment_id=experiment_id,
                        project=job["project"],
                        entrypoint=job["entrypoint"],
                        kwargs=job["kwargs"],
                        metric_name=(job.get("metric") or {}).get("name"),
                        wal_dir=directory,
                        ingest_url=ingest_url,
                        api_key=api_key,
                        sample_interval=sample_interval,
                        shutdown=shutdown,
                        cancel_event=lease_lost,
                        preempt_grace_seconds=preempt_grace_seconds,
                        provenance=provenance,
                    )
                except (OSError, ValueError, TypeError) as exc:
                    result = SubprocessResult(1, RunStatus.FAILED, str(exc))
            finally:
                stop.set()
                heartbeat.join(timeout=1)
            try:
                _agent_post(
                    f"{url}/complete",
                    {
                        "attempt_id": attempt,
                        "status": result.status,
                        "exit_code": result.exit_code,
                        "stderr_tail": result.stderr_tail or None,
                        "objective_value": result.objective_value,
                    },
                    api_key,
                    shutdown,
                )
            except HTTPError as exc:
                if exc.code != 409:
                    raise
                print(
                    f"wald: warning: completion conflict (409) for {attempt}, lease lost",
                    file=sys.stderr,
                )
            results.append(result)
            _report(job["trial_index"], result)
            if trial_index is not None:
                break
    return results


def run_local_experiment(
    yaml_path: str | Path,
    *,
    trial_index: int | None = None,
    offline: bool = False,
    server_url: str | None = None,
    ingest_url: str | None = None,
    api_key: str | None = None,
    sample_interval: float = 2.0,
    preempt_grace_seconds: float | None = None,
    wal_dir: Path | None = None,
) -> list[SubprocessResult]:
    spec = load_experiment_yaml(yaml_path)
    arms = generate_arms(spec)
    validate_entrypoint_kwargs(spec, arms)
    count = len(arms) * len(spec.seeds)
    if trial_index is not None and not 0 <= trial_index < count:
        raise ValueError(f"trial-index must be in [0, {count})")
    directory = resolve_wal_dir(wal_dir)
    provenance = collect_provenance()
    key = resolve_api_key(api_key)
    configured = (
        ingest_url
        or server_url
        or os.getenv("WALD_INGEST_URL")
        or os.getenv("WALD_SERVER_URL")
        or key
    )
    if configured and not offline and os.getenv("WALD_MODE") != "offline":
        url = resolve_ingest_url(ingest_url, server_url)
        if trial_index is not None:
            print(
                "wald: warning: --trial-index creates a new experiment without --experiment-id. "
                "For Slurm arrays, use wald create and "
                'wald agent <exp_id> --trial-index "$SLURM_ARRAY_TASK_ID"',
                file=sys.stderr,
            )
        try:
            created = request_json(
                f"{url}/api/v1/agent/experiments",
                {"raw_yaml": spec.raw_yaml, "provenance": provenance},
                api_key=key,
            )
        except NETWORK_ERRORS as exc:
            if not transient_error(exc):
                raise
            print(
                f"wald: warning: registration failed ({exc}), running offline. Use wald sync later.",
                file=sys.stderr,
            )
        else:
            print(f"experiment_id={created['experiment_id']}")
            return run_agent(
                created["experiment_id"],
                ingest_url=url,
                api_key=key,
                trial_index=trial_index,
                wal_dir=directory,
                sample_interval=sample_interval,
                preempt_grace_seconds=preempt_grace_seconds,
            )

    experiment = f"exp_{uuid.uuid4().hex}"
    print(f"Offline {spec.project}/{spec.experiment}  WAL {directory}")
    print(" trial  status      exit  objective")
    results = []
    with handle_shutdown() as shutdown:
        for index in range(count) if trial_index is None else [trial_index]:
            if shutdown.signum:
                break
            arm_index, seed_index = divmod(index, len(spec.seeds))
            arm = arms[arm_index]
            result = run_attempt_subprocess(
                attempt_id=f"att_{uuid.uuid4().hex}",
                trial_id=f"{experiment}_trial_{index}",
                arm_id=f"{experiment}_arm_{arm_index}",
                experiment_id=experiment,
                project=spec.project,
                entrypoint=spec.entrypoint,
                kwargs=resolve_trial_kwargs(spec, arm, spec.seeds[seed_index]),
                metric_name=spec.metric.name if spec.metric else None,
                wal_dir=directory,
                ingest_url=None,
                api_key=None,
                sample_interval=sample_interval,
                shutdown=shutdown,
                preempt_grace_seconds=preempt_grace_seconds,
                provenance=provenance,
                offline_experiment={
                    "experiment_id": experiment,
                    "raw_yaml": spec.raw_yaml,
                    "trial_index": index,
                    "provenance": provenance,
                },
            )
            _report(index, result)
            results.append(result)
    return results
