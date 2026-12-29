"""Pull-based worker and direct method-major, seed-minor experiment dispatch."""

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
from urllib.parse import quote, urlencode

from wald.runner._http import (
    NETWORK_ERRORS,
    collect_provenance,
    compute_git_diff,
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
    run_experiment_subprocess,
)
from wald.spec import (
    generate_methods,
    load_experiment_yaml,
    resolve_run_kwargs,
    validate_entrypoint_kwargs,
)
from wald.types import DEFAULT_LEASE_SECONDS, ExperimentSpec, MethodRef, RunStatus


def collect_spec_code_diffs(
    spec: ExperimentSpec,
    *,
    base_url: str,
    api_key: str | None = None,
    agent_mode: bool = False,
) -> list[dict[str, Any]]:
    """Resolve carried-over method refs on the server and compute client-side git diffs."""
    refs: list[MethodRef] = []
    if spec.baseline_from is not None:
        refs.append(spec.baseline_from)
    refs.extend(spec.attach_methods)
    if not refs:
        return []

    diffs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for ref in refs:
        params: dict[str, str] = {}
        if agent_mode:
            params["project"] = spec.project
        if ref.experiment is not None:
            params["experiment"] = ref.experiment
        if ref.method is not None:
            params["method"] = ref.method
        qs = urlencode(params)
        if agent_mode:
            url = f"{base_url.rstrip('/')}/api/v1/agent/methods/resolve?{qs}"
        else:
            url = (
                f"{base_url.rstrip('/')}/api/v1/projects/{quote(spec.project, safe='')}/methods/resolve"
                + (f"?{qs}" if qs else "")
            )
        try:
            info = request_json(url, api_key=api_key if agent_mode else None, timeout=5)
        except NETWORK_ERRORS:
            continue
        mid = info.get("id")
        if not mid or mid in seen_ids:
            continue
        seen_ids.add(mid)
        diff = compute_git_diff(info.get("latest_git_sha"), info.get("imported_files") or ())
        if diff is not None:
            diff["base_method_id"] = mid
            diffs.append(diff)
    return diffs


def _heartbeat(
    stop: threading.Event,
    lease_lost: threading.Event,
    url: str,
    key: str | None,
    worker_id: str,
    run_id: str,
    seconds: int,
) -> None:
    body = {"run_id": run_id, "worker_id": worker_id, "lease_seconds": seconds}
    while not stop.wait(seconds / 3):
        try:
            request_json(url, body, api_key=key, timeout=min(10, seconds / 3))
        except NETWORK_ERRORS as exc:
            if isinstance(exc, HTTPError) and exc.code == 409:
                lease_lost.set()
                print(f"wald: lease lost for {run_id}, stopping child", file=sys.stderr)
                return
            print(f"wald: heartbeat for {run_id} failed: {exc}", file=sys.stderr)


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
    max_runs: int | None = None,
    poll_interval: float = 5.0,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    sample_interval: float = 2.0,
    preempt_grace_seconds: float | None = None,
    wal_dir: Path | None = None,
    run_index: int | None = None,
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
        "run_index": run_index,
        "lease_seconds": lease_seconds,
        "provenance": provenance,
    }
    results = []
    print("   run  status      exit  objective")
    with handle_shutdown() as shutdown:
        while not shutdown.signum and (max_runs is None or len(results) < max_runs):
            job = _agent_post(f"{url}/lease", lease, api_key, shutdown)
            if not job["leased"]:
                if run_index is not None:
                    status = job.get("run_status")
                    if status == "running":
                        _pause(poll_interval, shutdown)
                        continue
                    if status == "failed":
                        raise ValueError(f"Run {run_index} already failed")
                    break
                if job.get("experiment_done"):
                    break
                _pause(poll_interval, shutdown)
                continue
            run_id = job["run_id"]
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
                    run_id,
                    lease_seconds,
                ),
            )
            heartbeat.start()
            try:
                try:
                    result = run_experiment_subprocess(
                        run_id=run_id,
                        method_id=job["method_id"],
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
                        "run_id": run_id,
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
                    f"wald: warning: completion conflict (409) for {run_id}, lease lost",
                    file=sys.stderr,
                )
            results.append(result)
            _report(job["run_index"], result)
            if run_index is not None:
                break
    return results


def run_local_experiment(
    yaml_path: str | Path,
    *,
    run_index: int | None = None,
    offline: bool = False,
    server_url: str | None = None,
    ingest_url: str | None = None,
    api_key: str | None = None,
    sample_interval: float = 2.0,
    preempt_grace_seconds: float | None = None,
    wal_dir: Path | None = None,
) -> list[SubprocessResult]:
    spec = load_experiment_yaml(yaml_path)
    methods = generate_methods(spec)
    validate_entrypoint_kwargs(spec, methods)
    count = len(methods) * len(spec.seeds)
    if run_index is not None and not 0 <= run_index < count:
        raise ValueError(f"run-index must be in [0, {count})")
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
        if run_index is not None:
            print(
                "wald: warning: --run-index creates a new experiment without --experiment-id. "
                "For Slurm arrays, use wald create and "
                'wald agent <exp_id> --run-index "$SLURM_ARRAY_TASK_ID"',
                file=sys.stderr,
            )
        try:
            code_diffs = collect_spec_code_diffs(spec, base_url=url, api_key=key, agent_mode=True)
            created = request_json(
                f"{url}/api/v1/agent/experiments",
                {"raw_yaml": spec.raw_yaml, "provenance": provenance, "code_diffs": code_diffs},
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
                run_index=run_index,
                wal_dir=directory,
                sample_interval=sample_interval,
                preempt_grace_seconds=preempt_grace_seconds,
            )

    if spec.baseline_from is not None or spec.attach_methods:
        raise ValueError("baseline_from / attach_methods require online server access")

    experiment = f"exp_{uuid.uuid4().hex}"
    print(f"Offline {spec.project}/{spec.experiment}  WAL {directory}")
    print("   run  status      exit  objective")
    results = []
    with handle_shutdown() as shutdown:
        for index in range(count) if run_index is None else [run_index]:
            if shutdown.signum:
                break
            method_index, seed_index = divmod(index, len(spec.seeds))
            method = methods[method_index]
            result = run_experiment_subprocess(
                run_id=f"run_{uuid.uuid4().hex}",
                method_id=f"{experiment}_mth_{method_index}",
                experiment_id=experiment,
                project=spec.project,
                entrypoint=spec.entrypoint,
                kwargs=resolve_run_kwargs(spec, method, spec.seeds[seed_index]),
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
                    "run_index": index,
                    "provenance": provenance,
                },
            )
            _report(index, result)
            results.append(result)
    return results
