"""Command line interface for Wald."""

from __future__ import annotations

import argparse
import importlib
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from wald.runner._http import (
    NETWORK_ERRORS,
    collect_provenance,
    compute_git_diff,
    request_json,
    resolve_api_key,
    resolve_ingest_url,
    resolve_server_url,
    resolve_wal_dir,
    transient_error,
)
from wald.runner.agent import collect_spec_code_diffs, run_agent, run_local_experiment
from wald.runner.profiler import allocated_resources
from wald.runner.subprocess_exec import run_dev_subprocess
from wald.runner.sync import sync_wals
from wald.spec import load_experiment_yaml, validate_entrypoint_kwargs
from wald.types import (
    DEFAULT_CLUSTER_POLL_SECONDS,
    DEFAULT_DEV_TTL_DAYS,
    DEFAULT_LEASE_SECONDS,
    RunStatus,
)


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _run_index(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative run index")
    return parsed


def _seconds(value: str) -> float:
    parsed = float(value)
    if parsed <= 0 or not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("expected a positive interval in seconds")
    return parsed


def _parse_seeds(raw_values: list[str]) -> list[int]:
    seeds: list[int] = []
    for raw in raw_values:
        for part in raw.split(","):
            token = part.strip()
            if not token:
                continue
            try:
                seeds.append(int(token))
            except ValueError as exc:
                raise ValueError(f"Invalid seed '{token}': expected integer") from exc
    if not seeds:
        raise ValueError("Expected at least one integer seed")
    return list(dict.fromkeys(seeds))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wald", description="Run and monitor Wald experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("create", help="validate and register an experiment")
    create.add_argument("yaml", type=Path)
    create.add_argument(
        "--skip-validate", action="store_true", help="skip entrypoint import and binding"
    )
    add_seeds = commands.add_parser(
        "add-seeds", help="add more seed runs to an experiment or method"
    )
    add_seeds.add_argument("target_id", help="experiment ID (exp_...) or method ID (mth_...)")
    add_seeds.add_argument(
        "--seeds",
        nargs="+",
        required=True,
        help="comma- or space-separated integer seeds (e.g. 3,4,5)",
    )
    add_seeds.add_argument(
        "--method",
        help="when targeting an experiment, restrict to one method (ID, label, or 'baseline')",
    )
    methods_cmd = commands.add_parser("methods", help="list methods in a project")
    methods_cmd.add_argument("project")
    agent = commands.add_parser("agent", help="lease and run pending runs")
    agent.add_argument("experiment_id")
    agent.add_argument("--max-runs", "--max-trials", dest="max_runs", type=_positive)
    agent.add_argument("--poll-interval", type=_seconds, default=5.0)
    agent.add_argument("--lease-seconds", type=_positive, default=DEFAULT_LEASE_SECONDS)
    run = commands.add_parser("run", help="run a YAML experiment or one zero-based run")
    run.add_argument("yaml", type=Path)
    run.add_argument("--experiment-id", help="lease from an existing experiment")
    for sub in (agent, run):
        sub.add_argument("--run-index", "--trial-index", dest="run_index", type=_run_index)
    dev = commands.add_parser("dev", help="profile an arbitrary command after --")
    dev.add_argument("--project")
    dev.add_argument("--name")
    dev.add_argument("--ttl-days", type=_positive, default=DEFAULT_DEV_TTL_DAYS)
    for sub in (agent, run, dev):
        sub.add_argument(
            "--preempt-grace-seconds", type=float, default=os.getenv("WALD_PREEMPT_GRACE_SECONDS")
        )
        sub.add_argument("--sample-interval", type=_seconds, default=2.0)
    for sub in (run, dev):
        sub.add_argument("--offline", action="store_true", help="write only local WAL files")
    dev.add_argument("command", nargs=argparse.REMAINDER)
    serve = commands.add_parser("serve", help="start the dashboard and ingest listeners")
    serve.add_argument("--db", type=Path)
    serve.add_argument("--api-key")
    serve.add_argument("--ui-host", default="127.0.0.1")
    serve.add_argument("--ui-port", type=int, default=8000)
    serve.add_argument("--ingest-host", default="127.0.0.1")
    serve.add_argument("--ingest-port", type=int, default=8001)
    serve.add_argument("--single-port", action="store_true")
    serve.add_argument(
        "--allowed-hosts",
        help="comma-separated Host header allowlist for UI routes (or WALD_ALLOWED_HOSTS)",
    )
    serve.add_argument(
        "--max-preempted-attempts",
        type=_positive,
        default=5,
        help="maximum preempted retries per seed before marking it failed",
    )
    status = commands.add_parser("status", help="list projects or show experiment progress")
    status.add_argument("experiment_id", nargs="?")
    cluster = commands.add_parser("cluster", help="manage registered clusters")
    cluster_sub = cluster.add_subparsers(dest="cluster_action", required=True)
    cluster_sub.add_parser("list", help="list registered clusters")
    c_add = cluster_sub.add_parser("add", help="register a cluster")
    c_add.add_argument("name")
    c_add.add_argument("--health-url", help="optional HTTP(S) health URL to probe")
    c_add.add_argument(
        "--poll-interval",
        type=_positive,
        default=DEFAULT_CLUSTER_POLL_SECONDS,
        help="background poll interval in seconds (default 120)",
    )
    c_rm = cluster_sub.add_parser("remove", help="unregister a cluster")
    c_rm.add_argument("name")
    c_ping = cluster_sub.add_parser("ping", help="check registered clusters now")
    c_ping.add_argument("name", nargs="?")
    sync = commands.add_parser("sync", help="upload unsent WAL events")
    sync.add_argument("path", type=Path, nargs="?")
    commands.add_parser("doctor", help="check configuration, listeners and hardware visibility")
    return parser


def _dev(args: argparse.Namespace) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("wald dev requires a command after --")
    key = resolve_api_key()
    start = {
        "project": args.project,
        "name": args.name,
        "command": command,
        "config": {},
        "ttl_days": args.ttl_days,
        "provenance": collect_provenance(),
    }
    url = None
    run_id = f"dev_{uuid.uuid4().hex}"
    if not args.offline and os.getenv("WALD_MODE") != "offline":
        url = resolve_ingest_url()
        try:
            started = request_json(f"{url}/api/v1/ingest/dev/start", start, api_key=key)
        except NETWORK_ERRORS as exc:
            if not transient_error(exc):
                raise
            print(
                f"wald: warning: registration failed ({exc}), running offline. Use wald sync later.",
                file=sys.stderr,
            )
            url = None
        else:
            run_id = started["dev_run_id"]
    print(f"dev_run_id={run_id}", flush=True)
    result = run_dev_subprocess(
        command,
        dev_run_id=run_id,
        dev_start=start,
        preempt_grace_seconds=args.preempt_grace_seconds,
        project=args.project,
        wal_dir=resolve_wal_dir(),
        ingest_url=url,
        api_key=key,
        sample_interval=args.sample_interval,
    )
    return result.exit_code if result.exit_code >= 0 else 128 - result.exit_code


def _add_seeds(args: argparse.Namespace) -> None:
    seeds = _parse_seeds(args.seeds)
    ingest_only = not os.getenv("WALD_SERVER_URL") and bool(os.getenv("WALD_INGEST_URL"))
    key = resolve_api_key()
    code_diff: dict[str, Any] | None = None

    # Best-effort fetch of target method's latest git_sha & imported_files for intra-method diff
    try:
        if ingest_only:
            base_url = resolve_ingest_url()
            if args.target_id.startswith(("mth_", "arm_")):
                info = request_json(
                    f"{base_url}/api/v1/agent/methods/{quote(args.target_id, safe='')}",
                    api_key=key,
                    timeout=5,
                )
                code_diff = compute_git_diff(
                    info.get("latest_git_sha"), info.get("imported_files") or ()
                )
        else:
            base_url = resolve_server_url()
            if args.target_id.startswith(("mth_", "arm_")):
                info = request_json(
                    f"{base_url}/api/v1/methods/{quote(args.target_id, safe='')}", timeout=5
                )
                code_diff = compute_git_diff(
                    info.get("latest_git_sha"), info.get("imported_files") or ()
                )
            else:
                exp = request_json(
                    f"{base_url}/api/v1/experiments/{quote(args.target_id, safe='')}", timeout=5
                )
                methods = exp.get("methods") or []
                chosen = None
                if args.method:
                    sel = args.method.strip()
                    chosen = next(
                        (
                            m
                            for m in methods
                            if m["id"] == sel
                            or m["label"] == sel
                            or (sel.lower() == "baseline" and m["is_baseline"])
                        ),
                        None,
                    )
                elif methods:
                    chosen = methods[0]
                if chosen:
                    info = request_json(
                        f"{base_url}/api/v1/methods/{quote(chosen['id'], safe='')}", timeout=5
                    )
                    code_diff = compute_git_diff(
                        info.get("latest_git_sha"), info.get("imported_files") or ()
                    )
    except NETWORK_ERRORS:
        pass

    if ingest_only:
        data = request_json(
            f"{resolve_ingest_url()}/api/v1/agent/seeds",
            {
                "target_id": args.target_id,
                "seeds": seeds,
                "method_selector": args.method,
                "code_diff": code_diff,
            },
            api_key=key,
        )
    elif args.target_id.startswith(("mth_", "arm_")):
        data = request_json(
            f"{resolve_server_url()}/api/v1/methods/{quote(args.target_id, safe='')}/seeds",
            {"seeds": seeds, "code_diff": code_diff},
        )
    else:
        data = request_json(
            f"{resolve_server_url()}/api/v1/experiments/{quote(args.target_id, safe='')}/seeds",
            {"seeds": seeds, "method_selector": args.method, "code_diff": code_diff},
        )

    indices = data.get("run_indices") or []
    idx_str = f"{indices[0]}..{indices[-1]}" if len(indices) > 1 else (str(indices[0]) if indices else "-")
    print(
        f"target={data['target_id']}  added={data['added_runs']}  "
        f"reused={data['reused_runs']}  run_indices={idx_str}"
    )


def _methods(project: str) -> None:
    url = f"{resolve_server_url()}/api/v1/projects/{quote(project, safe='')}/methods"
    methods = request_json(url)["methods"]
    for m in methods:
        sha = (m.get("latest_git_sha") or "-")[:8]
        seeds = f"{len(m.get('completed_seeds', []))}/{len(m.get('seeds', []))}"
        print(
            f"{m['id']}  {m.get('name') or '-'}  {m['entrypoint']}  "
            f"seeds={seeds}  sha={sha}"
        )


def _status(experiment_id: str | None) -> None:
    url = f"{resolve_server_url()}/api/v1"
    if not experiment_id:
        for project in request_json(f"{url}/projects")["projects"]:
            print(
                f"{project.get('name', project.get('project'))}  "
                f"experiments={project.get('experiment_count', 0)}  "
                f"running={project.get('active_runs', 0)}  dev={project.get('active_dev_runs', 0)}"
            )
        return
    data = request_json(f"{url}/experiments/{quote(experiment_id, safe='')}")
    print(f"{data.get('name', experiment_id)}  {data.get('status', '')}")
    if data.get("hypothesis") or data.get("hypothesis_status"):
        verdict = data.get("hypothesis_status") or "unreviewed"
        statement = data.get("hypothesis") or "-"
        print(f"hypothesis [{verdict}]: {statement}")
    counts = data.get("progress") or data.get("counts") or {}
    if not counts:
        for run in data.get("runs", []):
            if run.get("is_latest") and not run.get("archived"):
                status = run.get("effective_status") or run["status"]
                counts[status] = counts.get(status, 0) + 1
    print("  ".join(f"{key}={value}" for key, value in counts.items()))


def _cluster(args: argparse.Namespace) -> None:
    url = f"{resolve_server_url()}/api/v1"
    if args.cluster_action == "list":
        for item in request_json(f"{url}/clusters")["clusters"]:
            extra = item.get("health_url") or "telemetry-only"
            print(
                f"{item['name']}  status={item['status']}  "
                f"poll={item['poll_interval_seconds']}s  {extra}"
            )
    elif args.cluster_action == "add":
        item = request_json(
            f"{url}/clusters",
            {
                "name": args.name,
                "health_url": args.health_url,
                "poll_interval_seconds": args.poll_interval,
            },
        )
        print(f"registered={item['name']}  status={item['status']}")
    elif args.cluster_action == "remove":
        request_json(f"{url}/clusters/{quote(args.name, safe='')}", method="DELETE")
        print(f"removed={args.name}")
    elif args.cluster_action == "ping":
        data = request_json(f"{url}/clusters/ping", {"name": args.name})
        for item in data.get("clusters", []):
            if args.name and item["name"].lower() != args.name.lower():
                continue
            print(
                f"{item['name']}  status={item['status']}  "
                f"running={item['running_runs'] + item['running_dev_runs']}  "
                f"recent={item['recently_finished_runs'] + item['recently_finished_dev_runs']}"
            )


def _doctor() -> int:
    key = resolve_api_key()
    print(f"WALD_API_KEY={'set' if key else 'unset'}  WALD_DIR={resolve_wal_dir()}")
    print(
        f"WALD_MODE={os.getenv('WALD_MODE', 'unset')}  CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', 'unset')}"
    )
    for package in ("pynvml", "psutil"):
        try:
            importlib.import_module(package)
        except (ImportError, OSError):
            print(f"{package}: unavailable (optional)")
        else:
            print(f"{package}: installed")
    provenance = collect_provenance()
    cores, memory = allocated_resources()
    print(f"GPU count={provenance['gpu_count']}  model={provenance['gpu_model'] or '-'}")
    print(f"CPU cores={cores:g}  RAM limit (MB)={memory or 'unknown'}")
    failed = False
    for label, url, token in (
        ("WALD_SERVER_URL", f"{resolve_server_url()}/api/v1/health", None),
        ("WALD_INGEST_URL", f"{resolve_ingest_url()}/api/v1/ingest/health", key),
    ):
        if label == "WALD_SERVER_URL" and not os.getenv(label) and os.getenv("WALD_INGEST_URL"):
            print("WALD_SERVER_URL skipped (unset on ingest-only node)")
            continue
        try:
            healthy = request_json(url, api_key=token, timeout=3).get("ok")
            print(f"{label} {url} {'ok' if healthy else 'unhealthy'}")
            failed |= not healthy
        except NETWORK_ERRORS as exc:
            print(f"{label} {url} {exc}")
            failed = True
    return int(failed)


def _dispatch(args: argparse.Namespace) -> int:
    grace = getattr(args, "preempt_grace_seconds", None)
    if grace is not None and (not math.isfinite(grace) or grace < 0):
        raise ValueError("Expected a finite, non-negative preemption grace period")
    if args.action == "serve":
        try:
            from wald.server.app import run_server
        except ImportError as exc:
            raise ValueError("Install wald[server] to use wald serve") from exc
        run_server(
            db_path=args.db or resolve_wal_dir() / "wald.sqlite3",
            api_key=resolve_api_key(args.api_key),
            ui_host=args.ui_host,
            ui_port=args.ui_port,
            ingest_host=args.ingest_host,
            ingest_port=args.ingest_port,
            single_port=args.single_port,
            allowed_hosts=args.allowed_hosts,
            max_preempted_attempts=args.max_preempted_attempts,
        )
    elif args.action == "create":
        spec = load_experiment_yaml(args.yaml)
        if not args.skip_validate:
            validate_entrypoint_kwargs(spec)
        ingest_only = not os.getenv("WALD_SERVER_URL") and bool(os.getenv("WALD_INGEST_URL"))
        key = resolve_api_key()
        base_url = resolve_ingest_url() if ingest_only else resolve_server_url()
        code_diffs = collect_spec_code_diffs(
            spec, base_url=base_url, api_key=key, agent_mode=ingest_only
        )
        payload = {
            "raw_yaml": spec.raw_yaml,
            "provenance": collect_provenance(),
            "code_diffs": code_diffs,
        }
        if ingest_only:
            data = request_json(f"{base_url}/api/v1/agent/experiments", payload, api_key=key)
        else:
            data = request_json(f"{base_url}/api/v1/experiments", payload)
        reused = data.get("reused_run_count", 0)
        queued = data.get("queued_run_count", data["run_count"])
        extra = f" (queued={queued}, reused={reused})" if reused else ""
        print(
            f"experiment_id={data['experiment_id']}  methods={data['method_count']}  "
            f"runs={data['run_count']}{extra}  varying_keys={', '.join(data['varying_keys']) or '-'}"
        )
    elif args.action == "add-seeds":
        _add_seeds(args)
    elif args.action == "methods":
        _methods(args.project)
    elif args.action == "agent" or (args.action == "run" and args.experiment_id):
        if args.action == "run" and (args.offline or os.getenv("WALD_MODE") == "offline"):
            raise ValueError("--experiment-id requires online access")
        results = run_agent(
            args.experiment_id,
            ingest_url=resolve_ingest_url(),
            api_key=resolve_api_key(),
            max_runs=getattr(args, "max_runs", None),
            poll_interval=getattr(args, "poll_interval", 5.0),
            lease_seconds=getattr(args, "lease_seconds", DEFAULT_LEASE_SECONDS),
            run_index=args.run_index,
            preempt_grace_seconds=args.preempt_grace_seconds,
            sample_interval=args.sample_interval,
        )
        return int(any(result.status != RunStatus.COMPLETED for result in results))
    elif args.action == "run":
        results = run_local_experiment(
            args.yaml,
            run_index=args.run_index,
            offline=args.offline,
            preempt_grace_seconds=args.preempt_grace_seconds,
            sample_interval=args.sample_interval,
        )
        return int(any(result.status != RunStatus.COMPLETED for result in results))
    elif args.action == "dev":
        return _dev(args)
    elif args.action == "status":
        _status(args.experiment_id)
    elif args.action == "cluster":
        _cluster(args)
    elif args.action == "sync":
        return sync_wals(args.path)
    elif args.action == "doctor":
        return _doctor()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except NETWORK_ERRORS as exc:
        print(f"wald: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
