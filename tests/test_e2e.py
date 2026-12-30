"""End-to-end integration tests across wald client, runner, profiler, CLI, and split server."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

import wald
from wald.client.read import Client
from wald.client.runtime import reset_runtime
from wald.runner._http import request_json
from wald.runner.agent import run_agent
from wald.runner.cli import main as cli_main
from wald.server.app import create_ingest_app, create_ui_app
from wald.server.db import Database
from wald.server.sse import SSEBroker


def e2e_train(lr: float, clip_eps: float = 0.2, seed: int = 0, fail_once_dir: str = "") -> float:
    """Realistic training entrypoint invoked in a fresh child subprocess."""
    if fail_once_dir:
        marker = Path(fail_once_dir) / f"failed_lr_{lr}_seed_{seed}.flag"
        if not marker.exists():
            marker.write_text("boom", encoding="utf-8")
            raise RuntimeError("CUDA out of memory while allocating tensor")

    score = 0.0
    for step in range(4):
        with wald.section("data", step=step):
            time.sleep(0.002)
        with wald.section("step", step=step):
            time.sleep(0.003)
        loss = max(0.01, 1.0 / (step + 1) - lr * 10 + seed * 0.01)
        score = 10.0 + lr * 1000.0 - clip_eps + seed * 0.1 + step
        wald.log({"train/loss": loss, "eval/return": score}, step=step)
    wald.log_summary({"eval/return": score})
    return score


class _FakeScalar:
    """Duck-typed 0-d JAX/PyTorch/NumPy scalar."""

    def __init__(self, value: int | float) -> None:
        self._value = value

    def item(self) -> int | float:
        return self._value


def e2e_array_scalar_train(lr: float, seed: int = 0) -> _FakeScalar:
    for i in range(3):
        with wald.section("data"):
            time.sleep(0.001)
        with wald.section("step"):
            time.sleep(0.002)
        wald.log({"train/loss": _FakeScalar(1.0 / (i + 1) + lr + seed * 0.01)})
    return _FakeScalar(42.5 + seed)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, *, api_key: str | None = None, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            res = request_json(url, api_key=api_key, timeout=1.0)
            if res.get("ok"):
                return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.05)
    raise RuntimeError(f"Server at {url} did not become ready: {last_err}")


@contextmanager
def live_split_server(
    tmp_path: Path, api_key: str = "e2e-test-secret-token"
) -> Iterator[tuple[str, str, str, Database]]:
    db = Database(tmp_path / "wald.sqlite3")
    broker = SSEBroker()
    ui_port = _free_port()
    ingest_port = _free_port()

    ui_server = uvicorn.Server(
        uvicorn.Config(
            create_ui_app(db, broker),
            host="127.0.0.1",
            port=ui_port,
            log_level="error",
        )
    )
    ingest_server = uvicorn.Server(
        uvicorn.Config(
            create_ingest_app(db, broker, api_key),
            host="127.0.0.1",
            port=ingest_port,
            log_level="error",
        )
    )
    ui_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    ingest_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    t_ui = threading.Thread(target=ui_server.run, daemon=True)
    t_ingest = threading.Thread(target=ingest_server.run, daemon=True)
    t_ui.start()
    t_ingest.start()

    ui_url = f"http://127.0.0.1:{ui_port}"
    ingest_url = f"http://127.0.0.1:{ingest_port}"
    try:
        _wait_ready(f"{ui_url}/api/v1/health")
        _wait_ready(f"{ingest_url}/api/v1/ingest/health", api_key=api_key)
        yield ui_url, ingest_url, api_key, db
    finally:
        ui_server.should_exit = True
        ingest_server.should_exit = True
        t_ui.join(timeout=5.0)
        t_ingest.join(timeout=5.0)
        db.close()


def test_e2e_oat_experiment_agent_profiling_and_read_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "exp.yaml"
    yaml_path.write_text(
        """
project: demo-e2e
experiment: oat-smoke
entrypoint: tests.test_e2e:e2e_train
metric: { name: eval/return, goal: maximize }
kwargs:
  lr: 3.0e-4
  clip_eps: 0.2
seeds: [0, 1]
sweep:
  method: oat
  factors:
    lr: [1.0e-4, 1.0e-3]
""",
        encoding="utf-8",
    )

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))

        # 1. Create experiment via CLI (pre-flight signature validation runs!)
        assert cli_main(["create", str(yaml_path)]) == 0
        client = Client(ui_url)
        projects = client.projects()
        assert len(projects) == 1
        assert projects[0]["name"] == "demo-e2e"
        assert projects[0]["experiment_count"] == 1

        proj = client.project("demo-e2e")
        exp_id = proj["experiments"][0]["id"]

        # 2. Run pull-based agent across all 3 arms * 2 seeds = 6 trials
        results = run_agent(
            exp_id,
            ingest_url=ingest_url,
            api_key=api_key,
            sample_interval=0.2,
            wal_dir=tmp_path / "wal",
        )
        assert len(results) == 6
        assert all(r.status == "completed" for r in results)

        # 3. Verify Experiment detail, aggregated curves, system/prof curves, results, CSV, and export
        exp_client = client.experiment(exp_id)
        info = exp_client.info()
        assert info["status"] == "completed"
        assert info["progress"]["completed"] == 6
        assert info["varying_keys"] == ["lr"]
        assert len(info["methods"]) == 3

        agg = exp_client.metrics(group="experiment", aggregate="mean_std")
        assert "train/loss" in agg["metric_keys"]
        assert "eval/return" in agg["metric_keys"]
        assert len(agg["series"]["eval/return"]) == 3
        assert all(s["n_seeds"] == 2 for s in agg["series"]["eval/return"])
        assert any(s["is_baseline"] and s["label"] == "baseline" for s in agg["series"]["eval/return"])

        # Tier 2 prof/* + Tier 1 sys/* metrics present under system group
        sys_metrics = exp_client.metrics(group="system", aggregate="none")
        assert "prof/jit_compile_ms" in sys_metrics["metric_keys"]
        assert "prof/step_ms" in sys_metrics["metric_keys"]
        assert "prof/steps_per_sec" in sys_metrics["metric_keys"]
        assert "prof/section/data_ms" in sys_metrics["metric_keys"]
        assert any(k.startswith("sys/cpu/") or k.startswith("sys/mem/") for k in sys_metrics["metric_keys"])

        # Results table & CSV
        table = exp_client.results()
        assert len(table["rows"]) == 3
        for row in table["rows"]:
            assert row["metrics"]["eval/return"]["n"] == 2
        from urllib.request import urlopen

        with urlopen(f"{ui_url}/api/v1/experiments/{exp_id}/results.csv", timeout=5) as resp:
            csv_text = resp.read().decode("utf-8")
        assert "method_id,label,lr," in csv_text
        assert "baseline" in csv_text

        # Read client tidy records
        records = exp_client.to_records(keys=["eval/return"])
        assert len(records) == 6 * 4  # 6 trials * 4 steps
        assert all(r["metric_key"] == "eval/return" for r in records)

        # CLI status check succeeds
        assert cli_main(["status", exp_id]) == 0


def test_e2e_dev_runs_isolated_from_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))
        reset_runtime()

        # 1. In-Python wald.dev() context manager
        with wald.dev(project="demo-e2e", name="py-dev-check", config={"note": "smoke"}) as run:
            dev_id_1 = run.run_id
            wald.log({"debug/grad_norm": 1.25}, step=0)
            wald.log({"debug/grad_norm": 0.75}, step=1)
        assert dev_id_1.startswith("dev_")

        # 2. CLI `wald dev -- <cmd>` on a script that NEVER imports wald (still profiled!)
        rc = cli_main(
            [
                "dev",
                "--project",
                "demo-e2e",
                "--name",
                "cli-scratch",
                "--sample-interval",
                "0.1",
                "--",
                sys.executable,
                "-c",
                "import time; time.sleep(0.25)",
            ]
        )
        assert rc == 0

        # 3. Direct script run with WALD_MODE=dev (routes ambient wald.log to Dev tab!)
        env = os.environ.copy()
        env["WALD_MODE"] = "dev"
        env["WALD_PROJECT"] = "demo-e2e"
        env["WALD_INGEST_URL"] = ingest_url
        env["WALD_API_KEY"] = api_key
        env["WALD_DIR"] = str(tmp_path / "wal")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import wald; wald.log({'repro/loss': 0.5}, step=0); wald.flush_and_close()",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        # Verify all 3 appear in Dev/Debug runs, while Experiments list stays empty!
        client = Client(ui_url)
        dev_runs = client.dev_runs(project="demo-e2e")
        assert len(dev_runs) == 3
        proj = client.project("demo-e2e")
        assert proj["experiment_count"] == 0
        assert proj["experiments"] == []
        assert proj["dev_run_count"] == 3

        # Verify CLI dev run collected Tier 1 sys/* metrics without importing wald
        cli_dev = next(r for r in dev_runs if r["name"] == "cli-scratch")
        sys_series = request_json(
            f"{ui_url}/api/v1/dev/{cli_dev['id']}/metrics?group=system"
        )
        assert any(k.startswith("sys/") for k in sys_series["metric_keys"])


def test_e2e_oom_isolation_and_split_listener_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_dir = tmp_path / "fail_flags"
    fail_dir.mkdir()
    yaml_path = tmp_path / "oom.yaml"
    yaml_path.write_text(
        f"""
project: fault-iso
experiment: oom-check
entrypoint: tests.test_e2e:e2e_train
metric: {{ name: eval/return, goal: maximize }}
kwargs:
  lr: 1.0e-3
  fail_once_dir: "{fail_dir}"
seeds: [0]
sweep:
  method: single
""",
        encoding="utf-8",
    )

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))

        # Split-listener auth + route isolation checks
        from urllib.error import HTTPError

        with pytest.raises(HTTPError) as exc_unauth:
            request_json(f"{ingest_url}/api/v1/ingest/health")
        assert exc_unauth.value.code == 401

        with pytest.raises(HTTPError) as exc_ui_on_ingest:
            request_json(f"{ingest_url}/api/v1/projects", api_key=api_key)
        assert exc_ui_on_ingest.value.code == 404

        with pytest.raises(HTTPError) as exc_ingest_on_ui:
            request_json(f"{ui_url}/api/v1/ingest/health", api_key=api_key)
        assert exc_ingest_on_ui.value.code == 404

        # Create & run attempt that hits OOM error — parent agent survives & records oom + stderr tail
        assert cli_main(["create", str(yaml_path)]) == 0
        exp_id = Client(ui_url).project("fault-iso")["experiments"][0]["id"]
        results = run_agent(
            exp_id,
            ingest_url=ingest_url,
            api_key=api_key,
            sample_interval=0.2,
            wal_dir=tmp_path / "wal",
        )
        assert len(results) == 1
        assert results[0].status == "oom"
        assert "CUDA out of memory" in results[0].stderr_tail

        info = Client(ui_url).experiment(exp_id).info()
        assert info["status"] == "failed"
        assert info["runs"][0]["status"] == "oom"
        assert "CUDA out of memory" in (info["runs"][0]["stderr_tail"] or "")


def test_e2e_sse_live_events_and_static_spa_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from urllib.request import urlopen

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))
        reset_runtime()

        # Verify built static frontend & SPA fallback when static bundle is present
        static_index = Path(__file__).resolve().parents[1] / "src/wald/server/static/index.html"
        if static_index.is_file():
            with urlopen(f"{ui_url}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                assert "<title>" in html and "wald" in html.lower()
            with urlopen(f"{ui_url}/experiments/exp_nonexistent_spa_route", timeout=5) as resp:
                assert resp.status == 200
                assert "<div id=\"root\">" in resp.read().decode("utf-8")
            with urlopen(f"{ui_url}/manifest.webmanifest", timeout=5) as resp:
                assert resp.status == 200

        # Subscribe to live SSE stream and confirm dev run metric events arrive
        received: list[str] = []
        ready = threading.Event()
        stop = threading.Event()

        def consume_sse() -> None:
            with urlopen(f"{ui_url}/api/v1/sse?project=sse-proj", timeout=5) as resp:
                for raw in resp:
                    line = raw.decode("utf-8").strip()
                    if line.startswith("event:"):
                        ev = line.split(":", 1)[1].strip()
                        received.append(ev)
                        if ev == "ping":
                            ready.set()
                        if ev == "metrics" or stop.is_set():
                            break

        reader = threading.Thread(target=consume_sse, daemon=True)
        reader.start()
        assert ready.wait(timeout=3.0), "SSE stream did not emit initial ping"

        with wald.dev(project="sse-proj", name="live-sse-test"):
            wald.log({"train/loss": 0.42}, step=0)
            wald.flush(timeout=5.0)

        reader.join(timeout=5.0)
        stop.set()
        assert "metrics" in received


def test_e2e_outage_longer_than_lease_preserves_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "exp.yaml"
    yaml_path.write_text(
        """
project: outage-proj
experiment: lease-outage
entrypoint: tests.test_e2e:e2e_train
metric: { name: eval/return, goal: maximize }
kwargs:
  lr: 1e-3
seeds: [0]
sweep:
  method: single
""",
        encoding="utf-8",
    )
    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)

        assert cli_main(["create", str(yaml_path)]) == 0
        exp_id = Client(ui_url).project("outage-proj")["experiments"][0]["id"]

        lease = request_json(
            f"{ingest_url}/api/v1/agent/lease",
            {"experiment_id": exp_id, "worker_id": "worker-1", "lease_seconds": 1},
            api_key=api_key,
        )
        assert lease["leased"] is True
        run_id = lease["run_id"]

        # Simulate server outage longer than the 1s lease with no competing worker.
        time.sleep(1.3)

        hb = request_json(
            f"{ingest_url}/api/v1/agent/heartbeat",
            {"run_id": run_id, "worker_id": "worker-1", "lease_seconds": 10},
            api_key=api_key,
        )
        assert hb["ok"] is True

        done = request_json(
            f"{ingest_url}/api/v1/agent/complete",
            {
                "run_id": run_id,
                "status": "completed",
                "exit_code": 0,
                "objective_value": 99.5,
            },
            api_key=api_key,
        )
        assert done["ok"] is True
        assert done["run_status"] == "completed"
        info = Client(ui_url).experiment(exp_id).info()
        assert info["status"] == "completed"
        assert info["best_metric"] == pytest.approx(99.5)


def test_e2e_lost_ack_dedup_and_offline_wald_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wal_dir = tmp_path / "offline_wal"
    yaml_path = tmp_path / "offline_exp.yaml"
    yaml_path.write_text(
        """
project: sync-proj
experiment: offline-replay
entrypoint: tests.test_e2e:e2e_array_scalar_train
metric: { name: eval/score, goal: maximize }
kwargs:
  lr: 1e-4
seeds: [0]
sweep:
  method: single
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("WALD_DIR", str(wal_dir))
    monkeypatch.delenv("WALD_SERVER_URL", raising=False)
    monkeypatch.delenv("WALD_INGEST_URL", raising=False)
    monkeypatch.delenv("WALD_API_KEY", raising=False)

    # Run both an offline experiment (with array scalars + unstepped sections!) and offline dev run
    assert cli_main(["run", str(yaml_path), "--offline", "--sample-interval", "0.1"]) == 0
    assert (
        cli_main(
            [
                "dev",
                "--project",
                "sync-proj",
                "--name",
                "offline-dev",
                "--offline",
                "--sample-interval",
                "0.1",
                "--",
                sys.executable,
                "-c",
                "import wald; wald.log({'dbg/x': 3.5}, step=0); wald.flush_and_close()",
            ]
        )
        == 0
    )

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)

        # Sync offline WALs into live server, then re-sync to verify idempotency
        assert cli_main(["sync", str(wal_dir)]) == 0
        assert cli_main(["sync", str(wal_dir)]) == 0

        client = Client(ui_url)
        proj = client.project("sync-proj")
        assert proj["experiment_count"] == 1
        assert proj["dev_run_count"] == 1

        exp_id = proj["experiments"][0]["id"]
        exp_client = client.experiment(exp_id)
        info = exp_client.info()
        assert info["status"] == "completed"
        assert info["best_metric"] == pytest.approx(42.5)
        (run,) = info["runs"]
        assert run["started_at"] < run["finished_at"]

        # Verify steps are 0, 1, 2 (M2: unstepped section() did not advance global step)
        # and zero duplicate points after re-sync!
        loss_records = exp_client.to_records(keys=["train/loss"])
        assert [r["step"] for r in loss_records] == [0, 1, 2]

        # Explicit lost-ack duplicate replay check on ingest endpoint
        dev_id = client.dev_runs("sync-proj")[0]["id"]
        payload = {
            "run_id": dev_id,
            "run_kind": "dev",
            "stream_id": "dup-stream",
            "events": [
                {"type": "metrics", "step": 10, "wall_time": 100.0, "wal_offset": 50, "values": {"m": 1.0}},
                {"type": "metrics", "step": 11, "wall_time": 101.0, "wal_offset": 100, "values": {"m": 2.0}},
            ],
        }
        r1 = request_json(f"{ingest_url}/api/v1/ingest/batch", payload, api_key=api_key, compress=True)
        r2 = request_json(f"{ingest_url}/api/v1/ingest/batch", payload, api_key=api_key, compress=True)
        assert r1["accepted"] == 2 and r1["skipped"] == 0
        assert r2["accepted"] == 0 and r2["skipped"] == 2
        dev_metrics = request_json(f"{ui_url}/api/v1/dev/{dev_id}/metrics?keys=m")
        assert dev_metrics["series"]["m"][0]["x"] == [10, 11]


def test_wheel_contains_prebuilt_static_dashboard(tmp_path: Path) -> None:
    import zipfile

    repo_root = Path(__file__).resolve().parents[1]
    static_index = repo_root / "src/wald/server/static/index.html"
    if not static_index.is_file():
        pytest.skip("Prebuilt frontend static bundle not present")

    out_dir = tmp_path / "dist"
    proc = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    wheels = list(out_dir.glob("wald_ml-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
    assert "wald/server/static/index.html" in names
    assert "wald/server/static/manifest.webmanifest" in names


def test_e2e_experiment_hypothesis_and_verdict_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    yaml_path = tmp_path / "hyp.yaml"
    yaml_path.write_text(
        """
project: hyp-e2e
experiment: clip-ablation
hypothesis: "Smaller clip_eps lowers variance across seeds"
entrypoint: tests.test_e2e:e2e_train
metric: { name: eval/return, goal: maximize }
kwargs:
  lr: 3.0e-4
  clip_eps: 0.2
seeds: [0]
sweep:
  method: single
""",
        encoding="utf-8",
    )

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)

        assert cli_main(["create", str(yaml_path)]) == 0
        client = Client(ui_url)
        proj = client.project("hyp-e2e")
        exp = proj["experiments"][0]
        exp_id = exp["id"]
        assert exp["hypothesis"] == "Smaller clip_eps lowers variance across seeds"
        assert exp["hypothesis_status"] is None

        # Update hypothesis verdict via UI PATCH endpoint
        import json
        from urllib.request import Request, urlopen

        req = Request(
            f"{ui_url}/api/v1/experiments/{exp_id}",
            data=json.dumps({"hypothesis_status": "validated"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PATCH",
        )
        with urlopen(req, timeout=5) as resp:
            patched = json.loads(resp.read().decode("utf-8"))
        assert patched["hypothesis_status"] == "validated"
        assert patched["hypothesis"] == "Smaller clip_eps lowers variance across seeds"

        # Verify read client & CLI status reflect the verdict
        info = client.experiment(exp_id).info()
        assert info["hypothesis_status"] == "validated"
        capsys.readouterr()
        assert cli_main(["status", exp_id]) == 0
        out = capsys.readouterr().out
        assert "hypothesis [validated]: Smaller clip_eps lowers variance across seeds" in out


def test_e2e_active_experiments_and_cluster_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    yaml_path = tmp_path / "active_exp.yaml"
    yaml_path.write_text(
        """
project: active-e2e
experiment: cluster-check
entrypoint: tests.test_e2e:e2e_train
metric: { name: eval/return, goal: maximize }
kwargs:
  lr: 3.0e-4
  clip_eps: 0.2
seeds: [0]
sweep:
  method: single
""",
        encoding="utf-8",
    )
    wal_dir = tmp_path / "wal"
    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(wal_dir))
        monkeypatch.setenv("WALD_CLUSTER", "cluster-a")

        assert cli_main(["cluster", "add", "cluster-a", "--poll-interval", "180"]) == 0
        assert "registered=cluster-a" in capsys.readouterr().out

        assert cli_main(["cluster", "list"]) == 0
        assert "cluster-a" in capsys.readouterr().out

        # Run the experiment end-to-end on cluster-a
        assert cli_main(["run", str(yaml_path), "--sample-interval", "0.1"]) == 0

        # Ping clusters via CLI and inspect active/experiments snapshot
        capsys.readouterr()
        assert cli_main(["cluster", "ping"]) == 0
        ping_out = capsys.readouterr().out
        assert "cluster-a" in ping_out and "recent=1" in ping_out

        overview = request_json(f"{ui_url}/api/v1/active/experiments?recent_hours=24")
        assert overview["summary"]["recently_finished_experiments"] == 1
        exp = overview["experiments"][0]
        assert exp["name"] == "cluster-check"
        assert exp["recently_finished"] is True
        assert exp["runs"][0]["cluster"] == "cluster-a"
        assert exp["runs"][0]["recently_finished"] is True

        assert cli_main(["cluster", "remove", "cluster-a"]) == 0
        assert "removed=cluster-a" in capsys.readouterr().out


def e2e_eval_train(lr: float, seed: int = 0) -> float:
    """Entrypoint logging per-item binary evals + training curve."""
    base_acc = 0.60 if lr < 5e-4 else 0.85
    n_items = 40
    n_correct = int(round(base_acc * n_items)) + (seed % 2)
    scores = [1 if i < n_correct else 0 for i in range(n_items)]
    item_ids = [f"q{i}" for i in range(n_items)]
    for step in range(3):
        wald.log({"train/loss": 1.0 / (step + 1)}, step=step)
    wald.log_eval("eval/acc", scores, item_ids=item_ids, step=3)
    return sum(scores) / n_items


def test_e2e_log_eval_ci_compare_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "eval_exp.yaml"
    yaml_path.write_text(
        """
project: ci-e2e
experiment: llm-eval-ci
entrypoint: tests.test_e2e:e2e_eval_train
metric: { name: eval/acc, goal: maximize }
kwargs:
  lr: 1.0e-4
seeds: [0, 1, 2]
sweep:
  method: oat
  factors:
    lr: [1.0e-3]
""",
        encoding="utf-8",
    )
    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))

        assert cli_main(["create", str(yaml_path)]) == 0
        client = Client(ui_url)
        exp_id = client.project("ci-e2e")["experiments"][0]["id"]
        results = run_agent(
            exp_id, ingest_url=ingest_url, api_key=api_key, sample_interval=0.2, wal_dir=tmp_path / "wal"
        )
        assert len(results) == 6 and all(r.status == "completed" for r in results)

        exp = client.experiment(exp_id)
        rows = exp.compare()
        assert len(rows) == 2
        ref_row = next(r for r in rows if r["is_reference"])
        arm_row = next(r for r in rows if not r["is_reference"])
        assert ref_row["verdict"] == "reference"
        assert arm_row["verdict"] == "better"
        assert arm_row["delta"] == pytest.approx(0.25)
        assert arm_row["q_value"] < 0.01

        md = exp.to_markdown()
        tex = exp.to_latex()
        assert "eval/acc" in md and "**" in md
        assert "\\begin{tabular}" in tex and "\\textbf{" in tex

        delta_m = exp.metrics(keys=["eval/acc"], aggregate="mean_ci", reference_method_id=ref_row["method_id"])
        assert len(delta_m["series"]["eval/acc"]) == 1
        assert delta_m["series"]["eval/acc"][0]["y"][0] == pytest.approx(0.25)


def test_e2e_baseline_carry_over_add_seeds_and_git_diff_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    mod_file = repo / "demo_train_mod.py"
    mod_file.write_text(
        """import wald
def train(lr: float, bonus: float = 0.0, seed: int = 0) -> float:
    score = 10.0 + lr * 100.0 + bonus + seed * 0.1
    wald.log({"eval/score": score}, step=0)
    return score
""",
        encoding="utf-8",
    )

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=str(repo), text=True, stderr=subprocess.DEVNULL
        ).strip()

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", "demo_train_mod.py")
    git("commit", "-m", "initial baseline")
    sha1 = git("rev-parse", "HEAD")

    monkeypatch.chdir(repo)
    monkeypatch.syspath_prepend(str(repo))

    with live_split_server(tmp_path) as (ui_url, ingest_url, api_key, _db):
        monkeypatch.setenv("WALD_SERVER_URL", ui_url)
        monkeypatch.setenv("WALD_INGEST_URL", ingest_url)
        monkeypatch.setenv("WALD_API_KEY", api_key)
        monkeypatch.setenv("WALD_DIR", str(tmp_path / "wal"))

        # 1. Create & run baseline experiment at commit 1
        y1 = repo / "exp1.yaml"
        y1.write_text(
            """project: git-e2e
experiment: base-exp
entrypoint: demo_train_mod:train
metric: { name: eval/score, goal: maximize }
kwargs: { lr: 0.01 }
seeds: [0, 1]
""",
            encoding="utf-8",
        )
        assert cli_main(["create", str(y1)]) == 0
        client = Client(ui_url)
        exp1_id = client.project("git-e2e")["experiments"][0]["id"]
        res1 = run_agent(
            exp1_id, ingest_url=ingest_url, api_key=api_key, sample_interval=0.2, wal_dir=tmp_path / "wal"
        )
        assert len(res1) == 2 and all(r.status == "completed" for r in res1)

        # Verify runtime-imported repo file was captured automatically!
        e1_info = client.experiment(exp1_id).info()
        base_mid = e1_info["methods"][0]["id"]
        m_detail = client.method(base_mid)
        assert m_detail["latest_git_sha"] == sha1
        assert "demo_train_mod.py" in m_detail["imported_files"]

        # 2. Modify imported file in commit 2 and carry over baseline via YAML
        mod_file.write_text(
            mod_file.read_text(encoding="utf-8").replace("10.0", "11.0"), encoding="utf-8"
        )
        git("add", "demo_train_mod.py")
        git("commit", "-m", "bump score constant")
        sha2 = git("rev-parse", "HEAD")

        y2 = repo / "exp2.yaml"
        y2.write_text(
            f"""project: git-e2e
experiment: bonus-exp
entrypoint: demo_train_mod:train
metric: {{ name: eval/score, goal: maximize }}
baseline_from: {exp1_id}
kwargs: {{ lr: 0.01, bonus: 0.0 }}
seeds: [0, 1]
sweep:
  method: oat
  factors:
    bonus: [5.0]
""",
            encoding="utf-8",
        )
        capsys.readouterr()
        assert cli_main(["create", str(y2)]) == 0
        out = capsys.readouterr().out
        assert "reused=2" in out and "queued=2" in out

        exp2_id = next(e["id"] for e in client.project("git-e2e")["experiments"] if e["name"] == "bonus-exp")
        # Agent only runs the 2 new method runs (baseline seeds 0,1 reused!)
        res2 = run_agent(
            exp2_id, ingest_url=ingest_url, api_key=api_key, sample_interval=0.2, wal_dir=tmp_path / "wal"
        )
        assert len(res2) == 2

        e2_info = client.experiment(exp2_id).info()
        base_m2 = next(m for m in e2_info["methods"] if m["id"] == base_mid)
        assert "demo_train_mod.py" in base_m2["drift"]["touched_imported_files"]
        assert base_m2["drift"]["diffs"][0]["base_sha"] == sha1
        assert base_m2["drift"]["diffs"][0]["head_sha"] == sha2

        # 3. Top up baseline via `wald add-seeds` + list via `wald methods`
        assert cli_main(["add-seeds", exp2_id, "--method", "baseline", "--seeds", "2"]) == 0
        res_topup = run_agent(
            exp2_id, ingest_url=ingest_url, api_key=api_key, sample_interval=0.2, wal_dir=tmp_path / "wal"
        )
        assert len(res_topup) == 1

        # Option B: exp1 stays at seeds [0, 1] and reports available_new_seeds=[2]
        e1_after = client.experiment(exp1_id).info()
        assert e1_after["methods"][0]["pinned_seeds"] == [0, 1]
        assert e1_after["methods"][0]["available_new_seeds"] == [2]

        capsys.readouterr()
        assert cli_main(["methods", "git-e2e"]) == 0
        assert base_mid in capsys.readouterr().out
