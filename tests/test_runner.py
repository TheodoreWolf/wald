from __future__ import annotations

import gzip
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from wald.runner import _child_entry, _http, agent, cli, profiler
from wald.runner.agent import run_agent, run_local_experiment
from wald.runner.profiler import (
    ProcessStats,
    ProcessTreeProfiler,
    allocated_resources,
    parse_cgroup_cpu_max,
    parse_cgroup_memory_max,
    parse_cuda_visible_devices,
    parse_proc_stat_io,
)
from wald.runner.subprocess_exec import (
    Shutdown,
    _supervise,
    classify_exit,
    run_experiment_subprocess,
)
from wald.spec import SpecValidationError

MB = 1024**2


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for key in os.environ.copy():
        if key.startswith(("WALD_", "SLURM_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("WALD_DIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", []),
        ("NoDevFiles", []),
        ("-1", []),
        ("2, 0", [2, 0]),
        ("GPU-abc-123,GPU-def", ["GPU-abc-123", "GPU-def"]),
        ("0,-1,2", [0]),
        ("bogus,1", []),
        ("1,,3", [1]),
    ],
)
def test_gpu_masks(raw, expected):
    assert parse_cuda_visible_devices(raw) == expected


def test_scoped_gpu_metrics_and_provenance(monkeypatch):
    calls = []
    pid = os.getpid()

    def process(p, mb):
        return SimpleNamespace(pid=p, usedGpuMemory=mb * MB)

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(uuid) or "device",
        nvmlDeviceGetIndex=lambda h: 3,
        nvmlDeviceGetName=lambda h: b"mock",
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=68, memory=90),
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=45 * MB, total=100 * MB),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [process(pid, 16), process(-5, 10)],
        nvmlDeviceGetGraphicsRunningProcesses=lambda h: [process(pid, 16), process(123, 2)],
        nvmlDeviceGetPowerUsage=lambda h: 45120,
        nvmlDeviceGetPowerManagementLimit=lambda h: 90000,
        nvmlDeviceGetTemperature=lambda h, sensor: 60,
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda h: 4,
        nvmlDeviceGetPcieThroughput=lambda h, direction: (direction + 1) * 1024,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcdef")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "lab")
    monkeypatch.setenv("SLURM_JOB_ID", "343")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("PATH", "")
    provenance = _http.collect_provenance()
    assert (provenance["gpu_model"], provenance["gpu_count"]) == ("mock", 1)
    assert provenance["git_sha"] is provenance["git_dirty"] is None
    assert provenance["cluster"] == "lab"
    assert provenance["slurm_job_id"] == "343" and provenance["slurm_array_task_id"] == "0"
    monkeypatch.setattr(
        profiler,
        "_process_tree",
        lambda root: {
            root: ProcessStats(1, 0, 0),
            123: ProcessStats(root, 0, 0),
        },
    )
    samples = []
    monitor = ProcessTreeProfiler(pid, samples.append)
    monitor.start()
    monitor.stop()
    assert calls == ["GPU-abcdef", "shutdown"] * 2
    assert {
        k.removeprefix("sys/gpu/3/"): v for k, v in samples[0].items() if k.startswith("sys/gpu/")
    } == {
        "sm_util": 68,
        "mem_bw_util": 90,
        "vram_proc_mb": 18,
        "vram_used_mb": 45,
        "vram_total_mb": 100,
        "power_w": 45.12,
        "power_limit_w": 90,
        "temp_c": 60,
        "throttle_mask": 4,
        "pcie_tx_mb_s": 1,
        "pcie_rx_mb_s": 2,
    }


def test_cgroups_and_slurm(tmp_path):
    assert parse_cgroup_cpu_max("max 100000") is None
    assert parse_cgroup_cpu_max("150000 100000") == 1.5
    assert parse_cgroup_cpu_max("-1", "100000") is None
    assert parse_cgroup_cpu_max("100", "0") is None
    assert parse_cgroup_memory_max("max") is None
    assert parse_cgroup_memory_max("9223372036854771712") is None
    assert parse_cgroup_memory_max(str(4096 * MB)) == 4096
    for directory in ("job", "job/worker", "cpu", "memory"):
        (tmp_path / directory).mkdir()
    (tmp_path / "job/cpu.max").write_text("200000 100000")
    (tmp_path / "job/worker/cpu.max").write_text("max 100000")
    (tmp_path / "job/memory.max").write_text(str(256 * MB))
    assert allocated_resources({}, tmp_path, "0::/job/worker") == (2, 256)
    (tmp_path / "cpu/cpu.cfs_quota_us").write_text("350000")
    (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000")
    (tmp_path / "memory/memory.limit_in_bytes").write_text(str(128 * MB))
    assert allocated_resources({}, tmp_path, "") == (3.5, 128)
    env = {"SLURM_CPUS_ON_NODE": "6", "SLURM_MEM_PER_CPU": "512"}
    assert allocated_resources(env, tmp_path, "") == (6, 3072)
    env.update(SLURM_CPUS_PER_TASK="4", SLURM_MEM_PER_NODE="4096")
    assert allocated_resources(env, tmp_path, "") == (4, 4096)


def _stat(ppid):
    fields = {3: "S", 4: ppid, 14: 120, 15: 80, 16: 10, 17: 30, 24: 5, 42: 12}
    return "3 (python (worker) 1) " + " ".join(str(fields.get(i, 0)) for i in range(3, 43))


def test_linux_process_tree_and_counters(tmp_path):
    io = "read_bytes: 32000\nwrite_bytes: 1024\nrchar: 50300\n"
    stats = parse_proc_stat_io(_stat(1), io, ticks=100, page_size=16384)
    assert stats == ProcessStats(1, 2.4, 81920, 0.12, 32000, 1024, 50300)
    for pid, parent in [(3, 1), (5, 3), (6, 5), (9, 1)]:
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(_stat(parent))
        (directory / "io").write_text(io)
    assert set(profiler._linux_tree(3, tmp_path)) == {3, 5, 6}
    for pid, tid, children in [(3, 3, ""), (3, 4, "5"), (5, 5, "6 7")]:
        task = tmp_path / str(pid) / "task" / str(tid)
        task.mkdir(parents=True)
        (task / "children").write_text(children)
    assert set(profiler._linux_tree(3, tmp_path)) == {3, 5, 6}


def test_normalized_rates_and_peak(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "512")
    monitor = ProcessTreeProfiler(1, lambda values: None)
    monitor._host_metrics({1: ProcessStats(0, 10, 16 * MB)}, 1)
    values = monitor._host_metrics(
        {
            1: ProcessStats(0, 11, 6 * MB, 0.4, MB, 2 * MB),
            2: ProcessStats(1, 3, 2 * MB, 0.4, MB, 4 * MB),
        },
        3,
    )
    assert values == {
        "sys/cpu/util_pct": 50,
        "sys/cpu/allocated_cores": 4,
        "sys/mem/rss_mb": 8,
        "sys/mem/peak_rss_mb": 16,
        "sys/mem/limit_mb": 512,
        "sys/io/read_mb_s": 1,
        "sys/io/write_mb_s": 3,
        "sys/io/iowait_pct": 10,
    }


def train(seed, scale=1, mode=None, delay=0, ready=None):
    if ready:
        Path(ready).touch()
    time.sleep(delay)
    if mode == "fail":
        print("x" * 10000, file=sys.stderr)
        raise RuntimeError("deliberate failure")
    if mode == "oom":
        print("CUDA out of memory", file=sys.stderr)
        print("x" * 10000, file=sys.stderr)
        sys.exit(2)
    if mode == "check":
        assert os.getsid(0) == os.getpid()
        assert os.environ["WALD_RUN_KIND"] == "run"
        assert os.environ["WALD_RUN_ID"] == "run_1"
        assert os.environ["WALD_PROJECT"] == "unit"
        assert os.environ["WALD_EXPERIMENT_ID"] == "exp"
        assert os.environ["WALD_METHOD_ID"] == "mth"
        assert os.environ["WALD_MODE"] == "offline"
        assert "WALD_API_KEY" not in os.environ
        assert Path(os.environ["WALD_WAL_PATH"]).name == "run_1.child.wal.jsonl"
        return seed * scale
    if mode == "online":
        assert os.environ["WALD_INGEST_URL"]
        assert os.environ["WALD_API_KEY"]
    return {"score": seed * scale, "other": -1}


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    ("mode", "status", "code"),
    [
        ("check", "completed", 0),
        ("fail", "failed", 1),
        ("oom", "oom", 2),
    ],
)
def test_fresh_run(tmp_path, mode, status, code, capfd):
    result = run_experiment_subprocess(
        run_id="run_1",
        experiment_id="exp",
        method_id="mth",
        project="unit",
        entrypoint="tests.test_runner:train",
        kwargs={"seed": 2, "scale": 1.25, "mode": mode},
        metric_name="score",
        wal_dir=tmp_path,
        ingest_url=None,
        api_key=None,
        sample_interval=0.05,
    )
    assert result.status == status
    assert result.exit_code == code
    assert result.objective_value == (2.5 if not code else None)
    if code:
        assert len(result.stderr_tail.encode()) == 8192
        assert capfd.readouterr().err.endswith(result.stderr_tail)
    if mode == "fail":
        assert "RuntimeError: deliberate failure" in result.stderr_tail
    events = _events(tmp_path / "run_1.sys.wal.jsonl")
    assert events[0]["type"] == "provenance"
    assert events[-1]["status"] == status
    assert events[-1]["exit_code"] == code
    assert any(e["type"] == "metrics" for e in events)
    assert any(
        e["type"] == "provenance" and "imported_files" in e["data"] for e in events
    )


@pytest.mark.parametrize(
    ("code", "tail", "status"),
    [
        (-9, "", "oom"),
        (137, "", "oom"),
        (1, "RESOURCE_EXHAUSTED", "oom"),
        (1, "OutOfMemoryError", "oom"),
        (1, "MemoryError", "oom"),
        (0, "MemoryError", "completed"),
        (-signal.SIGTERM, "", "failed"),
        (-signal.SIGUSR1, "", "failed"),
        (143, "", "failed"),
        (-11, "", "failed"),
    ],
)
def test_classify_exit(code, tail, status):
    assert classify_exit(code, tail) == status


def test_dev_cli_without_sdk(tmp_path, monkeypatch):
    monkeypatch.setenv("WALD_METHOD_ID", "inherited")
    code = """
import os, sys, time
assert 'wald' not in sys.modules
assert 'WALD_METHOD_ID' not in os.environ
assert os.environ['WALD_PROJECT'] == 'unit'
assert os.environ['WALD_RUN_KIND'] == 'dev'
assert os.environ['WALD_WAL_PATH'].endswith(os.environ['WALD_RUN_ID'] + '.child.wal.jsonl')
time.sleep(0.25)
"""
    assert (
        cli.main(
            [
                "dev",
                "--offline",
                "--project",
                "unit",
                "--sample-interval",
                "0.05",
                "--",
                sys.executable,
                "-c",
                code,
            ]
        )
        == 0
    )
    events = _events(next(tmp_path.glob("dev_*.sys.wal.jsonl")))
    assert events[-1]["status"] == "completed"
    samples = [e for e in events if e["type"] == "metrics"]
    assert any(e["values"]["sys/mem/rss_mb"] > 0 for e in samples)
    assert [e["step"] for e in samples] == list(range(len(samples)))


@pytest.fixture
def experiment(tmp_path):
    path = tmp_path / "unit.yaml"
    path.write_text("""project: unit
experiment: test
entrypoint: tests.test_runner:train
seeds: [2, 5]
metric: score
sweep:
  method: grid
  factors: {scale: [1, 3]}
""")
    return path


def test_offline_cli_and_preflight(experiment, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WALD_SERVER_URL", "http://127.0.0.1:1")
    assert cli.main(["run", str(experiment), "--run-index", "2", "--offline"]) == 0
    output = capsys.readouterr().out
    assert "completed" in output and "objective" in output
    (log,) = tmp_path.glob("run_*.sys.wal.jsonl")
    assert {"type": "summary", "values": {"score": 6}} in _events(log)
    assert cli.main(["run", str(experiment), "--run-index", "4", "--offline"]) == 1
    experiment.write_text(experiment.read_text() + "kwargs: {typo: 1}\n")
    with pytest.raises(SpecValidationError, match="signature"):
        run_local_experiment(experiment, offline=True)
    assert list(tmp_path.glob("run_*.sys.wal.jsonl")) == [log]


@pytest.fixture
def listener(monkeypatch):
    state = SimpleNamespace(calls=[], jobs=[], batches=[], key=uuid.uuid4().hex, fail_batches=0)

    state.errors = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, code=200):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.do_POST()

        def do_POST(self):
            path = self.path.removeprefix("/api/v1/")
            restricted = path.startswith(("agent/", "ingest/"))
            if self.headers.get("Authorization") != (f"Bearer {state.key}" if restricted else None):
                self.reply({}, 401)
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            elif path == "ingest/batch":
                self.reply({}, 415)
                return
            body = json.loads(raw) if raw else {}
            state.calls.append((path, body))
            if state.errors.get(path):
                self.reply({}, state.errors[path].pop(0))
                return
            if path == "agent/lease":
                if not state.jobs:
                    self.reply({"leased": False, "experiment_done": True})
                    return
                job = state.jobs.pop(0)
                if job is None:
                    self.reply({"leased": False, "experiment_done": False})
                    return
                index = body.get("run_index") or 0
                self.reply(
                    {
                        "leased": True,
                        "experiment_id": "exp",
                        "project": "unit",
                        "method_id": "mth",
                        "run_id": f"run_{len(state.jobs)}",
                        "run_index": index,
                        "retry_number": 1,
                        "entrypoint": "tests.test_runner:train",
                        "kwargs": job,
                        "metric": {"name": "score"},
                    }
                )
            elif path == "ingest/batch":
                if state.fail_batches:
                    state.fail_batches -= 1
                    self.reply({}, 503)
                    return
                state.batches.append(body)
                self.reply({"accepted": len(body["events"]), "run_id": body["run_id"]})
            elif path in ("experiments", "agent/experiments"):
                self.reply(
                    {
                        "experiment_id": "exp",
                        "method_count": 2,
                        "run_count": 4,
                        "queued_run_count": 4,
                        "reused_run_count": 0,
                        "varying_keys": ["scale"],
                    }
                )
            elif path == "ingest/dev/start":
                self.reply({"dev_run_id": "dev_dynamic"})
            elif path == "projects":
                self.reply({"projects": [{"name": "unit", "experiment_count": 2}]})
            elif path == "experiments/exp":
                self.reply({"name": "unit", "progress": {"completed": 4}})
            elif path in ("health", "ingest/health", "agent/complete", "agent/heartbeat"):
                self.reply({"ok": True})
            else:
                self.reply({}, 404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("WALD_API_KEY", state.key)
        monkeypatch.setenv("WALD_SERVER_URL", state.url)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def test_agent_loop_with_failure_and_retry(listener, tmp_path):
    listener.jobs = [None, {"seed": 1, "mode": "fail"}, {"seed": 3, "mode": "online", "delay": 0.5}]
    listener.fail_batches = 1
    results = run_agent(
        "exp",
        ingest_url=listener.url,
        api_key=listener.key,
        worker_id="worker",
        lease_seconds=1,
        sample_interval=0.05,
        poll_interval=0.01,
    )
    assert [r.status for r in results] == ["failed", "completed"]
    assert len([p for p, b in listener.calls if p == "agent/lease"]) == 4
    assert (
        "agent/heartbeat",
        {"run_id": "run_0", "worker_id": "worker", "lease_seconds": 1},
    ) in listener.calls
    failed, completed = [body for path, body in listener.calls if path == "agent/complete"]
    assert failed["exit_code"] == 1 and "deliberate failure" in failed["stderr_tail"]
    assert completed == {
        "run_id": "run_0",
        "exit_code": 0,
        "status": "completed",
        "stderr_tail": None,
        "objective_value": 3,
    }
    for run_id in ("run_0", "run_1"):
        received = [
            event
            for batch in listener.batches
            if batch["run_id"] == run_id
            for event in batch["events"]
        ]
        path = tmp_path / f"{run_id}.sys.wal.jsonl"
        meta = json.loads(Path(f"{path}.meta.json").read_text())
        assert meta["stream_id"].startswith(f"{path.stem}-")
        assert all(
            b["stream_id"] == meta["stream_id"] for b in listener.batches if b["run_id"] == run_id
        )
        with path.open("rb") as stream:
            for event in received:
                stream.readline()
                assert event.pop("wal_offset") == stream.tell()
        assert received == _events(path)
        assert any(e["type"] == "metrics" for e in received)
    assert all(batch["run_kind"] == "run" for batch in listener.batches)


def test_online_index_and_max_runs(listener, experiment):
    listener.jobs = [{"seed": 5, "scale": 3}, {"seed": 1}, {"seed": 2}]
    (result,) = run_local_experiment(experiment, run_index=3)
    assert result.objective_value == 15
    assert listener.calls[0][0] == "agent/experiments"
    assert listener.calls[0][1]["raw_yaml"] == experiment.read_text()
    assert listener.calls[1][1]["run_index"] == 3
    assert (
        cli.main(
            ["agent", "exp", "--max-runs", "1", "--poll-interval", "0.2", "--lease-seconds", "5"]
        )
        == 0
    )
    assert listener.jobs == [{"seed": 2}]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGUSR1])
def test_agent_forwards_preemption(listener, tmp_path, sig):
    ready = tmp_path / "ready"
    listener.jobs = [{"seed": 0, "delay": 15, "ready": str(ready)}, {"seed": 1}]
    with subprocess.Popen([sys.executable, "-m", "wald.runner.cli", "agent", "exp"]) as agent:
        try:
            deadline = time.monotonic() + 8
            while not ready.exists() and time.monotonic() < deadline and agent.poll() is None:
                time.sleep(0.02)
            assert ready.exists()
            agent.send_signal(sig)
            assert agent.wait(timeout=8) == 1
        finally:
            if agent.poll() is None:
                agent.terminate()
    (body,) = [body for path, body in listener.calls if path == "agent/complete"]
    assert body["status"] == "preempted" and body["exit_code"] == -sig
    assert listener.jobs == [{"seed": 1}]
    assert _events(tmp_path / "run_1.sys.wal.jsonl")[-1]["status"] == "preempted"


def test_cli_create_status_doctor_dev(listener, experiment, capsys):
    assert cli.main(["create", str(experiment)]) == 0
    assert "varying_keys=scale" in capsys.readouterr().out
    experiment.write_text(experiment.read_text().replace("tests.test_runner", "missing_entrypoint"))
    assert cli.main(["create", str(experiment)]) == 1
    assert cli.main(["create", str(experiment), "--skip-validate"]) == 0
    assert cli.main(["status"]) == 0
    assert cli.main(["status", "exp"]) == 0
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "experiments=2" in output and "completed=4" in output
    assert "WALD_API_KEY=set" in output and listener.key not in output
    command = [sys.executable, "-c", "import sys; sys.exit(42)"]
    assert cli.main(["dev", "--project", "unit", "--name", "debug", "--", *command]) == 42
    (started,) = [body for path, body in listener.calls if path == "ingest/dev/start"]
    assert started["ttl_days"] == 14 and started["command"] == command
    assert started["name"] == "debug" and started["project"] == "unit"
    assert listener.batches[-1]["run_kind"] == "dev"
    assert listener.batches[-1]["events"][-1]["status"] == "failed"


def test_serve_lazy_import(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "wald.server.app", None)
    assert cli.main(["serve"]) == 1
    assert "wald[server]" in capsys.readouterr().err
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "wald.server.app",
        SimpleNamespace(run_server=lambda **args: calls.append(args)),
    )
    assert (
        cli.main(["serve", "--db", str(tmp_path / "runs.db"), "--single-port", "--ui-port", "7000"])
        == 0
    )
    assert calls == [
        {
            "db_path": tmp_path / "runs.db",
            "ui_host": "127.0.0.1",
            "ui_port": 7000,
            "ingest_host": "127.0.0.1",
            "ingest_port": 8001,
            "api_key": None,
            "single_port": True,
            "allowed_hosts": None,
            "max_preempted_attempts": 5,
        }
    ]


def test_logical_io_when_block_counters_stall():
    monitor = ProcessTreeProfiler(1, lambda values: None)
    monitor._host_metrics({1: ProcessStats(0, 0, 0, read_bytes=MB)}, 10)
    rates = monitor._host_metrics(
        {1: ProcessStats(0, 0, 0, read_bytes=MB, rchar=4 * MB, wchar=2 * MB)}, 12
    )
    assert rates["sys/io/read_mb_s"] == 2
    assert rates["sys/io/write_mb_s"] == 1


def test_nvml_index_mask_and_missing_driver(monkeypatch):
    seen = []
    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 4,
        nvmlDeviceGetHandleByIndex=lambda i: seen.append(i) or f"device-{i}",
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    with profiler.visible_gpus() as (_, devices):
        assert devices == {2: "device-2", 0: "device-0"}
    assert seen == [2, 0]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with profiler.visible_gpus() as (_, devices):
        assert list(devices) == [0, 1, 2, 3]
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert _http.collect_provenance()["gpu_count"] == 0


def test_nvlink_counter_deltas_and_reset():
    reading = SimpleNamespace(nvmlReturn=0, timestamp=1000000, value=SimpleNamespace(ullVal=1024))
    nvml = SimpleNamespace(
        NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX=138,
        nvmlDeviceGetFieldValues=lambda handle, fields: [reading],
    )
    previous = {}
    assert profiler._gpu_metrics(nvml, 0, set(), previous) == {}
    reading.timestamp += 2000000
    reading.value.ullVal += 6144
    assert profiler._gpu_metrics(nvml, 0, set(), previous) == {"nvlink_tx_mb_s": 3}
    reading.timestamp += 1000000
    reading.value.ullVal = 0
    assert profiler._gpu_metrics(nvml, 0, set(), previous) == {}


def test_child_flush_on_exception(monkeypatch, tmp_path):
    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps({"entrypoint": "tests.test_runner:train", "kwargs": {"seed": 0, "mode": "fail"}})
    )
    flushed = []
    monkeypatch.setitem(
        sys.modules,
        "wald.client.runtime",
        SimpleNamespace(flush_and_close=lambda: flushed.append(True)),
    )
    with pytest.raises(RuntimeError, match="deliberate failure"):
        _child_entry.main(str(payload))
    assert flushed == [True]


def test_url_precedence(monkeypatch):
    assert _http.resolve_ingest_url() == "http://127.0.0.1:8000"
    monkeypatch.setenv("WALD_SERVER_URL", "http://localhost:8000/")
    assert _http.resolve_ingest_url() == "http://localhost:8000"
    monkeypatch.setenv("WALD_INGEST_URL", "http://localhost:8001/")
    assert _http.resolve_ingest_url() == "http://localhost:8001"
    assert _http.resolve_ingest_url("http://localhost:8100") == "http://localhost:8100"


def test_full_offline_sweep(experiment, tmp_path):
    results = run_local_experiment(experiment, offline=True)
    assert [r.objective_value for r in results] == [2, 5, 6, 15]
    assert len(list(tmp_path.glob("run_*.sys.wal.jsonl"))) == 4


@pytest.mark.parametrize("value", [1.25, True, float("nan"), float("inf")])
def test_child_objective_scalar(monkeypatch, tmp_path, value):
    class Scalar:
        shape = ()

        def item(self):
            return value

    monkeypatch.setattr(_child_entry, "resolve_entrypoint", lambda _: lambda: {"score": Scalar()})
    output = tmp_path / "objective.json"
    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps(
            {
                "entrypoint": "test:fn",
                "kwargs": {},
                "metric_name": "score",
                "output_path": str(output),
            }
        )
    )
    _child_entry.main(str(payload))
    if value == 1.25:
        assert json.loads(output.read_text()) == 1.25
    else:
        assert not output.exists()


def test_agent_retries_outages_until_shutdown(monkeypatch):
    pauses = []
    errors = [ConnectionRefusedError(), TimeoutError()] + [
        HTTPError("url", code, "error", {}, None) for code in [429, 500, 503, 502, 503, 500]
    ]

    def post(*args, **kwargs):
        if errors:
            raise errors.pop(0)
        return {"leased": True}

    monkeypatch.setattr(agent, "request_json", post)
    monkeypatch.setattr(agent, "_pause", lambda delay, shutdown: pauses.append(delay))
    assert agent._agent_post("url", {}, None, Shutdown())["leased"]
    assert pauses == [0.5, 1, 2, 4, 8, 15, 30, 30]
    errors.extend([ConnectionRefusedError(), TimeoutError()])
    with pytest.raises(ConnectionRefusedError):
        agent._agent_post("url", {}, None, Shutdown(), max_retry_seconds=0)
    with pytest.raises(TimeoutError):
        agent._agent_post("url", {}, None, Shutdown(signal.SIGTERM))
    for code in [401, 404, 409, 422]:
        errors.append(HTTPError("url", code, "error", {}, None))
        with pytest.raises(HTTPError):
            agent._agent_post("url", {}, None, Shutdown())


@pytest.mark.parametrize("lose_heartbeat", [True, False])
def test_lease_conflict_does_not_stop_agent(listener, capsys, lose_heartbeat):
    listener.errors["agent/complete"] = [409]
    if lose_heartbeat:
        listener.errors["agent/heartbeat"] = [409]
    listener.jobs = [{"seed": 1, "delay": 5 if lose_heartbeat else 0}, {"seed": 2}]
    first, second = run_agent("exp", ingest_url=listener.url, api_key=listener.key, lease_seconds=1)
    assert first.status == ("failed" if lose_heartbeat else "completed")
    if lose_heartbeat:
        assert first.exit_code == -signal.SIGTERM
    assert second.objective_value == 2
    assert "completion conflict (409) for run_1" in capsys.readouterr().err


def test_child_self_exit_143(tmp_path):
    assert (
        cli.main(["dev", "--offline", "--", sys.executable, "-c", "import sys; sys.exit(143)"])
        == 143
    )
    assert _events(next(tmp_path.glob("*.sys.wal.jsonl")))[-1]["status"] == "failed"


@pytest.mark.parametrize("grace", [0.05, None])
def test_preempt_grace_and_clean_shutdown(monkeypatch, grace):
    monkeypatch.setenv("WALD_PREEMPT_GRACE_SECONDS", "3" if grace else "0.05")
    for handler, expected in [
        ("signal.SIG_IGN", "preempted"),
        ("lambda *_: sys.exit(0)", "completed"),
    ]:
        code = f"""
import signal, sys, time
signal.signal(signal.SIGUSR1, {handler})
print("ready", flush=True)
time.sleep(4)
"""
        with subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as child:
            assert child.stdout.readline() == b"ready\n"
            start = time.monotonic()
            result = _supervise(child, Shutdown(signal.SIGUSR1), preempt_grace_seconds=grace)
            assert result.status == expected
            if expected == "preempted":
                assert result.exit_code == -signal.SIGKILL
                assert 0.05 <= time.monotonic() - start < 2
            else:
                assert result.exit_code == 0


def test_wal_resume_close_retry_and_duplicate_ack(tmp_path, monkeypatch):
    path = tmp_path / "run_1.sys.wal.jsonl"
    first = b'{"type":"status","status":"running"}\n'
    second = '{"type":"summary","values":{"μ":1}}\n'.encode()
    path.write_bytes(first + second)
    cursor = Path(f"{path}.cursor")
    cursor.write_text(str(len(first)))
    calls = []

    def upload(url, body, *, api_key, timeout, compress):
        assert timeout == 15 and compress and body["stream_id"].startswith(f"{path.stem}-")
        calls.append(body["events"])
        if len(calls) <= 2:
            raise TimeoutError
        return {"accepted": len(body["events"]) - 1, "skipped": 1, "run_id": "run_1"}

    monkeypatch.setattr(_http, "request_json", upload)
    wal = _http.ParentWAL(tmp_path, "run_1", "run", "http://ingest", None)
    wal.append({"type": "status", "status": "completed"})
    wal.close(timeout=2)
    assert len(calls) == 3
    sent = calls[-1]
    assert [event["wal_offset"] for event in sent] == [len(first + second), path.stat().st_size]
    assert sent[-1]["status"] == "completed"
    assert int(cursor.read_text()) == path.stat().st_size
    _http.ParentWAL(tmp_path, "run_1", "run", "http://ingest", None).close()
    assert len(calls) == 3


def test_sync_registered_and_partial_ack(tmp_path, monkeypatch, capsys):
    path = tmp_path / "nested" / "run_x.child.wal.jsonl"
    path.parent.mkdir()
    line = b'{"type":"summary","values":{"score":1}}\n'
    path.write_bytes(line * 3)
    cursor = Path(f"{path}.cursor")
    cursor.write_text(str(len(line)))
    calls = []

    def upload(url, body, **kwargs):
        calls.append(body)
        return {"accepted": 1, "skipped": len(calls) - 1}

    monkeypatch.setattr(_http, "request_json", upload)
    assert cli.main(["sync", str(tmp_path)]) == 1
    assert int(cursor.read_text()) == len(line)
    assert cli.main(["sync"]) == 0
    assert int(cursor.read_text()) == 3 * len(line)
    assert calls[0] == calls[1]
    assert calls[0]["run_id"] == "run_x" and calls[0]["run_kind"] == "run"
    assert calls[0]["stream_id"] == path.stem
    assert [e["wal_offset"] for e in calls[0]["events"]] == [2 * len(line), 3 * len(line)]
    assert cli.main(["sync"]) == 0
    assert len(calls) == 2
    assert "synced=0 skipped=1 failed=0" in capsys.readouterr().out


def test_indexed_agent_polls_running_and_fails_on_failed_run(monkeypatch):
    responses = iter(
        [
            {"leased": False, "experiment_done": False, "pending_count": 0, "running_count": 1, "run_status": "running"},
            {"leased": False, "experiment_done": True, "pending_count": 0, "running_count": 0, "run_status": "completed"},
        ]
    )
    monkeypatch.setattr(agent, "request_json", lambda *args, **kwargs: next(responses))
    assert (
        run_agent("exp", ingest_url="http://ingest", api_key="k", run_index=0, poll_interval=0.01)
        == []
    )

    monkeypatch.setattr(
        agent,
        "request_json",
        lambda *args, **kwargs: {
            "leased": False,
            "experiment_done": True,
            "pending_count": 0,
            "running_count": 0,
            "run_status": "failed",
        },
    )
    with pytest.raises(ValueError, match="already failed"):
        run_agent("exp", ingest_url="http://ingest", api_key="k", run_index=0, poll_interval=0.01)


def test_sync_ignores_torn_trailing_line_and_completes_run(tmp_path, monkeypatch, capsys):
    sys_wal = tmp_path / "run_local.sys.wal.jsonl"
    child_wal = tmp_path / "run_local.child.wal.jsonl"
    sys_wal.write_text('{"type":"status","status":"completed"}\n', encoding="utf-8")
    child_wal.write_bytes(b'{"type":"metrics","step":0,"wall_time":1.0,"values":{"x":1}}\n{"torn":')
    Path(f"{sys_wal}.meta.json").write_text(
        json.dumps(
            {
                "run_id": "run_local",
                "run_kind": "run",
                "stream_id": "s-sys",
                "registered": False,
                "offline_experiment": {
                    "experiment_id": "exp_local",
                    "raw_yaml": "project: p\nexperiment: e\nentrypoint: a:b\n",
                    "run_index": 0,
                    "provenance": {},
                    "final_status": "completed",
                    "exit_code": 0,
                    "stderr_tail": None,
                    "objective_value": 1.0,
                },
            }
        )
    )
    Path(f"{child_wal}.meta.json").write_text(
        json.dumps(
            {
                "run_id": "run_local",
                "run_kind": "run",
                "stream_id": "s-child",
                "registered": False,
            }
        )
    )
    completed = []

    def fake_request(url, body=None, **kwargs):
        if url.endswith("/agent/experiments"):
            return {"experiment_id": "exp_srv"}
        if url.endswith("/agent/lease"):
            assert body.get("started_at") is None
            return {"leased": True, "run_id": "run_srv"}
        if url.endswith("/ingest/batch"):
            return {"accepted": len(body["events"]), "skipped": 0, "run_id": body["run_id"]}
        if url.endswith("/agent/complete"):
            completed.append(body)
            return {"ok": True}
        raise AssertionError(url)

    monkeypatch.setattr(_http, "request_json", fake_request)
    from wald.runner import sync as sync_mod

    monkeypatch.setattr(sync_mod, "request_json", fake_request)
    assert cli.main(["sync", str(tmp_path)]) == 0
    assert len(completed) == 1
    assert completed[0]["run_id"] == "run_srv"
    assert "ignoring" in capsys.readouterr().err


def test_parent_wal_survives_disk_full_without_raising(tmp_path, capsys):
    import io

    # 1. Partial write fails, then space frees up and next append truncates and succeeds.
    wal = _http.ParentWAL(tmp_path, "run_full", "run", None, None)

    class _FailingStream:
        def __init__(self, inner):
            self._inner = inner
            self.fail = True

        def write(self, data):
            if self.fail:
                self._inner.write(data[:4])
                raise OSError(28, "No space left on device")
            return self._inner.write(data)

        def flush(self):
            return self._inner.flush()

        def tell(self):
            return self._inner.tell()

        def truncate(self, size):
            return self._inner.truncate(size)

        def close(self):
            return self._inner.close()

    wrapped = _FailingStream(wal._stream)
    wal._stream = wrapped  # type: ignore[assignment]
    wal.append({"type": "metrics", "step": 0, "wall_time": 1.0, "values": {"x": 1}})
    wrapped.fail = False
    wal.append({"type": "status", "status": "completed"})
    wal.close()
    assert "WAL append failed" in capsys.readouterr().err
    assert _events(wal.path) == [{"type": "status", "status": "completed"}]

    # 2. Disk stays full all the way through close() with a real BufferedWriter.
    wal2 = _http.ParentWAL(tmp_path, "run_enospc_close", "run", None, None)
    wal2._stream.close()

    class _AlwaysFullRaw(io.RawIOBase):
        def writable(self) -> bool:
            return True

        def write(self, b):
            raise OSError(28, "No space left on device")

        def tell(self) -> int:
            return 0

        def truncate(self, size=None) -> int:
            return 0

    wal2._stream = io.BufferedWriter(_AlwaysFullRaw())  # type: ignore[assignment]
    wal2.append({"type": "status", "status": "completed"})
    wal2.close()  # Must not raise even when BufferedWriter flushes on close()!
    assert "WAL" in capsys.readouterr().err


def test_offline_dev_sync_shares_registration(listener, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WALD_INGEST_URL", "http://127.0.0.1:1")
    code = "import wald; wald.log({'loss': 3}, step=0)"
    assert cli.main(["dev", "--name", "local", "--", sys.executable, "-c", code]) == 0
    assert "running offline" in capsys.readouterr().err
    (meta,) = tmp_path.glob("*.sys.wal.jsonl.meta.json")
    assert json.loads(meta.read_text())["registered"] is False
    monkeypatch.setenv("WALD_INGEST_URL", listener.url)
    listener.fail_batches = 1
    assert cli.main(["sync"]) == 1
    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0
    (started,) = [b for p, b in listener.calls if p == "ingest/dev/start"]
    assert started["name"] == "local"
    assert [b["run_id"] for b in listener.batches] == ["dev_dynamic"] * 2
    for path in tmp_path.glob("*.wal.jsonl"):
        data = json.loads(Path(f"{path}.meta.json").read_text())
        assert data["registered"] and data["run_id"] == "dev_dynamic"
        assert int(Path(f"{path}.cursor").read_text()) == path.stat().st_size


def test_offline_experiment_sync_retries_complete(listener, tmp_path, experiment, monkeypatch):
    monkeypatch.setenv("WALD_INGEST_URL", "http://127.0.0.1:1")
    results = run_local_experiment(experiment)
    assert len(results) == 4
    for path in tmp_path.glob("*.sys.wal.jsonl"):
        meta = json.loads(Path(f"{path}.meta.json").read_text())
        assert not meta["registered"]
        assert meta["offline_experiment"]["raw_yaml"] == experiment.read_text()
        child = path.with_name(path.name.replace(".sys.", ".child."))
        child.write_text('{"type":"summary","values":{"loss":1}}\n')
    monkeypatch.setenv("WALD_INGEST_URL", listener.url)
    listener.jobs = [{} for _ in results]
    listener.errors["agent/lease"] = [503] * len(results)
    assert cli.main(["sync"]) == 1
    assert not listener.batches
    listener.errors["agent/complete"] = [503]
    assert cli.main(["sync"]) == 1
    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0
    assert len([p for p, b in listener.calls if p == "agent/experiments"]) == 1
    leases = [b for p, b in listener.calls if p == "agent/lease"]
    assert leases[:4] == leases[4:]
    leases = leases[4:]
    assert sorted(b["run_index"] for b in leases) == list(range(4))
    completions = [b for p, b in listener.calls if p == "agent/complete"]
    assert len(completions) == 5 and completions[-1] == completions[0]
    for i, lease in enumerate(leases):
        child, parent = listener.batches[i * 2 : i * 2 + 2]
        assert child["run_id"] == parent["run_id"] == completions[i]["run_id"]
        assert ".child." in child["stream_id"] and ".sys." in parent["stream_id"]
        start = next(e for e in parent["events"] if e.get("status") == "running")
        assert lease["started_at"] == start["wall_time"]
        assert completions[i]["objective_value"] == results[lease["run_index"]].objective_value


@pytest.mark.parametrize("status", [401, 422, 503])
def test_registration_error_policy(listener, tmp_path, experiment, status):
    listener.errors = {"agent/experiments": [status], "ingest/dev/start": [status]}
    expected = int(status < 500)
    assert cli.main(["dev", "--", sys.executable, "-c", "pass"]) == expected
    assert cli.main(["run", str(experiment), "--run-index", "0"]) == expected
    assert len(list(tmp_path.glob("*.sys.wal.jsonl"))) == (0 if expected else 2)


def test_indexed_agent_and_existing_experiment(listener, experiment, capsys):
    assert cli.main(["agent", "exp", "--run-index", "0"]) == 0
    assert cli.main(["run", str(experiment), "--experiment-id", "exp", "--run-index", "3"]) == 0
    assert [p for p, b in listener.calls] == ["agent/lease"] * 2
    assert [body["run_index"] for _, body in listener.calls] == [0, 3]
    assert cli.main(["run", str(experiment), "--run-index", "0"]) == 0
    assert 'wald agent <exp_id> --run-index "$SLURM_ARRAY_TASK_ID"' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["agent", "exp", "--run-index", "-1"])


def test_ingest_only_doctor(listener, monkeypatch, capsys):
    monkeypatch.delenv("WALD_SERVER_URL")
    monkeypatch.setenv("WALD_INGEST_URL", listener.url)
    assert cli.main(["doctor"]) == 0
    assert listener.calls == [("ingest/health", {})]
    assert "WALD_SERVER_URL skipped (unset on ingest-only node)" in capsys.readouterr().out


def test_wald_cluster_overrides_slurm_cluster_name(monkeypatch):
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "generic-slurm")
    monkeypatch.setenv("WALD_CLUSTER", "cluster-a")
    assert _http.collect_provenance()["cluster"] == "cluster-a"
