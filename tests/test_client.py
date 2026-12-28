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
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

import wald
from wald.client import runtime
from wald.client.transport import BatchTransport
from wald.client.wal import LocalWAL, WALBusyError


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith("WALD_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("WALD_DIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield
    runtime.reset_runtime()


@pytest.fixture
def server():
    state = SimpleNamespace(
        requests=[],
        failures=0,
        accepted=[],
        skipped=0,
        start_status=200,
        responses={},
        received=threading.Event(),
        release=threading.Event(),
    )
    state.release.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200):
            content = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            payload = json.loads(body)
            state.requests.append((self.path, self.headers, payload))
            if self.path == "/api/v1/ingest/dev/start":
                self.reply({"dev_run_id": f"dev_{len(state.requests)}"}, state.start_status)
            elif self.path == "/api/v1/ingest/batch":
                fail = state.failures > 0
                if fail:
                    state.failures -= 1
                state.received.set()
                state.release.wait(5)
                if fail:
                    self.reply({}, 503)
                else:
                    events = payload["events"][state.skipped :]
                    state.accepted.extend(
                        {k: v for k, v in event.items() if k != "wal_offset"} for event in events
                    )
                    self.reply(
                        {
                            "accepted": len(events),
                            "skipped": state.skipped,
                            "run_id": payload["run_id"],
                        }
                    )
            else:
                self.reply({}, 404)

        def do_GET(self):
            parts = urlsplit(self.path)
            state.requests.append((parts.path, self.headers, parse_qs(parts.query)))
            self.reply(state.responses[parts.path])

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        state.url = f"http://127.0.0.1:{httpd.server_port}"
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield state
        finally:
            state.release.set()
            httpd.shutdown()
            thread.join()


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_wal_cursor_restart_and_torn_write(tmp_path):
    path = tmp_path / "nested" / "a.wal.jsonl"
    wal = LocalWAL(path, fsync=True)
    first = {"metric": "θ\nμ"}
    end = wal.append(first)
    assert end == len(path.read_bytes())
    second = wal.append({"n": 2})
    assert wal.read_batch_with_offsets() == ([(first, end), ({"n": 2}, second)], second)
    assert wal.read_batch(1) == ([first], end)
    with pytest.raises(WALBusyError):
        LocalWAL(path)
    wal.close()
    wal = LocalWAL(path)
    assert wal.read_batch(1) == ([first], end)
    wal.ack(end)
    wal.close()
    with path.open("ab") as stream:
        stream.write(b'{"n":')
    replay = LocalWAL(path)
    assert replay.cursor == end
    final = replay.append({"n": 3})
    assert replay.read_batch() == ([{"n": 2}, {"n": 3}], final)
    replay.ack(final)
    assert read_events(path) == [first, {"n": 2}, {"n": 3}]
    with pytest.raises(ValueError):
        replay.ack(end)
    replay.close()
    replay = LocalWAL(path)
    assert replay.read_batch() == ([], final)
    replay.close()
    # Corrupt cursor in the middle of a UTF-8 record must fail toward replay.
    Path(f"{path}.cursor").write_text("2")
    replay = LocalWAL(path)
    assert replay.cursor == 0
    replay.close()


def test_wal_concurrent_writers(tmp_path):
    wal = LocalWAL(tmp_path / "threads")
    with ThreadPoolExecutor(max_workers=6) as pool:
        offsets = list(pool.map(wal.append, ({"i": i} for i in range(100))))
    events, end = wal.read_batch()
    assert len(set(offsets)) == 100
    assert sorted(e["i"] for e in events) == list(range(100))
    assert end == max(offsets)
    wal.close()


def test_wal_append_failure_recovers_without_a_torn_record(tmp_path, monkeypatch, caplog):
    wal = LocalWAL(tmp_path / "disk-full", fsync=True)
    wal.append({"n": 1})

    def fail(fd):
        raise OSError("quota exceeded")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        for _ in range(2):
            assert wal.append({"n": 2}) is None
        assert wal.read_batch()[0] == [{"n": 1}]
    assert caplog.text.count("quota exceeded") == 1
    wal.append({"n": 3})
    assert read_events(wal.path) == [{"n": 1}, {"n": 3}]
    wal.close()


def test_record_survives_wal_oserror(monkeypatch, caplog):
    monkeypatch.setenv("WALD_MODE", "offline")

    def fail(event):
        raise OSError("disk full")

    with wald.dev() as run:
        monkeypatch.setattr(run.transport.wal, "append", fail)
        wald.log({"loss": 1})
        wald.log_summary({"done": True})
    assert caplog.text.count("disk full") == 1


def test_transport_gzip_auth_retry_and_close(tmp_path, server):
    path = tmp_path / "run"
    key = uuid.uuid4().hex
    server.failures = 1
    server.release.clear()
    transport = BatchTransport(
        "att_1", "attempt", path, server.url + "/", key, flush_interval=60, max_batch_size=2
    )
    events = [{"type": "metrics", "step": i, "values": {"loss": i}} for i in range(5)]
    try:
        for event in events[:2]:
            transport.record(event)
        assert server.received.wait(2)
        assert read_events(path) == events[:2]
        assert transport.wal.cursor == 0
        for event in events[2:]:
            transport.record(event)
        assert not transport.flush(timeout=0.01)
        assert read_events(path) == events
    finally:
        server.release.set()
        assert transport.close(timeout=5)
    assert server.accepted == events
    assert int(transport.wal.cursor_path.read_text()) == path.stat().st_size
    assert server.requests[0][2] == server.requests[1][2]
    for url, headers, payload in server.requests:
        assert url == "/api/v1/ingest/batch"
        assert headers["Authorization"] == f"Bearer {key}"
        assert headers["Content-Encoding"] == "gzip"
        assert payload["run_id"] == "att_1"
        assert payload["run_kind"] == "attempt"
        assert payload["stream_id"] == transport.stream_id
        assert payload["stream_id"].startswith(f"{path.stem}-")
        assert 1 <= len(payload["events"]) <= 2


def test_replay_acknowledges_skipped_offsets(tmp_path, server):
    path = tmp_path / "child.wal.jsonl"
    transport = BatchTransport("att", "attempt", path, server.url, flush_interval=60)
    events = [{"name": "θ"}, {"n": 2}]
    offsets = []
    for event in events:
        transport.record(event)
        offsets.append(path.stat().st_size)
    assert transport.close(timeout=2)
    payload = server.requests[0][2]
    assert payload["stream_id"] == transport.stream_id
    assert payload["stream_id"].startswith(f"{path.stem}-")
    assert payload["events"] == [
        {**event, "wal_offset": end} for event, end in zip(events, offsets, strict=True)
    ]
    assert read_events(path) == events
    # Simulate a committed batch whose local acknowledgement was lost.
    transport.wal.cursor_path.unlink()
    server.skipped = len(events)
    replay = BatchTransport("att", "attempt", path, server.url)
    assert replay.close(timeout=2)
    assert replay.wal.cursor == offsets[-1]
    assert [req[2] for req in server.requests] == [payload, payload]
    assert server.accepted == events


def test_background_interval_and_stable_retry(tmp_path, server):
    server.failures = 1
    server.release.clear()
    transport = BatchTransport("id", "dev", tmp_path / "interval", server.url, flush_interval=0.02)
    try:
        transport.record({"n": 1})
        assert server.received.wait(2)
        transport.record({"n": 2})
    finally:
        server.release.set()
        assert transport.close(timeout=4)
    assert [req[2]["events"][0]["n"] for req in server.requests] == [1, 1, 2]
    assert server.requests[0][2] == server.requests[1][2]
    assert server.accepted == [{"n": 1}, {"n": 2}]


def test_transport_timeout_preserves_replay(tmp_path, server):
    path = tmp_path / "resume"
    server.failures = 1
    server.release.clear()
    transport = BatchTransport("id", "dev", path, server.url, max_batch_size=1)
    transport.record({"n": 1})
    assert server.received.wait(2)
    assert not transport.close(timeout=0.01)
    assert not transport.wal.cursor_path.exists()
    server.release.set()
    replay = BatchTransport("id", "dev", path, server.url)
    assert replay.close(timeout=4)
    assert server.accepted == [{"n": 1}]


def test_transport_local_only(tmp_path, monkeypatch, server):
    for name, url in (("local", None), ("offline", server.url)):
        if name == "offline":
            monkeypatch.setenv("WALD_MODE", "offline")
        transport = BatchTransport("id", "attempt", tmp_path / name, url)
        transport.record({"n": 1})
        assert transport.flush(0)
        assert transport.close(0)
        assert transport.wal.read_batch()[0] == [{"n": 1}]
    assert not server.requests


@pytest.mark.parametrize("sig", [signal.SIGTERM, getattr(signal, "SIGUSR1", None)])
def test_signal_flush_chains_and_restores_previous(sig, tmp_path, server):
    if sig is None:
        pytest.skip("Signal unavailable")
    calls = []

    def previous(signum, frame):
        calls.append((signum, list(server.accepted)))

    original = signal.signal(sig, previous)
    try:
        transport = BatchTransport("id", "dev", tmp_path / "sig", server.url, flush_interval=60)
        try:
            transport.record({"n": 1})
            signal.raise_signal(sig)
            assert calls == [(sig, [])]
            assert server.accepted == [{"n": 1}]
        finally:
            assert transport.close()
        assert signal.getsignal(sig) is previous
    finally:
        signal.signal(sig, original)


def test_checkpoint_precedes_bounded_flush_during_outage(tmp_path, server):
    calls = []

    def checkpoint(signum, frame):
        calls.append((time.monotonic(), server.received.is_set()))
        raise SystemExit(42)

    original = signal.signal(signal.SIGTERM, checkpoint)
    server.release.clear()
    try:
        transport = BatchTransport("id", "attempt", tmp_path / "sig", server.url, flush_interval=60)
        try:
            transport.record({"n": 1})
            start = time.monotonic()
            with pytest.raises(SystemExit) as error:
                signal.raise_signal(signal.SIGTERM)
            assert error.value.code == 42
            assert calls[0][0] - start < 0.5
            assert not calls[0][1]
            assert server.received.is_set()
            assert time.monotonic() - start < 2
            assert transport.wal.cursor == 0
        finally:
            server.release.set()
            transport.close()
    finally:
        signal.signal(signal.SIGTERM, original)


def test_default_signal_exits_after_flush(tmp_path, server):
    original = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        transport = BatchTransport("id", "attempt", tmp_path / "sig", server.url, flush_interval=60)
        try:
            transport.record({"n": 1})
            with pytest.raises(SystemExit) as error:
                signal.raise_signal(signal.SIGTERM)
            assert error.value.code == 128 + signal.SIGTERM
            assert transport.wal.cursor == transport.wal.end
        finally:
            transport.close()
    finally:
        signal.signal(signal.SIGTERM, original)


def test_ambient_requires_a_run():
    with pytest.raises(RuntimeError, match=r"wald run.*wald agent.*wald.dev.*WALD_MODE=dev"):
        wald.log({"loss": 1})
    wald.flush()
    wald.flush_and_close()


def test_injected_run_and_nested_dev(monkeypatch, tmp_path, server):
    path = tmp_path / "child.wal.jsonl"
    monkeypatch.setenv("WALD_RUN_ID", "att_7")
    monkeypatch.setenv("WALD_RUN_KIND", "attempt")
    monkeypatch.setenv("WALD_WAL_PATH", str(path))
    monkeypatch.setenv("WALD_SERVER_URL", server.url)
    monkeypatch.setenv("WALD_MODE", "dev")
    wald.log({"x": 1, "nan": float("nan"), "inf": float("inf"), "flag": True}, wall_time=0)
    wald.log({"ignored": float("-inf"), "huge": 10**400})
    wald.log({"y": 2}, step=5)
    wald.flush()
    assert server.requests[0][2]["run_id"] == "att_7"
    with wald.dev() as run:
        assert run.wal_path != path
        wald.log({"inner": 1})
    wald.log({"z": 3})
    wald.log_summary({"best": {"label": "final", "value": 3}})
    wald.flush_and_close()
    events = read_events(path)
    assert [e["step"] for e in events[:-1]] == [0, 5, 6]
    assert events[0] == {"type": "metrics", "step": 0, "wall_time": 0, "values": {"x": 1}}
    assert events[-1] == {"type": "summary", "values": {"best": {"label": "final", "value": 3}}}
    assert read_events(run.wal_path)[0]["values"] == {"inner": 1}
    assert server.requests[-1][2]["run_id"] == "att_7"


def test_shared_injected_wal_isolates_processes(monkeypatch, tmp_path, server):
    path = tmp_path / "att_1.child.wal.jsonl"
    monkeypatch.setenv("WALD_RUN_ID", "att_1")
    monkeypatch.setenv("WALD_WAL_PATH", str(path))
    monkeypatch.setenv("WALD_INGEST_URL", server.url)
    wald.log({"rank": 0})
    child = subprocess.run(
        [sys.executable, "-c", "import os, wald; wald.log({'rank': 1}); print(os.getpid())"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    sibling = tmp_path / f"att_1.child.p{int(child.stdout)}.wal.jsonl"
    wald.flush_and_close()
    assert sorted(e["values"]["rank"] for e in server.accepted) == [0, 1]
    stream_ids = {req[2]["stream_id"] for req in server.requests}
    assert len(stream_ids) == 2
    for rank, wal_path in enumerate((path, sibling)):
        assert [e["values"] for e in read_events(wal_path)] == [{"rank": rank}]
        meta = json.loads(Path(f"{wal_path}.meta.json").read_text())
        assert meta["run_id"] == "att_1"
        assert meta["run_kind"] == "attempt"
        assert meta["registered"] is True
        assert meta["stream_id"].startswith(f"{wal_path.stem}-")
        assert meta["stream_id"] in stream_ids
        replay = BatchTransport("att_1", "attempt", wal_path, server.url)
        assert replay.stream_id == meta["stream_id"]
        assert replay.wal.cursor == wal_path.stat().st_size
        assert replay.close()
    assert len(server.requests) == 2


@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX fork")
def test_fork_after_first_log_reopens_ambient_run(monkeypatch, tmp_path):
    path = tmp_path / "fork.wal.jsonl"
    monkeypatch.setenv("WALD_RUN_ID", "att_1")
    monkeypatch.setenv("WALD_WAL_PATH", str(path))
    monkeypatch.setenv("WALD_MODE", "offline")
    # Fork a single-threaded interpreter, independent of pytest's own threads.
    script = """
import os, wald
wald.log({"rank": 0})
pid = os.fork()
if pid == 0:
    wald.log({"rank": 1})
    wald.flush_and_close()
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
wald.log({"rank": 0})
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)
    (worker,) = tmp_path.glob("fork.p*.wal.jsonl")
    assert [e["values"]["rank"] for e in read_events(path)] == [0, 0]
    assert [e["values"]["rank"] for e in read_events(worker)] == [1]


def test_scalar_coercion_and_warn_once(monkeypatch, caplog):
    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Vector:
        def item(self):
            raise RuntimeError("expected scalar")

    class Index:
        def __index__(self):
            return 7

    monkeypatch.setenv("WALD_MODE", "offline")
    cycle = []
    cycle.append(cycle)
    with wald.dev(config={"lr": Scalar(0.01)}) as run:
        for step in (Scalar(3), Index(), 8.0, True, Scalar(1.5)):
            wald.log(
                {
                    "loss": Scalar(0.25),
                    "count": Scalar(5),
                    "ratio": Fraction(1, 2),
                    "nan": Scalar(float("nan")),
                    "inf": float("inf"),
                    "flag": Scalar(True),
                    "vector": Vector(),
                    "text": "1",
                },
                step=step,
            )
        for _ in range(2):
            wald.log_summary(
                {
                    "scores": [
                        Scalar(2),
                        {"best": Scalar(1.5), "bad": float("nan")},
                        object(),
                        float("inf"),
                    ],
                    "label": Scalar("final"),
                    "cycle": cycle,
                    "enabled": True,
                }
            )
    *metrics, summary, again, _ = read_events(run.wal_path)
    metadata = json.loads(Path(f"{run.wal_path}.meta.json").read_text())
    assert metadata["dev_start"]["config"] == {"lr": 0.01}
    assert [e["step"] for e in metrics] == [3, 7, 8, 9, 10]
    for event in metrics:
        assert event["values"] == {"loss": 0.25, "count": 5, "ratio": 0.5}
        assert type(event["values"]["count"]) is int
        assert type(event["step"]) is int
    assert summary == again
    assert summary["values"] == {
        "scores": [2, {"best": 1.5, "bad": None}, None, None],
        "label": "final",
        "cycle": [None],
        "enabled": True,
    }
    for key in ("nan", "inf", "flag", "vector", "text", "scores.bad", "scores", "step", "cycle"):
        assert caplog.text.count(f"'{key}'") == 1


def test_sections_share_next_automatic_step(monkeypatch):
    monkeypatch.setenv("WALD_MODE", "offline")
    with wald.dev() as run:
        for i in range(3):
            with wald.section("data"):
                pass
            with wald.section("step"):
                pass
            wald.log({"train/loss": i})
    assert [e["step"] for e in read_events(run.wal_path)[:-1]] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_sections_separate_compile_from_steady_steps(monkeypatch):
    monkeypatch.setenv("WALD_MODE", "offline")
    ticks = iter([0, 4, 4, 504, 504, 514, 514, 520, 520, 530, 530, 540])
    with wald.dev() as run:
        monkeypatch.setattr(runtime.time, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
        for i, name in enumerate(("data", "step", "step", "eval")):
            with wald.section(name, step=i, track_jit=True if name == "eval" else None):
                pass
        with wald.section("eval", track_jit=True):
            pass
    data, compile_step, steady, eval_jit, eval_again, _ = read_events(run.wal_path)
    assert data["values"] == {"prof/section/data_ms": 4}
    assert compile_step["values"] == {"prof/section/step_ms": 500, "prof/jit_compile_ms": 500}
    assert steady["step"] == 2
    assert steady["values"] == {
        "prof/section/step_ms": 10,
        "prof/step_ms": 10,
        "prof/steps_per_sec": 100,
    }
    assert eval_jit["values"]["prof/jit_compile_ms"] == 6
    assert eval_again["values"] == {"prof/section/eval_ms": 10}
    with wald.dev() as second, wald.section("step", track_jit=False):
        pass
    assert "prof/step_ms" in read_events(second.wal_path)[0]["values"]


def test_dev_registers_and_finishes(monkeypatch, server):
    key = uuid.uuid4().hex
    monkeypatch.setenv("WALD_API_KEY", key)
    monkeypatch.setenv("WALD_INGEST_URL", server.url)
    with wald.dev("demo", "check", {"alpha": 2}, ["train"], ttl_days=3) as run:
        assert isinstance(run, wald.RunHandle)
        assert run.run_kind == "dev"
        assert run.run_id == "dev_1"
        wald.log({"value": 0})
    url, headers, data = server.requests[0]
    assert url == "/api/v1/ingest/dev/start"
    assert headers["Authorization"] == f"Bearer {key}"
    assert data == {
        "project": "demo",
        "name": "check",
        "config": {"alpha": 2},
        "command": ["train"],
        "ttl_days": 3,
        "provenance": {},
    }
    assert server.accepted == read_events(run.wal_path)
    metadata = json.loads(Path(f"{run.wal_path}.meta.json").read_text())
    assert metadata["registered"] is True
    assert metadata["dev_start"] == data
    status = server.accepted[-1]
    assert status["status"] == "completed" and status["exit_code"] == 0
    assert status["stderr_tail"] is None
    with pytest.raises(RuntimeError, match="No active"):
        wald.log({"value": 2})


def test_dev_failure_propagates_and_restores_outer(monkeypatch, server):
    monkeypatch.setenv("WALD_SERVER_URL", server.url)
    with wald.dev() as outer:
        with pytest.raises(ValueError, match="example"), wald.dev() as inner:
            raise ValueError("example")
        wald.log({"after": 1})
    status = read_events(inner.wal_path)[-1]
    assert status["status"] == "failed" and status["exit_code"] == 1
    assert "Traceback" in status["stderr_tail"]
    assert "ValueError: example" in status["stderr_tail"]
    assert read_events(outer.wal_path)[0]["values"] == {"after": 1}
    assert status in server.accepted


@pytest.mark.parametrize(
    ("code", "expected", "exit_code"),
    [
        (None, "completed", 0),
        (0, "completed", 0),
        (128 + signal.SIGTERM, "preempted", 128 + signal.SIGTERM),
        (3, "failed", 3),
        ("bad input", "failed", 1),
    ],
)
def test_dev_system_exit(monkeypatch, code, expected, exit_code):
    monkeypatch.setenv("WALD_MODE", "offline")
    with pytest.raises(SystemExit) as error, wald.dev() as run:
        sys.exit(code)
    assert error.value.code == code
    status = read_events(run.wal_path)[-1]
    assert status["status"] == expected
    assert status["exit_code"] == exit_code
    if expected == "completed":
        assert status["stderr_tail"] is None


def test_registration_failure_falls_back_to_local(monkeypatch, server, tmp_path):
    server.start_status = 503
    monkeypatch.setenv("WALD_INGEST_URL", server.url)
    with wald.dev() as run:
        wald.log({"still": 1})
    assert run.run_id.startswith("dev_")
    assert run.wal_path == tmp_path / "wal" / f"{run.run_id}.wal.jsonl"
    assert read_events(run.wal_path)[-1]["status"] == "completed"
    assert len(server.requests) == 1
    meta = json.loads(Path(f"{run.wal_path}.meta.json").read_text())
    assert meta["run_id"] == run.run_id
    assert meta["run_kind"] == "dev"
    assert meta["stream_id"] == run.transport.stream_id
    assert meta["stream_id"].startswith(f"{run.wal_path.stem}-")
    assert meta["registered"] is False
    assert meta["dev_start"] == server.requests[0][2]


@pytest.mark.parametrize("mode", ["dev", "offline"])
def test_auto_dev_atexit(monkeypatch, tmp_path, server, mode):
    monkeypatch.setenv("WALD_MODE", mode)
    monkeypatch.setenv("WALD_SERVER_URL", server.url)
    monkeypatch.setenv("WALD_PROJECT", "debug")
    subprocess.run(
        [sys.executable, "-c", "import wald; wald.log({'x': 1}); wald.log({'x': 2})"],
        check=True,
        timeout=15,
    )
    (path,) = (tmp_path / "wal").glob("dev_*.wal.jsonl")
    events = read_events(path)
    assert [e["type"] for e in events] == ["metrics", "metrics", "status"]
    assert events[-1]["status"] == "completed"
    if mode == "dev":
        assert server.requests[0][2]["project"] == "debug"
        assert server.requests[-1][2]["run_kind"] == "dev"
        assert server.accepted == events
    else:
        assert not server.requests
        metadata = json.loads(Path(f"{path}.meta.json").read_text())
        assert metadata["registered"] is False
        assert metadata["dev_start"]["project"] == "debug"


def test_auto_dev_uncaught_error(monkeypatch, server):
    monkeypatch.setenv("WALD_MODE", "dev")
    monkeypatch.setenv("WALD_INGEST_URL", server.url)
    result = subprocess.run(
        [sys.executable, "-c", "import wald; wald.log({'x': 1}); raise ValueError('bad input')"],
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 1
    assert server.accepted[-1]["status"] == "failed"
    assert "ValueError: bad input" in server.accepted[-1]["stderr_tail"]


def test_read_queries(monkeypatch, server):
    monkeypatch.setenv("WALD_SERVER_URL", server.url + "/")
    monkeypatch.setenv("WALD_API_KEY", uuid.uuid4().hex)
    server.responses = {
        "/api/v1/projects": {"projects": [{"name": "a b"}]},
        "/api/v1/projects/a%20b": {"name": "a b"},
        "/api/v1/dev": {"dev_runs": [{"id": "d"}]},
        "/api/v1/experiments/exp": {"id": "exp"},
        "/api/v1/experiments/exp/results": {"arms": []},
        "/api/v1/experiments/exp/metrics": {"series": {}},
    }
    client = wald.Client()
    assert client.projects() == [{"name": "a b"}]
    assert client.project("a b") == {"name": "a b"}
    assert client.dev_runs("a b") == [{"id": "d"}]
    assert server.requests[-1][2] == {"project": ["a b"]}
    exp = client.experiment("exp")
    assert isinstance(exp, wald.ExperimentClient)
    assert exp.info() == {"id": "exp"}
    assert exp.results() == {"arms": []}
    assert exp.metrics(["train/loss", "acc"], "all", "wall_time", "mean_std", 120, 0.5) == {
        "series": {}
    }
    assert server.requests[-1][2] == {
        "keys": ["train/loss,acc"],
        "group": ["all"],
        "x_axis": ["wall_time"],
        "aggregate": ["mean_std"],
        "max_points": ["120"],
        "ema": ["0.5"],
    }
    exp.metrics()
    assert server.requests[-1][2] == {
        "group": ["experiment"],
        "x_axis": ["step"],
        "aggregate": ["none"],
        "max_points": ["800"],
        "ema": ["0.0"],
    }
    assert all("Authorization" not in headers for _, headers, _ in server.requests)


def test_export_and_optional_pandas(monkeypatch, server):
    rows = [{"metric_key": "loss", "step": 5, "value": 0.2}]
    server.responses["/api/v1/experiments/e/export"] = {"experiment_id": "e", "rows": rows}
    exp = wald.Client(server.url).experiment("e")
    assert exp.to_records() == rows
    assert server.requests[-1][2] == {"include_system": ["false"]}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "pandas", None)
        with pytest.raises(ImportError, match="pandas.*to_records"):
            exp.to_dataframe()

    try:
        import pandas as pd
    except ImportError:
        # Exercise the constructor and HTTP request in the stdlib-only installation.
        class DataFrame(list):
            def to_dict(self, orient):
                assert orient == "records"
                return list(self)

        pd = SimpleNamespace(DataFrame=DataFrame)
        monkeypatch.setitem(sys.modules, "pandas", pd)
    frame = exp.to_dataframe(keys="loss", include_system=True)
    assert isinstance(frame, pd.DataFrame)
    assert frame.to_dict(orient="records") == rows
    assert server.requests[-1][2] == {"keys": ["loss"], "include_system": ["true"]}


def test_flock_unsupported_falls_back_to_unlocked_unique_wal(monkeypatch, tmp_path, caplog):
    import errno as _errno

    from wald.client import wal as wal_mod

    monkeypatch.setenv("WALD_RUN_ID", "att_lustre")
    monkeypatch.setenv("WALD_WAL_PATH", str(tmp_path / "att_lustre.child.wal.jsonl"))
    monkeypatch.setenv("WALD_MODE", "offline")

    def unsupported(_stream):
        raise OSError(_errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(wal_mod, "_lock_writer", unsupported)
    wald.log({"loss": 0.5}, step=0)
    wald.flush_and_close()
    files = list(tmp_path.glob("att_lustre.child.p*.wal.jsonl"))
    assert len(files) == 1
    assert read_events(files[0])[0]["values"] == {"loss": 0.5}
    assert "locking unavailable" in caplog.text


def test_unstepped_section_tracks_explicit_log_steps(monkeypatch):
    monkeypatch.setenv("WALD_MODE", "offline")
    with wald.dev() as run:
        for i in (0, 1, 100):
            with wald.section("step"):
                pass
            wald.log({"train/loss": float(i)}, step=i)
    events = read_events(run.wal_path)[:-1]
    section_steps = [e["step"] for e in events if "prof/section/step_ms" in e["values"]]
    loss_steps = [e["step"] for e in events if "train/loss" in e["values"]]
    assert section_steps == [0, 1, 2]
    assert loss_steps == [0, 1, 100]


def test_distinct_hosts_get_distinct_stream_ids_and_reopen_reuses(tmp_path):
    w1 = tmp_path / "host1" / "att_9.child.wal.jsonl"
    w2 = tmp_path / "host2" / "att_9.child.wal.jsonl"
    t1 = BatchTransport("att_9", "attempt", w1, None)
    t2 = BatchTransport("att_9", "attempt", w2, None)
    sid1, sid2 = t1.stream_id, t2.stream_id
    t1.close()
    t2.close()
    assert sid1 != sid2
    reopened = BatchTransport("att_9", "attempt", w1, None)
    assert reopened.stream_id == sid1
    reopened.close()


def test_reentrant_logging_and_non_dict_summary_guard(monkeypatch, caplog):
    monkeypatch.setenv("WALD_MODE", "offline")
    with wald.dev() as run:
        # Acquiring _lock in the same thread (e.g. signal handler during log) must not deadlock.
        with run._lock:
            wald.log({"from_handler": 1.0})
        wald.log_summary(None)  # type: ignore[arg-type]
        wald.log_summary(3.0)  # type: ignore[arg-type]
    events = read_events(run.wal_path)
    assert [e["type"] for e in events] == ["metrics", "status"]
    assert "Ignoring invalid summary" in caplog.text


def test_reused_wal_path_does_not_inherit_registered_flag_across_dev_runs(tmp_path, server):
    path = tmp_path / "shared_dev.wal.jsonl"
    first = BatchTransport("dev_online", "dev", path, server.url, dev_start={"name": "one"})
    assert first.close()
    assert json.loads(Path(f"{path}.meta.json").read_text())["registered"] is True

    second = BatchTransport("dev_offline", "dev", path, None, dev_start={"name": "two"})
    assert second.close()
    meta = json.loads(Path(f"{path}.meta.json").read_text())
    assert meta["run_id"] == "dev_offline"
    assert meta["registered"] is False


@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX fork")
def test_forked_child_cannot_write_inherited_wal_directly(tmp_path):
    path = tmp_path / "parent.wal.jsonl"
    script = f"""
import os
from wald.client.wal import LocalWAL
for lock in (True, False):
    wal = LocalWAL({str(path)!r} + str(lock), lock=lock)
    pid = os.fork()
    if pid == 0:
        try:
            wal.append({{"type": "metrics"}})
        except RuntimeError:
            os._exit(0)
        os._exit(2)
    _, status = os.waitpid(pid, 0)
    wal.close()
    assert status == 0, status
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)


def test_log_eval_modes_and_validation(monkeypatch):
    monkeypatch.setenv("WALD_MODE", "offline")
    with wald.dev(project="eval-proj", name="eval-modes") as run:
        wald.log_eval("eval/gsm8k", [True, False, True, True], item_ids=["q0", "q1", "q2", "q3"], step=10)
        wald.log_eval("eval/return", [10.0, 12.0, 14.0], paired_items=True, step=20)
        wald.log_eval("eval/mmlu", k=75, n=100, step=30)
        wald.log_eval("eval/reward", mean=5.5, std=1.2, n=50, step=40, log_scalar=False)
        with pytest.raises(ValueError):
            wald.log_eval("eval/bad", [1.0, 2.0], item_ids=["a"])  # length mismatch
        with pytest.raises(ValueError):
            wald.log_eval("eval/bad", [1.0, 2.0], item_ids=["a", "a"])  # duplicate ids
        with pytest.raises(ValueError):
            wald.log_eval("eval/bad", k=101, n=100)  # k > n
        with pytest.raises(ValueError):
            wald.log_eval("eval/bad")  # no mode

    events = read_events(run.wal_path)
    eval_events = [e for e in events if e["type"] == "eval_samples"]
    metric_events = [e for e in events if e["type"] == "metrics"]
    assert len(eval_events) == 4
    assert len(metric_events) == 3  # 4th used log_scalar=False

    e0, e1, e2, e3 = eval_events
    assert e0["key"] == "eval/gsm8k" and e0["is_binary"] is True and e0["k"] == 3 and e0["n"] == 4
    assert e0["scores"] == [1, 0, 1, 1] and e0["item_ids"] == ["q0", "q1", "q2", "q3"]
    assert e0["paired_items"] is True and e0["step"] == 10
    assert e1["key"] == "eval/return" and e1["is_binary"] is False and e1["paired_items"] is True
    assert e1["mean"] == pytest.approx(12.0) and e1["std"] == pytest.approx(2.0)
    assert e2["key"] == "eval/mmlu" and e2["is_binary"] is True and e2["k"] == 75 and e2["n"] == 100
    assert e3["key"] == "eval/reward" and e3["mean"] == 5.5 and e3["std"] == 1.2 and e3["n"] == 50
