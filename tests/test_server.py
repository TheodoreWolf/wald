import asyncio
import csv
import gzip
import io
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from wald.server import api_ingest
from wald.server.app import create_combined_app, create_ingest_app, create_ui_app
from wald.server.chunks import (
    CHUNK_SIZE,
    aggregate_seed_series,
    apply_ema,
    decode_chunk,
    downsample_series,
    encode_chunk,
    iter_points,
)
from wald.server.db import Conflict, Database
from wald.server.sse import SSEBroker

API = "/api/v1"
SPEC = """project: physics
experiment: ablation
entrypoint: package.train:main
kwargs: {lr: 1, hidden: 128}
metric: {name: loss, goal: minimize}
seeds: [4, 8]
"""


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "db" / "test.sqlite3")
    yield database
    database.close()


@pytest.fixture
def clients(db):
    key = secrets.token_urlsafe()
    broker = SSEBroker()
    with (
        TestClient(create_ingest_app(db, broker, key)) as ingest,
        TestClient(create_ui_app(db, broker)) as ui,
    ):
        ingest.headers["Authorization"] = f"Bearer {key}"
        yield ingest, ui


def post(client, path, **data):
    response = client.post(API + path, json=data)
    assert response.status_code == 200, response.text
    return response.json()


def metric(step, **values):
    return dict(type="metrics", step=step, wall_time=1000 + step, values=values)


def test_blocks_and_slicing(db):
    points = [(i + 0.5, i * 2, 1.25) for i in range(CHUNK_SIZE)]
    payload = encode_chunk(points)
    assert len(payload) < CHUNK_SIZE * 24
    assert decode_chunk(payload) == points
    run = db.start_dev_run()["dev_run_id"]
    for start in range(0, CHUNK_SIZE * 2 + 1, 5):
        db.ingest_batch("dev", run, [metric(i, loss=i / 4) for i in range(start, start + 5)])
    with db.transaction() as conn:
        for pragma, value in [
            ("journal_mode", "wal"),
            ("synchronous", 1),
            ("foreign_keys", 1),
            ("busy_timeout", 10000),
        ]:
            assert conn.execute("PRAGMA " + pragma).fetchone()[0] == value
        counts = conn.execute("SELECT count FROM metric_chunks ORDER BY chunk_seq")
        assert [r[0] for r in counts] == [CHUNK_SIZE, CHUNK_SIZE, 1]
        for axis, offset in [("step", 0), ("wall_time", 1000)]:
            actual = list(
                iter_points(
                    conn, "dev", run, "loss", start=offset + 510, end=offset + 513, x_axis=axis
                )
            )
            assert actual == [(i, i + 1000, i / 4) for i in range(510, 514)]


def test_downsample_ema_and_bands():
    xs = list(range(20000))
    ys = [1.0] * len(xs)
    ys[302], ys[303] = 100, -10
    sampled, values = downsample_series(xs, ys)
    assert len(values) <= 800
    assert sampled == sorted(set(sampled))
    assert sampled[0] == 0 and sampled[-1] == 19999
    assert max(values) == 100 and min(values) == -10
    for n in [1, 2, 3, 4, 7, 25]:
        assert len(downsample_series(xs, ys, n)[0]) <= n
    assert apply_ema([1, 3, 6], 0.5) == [1, 2, 4]
    assert apply_ema([], 0) == []
    with pytest.raises(ValueError):
        apply_ema([1], 1)
    curves = [([1, 2, 3], [1, 2, 3]), ([1, 3], [3, 5])]
    xs_m, ys_m, lo_m, hi_m, n_m = aggregate_seed_series(curves)
    s2 = 2**0.5
    assert xs_m == [1, 2, 3] and ys_m == [2, 3, 4] and n_m == 2
    assert lo_m == pytest.approx([2 - s2, 3 - s2, 4 - s2])
    assert hi_m == pytest.approx([2 + s2, 3 + s2, 4 + s2])
    assert aggregate_seed_series(curves, "median_iqr") == (
        [1, 2, 3],
        [2, 3, 4],
        [1.5, 2.5, 3.5],
        [2.5, 3.5, 4.5],
        2,
    )
    assert aggregate_seed_series([]) == ([], [], [], [], 0)
    assert len(aggregate_seed_series([(xs, ys)], max_points=100)[0]) <= 100


@pytest.mark.parametrize(
    ("method", "params", "count"),
    [
        ("oat", "factors: {lr: [1,2,3], clip: [0.1]}", 4),
        ("grid", "factors: {lr: [1,2,3], clip: [0.1,0.2]}", 6),
        ("random", "n_samples: 3, rng_seed: 39, space: {lr: [1,2,3]}", 3),
    ],
)
def test_create_and_lease(clients, method, params, count):
    ingest, ui = clients
    raw = SPEC + "seed_kwarg: rng\nsweep: {method: " + method + ", " + params + "}"
    exp = post(ingest, "/agent/experiments", raw_yaml=raw, provenance={"git_dirty": True})
    eid = exp["experiment_id"]
    assert exp["method_count"] == count and exp["run_count"] == count * 2
    info = ui.get(f"{API}/experiments/{eid}").json()
    assert info["provenance"]["git_dirty"] and info["raw_yaml"] == raw
    assert len(info["methods"]) == count and info["progress"]["pending"] == count * 2
    assert info["methods"][0]["is_baseline"] == (method == "oat")
    lease = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w", run_index=1)
    assert lease["kwargs"] == dict(info["methods"][0]["resolved_kwargs"], rng=8)
    assert lease["run_index"] == 1 and lease["metric"] == {"name": "loss", "goal": "minimize"}
    empty = post(ingest, "/agent/lease", experiment_id=eid, worker_id="another", run_index=1)
    assert empty == dict(
        leased=False,
        experiment_done=False,
        running_count=1,
        pending_count=count * 2 - 1,
        run_status="running",
    )
    missing = ingest.post(
        f"{API}/agent/lease",
        json={"experiment_id": eid, "worker_id": "another", "run_index": 999},
    )
    assert missing.status_code == 404
    assert ui.get(API + "/projects").json()["projects"][0]["active_runs"] == 1
    assert ui.post(API + "/experiments", json={"raw_yaml": "bad"}).status_code == 422


def test_atomic_leasing(db):
    eid = db.create_experiment(SPEC)["experiment_id"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda i: db.lease(eid, str(i)), range(16)))
    assert sorted(r["run_index"] for r in replies if r["leased"]) == [0, 1]
    assert len(db.active()["runs"]) == 2


def test_historical_lease_start_and_retry(clients):
    ingest, ui = clients
    eid = post(ingest, "/agent/experiments", raw_yaml=SPEC)["experiment_id"]
    request = dict(experiment_id=eid, worker_id="bridge", run_index=0)
    for invalid in (True, "not a timestamp", "2025-01-01T12:00:00", 1e100, "0001-01-01T00:00:00+01:00"):
        response = ingest.post(API + "/agent/lease", json=dict(request, started_at=invalid))
        assert response.status_code == 422

    first = post(ingest, "/agent/lease", **request, started_at=0)
    post(ingest, "/agent/complete", run_id=first["run_id"], status="preempted")
    retry = post(ingest, "/agent/lease", **request, started_at="2025-01-01T12:00:00.125+02:00")
    assert retry["retry_number"] == 2
    runs = {r["id"]: r for r in ui.get(f"{API}/experiments/{eid}").json()["runs"]}
    assert runs[first["run_id"]]["started_at"] == "1970-01-01T00:00:00.000000Z"
    run = runs[retry["run_id"]]
    assert run["started_at"] == "2025-01-01T10:00:00.125000Z"
    assert run["started_at"] < run["created_at"] <= run["updated_at"] < retry["lease_expires_at"]

    live = post(ingest, "/agent/lease", experiment_id=eid, worker_id="live")
    runs = ui.get(f"{API}/experiments/{eid}").json()["runs"]
    current = next(r for r in runs if r["id"] == live["run_id"])
    assert current["started_at"] == current["updated_at"]


def test_retry_stale_lease_late_wal_and_agent_completion(clients, db):
    ingest, ui = clients
    eid = post(ui, "/experiments", raw_yaml=SPEC)["experiment_id"]
    path = f"{API}/experiments/{eid}"

    def lease():
        return post(ingest, "/agent/lease", worker_id="host", experiment_id=eid)

    def log(run_id, *events):
        return post(ingest, "/ingest/batch", run_kind="run", run_id=run_id, events=events)

    old = lease()
    rid = old["run_id"]
    bad = ingest.post(API + "/agent/heartbeat", json=dict(run_id=rid, worker_id="other"))
    assert bad.status_code == 409
    assert post(ingest, "/agent/heartbeat", run_id=rid, worker_id="host")["ok"]
    log(rid, metric(1, loss=-100))
    with db.transaction(write=True) as conn:
        conn.execute("UPDATE runs SET lease_expires_at='2000-01-01T00:00:00Z'")
    retry = lease()
    assert retry["method_id"] == old["method_id"] and retry["seed"] == old["seed"] and retry["retry_number"] == 2
    assert (
        ingest.post(
            API + "/agent/heartbeat", json=dict(run_id=rid, worker_id="host")
        ).status_code
        == 409
    )
    assert (
        ingest.post(
            API + "/agent/complete", json=dict(run_id=rid, status="completed")
        ).status_code
        == 409
    )
    log(rid, metric(2, loss=-101), dict(type="status", status="completed"))
    for leased_run, value in [(retry, 3), (lease(), 5)]:
        current = leased_run["run_id"]
        log(
            current,
            metric(1, loss=value),
            dict(type="summary", values={"accuracy": 0.8}),
            dict(type="provenance", data={"host": "node"}),
            dict(type="status", status="completed"),
        )
        result = post(
            ingest, "/agent/complete", run_id=current, status="completed", exit_code=0
        )
        assert result["run_status"] == "completed"
    assert result["experiment_status"] == "completed" and lease()["experiment_done"]
    info = ui.get(path).json()
    assert info["runs"][0]["status"] == "preempted"
    assert info["runs"][1]["provenance"] == {"host": "node"}
    assert info["best_metric"] == 3 and info["progress"]["completed"] == 2
    curve = ui.get(path + "/metrics?aggregate=mean_std").json()["series"]["loss"][0]
    assert curve["y"] == [4] and curve["y_low"] == pytest.approx([4 - 2**0.5]) and curve["n_seeds"] == 2
    assert curve["n_at_x"] == [2]
    assert len(ui.get(path + "/metrics?include_failed=true").json()["series"]["loss"]) == 3
    results = ui.get(path + "/results").json()["rows"][0]
    assert results["metrics"]["loss"]["mean"] == pytest.approx(4.0)
    assert results["metrics"]["loss"]["std"] == pytest.approx(2**0.5)
    assert results["metrics"]["loss"]["n"] == 2
    assert results["metrics"]["loss"]["ci_low"] is not None and results["metrics"]["loss"]["ci_high"] is not None
    assert len(results["runs"][0]["retries"]) == 1
    assert [r["value"] for r in ui.get(path + "/export").json()["rows"]] == [3, 5]
    with db.transaction() as conn:
        assert [
            tuple(r)
            for r in conn.execute(
                "SELECT objective,status,rng_seed FROM sweep_observations ORDER BY objective"
            )
        ] == [(3, "completed", 0), (5, "completed", 0)]


@pytest.mark.parametrize("status", ["failed", "oom", "preempted"])
def test_terminal_states(db, status):
    eid = db.create_experiment(SPEC)["experiment_id"]
    rid = db.lease(eid, "host")["run_id"]
    db.ingest_batch("run", rid, [metric(0, loss=9)])
    result = db.complete(rid, status, 137, "traceback")
    assert result["run_status"] == ("pending" if status == "preempted" else "failed")
    assert db.experiment(eid)["runs"][0]["stderr_tail"] == "traceback"
    assert db.metrics(experiment_id=eid)["series"] == {}
    assert db.results(eid)["rows"][0]["metrics"] == {}
    if status == "preempted":
        assert db.lease(eid, "host")["retry_number"] == 2
    else:
        other = db.lease(eid, "host")["run_id"]
        assert db.complete(other, "completed")["experiment_status"] == "failed"


def test_dev_gzip_isolation_active_and_exports(clients):
    ingest, ui = clients
    exp = post(ui, "/experiments", raw_yaml=SPEC + "sweep: {method: grid, factors: {lr: [1,2]}}")
    eid = exp["experiment_id"]
    path = f"{API}/experiments/{eid}"
    run_id = post(ingest, "/agent/lease", worker_id="host", experiment_id=eid)["run_id"]
    dev = post(
        ingest,
        "/ingest/dev/start",
        name="probe",
        project="physics",
        config={"a": True},
        command=["uv", "run", "example.py"],
        provenance={"cluster": "local"},
    )["dev_run_id"]
    active = ui.get(API + "/active").json()
    assert active["runs"][0]["id"] == run_id and active["dev_runs"][0]["id"] == dev
    events = [
        metric(1, loss=90, **{"sys/cpu": 50}),
        metric(2, loss=100),
        dict(type="summary", values={"other": 1}),
        dict(type="provenance", data={"host": "dev"}),
        dict(type="status", status="failed", exit_code=1, stderr_tail="debug", wall_time=1003),
    ]
    body = gzip.compress(json.dumps(dict(run_kind="dev", run_id=dev, events=events)).encode())
    response = ingest.post(
        API + "/ingest/batch", content=body, headers={"Content-Encoding": "gzip"}
    )
    assert response.json() == dict(accepted=5, skipped=0, run_id=dev)
    detail = ui.get(f"{API}/dev/{dev}").json()
    assert detail["provenance"] == {"cluster": "local", "host": "dev"}
    assert detail["summary"] == {"loss": 100, "sys/cpu": 50, "other": 1}
    assert detail["metric_keys"] == ["loss", "sys/cpu"] and detail["exit_code"] == 1
    assert ui.get(API + "/dev?status=failed&project=physics").json()["dev_runs"][0]["id"] == dev
    assert not ui.get(API + "/dev?status=running").json()["dev_runs"]
    plot = ui.get(f"{API}/dev/{dev}/metrics?ema=0.5&x_axis=wall_time&keys=loss").json()
    assert plot["series"]["loss"][0]["x"] == [0, 1]
    assert plot["series"]["loss"][0]["y"] == [90, 95]
    assert ui.get(f"{API}/dev/{dev}/metrics?group=system").json()["metric_keys"] == ["sys/cpu"]
    post(
        ingest,
        "/ingest/batch",
        run_kind="run",
        run_id=run_id,
        events=[metric(i, loss=i, **{"prof/step_ms": 2}) for i in range(1000)],
    )
    post(ingest, "/agent/complete", run_id=run_id, status="completed")
    assert ui.get(API + "/active").json() == dict(runs=[], dev_runs=[])
    project = ui.get(API + "/projects/physics").json()
    assert project["dev_run_count"] == 1 and [e["id"] for e in project["experiments"]] == [eid]
    assert dev not in ui.get(path + "/results").text
    result = ui.get(path + "/results.csv")
    assert "attachment" in result.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(result.text)))
    assert len(rows) == 2 and float(rows[0]["loss_mean"]) == 999
    assert rows[0]["lr"] == "1" and "hidden" not in rows[0]
    chart = ui.get(path + "/metrics?group=all&keys=loss&max_points=20").json()
    assert chart["metric_keys"] == ["loss"] and len(chart["series"]["loss"][0]["x"]) <= 20
    assert ui.get(path + "/metrics?group=system").json()["metric_keys"] == ["prof/step_ms"]
    exported = ui.get(path + "/export").json()
    assert len(exported["rows"]) == 1000 and exported["varying_keys"] == ["lr"]
    assert all(r["run_id"] == run_id and r["lr"] == 1 for r in exported["rows"])
    extra = ui.get(path + "/export?keys=prof/step_ms&include_system=true").json()
    assert len(extra["rows"]) == 1000 and extra["rows"][0]["metric_key"] == "prof/step_ms"
    assert ui.get(path + "/metrics?ema=1").status_code == 422
    assert ui.get(path + "/metrics?max_points=0").status_code == 422
    assert ui.get(path + "/metrics?group=invalid").status_code == 422


def test_dev_ttl_pin_and_clear(clients, db):
    ingest, ui = clients

    def start(project=None):
        run = post(ingest, "/ingest/dev/start", project=project)["dev_run_id"]
        db.ingest_batch("dev", run, [metric(1, z=5)])
        return run

    pinned = start("p")
    expired = start()
    edited = ui.patch(f"{API}/dev/{pinned}", json={"name": "saved", "pinned": True}).json()
    assert edited["name"] == "saved" and edited["pinned"] is True
    with db.transaction(write=True) as conn:
        conn.execute("UPDATE dev_runs SET expires_at='2000-01-01T00:00:00Z'")
    assert len(ui.get(API + "/dev?include_expired=true").json()["dev_runs"]) == 2
    assert [r["id"] for r in ui.get(API + "/dev").json()["dev_runs"]] == [pinned]
    assert ui.get(f"{API}/dev/{expired}").status_code == 404
    with db.transaction() as conn:
        assert [r[0] for r in conn.execute("SELECT run_id FROM metric_chunks")] == [pinned]
    single = start()
    assert ui.delete(f"{API}/dev/{single}").status_code == 200
    assert ui.delete(f"{API}/dev/{single}").status_code == 404
    start("p")
    start("other")
    assert post(ui, "/dev/clear", project="p") == {"deleted": 1}
    assert post(ui, "/dev/clear", expired_only=True) == {"deleted": 0}
    assert post(ui, "/dev/clear", include_pinned=True, expired_only=True) == {"deleted": 1}
    assert post(ui, "/dev/clear") == {"deleted": 1}
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) FROM metric_chunks").fetchone()[0] == 0


def test_split_security_and_spa(db, tmp_path):
    key = secrets.token_urlsafe()
    broker = SSEBroker()
    (tmp_path / "index.html").write_text("<h1>Wald</h1>")
    (tmp_path / "bundle.js").write_text("void 0")
    with pytest.raises(ValueError):
        create_ingest_app(db, broker, "")
    with (
        TestClient(create_ingest_app(db, broker, key)) as ingest,
        TestClient(create_ui_app(db, broker, tmp_path)) as ui,
    ):
        for route in (
            "/ingest/health",
            "/ingest/batch",
            "/ingest/dev/start",
            "/agent/experiments",
            "/agent/lease",
            "/agent/heartbeat",
            "/agent/complete",
        ):
            method = "GET" if route.endswith("health") else "POST"
            for headers in (
                {},
                {"Authorization": f"Bearer {secrets.token_urlsafe()}"},
                {"Authorization": key},
            ):
                response = ingest.request(method, API + route, headers=headers, content=b"{")
                assert response.status_code == 401
            assert ui.request(method, API + route).status_code == 404
        ingest.headers["Authorization"] = "Bearer " + key
        assert ingest.get(API + "/ingest/health").json() == {"ok": True, "role": "ingest"}
        for path in (API + "/projects", API + "/active", "/openapi.json", "/docs", "/"):
            assert ingest.get(path).status_code == 404
        assert ui.get(API + "/health").json()["role"] == "ui"
        assert ui.get("/").text == ui.get("/experiments/abc").text == "<h1>Wald</h1>"
        assert ui.get("/bundle.js").text == "void 0"
        assert ui.get("/api/missing").status_code == 404
    with TestClient(create_combined_app(db, broker, key, tmp_path)) as app:
        assert app.get(API + "/projects").status_code == 200
        assert app.get(API + "/ingest/health").status_code == 401
        assert (
            app.get(API + "/ingest/health", headers={"Authorization": "Bearer " + key}).status_code
            == 200
        )


def test_batch_rejections(clients, db):
    ingest, ui = clients
    run = db.start_dev_run()["dev_run_id"]
    bad = ingest.post(API + "/ingest/batch", headers={"Content-Encoding": "gzip"}, content=b"bad")
    assert bad.status_code == 400
    invalid = ingest.post(
        API + "/ingest/batch",
        json=dict(run_kind="dev", run_id=run, events=[metric(1, x=2), metric(2, x="bad")]),
    )
    assert invalid.status_code == 422
    assert ui.get(f"{API}/dev/{run}").json()["metric_keys"] == []
    missing = ingest.post(
        API + "/ingest/batch", json=dict(run_kind="run", run_id=run, events=[])
    )
    assert missing.status_code == 404


def test_sse_cross_thread_filters_ping_and_commit(db):
    broker = db.broker = SSEBroker()
    dev = db.start_dev_run(project="physics")["dev_run_id"]

    async def listen():
        stream = broker.stream(dev_run_id=dev, project="physics", ping_interval=0.2)
        assert await anext(stream) == "event: ping\ndata: {}\n\n"
        with broker.subscribe(experiment_id="elsewhere") as ignored:
            broker.publish("metrics", dict(project="other", dev_run_id=dev))
            broker.publish("dev_updated", dict(project="physics", dev_run_id="other"))
            await asyncio.to_thread(
                db.ingest_batch,
                "dev",
                dev,
                [metric(0, x=1), dict(type="status", status="completed")],
            )
            for name in ("metrics", "run_status", "dev_updated"):
                event = await anext(stream)
                assert event.startswith(f"event: {name}\n") and dev in event
            assert ignored.empty()
            assert db.dev_run(dev)["status"] == "completed"
            assert (await anext(stream)).startswith("event: ping")
        await stream.aclose()

    asyncio.run(listen())


def test_full_resolution_seed_aggregation(db):
    eid = db.create_experiment(SPEC)["experiment_id"]
    for i in range(2):
        run = db.lease(eid, "host")["run_id"]
        db.ingest_batch(
            "run", run, [metric(j, loss=100 if j == 10 + i else 0) for j in range(2000)]
        )
    curve = db.metrics(experiment_id=eid, aggregate="mean_std", max_points=10)["series"]["loss"][0]
    assert max(curve["y"]) == 50
    assert max(curve["y_high"]) == pytest.approx(50 + 50 * 2**0.5)
    assert len(curve["x"]) <= 10
    db.ingest_batch("run", run, [metric(2000, loss=1)])
    curve = db.metrics(experiment_id=eid, aggregate="median_iqr", max_points=10)["series"]["loss"][
        0
    ]
    assert curve["x"][-1] == 2000 and curve["y"][-1] == 1


def test_expired_completion_cannot_claim_run(db, clients):
    ingest, _ = clients
    eid = db.create_experiment(SPEC)["experiment_id"]
    old = db.lease(eid, "lost", lease_seconds=-1)
    new = db.lease(eid, "replacement")
    assert new["method_id"] == old["method_id"] and new["seed"] == old["seed"]
    for action, fields in [
        ("heartbeat", dict(worker_id="lost")),
        ("complete", dict(status="completed", objective_value=99)),
    ]:
        response = ingest.post(
            f"{API}/agent/{action}", json=dict(run_id=old["run_id"], **fields)
        )
        assert response.status_code == 409
    info = db.experiment(eid)
    assert info["runs"][0]["status"] == "preempted"
    assert info["runs"][1]["id"] == new["run_id"] and info["runs"][1]["is_latest"]
    assert info["progress"]["running"] == 1
    assert info["best_metric"] is None


@pytest.mark.parametrize("refresh", [False, True])
def test_outage_can_renew_and_complete_before_reassignment(db, refresh):
    eid = db.create_experiment(SPEC)["experiment_id"]
    for index in range(2):
        rid = db.lease(eid, "owner", lease_seconds=-1)["run_id"]
        db.ingest_batch("run", rid, [metric(0, loss=5)])
        if refresh:
            assert not db.active()["runs"]
            assert db.experiment(eid)["runs"][index]["effective_status"] == "pending"
        if index == 0:
            with pytest.raises(Conflict):
                db.heartbeat(rid, "stranger")
            renewed = db.heartbeat(rid, "owner", lease_seconds=60)
            (run_item,) = db.active()["runs"]
            assert renewed == dict(ok=True, lease_expires_at=run_item["lease_expires_at"])
            assert run_item["finished_at"] is None
            assert db.experiment(eid)["runs"][index]["summary"] == {"loss": 5}
        result = db.complete(rid, "completed", objective_value=3 if index else None)
        assert result["run_status"] == "completed"
        with pytest.raises(Conflict):
            db.heartbeat(rid, "owner")
        with pytest.raises(Conflict):
            db.complete(rid, "failed")
    info = db.experiment(eid)
    assert info["status"] == "completed"
    assert [r["objective_value"] for r in info["runs"] if r["is_latest"]] == [5, 3]
    assert info["best_metric"] == 3


def test_terminal_wal_recovers_unclaimed_run(db):
    eid = db.create_experiment(SPEC)["experiment_id"]
    rid = db.lease(eid, "owner", lease_seconds=-1)["run_id"]
    assert not db.active()["runs"]
    events = [metric(1, loss=4), dict(type="status", status="completed", wall_time=1002)]
    db.ingest_batch("run", rid, events)
    assert db.experiment(eid)["best_metric"] == 4
    db.complete(rid, "completed")
    run_rec = db.experiment(eid)["runs"][0]
    assert datetime.fromisoformat(run_rec["finished_at"].replace("Z", "+00:00")).timestamp() == 1002


@pytest.mark.parametrize("timeout", [False, True])
def test_preemption_limit_fails_run_and_experiment(tmp_path, timeout):
    db = Database(tmp_path / "cap.db", max_preempted_attempts=2)
    eid = db.create_experiment(SPEC.replace("[4, 8]", "[4]"))["experiment_id"]
    first = db.lease(eid, "first")["run_id"]
    assert db.complete(first, "preempted")["run_status"] == "pending"
    second = db.lease(eid, "second", lease_seconds=-1)["run_id"]
    if not timeout:
        assert db.complete(second, "preempted")["run_status"] == "failed"
    assert db.lease(eid, "third")["experiment_done"]
    info = db.experiment(eid)
    assert info["status"] == "failed"
    assert info["runs"][-1]["effective_status"] == "failed"
    assert [r["status"] for r in info["runs"]] == ["preempted", "preempted"]
    with pytest.raises(Conflict):
        db.heartbeat(second, "second")
    with pytest.raises(Conflict):
        db.complete(second, "completed")


def test_observation_survives_reopen_and_replay(tmp_path):
    filename = tmp_path / "reopen.db"
    db = Database(filename)
    eid = db.create_experiment(
        SPEC + "sweep: {method: random, n_samples: 1, rng_seed: 42, space: {lr: [3]}}"
    )["experiment_id"]
    run = db.lease(eid, "host")["run_id"]
    db.complete(run, "completed", objective_value=13)
    db.close()
    db = Database(filename)
    db.ingest_batch("run", run, [metric(1, loss=7)])
    db.complete(run, "completed")
    assert db.experiment(eid)["best_metric"] == 13
    with db.transaction() as conn:
        rows = conn.execute("SELECT * FROM sweep_observations").fetchall()
        assert len(rows) == 1
        assert rows[0]["objective"] == 13 and rows[0]["rng_seed"] == 42
        assert json.loads(rows[0]["params_json"]) == {"lr": 3}
    db.close()


@pytest.mark.parametrize("source", ["generated", "environment", "explicit"])
def test_startup_auth(monkeypatch, capsys, tmp_path, source):
    from wald.server import app

    monkeypatch.delenv("WALD_API_KEY", raising=False)
    key = secrets.token_urlsafe()
    if source == "environment":
        monkeypatch.setenv("WALD_API_KEY", key)
    if source == "explicit":
        monkeypatch.setenv("WALD_API_KEY", secrets.token_urlsafe())

    async def check(ui, ingest):
        output = capsys.readouterr().err
        if source == "generated":
            token = output.split("WALD_API_KEY=")[1].strip()
            assert len(token) >= 40
        else:
            token = key
            assert key not in output
        listener = ingest or ui
        with TestClient(listener.config.app) as client:
            assert client.get(API + "/ingest/health").status_code == 401
            assert (
                client.get(
                    API + "/ingest/health", headers={"Authorization": "Bearer " + token}
                ).status_code
                == 200
            )

    monkeypatch.setattr(app, "_serve", check)
    app.run_server(
        db_path=tmp_path / "startup.db",
        api_key=key if source == "explicit" else None,
        single_port=source == "explicit",
    )


def test_wal_retries_overlap_and_stream_isolation(clients, db):
    ingest, _ = clients
    run = db.start_dev_run()["dev_run_id"]

    def send(events, stream="child"):
        return post(
            ingest, "/ingest/batch", run_kind="dev", run_id=run, stream_id=stream, events=events
        )

    batch = [
        dict(metric(0, x=1), wal_offset=0),
        dict(type="summary", values={"note": "ok"}, wal_offset=10),
        dict(type="provenance", data={"host": "here"}, wal_offset=20),
    ]
    assert send(batch) == dict(accepted=3, skipped=0, run_id=run)
    assert send(batch) == dict(accepted=0, skipped=3, run_id=run)
    suffix = [
        dict(metric(1, x=2), wal_offset=30),
        dict(type="status", status="completed", wal_offset=40),
    ]
    assert send(batch[1:] + suffix) == dict(accepted=2, skipped=2, run_id=run)
    assert send(suffix) == dict(accepted=0, skipped=2, run_id=run)
    assert send([dict(metric(2, x=3), wal_offset=0)], "other")["accepted"] == 1
    assert send([metric(3, x=4)])["accepted"] == 1
    assert db.metrics(dev_run_id=run)["series"]["x"][0]["y"] == [1, 2, 3, 4]
    assert db.dev_run(run)["status"] == "completed"
    db.delete_dev_run(run)
    with db.transaction() as conn:
        assert not conn.execute("SELECT * FROM ingest_streams").fetchall()


def test_wal_cursor_rolls_back_on_failure_and_serializes_retries(db):
    run = db.lease(db.create_experiment(SPEC)["experiment_id"], "host")["run_id"]
    point = dict(metric(1, x=10), wal_offset=1)
    with pytest.raises(ValueError, match="finite"):
        db.ingest_batch("run", run, [dict(point, values={"x": float("nan")})], "worker")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: db.ingest_batch("run", run, [point], "worker"), range(4))
        )
    assert sum(r["accepted"] for r in results) == 1
    assert sum(r["skipped"] for r in results) == 3


@pytest.mark.parametrize("uneven", [False, True])
def test_wall_time_aligns_sequential_seeds(db, uneven):
    eid = db.create_experiment(SPEC)["experiment_id"]
    for i, start in enumerate((1000, 5000)):
        started = datetime.fromtimestamp(start, timezone.utc)
        run = db.lease(eid, "worker", started_at=started)["run_id"]
        steps = [0, 1, 2] if uneven and i else [0, 2]
        points = [dict(metric(j, loss=2 * i + j), wall_time=start + j) for j in steps]
        db.ingest_batch("run", run, points)
        db.complete(run, "completed")

    def curves(mode):
        return db.metrics(experiment_id=eid, x_axis="wall_time", aggregate=mode)["series"]["loss"]

    assert [curve["x"] for curve in curves("none")] == [[0, 2], steps]
    for mode, spread in [("mean_std", 2**0.5), ("median_iqr", 0.5)]:
        (curve,) = curves(mode)
        assert curve["n_seeds"] == 2 and curve["x"] == steps
        assert curve["y"] == pytest.approx([x + 1 for x in steps])
        assert curve["y_low"] == pytest.approx([x + 1 - spread for x in steps])
        assert curve["y_high"] == pytest.approx([x + 1 + spread for x in steps])


def test_dev_wall_time_uses_run_start_before_first_metric(db):
    run = db.start_dev_run()["dev_run_id"]
    start = datetime.fromisoformat(db.dev_run(run)["started_at"].replace("Z", "+00:00")).timestamp()
    db.ingest_batch("dev", run, [dict(metric(1, x=2), wall_time=start + 5)])
    assert db.metrics(dev_run_id=run, x_axis="wall_time")["series"]["x"][0]["x"] == [5]


def test_dev_activity_migration_and_stale_events(tmp_path):
    path = tmp_path / "legacy.db"
    db = Database(path)
    lost, live = [db.start_dev_run(project="p")["dev_run_id"] for _ in range(2)]
    with db.transaction(write=True) as conn:
        conn.execute("ALTER TABLE dev_runs DROP COLUMN last_activity_at")
        conn.execute("UPDATE dev_runs SET started_at='2000-01-01T00:00:00Z'")
    db.close()
    broker = Mock()
    db = Database(path, broker, dev_stale_seconds=10)
    db.ingest_batch("dev", live, [metric(1, x=1)])
    broker.reset_mock()
    assert [r["id"] for r in db.active()["dev_runs"]] == [live]
    failed = db.dev_run(lost)
    assert failed["status"] == "failed" and failed["finished_at"]
    assert failed["stderr_tail"] == "Marked lost: no telemetry received before stale timeout"
    assert db.list_dev_runs(status="failed") == [
        {k: v for k, v in failed.items() if k not in ("metric_keys", "eval_stats")}
    ]
    scope = dict(project="p", dev_run_id=lost)
    assert [c.args for c in broker.publish.call_args_list] == [
        ("run_status", dict(scope, status="failed")),
        ("dev_updated", scope),
    ]


def test_dev_stale_timeout_uses_last_telemetry(tmp_path, monkeypatch):
    from wald.server import db as storage

    db = Database(tmp_path / "stale.db", dev_stale_seconds=10)
    clock = storage._time
    elapsed = 0
    monkeypatch.setattr(storage, "_time", lambda seconds=0: clock(elapsed + seconds))
    run = db.start_dev_run()["dev_run_id"]
    elapsed = 8
    db.ingest_batch("dev", run, [metric(1, x=1)])
    elapsed = 15
    assert db.dev_run(run)["status"] == "running"
    elapsed = 20
    assert db.list_dev_runs(status="failed", include_expired=True)[0]["id"] == run
    assert not db.active()["dev_runs"]


def test_gzip_trailer_at_chunk_boundary(monkeypatch):
    # Uncompressed DEFLATE block, with only the eight-byte trailer in the next chunk.
    data = b" " * (8192 - 15)
    monkeypatch.setattr(api_ingest, "MAX_DECOMPRESSED_BYTES", len(data))
    assert api_ingest._gunzip(gzip.compress(data, compresslevel=0)) == data


def test_ingest_size_limits(clients, db, monkeypatch):
    ingest, _ = clients
    run = db.start_dev_run()["dev_run_id"]
    path = API + "/ingest/batch"
    headers = {"Content-Encoding": "gzip"}
    body = json.dumps(dict(run_kind="dev", run_id=run, events=[])).encode()
    monkeypatch.setattr(api_ingest, "MAX_DECOMPRESSED_BYTES", len(body))
    assert ingest.post(path, headers=headers, content=gzip.compress(body)).status_code == 200
    members = gzip.compress(body[:30]) + gzip.compress(body[30:])
    assert ingest.post(path, headers=headers, content=members).status_code == 200
    assert (
        ingest.post(path, headers=headers, content=members + gzip.compress(b" ")).status_code == 413
    )
    bomb = gzip.compress(body + b" " * 100_000)
    response = ingest.post(path, headers=headers, content=bomb)
    assert (
        response.status_code == 413
        and response.json()["detail"] == "Decompressed payload too large"
    )
    assert ingest.post(path, headers=headers, content=gzip.compress(body)[:-1]).status_code == 400
    monkeypatch.setattr(api_ingest, "MAX_COMPRESSED_BYTES", len(bomb) - 1)
    response = ingest.post(path, headers=headers, content=bomb)
    assert response.status_code == 413 and response.json()["detail"] == "Payload too large"


def test_invalid_project_names(clients):
    ingest, ui = clients
    assert ingest.post(API + "/ingest/dev/start", json={"project": "bad/path"}).status_code == 422
    raw = SPEC.replace("physics", "bad/path")
    assert ui.post(API + "/experiments", json={"raw_yaml": raw}).status_code == 422
    assert ui.get(API + "/projects").json()["projects"] == []


def test_dashboard_warning_and_trusted_hosts(db, tmp_path, caplog, monkeypatch):
    monkeypatch.delenv("WALD_ALLOWED_HOSTS", raising=False)
    broker = SSEBroker()
    for app in [
        create_ui_app(db, broker, tmp_path),
        create_combined_app(db, broker, "key", tmp_path),
    ]:
        with TestClient(app) as ui:
            assert ui.get("/", headers={"Host": "evil.example"}).status_code == 400
            for host in ["localhost:8000", "127.0.0.1", "[::1]:8000", "host.ts.net"]:
                assert ui.get(API + "/health", headers={"Host": host}).status_code == 200
    assert str(tmp_path / "index.html") in caplog.text
    monkeypatch.setenv("WALD_ALLOWED_HOSTS", "first.example, second.example")
    with TestClient(create_ui_app(db, broker)) as ui:
        assert ui.get(API + "/health", headers={"Host": "second.example"}).status_code == 200
        assert ui.get(API + "/health").status_code == 400
    with TestClient(create_ui_app(db, broker, allowed_hosts=["*"])) as ui:
        assert ui.get(API + "/health", headers={"Host": "other.example"}).status_code == 200


def test_csv_escapes_formulas_but_preserves_numbers(clients, db):
    _, ui = clients
    spec = (
        SPEC
        + """sweep:
  method: grid
  factors: {lr: ['=1+1', '+1', '-1', '@x', "\\tdata", "\\rdata", -2]}
"""
    )
    eid = db.create_experiment(spec)["experiment_id"]
    run = db.lease(eid, "host")["run_id"]
    db.ingest_batch("run", run, [metric(1, **{"=x": -3})])
    db.complete(run, "completed")
    response = ui.get(f"{API}/experiments/{eid}/results.csv")
    rows = list(csv.DictReader(io.StringIO(response.text, newline="")))
    assert [row["lr"] for row in rows] == ["'=1+1", "'+1", "'-1", "'@x", "'\tdata", "'\rdata", "-2"]
    assert float(rows[0]["'=x_mean"]) == -3


def test_startup_extends_running_leases_across_restart(tmp_path):
    db_path = tmp_path / "restart.sqlite3"
    db1 = Database(db_path)
    eid = db1.create_experiment(SPEC)["experiment_id"]
    lease = db1.lease(eid, "owner", lease_seconds=1)
    assert lease["leased"] is True
    # Force the lease to appear already expired during an outage while server was down.
    with db1.transaction(write=True) as conn:
        conn.execute(
            "UPDATE runs SET lease_expires_at='2000-01-01T00:00:00Z' WHERE id=?",
            (lease["run_id"],),
        )
    db1.close()

    # Reopening on startup grants one lease window before idle workers can steal it.
    db2 = Database(db_path)
    try:
        other = db2.lease(eid, "stealer", run_index=lease["run_index"])
        assert other["leased"] is False
        assert other["run_status"] == "running"
        assert db2.heartbeat(lease["run_id"], "owner")["ok"] is True
    finally:
        db2.close()


def test_quiet_dev_run_revives_when_telemetry_resumes(tmp_path):
    db = Database(tmp_path / "dev_revive.sqlite3", dev_stale_seconds=0.05)
    try:
        dev_id = db.start_dev_run(project="p", name="quiet")["dev_run_id"]
        with db.transaction(write=True) as conn:
            conn.execute(
                "UPDATE dev_runs SET last_activity_at='2000-01-01T00:00:00Z' WHERE id=?",
                (dev_id,),
            )
        assert db.dev_run(dev_id)["status"] == "failed"
        assert db.active()["dev_runs"] == []

        # New non-terminal telemetry revives the run back to running.
        db.ingest_batch(
            "dev",
            dev_id,
            [{"type": "metrics", "step": 1, "wall_time": 10.0, "values": {"x": 2.0}}],
        )
        revived = db.dev_run(dev_id)
        assert revived["status"] == "running"
        assert revived["finished_at"] is None
        assert revived["stderr_tail"] is None
        assert [r["id"] for r in db.active()["dev_runs"]] == [dev_id]
    finally:
        db.close()


def test_single_port_exempts_bearer_ingest_from_trusted_host(tmp_path):
    db = Database(tmp_path / "single.sqlite3")
    broker = SSEBroker()
    key = "test-secret"
    app = create_combined_app(db, broker, key)
    try:
        with TestClient(app) as client:
            # Unauthenticated UI route still blocks foreign Host headers (DNS rebinding guard)
            assert client.get(f"{API}/health", headers={"Host": "100.64.1.2:8000"}).status_code == 400
            # Bearer-gated ingest routes accept remote worker Host headers in single-port mode
            res = client.get(
                f"{API}/ingest/health",
                headers={"Host": "100.64.1.2:8000", "Authorization": f"Bearer {key}"},
            )
            assert res.status_code == 200 and res.json()["ok"] is True
            # Missing bearer token is still rejected with 401
            unauth = client.get(f"{API}/ingest/health", headers={"Host": "100.64.1.2:8000"})
            assert unauth.status_code == 401
    finally:
        db.close()


def test_experiment_hypothesis_lifecycle_and_sse(clients, db):
    ingest, ui = clients
    broker = Mock()
    db.broker = broker

    raw = SPEC + 'hypothesis: "Higher lr reduces training loss"\n'
    created = post(ui, "/experiments", raw_yaml=raw)
    eid = created["experiment_id"]
    assert created["hypothesis"] == "Higher lr reduces training loss"

    # Returned by both project summary list and experiment detail
    project = ui.get(f"{API}/projects/physics").json()
    assert project["experiments"][0]["hypothesis"] == "Higher lr reduces training loss"
    assert project["experiments"][0]["hypothesis_status"] is None

    detail = ui.get(f"{API}/experiments/{eid}").json()
    assert detail["hypothesis"] == "Higher lr reduces training loss"
    assert detail["hypothesis_status"] is None

    broker.reset_mock()

    # Partial PATCH of hypothesis_status preserves hypothesis text
    for verdict in ("validated", "inconclusive", "false"):
        res = ui.patch(f"{API}/experiments/{eid}", json={"hypothesis_status": verdict})
        assert res.status_code == 200
        body = res.json()
        assert body["hypothesis"] == "Higher lr reduces training loss"
        assert body["hypothesis_status"] == verdict

    assert [c.args for c in broker.publish.call_args_list] == [
        ("experiment_updated", {"experiment_id": eid, "project": "physics"}),
    ] * 3

    # Clearing verdict to null preserves hypothesis text
    cleared = ui.patch(f"{API}/experiments/{eid}", json={"hypothesis_status": None})
    assert cleared.status_code == 200
    assert cleared.json()["hypothesis"] == "Higher lr reduces training loss"
    assert cleared.json()["hypothesis_status"] is None

    # Updating hypothesis text preserves existing verdict
    ui.patch(f"{API}/experiments/{eid}", json={"hypothesis_status": "validated"})
    renamed = ui.patch(f"{API}/experiments/{eid}", json={"hypothesis": "  Refined statement  "})
    assert renamed.status_code == 200
    assert renamed.json()["hypothesis"] == "Refined statement"
    assert renamed.json()["hypothesis_status"] == "validated"

    # Whitespace-only clears hypothesis to null while preserving verdict
    blanked = ui.patch(f"{API}/experiments/{eid}", json={"hypothesis": "   "})
    assert blanked.status_code == 200
    assert blanked.json()["hypothesis"] is None
    assert blanked.json()["hypothesis_status"] == "validated"

    # Empty PATCH is a no-op with no SSE event
    broker.reset_mock()
    noop = ui.patch(f"{API}/experiments/{eid}", json={})
    assert noop.status_code == 200
    assert broker.publish.call_count == 0

    # Validation and boundary errors
    assert ui.patch(f"{API}/experiments/{eid}", json={"hypothesis_status": "maybe"}).status_code == 422
    assert ui.patch(f"{API}/experiments/exp_missing", json={"hypothesis_status": "false"}).status_code == 404
    assert ingest.patch(f"{API}/experiments/{eid}", json={"hypothesis_status": "false"}).status_code == 404


def test_experiment_hypothesis_column_migration(tmp_path):
    path = tmp_path / "legacy_exp.db"
    db = Database(path)
    eid = db.create_experiment(SPEC)["experiment_id"]
    with db.transaction(write=True) as conn:
        conn.execute("ALTER TABLE experiments DROP COLUMN hypothesis_status")
        conn.execute("ALTER TABLE experiments DROP COLUMN hypothesis")
    db.close()

    reopened = Database(path)
    try:
        info = reopened.experiment(eid)
        assert info["hypothesis"] is None
        assert info["hypothesis_status"] is None
        updated = reopened.update_experiment(
            eid, hypothesis="Migrated statement", hypothesis_status="inconclusive"
        )
        assert updated["hypothesis"] == "Migrated statement"
        assert updated["hypothesis_status"] == "inconclusive"
    finally:
        reopened.close()


def test_cluster_registry_crud_validation_and_security(clients, db):
    ingest, ui = clients
    created = post(ui, "/clusters", name="cluster-a", poll_interval_seconds=180)
    assert created["name"] == "cluster-a"
    assert created["health_url"] is None
    assert created["poll_interval_seconds"] == 180
    assert created["status"] == "never_seen"
    assert created["last_checked_at"] is not None

    # Case-insensitive duplicate rejected with 409
    assert ui.post(f"{API}/clusters", json={"name": "CLUSTER-A"}).status_code == 409

    # Validation at trust boundaries
    for bad in (
        {"name": "   "},
        {"name": "bad/name"},
        {"name": "ok", "health_url": "ftp://example.com"},
        {"name": "ok", "health_url": "file:///etc/passwd"},
        {"name": "ok", "health_url": "https://bad url"},
        {"name": "ok", "poll_interval_seconds": 5},
        {"name": "ok", "poll_interval_seconds": 999999},
    ):
        assert ui.post(f"{API}/clusters", json=bad).status_code == 422

    # PATCH updates health_url and poll_interval_seconds
    patched = ui.patch(
        f"{API}/clusters/cluster-a",
        json={"health_url": "https://example.invalid/health", "poll_interval_seconds": 300},
    )
    assert patched.status_code == 200
    assert patched.json()["health_url"] == "https://example.invalid/health"
    assert patched.json()["poll_interval_seconds"] == 300

    # Clearing health_url clears unreachable status & last_error
    db.record_cluster_probe(
        "cluster-a",
        status="unreachable",
        last_checked_at="2026-12-28T00:00:00Z",
        last_error="timeout",
    )
    cleared = ui.patch(f"{API}/clusters/cluster-a", json={"health_url": None})
    assert cleared.status_code == 200
    assert cleared.json()["status"] == "never_seen"
    assert cleared.json()["last_error"] is None

    # List and delete
    assert [c["name"] for c in ui.get(f"{API}/clusters").json()["clusters"]] == ["cluster-a"]
    assert ui.delete(f"{API}/clusters/cluster-a").json() == {"deleted": 1}
    assert ui.delete(f"{API}/clusters/cluster-a").status_code == 404

    # Ingest listener must not expose UI cluster or active/experiments routes
    for method, route in (
        ("GET", "/clusters"),
        ("POST", "/clusters"),
        ("POST", "/clusters/ping"),
        ("GET", "/active/experiments"),
    ):
        assert ingest.request(method, API + route).status_code == 404


def test_active_experiments_cluster_attribution_eta_and_recent_finished(clients, db):
    from datetime import timedelta

    ingest, ui = clients
    post(ui, "/clusters", name="cluster-a")
    post(ui, "/clusters", name="cluster-b")

    now = datetime.now(timezone.utc)

    def iso_ago(seconds: float) -> str:
        return (now - timedelta(seconds=seconds)).isoformat(timespec="microseconds").replace("+00:00", "Z")

    # Experiment A: total_steps in kwargs (3 trials: 1 done, 1 running, 1 pending) on cluster-a
    spec_a = """project: demo
experiment: ppo-steps
entrypoint: pkg.train:main
kwargs: {lr: 0.001, total_steps: 100}
metric: {name: eval/return, goal: maximize}
seeds: [0, 1, 2]
"""
    eid_a = post(ui, "/experiments", raw_yaml=spec_a)["experiment_id"]
    a0 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_a,
        worker_id="h200-1-10",
        provenance={"cluster": "cluster-a", "host": "h200-1", "gpu_model": "H200", "slurm_job_id": "4201"},
    )["run_id"]
    post(ingest, "/agent/complete", run_id=a0, status="completed", objective_value=12.5)
    with db.transaction(write=True) as conn:
        conn.execute(
            "UPDATE runs SET started_at=?, finished_at=? WHERE id=?",
            (iso_ago(360), iso_ago(300), a0),
        )  # 60s duration, finished 5m ago

    a1 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_a,
        worker_id="h200-1-11",
        provenance={"cluster": "CLUSTER-A", "host": "h200-1", "gpu_model": "H200", "slurm_job_id": "4202"},
    )["run_id"]
    # Step 0 has a 50s XLA/JIT compile spike; steps 10->20->30 run at 1.0 step/s.
    post(
        ingest,
        "/ingest/batch",
        run_kind="run",
        run_id=a1,
        events=[
            {"type": "metrics", "step": 0, "wall_time": 1000.0, "values": {"train/loss": 2.0}},
            {"type": "metrics", "step": 10, "wall_time": 1050.0, "values": {"train/loss": 1.5}},
            {"type": "metrics", "step": 20, "wall_time": 1060.0, "values": {"train/loss": 1.1}},
            {"type": "metrics", "step": 30, "wall_time": 1070.0, "values": {"train/loss": 0.9, "eval/return": 9.2}},
        ],
    )

    # Experiment B: no total_steps (2 runs: 1 done 100s, 1 running 40s -> trial_avg ETA ~60s) on cluster-b
    eid_b = post(ui, "/experiments", raw_yaml=SPEC)["experiment_id"]
    b0 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_b,
        worker_id="cluster-b-w0",
        started_at=now.timestamp() - 700,
        provenance={"cluster": "cluster-b", "host": "gpu01"},
    )["run_id"]
    post(
        ingest,
        "/ingest/batch",
        run_kind="run",
        run_id=b0,
        events=[dict(type="status", status="completed", wall_time=now.timestamp() - 600)],
    )
    post(ingest, "/agent/complete", run_id=b0, status="completed", objective_value=1.2)
    b1 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_b,
        worker_id="cluster-b-w1",
        started_at=iso_ago(40),
        provenance={"cluster": "cluster-b", "host": "gpu02"},
    )["run_id"]

    # Experiment C: recently finished experiment on unregistered cluster "cluster-c"
    eid_c = post(ui, "/experiments", raw_yaml=SPEC.replace("[4, 8]", "[4]"))["experiment_id"]
    c0 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_c,
        worker_id="gh200-1",
        provenance={"cluster": "cluster-c", "host": "nid001"},
    )["run_id"]
    post(ingest, "/agent/complete", run_id=c0, status="completed", objective_value=0.5)
    with db.transaction(write=True) as conn:
        conn.execute(
            "UPDATE runs SET started_at=?, finished_at=? WHERE id=?",
            (iso_ago(660), iso_ago(600), c0),
        )

    data = ui.get(f"{API}/active/experiments?recent_hours=24").json()
    assert data["summary"]["running_experiments"] == 2
    assert data["summary"]["recently_finished_experiments"] == 1
    assert data["summary"]["running_runs"] == 2
    assert data["summary"]["recently_finished_runs"] == 3
    assert data["summary"]["registered_clusters"] == 2
    assert data["summary"]["active_clusters"] == 2

    by_exp = {e["id"]: e for e in data["experiments"]}
    exp_a = by_exp[eid_a]
    assert not exp_a["recently_finished"]
    runs_a = {r["id"]: r for r in exp_a["runs"]}
    assert runs_a[a1]["cluster"] == "cluster-a"  # case-insensitive match to registered cluster
    assert runs_a[a1]["current_step"] == 30
    assert runs_a[a1]["total_steps"] == 100
    assert runs_a[a1]["progress_fraction"] == pytest.approx(0.3, abs=0.01)
    assert runs_a[a1]["eta_source"] == "steps"
    assert runs_a[a1]["eta_seconds"] == pytest.approx(70.0, abs=0.5)
    assert runs_a[a0]["recently_finished"] is True
    assert runs_a[a0]["duration_seconds"] == pytest.approx(60.0, abs=0.5)
    # 70s remaining on a1 + 60s historical median for pending trial 2 = 130s
    assert exp_a["eta_seconds"] == pytest.approx(130.0, abs=1.0)
    assert exp_a["eta_source"] == "mixed"

    exp_b = by_exp[eid_b]
    runs_b = {r["id"]: r for r in exp_b["runs"]}
    assert runs_b[b0]["duration_seconds"] == pytest.approx(100.0)
    assert runs_b[b1]["eta_source"] == "trial_avg"
    assert runs_b[b1]["eta_seconds"] == pytest.approx(60.0, abs=3.0)
    assert exp_b["eta_source"] == "trial_avg"
    assert exp_b["eta_seconds"] == pytest.approx(60.0, abs=3.0)

    exp_c = by_exp[eid_c]
    assert exp_c["recently_finished"] is True
    assert exp_c["eta_seconds"] is None
    assert exp_c["runs"][0]["recently_finished"] is True

    by_cluster = {c["name"]: c for c in data["clusters"]}
    assert by_cluster["cluster-a"]["registered"] is True
    assert by_cluster["cluster-a"]["status"] == "active"
    assert by_cluster["cluster-a"]["experiments"][0]["experiment_id"] == eid_a
    assert by_cluster["cluster-c"]["registered"] is False
    assert by_cluster["cluster-c"]["status"] == "idle"
    assert by_cluster["cluster-c"]["experiments"][0]["recently_finished"] is True

    # Narrow recent_hours window hides Experiment C (finished 10m ago)
    narrow = ui.get(f"{API}/active/experiments?recent_hours=0.05").json()
    assert eid_c not in {e["id"] for e in narrow["experiments"]}
    assert {e["id"] for e in narrow["experiments"]} == {eid_a, eid_b}

    # Cluster query filter isolates cluster-b
    only_cluster_b = ui.get(f"{API}/active/experiments?cluster=cluster-b").json()
    assert [e["id"] for e in only_cluster_b["experiments"]] == [eid_b]

    # /api/v1/active returns runs + dev_runs
    legacy = ui.get(f"{API}/active").json()
    assert set(legacy.keys()) == {"runs", "dev_runs"}
    assert len(legacy["runs"]) == 2


def test_active_experiments_ignores_mismatched_kwarg_total_steps(db):
    spec = """project: physics
experiment: mismatch
entrypoint: pkg.train:main
kwargs: {epochs: 5}
seeds: [0]
"""
    eid = db.create_experiment(spec)["experiment_id"]
    rid = db.lease(eid, "worker")["run_id"]
    db.ingest_batch(
        "run",
        rid,
        [
            {"type": "metrics", "step": 10, "wall_time": 100.0, "values": {"loss": 1.0}},
            {"type": "metrics", "step": 50, "wall_time": 140.0, "values": {"loss": 0.5}},
        ],
    )
    run = db.active_experiments()["experiments"][0]["runs"][0]
    assert run["current_step"] == 50
    assert run["total_steps"] is None
    assert run["eta_seconds"] is None


def test_cluster_monitor_https_ping_polling_and_sse(tmp_path):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from wald.server.clusters import ClusterMonitor, probe_health_url

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/ok":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            elif self.path == "/redirect-file":
                self.send_response(302)
                self.send_header("Location", "file:///etc/passwd")
                self.end_headers()
            else:
                self.send_response(503)
                self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    broker = SSEBroker()
    db = Database(tmp_path / "mon.sqlite3", broker)
    monitor = ClusterMonitor(db, broker, http_timeout=2.0, tick_seconds=0.05)
    try:
        # Direct non-http scheme and non-http redirect must both be rejected
        direct_ok, _, direct_err = probe_health_url("file:///etc/passwd", timeout=2.0)
        assert not direct_ok and direct_err and "scheme" in direct_err.lower()
        ok, _, err = probe_health_url(f"http://127.0.0.1:{port}/redirect-file", timeout=2.0)
        assert not ok and err

        with TestClient(create_ui_app(db, broker, monitor=monitor)) as ui:
            c_ok = post(ui, "/clusters", name="ok-cluster", health_url=f"http://127.0.0.1:{port}/ok")
            assert c_ok["status"] == "idle"
            assert c_ok["latency_ms"] is not None
            assert c_ok["last_error"] is None

            c_bad = post(
                ui, "/clusters", name="bad-cluster", health_url=f"http://127.0.0.1:{port}/fail"
            )
            assert c_bad["status"] == "unreachable"
            assert c_bad["last_error"] == "HTTP 503"

            published = []
            orig_publish = broker.publish
            broker.publish = lambda ev, data: (published.append((ev, data)), orig_publish(ev, data))

            res = post(ui, "/clusters/ping")
            assert sorted(res["checked"]) == ["bad-cluster", "ok-cluster"]
            assert any(ev == "clusters_updated" for ev, _ in published)

        # Background polling thread runs and stops cleanly
        with db.transaction(write=True) as conn:
            conn.execute("UPDATE clusters SET last_checked_at=NULL WHERE name='ok-cluster'")
        monitor.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if db.get_cluster("ok-cluster")["last_checked_at"] is not None:
                break
            time.sleep(0.03)
        assert db.get_cluster("ok-cluster")["last_checked_at"] is not None
    finally:
        monitor.stop()
        db.close()
        server.shutdown()
        server.server_close()


def test_results_ci_significance_tail_mean_delta_curves_and_eval_samples(clients, db):
    ingest, ui = clients

    # 1. OAT experiment: baseline auto-selected as reference, Holm default, tail_mean + Delta(t)
    oat_spec = """project: stats-test
experiment: oat-ci
entrypoint: pkg.train:main
metric: { name: eval/return, goal: maximize }
kwargs: { lr: 0.001 }
seeds: [0, 1, 2, 3]
sweep:
  method: oat
  factors:
    lr: [0.003, 0.0001]
"""
    eid = post(ui, "/experiments", raw_yaml=oat_spec)["experiment_id"]
    exp = ui.get(f"{API}/experiments/{eid}").json()
    method_by_lr = {m["resolved_kwargs"]["lr"]: m["id"] for m in exp["methods"]}
    base_id = method_by_lr[0.001]
    good_id = method_by_lr[0.003]
    bad_id = method_by_lr[0.0001]

    while True:
        lease = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w")
        if not lease["leased"]:
            break
        lr = lease["kwargs"]["lr"]
        seed = lease["seed"]
        rid = lease["run_id"]
        offset = 0.0 if lr == 0.001 else (5.0 if lr == 0.003 else -4.0)
        # Noisy final step vs clean tail mean (steps 0..9)
        events = []
        for s in range(10):
            base_val = 10.0 + seed * 3.0 + offset + (0.05 if s < 9 else 0.0)
            events.append(metric(s, **{"eval/return": base_val}))
        # Also log per-episode eval rollouts (10 episodes per seed)
        ep_scores = [10.0 + seed * 3.0 + offset + (j - 4.5) * 0.1 for j in range(10)]
        events.append(
            {
                "type": "eval_samples",
                "key": "eval/return",
                "step": 9,
                "wall_time": 100.0,
                "n": 10,
                "mean": sum(ep_scores) / 10,
                "std": 0.302765,
                "is_binary": False,
                "k": None,
                "paired_items": True,
                "scores": ep_scores,
            }
        )
        post(ingest, "/ingest/batch", run_kind="run", run_id=rid, events=events)
        post(ingest, "/agent/complete", run_id=rid, status="completed", objective_value=events[-2]["values"]["eval/return"])

    res = ui.get(f"{API}/experiments/{eid}/results").json()
    assert res["reference_method_id"] == base_id
    assert res["has_eval_samples"] is True
    assert res["params"]["correction"] == "holm"
    by_method = {r["method_id"]: r for r in res["rows"]}
    assert by_method[good_id]["comparisons"]["eval/return"]["verdict"] == "better"
    assert by_method[bad_id]["comparisons"]["eval/return"]["verdict"] == "worse"
    assert by_method[good_id]["metrics"]["eval/return"]["iqm"] is not None
    assert by_method[good_id]["metrics"]["eval/return"]["eval"]["seed_variance_share"] > 0.9
    assert res["headline"]["better"] == 1 and res["headline"]["worse"] == 1

    # Tail 10% reduction and CSV export
    res_tail = ui.get(f"{API}/experiments/{eid}/results?reduction=tail_mean&correction=bh").json()
    assert res_tail["params"]["reduction"] == "tail_mean"
    assert res_tail["params"]["correction"] == "bh"
    csv_resp = ui.get(f"{API}/experiments/{eid}/results.csv")
    assert csv_resp.status_code == 200
    assert "eval/return_ci_low" in csv_resp.text and "eval/return_q_value" in csv_resp.text

    # Curve mean_ci, iqm_ci, and Delta(t) vs baseline
    ci_curves = ui.get(f"{API}/experiments/{eid}/metrics?aggregate=mean_ci&ci_level=0.95").json()
    assert len(ci_curves["series"]["eval/return"]) == 3
    assert all(len(s["n_at_x"]) == len(s["x"]) for s in ci_curves["series"]["eval/return"])
    iqm_curves = ui.get(f"{API}/experiments/{eid}/metrics?aggregate=iqm_ci").json()
    assert len(iqm_curves["series"]["eval/return"]) == 3
    delta_curves = ui.get(
        f"{API}/experiments/{eid}/metrics?aggregate=mean_ci&reference_method_id={base_id}"
    ).json()
    assert delta_curves["reference_method_id"] == base_id
    assert len(delta_curves["series"]["eval/return"]) == 2
    by_delta_method = {s["method_id"]: s for s in delta_curves["series"]["eval/return"]}
    assert by_delta_method[good_id]["paired"] is True
    assert by_delta_method[good_id]["y"][-1] == pytest.approx(5.0)
    assert by_delta_method[bad_id]["y"][-1] == pytest.approx(-4.0)

    # 2. Random sweep (no is_baseline) defaults to reference_method_id=None until explicitly chosen
    rand_spec = """project: stats-test
experiment: rand-no-ref
entrypoint: pkg.train:main
metric: { name: eval/return, goal: maximize }
seeds: [0, 1]
sweep:
  method: random
  n_samples: 2
  space:
    lr: { dist: log, low: 1e-4, high: 1e-2 }
"""
    rid = post(ui, "/experiments", raw_yaml=rand_spec)["experiment_id"]
    rand_res = ui.get(f"{API}/experiments/{rid}/results").json()
    assert rand_res["reference_method_id"] is None
    first_method = rand_res["rows"][0]["method_id"]
    rand_with_ref = ui.get(f"{API}/experiments/{rid}/results?reference={first_method}").json()
    assert rand_with_ref["reference_method_id"] == first_method

    # 3. Dev run eval_samples returns Wilson CI and cleans up on delete
    dev_id = post(ingest, "/ingest/dev/start", project="stats-test", name="eval-dev")["dev_run_id"]
    post(
        ingest,
        "/ingest/batch",
        run_kind="dev",
        run_id=dev_id,
        events=[
            {
                "type": "eval_samples",
                "key": "eval/gsm8k",
                "step": 0,
                "wall_time": 100.0,
                "n": 100,
                "mean": 0.75,
                "std": 0.435194,
                "is_binary": True,
                "k": 75,
                "paired_items": False,
            }
        ],
    )
    dev_detail = ui.get(f"{API}/dev/{dev_id}").json()
    assert dev_detail["eval_stats"]["eval/gsm8k"]["method"] == "wilson"
    assert dev_detail["eval_stats"]["eval/gsm8k"]["n_items"] == 100
    assert ui.delete(f"{API}/dev/{dev_id}").json() == {"deleted": 1}
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) FROM eval_samples WHERE run_id=?", (dev_id,)).fetchone()[0] == 0


def _legacy_database(tmp_path, *, with_eval_samples=True):
    import sqlite3

    from wald.server.chunks import encode_scores

    path = tmp_path / "v1_legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE experiments (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, name TEXT NOT NULL,
            status TEXT NOT NULL, sweep_method TEXT, entrypoint TEXT, metric_name TEXT, metric_goal TEXT,
            raw_yaml TEXT, base_kwargs_json TEXT, varying_keys_json TEXT, seeds_json TEXT,
            sweep_spec_json TEXT, provenance_json TEXT, created_at TEXT, updated_at TEXT,
            seed_kwarg TEXT, hypothesis TEXT, hypothesis_status TEXT
        );
        CREATE TABLE arms (
            id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, arm_index INTEGER, label TEXT,
            varying_kwargs_json TEXT, resolved_kwargs_json TEXT, is_baseline INTEGER, oat_factor TEXT
        );
        CREATE TABLE trials (
            id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, arm_id TEXT NOT NULL,
            trial_index INTEGER, seed INTEGER, status TEXT, summary_json TEXT DEFAULT '{}',
            objective_value REAL, latest_attempt_id TEXT
        );
        CREATE TABLE attempts (
            id TEXT PRIMARY KEY, trial_id TEXT NOT NULL, experiment_id TEXT NOT NULL,
            attempt_number INTEGER, status TEXT, worker_id TEXT, lease_expires_at TEXT,
            exit_code INTEGER, stderr_tail TEXT, provenance_json TEXT, summary_json TEXT DEFAULT '{}',
            started_at TEXT, finished_at TEXT, updated_at TEXT
        );
        CREATE TABLE sweep_observations (
            id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, arm_id TEXT NOT NULL,
            params_json TEXT, objective REAL, status TEXT, rng_seed INTEGER,
            created_at TEXT, attempt_id TEXT UNIQUE
        );
        CREATE TABLE dev_runs (
            id TEXT PRIMARY KEY, project_id TEXT, name TEXT, status TEXT,
            command_json TEXT, config_json TEXT, summary_json TEXT DEFAULT '{}',
            provenance_json TEXT, exit_code INTEGER, stderr_tail TEXT, pinned INTEGER DEFAULT 0,
            created_at TEXT, started_at TEXT, finished_at TEXT, expires_at TEXT,
            last_activity_at TEXT, stale_lost INTEGER DEFAULT 0
        );
        CREATE TABLE clusters (
            name TEXT PRIMARY KEY, health_url TEXT, poll_interval_seconds INTEGER NOT NULL DEFAULT 120,
            status TEXT NOT NULL DEFAULT 'never_seen', last_checked_at TEXT, last_seen_at TEXT,
            last_error TEXT, latency_ms REAL, created_at TEXT NOT NULL
        );
        CREATE TABLE metric_chunks (
            id INTEGER PRIMARY KEY, run_kind TEXT NOT NULL CHECK(run_kind IN ('attempt','dev')),
            run_id TEXT NOT NULL, metric_key TEXT NOT NULL, chunk_seq INTEGER NOT NULL, count INTEGER,
            min_step REAL, max_step REAL, min_wall REAL, max_wall REAL, payload_zstd BLOB NOT NULL,
            UNIQUE(run_kind,run_id,metric_key,chunk_seq)
        );
        CREATE TABLE ingest_streams (
            run_kind TEXT NOT NULL, run_id TEXT NOT NULL, stream_id TEXT NOT NULL, ack_offset INTEGER NOT NULL,
            PRIMARY KEY (run_kind, run_id, stream_id)
        );
        CREATE TABLE eval_samples (
            id INTEGER PRIMARY KEY, run_kind TEXT NOT NULL CHECK(run_kind IN ('attempt','dev')),
            run_id TEXT NOT NULL, metric_key TEXT NOT NULL, step REAL NOT NULL, wall_time REAL NOT NULL,
            n INTEGER NOT NULL, mean REAL NOT NULL, std REAL, is_binary INTEGER NOT NULL DEFAULT 0,
            k INTEGER, paired_items INTEGER NOT NULL DEFAULT 0, scores_zstd BLOB, item_ids_zstd BLOB,
            UNIQUE(run_kind, run_id, metric_key, step)
        );
        CREATE TRIGGER delete_dev_chunks AFTER DELETE ON dev_runs BEGIN
            DELETE FROM metric_chunks WHERE run_kind='dev' AND run_id=OLD.id;
            DELETE FROM ingest_streams WHERE run_kind='dev' AND run_id=OLD.id;
        END;
        """
    )
    now = "2026-12-28T12:00:00Z"
    conn.execute("INSERT INTO projects VALUES ('prj_1', 'legacy', ?)", (now,))
    conn.execute(
        """INSERT INTO experiments VALUES
           ('exp_1','prj_1','old-exp','running','single','pkg:fn','loss','minimize',
            'project: legacy', '{"lr":0.01}', '[]', '[0,1]',
            '{"method":"single","factors":{},"space":{},"n_samples":1,"rng_seed":0}',
            '{}', ?, ?, 'seed', 'old hyp', 'validated')""",
        (now, now),
    )
    conn.execute(
        "INSERT INTO arms VALUES ('arm_1','exp_1',0,'baseline','{}','{\"lr\":0.01}',1,NULL)"
    )
    conn.execute(
        """INSERT INTO trials VALUES
           ('tr_0','exp_1','arm_1',0,0,'completed','{"loss":1.5}',1.5,'att_0b'),
           ('tr_1','exp_1','arm_1',1,1,'pending','{}',NULL,NULL)"""
    )
    conn.execute(
        """INSERT INTO attempts VALUES
           ('att_0a','tr_0','exp_1',1,'preempted','w1',?,143,NULL,'{}','{}',?,?,?),
           ('att_0b','tr_0','exp_1',2,'completed','w2',?,0,NULL,'{"git_sha":"abc123"}','{"loss":1.5}',?,?,?)""",
        (now, now, now, now, now, now, now, now),
    )
    conn.execute(
        "INSERT INTO sweep_observations VALUES ('obs_1','exp_1','arm_1','{}',1.5,'completed',0,?,'att_0b')",
        (now,),
    )
    conn.execute(
        "INSERT INTO metric_chunks (run_kind,run_id,metric_key,chunk_seq,count,min_step,max_step,min_wall,max_wall,payload_zstd) VALUES ('attempt','att_0b','loss',0,1,0,0,1000,1000,?)",
        (encode_chunk([(0.0, 1000.0, 1.5)]),),
    )
    if with_eval_samples:
        conn.execute(
            "INSERT INTO eval_samples (run_kind,run_id,metric_key,step,wall_time,n,mean,std,is_binary,k,paired_items,scores_zstd,item_ids_zstd) VALUES ('attempt','att_0b','loss',0,1000,2,1.5,0.5,0,NULL,0,?,NULL)",
            (encode_scores([1.0, 2.0]),),
        )
    else:
        # Early v0.1 releases predate eval samples.
        conn.execute("DROP TABLE eval_samples")
    conn.execute("INSERT INTO dev_runs (id, status) VALUES ('dev_1', 'completed')")
    conn.execute(
        """INSERT INTO metric_chunks (run_kind,run_id,metric_key,chunk_seq,payload_zstd)
           VALUES ('dev','dev_1','loss',0,?)""",
        (encode_chunk([(0.0, 1000.0, 2.0)]),),
    )
    conn.execute("INSERT INTO ingest_streams VALUES ('attempt','att_0b','s1',42)")
    conn.commit()
    conn.close()
    return path


def _interrupt_legacy_upgrade(path, *, reopened):
    """Reproduce the persisted state of the old auto-committing migration."""
    import sqlite3

    from wald.server.db import _SCHEMA, _stage_v2_tables

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _stage_v2_tables(conn, {"arms"})
    conn.execute("DROP TABLE metric_chunks")
    conn.commit()
    if reopened:
        # Old startup skipped migration once methods existed and created empty metric_chunks.
        conn.executescript(_SCHEMA)
    conn.close()


@pytest.mark.parametrize(
    "with_eval_samples, state",
    [(False, "legacy"), (True, "legacy"), (True, "interrupted"), (False, "reopened")],
)
def test_v1_to_v2_database_migration(tmp_path, with_eval_samples, state):
    path = _legacy_database(tmp_path, with_eval_samples=with_eval_samples)
    if state != "legacy":
        _interrupt_legacy_upgrade(path, reopened=state == "reopened")

    migrated = Database(path)
    try:
        exp = migrated.experiment("exp_1")
        assert len(exp["methods"]) == 1
        assert exp["methods"][0]["id"] == "arm_1"
        assert exp["methods"][0]["pinned_seeds"] == [0, 1]
        assert exp["progress"] == {"pending": 1, "running": 0, "completed": 1, "failed": 0}
        assert exp["best_metric"] == pytest.approx(1.5)
        assert exp["metric_keys"] == ["loss"]

        res = migrated.results("exp_1")
        assert res["has_eval_samples"] is with_eval_samples
        assert res["rows"][0]["metrics"]["loss"]["mean"] == pytest.approx(1.5)
        assert len(res["rows"][0]["runs"]) == 2
        assert len(res["rows"][0]["runs"][0]["retries"]) == 1

        assert migrated.dev_run("dev_1")["metric_keys"] == ["loss"]
        migrated.delete_dev_run("dev_1")
        with migrated.transaction() as conn:
            assert [r[0] for r in conn.execute("SELECT run_id FROM metric_chunks")] == ["att_0b"]
            stream = conn.execute("SELECT run_kind,ack_offset FROM ingest_streams").fetchone()
            assert tuple(stream) == ("run", 42)

        # Pending seed 1 migrated cleanly and is leaseable!
        lease = migrated.lease("exp_1", "worker-new")
        assert lease["leased"] is True
        assert lease["seed"] == 1 and lease["run_index"] == 1
        migrated.complete(lease["run_id"], "completed", objective_value=1.0)
        assert migrated.experiment("exp_1")["status"] == "completed"
    finally:
        migrated.close()


@pytest.mark.parametrize(
    "change, message",
    [
        (
            "INSERT INTO metric_chunks SELECT * FROM metric_chunks_v2 WHERE run_kind='dev'",
            "metric_chunks and metric_chunks_v2",
        ),
        ("ALTER TABLE sweep_observations RENAME COLUMN run_id TO attempt_id", "Unrecognized partial"),
    ],
)
def test_interrupted_migration_rejects_ambiguous_state(tmp_path, change, message):
    import sqlite3

    path = _legacy_database(tmp_path)
    _interrupt_legacy_upgrade(path, reopened=True)
    conn = sqlite3.connect(path)
    conn.execute(change)
    conn.commit()
    before = list(conn.iterdump())
    with pytest.raises(RuntimeError, match=message):
        Database(path)
    assert list(conn.iterdump()) == before
    conn.close()


def test_v1_migration_rolls_back_on_failure(tmp_path):
    import sqlite3

    path = _legacy_database(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE sweep_observations SET attempt_id='missing'")
    conn.commit()
    before = list(conn.iterdump())
    with pytest.raises(RuntimeError, match="Foreign key violations"):
        Database(path)
    assert list(conn.iterdump()) == before
    conn.close()


def test_baseline_carry_over_option_b_snapshots_and_seed_sync(clients, db):
    ingest, ui = clients
    exp1_yaml = """project: research
experiment: exp1-baseline
entrypoint: pkg.train:main
metric: { name: eval/return, goal: maximize }
kwargs: { lr: 0.001, hidden: 256 }
seeds: [0, 1]
sweep: { method: single }
"""
    e1 = post(ui, "/experiments", raw_yaml=exp1_yaml)
    eid1 = e1["experiment_id"]
    assert e1["queued_run_count"] == 2 and e1["reused_run_count"] == 0

    for val in (10.0, 11.0):
        lease = post(ingest, "/agent/lease", experiment_id=eid1, worker_id="w1")
        post(
            ingest,
            "/ingest/batch",
            run_kind="run",
            run_id=lease["run_id"],
            events=[metric(0, **{"eval/return": val})],
        )
        post(ingest, "/agent/complete", run_id=lease["run_id"], status="completed", objective_value=val)

    exp1_info = ui.get(f"{API}/experiments/{eid1}").json()
    base_method_id = exp1_info["methods"][0]["id"]
    assert exp1_info["status"] == "completed"

    # Exp 2 carries over Exp 1's baseline, adds a new kwarg use_layernorm, and expands seeds to [0, 1, 2]
    exp2_yaml = f"""project: research
experiment: exp2-layernorm
entrypoint: pkg.train:main
metric: {{ name: eval/return, goal: maximize }}
baseline_from: {eid1}
kwargs: {{ lr: 0.001, hidden: 256, use_layernorm: false }}
seeds: [0, 1, 2]
sweep:
  method: oat
  factors:
    use_layernorm: [true]
"""
    e2 = post(ui, "/experiments", raw_yaml=exp2_yaml)
    eid2 = e2["experiment_id"]
    assert e2["method_count"] == 2
    assert e2["reused_run_count"] == 2  # seeds 0,1 on baseline reused!
    assert e2["queued_run_count"] == 4  # seed 2 on baseline + seeds 0,1,2 on new method
    assert e2["varying_keys"] == ["use_layernorm"]

    # Complete the 4 newly queued runs in Exp 2
    while True:
        lease = post(ingest, "/agent/lease", experiment_id=eid2, worker_id="w2")
        if not lease["leased"]:
            break
        is_ln = lease["kwargs"].get("use_layernorm", False)
        val = (15.0 if is_ln else 12.0) + lease["seed"] * 0.5
        post(
            ingest,
            "/ingest/batch",
            run_kind="run",
            run_id=lease["run_id"],
            events=[metric(0, **{"eval/return": val})],
        )
        post(ingest, "/agent/complete", run_id=lease["run_id"], status="completed", objective_value=val)

    # Exp 2 sees all 3 seeds for both methods, missing kwarg drift, and topped_up on carried baseline
    res2 = ui.get(f"{API}/experiments/{eid2}/results").json()
    assert res2["reference_method_id"] == base_method_id
    by_m2 = {r["method_id"]: r for r in res2["rows"]}
    assert by_m2[base_method_id]["metrics"]["eval/return"]["n"] == 3
    assert by_m2[base_method_id]["carried_from_experiment_id"] == eid1
    assert by_m2[base_method_id]["drift"]["config_missing_keys"] == ["use_layernorm"]
    assert by_m2[base_method_id]["drift"]["topped_up"] is True

    # Option B: Exp 1 stays IMMUTABLE at seeds [0, 1] (n=2), and advertises available_new_seeds=[2]
    res1_before = ui.get(f"{API}/experiments/{eid1}/results").json()
    row1_before = res1_before["rows"][0]
    assert row1_before["pinned_seeds"] == [0, 1]
    assert row1_before["metrics"]["eval/return"]["n"] == 2
    assert row1_before["metrics"]["eval/return"]["mean"] == pytest.approx(10.5)
    assert row1_before["available_new_seeds"] == [2]

    # One-click Option B pull syncs seed 2 into Exp 1
    pulled = post(ui, f"/experiments/{eid1}/methods/{base_method_id}/sync-seeds")
    assert pulled["pulled_seeds"] == [2]
    res1_after = ui.get(f"{API}/experiments/{eid1}/results").json()
    row1_after = res1_after["rows"][0]
    assert row1_after["pinned_seeds"] == [0, 1, 2]
    assert row1_after["metrics"]["eval/return"]["n"] == 3
    assert row1_after["available_new_seeds"] == []


def test_archive_run_and_method_runs_exclusion_and_restore(clients, db):
    ingest, ui = clients
    spec = """project: arch-proj
experiment: arch-exp
entrypoint: pkg.train:main
metric: { name: score, goal: maximize }
kwargs: { lr: 0.001 }
seeds: [0, 1, 2]
sweep:
  method: oat
  factors:
    lr: [0.003]
"""
    eid = post(ui, "/experiments", raw_yaml=spec)["experiment_id"]
    # Lease and complete 5 runs; leave 1 pending to test skipping archived pending runs
    completed_runs = []
    for _ in range(5):
        lease = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w")
        # Make seed 2 on baseline a huge corrupted outlier (-999)
        is_base = lease["kwargs"]["lr"] == 0.001
        val = -999.0 if (is_base and lease["seed"] == 2) else (10.0 if is_base else 15.0)
        post(
            ingest,
            "/ingest/batch",
            run_kind="run",
            run_id=lease["run_id"],
            events=[metric(0, score=val)],
        )
        post(ingest, "/agent/complete", run_id=lease["run_id"], status="completed", objective_value=val)
        completed_runs.append((lease["method_id"], lease["seed"], lease["run_id"], is_base))

    outlier_rid = next(rid for _, s, rid, is_b in completed_runs if is_b and s == 2)
    base_mid = next(mid for mid, _, _, is_b in completed_runs if is_b)
    alt_mid = next(mid for mid, _, _, is_b in completed_runs if not is_b)

    # Archive single outlier Run
    patched = ui.patch(f"{API}/runs/{outlier_rid}", json={"archived": True})
    assert patched.status_code == 200 and patched.json()["archived"] is True

    res = ui.get(f"{API}/experiments/{eid}/results").json()
    assert res["archived_run_count"] == 1
    by_m = {r["method_id"]: r for r in res["rows"]}
    assert by_m[base_mid]["metrics"]["score"]["n"] == 2
    assert by_m[base_mid]["metrics"]["score"]["mean"] == pytest.approx(10.0)
    assert len(by_m[base_mid]["runs"]) == 2

    res_inc = ui.get(f"{API}/experiments/{eid}/results?include_archived=true").json()
    assert len(next(r for r in res_inc["rows"] if r["method_id"] == base_mid)["runs"]) == 3

    # Archive all Runs of the alt method (including its pending seed 2!)
    arch = post(
        ui, f"/methods/{alt_mid}/runs/archive", archived=True, experiment_id=eid
    )
    assert arch["updated_count"] == 3
    # Leasing must skip archived pending run!
    assert post(ingest, "/agent/lease", experiment_id=eid, worker_id="w")["leased"] is False
    # Active results fold away the fully-archived method
    res_folded = ui.get(f"{API}/experiments/{eid}/results").json()
    assert res_folded["archived_method_count"] == 1
    assert [r["method_id"] for r in res_folded["rows"]] == [base_mid]

    # Restore alt method's runs -> pending seed 2 becomes leaseable again!
    post(ui, f"/methods/{alt_mid}/runs/archive", archived=False, experiment_id=eid)
    lease_last = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w")
    assert lease_last["leased"] is True and lease_last["method_id"] == alt_mid and lease_last["seed"] == 2


def test_code_diff_dirty_blob_hardware_drift_and_review(clients, db):
    ingest, ui = clients
    dirty_patch = "diff --git a/pkg/train.py b/pkg/train.py\n+x = 1\n"
    exp1_yaml = """project: drift-proj
experiment: e1
entrypoint: pkg.train:main
kwargs: { lr: 1e-3 }
seeds: [0]
"""
    eid1 = post(ui, "/experiments", raw_yaml=exp1_yaml)["experiment_id"]
    l1 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid1,
        worker_id="w1",
        provenance={
            "git_sha": "aaa1111111",
            "git_dirty": True,
            "git_dirty_diff": dirty_patch,
            "gpu_model": "A100",
            "imported_files": ["pkg/train.py", "pkg/eval.py"],
        },
    )
    post(ingest, "/agent/complete", run_id=l1["run_id"], status="completed", objective_value=1.0)

    # Dirty diff stored in code_blobs, not raw provenance_json
    e1_detail = ui.get(f"{API}/experiments/{eid1}").json()
    run1_prov = e1_detail["runs"][0]["provenance"]
    assert "git_dirty_diff" not in run1_prov
    blob_sha = run1_prov["git_dirty_diff_sha256"]
    assert ui.get(f"{API}/blobs/{blob_sha}").json()["content"] == dirty_patch
    base_mid = e1_detail["methods"][0]["id"]

    # Exp 2 carries over baseline with a client-side code_diff touching an imported file + runs on H200
    exp2_yaml = f"""project: drift-proj
experiment: e2
entrypoint: pkg.train:main
baseline_from: {eid1}
kwargs: {{ lr: 1e-3 }}
seeds: [0]
sweep:
  method: oat
  factors: {{ lr: [3e-3] }}
"""
    uploaded_diff = {
        "base_method_id": base_mid,
        "base_sha": "aaa1111111",
        "head_sha": "bbb2222222",
        "changed_files": [
            {"path": "pkg/eval.py", "status": "M", "imported_by_base": True},
            {"path": "README.md", "status": "M", "imported_by_base": False},
        ],
        "diff_text": "diff --git a/pkg/eval.py b/pkg/eval.py\n-return 1\n+return 2\n",
        "truncated": False,
    }
    eid2 = post(ui, "/experiments", raw_yaml=exp2_yaml, code_diffs=[uploaded_diff])["experiment_id"]
    l2 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid2,
        worker_id="w2",
        provenance={"git_sha": "bbb2222222", "git_dirty": False, "gpu_model": "H200"},
    )
    post(ingest, "/agent/complete", run_id=l2["run_id"], status="completed", objective_value=2.0)

    e2_detail = ui.get(f"{API}/experiments/{eid2}").json()
    assert e2_detail["hardware_drift"] is True
    assert e2_detail["gpu_models"] == ["A100", "H200"]
    base_m = next(m for m in e2_detail["methods"] if m["id"] == base_mid)
    assert base_m["drift"]["has_warning"] is True
    assert base_m["drift"]["reviewed"] is False
    assert base_m["drift"]["touched_imported_files"] == ["pkg/eval.py"]
    diff_id = base_m["drift"]["diff_ids"][0]
    diff_data = ui.get(f"{API}/diffs/{diff_id}").json()
    assert "+return 2" in diff_data["diff_text"]

    # Mark compatible via review endpoint
    rev = post(ui, f"/experiments/{eid2}/methods/{base_mid}/drift/review", reviewed=True)
    assert rev["reviewed"] is True
    e2_after = ui.get(f"{API}/experiments/{eid2}").json()
    base_after = next(m for m in e2_after["methods"] if m["id"] == base_mid)
    assert base_after["drift"]["reviewed"] is True


def test_attach_method_via_api_and_project_suggestions(clients, db):
    ingest, ui = clients
    e1 = post(
        ui,
        "/experiments",
        raw_yaml="""project: sug
experiment: exp-a
entrypoint: pkg.train:main
kwargs: { lr: 1e-3, hidden: 256 }
seeds: [0, 1]
""",
    )["experiment_id"]
    e2 = post(
        ui,
        "/experiments",
        raw_yaml="""project: sug
experiment: exp-b
entrypoint: pkg.train:main
kwargs: { lr: 3e-3, hidden: 256 }
seeds: [0, 1]
""",
    )["experiment_id"]
    e3 = post(
        ui,
        "/experiments",
        raw_yaml="""project: sug
experiment: exp-other
entrypoint: other.mod:fn
kwargs: { alpha: 5 }
seeds: [0]
""",
    )["experiment_id"]
    m1 = ui.get(f"{API}/experiments/{e1}").json()["methods"][0]["id"]
    m3 = ui.get(f"{API}/experiments/{e3}").json()["methods"][0]["id"]

    # Suggestions for exp-b rank exp-a's method above unrelated entrypoint exp-other
    methods = ui.get(f"{API}/projects/sug/methods?experiment_id={e2}").json()["methods"]
    unattached = [m for m in methods if not m["attached"]]
    assert unattached[0]["id"] == m1
    assert unattached[0]["suggestion_score"] > next(m for m in unattached if m["id"] == m3)["suggestion_score"]

    # Attach m1 to exp-b as baseline
    att = post(ui, f"/experiments/{e2}/methods", method_id=m1, is_baseline=True)
    assert att["reused_run_count"] == 2
    e2_info = ui.get(f"{API}/experiments/{e2}").json()
    assert len(e2_info["methods"]) == 2
    assert e2_info["varying_keys"] == ["lr"]
    assert next(m for m in e2_info["methods"] if m["id"] == m1)["is_baseline"] is True
