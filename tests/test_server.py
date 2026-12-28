import asyncio
import csv
import gzip
import io
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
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
    assert exp["arm_count"] == count and exp["trial_count"] == count * 2
    info = ui.get(f"{API}/experiments/{eid}").json()
    assert info["provenance"]["git_dirty"] and info["raw_yaml"] == raw
    assert len(info["arms"]) == count and info["progress"]["pending"] == count * 2
    assert info["arms"][0]["is_baseline"] == (method == "oat")
    lease = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w", trial_index=1)
    assert lease["kwargs"] == dict(info["arms"][0]["resolved_kwargs"], rng=8)
    assert lease["trial_index"] == 1 and lease["metric"] == {"name": "loss", "goal": "minimize"}
    empty = post(ingest, "/agent/lease", experiment_id=eid, worker_id="another", trial_index=1)
    assert empty == dict(
        leased=False,
        experiment_done=False,
        running_count=1,
        pending_count=count * 2 - 1,
        trial_status="running",
    )
    missing = ingest.post(
        f"{API}/agent/lease",
        json={"experiment_id": eid, "worker_id": "another", "trial_index": 999},
    )
    assert missing.status_code == 404
    assert ui.get(API + "/projects").json()["projects"][0]["active_attempts"] == 1
    assert ui.post(API + "/experiments", json={"raw_yaml": "bad"}).status_code == 422


def test_atomic_leasing(db):
    eid = db.create_experiment(SPEC)["experiment_id"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda i: db.lease(eid, str(i)), range(16)))
    assert sorted(r["trial_index"] for r in replies if r["leased"]) == [0, 1]
    assert len(db.active()["attempts"]) == 2


def test_retry_stale_lease_late_wal_and_agent_completion(clients, db):
    ingest, ui = clients
    eid = post(ui, "/experiments", raw_yaml=SPEC)["experiment_id"]
    path = f"{API}/experiments/{eid}"

    def lease():
        return post(ingest, "/agent/lease", worker_id="host", experiment_id=eid)

    def log(attempt, *events):
        return post(ingest, "/ingest/batch", run_kind="attempt", run_id=attempt, events=events)

    old = lease()
    aid = old["attempt_id"]
    bad = ingest.post(API + "/agent/heartbeat", json=dict(attempt_id=aid, worker_id="other"))
    assert bad.status_code == 409
    assert post(ingest, "/agent/heartbeat", attempt_id=aid, worker_id="host")["ok"]
    log(aid, metric(1, loss=-100))
    with db.transaction(write=True) as conn:
        conn.execute("UPDATE attempts SET lease_expires_at='2000-01-01T00:00:00Z'")
    retry = lease()
    assert retry["trial_id"] == old["trial_id"] and retry["attempt_number"] == 2
    assert (
        ingest.post(
            API + "/agent/heartbeat", json=dict(attempt_id=aid, worker_id="host")
        ).status_code
        == 409
    )
    assert (
        ingest.post(
            API + "/agent/complete", json=dict(attempt_id=aid, status="completed")
        ).status_code
        == 409
    )
    log(aid, metric(2, loss=-101), dict(type="status", status="completed"))
    for attempt, value in [(retry, 3), (lease(), 5)]:
        current = attempt["attempt_id"]
        log(
            current,
            metric(1, loss=value),
            dict(type="summary", values={"accuracy": 0.8}),
            dict(type="provenance", data={"host": "node"}),
            dict(type="status", status="completed"),
        )
        result = post(
            ingest, "/agent/complete", attempt_id=current, status="completed", exit_code=0
        )
        assert result["trial_status"] == "completed"
    assert result["experiment_status"] == "completed" and lease()["experiment_done"]
    info = ui.get(path).json()
    assert info["attempts"][0]["status"] == "preempted"
    assert info["attempts"][1]["provenance"] == {"host": "node"}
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
    assert len(results["trials"][0]["attempts"]) == 2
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
    attempt = db.lease(eid, "host")["attempt_id"]
    db.ingest_batch("attempt", attempt, [metric(0, loss=9)])
    result = db.complete(attempt, status, 137, "traceback")
    assert result["trial_status"] == ("pending" if status == "preempted" else "failed")
    assert db.experiment(eid)["attempts"][0]["stderr_tail"] == "traceback"
    assert db.metrics(experiment_id=eid)["series"] == {}
    assert db.results(eid)["rows"][0]["metrics"] == {}
    if status == "preempted":
        assert db.lease(eid, "host")["attempt_number"] == 2
    else:
        other = db.lease(eid, "host")["attempt_id"]
        assert db.complete(other, "completed")["experiment_status"] == "failed"


def test_dev_gzip_isolation_active_and_exports(clients):
    ingest, ui = clients
    exp = post(ui, "/experiments", raw_yaml=SPEC + "sweep: {method: grid, factors: {lr: [1,2]}}")
    eid = exp["experiment_id"]
    path = f"{API}/experiments/{eid}"
    attempt = post(ingest, "/agent/lease", worker_id="host", experiment_id=eid)["attempt_id"]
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
    assert active["attempts"][0]["id"] == attempt and active["dev_runs"][0]["id"] == dev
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
        run_kind="attempt",
        run_id=attempt,
        events=[metric(i, loss=i, **{"prof/step_ms": 2}) for i in range(1000)],
    )
    post(ingest, "/agent/complete", attempt_id=attempt, status="completed")
    assert ui.get(API + "/active").json() == dict(attempts=[], dev_runs=[])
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
    assert all(r["attempt_id"] == attempt and r["lr"] == 1 for r in exported["rows"])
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
        API + "/ingest/batch", json=dict(run_kind="attempt", run_id=run, events=[])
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
    # Per-seed extrema have different steps. Aggregate at the original steps first.
    for i in range(2):
        run = db.lease(eid, "host")["attempt_id"]
        db.ingest_batch(
            "attempt", run, [metric(j, loss=100 if j == 10 + i else 0) for j in range(2000)]
        )
    curve = db.metrics(experiment_id=eid, aggregate="mean_std", max_points=10)["series"]["loss"][0]
    assert max(curve["y"]) == 50
    assert max(curve["y_high"]) == pytest.approx(50 + 50 * 2**0.5)
    assert len(curve["x"]) <= 10
    db.ingest_batch("attempt", run, [metric(2000, loss=1)])
    curve = db.metrics(experiment_id=eid, aggregate="median_iqr", max_points=10)["series"]["loss"][
        0
    ]
    assert curve["x"][-1] == 2000 and curve["y"][-1] == 1


def test_expired_completion_cannot_claim_trial(db, clients):
    ingest, _ = clients
    eid = db.create_experiment(SPEC)["experiment_id"]
    old = db.lease(eid, "lost", lease_seconds=-1)
    new = db.lease(eid, "replacement")
    assert new["trial_id"] == old["trial_id"]
    for action, fields in [
        ("heartbeat", dict(worker_id="lost")),
        ("complete", dict(status="completed", objective_value=99)),
    ]:
        response = ingest.post(
            f"{API}/agent/{action}", json=dict(attempt_id=old["attempt_id"], **fields)
        )
        assert response.status_code == 409
    info = db.experiment(eid)
    assert info["attempts"][0]["status"] == "preempted"
    assert info["trials"][0]["latest_attempt_id"] == new["attempt_id"]
    assert info["progress"]["running"] == 1
    assert info["best_metric"] is None


@pytest.mark.parametrize("refresh", [False, True])
def test_outage_can_renew_and_complete_before_reassignment(db, refresh):
    eid = db.create_experiment(SPEC)["experiment_id"]
    for index in range(2):
        aid = db.lease(eid, "owner", lease_seconds=-1)["attempt_id"]
        db.ingest_batch("attempt", aid, [metric(0, loss=5)])
        if refresh:
            assert not db.active()["attempts"]
            assert db.experiment(eid)["trials"][index]["status"] == "pending"
        if index == 0:
            with pytest.raises(Conflict):
                db.heartbeat(aid, "stranger")
            renewed = db.heartbeat(aid, "owner", lease_seconds=60)
            (attempt,) = db.active()["attempts"]
            assert renewed == dict(ok=True, lease_expires_at=attempt["lease_expires_at"])
            assert attempt["finished_at"] is None
            assert db.experiment(eid)["trials"][index]["summary"] == {"loss": 5}
        result = db.complete(aid, "completed", objective_value=3 if index else None)
        assert result["trial_status"] == "completed"
        with pytest.raises(Conflict):
            db.heartbeat(aid, "owner")
        with pytest.raises(Conflict):
            db.complete(aid, "failed")
    info = db.experiment(eid)
    assert info["status"] == "completed"
    assert [t["objective_value"] for t in info["trials"]] == [5, 3]
    assert info["best_metric"] == 3


def test_terminal_wal_recovers_unclaimed_attempt(db):
    eid = db.create_experiment(SPEC)["experiment_id"]
    aid = db.lease(eid, "owner", lease_seconds=-1)["attempt_id"]
    assert not db.active()["attempts"]
    events = [metric(1, loss=4), dict(type="status", status="completed", wall_time=1002)]
    db.ingest_batch("attempt", aid, events)
    assert db.experiment(eid)["best_metric"] == 4
    db.complete(aid, "completed")
    attempt = db.experiment(eid)["attempts"][0]
    assert datetime.fromisoformat(attempt["finished_at"]).timestamp() == 1002


@pytest.mark.parametrize("timeout", [False, True])
def test_preemption_limit_fails_trial_and_experiment(tmp_path, timeout):
    db = Database(tmp_path / "cap.db", max_preempted_attempts=2)
    eid = db.create_experiment(SPEC.replace("[4, 8]", "[4]"))["experiment_id"]
    first = db.lease(eid, "first")["attempt_id"]
    assert db.complete(first, "preempted")["trial_status"] == "pending"
    second = db.lease(eid, "second", lease_seconds=-1)["attempt_id"]
    if not timeout:
        assert db.complete(second, "preempted")["trial_status"] == "failed"
    assert db.lease(eid, "third")["experiment_done"]
    info = db.experiment(eid)
    assert info["status"] == info["trials"][0]["status"] == "failed"
    assert [a["status"] for a in info["attempts"]] == ["preempted", "preempted"]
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
    run = db.lease(eid, "host")["attempt_id"]
    db.complete(run, "completed", objective_value=13)
    db.close()
    db = Database(filename)
    db.ingest_batch("attempt", run, [metric(1, loss=7)])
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
    run = db.lease(db.create_experiment(SPEC)["experiment_id"], "host")["attempt_id"]
    point = dict(metric(1, x=10), wal_offset=1)
    with pytest.raises(ValueError, match="finite"):
        db.ingest_batch("attempt", run, [dict(point, values={"x": float("nan")})], "worker")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: db.ingest_batch("attempt", run, [point], "worker"), range(4))
        )
    assert sum(r["accepted"] for r in results) == 1
    assert sum(r["skipped"] for r in results) == 3


@pytest.mark.parametrize("uneven", [False, True])
def test_wall_time_aligns_sequential_seeds(db, uneven):
    eid = db.create_experiment(SPEC)["experiment_id"]
    for i, start in enumerate((1000, 5000)):
        run = db.lease(eid, "worker")["attempt_id"]
        with db.transaction(write=True) as conn:
            conn.execute(
                "UPDATE attempts SET started_at=? WHERE id=?",
                (datetime.fromtimestamp(start, UTC).isoformat(), run),
            )
        steps = [0, 1, 2] if uneven and i else [0, 2]
        points = [dict(metric(j, loss=2 * i + j), wall_time=start + j) for j in steps]
        db.ingest_batch("attempt", run, points)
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
    start = datetime.fromisoformat(db.dev_run(run)["started_at"]).timestamp()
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
    run = db.lease(eid, "host")["attempt_id"]
    db.ingest_batch("attempt", run, [metric(1, **{"=x": -3})])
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
            "UPDATE attempts SET lease_expires_at='2000-01-01T00:00:00Z' WHERE id=?",
            (lease["attempt_id"],),
        )
    db1.close()

    # Reopening on startup grants one lease window before idle workers can steal it.
    db2 = Database(db_path)
    try:
        other = db2.lease(eid, "stealer", trial_index=lease["trial_index"])
        assert other["leased"] is False
        assert other["trial_status"] == "running"
        assert db2.heartbeat(lease["attempt_id"], "owner")["ok"] is True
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

    now = datetime.now(UTC)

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
    )["attempt_id"]
    post(ingest, "/agent/complete", attempt_id=a0, status="completed", objective_value=12.5)
    with db.transaction(write=True) as conn:
        conn.execute(
            "UPDATE attempts SET started_at=?, finished_at=? WHERE id=?",
            (iso_ago(360), iso_ago(300), a0),
        )  # 60s duration, finished 5m ago

    a1 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_a,
        worker_id="h200-1-11",
        provenance={"cluster": "CLUSTER-A", "host": "h200-1", "gpu_model": "H200", "slurm_job_id": "4202"},
    )["attempt_id"]
    # Step 0 has a 50s XLA/JIT compile spike; steps 10->20->30 run at 1.0 step/s.
    post(
        ingest,
        "/ingest/batch",
        run_kind="attempt",
        run_id=a1,
        events=[
            {"type": "metrics", "step": 0, "wall_time": 1000.0, "values": {"train/loss": 2.0}},
            {"type": "metrics", "step": 10, "wall_time": 1050.0, "values": {"train/loss": 1.5}},
            {"type": "metrics", "step": 20, "wall_time": 1060.0, "values": {"train/loss": 1.1}},
            {"type": "metrics", "step": 30, "wall_time": 1070.0, "values": {"train/loss": 0.9, "eval/return": 9.2}},
        ],
    )

    # Experiment B: no total_steps (2 trials: 1 done 100s, 1 running 40s -> trial_avg ETA ~60s) on cluster-b
    eid_b = post(ui, "/experiments", raw_yaml=SPEC)["experiment_id"]
    b0 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_b,
        worker_id="cluster-b-w0",
        provenance={"cluster": "cluster-b", "host": "gpu01"},
    )["attempt_id"]
    post(ingest, "/agent/complete", attempt_id=b0, status="completed", objective_value=1.2)
    with db.transaction(write=True) as conn:
        conn.execute(
            "UPDATE attempts SET started_at=?, finished_at=? WHERE id=?",
            (iso_ago(700), iso_ago(600), b0),
        )
    b1 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_b,
        worker_id="cluster-b-w1",
        provenance={"cluster": "cluster-b", "host": "gpu02"},
    )["attempt_id"]
    with db.transaction(write=True) as conn:
        conn.execute("UPDATE attempts SET started_at=? WHERE id=?", (iso_ago(40), b1))

    # Experiment C: recently finished experiment on unregistered cluster "cluster-c"
    eid_c = post(ui, "/experiments", raw_yaml=SPEC.replace("[4, 8]", "[4]"))["experiment_id"]
    c0 = post(
        ingest,
        "/agent/lease",
        experiment_id=eid_c,
        worker_id="gh200-1",
        provenance={"cluster": "cluster-c", "host": "nid001"},
    )["attempt_id"]
    post(ingest, "/agent/complete", attempt_id=c0, status="completed", objective_value=0.5)
    with db.transaction(write=True) as conn:
        conn.execute(
            "UPDATE attempts SET started_at=?, finished_at=? WHERE id=?",
            (iso_ago(660), iso_ago(600), c0),
        )

    data = ui.get(f"{API}/active/experiments?recent_hours=24").json()
    assert data["summary"]["running_experiments"] == 2
    assert data["summary"]["recently_finished_experiments"] == 1
    assert data["summary"]["running_attempts"] == 2
    assert data["summary"]["recently_finished_attempts"] == 3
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

    # Backward compatibility: /api/v1/active retains original exact shape
    legacy = ui.get(f"{API}/active").json()
    assert set(legacy.keys()) == {"attempts", "dev_runs"}
    assert len(legacy["attempts"]) == 2


def test_active_experiments_ignores_mismatched_kwarg_total_steps(db):
    spec = """project: physics
experiment: mismatch
entrypoint: pkg.train:main
kwargs: {epochs: 5}
seeds: [0]
"""
    eid = db.create_experiment(spec)["experiment_id"]
    aid = db.lease(eid, "worker")["attempt_id"]
    db.ingest_batch(
        "attempt",
        aid,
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
    arm_by_lr = {a["resolved_kwargs"]["lr"]: a["id"] for a in exp["arms"]}
    base_id = arm_by_lr[0.001]
    good_id = arm_by_lr[0.003]
    bad_id = arm_by_lr[0.0001]

    while True:
        lease = post(ingest, "/agent/lease", experiment_id=eid, worker_id="w")
        if not lease["leased"]:
            break
        lr = lease["kwargs"]["lr"]
        seed = lease["seed"]
        aid = lease["attempt_id"]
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
        post(ingest, "/ingest/batch", run_kind="attempt", run_id=aid, events=events)
        post(ingest, "/agent/complete", attempt_id=aid, status="completed", objective_value=events[-2]["values"]["eval/return"])

    res = ui.get(f"{API}/experiments/{eid}/results").json()
    assert res["reference_arm_id"] == base_id
    assert res["has_eval_samples"] is True
    assert res["params"]["correction"] == "holm"
    by_arm = {r["arm_id"]: r for r in res["rows"]}
    assert by_arm[good_id]["comparisons"]["eval/return"]["verdict"] == "better"
    assert by_arm[bad_id]["comparisons"]["eval/return"]["verdict"] == "worse"
    assert by_arm[good_id]["metrics"]["eval/return"]["iqm"] is not None
    assert by_arm[good_id]["metrics"]["eval/return"]["eval"]["seed_variance_share"] > 0.9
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
        f"{API}/experiments/{eid}/metrics?aggregate=mean_ci&reference_arm_id={base_id}"
    ).json()
    assert delta_curves["reference_arm_id"] == base_id
    assert len(delta_curves["series"]["eval/return"]) == 2
    by_delta_arm = {s["arm_id"]: s for s in delta_curves["series"]["eval/return"]}
    assert by_delta_arm[good_id]["paired"] is True
    assert by_delta_arm[good_id]["y"][-1] == pytest.approx(5.0)
    assert by_delta_arm[bad_id]["y"][-1] == pytest.approx(-4.0)

    # 2. Random sweep (no is_baseline) defaults to reference_arm_id=None until explicitly chosen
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
    assert rand_res["reference_arm_id"] is None
    first_arm = rand_res["rows"][0]["arm_id"]
    rand_with_ref = ui.get(f"{API}/experiments/{rid}/results?reference={first_arm}").json()
    assert rand_with_ref["reference_arm_id"] == first_arm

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
