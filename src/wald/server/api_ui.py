"""Dashboard, read and management API."""

import csv
import io
import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, Query
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from wald import __version__
from wald.types import (
    DEFAULT_CI_LEVEL,
    DEFAULT_CLUSTER_POLL_SECONDS,
    DEFAULT_MAX_CHART_POINTS,
    DEFAULT_RECENT_FINISHED_HOURS,
    HypothesisStatus,
)

from .api_ingest import CodeDiffPayload, ExperimentRequest
from .clusters import ClusterMonitor
from .db import Database
from .sse import SSEBroker


class Clear(BaseModel):
    project: str | None = None
    include_pinned: bool = False
    expired_only: bool = False


class Patch(BaseModel):
    pinned: bool | None = None
    name: str | None = None


class ExperimentPatch(BaseModel):
    hypothesis: str | None = None
    hypothesis_status: HypothesisStatus | None = None


class AttachMethodBody(BaseModel):
    method_id: str
    is_baseline: bool = False
    label: str | None = None
    seeds: list[int] | None = None
    carried_from_experiment_id: str | None = None
    code_diff: CodeDiffPayload | None = None


class ExperimentMethodPatch(BaseModel):
    label: str | None = None
    is_baseline: bool | None = None


class SeedsBody(BaseModel):
    seeds: list[int] = Field(min_length=1)
    method_selector: str | None = None
    code_diff: CodeDiffPayload | None = None


class SyncSeedsBody(BaseModel):
    seeds: list[int] | None = None


class RunPatch(BaseModel):
    archived: bool


class ArchiveMethodRunsBody(BaseModel):
    archived: bool = True
    experiment_id: str | None = None
    seeds: list[int] | None = None


class ReviewBody(BaseModel):
    reviewed: bool = True


class ClusterCreate(BaseModel):
    name: str
    health_url: str | None = None
    poll_interval_seconds: int = DEFAULT_CLUSTER_POLL_SECONDS


class ClusterPatch(BaseModel):
    health_url: str | None = None
    poll_interval_seconds: int | None = None


class ClusterPing(BaseModel):
    name: str | None = None
    recent_hours: float = DEFAULT_RECENT_FINISHED_HOURS


class ChartQuery(BaseModel):
    keys: str | None = None
    group: Literal["experiment", "system", "all"] = "experiment"
    x_axis: Literal["step", "wall_time"] = "step"
    max_points: Annotated[int, Query(ge=1)] = DEFAULT_MAX_CHART_POINTS
    ema: Annotated[float, Query(ge=0, lt=1)] = 0


class ExperimentChartQuery(ChartQuery):
    aggregate: Literal["none", "mean_ci", "iqm_ci", "mean_std", "median_iqr"] = "none"
    include_failed: bool = False
    include_archived: bool = False
    ci_level: Annotated[float, Query(ge=0.5, lt=1.0)] = DEFAULT_CI_LEVEL
    reference_method_id: str | None = None
    paired: bool = True


class ResultsQuery(BaseModel):
    reference: str | None = None
    paired: bool = True
    test: Literal["t", "bootstrap", "permutation"] = "t"
    correction: Literal["holm", "bh", "none"] = "holm"
    ci_level: Annotated[float, Query(ge=0.5, lt=1.0)] = DEFAULT_CI_LEVEL
    reduction: Literal["last", "tail_mean"] = "last"
    rope: Annotated[float | None, Query(ge=0.0)] = None
    scope: Literal["auto", "seeds", "eval", "hierarchical"] = "auto"
    include_archived: bool = False


def _csv_safe(value):
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _csv(results):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    varying = results["varying_keys"]
    has_ref = results.get("reference_method_id") is not None
    metric_stats = ("mean", "std", "ci_low", "ci_high", "iqm", "n")
    cmp_stats = (
        ("delta", "delta_ci_low", "delta_ci_high", "p_value", "q_value", "prob_improvement", "verdict")
        if has_ref
        else ()
    )
    headers = ["method_id", "label", *varying]
    for key in results["metric_keys"]:
        headers.extend(f"{key}_{s}" for s in metric_stats)
        headers.extend(f"{key}_{s}" for s in cmp_stats)
    writer.writerow(map(_csv_safe, headers))
    cmp_key_map = {
        "delta": "delta",
        "delta_ci_low": "ci_low",
        "delta_ci_high": "ci_high",
        "p_value": "p_value",
        "q_value": "q_value",
        "prob_improvement": "prob_improvement",
        "verdict": "verdict",
    }
    for row in results["rows"]:
        cells = [
            row["method_id"],
            row["label"],
            *(row["varying_kwargs"].get(k) for k in varying),
        ]
        for key in results["metric_keys"]:
            m = row["metrics"].get(key, {})
            cells.extend(m.get(s) for s in metric_stats)
            if has_ref:
                c = (row.get("comparisons") or {}).get(key, {})
                cells.extend(c.get(cmp_key_map[s]) for s in cmp_stats)
        writer.writerow(map(_csv_safe, cells))
    return Response(
        output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="results.csv"'},
    )


def ui_router(db: Database, broker: SSEBroker, monitor: ClusterMonitor | None = None):
    router = APIRouter(prefix="/api/v1")
    cluster_monitor = monitor or ClusterMonitor(db, broker)

    @router.get("/health")
    def health():
        return dict(ok=True, role="ui", version=__version__)

    @router.get("/projects")
    def projects():
        return db.projects()

    @router.get("/projects/{project_name}")
    def project(project_name: str):
        return db.projects(project_name)

    @router.get("/projects/{project_name}/methods")
    def project_methods(
        project_name: str,
        entrypoint: str | None = None,
        experiment_id: str | None = None,
    ):
        return {
            "methods": db.list_project_methods(
                project_name, entrypoint=entrypoint, experiment_id=experiment_id
            )
        }

    @router.get("/projects/{project_name}/methods/resolve")
    def resolve_method(
        project_name: str, experiment: str | None = None, method: str | None = None
    ):
        return db.resolve_method_ref_info(project_name, experiment=experiment, method=method)

    @router.get("/methods/{method_id}")
    def method_detail(method_id: str):
        return db.get_method(method_id)

    @router.post("/methods/{method_id}/seeds")
    def add_method_seeds(method_id: str, body: SeedsBody):
        return db.add_seeds(
            method_id,
            body.seeds,
            code_diff=body.code_diff.model_dump() if body.code_diff else None,
        )

    @router.post("/methods/{method_id}/runs/archive")
    def archive_method_runs(method_id: str, body: ArchiveMethodRunsBody):
        return db.archive_method_runs(
            method_id,
            archived=body.archived,
            experiment_id=body.experiment_id,
            seeds=body.seeds,
        )

    @router.patch("/runs/{run_id}")
    def patch_run(run_id: str, body: RunPatch):
        return db.archive_run(run_id, archived=body.archived)

    @router.post("/experiments")
    def create(body: ExperimentRequest):
        return db.create_experiment(**body.model_dump())

    @router.get("/experiments/{experiment_id}")
    def experiment(experiment_id: str):
        return db.experiment(experiment_id)

    @router.patch("/experiments/{experiment_id}")
    def patch_experiment(experiment_id: str, body: ExperimentPatch):
        fields = {key: getattr(body, key) for key in body.model_fields_set}
        return db.update_experiment(experiment_id, **fields)

    @router.post("/experiments/{experiment_id}/methods")
    def attach_method(experiment_id: str, body: AttachMethodBody):
        return db.attach_method_to_experiment(
            experiment_id,
            body.method_id,
            is_baseline=body.is_baseline,
            label=body.label,
            seeds=body.seeds,
            carried_from_experiment_id=body.carried_from_experiment_id,
            code_diff=body.code_diff.model_dump() if body.code_diff else None,
        )

    @router.patch("/experiments/{experiment_id}/methods/{method_id}")
    def patch_experiment_method(
        experiment_id: str, method_id: str, body: ExperimentMethodPatch
    ):
        fields = {key: getattr(body, key) for key in body.model_fields_set}
        return db.update_experiment_method(experiment_id, method_id, **fields)

    @router.post("/experiments/{experiment_id}/seeds")
    def add_experiment_seeds(experiment_id: str, body: SeedsBody):
        return db.add_seeds(
            experiment_id,
            body.seeds,
            method_selector=body.method_selector,
            code_diff=body.code_diff.model_dump() if body.code_diff else None,
        )

    @router.post("/experiments/{experiment_id}/methods/{method_id}/sync-seeds")
    def sync_method_seeds(
        experiment_id: str, method_id: str, body: SyncSeedsBody | None = None
    ):
        return db.sync_experiment_method_seeds(
            experiment_id, method_id, seeds=body.seeds if body else None
        )

    @router.post("/experiments/{experiment_id}/methods/{method_id}/drift/review")
    def review_method_drift(
        experiment_id: str, method_id: str, body: ReviewBody | None = None
    ):
        return db.review_method_drift(
            experiment_id, method_id, reviewed=body.reviewed if body else True
        )

    @router.get("/diffs/{diff_id}")
    def get_diff(diff_id: str):
        return db.get_code_diff(diff_id)

    @router.patch("/diffs/{diff_id}")
    def patch_diff(diff_id: str, body: ReviewBody):
        return db.review_code_diff(diff_id, reviewed=body.reviewed)

    @router.get("/blobs/{sha256}")
    def get_blob(sha256: str):
        return db.get_code_blob(sha256)

    @router.get("/experiments/{experiment_id}/metrics")
    def metrics(experiment_id: str, query: Annotated[ExperimentChartQuery, Query()]):
        return db.metrics(experiment_id=experiment_id, **query.model_dump())

    @router.get("/experiments/{experiment_id}/results")
    def results(experiment_id: str, query: Annotated[ResultsQuery, Query()]):
        return db.results(experiment_id, **query.model_dump())

    @router.get("/experiments/{experiment_id}/results.csv")
    def results_csv(experiment_id: str, query: Annotated[ResultsQuery, Query()]):
        return _csv(db.results(experiment_id, **query.model_dump()))

    @router.get("/experiments/{experiment_id}/export")
    def export(experiment_id: str, keys: str | None = None, include_system: bool = False):
        return StreamingResponse(
            db.export(experiment_id, keys, include_system), media_type="application/json"
        )

    @router.get("/dev")
    def dev(project: str | None = None, status: str | None = None, include_expired: bool = False):
        return {"dev_runs": db.list_dev_runs(project, status, include_expired)}

    @router.post("/dev/clear")
    def clear(body: Clear):
        return {"deleted": db.clear_dev_runs(**body.model_dump())}

    @router.get("/dev/{dev_run_id}")
    def detail(dev_run_id: str):
        return db.dev_run(dev_run_id)

    @router.get("/dev/{dev_run_id}/metrics")
    def dev_metrics(dev_run_id: str, query: Annotated[ChartQuery, Query()]):
        return db.metrics(dev_run_id=dev_run_id, **query.model_dump())

    @router.patch("/dev/{dev_run_id}")
    def patch(dev_run_id: str, body: Patch):
        return db.update_dev_run(dev_run_id, **body.model_dump())

    @router.delete("/dev/{dev_run_id}")
    def delete(dev_run_id: str):
        return db.delete_dev_run(dev_run_id)

    @router.get("/active")
    def active():
        return db.active()

    @router.get("/active/experiments")
    def active_experiments(
        recent_hours: float = DEFAULT_RECENT_FINISHED_HOURS,
        cluster: str | None = None,
    ):
        return db.active_experiments(recent_hours=recent_hours, cluster=cluster)

    @router.get("/clusters")
    def clusters():
        return {"clusters": db.list_clusters()}

    @router.post("/clusters")
    async def register_cluster(body: ClusterCreate):
        created = db.register_cluster(**body.model_dump())
        await run_in_threadpool(cluster_monitor.ping, name=created["name"], force=True)
        return db.get_cluster(created["name"])

    @router.post("/clusters/ping")
    async def ping_clusters(body: ClusterPing | None = None):
        payload = body or ClusterPing()
        result = await run_in_threadpool(cluster_monitor.ping, name=payload.name, force=True)
        overview = db.active_experiments(recent_hours=payload.recent_hours)
        overview["checked"] = result["checked"]
        return overview

    @router.patch("/clusters/{name}")
    def patch_cluster(name: str, body: ClusterPatch):
        fields = {key: getattr(body, key) for key in body.model_fields_set}
        return db.update_cluster(name, **fields)

    @router.delete("/clusters/{name}")
    def delete_cluster(name: str):
        return db.delete_cluster(name)

    @router.get("/sse")
    async def sse(
        experiment_id: str | None = None, dev_run_id: str | None = None, project: str | None = None
    ):
        return StreamingResponse(
            broker.stream(experiment_id=experiment_id, dev_run_id=dev_run_id, project=project),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router


class _Dashboard(StaticFiles):
    async def get_response(self, path, scope):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404)
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            return await super().get_response("index.html", scope)


def mount_dashboard(app: FastAPI, static_dir=None):
    directory = Path(static_dir) if static_dir is not None else Path(__file__).parent / "static"
    if (directory / "index.html").is_file():
        app.mount("/", _Dashboard(directory=directory, html=True))
    else:
        logging.getLogger(__name__).warning(
            "Dashboard unavailable at / because %s is missing. Build and install the frontend.",
            directory / "index.html",
        )
