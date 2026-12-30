"""Authenticated write-only listener."""

import hmac
import zlib
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat, ValidationError
from starlette.concurrency import run_in_threadpool

from wald.types import DEFAULT_DEV_TTL_DAYS, DEFAULT_LEASE_SECONDS, MAX_EVAL_SAMPLES, RunKind

from .db import Database

MAX_COMPRESSED_BYTES = 16 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024


class CodeDiffPayload(BaseModel):
    base_method_id: str | None = None
    target_method_id: str | None = None
    base_sha: str | None = None
    head_sha: str | None = None
    changed_files: list[dict[str, Any]] = Field(default_factory=list)
    diff_text: str | None = None
    truncated: bool = False


class ExperimentRequest(BaseModel):
    raw_yaml: str
    provenance: dict = Field(default_factory=dict)
    code_diffs: list[CodeDiffPayload] = Field(default_factory=list)


class AddSeedsRequest(BaseModel):
    target_id: str
    seeds: list[int] = Field(min_length=1)
    method_selector: str | None = None
    code_diff: CodeDiffPayload | None = None


class DevStart(BaseModel):
    project: str | None = None
    name: str | None = None
    command: list[str] | None = None
    config: dict | None = None
    ttl_days: FiniteFloat = Field(default=DEFAULT_DEV_TTL_DAYS, ge=0)
    provenance: dict = Field(default_factory=dict)


class LeaseRequest(BaseModel):
    experiment_id: str
    worker_id: str = Field(min_length=1)
    run_index: int | None = Field(default=None, ge=0)
    lease_seconds: int = Field(default=DEFAULT_LEASE_SECONDS, gt=0)
    started_at: AwareDatetime | None = None
    provenance: dict = Field(default_factory=dict)


class Heartbeat(BaseModel):
    run_id: str
    worker_id: str = Field(min_length=1)
    lease_seconds: int = Field(default=DEFAULT_LEASE_SECONDS, gt=0)


class Completion(BaseModel):
    run_id: str
    status: Literal["completed", "failed", "oom", "preempted"]
    exit_code: int | None = None
    stderr_tail: str | None = None
    objective_value: FiniteFloat | None = None


class Event(BaseModel):
    wal_offset: int | None = Field(default=None, ge=0)


class Metrics(Event):
    type: Literal["metrics"]
    step: FiniteFloat
    wall_time: FiniteFloat
    values: dict[str, FiniteFloat]


class Summary(Event):
    type: Literal["summary"]
    values: dict[str, Any]


class Status(Event):
    type: Literal["status"]
    status: Literal["running", "completed", "failed", "oom", "preempted"]
    exit_code: int | None = None
    stderr_tail: str | None = None
    wall_time: FiniteFloat | None = None


class Provenance(Event):
    type: Literal["provenance"]
    data: dict


class EvalSamples(Event):
    type: Literal["eval_samples"]
    key: str = Field(min_length=1)
    step: FiniteFloat
    wall_time: FiniteFloat
    n: int = Field(ge=1, le=MAX_EVAL_SAMPLES)
    mean: FiniteFloat
    std: FiniteFloat | None = Field(default=None, ge=0)
    is_binary: bool = False
    k: int | None = Field(default=None, ge=0)
    paired_items: bool = False
    scores: list[FiniteFloat] | None = None
    item_ids: list[str] | None = None


class Batch(BaseModel):
    run_id: str
    run_kind: RunKind
    stream_id: str | None = None
    events: list[
        Annotated[Metrics | Summary | Status | Provenance | EvalSamples, Field(discriminator="type")]
    ]


def _gunzip(body):
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    output = bytearray()
    start = 0
    try:
        while start < len(body):
            end = start + 8192
            if len(body) - end <= 8:
                end = len(body)
            if decoder.eof:
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            remaining = MAX_DECOMPRESSED_BYTES - len(output)
            if remaining <= 0:
                raise HTTPException(413, "Decompressed payload too large")
            output.extend(decoder.decompress(memoryview(body)[start:end], max_length=remaining))
            if decoder.unconsumed_tail:
                raise HTTPException(413, "Decompressed payload too large")
            start = end - len(decoder.unused_data)
    except zlib.error as exc:
        raise HTTPException(400, "Invalid gzip body") from exc
    if not decoder.eof:
        raise HTTPException(400, "Invalid gzip body")
    return output


def _ingest(db, body, encoding):
    if encoding == "gzip":
        body = _gunzip(body)
    elif encoding not in ("", "identity"):
        raise HTTPException(415, "Unsupported content encoding")
    try:
        batch = Batch.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_input=False, include_context=False)) from exc
    return db.ingest_batch(**batch.model_dump())


def ingest_router(db: Database, api_key: str):
    if not api_key or not api_key.strip():
        raise ValueError("A non-empty ingest API key is required")
    expected = f"Bearer {api_key}".encode()

    class AuthenticatedRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()

            async def authenticated(request: Request):
                headers = request.headers.getlist("authorization")
                if len(headers) != 1 or not hmac.compare_digest(headers[0].encode(), expected):
                    raise HTTPException(
                        401, "Invalid bearer token", headers={"WWW-Authenticate": "Bearer"}
                    )
                return await handler(request)

            return authenticated

    router = APIRouter(prefix="/api/v1", route_class=AuthenticatedRoute)

    @router.get("/ingest/health")
    def health():
        return {"ok": True, "role": "ingest"}

    @router.post("/ingest/batch")
    async def batch(request: Request):
        encoding = request.headers.get("content-encoding", "").lower()
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_COMPRESSED_BYTES:
                raise HTTPException(413, "Payload too large")
            body.extend(chunk)
        return await run_in_threadpool(_ingest, db, body, encoding)

    @router.post("/ingest/dev/start")
    def start(body: DevStart):
        return db.start_dev_run(**body.model_dump())

    @router.post("/agent/experiments")
    def create(body: ExperimentRequest):
        return db.create_experiment(**body.model_dump())

    @router.get("/agent/methods/resolve")
    def resolve_method(project: str, experiment: str | None = None, method: str | None = None):
        return db.resolve_method_ref_info(project, experiment=experiment, method=method)

    @router.get("/agent/methods/{method_id}")
    def get_method(method_id: str):
        return db.get_method(method_id)

    @router.post("/agent/seeds")
    def agent_add_seeds(body: AddSeedsRequest):
        return db.add_seeds(
            body.target_id,
            body.seeds,
            method_selector=body.method_selector,
            code_diff=body.code_diff.model_dump() if body.code_diff else None,
        )

    @router.post("/agent/lease")
    def lease(body: LeaseRequest):
        return db.lease(**body.model_dump())

    @router.post("/agent/heartbeat")
    def heartbeat(body: Heartbeat):
        return db.heartbeat(**body.model_dump())

    @router.post("/agent/complete")
    def complete(body: Completion):
        return db.complete(**body.model_dump())

    return router
