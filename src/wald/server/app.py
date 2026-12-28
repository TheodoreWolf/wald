"""App factories and single-process Uvicorn entry point."""

import asyncio
import os
import secrets
import signal
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api_ingest import ingest_router
from .api_ui import mount_dashboard, ui_router
from .clusters import ClusterMonitor
from .db import Conflict, Database, NotFound
from .sse import SSEBroker


def _app(db, broker):
    db.broker = broker
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False)
    app.state.db = db
    app.state.broker = broker

    @app.exception_handler(NotFound)
    @app.exception_handler(Conflict)
    @app.exception_handler(ValueError)
    async def error(request: Request, exc: Exception):
        status = 404 if isinstance(exc, NotFound) else 409 if isinstance(exc, Conflict) else 422
        return JSONResponse({"detail": str(exc)}, status_code=status)

    return app


class _UIOnlyTrustedHostMiddleware:
    """Enforce Host checks on unauthenticated UI routes while exempting Bearer-gated ingest/agent routes."""

    def __init__(self, app, *, allowed_hosts):
        self.app = app
        self._trusted = TrustedHostMiddleware(app, allowed_hosts=allowed_hosts, www_redirect=False)

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            if path.startswith(("/api/v1/ingest/", "/api/v1/agent/")):
                await self.app(scope, receive, send)
                return
        await self._trusted(scope, receive, send)


def _mount_ui(app, db, broker, static_dir, allowed_hosts, monitor=None):
    if allowed_hosts is None:
        allowed_hosts = os.environ.get("WALD_ALLOWED_HOSTS") or [
            "localhost",
            "127.0.0.1",
            "[::1]",
            "*.ts.net",
            "testserver",
        ]
    if isinstance(allowed_hosts, str):
        allowed_hosts = [host.strip() for host in allowed_hosts.split(",") if host.strip()]
    cluster_monitor = monitor or ClusterMonitor(db, broker)
    app.state.monitor = cluster_monitor
    app.add_middleware(_UIOnlyTrustedHostMiddleware, allowed_hosts=allowed_hosts)
    app.include_router(ui_router(db, broker, cluster_monitor))
    mount_dashboard(app, static_dir)
    return app


def create_ui_app(db, broker, static_dir=None, *, allowed_hosts=None, monitor=None):
    return _mount_ui(_app(db, broker), db, broker, static_dir, allowed_hosts, monitor)


def create_ingest_app(db, broker, api_key):
    app = _app(db, broker)
    app.include_router(ingest_router(db, api_key))
    return app


def create_combined_app(db, broker, api_key, static_dir=None, *, allowed_hosts=None, monitor=None):
    app = create_ingest_app(db, broker, api_key)
    return _mount_ui(app, db, broker, static_dir, allowed_hosts, monitor)


class _Listener(uvicorn.Server):
    def capture_signals(self):
        # _serve installs one handler for the whole process.
        return nullcontext()


async def _serve(ui, ingest):
    servers = [ui] if ingest is None else [ui, ingest]

    def stop(signum, frame):
        for server in servers:
            server.handle_exit(signum, frame)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
    try:
        tasks = [asyncio.create_task(s.serve()) for s in servers]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for server in servers:
            server.should_exit = True
        await asyncio.gather(*tasks)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_server(
    *,
    db_path: str | Path,
    api_key: str | None = None,
    ui_host: str = "127.0.0.1",
    ui_port: int = 8000,
    ingest_host: str = "127.0.0.1",
    ingest_port: int = 8001,
    single_port: bool = False,
    allowed_hosts: list[str] | str | None = None,
    max_preempted_attempts: int = 5,
) -> None:
    if api_key is None:
        api_key = os.environ.get("WALD_API_KEY")
    if not api_key:
        api_key = secrets.token_urlsafe(32)
        print(f"Generated WALD_API_KEY={api_key}", file=sys.stderr, flush=True)
    broker = SSEBroker()
    db = Database(db_path, broker, max_preempted_attempts=max_preempted_attempts)
    monitor = ClusterMonitor(db, broker)
    try:
        ingest = None
        if single_port:
            app = create_combined_app(
                db, broker, api_key, allowed_hosts=allowed_hosts, monitor=monitor
            )
        else:
            app = create_ui_app(db, broker, allowed_hosts=allowed_hosts, monitor=monitor)
            ingest = _Listener(
                uvicorn.Config(
                    create_ingest_app(db, broker, api_key),
                    host=ingest_host,
                    port=ingest_port,
                    timeout_graceful_shutdown=5,
                )
            )
        ui = _Listener(uvicorn.Config(app, host=ui_host, port=ui_port, timeout_graceful_shutdown=5))
        monitor.start()
        asyncio.run(_serve(ui, ingest))
    finally:
        monitor.stop()
        db.close()
