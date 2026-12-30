"""HTTPS and DB-telemetry cluster monitor with background polling."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from wald.types import ClusterStatus

from .db import Database, NotFound, _iso, _max_iso, _parse_ts
from .sse import SSEBroker

ProbeFn = Callable[[str, float], tuple[bool, float | None, str | None]]

_LOG = logging.getLogger(__name__)


class _SafeHttpRedirectHandler(HTTPRedirectHandler):
    """Disallow redirects away from http/https schemes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urljoin(req.full_url, newurl)
        parts = urlsplit(resolved)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise URLError(f"Blocked redirect to unsupported URL scheme '{parts.scheme}'")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_OPENER = build_opener(_SafeHttpRedirectHandler())


def probe_health_url(url: str, timeout: float = 5.0) -> tuple[bool, float | None, str | None]:
    """Perform a read-only HTTP(S) GET health check and return (ok, latency_ms, error)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False, None, "Unsupported URL scheme"
    request = Request(url, headers={"User-Agent": "wald-monitor/0.1"})
    start = time.monotonic()
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            code = getattr(response, "status", None) or response.getcode()
            latency = round((time.monotonic() - start) * 1000.0, 1)
            if 200 <= int(code) < 300:
                return True, latency, None
            return False, latency, f"HTTP {code}"
    except HTTPError as exc:
        latency = round((time.monotonic() - start) * 1000.0, 1)
        return False, latency, f"HTTP {exc.code}"
    except (URLError, OSError, TimeoutError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return False, None, str(reason)


class ClusterMonitor:
    """Checks registered clusters via DB telemetry and optional HTTPS health URLs."""

    def __init__(
        self,
        db: Database,
        broker: SSEBroker | None = None,
        *,
        probe_fn: ProbeFn = probe_health_url,
        http_timeout: float = 5.0,
        tick_seconds: float = 5.0,
    ):
        self.db = db
        self.broker = broker
        self.probe_fn = probe_fn
        self.http_timeout = http_timeout
        self.tick_seconds = tick_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="wald-cluster-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def ping(self, *, name: str | None = None, force: bool = True) -> dict:
        """Check registered clusters (or a single named cluster) now."""
        self.db._refresh()
        now_dt = datetime.now(timezone.utc)
        now_ts = now_dt.timestamp()
        now_iso = _iso(now_dt)

        if name is not None:
            targets = [self.db.get_cluster(name)]
        else:
            all_clusters = self.db.list_clusters()
            if force:
                targets = all_clusters
            else:
                targets = []
                for c in all_clusters:
                    last_ts = _parse_ts(c["last_checked_at"])
                    if last_ts is None or (now_ts - last_ts) >= c["poll_interval_seconds"]:
                        targets.append(c)

        if not targets:
            return {"checked_at": now_iso, "checked": []}

        telemetry = self.db.cluster_telemetry_snapshot()
        http_targets = [c for c in targets if c["health_url"]]
        http_results: dict[str, tuple[bool, float | None, str | None]] = {}
        if http_targets:
            with ThreadPoolExecutor(max_workers=min(8, len(http_targets))) as pool:
                futures = {
                    c["name"]: pool.submit(self.probe_fn, c["health_url"], self.http_timeout)
                    for c in http_targets
                }
                for cname, future in futures.items():
                    try:
                        http_results[cname] = future.result()
                    except Exception as exc:  # noqa: BLE001
                        http_results[cname] = (False, None, str(exc))

        changed_any = False
        checked_names: list[str] = []
        for cluster in targets:
            cname = cluster["name"]
            info = telemetry.get(cname, {"running": 0, "last_telemetry_at": None})
            running = info["running"]
            last_seen = _max_iso(cluster["last_seen_at"], info["last_telemetry_at"])
            latency_ms = None
            last_error = None
            if cname in http_results:
                ok, latency_ms, err = http_results[cname]
                if not ok:
                    status = ClusterStatus.UNREACHABLE.value
                    last_error = err or "Health check failed"
                else:
                    last_seen = _max_iso(last_seen, now_iso)
                    status = (
                        ClusterStatus.ACTIVE.value if running > 0 else ClusterStatus.IDLE.value
                    )
            else:
                if running > 0:
                    status = ClusterStatus.ACTIVE.value
                elif last_seen is not None:
                    status = ClusterStatus.IDLE.value
                else:
                    status = ClusterStatus.NEVER_SEEN.value

            changed = self.db.record_cluster_probe(
                cname,
                status=status,
                last_checked_at=now_iso,
                last_seen_at=last_seen,
                last_error=last_error,
                latency_ms=latency_ms,
            )
            changed_any |= changed
            checked_names.append(cname)

        if self.broker and (force or changed_any):
            self.broker.publish("clusters_updated", {"clusters": checked_names})
        return {"checked_at": now_iso, "checked": checked_names}

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.ping(force=False)
            except NotFound:
                pass
            except Exception:  # noqa: BLE001
                _LOG.exception("Cluster monitor poll failed")
            wait = self._next_wait_seconds()
            self._stop.wait(wait)

    def _next_wait_seconds(self) -> float:
        try:
            clusters = self.db.list_clusters()
        except Exception:  # noqa: BLE001
            return self.tick_seconds
        if not clusters:
            return self.tick_seconds
        now_ts = datetime.now(timezone.utc).timestamp()
        soonest = self.tick_seconds
        for c in clusters:
            last_ts = _parse_ts(c["last_checked_at"])
            if last_ts is None:
                return min(1.0, self.tick_seconds)
            due_in = (last_ts + c["poll_interval_seconds"]) - now_ts
            soonest = min(soonest, max(0.5, due_in))
        return min(self.tick_seconds, soonest)
