"""Read-only access to the UI listener. Pandas is optional."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urlencode

from wald.client.transport import http_json
from wald.types import DEFAULT_MAX_CHART_POINTS

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"


def _csv(keys: Iterable[str] | None) -> str | None:
    if keys is None or isinstance(keys, str):
        return keys
    return ",".join(keys)


class Client:
    def __init__(self, server_url: str | None = None, timeout: float = 30.0):
        self.server_url = (server_url or os.getenv("WALD_SERVER_URL") or DEFAULT_SERVER_URL).rstrip(
            "/"
        )
        self.timeout = timeout

    def _get(self, path: str, **params: Any) -> dict:
        url = f"{self.server_url}/api/v1/{path}"
        query = urlencode({k: v for k, v in params.items() if v is not None})
        if query:
            url += f"?{query}"
        return http_json("GET", url, timeout=self.timeout)

    def projects(self) -> list[dict]:
        return self._get("projects")["projects"]

    def project(self, name: str) -> dict:
        return self._get(f"projects/{quote(name, safe='')}")

    def experiment(self, experiment_id: str) -> ExperimentClient:
        return ExperimentClient(self, experiment_id)

    def dev_runs(self, project: str | None = None) -> list[dict]:
        return self._get("dev", project=project)["dev_runs"]


class ExperimentClient:
    def __init__(self, client: Client, experiment_id: str):
        self.experiment_id = experiment_id
        self._client = client
        self._path = f"experiments/{quote(experiment_id, safe='')}"

    def info(self) -> dict:
        return self._client._get(self._path)

    def results(self) -> dict:
        return self._client._get(f"{self._path}/results")

    def metrics(
        self,
        keys: Iterable[str] | None = None,
        group: str = "experiment",
        x_axis: str = "step",
        aggregate: str = "none",
        max_points: int = DEFAULT_MAX_CHART_POINTS,
        ema: float = 0.0,
    ) -> dict:
        return self._client._get(
            f"{self._path}/metrics",
            keys=_csv(keys),
            group=group,
            x_axis=x_axis,
            aggregate=aggregate,
            max_points=max_points,
            ema=ema,
        )

    def to_records(
        self, keys: Iterable[str] | None = None, include_system: bool = False
    ) -> list[dict]:
        return self._client._get(
            f"{self._path}/export", keys=_csv(keys), include_system=str(include_system).lower()
        )["rows"]

    def to_dataframe(self, keys: Iterable[str] | None = None, include_system: bool = False):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Install pandas for .to_dataframe() or use .to_records().") from exc
        return pd.DataFrame(self.to_records(keys, include_system))
