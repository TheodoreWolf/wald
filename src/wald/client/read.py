"""Read-only access to the UI listener. Pure Python; pandas is optional."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urlencode

from wald.client.transport import http_json
from wald.types import DEFAULT_CI_LEVEL, DEFAULT_MAX_CHART_POINTS

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"


def _csv(keys: Iterable[str] | None) -> str | None:
    if keys is None or isinstance(keys, str):
        return keys
    return ",".join(keys)


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    if val != 0 and (abs(val) < 1e-3 or abs(val) >= 1e6):
        return f"{val:.3e}"
    return f"{val:.{digits}g}"


def _bool_str(val: bool) -> str:
    return "true" if val else "false"


def format_results_table(
    results: dict[str, Any],
    *,
    fmt: str = "markdown",
    estimator: str = "mean",
    metric_key: str | None = None,
) -> str:
    """Format a /results payload into publication-ready Markdown or LaTeX (pure Python)."""
    if fmt not in ("markdown", "latex"):
        raise ValueError("fmt must be 'markdown' or 'latex'")
    varying: list[str] = results.get("varying_keys", [])
    rows: list[dict[str, Any]] = results.get("rows", [])
    target = metric_key or (results.get("metric") or {}).get("name")
    metric_keys: list[str] = [target] if target else list(results.get("metric_keys", []))
    ref_id = results.get("reference_method_id")
    has_ref = bool(ref_id and target)

    def _cell_est(stat: dict[str, Any] | None) -> str:
        if not stat:
            return "—"
        if estimator == "iqm" and stat.get("iqm") is not None:
            est, lo, hi = stat["iqm"], stat.get("iqm_ci_low"), stat.get("iqm_ci_high")
        elif estimator == "median" and stat.get("median") is not None:
            est, lo, hi = stat["median"], stat.get("q25"), stat.get("q75")
        else:
            est, lo, hi = stat.get("mean"), stat.get("ci_low"), stat.get("ci_high")
            if lo is None and stat.get("eval") and stat["eval"].get("ci_low") is not None:
                lo, hi = stat["eval"]["ci_low"], stat["eval"]["ci_high"]
        if est is None:
            return "—"
        if lo is not None and hi is not None:
            return f"{_fmt_num(est)} [{_fmt_num(lo)}, {_fmt_num(hi)}]"
        return _fmt_num(est)

    def _is_bold(row: dict[str, Any], key: str) -> bool:
        if key != target:
            return False
        cmp = (row.get("comparisons") or {}).get(key)
        return bool(cmp and cmp.get("verdict") == "better")

    def _esc_latex(s: str) -> str:
        return (
            s.replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("#", "\\#")
            .replace("Δ", "$\\Delta$")
            .replace("—", "--")
        )

    headers = ["Method", *varying, *metric_keys]
    if has_ref:
        headers.extend(["Δ vs Ref [CI]", "q", "Verdict"])

    body_rows: list[list[str]] = []
    for row in rows:
        label = row["label"]
        if row["method_id"] == ref_id:
            label = f"{label} (ref)"
        cells = [
            label if fmt == "markdown" else _esc_latex(label),
            *(
                str(row["varying_kwargs"].get(k, "—"))
                if fmt == "markdown"
                else _esc_latex(str(row["varying_kwargs"].get(k, "—")))
                for k in varying
            ),
        ]
        for k in metric_keys:
            raw_text = _cell_est((row.get("metrics") or {}).get(k))
            text = raw_text if fmt == "markdown" else _esc_latex(raw_text)
            if _is_bold(row, k):
                text = f"**{text}**" if fmt == "markdown" else f"\\textbf{{{text}}}"
            cells.append(text)
        if has_ref and target:
            if row["method_id"] == ref_id:
                dash = "—" if fmt == "markdown" else "--"
                cells.extend([dash, dash, "ref"])
            else:
                cmp = (row.get("comparisons") or {}).get(target) or {}
                d, lo, hi = cmp.get("delta"), cmp.get("ci_low"), cmp.get("ci_high")
                if d is not None:
                    sign = "+" if d > 0 else ""
                    d_str = f"{sign}{_fmt_num(d)}"
                    if lo is not None and hi is not None:
                        d_str += f" [{_fmt_num(lo)}, {_fmt_num(hi)}]"
                else:
                    d_str = "—"
                q_val = cmp.get("q_value")
                q_str = "<0.001" if (q_val is not None and q_val < 0.001) else _fmt_num(q_val, 3)
                verdict = str(cmp.get("verdict") or "—")
                if fmt == "latex":
                    d_str, q_str, verdict = _esc_latex(d_str), _esc_latex(q_str), _esc_latex(verdict)
                cells.extend([d_str, q_str, verdict])
        body_rows.append(cells)

    if fmt == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for r in body_rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    col_spec = "l" * (1 + len(varying)) + "r" * (len(headers) - 1 - len(varying))
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_esc_latex(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in body_rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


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

    def methods(self, project_name: str, *, entrypoint: str | None = None) -> list[dict]:
        return self._get(
            f"projects/{quote(project_name, safe='')}/methods", entrypoint=entrypoint
        )["methods"]

    def method(self, method_id: str) -> dict:
        return self._get(f"methods/{quote(method_id, safe='')}")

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

    def results(
        self,
        *,
        reference: str | None = None,
        paired: bool = True,
        test: str = "t",
        correction: str = "holm",
        ci_level: float = DEFAULT_CI_LEVEL,
        reduction: str = "last",
        rope: float | None = None,
        scope: str = "auto",
        include_archived: bool = False,
    ) -> dict:
        params: dict[str, Any] = {}
        if reference is not None:
            params["reference"] = reference
        if not paired:
            params["paired"] = "false"
        if test != "t":
            params["test"] = test
        if correction != "holm":
            params["correction"] = correction
        if ci_level != DEFAULT_CI_LEVEL:
            params["ci_level"] = ci_level
        if reduction != "last":
            params["reduction"] = reduction
        if rope is not None:
            params["rope"] = rope
        if scope != "auto":
            params["scope"] = scope
        if include_archived:
            params["include_archived"] = "true"
        return self._client._get(f"{self._path}/results", **params)

    def compare(
        self,
        *,
        reference: str | None = None,
        metric: str | None = None,
        paired: bool = True,
        test: str = "t",
        correction: str = "holm",
        ci_level: float = DEFAULT_CI_LEVEL,
        reduction: str = "last",
        rope: float | None = None,
        scope: str = "auto",
        include_archived: bool = False,
        as_dataframe: bool = False,
    ) -> Any:
        res = self.results(
            reference=reference,
            paired=paired,
            test=test,
            correction=correction,
            ci_level=ci_level,
            reduction=reduction,
            rope=rope,
            scope=scope,
            include_archived=include_archived,
        )
        key = metric or (res.get("metric") or {}).get("name")
        if not key and res.get("metric_keys"):
            key = res["metric_keys"][0]
        ref_id = res.get("reference_method_id")
        records: list[dict[str, Any]] = []
        for row in res.get("rows", []):
            m = (row.get("metrics") or {}).get(key, {}) if key else {}
            c = (row.get("comparisons") or {}).get(key, {}) if key else {}
            ev = m.get("eval") or {}
            record: dict[str, Any] = {
                "method_id": row["method_id"],
                "label": row["label"],
                "is_reference": row["method_id"] == ref_id,
                **row.get("varying_kwargs", {}),
                "metric": key,
                "mean": m.get("mean"),
                "std": m.get("std"),
                "se": m.get("se"),
                "ci_low": m.get("ci_low"),
                "ci_high": m.get("ci_high"),
                "iqm": m.get("iqm"),
                "iqm_ci_low": m.get("iqm_ci_low"),
                "iqm_ci_high": m.get("iqm_ci_high"),
                "n": m.get("n"),
                "delta": c.get("delta"),
                "delta_pct": c.get("delta_pct"),
                "delta_ci_low": c.get("ci_low"),
                "delta_ci_high": c.get("ci_high"),
                "p_value": c.get("p_value"),
                "q_value": c.get("q_value"),
                "prob_improvement": c.get("prob_improvement"),
                "mde": c.get("mde"),
                "seeds_for_80pct_power": c.get("seeds_for_80pct_power"),
                "verdict": "reference" if row["method_id"] == ref_id else c.get("verdict"),
                "scope_used": c.get("scope_used"),
                "interim": c.get("interim"),
                "seed_variance_share": ev.get("seed_variance_share"),
                "eval_variance_share": ev.get("eval_variance_share"),
            }
            records.append(record)
        if as_dataframe:
            try:
                import pandas as pd
            except ImportError as exc:
                raise ImportError(
                    "Install pandas for as_dataframe=True or use default records."
                ) from exc
            return pd.DataFrame(records)
        return records

    def to_markdown(
        self,
        *,
        estimator: str = "mean",
        metric: str | None = None,
        **results_kwargs: Any,
    ) -> str:
        res = self.results(**results_kwargs)
        return format_results_table(res, fmt="markdown", estimator=estimator, metric_key=metric)

    def to_latex(
        self,
        *,
        estimator: str = "mean",
        metric: str | None = None,
        **results_kwargs: Any,
    ) -> str:
        res = self.results(**results_kwargs)
        return format_results_table(res, fmt="latex", estimator=estimator, metric_key=metric)

    def metrics(
        self,
        keys: Iterable[str] | None = None,
        group: str = "experiment",
        x_axis: str = "step",
        aggregate: str = "none",
        max_points: int = DEFAULT_MAX_CHART_POINTS,
        ema: float = 0.0,
        *,
        ci_level: float = DEFAULT_CI_LEVEL,
        reference_method_id: str | None = None,
        paired: bool = True,
        include_archived: bool = False,
    ) -> dict:
        params: dict[str, Any] = dict(
            keys=_csv(keys),
            group=group,
            x_axis=x_axis,
            aggregate=aggregate,
            max_points=max_points,
            ema=ema,
        )
        if ci_level != DEFAULT_CI_LEVEL:
            params["ci_level"] = ci_level
        if reference_method_id is not None:
            params["reference_method_id"] = reference_method_id
            if not paired:
                params["paired"] = _bool_str(paired)
        if include_archived:
            params["include_archived"] = "true"
        return self._client._get(f"{self._path}/metrics", **params)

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
