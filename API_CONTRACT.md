# Wald Wire & API Contract

Shared contract between `wald.client`, `wald.runner`, `wald.server`, and `frontend/`.

## 1. Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `WALD_SERVER_URL` | Base URL for UI + Read/Manage API (`wald create`, `wald status`, `Client`) | `http://127.0.0.1:8000` |
| `WALD_INGEST_URL` | Base URL for Ingest + Agent listener; falls back to `WALD_SERVER_URL` if unset | unset (uses `WALD_SERVER_URL`) |
| `WALD_API_KEY` | Bearer token for `/api/v1/ingest/*` and `/api/v1/agent/*` (`Authorization: Bearer <key>`) | unset |
| `WALD_MODE` | Optional mode override: `dev` (route standalone `wald.log()` to Dev/Debug run), `offline` (local WAL only) | unset |
| `WALD_DIR` | Local state & WAL directory | `~/.wald` |
| `WALD_RUN_ID` | Internal: active `run_id` or `dev_run_id` injected into child subprocesses | unset |
| `WALD_RUN_KIND` | Internal: `"run"` or `"dev"` | unset |
| `WALD_EXPERIMENT_ID` | Internal: active experiment ID (when `WALD_RUN_KIND=run`) | unset |
| `WALD_METHOD_ID` | Internal: active method ID (when `WALD_RUN_KIND=run`) | unset |
| `WALD_PROJECT` | Internal: active project name | unset |
| `WALD_WAL_PATH` | Internal: exact WAL file path for the current run | unset |

## 2. Metric Naming Conventions

- **User metrics:** Arbitrary keys (e.g., `train/loss`, `eval/return`). Grouped in the dashboard Curves tab by prefix before `/`, or `metrics` if unprefixed.
- **Tier 1 System Profiling (`sys/` prefix):** GPU SM/mem-bw util, process-tree & device VRAM, power/limit, temp, throttle mask, PCIe/NVLink, CPU util/cores, RSS/peak/limit, disk/NFS IO.
- **Tier 2 Step & JIT Timing (`prof/` prefix):** `prof/section/{name}_ms`, `prof/step_ms`, `prof/steps_per_sec`, `prof/jit_compile_ms`.
- `group=experiment` excludes `sys/` and `prof/`; `group=system` includes only `sys/` and `prof/`; `group=all` includes everything.

## 3. Ingest + Agent Listener (Bearer Auth Required)

Mounts **only** `/api/v1/ingest/*` and `/api/v1/agent/*`. Every route requires `Authorization: Bearer <WALD_API_KEY>` (constant-time comparison).

- `GET /api/v1/ingest/health` -> `{"ok": true, "role": "ingest"}`
- `POST /api/v1/ingest/batch`
  - Accepts JSON or `Content-Encoding: gzip` JSON (rejects compressed > 16 MB or decompressed > 64 MB with `413`):
    ```json
    {
      "run_id": "run_...",
      "run_kind": "run",
      "stream_id": "run_....child.1234",
      "events": [
        {"type": "metrics", "step": 10, "wall_time": 1735410000.12, "wal_offset": 128, "values": {"train/loss": 0.42}},
        {"type": "eval_samples", "key": "eval/gsm8k", "step": 10, "wall_time": 1735410000.12, "wal_offset": 180, "n": 4, "mean": 0.75, "std": 0.5, "is_binary": true, "k": 3, "paired_items": true, "scores": [1, 0, 1, 1], "item_ids": ["q0", "q1", "q2", "q3"]},
        {"type": "summary", "wal_offset": 210, "values": {"eval/return": 15.2}},
        {"type": "status", "status": "completed", "exit_code": 0, "stderr_tail": null, "wall_time": 1735410100.0, "wal_offset": 320},
        {"type": "provenance", "wal_offset": 440, "data": {"git_sha": "abc123", "git_dirty": false, "imported_files": ["pkg/train.py"], "host": "n01"}}
      ]
    }
    ```
  - Returns `{"accepted": 5, "skipped": 0, "run_id": "run_..."}`.
- `POST /api/v1/ingest/dev/start` -> `{"dev_run_id": "dev_...", "project": "optional", "expires_at": "..."}`.
- `POST /api/v1/agent/experiments`
  - Body: `{"raw_yaml": "...", "provenance": {}, "code_diffs": []}`
  - Returns `{"experiment_id": "exp_...", "project": "...", "name": "...", "hypothesis": "...|null", "sweep_method": "oat", "method_count": 5, "run_count": 15, "queued_run_count": 12, "reused_run_count": 3, "varying_keys": ["lr", "clip_eps"]}`.
- `GET /api/v1/agent/methods/resolve` -> query `project`, `experiment`, `method`; returns method provenance (`latest_git_sha`, `imported_files`) for client-side git diffing.
- `GET /api/v1/agent/methods/{method_id}` -> method detail + provenance for client-side top-up diffing.
- `POST /api/v1/agent/seeds` -> `{"target_id": "exp_...|mth_...", "seeds": [3, 4], "method_selector": null, "code_diff": null}`.
- `POST /api/v1/agent/lease`
  - Body: `{"experiment_id": "exp_...", "worker_id": "host-1234", "run_index": null, "lease_seconds": 120, "started_at": null, "provenance": {}}`
  - For backfills, pass the original `started_at` as Unix seconds (e.g. `1735410000.12`) or an ISO 8601 timestamp with a time zone. Send the original finish time as `wall_time` on the terminal status event so the run contributes its actual duration to ETA estimates. Omitting `started_at` or passing `null` uses server time. Lease expiry always uses server time.
  - Returns either:
    - `{"leased": true, "experiment_id": "...", "project": "...", "method_id": "mth_...", "run_id": "run_...", "run_index": 0, "retry_number": 1, "entrypoint": "pkg.train:main", "kwargs": {...}, "seed": 0, "metric": {"name": "eval/return", "goal": "maximize"}, "lease_expires_at": "..."}`
    - `{"leased": false, "experiment_done": true, "pending_count": 0, "running_count": 0, "run_status": "running|completed|failed|archived"}` (`run_status` included when `run_index` was specified; out-of-range `run_index` returns `404`).
- `POST /api/v1/agent/heartbeat` -> `{"run_id": "run_...", "worker_id": "host-1234", "lease_seconds": 120}` -> `{"ok": true, "lease_expires_at": "..."}`.
- `POST /api/v1/agent/complete` -> `{"run_id": "run_...", "status": "completed", "exit_code": 0, "stderr_tail": null, "objective_value": 15.2}` -> `{"ok": true, "run_status": "completed", "experiment_status": "running"}`.

## 4. UI + Read/Manage Listener

Mounts `/api/v1/*` read/manage endpoints plus the static SPA at `/`. Does **not** expose `/api/v1/ingest/*` or `/api/v1/agent/*` unless started with `--single-port`.

- `GET /api/v1/health` -> `{"ok": true, "role": "ui", "version": "0.1.0"}`
- `GET /api/v1/projects` -> `{"projects": [...]}`
- `GET /api/v1/projects/{project_name}` -> project summary (`experiment_count`, `method_count`, `active_runs`, `dev_run_count`, `active_dev_runs`), `experiments` list
- `GET /api/v1/projects/{project_name}/methods` -> query `entrypoint`, `experiment_id`; lists reusable project methods ranked by suggestion match
- `GET /api/v1/projects/{project_name}/methods/resolve` -> query `experiment`, `method`; resolves a baseline/method reference
- `GET /api/v1/methods/{method_id}` -> method detail, runs, referencing experiments, `latest_git_sha`, `imported_files`
- `POST /api/v1/methods/{method_id}/seeds` -> `{"seeds": [...], "code_diff": null}` (Option B: existing experiments keep their seed snapshot until pulled)
- `POST /api/v1/methods/{method_id}/runs/archive` -> `{"archived": true|false, "experiment_id": null, "seeds": null}` (archives/restores a collection of Runs)
- `PATCH /api/v1/runs/{run_id}` -> `{"archived": true|false}` (archives/restores a single Run)
- `POST /api/v1/experiments` -> creates an Experiment from `{"raw_yaml": "...", "provenance": {}, "code_diffs": []}`
- `GET /api/v1/experiments/{experiment_id}` -> full experiment detail, `methods` (with Option B `pinned_seeds`, `available_new_seeds`, and `drift`), `runs`, `diffs`, `hardware_drift`, `metric_keys`
- `PATCH /api/v1/experiments/{experiment_id}` -> `{"hypothesis": "...|null", "hypothesis_status": "validated"|"inconclusive"|"false"|null}`
- `POST /api/v1/experiments/{experiment_id}/methods` -> attaches an existing `method_id` (`is_baseline`, `label`, `seeds`, `carried_from_experiment_id`, `code_diff`)
- `PATCH /api/v1/experiments/{experiment_id}/methods/{method_id}` -> `{"label": "...|null", "is_baseline": true|false}`
- `POST /api/v1/experiments/{experiment_id}/seeds` -> adds seeds to one or all methods in the experiment
- `POST /api/v1/experiments/{experiment_id}/methods/{method_id}/sync-seeds` -> Option B: pulls newer seeds from the underlying Method into this Experiment's snapshot
- `POST /api/v1/experiments/{experiment_id}/methods/{method_id}/drift/review` -> `{"reviewed": true|false}` marks code/config drift compatible
- `GET /api/v1/diffs/{diff_id}` -> diff metadata + decompressed `diff_text`
- `PATCH /api/v1/diffs/{diff_id}` -> `{"reviewed": true|false}`
- `GET /api/v1/blobs/{sha256}` -> decompressed text of a deduplicated dirty diff / patch blob
- `GET /api/v1/experiments/{experiment_id}/metrics`
  - Query params: `keys`, `group`, `x_axis`, `aggregate`, `ci_level`, `reference_method_id`, `paired`, `max_points`, `ema`, `include_failed`, `include_archived`
- `GET /api/v1/experiments/{experiment_id}/results`
  - Query params: `reference`, `paired`, `test`, `correction`, `ci_level`, `reduction`, `rope`, `scope`, `include_archived`
- `GET /api/v1/experiments/{experiment_id}/results.csv` -> CSV download of results table
- `GET /api/v1/experiments/{experiment_id}/export` -> clean long/tidy metric records (`{"experiment_id", "project", "name", "varying_keys", "rows": [...]}`)
- `GET /api/v1/dev`, `GET /api/v1/dev/{id}`, `GET /api/v1/dev/{id}/metrics`, `PATCH /api/v1/dev/{id}`, `DELETE /api/v1/dev/{id}`, `POST /api/v1/dev/clear`
- `GET /api/v1/active` -> `{"runs": [...], "dev_runs": [...]}`
- `GET /api/v1/active/experiments` -> cluster status, experiment attribution, per-run & per-experiment ETAs, recently finished markers
- `GET /api/v1/clusters`, `POST /api/v1/clusters`, `PATCH /api/v1/clusters/{name}`, `DELETE /api/v1/clusters/{name}`, `POST /api/v1/clusters/ping`
- `GET /api/v1/sse` -> optional `experiment_id`, `dev_run_id`, `project`
