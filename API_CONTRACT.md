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
| `WALD_RUN_ID` | Internal: active `attempt_id` or `dev_run_id` injected into child subprocesses | unset |
| `WALD_RUN_KIND` | Internal: `"attempt"` or `"dev"` | unset |
| `WALD_EXPERIMENT_ID` | Internal: active experiment ID (when `WALD_RUN_KIND=attempt`) | unset |
| `WALD_TRIAL_ID` | Internal: active trial ID (when `WALD_RUN_KIND=attempt`) | unset |
| `WALD_ARM_ID` | Internal: active arm ID (when `WALD_RUN_KIND=attempt`) | unset |
| `WALD_PROJECT` | Internal: active project name | unset |
| `WALD_WAL_PATH` | Internal: exact WAL file path for the current run | unset |

## 2. Metric Naming Conventions

- **User metrics:** Arbitrary keys (e.g., `train/loss`, `eval/return`). Grouped in the dashboard Curves tab by prefix before `/`, or `metrics` if unprefixed.
- **Tier 1 System Profiling (`sys/` prefix):**
  - `sys/gpu/{idx}/sm_util` (%)
  - `sys/gpu/{idx}/mem_bw_util` (%)
  - `sys/gpu/{idx}/vram_proc_mb` (process-tree VRAM in MB)
  - `sys/gpu/{idx}/vram_used_mb` (device used VRAM in MB)
  - `sys/gpu/{idx}/vram_total_mb` (device total VRAM in MB)
  - `sys/gpu/{idx}/power_w`, `sys/gpu/{idx}/power_limit_w` (W)
  - `sys/gpu/{idx}/temp_c` (C)
  - `sys/gpu/{idx}/throttle_mask` (int bitmask)
  - `sys/gpu/{idx}/pcie_tx_mb_s`, `sys/gpu/{idx}/pcie_rx_mb_s` (MB/s)
  - `sys/gpu/{idx}/nvlink_tx_mb_s`, `sys/gpu/{idx}/nvlink_rx_mb_s` (MB/s, optional)
  - `sys/cpu/util_pct` (% normalized to allocated cgroup/Slurm cores)
  - `sys/cpu/allocated_cores` (float)
  - `sys/mem/rss_mb`, `sys/mem/peak_rss_mb`, `sys/mem/limit_mb` (MB)
  - `sys/io/read_mb_s`, `sys/io/write_mb_s` (MB/s), `sys/io/iowait_pct` (%)
- **Tier 2 Step & JIT Timing (`prof/` prefix):**
  - `prof/section/{name}_ms` (ms)
  - `prof/step_ms` (ms)
  - `prof/steps_per_sec` (steps/s)
  - `prof/jit_compile_ms` (ms; first-step compile spike tracked separately)
- `group=experiment` excludes `sys/` and `prof/`; `group=system` includes only `sys/` and `prof/`; `group=all` includes everything.

## 3. Ingest + Agent Listener (Bearer Auth Required)

Mounts **only** `/api/v1/ingest/*` and `/api/v1/agent/*`. Every route requires `Authorization: Bearer <WALD_API_KEY>` (constant-time comparison).

- `GET /api/v1/ingest/health` -> `{"ok": true, "role": "ingest"}`
- `POST /api/v1/ingest/batch`
  - Accepts JSON or `Content-Encoding: gzip` JSON (rejects compressed payloads > 16 MB or decompressed payloads > 64 MB with `413`):
    ```json
    {
      "run_id": "att_...",
      "run_kind": "attempt",
      "stream_id": "att_....child.1234",
      "events": [
        {"type": "metrics", "step": 10, "wall_time": 1735410000.12, "wal_offset": 128, "values": {"train/loss": 0.42}},
        {"type": "eval_samples", "key": "eval/gsm8k", "step": 10, "wall_time": 1735410000.12, "wal_offset": 180, "n": 4, "mean": 0.75, "std": 0.5, "is_binary": true, "k": 3, "paired_items": true, "scores": [1, 0, 1, 1], "item_ids": ["q0", "q1", "q2", "q3"]},
        {"type": "summary", "wal_offset": 210, "values": {"eval/return": 15.2}},
        {"type": "status", "status": "completed", "exit_code": 0, "stderr_tail": null, "wall_time": 1735410100.0, "wal_offset": 320},
        {"type": "provenance", "wal_offset": 440, "data": {"git_sha": "abc123", "git_dirty": false, "host": "n01"}}
      ]
    }
    ```
  - Optional `stream_id` + per-event `wal_offset` enable idempotent at-least-once deduplication inside the ingest transaction (skipping any event with `wal_offset <= ack_offset` for `(run_kind, run_id, stream_id)`).
  - Returns `{"accepted": 4, "skipped": 0, "run_id": "att_..."}`.
- `POST /api/v1/ingest/dev/start`
  - Body: `{"project": "optional", "name": "check-grad", "command": ["uv", "run", "python", "x.py"], "config": {}, "ttl_days": 14, "provenance": {}}`
  - Returns `{"dev_run_id": "dev_...", "project": "optional", "expires_at": "2027-01-11T18:00:00Z"}`.
- `POST /api/v1/agent/experiments`
  - Body: `{"raw_yaml": "...", "provenance": {}}`
  - Returns `{"experiment_id": "exp_...", "project": "...", "name": "...", "hypothesis": "...|null", "sweep_method": "oat", "arm_count": 5, "trial_count": 15, "varying_keys": ["lr", "clip_eps"]}`.
- `POST /api/v1/agent/lease`
  - Body: `{"experiment_id": "exp_...", "worker_id": "host-1234", "trial_index": null, "lease_seconds": 120, "provenance": {}}`
  - Returns either:
    - `{"leased": true, "experiment_id": "...", "project": "...", "arm_id": "...", "trial_id": "...", "trial_index": 0, "attempt_id": "att_...", "attempt_number": 1, "entrypoint": "pkg.train:main", "kwargs": {...}, "seed": 0, "metric": {"name": "eval/return", "goal": "maximize"}, "lease_expires_at": "..."}`
    - `{"leased": false, "experiment_done": true, "pending_count": 0, "running_count": 0, "trial_status": "running|completed|failed"}` (`trial_status` is included when `trial_index` was specified; out-of-range `trial_index` returns `404`).
  - Note: User checkpoint signal handlers invoked on `SIGTERM`/`SIGUSR1` must exit non-zero (e.g., `sys.exit(128 + signum)`) so a partial checkpointed run is recorded as `preempted` rather than `completed`.
- `POST /api/v1/agent/heartbeat`
  - Body: `{"attempt_id": "att_...", "worker_id": "host-1234", "lease_seconds": 120}`
  - Returns `{"ok": true, "lease_expires_at": "..."}`.
- `POST /api/v1/agent/complete`
  - Body: `{"attempt_id": "att_...", "status": "completed", "exit_code": 0, "stderr_tail": null, "objective_value": 15.2}`
  - Returns `{"ok": true, "trial_status": "completed", "experiment_status": "running"}`.

## 4. UI + Read/Manage Listener

Mounts `/api/v1/*` read/manage endpoints plus the static SPA at `/`. Does **not** expose `/api/v1/ingest/*` or `/api/v1/agent/*` unless started with `--single-port`.

- `GET /api/v1/health` -> `{"ok": true, "role": "ui", "version": "0.1.0"}`
- `GET /api/v1/projects` -> `{"projects": [...]}`
- `GET /api/v1/projects/{project_name}` -> project summary, `experiments` list (excludes dev runs), `dev_run_count`, `active_attempts`, `active_dev_runs`
- `POST /api/v1/experiments` -> creates an Experiment from `{"raw_yaml": "...", "provenance": {}}`
- `GET /api/v1/experiments/{experiment_id}` -> full experiment spec (including `hypothesis` and `hypothesis_status`), provenance, progress counts, best metric, arms, trials, attempts
- `PATCH /api/v1/experiments/{experiment_id}` -> `{"hypothesis": "...|null", "hypothesis_status": "validated"|"inconclusive"|"false"|null}` (partial update; omitted fields are unchanged, explicit `null` clears)
- `GET /api/v1/experiments/{experiment_id}/metrics`
  - Query params: `keys` (CSV), `group` (`experiment` | `system` | `all`), `x_axis` (`step` | `wall_time`; `wall_time` is returned as elapsed seconds relative to each attempt's start time so sequential seeds overlay and aggregate cleanly), `aggregate` (`none` | `mean_ci` | `iqm_ci` | `mean_std` | `median_iqr`), `ci_level` (float `[0.5, 1.0)`, default `0.95`), `reference_arm_id` (optional arm ID to compute $\Delta(t) = \text{Arm}(t) - \text{Ref}(t)$ with paired/Welch $t$-CI), `paired` (bool, default `true`), `max_points` (int, default `800`), `ema` (float `[0, 1)`, default `0.0`), `include_failed` (bool, default `false`)
  - Returns `{"experiment_id", "x_axis", "aggregate", "ci_level", "reference_arm_id", "metric_keys": [...], "series": {metric_key: [{id, arm_id, attempt_id, seed, label, is_baseline, oat_factor, n_seeds, n_at_x, paired, x, y, y_low, y_high}]}}`
- `GET /api/v1/experiments/{experiment_id}/results`
  - Query params: `reference` (arm ID or `"none"`; defaults to baseline arm when `is_baseline` exists, otherwise `null`), `paired` (bool, default `true`), `test` (`t` | `bootstrap` | `permutation`, default `t`), `correction` (`holm` | `bh` | `none`, default `holm`), `ci_level` (float `[0.5, 1.0)`, default `0.95`), `reduction` (`last` | `tail_mean`, default `last`), `rope` (optional non-negative float), `scope` (`auto` | `seeds` | `eval` | `hierarchical`, default `auto`)
  - Returns arm-level CIs (Student-$t$, IQM bootstrap, Wilson/eval CIs, Seed vs. Eval variance decomposition), pairwise comparisons vs. reference ($\Delta$, CI, $p$, $q$, $P(\text{imp})$, MDE, estimated seeds for 80% power, verdict), headline summary, and per-trial/attempt breakdown
- `GET /api/v1/experiments/{experiment_id}/results.csv` -> CSV download of results table (accepts the same query params as `/results`)
- `GET /api/v1/experiments/{experiment_id}/export` -> clean long/tidy metric records (`{"experiment_id", "project", "name", "varying_keys", "rows": [...]}`) for Python read client
- `GET /api/v1/dev` -> query params `project`, `status`, `include_expired` (default `false`); returns `{"dev_runs": [...]}`
- `GET /api/v1/dev/{dev_run_id}` -> single dev run detail + `metric_keys` + `eval_stats` (Wilson / $t$ CIs when `wald.log_eval` was called)
- `GET /api/v1/dev/{dev_run_id}/metrics` -> query params `keys`, `group`, `x_axis`, `max_points`, `ema`; returns same `series` shape
- `PATCH /api/v1/dev/{dev_run_id}` -> `{"pinned": true|false, "name": "..."}`
- `DELETE /api/v1/dev/{dev_run_id}` -> deletes single dev run + chunks
- `POST /api/v1/dev/clear` -> `{"project": null, "include_pinned": false, "expired_only": false}` -> `{"deleted": <int>}`
- `GET /api/v1/active` -> `{"attempts": [...], "dev_runs": [...]}`
- `GET /api/v1/active/experiments` -> query params `recent_hours` (float, default `24`), `cluster` (optional); returns `{"checked_at", "recent_hours", "summary", "clusters", "experiments", "dev_runs"}` with per-cluster status, experiment attribution, per-run and per-experiment ETA estimates (`steps` / `progress` / `trial_avg` / `mixed`), and recently finished markers
- `GET /api/v1/clusters` -> `{"clusters": [...]}`
- `POST /api/v1/clusters` -> registers a cluster (`{"name", "health_url": null, "poll_interval_seconds": 120}`) and checks it immediately via HTTPS/DB telemetry
- `PATCH /api/v1/clusters/{name}` -> updates `health_url` and/or `poll_interval_seconds`
- `DELETE /api/v1/clusters/{name}` -> unregisters a cluster
- `POST /api/v1/clusters/ping` -> optional `{"name": null, "recent_hours": 24}`; refreshes DB telemetry and probes optional HTTPS health URLs in parallel, publishing `clusters_updated` over SSE
- `GET /api/v1/sse` -> optional `experiment_id`, `dev_run_id`, `project`; Server-Sent Events (`ping`, `metrics`, `run_status`, `experiment_updated`, `dev_updated`, `clusters_updated`)
