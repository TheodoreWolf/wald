# Wald

Lightweight, self-hosted experiment tracker designed as a fast, clean replacement for Weights & Biases (W&B) with first-class controlled sweeps, hardware-scoped profiling, and strict separation between formal **Experiments** and ad-hoc **Dev / Debug** runs.

See the [HTTP/SSE specification](https://github.com/TheodoreWolf/wald/blob/main/API_CONTRACT.md) for the wire protocol.

---

## Install

Wald requires Python 3.11+ on a POSIX system. Choose an install target in an active virtual environment.

```bash
# Client SDK and CLI (only PyYAML required)
uv pip install wald-ml

# Client with NVIDIA GPU and psutil profiling
uv pip install "wald-ml[gpu]"

# Server with the prebuilt dashboard (no Node.js required)
uv pip install "wald-ml[server]"
```

For a local checkout, use `uv pip install -e .` for the client. To develop the server and dashboard, run these commands from the repository root with Node.js 24 installed.

```bash
npm --prefix frontend ci
npm --prefix frontend run build:python
uv pip install -e ".[server]"
```

---

## Quickstart (Local Single-Port Dev Mode)

```bash
export WALD_API_KEY="dev-local-key"
export WALD_SERVER_URL="http://127.0.0.1:8000"

# Start UI + Ingest on a single port locally
wald serve --single-port --db ~/.wald/wald.sqlite3 --api-key "$WALD_API_KEY"
```

Open `http://127.0.0.1:8000` in your browser.

---

## Formal Experiments vs. Dev / Debug Runs

### 1. Formal Experiments (Strict YAML → Typed Python Entrypoint)

Formal Experiments live permanently under **Project → Experiments** and always use `entrypoint: module:fn` invoked as `fn(**kwargs)` (no CLI/Hydra `command:` fallback):

```yaml
# exp.yaml
project: my-project
experiment: 2026-12-28-ppo-lr-ablation
hypothesis: "Higher learning rate improves final return without destabilizing training"
entrypoint: mypkg.train:main
metric: { name: eval/return, goal: maximize }

kwargs:
  env: cartpole-v1
  hidden_dim: 256
  lr: 3.0e-4
  clip_eps: 0.2

seeds: [0, 1, 2]

sweep:
  method: oat        # single | oat | grid | random
  factors:
    lr: [1.0e-4, 1.0e-3]
    clip_eps: [0.1, 0.3]
```

Inside `mypkg/train.py`:

```python
import wald

def main(env: str, hidden_dim: int, lr: float, clip_eps: float, seed: int = 0) -> float:
    for step in range(100):
        with wald.section("data", step=step):
            ...
        with wald.section("step", step=step):  # first step tracked as prof/jit_compile_ms
            ...
        wald.log({"train/loss": loss, "eval/return": ret}, step=step)

    # Optional: log per-episode RL rollouts or per-item LLM benchmark scores for eval CIs
    wald.log_eval("eval/return", episode_returns, step=100)
    # Or item-paired benchmark evals / summary counts:
    # wald.log_eval("eval/gsm8k", scores, item_ids=problem_ids, step=100)
    # wald.log_eval("eval/gsm8k", k=950, n=1319, step=100)
    return ret
```

Run via pull-based agents (recommended for Slurm / multi-cluster sweeps) or directly:

```bash
# Validate entrypoint signature locally & create experiment on server
wald create exp.yaml

# Top up seeds on an experiment or method later (without mutating older experiments)
wald add-seeds <experiment_id_or_method_id> --seeds 3,4,5 [--method baseline]
wald methods <project>

# Pull-based worker (e.g. inside sbatch / docker run)
wald agent <experiment_id>

# Direct execution, online or offline
wald run exp.yaml
wald run exp.yaml --offline
```

To carry over an existing baseline method (and reuse its completed runs) in a follow-up experiment, add `baseline_from: <experiment_id_or_method_id>` (or `attach_methods: [...]`) to the YAML. `wald create` automatically computes and uploads the local `git diff` against the baseline commit and highlights any changed files the baseline imported at runtime.

#### Slurm arrays

Run `wald create exp.yaml` **once** before submitting the array. Set `EXP_ID` to the returned experiment ID and use zero-based array indices from 0 through the reported run count minus one. Each array task leases only its own run.

```bash
# On the submission host
wald create exp.yaml
export EXP_ID=exp_...   # use the printed experiment_id

# Inside the array job
wald agent "$EXP_ID" --run-index "$SLURM_ARRAY_TASK_ID"
```

The equivalent `wald run exp.yaml --experiment-id "$EXP_ID" --run-index "$SLURM_ARRAY_TASK_ID"` uses the registered experiment. An online `wald run` without `--experiment-id` creates a new experiment on each invocation.

The runner forwards shutdown signals to the child process group. It allows 60 seconds for a checkpoint after `SIGUSR1` and 15 seconds after `SIGTERM` or `SIGINT` before sending `SIGKILL`. Override the grace period with `WALD_PREEMPT_GRACE_SECONDS` or `--preempt-grace-seconds` on `agent`, `run`, or `dev`.

### 2. Dev / Debug Runs (Ad-Hoc Trial Runs, Auto-TTL)

Smoke tests, bug repros, and agent-written scratch scripts live in a separate **Dev / Debug** tab (auto-expiring after 14 days unless pinned, never mixed into Experiment tables or exports):

```python
import wald

with wald.dev(project="my-project", name="check-grad-norm", config={"bs": 32}):
    wald.log({"debug/grad_norm": 0.42}, step=0)
```

Or wrap any arbitrary command to get external GPU/CPU profiling and traceback capture even if the script never imports `wald`:

```bash
wald dev --project my-project --name repro-oom -- uv run python scratch_repro.py
```

Or debug a normal training script directly without touching Experiments:

```bash
WALD_MODE=dev WALD_PROJECT=my-project uv run python my_debug_script.py
```

---

## Sync offline runs

Use `wald run exp.yaml --offline` or `wald dev --offline -- <command>` to capture runs locally. Both commands also fall back to local logging if initial registration times out, cannot connect, or returns a server error. Authentication and validation errors still fail immediately.

Once the ingest endpoint is reachable, set `WALD_INGEST_URL` and `WALD_API_KEY`, then run one of the following commands.

```bash
wald sync                 # recursively scan WALD_DIR (default ~/.wald)
wald sync /path/to/logs   # scan a copied directory
```

Keep the `.wal.jsonl` files together with their `.meta.json` and `.cursor` sidecars. Sync registers offline runs, uploads pending events, and reports the numbers of files synced, skipped and failed. For experiments, it preserves the start and finish times recorded by the runner so offline runs contribute to ETA estimates. You can rerun it after an interruption. Each stream resumes from its last acknowledged byte offset.

---

## Self-Hosting Deployment (Split-Listener)

By default `wald serve` starts two isolated listeners in a single lightweight Python process (~55 MB RAM):
- **UI + Read/Manage listener** (`127.0.0.1:8000`) — dashboard + read APIs (no ingest/agent write endpoints).
- **Ingest + Agent listener** (`127.0.0.1:8001`) — mounts **only** `/api/v1/ingest/*` and `/api/v1/agent/*`, strictly requiring `Authorization: Bearer <WALD_API_KEY>`.

```bash
export WALD_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
wald serve \
  --db ~/.wald/wald.sqlite3 \
  --api-key "$WALD_API_KEY" \
  --ui-host 127.0.0.1 --ui-port 8000 \
  --ingest-host 127.0.0.1 --ingest-port 8001
```

### Private Dashboard via Tailscale (`tailscale serve`)
Expose the UI listener privately to your tailnet (Mac, phone, iPad) with HTTPS and zero public exposure:

```bash
tailscale serve --bg 8000
```

### Cluster Ingest via HTTPS 443 (`tailscale funnel` or Cloudflare Tunnel)
Expose **only** the token-gated ingest listener on port 443 for compute nodes:

```bash
# Option A: Tailscale Funnel (verify `curl -I https://<host>.ts.net` from target clusters first)
tailscale funnel --bg --https=443 8001

# Option B: Cloudflare Tunnel (drop-in if your network blocks *.ts.net)
cloudflared tunnel --url http://127.0.0.1:8001
```

On cluster compute nodes, export:

```bash
export WALD_INGEST_URL="https://<your-ingest-endpoint>"
export WALD_API_KEY="<same-api-key>"
wald doctor
```
