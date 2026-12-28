export type Status = 'pending' | 'running' | 'completed' | 'failed' | 'oom' | 'preempted'
export type HypothesisStatus = 'validated' | 'inconclusive' | 'false'
export type Sweep = 'single' | 'oat' | 'grid' | 'random'
type Json = string | number | null | boolean | Json[] | { [key: string]: Json }
export type Config = Record<string, Json>
export interface Provenance {
  git_sha?: string
  git_dirty?: boolean
  host?: string
  cluster?: string
  slurm_job_id?: string
  slurm_array_task_id?: string
  gpu_model?: string
  gpu_count?: number
  python_version?: string
  platform?: string
}
export interface ExperimentSummary {
  id: string
  project_id: string
  project: string
  name: string
  hypothesis: string | null
  hypothesis_status: HypothesisStatus | null
  status: Status
  sweep_method: Sweep
  sweep_spec: {
    method: Sweep
    factors: Record<string, Json[]>
    space: Record<string, Config>
    n_samples: number
    rng_seed: number
  }
  metric_name: string | null
  metric_goal: 'maximize' | 'minimize' | null
  metric: { name: string; goal: 'maximize' | 'minimize' } | null
  varying_keys: string[]
  progress: Record<'pending' | 'running' | 'completed' | 'failed', number>
  trial_count: number
  best_metric: number | null
  created_at: string
  updated_at: string
  entrypoint: string
  raw_yaml: string
  base_kwargs: Config
  seeds: number[]
  seed_kwarg: string | null
  provenance: Provenance
}
export interface Experiment extends ExperimentSummary {
  metric_keys: string[]
  arms: Arm[]
  trials: Trial[]
  attempts: Attempt[]
}
export interface Arm {
  id: string
  experiment_id: string
  arm_index: number
  varying_kwargs: Config
  resolved_kwargs: Config
  label: string
  is_baseline: boolean
  oat_factor: string | null
}
export interface Trial {
  id: string
  experiment_id: string
  arm_id: string
  trial_index: number
  seed: number
  status: Status
  summary: Config
  objective_value: number | null
  latest_attempt_id: string | null
}
interface Execution {
  id: string
  status: Status
  provenance: Provenance
  summary: Config
  exit_code: number | null
  stderr_tail: string | null
  started_at: string
  finished_at: string | null
}
export interface Attempt extends Execution {
  trial_id: string
  experiment_id: string
  attempt_number: number
  worker_id: string
  updated_at: string
  lease_expires_at: string
}
export interface DevRun extends Execution {
  project_id: string | null
  created_at: string
  project: string | null
  name: string | null
  command: string[] | null
  config: Config
  pinned: boolean
  expires_at: string | null
}
export interface DevDetail extends DevRun {
  metric_keys: string[]
}
export interface ActiveRuns {
  attempts: (Attempt & { project: string; experiment_name: string; trial_index: number; seed: number; arm_id: string })[]
  dev_runs: DevRun[]
}
export type ClusterStatus = 'active' | 'idle' | 'unreachable' | 'never_seen'
export interface RegisteredCluster {
  name: string
  health_url: string | null
  poll_interval_seconds: number
  status: ClusterStatus
  last_checked_at: string | null
  last_seen_at: string | null
  last_error: string | null
  latency_ms: number | null
  created_at: string
}
export interface ClusterExperimentRef {
  experiment_id: string
  experiment_name: string
  project: string
  status: Status
  recently_finished: boolean
  running: number
  recently_finished_runs: number
  failed: number
  eta_seconds: number | null
}
export interface ClusterOverview {
  name: string
  registered: boolean
  health_url: string | null
  poll_interval_seconds: number | null
  status: ClusterStatus
  last_checked_at: string | null
  last_seen_at: string | null
  last_error: string | null
  latency_ms: number | null
  running_attempts: number
  running_dev_runs: number
  recently_finished_attempts: number
  recently_finished_dev_runs: number
  recently_failed_count: number
  hosts: string[]
  gpu_models: string[]
  experiments: ClusterExperimentRef[]
}
export type EtaSource = 'steps' | 'progress' | 'trial_avg' | 'mixed'
export interface ActiveAttemptItem {
  id: string
  trial_id: string
  arm_id: string
  experiment_id: string
  experiment_name: string
  project: string
  arm_label: string
  varying_kwargs: Config
  trial_index: number
  seed: number
  attempt_number: number
  status: Status
  recently_finished: boolean
  worker_id: string
  cluster: string
  host: string | null
  gpu_model: string | null
  gpu_count: number | null
  slurm_job_id: string | null
  started_at: string
  finished_at: string | null
  elapsed_seconds: number
  duration_seconds: number | null
  finished_ago_seconds: number | null
  last_activity_at: string | null
  lease_expires_at: string
  lease_remaining_seconds: number | null
  health: 'healthy' | 'expiring' | null
  current_step: number | null
  total_steps: number | null
  progress_fraction: number | null
  steps_per_sec: number | null
  eta_seconds: number | null
  eta_overtime_seconds: number | null
  eta_source: EtaSource | null
  latest_metric_name: string | null
  latest_metric_value: number | null
  exit_code: number | null
}
export interface ActiveExperimentItem {
  id: string
  project: string
  name: string
  status: Status
  sweep_method: Sweep
  hypothesis: string | null
  hypothesis_status: HypothesisStatus | null
  metric: { name: string; goal: 'maximize' | 'minimize' } | null
  best_metric: number | null
  varying_keys: string[]
  progress: Record<'pending' | 'running' | 'completed' | 'failed', number>
  trial_count: number
  recently_finished: boolean
  finished_at: string | null
  finished_ago_seconds: number | null
  eta_seconds: number | null
  eta_source: EtaSource | null
  clusters: { name: string; running: number; completed: number; failed: number }[]
  runs: ActiveAttemptItem[]
}
export interface ActiveDevItem {
  id: string
  project: string | null
  name: string | null
  status: Status
  recently_finished: boolean
  command: string[] | null
  cluster: string
  host: string | null
  gpu_model: string | null
  started_at: string
  finished_at: string | null
  elapsed_seconds: number
  duration_seconds: number | null
  finished_ago_seconds: number | null
  last_activity_at: string | null
  current_step: number | null
  total_steps: number | null
  progress_fraction: number | null
  eta_seconds: number | null
  eta_source: EtaSource | null
  exit_code: number | null
}
export interface ActiveExperimentsResponse {
  checked_at: string
  recent_hours: number
  summary: {
    running_experiments: number
    recently_finished_experiments: number
    running_attempts: number
    recently_finished_attempts: number
    running_dev_runs: number
    recently_finished_dev_runs: number
    registered_clusters: number
    active_clusters: number
    unreachable_clusters: number
  }
  clusters: ClusterOverview[]
  experiments: ActiveExperimentItem[]
  dev_runs: ActiveDevItem[]
}
export interface Project {
  id: string
  created_at: string
  name: string
  experiment_count: number
  active_attempts: number
  active_dev_runs: number
  dev_run_count: number
}
export interface ProjectDetail extends Project {
  experiments: ExperimentSummary[]
}
export interface Results {
  experiment_id: string
  varying_keys: string[]
  metric_keys: string[]
  rows: {
    arm_id: string
    label: string
    is_baseline: boolean
    oat_factor: string | null
    progress: Partial<Record<Status, number>>
    varying_kwargs: Config
    metrics: Record<string, { mean: number; std: number; n: number }>
    trials: (Trial & {attempts: Attempt[]})[]
  }[]
}
