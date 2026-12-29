export type Status = 'pending' | 'running' | 'completed' | 'failed' | 'oom' | 'preempted'
export type EffectiveStatus = Status | 'archived'
export type HypothesisStatus = 'validated' | 'inconclusive' | 'false'
export type Sweep = 'single' | 'oat' | 'grid' | 'random'
type Json = string | number | null | boolean | Json[] | { [key: string]: Json }
export type Config = Record<string, Json>

export interface Provenance {
  git_sha?: string
  git_dirty?: boolean
  git_branch?: string
  git_remote?: string
  git_dirty_diff_sha256?: string
  env_fingerprint?: string
  imported_files?: string[]
  host?: string
  cluster?: string
  slurm_job_id?: string
  slurm_array_task_id?: string
  gpu_model?: string
  gpu_count?: number
  python_version?: string
  platform?: string
}

export interface ChangedFile {
  path: string
  status: string
  imported_by_base: boolean
}

export interface CodeDiffSummary {
  id: string
  scope_kind: 'method' | 'experiment'
  scope_id: string
  base_method_id: string | null
  target_method_id: string | null
  base_sha: string | null
  head_sha: string | null
  changed_files: ChangedFile[]
  diff_blob_sha256: string | null
  has_patch?: boolean
  truncated: boolean
  reviewed_at: string | null
  created_at: string
  diff_text?: string | null
}

export interface MethodDrift {
  has_warning: boolean
  reviewed: boolean
  code_intra: boolean
  code_vs_other: boolean
  git_shas: string[]
  any_dirty: boolean
  dirty_diff_shas: string[]
  config_missing_keys: string[]
  hardware_drift: boolean
  gpu_models: string[]
  env_drift: boolean
  topped_up: boolean
  touched_imported_files: string[]
  diff_ids: string[]
  unreviewed_diff_ids: string[]
  diffs: CodeDiffSummary[]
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
  run_count: number
  archived_run_count: number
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

export interface Method {
  id: string
  project_id: string
  name: string | null
  entrypoint: string
  position: number
  label: string
  is_baseline: boolean
  oat_factor: string | null
  carried_from_experiment_id: string | null
  carried_from_experiment_name: string | null
  varying_kwargs: Config
  resolved_kwargs: Config
  pinned_seeds: number[]
  available_new_seeds: number[]
  active_run_count: number
  archived_run_count: number
  all_runs_archived: boolean
  drift: MethodDrift
}

export interface ProjectMethod {
  id: string
  project_id: string
  project: string
  name: string | null
  entrypoint: string
  resolved_kwargs: Config
  seed_kwarg: string | null
  config_hash: string
  created_at: string
  updated_at: string
  seeds: number[]
  completed_seeds: number[]
  archived_run_count: number
  latest_git_sha: string | null
  gpu_models: string[]
  imported_files: string[]
  experiments: { experiment_id: string; name: string; is_baseline: boolean; label: string | null }[]
  attached: boolean
  suggestion_score: number
}

interface Execution {
  id: string
  status: Status
  provenance: Provenance
  summary: Config
  exit_code: number | null
  stderr_tail: string | null
  started_at: string | null
  finished_at: string | null
}

export interface Run extends Execution {
  method_id: string
  seed: number
  retry_number: number
  is_latest: boolean
  seed_batch: number
  archived: boolean
  effective_status?: EffectiveStatus
  run_index?: number
  worker_id: string | null
  lease_expires_at: string | null
  objective_value: number | null
  created_at: string
  updated_at: string
}

export interface Experiment extends ExperimentSummary {
  metric_keys: string[]
  methods: Method[]
  runs: Run[]
  diffs: CodeDiffSummary[]
  hardware_drift: boolean
  gpu_models: string[]
}

export interface DevRun extends Execution {
  project_id: string | null
  created_at: string
  started_at: string
  project: string | null
  name: string | null
  command: string[] | null
  config: Config
  pinned: boolean
  expires_at: string | null
}

export interface DevDetail extends DevRun {
  metric_keys: string[]
  eval_stats?: Record<string, EvalStats | null>
}

export interface ActiveRuns {
  runs: (Run & { project: string; experiment_id: string | null; experiment_name: string | null; run_index: number | null })[]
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
  running_runs: number
  running_dev_runs: number
  recently_finished_runs: number
  recently_finished_dev_runs: number
  recently_failed_count: number
  hosts: string[]
  gpu_models: string[]
  experiments: ClusterExperimentRef[]
}

export type EtaSource = 'steps' | 'progress' | 'trial_avg' | 'mixed'

export interface ActiveRunItem {
  id: string
  method_id: string
  experiment_id: string
  experiment_name: string
  project: string
  method_label: string
  varying_kwargs: Config
  run_index: number
  seed: number
  retry_number: number
  status: Status
  recently_finished: boolean
  worker_id: string | null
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
  lease_expires_at: string | null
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
  run_count: number
  recently_finished: boolean
  finished_at: string | null
  finished_ago_seconds: number | null
  eta_seconds: number | null
  eta_source: EtaSource | null
  clusters: { name: string; running: number; completed: number; failed: number }[]
  runs: ActiveRunItem[]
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
    running_runs: number
    recently_finished_runs: number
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
  method_count: number
  active_runs: number
  active_dev_runs: number
  dev_run_count: number
}

export interface ProjectDetail extends Project {
  experiments: ExperimentSummary[]
}

export type StatTest = 't' | 'bootstrap' | 'permutation'
export type StatCorrection = 'holm' | 'bh' | 'none'
export type StatReduction = 'last' | 'tail_mean'
export type StatScope = 'auto' | 'seeds' | 'eval' | 'hierarchical'
export type StatVerdict = 'better' | 'worse' | 'equivalent' | 'ns' | 'underpowered'

export interface ResultsQuery {
  reference?: string
  paired?: boolean
  test?: StatTest
  correction?: StatCorrection
  ci_level?: number
  reduction?: StatReduction
  rope?: number
  scope?: StatScope
  include_archived?: boolean
}

export interface EvalStats {
  n_seeds: number
  n_items: number
  total_items: number
  is_binary: boolean
  k: number | null
  mean: number | null
  std: number | null
  se: number | null
  ci_low: number | null
  ci_high: number | null
  method: string
  paired_items: boolean
  seed_variance_share: number | null
  eval_variance_share: number | null
  variance_floor_warning: boolean
  hierarchical_se: number | null
  hierarchical_ci_low: number | null
  hierarchical_ci_high: number | null
}

export interface MetricStats {
  mean: number | null
  std: number | null
  se: number | null
  ci_low: number | null
  ci_high: number | null
  ci_level: number
  iqm: number | null
  iqm_ci_low: number | null
  iqm_ci_high: number | null
  median: number | null
  q25: number | null
  q75: number | null
  n: number
  n_expected: number
  eval: EvalStats | null
}

export interface EvalComparison {
  delta: number | null
  ci_low: number | null
  ci_high: number | null
  p_value: number | null
  method: string
  paired_items: boolean
  n_items: number
}

export interface MethodComparison {
  reference_method_id: string
  scope_used: 'seeds' | 'eval' | 'hierarchical'
  test_used: string
  paired: boolean
  paired_n: number
  paired_wins: number | null
  paired_ties: number | null
  paired_items: boolean
  n_items: number | null
  delta: number | null
  delta_pct: number | null
  ci_low: number | null
  ci_high: number | null
  p_value: number | null
  q_value: number | null
  correction: StatCorrection
  prob_improvement: number | null
  prob_improvement_ci_low: number | null
  prob_improvement_ci_high: number | null
  mde: number | null
  seeds_for_80pct_power: number | null
  small_n_warning: boolean
  interim: boolean
  verdict: StatVerdict
  eval_comparison: EvalComparison | null
}

export interface ResultsHeadline {
  metric: string
  goal: 'maximize' | 'minimize' | null
  reference_method_id: string | null
  reference_label: string | null
  better: number
  worse: number
  equivalent: number
  ns: number
  underpowered: number
  interim: boolean
  any_variance_floor_warning: boolean
  best_significant: {
    method_id: string
    label: string
    delta: number
    ci_low: number | null
    ci_high: number | null
    q_value: number | null
    scope_used: string
  } | null
}

export interface ResultRun extends Run {
  retries: Run[]
  reduced_values?: Record<string, number>
}

export interface Results {
  experiment_id: string
  metric: { name: string; goal: 'maximize' | 'minimize' } | null
  varying_keys: string[]
  metric_keys: string[]
  reference_method_id: string | null
  has_eval_samples: boolean
  archived_run_count: number
  archived_method_count: number
  hardware_drift: boolean
  gpu_models: string[]
  params: {
    paired: boolean
    test: StatTest
    correction: StatCorrection
    ci_level: number
    reduction: StatReduction
    rope: number | null
    scope: StatScope
    include_archived: boolean
  }
  headline: ResultsHeadline | null
  rows: {
    method_id: string
    label: string
    is_baseline: boolean
    oat_factor: string | null
    carried_from_experiment_id: string | null
    carried_from_experiment_name: string | null
    pinned_seeds: number[]
    available_new_seeds: number[]
    active_run_count: number
    archived_run_count: number
    all_runs_archived: boolean
    drift: MethodDrift
    progress: Partial<Record<Status, number>>
    varying_kwargs: Config
    resolved_kwargs: Config
    metrics: Record<string, MetricStats>
    comparisons: Record<string, MethodComparison>
    runs: ResultRun[]
  }[]
}
