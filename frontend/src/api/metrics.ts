export type Axis = 'step' | 'wall_time'
export type Aggregate = 'none' | 'mean_ci' | 'iqm_ci' | 'mean_std' | 'median_iqr'
export interface Query {
  group: 'experiment' | 'system' | 'all'
  keys?: string
  x_axis: Axis
  max_points: number
  ema: number
}
export interface ExperimentQuery extends Query {
  aggregate: Aggregate
  include_failed: boolean
  include_archived?: boolean
  ci_level?: number
  reference_method_id?: string
  paired?: boolean
}
export interface Series {
  id: string
  method_id: string | null
  run_id: string | null
  seed: number | null
  retry_number?: number | null
  archived?: boolean
  label: string
  is_baseline: boolean
  oat_factor: string | null
  n_seeds: number
  n_at_x?: number[]
  paired?: boolean
  x: number[]
  y: (number | null)[]
  y_low: (number | null)[] | null
  y_high: (number | null)[] | null
}
interface Metrics {
  x_axis: Axis
  metric_keys: string[]
  series: Record<string, Series[]>
}
export interface ExperimentMetrics extends Metrics {
  experiment_id: string
  aggregate: Aggregate
  ci_level?: number
  reference_method_id?: string | null
  hardware_drift?: boolean
  gpu_models?: string[]
}
export interface DevMetrics extends Metrics {
  dev_run_id: string
  aggregate: 'none'
}
