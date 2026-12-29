import type { Endpoint } from './live'
import type { DevMetrics, ExperimentMetrics, ExperimentQuery, Query } from './metrics'
import type {
  ActiveExperimentsResponse,
  ActiveRuns,
  CodeDiffSummary,
  DevDetail,
  DevRun,
  Experiment,
  ExperimentSummary,
  HypothesisStatus,
  Project,
  ProjectDetail,
  ProjectMethod,
  RegisteredCluster,
  Results,
  ResultsQuery,
  Run,
  Sweep,
} from './types'
import { devPath, experimentPath, projectPath } from '../router'

const root = '/api/v1'
async function request<T>(url: string, init: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'Request failed (' + response.status + ')')
  }
  return response.status === 204 ? undefined as T : response.json()
}
function get<T>(path: string, params?: object, scope?: Endpoint<T>['scope']): Endpoint<T> {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params ?? {})) {
    if (value != null) query.set(key, String(value))
  }
  const url = root + path + (query.size ? '?' + query : '')
  return { url, scope, read: signal => request<T>(url, { signal }) }
}
function post<T>(path: string, body: object, method = 'POST') {
  return request<T>(root + path, {
    method, body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' },
  })
}

interface Created {
  experiment_id: string
  project: string
  name: string
  hypothesis: string | null
  sweep_method: Sweep
  method_count: number
  run_count: number
  queued_run_count: number
  reused_run_count: number
  varying_keys: string[]
}
export const api = {
  health: () => get<{ ok: boolean; role: 'ui'; version: string }>('/health'),
  projects: () => get<{ projects: Project[] }>('/projects'),
  project: (name: string) => get<ProjectDetail>(projectPath(name), undefined, { project: name }),
  projectMethods: (name: string, params?: { entrypoint?: string; experiment_id?: string }) =>
    get<{ methods: ProjectMethod[] }>(projectPath(name) + '/methods', params, { project: name }),
  experiment: (id: string) => get<Experiment>(experimentPath(id), undefined, { experiment_id: id }),
  editExperiment: (id: string, patch: { hypothesis?: string | null; hypothesis_status?: HypothesisStatus | null }) =>
    post<ExperimentSummary>(experimentPath(id), patch, 'PATCH'),
  create: (raw_yaml: string) => post<Created>('/experiments', { raw_yaml }),
  attachMethod: (
    experimentId: string,
    body: { method_id: string; is_baseline?: boolean; label?: string | null; seeds?: number[] },
  ) => post<{ experiment_id: string; method_id: string; pinned_seeds: number[]; queued_run_count: number; reused_run_count: number }>(
    experimentPath(experimentId) + '/methods',
    body,
  ),
  syncMethodSeeds: (experimentId: string, methodId: string, seeds?: number[]) =>
    post<{ experiment_id: string; method_id: string; pulled_seeds: number[] }>(
      experimentPath(experimentId) + '/methods/' + encodeURIComponent(methodId) + '/sync-seeds',
      seeds ? { seeds } : {},
    ),
  reviewMethodDrift: (experimentId: string, methodId: string, reviewed: boolean) =>
    post<{ experiment_id: string; method_id: string; reviewed: boolean; diff_ids: string[] }>(
      experimentPath(experimentId) + '/methods/' + encodeURIComponent(methodId) + '/drift/review',
      { reviewed },
    ),
  diff: (diffId: string) => request<CodeDiffSummary>(root + '/diffs/' + encodeURIComponent(diffId), {}),
  blob: (sha256: string) => request<{ sha256: string; content: string }>(root + '/blobs/' + encodeURIComponent(sha256), {}),
  archiveRun: (runId: string, archived: boolean) =>
    post<Run>('/runs/' + encodeURIComponent(runId), { archived }, 'PATCH'),
  archiveMethodRuns: (
    methodId: string,
    body: { archived: boolean; experiment_id?: string; seeds?: number[] },
  ) => post<{ method_id: string; archived: boolean; updated_count: number }>(
    '/methods/' + encodeURIComponent(methodId) + '/runs/archive',
    body,
  ),
  metrics: (id: string, query: ExperimentQuery) => get<ExperimentMetrics>(experimentPath(id) + '/metrics', query, { experiment_id: id }),
  results: (id: string, query?: ResultsQuery) => get<Results>(experimentPath(id) + '/results', query, { experiment_id: id }),
  csv: (id: string, query?: ResultsQuery) => {
    const qs = new URLSearchParams()
    for (const [key, value] of Object.entries(query ?? {})) {
      if (value != null) qs.set(key, String(value))
    }
    return root + experimentPath(id) + '/results.csv' + (qs.size ? '?' + qs : '')
  },
  export: (id: string) => get<Pick<Created, 'experiment_id' | 'name' | 'project' | 'varying_keys'> &
    { rows: Record<string, unknown>[] }>(experimentPath(id) + '/export'),
  active: () => get<ActiveRuns>('/active'),
  activeExperiments: (params?: { recent_hours?: number; cluster?: string }) =>
    get<ActiveExperimentsResponse>('/active/experiments', params, { clusters: true }),
  clusters: () => get<{ clusters: RegisteredCluster[] }>('/clusters', undefined, { clusters: true }),
  registerCluster: (body: { name: string; health_url?: string | null; poll_interval_seconds?: number }) =>
    post<RegisteredCluster>('/clusters', body),
  editCluster: (name: string, patch: { health_url?: string | null; poll_interval_seconds?: number }) =>
    post<RegisteredCluster>('/clusters/' + encodeURIComponent(name), patch, 'PATCH'),
  deleteCluster: (name: string) =>
    request<{ deleted: number }>(root + '/clusters/' + encodeURIComponent(name), { method: 'DELETE' }),
  pingClusters: (body?: { name?: string | null; recent_hours?: number }) =>
    post<ActiveExperimentsResponse & { checked: string[] }>('/clusters/ping', body ?? {}),
  devRuns: (params: { project?: string; status?: DevRun['status']; include_expired?: boolean }) =>
    get<{ dev_runs: DevRun[] }>('/dev', params, { project: params.project }),
  dev: (id: string) => get<DevDetail>(devPath(id), undefined, { dev_run_id: id }),
  devMetrics: (id: string, query: Query) => get<DevMetrics>(devPath(id) + '/metrics', query, { dev_run_id: id }),
  editDev: (id: string, patch: { pinned?: boolean; name?: string }) => post<DevRun>(devPath(id), patch, 'PATCH'),
  deleteDev: (id: string) => request<{ deleted: number }>(root + devPath(id), { method: 'DELETE' }),
  clearDev: (project: string | null, include_pinned: boolean, expired_only: boolean) =>
    post<{ deleted: number }>('/dev/clear', { project, include_pinned, expired_only }),
}
