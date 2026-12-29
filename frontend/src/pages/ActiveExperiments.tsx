import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { refresh, useResource } from '../api/live'
import type {
  ActiveDevItem,
  ActiveExperimentItem,
  ActiveRunItem,
  ClusterOverview,
  ClusterStatus,
  EtaSource,
} from '../api/types'
import { Badge, Empty, Load, Objective, Progress, Title } from '../components/Common'
import { Icon } from '../components/Icon'
import { duration, number, relative, time } from '../format'
import { devPath, experimentPath, Link, projectPath } from '../router'

const CLUSTER_LABEL: Record<ClusterStatus, string> = {
  active: 'Active',
  idle: 'Idle',
  unreachable: 'Unreachable',
  never_seen: 'Never seen',
}

const ETA_SOURCE_LABEL: Record<EtaSource, string> = {
  steps: 'step rate',
  progress: 'progress',
  trial_avg: 'run avg',
  mixed: 'steps + run avg',
}

function useNow(ms = 15000) {
  const [now, set] = useState(Date.now)
  useEffect(() => {
    const id = window.setInterval(() => set(Date.now()), ms)
    return () => window.clearInterval(id)
  }, [ms])
  return now
}

function formatStep(step: number) {
  return Number.isInteger(step) ? step.toLocaleString() : number(step)
}

function ClusterDialog({
  open,
  editing,
  onClose,
  onSaved,
}: {
  open: boolean
  editing: { name: string; health_url: string | null; poll_interval_seconds: number; isNew: boolean } | null
  onClose: () => void
  onSaved: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [name, setName] = useState('')
  const [healthUrl, setHealthUrl] = useState('')
  const [pollInterval, setPollInterval] = useState('120')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (open) {
      setName(editing?.name ?? '')
      setHealthUrl(editing?.health_url ?? '')
      setPollInterval(String(editing?.poll_interval_seconds ?? 120))
      setError('')
      if (!dialog.open) dialog.showModal()
    } else if (dialog.open) {
      dialog.close()
    }
  }, [open, editing])

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    const seconds = Number(pollInterval)
    if (!Number.isInteger(seconds) || seconds < 10 || seconds > 86400) {
      setError('Poll interval must be an integer between 10 and 86400 seconds.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const cleanedUrl = healthUrl.trim() || null
      if (editing && !editing.isNew) {
        await api.editCluster(editing.name, {
          health_url: cleanedUrl,
          poll_interval_seconds: seconds,
        })
      } else {
        await api.registerCluster({
          name: name.trim(),
          health_url: cleanedUrl,
          poll_interval_seconds: seconds,
        })
      }
      refresh([{ type: 'clusters_updated' }])
      onSaved()
      onClose()
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err))
    } finally {
      setBusy(false)
    }
  }

  const isEdit = Boolean(editing && !editing.isNew)

  return (
    <dialog ref={ref} aria-label={isEdit ? 'Edit cluster' : 'Register cluster'} onCancel={onClose}>
      <h2>{isEdit ? 'Edit cluster' : 'Register cluster'}</h2>
      <p>
        Track runs reporting <code>WALD_CLUSTER</code> or <code>SLURM_CLUSTER_NAME</code>. Add an optional
        HTTP(S) health URL to probe reachability alongside DB telemetry.
      </p>
      <form className="cluster-form" onSubmit={submit}>
        <label className="field">
          <span>Cluster name</span>
          <input
            type="text"
            required
            disabled={isEdit || busy}
            placeholder="e.g. slurm-gpu, h100-cluster, prod-a"
            value={name}
            onChange={e => setName(e.target.value)}
          />
        </label>
        <label className="field">
          <span>HTTPS health URL (optional)</span>
          <input
            type="url"
            disabled={busy}
            placeholder="Leave blank for DB telemetry only"
            value={healthUrl}
            onChange={e => setHealthUrl(e.target.value)}
          />
        </label>
        <label className="field">
          <span>Background poll interval (seconds)</span>
          <input
            type="number"
            min={10}
            max={86400}
            step={10}
            required
            disabled={busy}
            value={pollInterval}
            onChange={e => setPollInterval(e.target.value)}
          />
        </label>
        {error && <p role="alert">{error}</p>}
        <footer className="row">
          <button type="button" disabled={busy} onClick={onClose}>Cancel</button>
          <button type="submit" disabled={busy || !name.trim()}>
            {busy ? 'Saving…' : isEdit ? 'Save changes' : 'Register'}
          </button>
        </footer>
      </form>
    </dialog>
  )
}

function ClusterCard({
  cluster,
  selected,
  now,
  pinging,
  onSelect,
  onPing,
  onRegister,
  onEdit,
  onDelete,
}: {
  cluster: ClusterOverview
  selected: boolean
  now: number
  pinging: boolean
  onSelect: () => void
  onPing: () => void
  onRegister: () => void
  onEdit: () => void
  onDelete: () => void
}) {
  const running = cluster.running_runs + cluster.running_dev_runs
  const recent = cluster.recently_finished_runs + cluster.recently_finished_dev_runs

  return (
    <article
      className={'panel cluster-card ' + cluster.status + (selected ? ' selected' : '')}
      onClick={onSelect}
    >
      <header className="cluster-head">
        <div className="row cluster-title">
          <Icon name="server" size={16} />
          <h3>{cluster.name}</h3>
          {!cluster.registered && <span className="tag">unregistered</span>}
        </div>
        <span className={'status cluster-' + cluster.status}>
          <i />
          {CLUSTER_LABEL[cluster.status]}
        </span>
      </header>

      <div className="cluster-counts">
        <div><b>{running}</b>Running</div>
        <div><b>{recent}</b>Finished</div>
        <div className={cluster.recently_failed_count ? 'has-fail' : ''}>
          <b>{cluster.recently_failed_count}</b>Failed
        </div>
      </div>

      {(cluster.hosts.length > 0 || cluster.gpu_models.length > 0) && (
        <div className="cluster-hw">
          {cluster.gpu_models.length > 0 && <code>{cluster.gpu_models.join(', ')}</code>}
          {cluster.hosts.length > 0 && (
            <small title={cluster.hosts.join(', ')}>
              {cluster.hosts.length === 1 ? cluster.hosts[0] : `${cluster.hosts.length} hosts`}
            </small>
          )}
        </div>
      )}

      <div className="cluster-exps">
        {cluster.experiments.length ? (
          cluster.experiments.slice(0, 4).map(exp => (
            <Link
              key={exp.experiment_id}
              className="cluster-exp-row"
              href={experimentPath(exp.experiment_id)}
              onClick={e => e.stopPropagation()}
            >
              <span className="cluster-exp-name" title={`${exp.project} / ${exp.experiment_name}`}>
                {exp.experiment_name}
              </span>
              <span className="cluster-exp-meta">
                {exp.running > 0 && <b className="running-count">{exp.running} run</b>}
                {exp.recently_finished_runs > 0 && (
                  <small className="done-count">{exp.recently_finished_runs} done</small>
                )}
                {exp.eta_seconds != null && !exp.recently_finished && (
                  <small className="eta-mini">~{duration(exp.eta_seconds)}</small>
                )}
                {exp.recently_finished && <small className="finished-tag">Finished</small>}
              </span>
            </Link>
          ))
        ) : (
          <p className="cluster-empty">No active or recent experiments</p>
        )}
        {cluster.experiments.length > 4 && (
          <small className="cluster-more">+{cluster.experiments.length - 4} more experiments</small>
        )}
      </div>

      <footer className="cluster-foot" onClick={e => e.stopPropagation()}>
        <div className="cluster-telemetry">
          {cluster.last_error ? (
            <small className="cluster-err" title={cluster.last_error}>{cluster.last_error}</small>
          ) : cluster.health_url ? (
            <small title={cluster.health_url}>
              HTTPS{cluster.latency_ms != null ? ` ${Math.round(cluster.latency_ms)}ms` : ''} · checked {relative(cluster.last_checked_at, now)}
            </small>
          ) : (
            <small>
              Telemetry · {cluster.last_seen_at ? `seen ${relative(cluster.last_seen_at, now)}` : 'no telemetry yet'}
            </small>
          )}
        </div>
        <div className="row cluster-btns">
          {cluster.registered ? (
            <>
              <button type="button" className="mini" disabled={pinging} title="Check cluster now" onClick={onPing}>
                <Icon name="refresh" size={13} />
              </button>
              <button type="button" className="mini" title="Edit cluster" onClick={onEdit}>
                <Icon name="edit" size={13} />
              </button>
              <button type="button" className="mini danger" title="Remove cluster" onClick={onDelete}>
                <Icon name="delete" size={13} />
              </button>
            </>
          ) : (
            <button type="button" className="mini" onClick={onRegister}>
              <Icon name="plus" size={13} />Register
            </button>
          )}
        </div>
      </footer>
    </article>
  )
}

function RunRow({ run, now }: { run: ActiveRunItem; now: number }) {
  const pct = run.progress_fraction != null ? Math.round(run.progress_fraction * 100) : null
  const etaTitle = run.eta_source ? `Estimated from ${ETA_SOURCE_LABEL[run.eta_source]}` : undefined

  return (
    <Link
      className={'item exp-run' + (run.recently_finished ? ' is-finished' : '')}
      href={experimentPath(run.experiment_id) + '?run=' + encodeURIComponent(run.id)}
    >
      <div className="run-id">
        <div className="row run-head">
          <strong>{run.method_label || `Run ${run.run_index}`}</strong>
          <span className="cluster-pill"><Icon name="server" size={11} />{run.cluster}</span>
          {run.host && run.host !== run.cluster && <small>{run.host}</small>}
          {run.gpu_model && <small>{run.gpu_count && run.gpu_count > 1 ? `${run.gpu_count}× ` : ''}{run.gpu_model}</small>}
          {run.slurm_job_id && <code>slurm:{run.slurm_job_id}</code>}
        </div>
        <code>
          Run {run.run_index} · Seed {run.seed}
          {run.retry_number > 1 ? ` · Retry #${run.retry_number}` : ''}
          {run.latest_metric_name && run.latest_metric_value != null
            ? ` · ${run.latest_metric_name}=${number(run.latest_metric_value)}`
            : ''}
        </code>
      </div>

      <div className="run-state">
        <div className="row run-badges">
          <Badge status={run.status} />
          {run.recently_finished && (
            <span className="recent-pill" title={run.finished_at ? time(run.finished_at) : undefined}>
              Recently finished · {relative(run.finished_at, now)}
            </span>
          )}
          {!run.recently_finished && run.health === 'expiring' && (
            <span className="warn-pill">Lease expiring</span>
          )}
        </div>
        {!run.recently_finished && (run.current_step != null || pct != null) && (
          <div className="run-progress">
            {pct != null && (
              <div className="mini-bar"><i style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} /></div>
            )}
            <small>
              {run.current_step != null && (
                <>Step {formatStep(run.current_step)}{run.total_steps != null ? ` / ${formatStep(run.total_steps)}` : ''}</>
              )}
              {pct != null ? `${run.current_step != null ? ' · ' : ''}${pct}%` : ''}
              {run.steps_per_sec != null ? ` · ${number(run.steps_per_sec)}/s` : ''}
            </small>
          </div>
        )}
      </div>

      <div className="run-timing">
        {run.recently_finished ? (
          <>
            <b className="done-eta">Finished {relative(run.finished_at, now)}</b>
            <small>
              Duration {duration(run.duration_seconds)}
              {run.exit_code != null && run.exit_code !== 0 ? ` · exit ${run.exit_code}` : ''}
            </small>
          </>
        ) : (
          <>
            <b className={'eta-val' + (run.eta_overtime_seconds ? ' overtime' : '')} title={etaTitle}>
              {run.eta_overtime_seconds
                ? `Over avg (+${duration(run.eta_overtime_seconds)})`
                : run.eta_seconds != null
                  ? `~${duration(run.eta_seconds)} left`
                  : 'Estimating…'}
            </b>
            <small>
              Elapsed {duration(run.elapsed_seconds)}
              {run.last_activity_at ? ` · beat ${relative(run.last_activity_at, now)}` : ''}
            </small>
          </>
        )}
      </div>
      <Icon name="curves" />
    </Link>
  )
}

function ExperimentCard({
  exp,
  now,
  defaultExpanded,
}: {
  exp: ActiveExperimentItem
  now: number
  defaultExpanded?: boolean
}) {
  const etaTitle = exp.eta_source ? `Estimated from ${ETA_SOURCE_LABEL[exp.eta_source]}` : undefined
  const activeCount = exp.runs.filter(r => !r.recently_finished).length
  const recentCount = exp.runs.filter(r => r.recently_finished).length

  return (
    <section className={'panel active-exp' + (exp.recently_finished ? ' is-finished' : '')}>
      <header className="active-exp-head">
        <div className="active-exp-title">
          <div className="row exp-crumbs">
            <Link className="project-tag" href={projectPath(exp.project)}>{exp.project}</Link>
            <span className="method">{exp.sweep_method}</span>
            {exp.clusters.map(c => (
              <span key={c.name} className="cluster-pill">
                <Icon name="server" size={11} />
                {c.name}
                {c.running > 0 ? ` (${c.running})` : c.completed + c.failed > 0 ? ` (${c.completed + c.failed} done)` : ''}
              </span>
            ))}
          </div>
          <div className="row">
            <Link className="exp-link" href={experimentPath(exp.id)}>
              <h3>{exp.name}</h3>
            </Link>
            <Badge status={exp.status} />
            {exp.recently_finished && (
              <span className="recent-pill" title={exp.finished_at ? time(exp.finished_at) : undefined}>
                Recently finished · {relative(exp.finished_at, now)}
              </span>
            )}
          </div>
        </div>

        <div className="active-exp-metrics">
          <Progress exp={exp} />
          <Objective exp={exp} />
          <div className="eta-box" title={etaTitle}>
            <small>{exp.recently_finished ? 'Completed' : 'Estimated left'}</small>
            {exp.recently_finished ? (
              <b className="done-eta">{relative(exp.finished_at, now)}</b>
            ) : exp.eta_seconds != null ? (
              <b>
                ~{duration(exp.eta_seconds)}
                {exp.eta_source && <span className="eta-src">{ETA_SOURCE_LABEL[exp.eta_source]}</span>}
              </b>
            ) : exp.progress.running > 0 ? (
              <b className="muted-eta">Estimating…</b>
            ) : (
              <b className="muted-eta">Waiting for workers</b>
            )}
          </div>
        </div>
      </header>

      {exp.runs.length > 0 && (
        exp.recently_finished ? (
          <details className="finished-runs" open={defaultExpanded}>
            <summary>
              <Icon name="chevron" />
              Recently finished runs <small>{exp.runs.length}</small>
            </summary>
            <div className="exp-runs">{exp.runs.map(r => <RunRow key={r.id} run={r} now={now} />)}</div>
          </details>
        ) : (
          <div className="exp-runs">
            {activeCount > 0 && recentCount > 0 && (
              <div className="runs-banner">
                <small>{activeCount} running · {recentCount} recently finished</small>
              </div>
            )}
            {exp.runs.map(r => <RunRow key={r.id} run={r} now={now} />)}
          </div>
        )
      )}
    </section>
  )
}

function DevRow({ run, now }: { run: ActiveDevItem; now: number }) {
  return (
    <Link className={'item active-run' + (run.recently_finished ? ' is-finished' : '')} href={devPath(run.id)}>
      <div>
        <div className="row run-head">
          <small>{run.project ?? 'No project'}</small>
          <span className="cluster-pill"><Icon name="server" size={11} />{run.cluster}</span>
          {run.gpu_model && <small>{run.gpu_model}</small>}
          <Badge status={run.status} />
          {run.recently_finished && (
            <span className="recent-pill">Recently finished · {relative(run.finished_at, now)}</span>
          )}
        </div>
        <h3>{run.name || run.id}</h3>
        {!!run.command?.length && <code>{run.command.join(' ')}</code>}
      </div>
      <div className="run-timing">
        {run.recently_finished ? (
          <>
            <b className="done-eta">Finished {relative(run.finished_at, now)}</b>
            <small>Duration {duration(run.duration_seconds)}</small>
          </>
        ) : (
          <>
            <b className="eta-val">
              {run.eta_seconds != null ? `~${duration(run.eta_seconds)} left` : `Elapsed ${duration(run.elapsed_seconds)}`}
            </b>
            <small>Started {relative(run.started_at, now)}</small>
          </>
        )}
      </div>
      <Icon name="curves" />
    </Link>
  )
}

export function ActiveExperimentsPage() {
  const [recentHours, setRecentHours] = useState(24)
  const [selectedCluster, setSelectedCluster] = useState<string | null>(null)
  const [pinging, setPinging] = useState<string | null>(null)
  const [actionError, setActionError] = useState('')
  const [dialogOpen, setDialogOpen] = useState(false)
  const [editing, setEditing] = useState<{
    name: string
    health_url: string | null
    poll_interval_seconds: number
    isNew: boolean
  } | null>(null)

  const resource = useResource(api.activeExperiments({ recent_hours: recentHours }), true)
  const now = useNow(15000)

  async function handlePing(clusterName?: string) {
    setPinging(clusterName ?? '__all__')
    setActionError('')
    try {
      await api.pingClusters({ name: clusterName ?? null, recent_hours: recentHours })
      refresh([{ type: 'clusters_updated' }])
      resource.retry()
    } catch (err) {
      setActionError(String(err instanceof Error ? err.message : err))
    } finally {
      setPinging(null)
    }
  }

  async function handleDelete(name: string) {
    if (!confirm(`Remove registered cluster “${name}”? Historical run telemetry is kept.`)) return
    setActionError('')
    try {
      await api.deleteCluster(name)
      if (selectedCluster?.toLowerCase() === name.toLowerCase()) setSelectedCluster(null)
      refresh([{ type: 'clusters_updated' }])
      resource.retry()
    } catch (err) {
      setActionError(String(err instanceof Error ? err.message : err))
    }
  }

  function openNew(prefillName = '') {
    setEditing(prefillName ? { name: prefillName, health_url: null, poll_interval_seconds: 120, isNew: true } : null)
    setDialogOpen(true)
  }

  function openEdit(c: ClusterOverview) {
    setEditing({
      name: c.name,
      health_url: c.health_url,
      poll_interval_seconds: c.poll_interval_seconds ?? 120,
      isNew: false,
    })
    setDialogOpen(true)
  }

  return <>
    <Title
      name="Active Experiments"
      actions={
        <>
          <label>
            Recent
            <select
              aria-label="Recently finished window"
              value={recentHours}
              onChange={e => setRecentHours(Number(e.target.value))}
            >
              <option value={1}>Last 1h</option>
              <option value={6}>Last 6h</option>
              <option value={24}>Last 24h</option>
              <option value={72}>Last 3d</option>
              <option value={168}>Last 7d</option>
            </select>
          </label>
          <button type="button" disabled={pinging !== null} onClick={() => void handlePing()}>
            <Icon name="refresh" />{pinging === '__all__' ? 'Checking…' : 'Ping clusters'}
          </button>
          <button type="button" onClick={() => openNew()}>
            <Icon name="plus" />Register cluster
          </button>
        </>
      }
    >
      {resource.data && (
        <small>
          {resource.data.summary.running_experiments} active · {resource.data.summary.recently_finished_experiments} recent
        </small>
      )}
    </Title>

    {actionError && <div className="error" role="alert">{actionError}</div>}

    <Load resource={resource}>{data => {
      const clusterKey = selectedCluster?.toLowerCase() ?? null
      const matchesCluster = (cname: string) => !clusterKey || cname.toLowerCase() === clusterKey
      const visibleExperiments = data.experiments
        .map(exp => ({
          ...exp,
          runs: clusterKey ? exp.runs.filter(r => matchesCluster(r.cluster)) : exp.runs,
        }))
        .filter(exp => !clusterKey || exp.runs.length > 0 || exp.clusters.some(c => matchesCluster(c.name)))
      const runningExperiments = visibleExperiments.filter(e => !e.recently_finished)
      const finishedExperiments = visibleExperiments.filter(e => e.recently_finished)
      const visibleDev = clusterKey ? data.dev_runs.filter(d => matchesCluster(d.cluster)) : data.dev_runs

      return <>
        <div className="section-head">
          <h2>
            Clusters <small>{data.clusters.length}</small>
          </h2>
          <div className="row">
            <small>Checked {relative(data.checked_at, now)}</small>
            {selectedCluster && (
              <button type="button" className="mini" onClick={() => setSelectedCluster(null)}>
                <Icon name="close" size={13} />Cluster: {selectedCluster}
              </button>
            )}
          </div>
        </div>

        {data.clusters.length ? (
          <div className="clusters">
            {data.clusters.map(c => (
              <ClusterCard
                key={c.name}
                cluster={c}
                selected={selectedCluster?.toLowerCase() === c.name.toLowerCase()}
                now={now}
                pinging={pinging === '__all__' || pinging === c.name}
                onSelect={() =>
                  setSelectedCluster(prev =>
                    prev?.toLowerCase() === c.name.toLowerCase() ? null : c.name
                  )
                }
                onPing={() => void handlePing(c.name)}
                onRegister={() => openNew(c.name)}
                onEdit={() => openEdit(c)}
                onDelete={() => void handleDelete(c.name)}
              />
            ))}
          </div>
        ) : (
          <Empty>
            No clusters registered or seen yet. Click <strong>Register cluster</strong> or launch runs with{' '}
            <code>WALD_CLUSTER</code> set.
          </Empty>
        )}

        <h2>
          Running Experiments <small>{runningExperiments.length}</small>
        </h2>
        {runningExperiments.length ? (
          <div className="stack">
            {runningExperiments.map(exp => <ExperimentCard key={exp.id} exp={exp} now={now} />)}
          </div>
        ) : (
          <Empty>
            {selectedCluster
              ? `No running experiments on ${selectedCluster}`
              : 'No running experiments right now'}
          </Empty>
        )}

        <h2>
          Recently Finished <small>{finishedExperiments.length}</small>
        </h2>
        {finishedExperiments.length ? (
          <div className="stack">
            {finishedExperiments.map(exp => (
              <ExperimentCard
                key={exp.id}
                exp={exp}
                now={now}
                defaultExpanded={runningExperiments.length === 0}
              />
            ))}
          </div>
        ) : (
          <Empty>
            No experiments finished in the last {recentHours >= 24 ? `${recentHours / 24}d` : `${recentHours}h`}
          </Empty>
        )}

        {visibleDev.length > 0 && <>
          <h2>
            Dev / Debug <small>{visibleDev.length}</small>
          </h2>
          <div className="list panel">
            {visibleDev.map(d => <DevRow key={d.id} run={d} now={now} />)}
          </div>
        </>}
      </>
    }}</Load>

    <ClusterDialog
      open={dialogOpen}
      editing={editing}
      onClose={() => setDialogOpen(false)}
      onSaved={() => resource.retry()}
    />
  </>
}
