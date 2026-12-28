import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { refresh, useResource } from '../api/live'
import type { DevRun } from '../api/types'
import { Badge, Empty, Load, Properties, Tabs, Title } from '../components/Common'
import { Charts } from '../components/Charts'
import { Icon } from '../components/Icon'
import { number, time } from '../format'
import { devPath, Link, navigate, projectPath } from '../router'

function lifetime(run: DevRun, now: number) {
  if (run.pinned) return 'Pinned'
  if (!run.expires_at) return 'No expiry'
  const minutes = (Date.parse(run.expires_at) - now) / 60000
  if (minutes <= 0) return 'Expired'
  return 'Expires in ' + (minutes >= 1440 ? Math.ceil(minutes / 1440) + 'd'
    : minutes >= 60 ? Math.ceil(minutes / 60) + 'h' : Math.ceil(minutes) + 'm')
}

function useNow() {
  const [now, set] = useState(Date.now)
  useEffect(() => {
    const interval = setInterval(() => set(Date.now()), 60000)
    return () => clearInterval(interval)
  }, [])
  return now
}

function useAction() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function execute(action: () => Promise<unknown>) {
    setBusy(true)
    setError('')
    try {
      await action()
      refresh([{ type: 'dev_updated' }])
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }
  return { busy, error, execute }
}
function Actions({ run, now, back }: { run: DevRun; now: number; back?: string }) {
  const { busy, error, execute } = useAction()
  function remove() {
    if (!confirm('Permanently delete “' + (run.name || run.id) + '” and its metrics?')) return
    void execute(async () => {
      await api.deleteDev(run.id)
      if (back) navigate(back, true)
    })
  }
  function toggle() {
    if (run.pinned && run.expires_at && Date.parse(run.expires_at) <= Date.now() &&
        !confirm('This run has expired. Unpinning it will delete it. Continue?')) return
    void execute(() => api.editDev(run.id, { pinned: !run.pinned }))
  }
  return <div className="row actions">
    <small title={run.expires_at ? time(run.expires_at) : undefined}><Icon name="clock" />{lifetime(run, now)}</small>
    <button disabled={busy} aria-pressed={run.pinned} onClick={toggle}><Icon name="pin" />{run.pinned ? 'Unpin' : 'Pin'}</button>
    <button disabled={busy} className="danger" onClick={remove} aria-label="Delete run" title="Delete run"><Icon name="delete" /></button>
    {error && <span role="alert">{error}</span>}
  </div>
}

function BulkClear({ project }: { project?: string }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [scope, setScope] = useState('unpinned')
  const { busy, error, execute } = useAction()
  const [message, setMessage] = useState('')
  return <>
    <small role="status">{message}</small>
    <button onClick={() => { setScope('unpinned'); dialog.current?.showModal() }}><Icon name="delete" />Bulk clear</button>
    <dialog ref={dialog} aria-label="Clear dev runs">
      <h2>Clear dev runs</h2>
      <p>Permanently delete runs and their metrics {project ? 'in ' + project : 'across all projects'}, including matching active runs.</p>
      <select aria-label="Runs to clear" value={scope} onChange={e => setScope(e.target.value)}>
        <option value="unpinned">Unpinned runs only</option>
        <option value="expired">Expired unpinned runs only</option>
        <option value="all">All runs, including pinned</option>
      </select>
      {error && <p role="alert">{error}</p>}
      <footer className="row">
        <button onClick={() => dialog.current?.close()}>Cancel</button>
        <button disabled={busy} className="danger" onClick={() => execute(async () => {
          const { deleted } = await api.clearDev(project ?? null, scope === 'all', scope === 'expired')
          setMessage('Deleted ' + deleted + (deleted === 1 ? ' run' : ' runs'))
          dialog.current?.close()
        })}>Delete runs</button>
      </footer>
    </dialog>
  </>
}

function ProjectFilter({ project }: { project?: string }) {
  const projects = useResource(api.projects())
  return <label>Project
    <select aria-label="Project" value={project ?? ''} onChange={e => navigate('/dev' + (e.target.value ? '?project=' + encodeURIComponent(e.target.value) : ''))}>
      <option value="">All projects</option>
      {projects.data?.projects.map(p => <option key={p.name}>{p.name}</option>)}
    </select>
  </label>
}
export function DevList({ project, global }: { project?: string; global?: boolean }) {
  const resource = useResource(api.devRuns({ project }))
  const now = useNow()
  return <>
    <div className="row list-controls">
      {global && <ProjectFilter project={project} />}
      <div className="row"><BulkClear key={project} project={project} /></div>
    </div>
    <Load resource={resource}>{({ dev_runs }) => dev_runs.length ?
      <div className="list panel">{dev_runs.map(run => <article className="item dev" key={run.id}>
        <Link href={devPath(run.id)}>
          {global && <small>{run.project ?? 'No project'}</small>}
          <h3>{run.name || run.id}</h3>
          <code>{run.command?.join(' ')}</code>
        </Link>
        <Badge status={run.status} />
        <Actions run={run} now={now} />
      </article>)}</div> : <Empty>No dev runs here yet</Empty>}</Load>
  </>
}
export function DevPage({ project }: { project?: string }) {
  return <><Title name="Dev / Debug" /><DevList global project={project} /></>
}
export function DevDetailPage({ id, tab }: { id: string; tab: string | null }) {
  const resource = useResource(api.dev(id))
  const now = useNow()
  return <Load resource={resource}>{run => {
    const back = run.project ? projectPath(run.project) + '?tab=dev' : '/dev'
    return <>
      <Link className="crumb" href={back}>{run.project && run.project + ' / '}Dev / Debug</Link>
      <Title name={run.name || id} actions={<Actions run={run} now={now} back={back} />}><Badge status={run.status} /></Title>
      {run.eval_stats && Object.keys(run.eval_stats).length > 0 && (
        <section className="panel dev-evals row">
          <h4>Eval CIs (95%)</h4>
          {Object.entries(run.eval_stats).map(([k, s]) => s && (
            <span key={k} className="cluster-pill">
              {k}: <b>{number(s.mean)}</b>
              {s.ci_low != null && s.ci_high != null && ` [${number(s.ci_low)}, ${number(s.ci_high)}]`}
              {` (N=${s.n_items}, ${s.method})`}
            </span>
          ))}
        </section>
      )}
      <Tabs active={tab || 'curves'} tabs={[
        ['curves', 'Curves', 'curves'], ['system', 'System & Profiling', 'chip'], ['details', 'Config & Errors', 'spec'],
      ]} />
      {tab === 'details' ? <>
        <div className="details">
          <Properties title="Execution" values={{ command: run.command?.join(' '), started: time(run.started_at),
            finished: run.finished_at && time(run.finished_at), exit_code: run.exit_code }} />
          <Properties title="Config" values={run.config} />
          <Properties title="Provenance" values={run.provenance} />
        </div>
        <h2>Stderr & traceback</h2>
        {run.stderr_tail ? <pre className="panel">{run.stderr_tail}</pre> : <Empty>No stderr captured</Empty>}
      </> : <Charts id={id} system={tab === 'system'} />}
    </>
  }}</Load>
}
