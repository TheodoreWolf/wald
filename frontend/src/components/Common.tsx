import { useEffect, type ReactNode } from 'react'
import type { Resource } from '../api/live'
import type { ExperimentSummary, Status } from '../api/types'
import { display, number } from '../format'
import { Link } from '../router'
import { Icon, type SymbolName } from './Icon'

export function Load<T>({ resource, children }: { resource: Resource<T>; children: (data: T) => ReactNode }) {
  const { data, error, retry } = resource
  return <>
    {error && <div className="error" role="alert">{error}<button onClick={retry}>Retry</button></div>}
    {data ? children(data) : !error && <div className="empty" role="status">Loading…</div>}
  </>
}
export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty panel">{children}</div>
}
export function Badge({ status }: { status: Status }) {
  return <span className={'status ' + status}><i />{status === 'oom' ? 'OOM' : status}</span>
}
export function Title({ name, children, actions }: { name: string; children?: ReactNode; actions?: ReactNode }) {
  useEffect(() => { document.title = name + ' · wald' }, [name])
  return <div className="title">
    <div className="row"><h1>{name}</h1>{children}</div>
    {actions && <div className="row">{actions}</div>}
  </div>
}
export function Tabs({ active, tabs }: {
  active: string
  tabs: [string, string, SymbolName, number?][]
}) {
  return <nav className="tabs">{tabs.map(([key, label, icon, count]) =>
    <Link key={key} aria-current={key === active ? 'page' : undefined} href={'?tab=' + key}>
      <Icon name={icon} />{label}{count != null && <small>{count}</small>}
    </Link>)}</nav>
}
export function Progress({ exp }: { exp: Pick<ExperimentSummary, 'progress' | 'trial_count'> }) {
  const { completed, running, failed } = exp.progress
  const width = (n: number) => (n * 100 / (exp.trial_count || 1)) + '%'
  return <div className="progress">
    <div className="bar">
      <i style={{ width: width(completed) }} /><i style={{ width: width(running) }} /><i style={{ width: width(failed) }} />
    </div>
    <small>{completed} done · {running} running · {failed} failed</small>
  </div>
}
export function Objective({ exp }: { exp: Pick<ExperimentSummary, 'metric' | 'best_metric'> }) {
  return <div className="objective">{exp.metric && <>
    <small>Best {exp.metric.name} {exp.metric.goal === 'maximize' ? '↑' : '↓'}</small>
    <b>{number(exp.best_metric)}</b>
  </>}</div>
}
export function Properties({ title, values }: { title: string; values: object }) {
  return <section className="panel properties"><h3>{title}</h3>
    {Object.keys(values).length ? <table><tbody>{Object.entries(values).map(([k, v]) =>
      <tr key={k}><th>{k}</th><td>{display(v)}</td></tr>)}</tbody></table> : <p>No values recorded</p>}
  </section>
}
