import { Fragment, useState } from 'react'
import { api } from '../api/client'
import { useResource } from '../api/live'
import type { Experiment, Results } from '../api/types'
import { Badge, Empty, Load, Objective, Progress, Properties, Tabs, Title } from '../components/Common'
import { Charts } from '../components/Charts'
import { HypothesisBanner } from '../components/Hypothesis'
import { Icon } from '../components/Icon'
import { useColorAt } from '../appearance'
import { display, number } from '../format'
import { Link, projectPath } from '../router'

type Result = Results['rows'][number]

function summary(row: Result, key: string, objective: string | undefined, median: boolean) {
  if (!median) return row.metrics[key]?.mean
  const values = row.trials.filter(trial => trial.status === 'completed')
    .map(t => key === objective ? t.objective_value ?? t.summary[key] : t.summary[key])
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v)).sort((a, b) => a - b)
  if (!values.length) return undefined
  const i = Math.floor(values.length / 2)
  return values.length % 2 ? values[i] : (values[i - 1] + values[i]) / 2
}

function Breakdown({ row, target }: { row: Result; target?: string }) {
  return <table className="breakdown">
    <thead><tr>{['Seed', 'Attempt', 'Status', 'Exit code', target || 'Objective'].map((name, i) => <th key={i}>{name}</th>)}</tr></thead>
    <tbody>{row.trials.flatMap(trial => {
      const attempts = trial.attempts.length ? trial.attempts : [null]
      return attempts.map(a => {
        const latest = a?.id === trial.latest_attempt_id
        const value = (latest ? trial.objective_value : null) ?? (target && a ? a.summary[target] : undefined)
        return <tr key={a?.id || trial.id}>
          <td>{trial.seed}</td><td>{a ? '#' + a.attempt_number : '—'}</td>
          <td><Badge status={a?.status ?? trial.status} /></td>
          <td>{a?.exit_code ?? '—'}</td><td>{typeof value === 'number' ? number(value) : '—'}</td>
        </tr>
      })
    })}</tbody>
  </table>
}
function ResultsTable({ exp }: { exp: Experiment }) {
  const colorAt = useColorAt()
  const resource = useResource(api.results(exp.id))
  const [median, setMedian] = useState(false)
  const [expanded, setExpanded] = useState(new Set<string>())
  const target = exp.metric?.name
  function toggle(id: string) {
    const next = new Set(expanded)
    if (!next.delete(id)) next.add(id)
    setExpanded(next)
  }
  return <>
    <div className="row list-controls">
      <label>Seeds<select value={median ? 'median' : 'mean'} onChange={e => setMedian(e.target.value === 'median')}>
        <option value="mean">Mean ± Std</option><option value="median">Median</option>
      </select></label>
      <a className="button" href={api.csv(exp.id)} download><Icon name="download" />Download CSV</a>
    </div>
    <Load resource={resource}>{({ rows, varying_keys, metric_keys }) => {
      const values = rows.map(row => metric_keys.map(k => summary(row, k, target, median)))
      const objectives = target ? values.map(v => v[metric_keys.indexOf(target)]).filter((v): v is number => v != null) : []
      const best = exp.metric?.goal === 'minimize' ? Math.min(...objectives) : Math.max(...objectives)
      return <div className="panel results"><table>
        <thead><tr><th>Arm</th>
          {varying_keys.map(k => <th key={k}>{k}</th>)}
          {metric_keys.map(k => <th key={k}>{k} {k === target && (exp.metric?.goal === 'minimize' ? '↓' : '↑')}</th>)}
        </tr></thead>
        <tbody>{rows.map((row, i) => {
          const open = expanded.has(row.arm_id)
          return <Fragment key={row.arm_id}>
            <tr className="result" onClick={() => toggle(row.arm_id)}>
              <td><button aria-expanded={open}><Icon name="chevron" /><i style={{ backgroundColor: colorAt(i) }} />
                {row.is_baseline ? 'Baseline' : '#' + (i + 1)}
              </button></td>
              {varying_keys.map(k => <td key={k}>{display(row.varying_kwargs[k])}</td>)}
              {metric_keys.map((k, j) => <td key={k} className={k === target && values[i][j] === best ? 'best' : ''}>
                {number(values[i][j])}{!median && row.metrics[k] && <small> ± {number(row.metrics[k].std)}</small>}
              </td>)}
            </tr>
            {open && <tr><td className="expanded" colSpan={1 + varying_keys.length + metric_keys.length}>
              <Breakdown row={row} target={target} />
            </td></tr>}
          </Fragment>
        })}</tbody>
      </table></div>
    }}</Load>
  </>
}

function Spec({ exp }: { exp: Experiment }) {
  const [copy, setCopy] = useState('Copy')
  const fixed = Object.fromEntries(Object.entries(exp.base_kwargs).filter(([key]) => !exp.varying_keys.includes(key)))
  const trials = new Map(exp.trials.map(t => [t.id, t]))
  const failures = exp.attempts.filter(a => ['oom', 'failed', 'preempted'].includes(a.status))
  async function copySpec() {
    try {
      await navigator.clipboard.writeText(exp.raw_yaml)
      setCopy('Copied')
    } catch {
      setCopy('Select YAML to copy')
      const range = document.createRange()
      range.selectNodeContents(document.getElementById('yaml')!)
      window.getSelection()?.removeAllRanges()
      window.getSelection()?.addRange(range)
    }
    window.setTimeout(() => setCopy('Copy'), 2500)
  }
  return <>
    <div className="details">
      <section className="panel yaml">
        <header><h3>Experiment YAML</h3><button onClick={copySpec}><Icon name="copy" />{copy}</button></header>
        <pre id="yaml">{exp.raw_yaml}</pre>
      </section>
      <div className="stack">
        <Properties title="Fixed baseline kwargs" values={fixed} />
        <Properties title="Experiment provenance" values={exp.provenance} />
      </div>
    </div>
    <h2>Failed & preempted attempts <small>{failures.length}</small></h2>
    {failures.length ? failures.map(a => {
      const trial = trials.get(a.trial_id)!
      return <details className="panel failure" key={a.id}>
        <summary><Icon name="chevron" /><Badge status={a.status} />
          Trial {trial.trial_index} · Seed {trial.seed} · Attempt #{a.attempt_number} · Exit {a.exit_code ?? '—'}
        </summary>
        <pre>{a.stderr_tail || 'No stderr captured'}</pre>
      </details>
    }) : <Empty>No failed or preempted attempts</Empty>}
    {!!exp.attempts.length && <details className="panel attempts">
      <summary><Icon name="chevron" />Attempt provenance <small>{exp.attempts.length}</small></summary>
      <div className="details">{exp.attempts.map(a =>
        <Properties key={a.id} title={'Trial ' + trials.get(a.trial_id)?.trial_index + ' · Attempt #' + a.attempt_number}
          values={{ worker: a.worker_id, ...a.provenance }} />)}</div>
    </details>}
  </>
}
export function ExperimentPage({ id, tab, focus }: { id: string; tab: string | null; focus: string | null }) {
  const resource = useResource(api.experiment(id))
  return <Load resource={resource}>{exp => <>
    <Link className="crumb" href={projectPath(exp.project)}>{exp.project}</Link>
    <Title name={exp.name} actions={<><Progress exp={exp} /><Objective exp={exp} /></>}>
      <span className="method">{exp.sweep_method}</span><Badge status={exp.status} />
    </Title>
    <HypothesisBanner exp={exp} />
    <Tabs active={tab || 'curves'} tabs={[
      ['curves', 'Curves', 'curves'], ['results', 'Results Table', 'table'],
      ['system', 'System & Profiling', 'chip'], ['spec', 'Spec & Errors', 'spec'],
    ]} />
    {tab === 'results' ? <ResultsTable exp={exp} /> : tab === 'spec' ? <Spec exp={exp} /> :
      <Charts exp={exp} id={id} system={tab === 'system'} focus={focus} />}
  </>}</Load>
}
