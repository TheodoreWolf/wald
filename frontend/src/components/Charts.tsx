import { memo, useCallback, useEffect, useMemo, useState } from 'react'
import type { Experiment, Method, Run } from '../api/types'
import { api } from '../api/client'
import { refresh, type Endpoint, useResource } from '../api/live'
import type { Aggregate, Axis, DevMetrics, ExperimentMetrics, Query, Series } from '../api/metrics'
import { useColorAt } from '../appearance'
import { display, number } from '../format'
import { Empty, Load } from './Common'
import { ContextMenu, type ContextMenuState, type MenuAction } from './ContextMenu'
import { Icon } from './Icon'
import { DriftDialog } from './MethodDialogs'
import { UPlotChart, type Line } from './UPlotChart'

const groups = ['GPU Compute & Memory Bandwidth', 'GPU VRAM, Power, Thermal & PCIe', 'CPU, RAM & Disk/NFS IO', 'Step & JIT Timing']
function groupName(key: string, system: boolean) {
  if (!system) return key.includes('/') ? key.split('/')[0] : 'metrics'
  if (key.startsWith('prof/')) return groups[3]
  if (!key.startsWith('sys/gpu/')) return groups[2]
  return groups[/\/(sm_util|mem_bw_util)$/.test(key) ? 0 : 1]
}
interface Choice {
  id: string
  label: string
  color: string
  archived?: boolean
  hasWarning?: boolean
  reviewed?: boolean
  newSeeds?: number
  method?: Method
  run?: Run
}
function methodName(method: Method, keys: string[]) {
  if (method.label) return method.label
  const label = keys.filter(key => Object.hasOwn(method.varying_kwargs, key))
    .map(key => key + '=' + display(method.varying_kwargs[key])).join(', ')
  return label || (method.is_baseline ? 'Baseline' : 'Default')
}
function choices(
  exp: Experiment,
  individual: boolean,
  failed: boolean,
  showArchived: boolean,
  colorAt: (i: number) => string,
): Choice[] {
  const methodMap = new Map(exp.methods.map((m, i) => [m.id, {
    id: m.id,
    label: methodName(m, exp.varying_keys),
    color: colorAt(i),
    archived: m.all_runs_archived,
    hasWarning: m.drift.has_warning,
    reviewed: m.drift.reviewed,
    newSeeds: m.available_new_seeds.length,
    method: m,
  }]))
  if (!individual) {
    return [...methodMap.values()].filter(c => showArchived || !c.archived)
  }
  return exp.runs.flatMap((r, i) => {
    if (!showArchived && r.archived) return []
    if (!failed && (!r.is_latest || !['running', 'completed'].includes(r.status))) return []
    const method = methodMap.get(r.method_id)
    if (!method) return []
    return [{
      id: r.id,
      color: colorAt(i),
      archived: r.archived,
      label: method.label + ' · seed ' + r.seed + (r.retry_number > 1 ? ' #' + r.retry_number : ''),
      method: method.method,
      run: r,
    }]
  })
}

interface SelectorProps {
  items: Choice[]
  hidden: Set<string>
  update: (value: Set<string>) => void
  individual: boolean
  onMenu: (item: Choice, x: number, y: number) => void
  onInspectDrift: (method: Method) => void
}
function Selector({ items, hidden, update, individual, onMenu, onInspectDrift }: SelectorProps) {
  return <aside className="panel drawer">
    <div className="row"><h3>{individual ? 'Runs' : 'Methods'}</h3>
      <button onClick={() => update(new Set())}>All</button>
      <button onClick={() => update(new Set(items.map(item => item.id)))}>None</button>
    </div>
    {items.map(item =>
      <div
        key={item.id}
        className={'drawer-item' + (item.archived ? ' is-archived' : '')}
        onContextMenu={e => {
          e.preventDefault()
          onMenu(item, e.clientX, e.clientY)
        }}
      >
        <label>
          <input type="checkbox" style={{ accentColor: item.color }} checked={!hidden.has(item.id)} onChange={() => {
            const next = new Set(hidden)
            if (!next.delete(item.id)) next.add(item.id)
            update(next)
          }} />
          <i style={{ backgroundColor: item.color }} />
          <span className="drawer-label">{item.label}</span>
          {item.archived && <span className="tag">archived</span>}
        </label>
        {item.hasWarning && item.method && (
          <button
            type="button"
            className={'ghost-btn drawer-icon' + (item.reviewed ? '' : ' warn-icon')}
            title="Inspect code/config/hardware drift"
            onClick={() => onInspectDrift(item.method!)}
          >
            <Icon name={item.reviewed ? 'check' : 'alert'} size={13} />
          </button>
        )}
        <button
          type="button"
          className="ghost-btn drawer-more"
          aria-label={'Actions for ' + item.label}
          onClick={e => {
            const rect = e.currentTarget.getBoundingClientRect()
            onMenu(item, rect.right, rect.bottom + 4)
          }}
        >
          <Icon name="more" size={14} />
        </button>
      </div>)}
    {!items.length && <p>No runs yet</p>}
  </aside>
}
interface GridProps {
  data: DevMetrics | ExperimentMetrics
  system: boolean
  log: boolean
  items: Choice[]
  hidden: Set<string>
  factors?: string[]
  metric?: string
  refLabel?: string
}

function SectionTimes({ data, style, hidden }: {
  data: DevMetrics | ExperimentMetrics
  style: Map<string, Choice>
  hidden: Set<string>
}) {
  const colorAt = useColorAt()
  const sections = data.metric_keys.filter(k => k.startsWith('prof/section/') && k.endsWith('_ms'))
  const rows = new Map<string, { name: string; durations: { label: string; ms: number; color: string }[] }>()
  const steps = new Map(data.series['prof/step_ms']?.map(s => [s.id, s]))
  sections.forEach((key, index) => {
    for (const series of data.series[key]) {
      if (hidden.has(series.id)) continue
      const label = key.slice('prof/section/'.length, -3)
      const sample = label === 'step' ? steps.get(series.id) ?? series : series
      const ms = sample.y.at(-1)
      if (ms == null || ms < 0) continue
      if (!rows.has(series.id)) rows.set(series.id, { name: style.get(series.id)?.label ?? series.label, durations: [] })
      rows.get(series.id)!.durations.push({ label, ms, color: colorAt(index) })
    }
  })
  if (!rows.size) return null
  return <section className="panel times">
    <h3>Latest section times</h3>
    {[...rows].map(([id, { name, durations }]) => <div key={id}>
      <code>{name}</code>
      <div className="bar">{durations.map(({ label, ms, color }) =>
        <i key={label} style={{ flex: ms, backgroundColor: color }} />)}</div>
      <div className="row">{durations.map(({ label, ms, color }) =>
        <small key={label} style={{ color }}>{label} {number(ms)} ms</small>)}</div>
    </div>)}
  </section>
}

const Grid = memo(function Grid({ data, system, log, items, hidden, factors, metric, refLabel }: GridProps) {
  const colorAt = useColorAt()
  const style = new Map(items.map(item => [item.id, item]))
  const grouped = new Map<string, { title: string; lines: Line[] }[]>()
  const isDelta = Boolean(refLabel)
  function add(group: string, title: string, series: Series[]) {
    const lines = series.filter(s => !hidden.has(s.id)).map(s => {
      const item = style.get(s.id)
      return { ...s, label: item?.label ?? s.label, color: item?.color ?? colorAt(0) }
    })
    if (!grouped.has(group)) grouped.set(group, [])
    grouped.get(group)!.push({ title, lines })
  }
  if (factors && metric) {
    for (const factor of factors) {
      add(
        metric,
        factor + (isDelta ? ' Δ vs. ' + refLabel : ' vs. baseline'),
        (data.series[metric] ?? []).filter(s => (!isDelta && s.is_baseline) || s.oat_factor === factor),
      )
    }
  } else {
    for (const key of data.metric_keys) add(groupName(key, system), key, data.series[key])
  }
  if (!grouped.size) return <Empty>{system ? 'No profiling data' : 'No metrics to display'}</Empty>
  const subtitle = isDelta ? `Δ vs ${refLabel}` : undefined
  return <div className="groups">{(system ? groups : [...grouped.keys()]).map(name => {
    const charts = grouped.get(name)
    return charts && <details key={name} open>
      <summary><Icon name="chevron" />{name}<small>{charts.length}</small></summary>
      {system && name === groups[3] && <SectionTimes data={data} style={style} hidden={hidden} />}
      <div className="chart-grid">{charts.map(({ title, lines }) =>
        <UPlotChart key={title} title={title} lines={lines} axis={data.x_axis} log={!isDelta && log}
          zeroLine={isDelta} subtitle={subtitle} />)}</div>
    </details>
  })}</div>
})


interface Props {
  id: string
  system: boolean
  exp?: Experiment
  focus?: string | null
}
export function Charts({ id, exp, system, focus }: Props) {
  const [aggregate, setAggregate] = useState<Aggregate>(focus ? 'none' : 'mean_ci')
  const [ciLevel, setCiLevel] = useState(0.95)
  const [refMethodId, setRefMethodId] = useState('')
  const [axis, setAxis] = useState<Axis>()
  const [ema, setEma] = useState(0)
  const [smooth, setSmooth] = useState(0)
  const [log, setLog] = useState(false)
  const [failed, setFailed] = useState(false)
  const [showArchived, setShowArchived] = useState(false)
  const [ablation, setAblation] = useState(false)
  const [selected, setSelected] = useState('')
  const [drawer, setDrawer] = useState(() => window.matchMedia('(min-width: 900px)').matches)
  const [hidden, setHidden] = useState(() => new Set(exp && focus ? exp.runs.filter(r => r.id !== focus).map(r => r.id) : []))
  const [menu, setMenu] = useState<ContextMenuState | null>(null)
  const [driftMethod, setDriftMethod] = useState<Method | null>(null)
  const [actionError, setActionError] = useState('')

  const individual = aggregate === 'none'
  const colorAt = useColorAt()
  const items = useMemo(
    () => exp ? choices(exp, individual, failed, showArchived, colorAt) : [],
    [exp, individual, failed, showArchived, colorAt],
  )
  const oat = exp?.sweep_method === 'oat' && !system
  const ablate = oat && ablation
  const keys = exp?.metric_keys.filter(k => !/^(sys|prof)\//.test(k)) ?? []
  const target = exp?.metric?.name
  const metric = selected || (target && keys.includes(target) ? target : keys[0])
  const x_axis = axis ?? (system ? 'wall_time' : 'step')
  const baselineMethod = exp?.methods.find(m => m.is_baseline && !m.all_runs_archived)
  const activeRef = !system && !individual && refMethodId ? refMethodId : undefined
  const activeRefLabel = activeRef && exp
    ? methodName(exp.methods.find(m => m.id === activeRef) ?? exp.methods[0], exp.varying_keys)
    : undefined
  const showCiLevel = !system && (aggregate === 'mean_ci' || aggregate === 'iqm_ci' || Boolean(activeRef))

  useEffect(() => {
    const timer = setTimeout(() => setSmooth(ema), 180)
    return () => clearTimeout(timer)
  }, [ema])

  const closeMenu = useCallback(() => setMenu(null), [])

  async function runAction(fn: () => Promise<unknown>) {
    if (!exp) return
    setActionError('')
    try {
      await fn()
      refresh([{ type: 'experiment_updated', experiment_id: exp.id, project: exp.project }])
    } catch (err) {
      setActionError(String(err instanceof Error ? err.message : err))
    }
  }

  function openItemMenu(item: Choice, x: number, y: number) {
    if (!exp) return
    const actions: MenuAction[] = [
      {
        id: 'solo',
        label: individual ? 'Solo this run' : 'Solo this method',
        icon: 'curves',
        onSelect: () => setHidden(new Set(items.filter(other => other.id !== item.id).map(other => other.id))),
      },
    ]
    if (individual && item.run) {
      const targetRun = item.run
      actions.push({
        id: 'archive-run',
        label: targetRun.archived ? 'Restore run' : 'Archive run',
        icon: targetRun.archived ? 'refresh' : 'archive',
        tone: targetRun.archived ? 'accent' : 'warning',
        dividerBefore: true,
        onSelect: () => void runAction(() => api.archiveRun(targetRun.id, !targetRun.archived)),
      })
    } else if (item.method) {
      const m = item.method
      if (m.drift.has_warning || m.drift.diffs.length > 0) {
        actions.push({
          id: 'drift',
          label: 'Inspect drift / diff',
          icon: 'alert',
          tone: m.drift.reviewed ? 'default' : 'warning',
          onSelect: () => setDriftMethod(m),
        })
      }
      if (m.available_new_seeds.length > 0) {
        actions.push({
          id: 'pull-seeds',
          label: `Pull +${m.available_new_seeds.length} new seed${m.available_new_seeds.length === 1 ? '' : 's'}`,
          icon: 'plus',
          tone: 'accent',
          onSelect: () => void runAction(() => api.syncMethodSeeds(exp.id, m.id)),
        })
      }
      if (m.active_run_count > 0) {
        actions.push({
          id: 'archive-runs',
          label: `Archive runs (${m.active_run_count})`,
          icon: 'archive',
          tone: 'warning',
          dividerBefore: true,
          onSelect: () => void runAction(() => api.archiveMethodRuns(m.id, { archived: true, experiment_id: exp.id })),
        })
      }
      if (m.archived_run_count > 0) {
        actions.push({
          id: 'restore-runs',
          label: `Restore archived runs (${m.archived_run_count})`,
          icon: 'refresh',
          tone: 'accent',
          dividerBefore: m.active_run_count === 0,
          onSelect: () => void runAction(() => api.archiveMethodRuns(m.id, { archived: false, experiment_id: exp.id })),
        })
      }
    }
    setMenu({ x, y, title: item.label, items: actions })
  }

  const query: Query = {
    x_axis, group: system ? 'system' : 'experiment', ema: smooth, max_points: 800,
    keys: ablate && metric && !metric.includes(',') ? metric : undefined,
  }
  const endpoint: Endpoint<DevMetrics | ExperimentMetrics> = exp
    ? api.metrics(id, {
        ...query,
        aggregate,
        include_failed: failed,
        include_archived: showArchived,
        ci_level: showCiLevel ? ciLevel : undefined,
        reference_method_id: activeRef,
      })
    : api.devMetrics(id, query)
  const resource = useResource(endpoint, true)
  const pct = Math.round(ciLevel * 100)
  const showHwWarning = Boolean(exp?.hardware_drift && (x_axis === 'wall_time' || system))

  return <>
    <div className="controls row">
      {exp && <>
        <button aria-expanded={drawer} onClick={() => setDrawer(!drawer)}><Icon name="drawer" />
          {individual ? 'Runs' : 'Methods'} {items.filter(i => !hidden.has(i.id)).length}/{items.length}</button>
        <label>Seeds<select value={aggregate} onChange={e => {
          const mode = e.target.value as Aggregate
          if ((mode === 'none') !== individual) {
            setHidden(new Set())
            if (mode === 'none') setRefMethodId('')
          }
          setAggregate(mode)
        }}>
          <optgroup label="Confidence Interval">
            <option value="mean_ci">Mean ({pct}% CI)</option>
            <option value="iqm_ci">IQM ({pct}% CI)</option>
          </optgroup>
          <optgroup label="Spread">
            <option value="mean_std">Mean ± Std</option>
            <option value="median_iqr">Median + IQR</option>
          </optgroup>
          <optgroup label="Individual">
            <option value="none">All runs</option>
          </optgroup>
        </select></label>
        {showCiLevel && (
          <label>CI<select value={ciLevel} onChange={e => setCiLevel(Number(e.target.value))}>
            <option value={0.9}>90%</option>
            <option value={0.95}>95%</option>
            <option value={0.99}>99%</option>
          </select></label>
        )}
        {!system && !individual && exp.methods.length > 1 && (
          baselineMethod ? (
            <button
              aria-pressed={Boolean(activeRef)}
              onClick={() => setRefMethodId(activeRef ? '' : baselineMethod.id)}
              title="Plot Method(t) - Baseline(t) with paired CI band"
            >
              Δ vs baseline
            </button>
          ) : (
            <label>Δ vs<select value={refMethodId} onChange={e => setRefMethodId(e.target.value)}>
              <option value="">None</option>
              {exp.methods.filter(m => !m.all_runs_archived).map(m => (
                <option key={m.id} value={m.id}>{methodName(m, exp.varying_keys)}</option>
              ))}
            </select></label>
          )
        )}
      </>}
      <label>X-axis<select value={x_axis} onChange={e => setAxis(e.target.value as Axis)}>
        <option value="step">Step</option><option value="wall_time">Wall time</option>
      </select></label>
      <label>EMA<input type="range" min="0" max="0.95" step="0.05" value={ema}
        onChange={e => setEma(e.target.valueAsNumber)} /><output>{ema.toFixed(2)}</output></label>
      <label><input type="checkbox" checked={log} disabled={Boolean(activeRef)}
        onChange={e => setLog(e.target.checked)} />Log Y</label>
      {exp && <label><input type="checkbox" checked={failed} onChange={e => setFailed(e.target.checked)} />Include failed</label>}
      {exp && exp.archived_run_count > 0 && (
        <label><input type="checkbox" checked={showArchived} onChange={e => setShowArchived(e.target.checked)} />
          Archived ({exp.archived_run_count})
        </label>
      )}
      {oat && <button aria-pressed={ablation} onClick={() => setAblation(!ablation)}>Ablation view</button>}
      {ablate && <label>Metric<select value={metric || ''} onChange={e => setSelected(e.target.value)}>
        {keys.map(key => <option key={key}>{key}</option>)}
      </select></label>}
      {showHwWarning && (
        <span className="warn-pill" title="Runs used different GPU models; compare on Step rather than Wall time">
          <Icon name="alert" size={12} />Mixed GPUs ({exp!.gpu_models.join(' vs ')})
        </span>
      )}
    </div>
    {actionError && <div className="error" role="alert">{actionError}</div>}
    <div className="workspace">
      {exp && drawer && (
        <Selector
          items={items}
          hidden={hidden}
          update={setHidden}
          individual={individual}
          onMenu={openItemMenu}
          onInspectDrift={setDriftMethod}
        />
      )}
      <div className="plots">
        <Load resource={resource}>{data => <Grid data={data} items={items} hidden={hidden} log={log} system={system}
          factors={ablate ? exp?.varying_keys : undefined} metric={metric} refLabel={activeRefLabel} />}</Load>
      </div>
    </div>
    <ContextMenu menu={menu} onClose={closeMenu} />
    {exp && (
      <DriftDialog
        open={Boolean(driftMethod)}
        experimentId={exp.id}
        project={exp.project}
        methodId={driftMethod?.id ?? ''}
        methodLabel={driftMethod?.label ?? ''}
        drift={driftMethod?.drift ?? null}
        onClose={() => setDriftMethod(null)}
      />
    )}
  </>
}
