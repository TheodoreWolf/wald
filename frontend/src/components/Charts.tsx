import { memo, useEffect, useMemo, useState } from 'react'
import type { Arm, Experiment } from '../api/types'
import { api } from '../api/client'
import { type Endpoint, useResource } from '../api/live'
import type { Aggregate, Axis, DevMetrics, ExperimentMetrics, Query, Series } from '../api/metrics'
import { useColorAt } from '../appearance'
import { display, number } from '../format'
import { Empty, Load } from './Common'
import { Icon } from './Icon'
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
}
function armName(arm: Arm, keys: string[]) {
  const label = keys.filter(key => Object.hasOwn(arm.varying_kwargs, key))
    .map(key => key + '=' + display(arm.varying_kwargs[key])).join(', ')
  return label || (arm.is_baseline ? 'Baseline' : 'Default')
}
function choices(exp: Experiment, individual: boolean, failed: boolean, colorAt: (i: number) => string) {
  const arms = new Map(exp.arms.map((a, i) => [a.id, {
    id: a.id, label: armName(a, exp.varying_keys), color: colorAt(i),
  }]))
  if (!individual) return [...arms.values()]
  const trials = new Map(exp.trials.map(t => [t.id, t]))
  return exp.attempts.flatMap((a, i) => {
    const trial = trials.get(a.trial_id)!
    if (!failed && (trial.latest_attempt_id !== a.id || !['running', 'completed'].includes(a.status))) return []
    const arm = arms.get(trial.arm_id)!
    return [{
      ...arm, id: a.id, color: colorAt(i),
      label: arm.label + ' · seed ' + trial.seed + ' #' + a.attempt_number,
    }]
  })
}

interface SelectorProps {
  items: Choice[]
  hidden: Set<string>
  update: (value: Set<string>) => void
  individual: boolean
}
function Selector({ items, hidden, update, individual }: SelectorProps) {
  return <aside className="panel drawer">
    <div className="row"><h3>{individual ? 'Runs' : 'Arms'}</h3>
      <button onClick={() => update(new Set())}>All</button>
      <button onClick={() => update(new Set(items.map(item => item.id)))}>None</button>
    </div>
    {items.map(({ id, label, color }) =>
      <label key={id}><input type="checkbox" style={{ accentColor: color }} checked={!hidden.has(id)} onChange={() => {
        const next = new Set(hidden)
        if (!next.delete(id)) next.add(id)
        update(next)
      }} /><i style={{ backgroundColor: color }} />{label}</label>)}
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

// Section clocks need not be aligned. Compare their latest samples without
// interpolating independent timers or adding JIT to the steady-state step.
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
  const [refArmId, setRefArmId] = useState('')
  const [axis, setAxis] = useState<Axis>()
  const [ema, setEma] = useState(0)
  const [smooth, setSmooth] = useState(0)
  const [log, setLog] = useState(false)
  const [failed, setFailed] = useState(false)
  const [ablation, setAblation] = useState(false)
  const [selected, setSelected] = useState('')
  const [drawer, setDrawer] = useState(() => window.matchMedia('(min-width: 900px)').matches)
  const [hidden, setHidden] = useState(() => new Set(exp && focus ? exp.attempts.filter(a => a.id !== focus).map(a => a.id) : []))
  const individual = aggregate === 'none'
  const colorAt = useColorAt()
  const items = useMemo(() => exp ? choices(exp, individual, failed, colorAt) : [], [exp, individual, failed, colorAt])
  const oat = exp?.sweep_method === 'oat' && !system
  const ablate = oat && ablation
  const keys = exp?.metric_keys.filter(k => !/^(sys|prof)\//.test(k)) ?? []
  const target = exp?.metric?.name
  const metric = selected || (target && keys.includes(target) ? target : keys[0])
  const x_axis = axis ?? (system ? 'wall_time' : 'step')
  const baselineArm = exp?.arms.find(a => a.is_baseline)
  const activeRef = !system && !individual && refArmId ? refArmId : undefined
  const activeRefLabel = activeRef && exp
    ? armName(exp.arms.find(a => a.id === activeRef) ?? exp.arms[0], exp.varying_keys)
    : undefined
  const showCiLevel = !system && (aggregate === 'mean_ci' || aggregate === 'iqm_ci' || Boolean(activeRef))
  useEffect(() => {
    const timer = setTimeout(() => setSmooth(ema), 180)
    return () => clearTimeout(timer)
  }, [ema])
  const query: Query = {
    x_axis, group: system ? 'system' : 'experiment', ema: smooth, max_points: 800,
    keys: ablate && metric && !metric.includes(',') ? metric : undefined,
  }
  const endpoint: Endpoint<DevMetrics | ExperimentMetrics> = exp
    ? api.metrics(id, {
        ...query,
        aggregate,
        include_failed: failed,
        ci_level: showCiLevel ? ciLevel : undefined,
        reference_arm_id: activeRef,
      })
    : api.devMetrics(id, query)
  const resource = useResource(endpoint, true)
  const pct = Math.round(ciLevel * 100)
  return <>
    <div className="controls row">
      {exp && <>
        <button aria-expanded={drawer} onClick={() => setDrawer(!drawer)}><Icon name="drawer" />
          {individual ? 'Runs' : 'Arms'} {items.filter(i => !hidden.has(i.id)).length}/{items.length}</button>
        <label>Seeds<select value={aggregate} onChange={e => {
          const mode = e.target.value as Aggregate
          if ((mode === 'none') !== individual) {
            setHidden(new Set())
            if (mode === 'none') setRefArmId('')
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
        {!system && !individual && exp.arms.length > 1 && (
          baselineArm ? (
            <button
              aria-pressed={Boolean(activeRef)}
              onClick={() => setRefArmId(activeRef ? '' : baselineArm.id)}
              title="Plot Arm(t) - Baseline(t) with paired CI band"
            >
              Δ vs baseline
            </button>
          ) : (
            <label>Δ vs<select value={refArmId} onChange={e => setRefArmId(e.target.value)}>
              <option value="">None</option>
              {exp.arms.map(a => (
                <option key={a.id} value={a.id}>{armName(a, exp.varying_keys)}</option>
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
      {oat && <button aria-pressed={ablation} onClick={() => setAblation(!ablation)}>Ablation view</button>}
      {ablate && <label>Metric<select value={metric || ''} onChange={e => setSelected(e.target.value)}>
        {keys.map(key => <option key={key}>{key}</option>)}
      </select></label>}
    </div>
    <div className="workspace">
      {exp && drawer && <Selector items={items} hidden={hidden} update={setHidden} individual={individual} />}
      <div className="plots">
        <Load resource={resource}>{data => <Grid data={data} items={items} hidden={hidden} log={log} system={system}
          factors={ablate ? exp?.varying_keys : undefined} metric={metric} refLabel={activeRefLabel} />}</Load>
      </div>
    </div>
  </>
}
