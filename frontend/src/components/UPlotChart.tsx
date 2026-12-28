import { memo, useContext, useLayoutEffect, useMemo, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import type { Axis, Series } from '../api/metrics'
import { ThemeContext } from '../appearance'
import { number } from '../format'

export type Line = Pick<Series, 'x' | 'y' | 'y_low' | 'y_high' | 'label'> & {
  color: string
  n_seeds?: number
  n_at_x?: number[]
}
interface Props {
  title: string
  lines: Line[]
  axis: Axis
  log: boolean
  zeroLine?: boolean
  subtitle?: string
}

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumSignificantDigits: 3 })
function tick(x: number | null) {
  if (x == null) return ''
  return x !== 0 && Math.abs(x) < .001 ? x.toExponential(1) : compact.format(x)
}
const clock = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' })
function wall(x: number) {
  if (x > 1e9) return clock.format(x * 1000)
  if (x >= 3600) return tick(x / 3600) + 'h'
  return x > 0 && x < 60 ? tick(x) + 's' : tick(x / 60) + 'm'
}

interface LabelMeta {
  index: number
  highIndex: number | null
  lowIndex: number | null
  nIndex: number | null
  nSeeds: number | null
  color: string
  label: string
}

function prepare(lines: Line[], log: boolean) {
  const series: uPlot.Series[] = [{}]
  const bands: uPlot.Band[] = []
  const tables: uPlot.AlignedData[] = []
  const labels: LabelMeta[] = []
  function valid(n: number | null) {
    return n != null && Number.isFinite(n) && (!log || n > 0) ? n : null
  }
  for (const { x, y, y_low, y_high, color, label, n_seeds, n_at_x } of lines) {
    const values = y.map(valid)
    if (!values.some(v => v != null)) continue
    const table: uPlot.AlignedData = [x]
    let highIndex: number | null = null
    let lowIndex: number | null = null
    if (y_low?.length && y_high?.length) {
      const i = series.length
      highIndex = i
      lowIndex = i + 1
      bands.push({ series: [i, i + 1], fill: color + '26' })
      for (const edge of [y_high, y_low]) {
        series.push({ width: 0, stroke: color, points: { show: false } })
        table.push(edge.map(valid))
      }
    }
    let nIndex: number | null = null
    if (n_at_x?.length === x.length) {
      nIndex = series.length
      series.push({ show: false, scale: 'n' })
      table.push(n_at_x)
    }
    labels.push({
      index: series.length,
      highIndex,
      lowIndex,
      nIndex,
      nSeeds: n_seeds ?? null,
      color,
      label,
    })
    series.push({ label, stroke: color, width: 1.8, points: { size: 5 } })
    table.push(values)
    tables.push(table)
  }
  return {
    data: tables.length ? uPlot.join(tables) : null,
    series, bands, labels,
    signature: JSON.stringify(labels.map(({ index, highIndex, lowIndex, nIndex, color, label }) => ({
      index, highIndex, lowIndex, nIndex, color, label,
    }))),
  }
}

export const UPlotChart = memo(function UPlotChart({ title, lines, axis, log, zeroLine, subtitle }: Props) {
  const { grid, axis: axisColor } = useContext(ThemeContext)
  const host = useRef<HTMLDivElement>(null)
  const tooltip = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const prepared = useMemo(() => prepare(lines, log), [lines, log])
  const { signature, data } = prepared
  const labelsRef = useRef(prepared.labels)
  labelsRef.current = prepared.labels

  // Keep the canvas and cursor in place across SSE updates with the same traces.
  useLayoutEffect(() => {
    const el = host.current
    const tip = tooltip.current
    if (!el || !tip || !data) return
    const formatX = axis === 'step' ? tick : wall
    const { series, bands } = prepared
    const values = tip.querySelectorAll('b')
    const hover = (u: uPlot) => {
      const { idx, idxs, left } = u.cursor
      tip.hidden = idx == null || left == null || left < 0
      if (tip.hidden || idx == null || left == null) return
      tip.classList.toggle('left', left > u.over.clientWidth / 2)
      tip.querySelector('strong')!.textContent = axis === 'step' ? 'Step ' + u.data[0][idx] : wall(u.data[0][idx])
      const currentLabels = labelsRef.current
      values.forEach((node, i) => {
        const meta = currentLabels[i]
        if (!meta) return
        const row = idxs?.[meta.index]
        const val = row == null ? null : u.data[meta.index][row]
        let text = number(val)
        if (row != null && val != null && meta.lowIndex != null && meta.highIndex != null) {
          const lo = u.data[meta.lowIndex]?.[row]
          const hi = u.data[meta.highIndex]?.[row]
          if (lo != null && hi != null && Number.isFinite(lo) && Number.isFinite(hi) && lo !== hi) {
            text += ` [${number(lo)}, ${number(hi)}]`
          }
        }
        if (row != null && meta.nIndex != null) {
          const nVal = u.data[meta.nIndex]?.[row]
          if (nVal != null && Number.isFinite(nVal)) {
            const total = meta.nSeeds
            text += total && nVal < total ? ` (n=${nVal}/${total})` : ` (n=${nVal})`
          }
        }
        node.textContent = text
      })
    }
    const drawZero = (u: uPlot) => {
      if (!zeroLine || log) return
      const y0 = u.valToPos(0, 'y', true)
      if (!Number.isFinite(y0) || y0 < u.bbox.top || y0 > u.bbox.top + u.bbox.height) return
      const { ctx } = u
      ctx.save()
      ctx.strokeStyle = axisColor
      ctx.lineWidth = Math.max(1, devicePixelRatio)
      ctx.setLineDash([4 * devicePixelRatio, 4 * devicePixelRatio])
      ctx.beginPath()
      ctx.moveTo(u.bbox.left, y0)
      ctx.lineTo(u.bbox.left + u.bbox.width, y0)
      ctx.stroke()
      ctx.restore()
    }
    const size = () => ({ width: Math.max(160, el.clientWidth), height: el.clientHeight || 212 })
    const baseAxis = {
      grid: { stroke: grid, width: 1 }, stroke: axisColor,
      font: '11px ui-monospace, monospace', ticks: { show: false }, gap: 9,
    }
    const u = new uPlot({
      ...size(), series, bands, legend: { show: false },
      scales: { x: { time: false }, y: { distr: log ? 3 : 1 }, n: { auto: false, range: [0, 1] } },
      axes: [
        { ...baseAxis, size: 30, space: axis === 'step' ? 54 : 82, values: (_, xs) => xs.map(formatX) },
        { ...baseAxis, size: 62, space: 37, values: (_, ys) => ys.map(tick) },
      ],
      cursor: {
        sync: { key: 'wald-' + axis, scales: ['x', null], setSeries: false },
        drag: { x: false, y: false }, y: false, points: { show: false },
      },
      hooks: { setCursor: [hover], drawAxes: [drawZero] },
    }, data, el)
    plot.current = u
    const observer = new ResizeObserver(() => u.setSize(size()))
    observer.observe(el)
    // Translate touch into uPlot's mouse events so synchronized plots scrub too.
    function scrub(e: PointerEvent) {
      if (e.pointerType === 'mouse') return
      u.over.dispatchEvent(new MouseEvent('mousemove', { clientX: e.clientX, clientY: e.clientY }))
    }
    function reset(e: PointerEvent) {
      if (e.pointerType !== 'mouse') u.over.dispatchEvent(new MouseEvent('mouseleave'))
    }
    u.over.addEventListener('pointerdown', scrub)
    u.over.addEventListener('pointermove', scrub)
    u.over.addEventListener('pointerup', reset)
    u.over.addEventListener('pointercancel', reset)
    return () => {
      observer.disconnect()
      u.destroy()
      plot.current = null
      tip.hidden = true
    }
  }, [axis, log, zeroLine, signature, grid, axisColor])

  useLayoutEffect(() => {
    if (data && plot.current && plot.current.data !== data) plot.current.setData(data)
  }, [data])

  return <article className="chart panel">
    <header>
      <h3>{title}</h3>
      <small>{subtitle && subtitle + ' · '}{log && 'Log · '}{axis === 'step' ? 'Step' : 'Wall time'}</small>
    </header>
    {data ? <div className="canvas" ref={host} /> :
      <div className="empty canvas">{log && lines.length ? 'No positive values for log scale' : 'No visible data'}</div>}
    <div className="tooltip" ref={tooltip} hidden>
      <strong />
      {prepared.labels.slice(0, 8).map(({ index, color, label }) =>
        <div key={index}><i style={{ backgroundColor: color }} /><span>{label}</span><b /></div>)}
      {prepared.labels.length > 8 && <small>+ {prepared.labels.length - 8} more</small>}
    </div>
  </article>
})
