import { useLayoutEffect, useRef, useState } from 'react'
import type { ArmComparison, Results } from '../api/types'
import { number } from '../format'

type Row = Results['rows'][number]

interface ForestItem {
  arm_id: string
  label: string
  color: string
  cmp: ArmComparison
}

const VERDICT_COLOR: Record<ArmComparison['verdict'], string> = {
  better: 'var(--accent)',
  worse: 'var(--red)',
  equivalent: 'var(--warning)',
  ns: 'var(--muted)',
  underpowered: 'var(--muted)',
}

function fmtDelta(d: number | null) {
  if (d == null || !Number.isFinite(d)) return '—'
  return (d > 0 ? '+' : '') + number(d)
}

function fmtQ(q: number | null) {
  if (q == null || !Number.isFinite(q)) return '—'
  return q < 0.001 ? '<0.001' : number(q)
}

export function ForestPlot({
  rows,
  metric,
  refLabel,
  ciLevel,
  correction,
  rope,
  colorAt,
  onSelect,
}: {
  rows: Row[]
  metric: string
  refLabel: string
  ciLevel: number
  correction: string
  rope: number | null
  colorAt: (index: number) => string
  onSelect?: (armId: string) => void
}) {
  const svg = useRef<SVGSVGElement>(null)
  const [valueW, setValueW] = useState(0)
  useLayoutEffect(() => {
    if (!svg.current) return
    // Measure the full label, including the optional q-value, in viewBox units.
    let widest = 0
    for (const label of svg.current.querySelectorAll<SVGTextElement>('.forest-val')) {
      widest = Math.max(widest, label.getComputedTextLength())
    }
    setValueW(Math.ceil(widest))
  }, [rows, metric])

  const items: ForestItem[] = rows.flatMap((row, i) => {
    const cmp = row.comparisons?.[metric]
    if (!cmp || cmp.delta == null) return []
    return [{ arm_id: row.arm_id, label: row.label, color: colorAt(i), cmp }]
  })
  if (!items.length) return null

  const xs: number[] = [0]
  if (rope && rope > 0) xs.push(-rope, rope)
  for (const { cmp } of items) {
    if (cmp.delta != null) xs.push(cmp.delta)
    if (cmp.ci_low != null) xs.push(cmp.ci_low)
    if (cmp.ci_high != null) xs.push(cmp.ci_high)
  }
  const rawMin = Math.min(...xs)
  const rawMax = Math.max(...xs)
  const span = rawMax - rawMin || 1
  const pad = span * 0.1
  const lo = rawMin - pad
  const hi = rawMax + pad

  const labelW = 165
  const plotW = 360
  const statsPad = 12
  const statsW = Math.max(195, valueW + 2 * statsPad)
  const width = labelW + plotW + statsW
  const rowH = 30
  const topPad = 14
  const axisH = 26
  const height = topPad + items.length * rowH + axisH

  const scaleX = (v: number) => labelW + ((v - lo) / (hi - lo)) * plotW
  const zeroX = scaleX(0)
  const ticks = [lo + pad, 0, hi - pad]
    .filter((v, i, arr) => i === 0 || Math.abs(v - arr[i - 1]) > span * 0.15)
  const anyInterim = items.some(it => it.cmp.interim)
  const firstScope = items[0].cmp.scope_used
  const scopeLabel = firstScope === 'eval'
    ? `Eval items${items[0].cmp.n_items ? ` (N=${items[0].cmp.n_items})` : ''}`
    : firstScope === 'hierarchical'
      ? 'Hierarchical (seeds + items)'
      : items[0].cmp.paired ? 'Paired seeds' : 'Unpaired seeds'

  return (
    <section className="panel forest">
      <header className="row forest-head">
        <div>
          <h3>Δ {metric} vs. {refLabel}</h3>
          <small>
            {Math.round(ciLevel * 100)}% CI · {scopeLabel} · {correction === 'none' ? 'Unadjusted' : correction.toUpperCase()}
            {rope ? ` · ROPE ±${number(rope)}` : ''}
          </small>
        </div>
        {anyInterim && <span className="warn-pill">Interim (runs active)</span>}
      </header>
      <div className="forest-scroll">
        <svg
          ref={svg}
          viewBox={`0 0 ${width} ${height}`}
          style={{ minWidth: width }}
          role="img"
          aria-label={`Forest plot of ${metric} vs ${refLabel}`}
        >
          {rope != null && rope > 0 && (
            <rect
              x={scaleX(-rope)}
              y={topPad - 4}
              width={Math.max(1, scaleX(rope) - scaleX(-rope))}
              height={items.length * rowH + 6}
              fill="var(--warning)"
              fillOpacity="0.11"
            />
          )}
          <line
            x1={zeroX}
            y1={topPad - 4}
            x2={zeroX}
            y2={topPad + items.length * rowH + 2}
            stroke="var(--muted)"
            strokeDasharray="3 3"
            strokeWidth="1.2"
          />
          {items.map((item, idx) => {
            const y = topPad + idx * rowH + rowH / 2
            const { cmp } = item
            const cx = scaleX(cmp.delta!)
            const x1 = cmp.ci_low != null ? scaleX(cmp.ci_low) : null
            const x2 = cmp.ci_high != null ? scaleX(cmp.ci_high) : null
            const stroke = VERDICT_COLOR[cmp.verdict]
            const shortLabel = item.label.length > 22 ? item.label.slice(0, 21) + '…' : item.label
            const statText = cmp.ci_low != null && cmp.ci_high != null
              ? `${fmtDelta(cmp.delta)} [${number(cmp.ci_low)}, ${number(cmp.ci_high)}]`
              : fmtDelta(cmp.delta)
            return (
              <g
                key={item.arm_id}
                className="forest-row"
                onClick={() => onSelect?.(item.arm_id)}
              >
                <rect x={0} y={y - rowH / 2} width={width} height={rowH} fill="transparent" />
                <circle cx={10} cy={y} r={3.5} fill={item.color} />
                <text x={20} y={y + 4} className="forest-label">{shortLabel}</text>
                {x1 != null && x2 != null && (
                  <>
                    <line x1={x1} y1={y} x2={x2} y2={y} stroke={stroke} strokeWidth="2" strokeLinecap="round" />
                    <line x1={x1} y1={y - 4} x2={x1} y2={y + 4} stroke={stroke} strokeWidth="1.5" />
                    <line x1={x2} y1={y - 4} x2={x2} y2={y + 4} stroke={stroke} strokeWidth="1.5" />
                  </>
                )}
                <circle cx={cx} cy={y} r={4.2} fill={stroke} stroke="var(--panel)" strokeWidth="1.2" />
                <text x={labelW + plotW + statsPad} y={y + 4} className="forest-val" fill={stroke}>
                  {statText}
                  {cmp.q_value != null && <tspan fill="var(--muted)"> q={fmtQ(cmp.q_value)}</tspan>}
                </text>
              </g>
            )
          })}
          <line
            x1={labelW}
            y1={topPad + items.length * rowH + 4}
            x2={labelW + plotW}
            y2={topPad + items.length * rowH + 4}
            stroke="var(--edge)"
          />
          {ticks.map((t, i) => (
            <text key={i} x={scaleX(t)} y={height - 5} textAnchor="middle" className="forest-tick">
              {t === 0 ? '0' : fmtDelta(t)}
            </text>
          ))}
        </svg>
      </div>
    </section>
  )
}
