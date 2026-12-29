import { Fragment, useCallback, useMemo, useState } from 'react'
import { api } from '../api/client'
import { refresh, useResource } from '../api/live'
import type {
  Experiment,
  MethodComparison,
  MethodDrift,
  MetricStats,
  ResultRun,
  Results,
  ResultsQuery,
  StatCorrection,
  StatReduction,
  StatScope,
  StatTest,
  StatVerdict,
} from '../api/types'
import { Badge, Empty, Load, Objective, Progress, Properties, Tabs, Title } from '../components/Common'
import { Charts } from '../components/Charts'
import { ContextMenu, type ContextMenuState, type MenuAction } from '../components/ContextMenu'
import { ForestPlot } from '../components/ForestPlot'
import { HypothesisBanner } from '../components/Hypothesis'
import { Icon } from '../components/Icon'
import { AttachMethodDialog, DriftBadge, DriftDialog } from '../components/MethodDialogs'
import { useColorAt } from '../appearance'
import { display, number } from '../format'
import { experimentPath, Link, navigate, projectPath } from '../router'

type Result = Results['rows'][number]
type Estimator = 'mean' | 'iqm' | 'median'

function fmtNum(val: number | null | undefined) {
  return val == null || !Number.isFinite(val) ? '—' : number(val)
}

function fmtSigned(val: number | null | undefined) {
  if (val == null || !Number.isFinite(val)) return '—'
  return (val > 0 ? '+' : '') + number(val)
}

function fmtP(val: number | null | undefined) {
  if (val == null || !Number.isFinite(val)) return '—'
  return val < 0.001 ? '<0.001' : number(val)
}

function estimateParts(stat: MetricStats | undefined, estimator: Estimator, scope: StatScope): {
  value: number | null
  lo: number | null
  hi: number | null
  note?: string
} {
  if (!stat) return { value: null, lo: null, hi: null }
  if (estimator === 'iqm') {
    if (stat.iqm != null) return { value: stat.iqm, lo: stat.iqm_ci_low, hi: stat.iqm_ci_high }
    return { value: stat.mean, lo: stat.ci_low, hi: stat.ci_high, note: stat.n < 4 ? 'n<4' : undefined }
  }
  if (estimator === 'median') {
    return { value: stat.median, lo: stat.q25, hi: stat.q75 }
  }
  if (scope === 'eval' && stat.eval?.ci_low != null) {
    return {
      value: stat.eval.mean,
      lo: stat.eval.ci_low,
      hi: stat.eval.ci_high,
      note: `eval N=${stat.eval.n_items}`,
    }
  }
  if (scope === 'hierarchical' && stat.eval?.hierarchical_ci_low != null) {
    return {
      value: stat.mean,
      lo: stat.eval.hierarchical_ci_low,
      hi: stat.eval.hierarchical_ci_high,
      note: '2-way',
    }
  }
  if (stat.ci_low == null && stat.eval?.ci_low != null) {
    return {
      value: stat.eval.mean,
      lo: stat.eval.ci_low,
      hi: stat.eval.ci_high,
      note: `eval N=${stat.eval.n_items}`,
    }
  }
  return { value: stat.mean, lo: stat.ci_low, hi: stat.ci_high }
}

const VERDICT_META: Record<StatVerdict, { label: string; cls: string }> = {
  better: { label: '▲ Sig', cls: 'better' },
  worse: { label: '▼ Worse', cls: 'worse' },
  equivalent: { label: '≈ Equiv', cls: 'equivalent' },
  ns: { label: '~ ns', cls: 'ns' },
  underpowered: { label: 'n<2', cls: 'ns' },
}

function VerdictPill({ cmp }: { cmp: MethodComparison }) {
  const meta = VERDICT_META[cmp.verdict]
  const tip = [
    `Test: ${cmp.test_used}`,
    `Scope: ${cmp.scope_used}`,
    cmp.p_value != null ? `raw p=${fmtP(cmp.p_value)}` : null,
    cmp.q_value != null ? `${cmp.correction} q=${fmtP(cmp.q_value)}` : null,
    cmp.small_n_warning ? 'Small sample size warning' : null,
  ].filter(Boolean).join(' · ')
  return (
    <span className={'stat-pill ' + meta.cls} title={tip}>
      {meta.label}
      {cmp.scope_used === 'eval' && <small>eval</small>}
      {cmp.interim && <small>interim</small>}
    </span>
  )
}

function formatTableExport(
  results: Results,
  fmt: 'markdown' | 'latex',
  estimator: Estimator,
  focusMetric: string | undefined,
  scope: StatScope,
): string {
  const { varying_keys, rows, reference_method_id } = results
  const keys = focusMetric ? [focusMetric] : results.metric_keys
  const hasRef = Boolean(reference_method_id && focusMetric)
  const esc = (s: string) => s
    .replaceAll('_', '\\_')
    .replaceAll('%', '\\%')
    .replaceAll('&', '\\&')
    .replaceAll('#', '\\#')
    .replaceAll('Δ', '$\\Delta$')
    .replaceAll('—', '--')

  const headers = ['Method', ...varying_keys, ...keys]
  if (hasRef) headers.push('Δ vs Ref [CI]', 'q', 'Verdict')

  const body = rows.filter(r => !r.all_runs_archived).map(row => {
    const label = row.label + (row.method_id === reference_method_id ? ' (ref)' : '')
    const cells = [
      fmt === 'latex' ? esc(label) : label,
      ...varying_keys.map(k => {
        const s = display(row.varying_kwargs[k])
        return fmt === 'latex' ? esc(s) : s
      }),
    ]
    for (const k of keys) {
      const parts = estimateParts(row.metrics[k], estimator, scope)
      let text = fmtNum(parts.value)
      if (parts.lo != null && parts.hi != null) text += ` [${fmtNum(parts.lo)}, ${fmtNum(parts.hi)}]`
      const clean = fmt === 'latex' ? esc(text) : text
      const bold = k === focusMetric && row.comparisons?.[k]?.verdict === 'better'
      cells.push(bold ? (fmt === 'markdown' ? `**${clean}**` : `\\textbf{${clean}}`) : clean)
    }
    if (hasRef && focusMetric) {
      if (row.method_id === reference_method_id) {
        const dash = fmt === 'latex' ? '--' : '—'
        cells.push(dash, dash, 'ref')
      } else {
        const cmp = row.comparisons?.[focusMetric]
        let dStr = fmtSigned(cmp?.delta)
        if (cmp?.ci_low != null && cmp?.ci_high != null) dStr += ` [${fmtNum(cmp.ci_low)}, ${fmtNum(cmp.ci_high)}]`
        const qStr = fmtP(cmp?.q_value)
        const vStr = cmp?.verdict ?? '—'
        cells.push(
          fmt === 'latex' ? esc(dStr) : dStr,
          fmt === 'latex' ? esc(qStr) : qStr,
          fmt === 'latex' ? esc(vStr) : vStr,
        )
      }
    }
    return cells
  })

  if (fmt === 'markdown') {
    return [
      '| ' + headers.join(' | ') + ' |',
      '| ' + headers.map(() => '---').join(' | ') + ' |',
      ...body.map(r => '| ' + r.join(' | ') + ' |'),
    ].join('\n')
  }
  const spec = 'l'.repeat(1 + varying_keys.length) + 'r'.repeat(headers.length - 1 - varying_keys.length)
  return [
    `\\begin{tabular}{${spec}}`,
    '\\toprule',
    headers.map(esc).join(' & ') + ' \\\\',
    '\\midrule',
    ...body.map(r => r.join(' & ') + ' \\\\'),
    '\\bottomrule',
    '\\end{tabular}',
  ].join('\n')
}

function Breakdown({
  row,
  target,
  reduction,
  onRunMenu,
}: {
  row: Result
  target?: string
  reduction: StatReduction
  onRunMenu: (run: ResultRun, x: number, y: number) => void
}) {
  const stat = target ? row.metrics[target] : undefined
  const cmp = target ? row.comparisons?.[target] : undefined
  const ev = stat?.eval
  return <div className="breakdown-wrap">
    {(cmp || ev) && (
      <div className="diag-grid">
        {cmp && (
          <div className="diag-card">
            <h4>Comparison diagnostics</h4>
            <div className="diag-items">
              <span>Test: <b>{cmp.test_used}</b> ({cmp.scope_used})</span>
              <span>Raw p: <b>{fmtP(cmp.p_value)}</b> · {cmp.correction} q: <b>{fmtP(cmp.q_value)}</b></span>
              {cmp.mde != null && (
                <span>MDE (80% power): <b>±{number(cmp.mde)}</b></span>
              )}
              {cmp.seeds_for_80pct_power != null && (
                <span>Est. seeds for observed Δ: <b>~{cmp.seeds_for_80pct_power}</b>/method</span>
              )}
              {cmp.paired_wins != null && cmp.paired_n > 0 && (
                <span>Paired seed wins: <b>{cmp.paired_wins}/{cmp.paired_n}</b></span>
              )}
              {cmp.eval_comparison && cmp.scope_used !== 'eval' && (
                <span>
                  Eval-only ({cmp.eval_comparison.method}, N={cmp.eval_comparison.n_items}):{' '}
                  <b>{fmtSigned(cmp.eval_comparison.delta)}</b> (p={fmtP(cmp.eval_comparison.p_value)})
                </span>
              )}
              {cmp.small_n_warning && (
                <span className="warn-text">Small-n warning: permutation/bootstrap discreteness at n={cmp.paired ? cmp.paired_n : stat?.n}.</span>
              )}
            </div>
          </div>
        )}
        {ev && (
          <div className="diag-card">
            <h4>Eval samples & variance split</h4>
            <div className="diag-items">
              <span>
                Eval CI ({ev.method}, N={ev.n_items}{ev.n_seeds > 1 ? ` × ${ev.n_seeds} seeds` : ''}):{' '}
                <b>{fmtNum(ev.mean)}{ev.ci_low != null && ev.ci_high != null ? ` [${fmtNum(ev.ci_low)}, ${fmtNum(ev.ci_high)}]` : ''}</b>
              </span>
              {ev.seed_variance_share != null && ev.eval_variance_share != null && (
                <>
                  <div className="var-bar" title="Training-seed variance vs eval-item sampling noise">
                    <i style={{ width: Math.round(ev.seed_variance_share * 100) + '%' }} />
                    <i style={{ width: Math.round(ev.eval_variance_share * 100) + '%' }} />
                  </div>
                  <small>
                    <b>{Math.round(ev.seed_variance_share * 100)}%</b> training-seed variance ·{' '}
                    <b>{Math.round(ev.eval_variance_share * 100)}%</b> eval noise
                    {ev.eval_variance_share > 0.6
                      ? ' — more eval episodes/items will shrink CI faster than extra seeds.'
                      : ev.seed_variance_share > 0.6
                        ? ' — dominated by training seeds; add seeds rather than eval items.'
                        : ''}
                  </small>
                </>
              )}
              {ev.variance_floor_warning && (
                <span className="warn-text">
                  Warning: seeds agree closer than eval-item noise predicts — naive across-seed CI may under-cover.
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    )}
    <table className="breakdown">
      <thead><tr>
        <th>Seed</th>
        <th>Run</th>
        <th>Status</th>
        <th>Exit code</th>
        <th>{(target || 'Objective') + (reduction === 'tail_mean' ? ' (tail 10%)' : '')}</th>
        <th />
      </tr></thead>
      <tbody>{row.runs.map(run => {
        const reduced = target ? run.reduced_values?.[target] : undefined
        const value = reduced ?? run.objective_value ?? (target ? run.summary[target] : undefined)
        return (
          <tr
            key={run.id}
            className={'run-breakdown-row' + (run.archived ? ' is-archived' : '')}
            onContextMenu={e => {
              e.preventDefault()
              e.stopPropagation()
              onRunMenu(run, e.clientX, e.clientY)
            }}
          >
            <td>
              {run.seed}
              {run.seed_batch > 0 && <span className="tag" style={{ marginLeft: 6 }}>+top-up</span>}
            </td>
            <td>
              <code>{run.run_index != null ? `#${run.run_index}` : run.id.slice(0, 10)}</code>
              {run.retry_number > 1 && <small> · retry #{run.retry_number}</small>}
              {run.provenance?.git_sha && <small> · {run.provenance.git_sha.slice(0, 7)}</small>}
              {run.provenance?.gpu_model && <small> · {run.provenance.gpu_model}</small>}
            </td>
            <td>
              <Badge status={run.status} />
              {run.archived && <span className="tag" style={{ marginLeft: 6 }}>archived</span>}
            </td>
            <td>{run.exit_code ?? '—'}</td>
            <td>{typeof value === 'number' ? number(value) : '—'}</td>
            <td className="row-action-cell">
              <button
                type="button"
                className="ghost-btn row-more"
                aria-label={`Actions for seed ${run.seed}`}
                onClick={e => {
                  e.stopPropagation()
                  const rect = e.currentTarget.getBoundingClientRect()
                  onRunMenu(run, rect.right, rect.bottom + 4)
                }}
              >
                <Icon name="more" size={14} />
              </button>
            </td>
          </tr>
        )
      })}</tbody>
    </table>
  </div>
}

function ResultsTable({ exp }: { exp: Experiment }) {
  const colorAt = useColorAt()
  const [reference, setReference] = useState<string | undefined>(undefined)
  const [estimator, setEstimator] = useState<Estimator>('mean')
  const [reduction, setReduction] = useState<StatReduction>('last')
  const [scope, setScope] = useState<StatScope>('auto')
  const [paired, setPaired] = useState(true)
  const [test, setTest] = useState<StatTest>('t')
  const [correction, setCorrection] = useState<StatCorrection>('holm')
  const [ciLevel, setCiLevel] = useState(0.95)
  const [ropeInput, setRopeInput] = useState('')
  const [includeArchived, setIncludeArchived] = useState(false)
  const [showOpts, setShowOpts] = useState(false)
  const [focusMetricState, setFocusMetric] = useState('')
  const [expanded, setExpanded] = useState(new Set<string>())
  const [copied, setCopied] = useState<'md' | 'tex' | null>(null)
  const [menu, setMenu] = useState<ContextMenuState | null>(null)
  const [driftTarget, setDriftTarget] = useState<{ methodId: string; label: string; drift: MethodDrift } | null>(null)
  const [attachOpen, setAttachOpen] = useState(false)
  const [actionError, setActionError] = useState('')
  const [syncingId, setSyncingId] = useState<string | null>(null)

  const parsedRope = ropeInput.trim() === '' ? undefined : Number(ropeInput)
  const rope = parsedRope != null && Number.isFinite(parsedRope) && parsedRope >= 0 ? parsedRope : undefined

  const query: ResultsQuery = useMemo(() => ({
    reference,
    paired,
    test,
    correction,
    ci_level: ciLevel,
    reduction,
    rope,
    scope,
    include_archived: includeArchived || undefined,
  }), [reference, paired, test, correction, ciLevel, reduction, rope, scope, includeArchived])

  const resource = useResource(api.results(exp.id, query))
  const target = exp.metric?.name
  const closeMenu = useCallback(() => setMenu(null), [])

  function toggle(id: string) {
    const next = new Set(expanded)
    if (!next.delete(id)) next.add(id)
    setExpanded(next)
  }

  async function runAction(fn: () => Promise<unknown>) {
    setActionError('')
    try {
      await fn()
      refresh([{ type: 'experiment_updated', experiment_id: exp.id, project: exp.project }])
    } catch (err) {
      setActionError(String(err instanceof Error ? err.message : err))
    }
  }

  async function pullSeeds(methodId: string) {
    setSyncingId(methodId)
    await runAction(() => api.syncMethodSeeds(exp.id, methodId))
    setSyncingId(null)
  }

  function openMethodMenu(row: Result, isRef: boolean, x: number, y: number) {
    const actions: MenuAction[] = []
    if (!row.all_runs_archived) {
      actions.push({
        id: 'ref',
        label: isRef ? 'Clear reference' : 'Set as reference',
        icon: 'pin',
        onSelect: () => setReference(isRef ? 'none' : row.method_id),
      })
    }
    if (row.drift.has_warning || row.drift.diffs.length > 0) {
      actions.push({
        id: 'drift',
        label: 'Inspect drift / diff',
        icon: 'alert',
        tone: row.drift.reviewed ? 'default' : 'warning',
        onSelect: () => setDriftTarget({ methodId: row.method_id, label: row.label, drift: row.drift }),
      })
    }
    if (row.available_new_seeds.length > 0) {
      const n = row.available_new_seeds.length
      actions.push({
        id: 'pull-seeds',
        label: `Pull +${n} new seed${n === 1 ? '' : 's'}`,
        icon: 'plus',
        tone: 'accent',
        onSelect: () => void pullSeeds(row.method_id),
      })
    }
    if (row.active_run_count > 0) {
      actions.push({
        id: 'archive-runs',
        label: `Archive runs (${row.active_run_count})`,
        icon: 'archive',
        tone: 'warning',
        dividerBefore: actions.length > 0,
        onSelect: () => void runAction(() => api.archiveMethodRuns(row.method_id, { archived: true, experiment_id: exp.id })),
      })
    }
    if (row.archived_run_count > 0) {
      actions.push({
        id: 'restore-runs',
        label: `Restore archived runs (${row.archived_run_count})`,
        icon: 'refresh',
        tone: 'accent',
        dividerBefore: row.active_run_count === 0 && actions.length > 0,
        onSelect: () => void runAction(() => api.archiveMethodRuns(row.method_id, { archived: false, experiment_id: exp.id })),
      })
    }
    setMenu({ x, y, title: row.label, items: actions })
  }

  function openRunMenu(run: ResultRun, x: number, y: number) {
    const actions: MenuAction[] = [
      {
        id: 'curves',
        label: 'View run in curves',
        icon: 'curves',
        onSelect: () => navigate(experimentPath(exp.id) + '?tab=curves&run=' + encodeURIComponent(run.id)),
      },
      {
        id: 'archive',
        label: run.archived ? 'Restore run' : 'Archive run',
        icon: run.archived ? 'refresh' : 'archive',
        tone: run.archived ? 'accent' : 'warning',
        dividerBefore: true,
        onSelect: () => void runAction(() => api.archiveRun(run.id, !run.archived)),
      },
    ]
    setMenu({ x, y, title: `Seed ${run.seed}`, items: actions })
  }

  async function copyTable(data: Results, fmt: 'markdown' | 'latex', metricKey: string | undefined) {
    const text = formatTableExport(data, fmt, estimator, metricKey, scope)
    try {
      await navigator.clipboard.writeText(text)
      setCopied(fmt === 'markdown' ? 'md' : 'tex')
      window.setTimeout(() => setCopied(null), 2000)
    } catch {
      // Fallback ignored if clipboard blocked
    }
  }

  const pct = Math.round(ciLevel * 100)
  const totalArchived = resource.data?.archived_run_count ?? exp.archived_run_count

  return <>
    <div className="row list-controls">
      <label>Reference<select
        value={reference ?? (resource.data?.reference_method_id ?? 'none')}
        onChange={e => setReference(e.target.value)}
      >
        <option value="none">None (CIs only)</option>
        {exp.methods.filter(m => !m.all_runs_archived).map((method, idx) => (
          <option key={method.id} value={method.id}>
            {method.is_baseline ? 'Baseline' : `#${idx + 1} · ${method.label}`}
          </option>
        ))}
      </select></label>
      <label>Estimate<select value={estimator} onChange={e => setEstimator(e.target.value as Estimator)}>
        <option value="mean">Mean ({pct}% CI)</option>
        <option value="iqm">IQM ({pct}% CI)</option>
        <option value="median">Median (IQR)</option>
      </select></label>
      <label>Reduction<select value={reduction} onChange={e => setReduction(e.target.value as StatReduction)}>
        <option value="last">Last</option>
        <option value="tail_mean">Tail 10%</option>
      </select></label>
      {resource.data?.has_eval_samples && (
        <label>Scope<select value={scope} onChange={e => setScope(e.target.value as StatScope)}>
          <option value="auto">Auto</option>
          <option value="seeds">Seeds</option>
          <option value="eval">Eval items</option>
          <option value="hierarchical">Hierarchical</option>
        </select></label>
      )}
      <button aria-expanded={showOpts} onClick={() => setShowOpts(!showOpts)}>
        <Icon name="settings" size={14} />Stats
      </button>
      {totalArchived > 0 && (
        <button
          type="button"
          className="filter-pill"
          aria-pressed={includeArchived}
          onClick={() => setIncludeArchived(v => !v)}
        >
          <Icon name="archive" size={13} />
          Archived <small>{totalArchived}</small>
        </button>
      )}
      <div className="row">
        <button type="button" onClick={() => setAttachOpen(true)}>
          <Icon name="plus" size={14} />Attach method
        </button>
        {resource.data && (
          <>
            <button onClick={() => void copyTable(resource.data!, 'markdown', focusMetricState || target || resource.data!.metric_keys[0])}>
              <Icon name="copy" size={14} />{copied === 'md' ? 'Copied MD' : 'Markdown'}
            </button>
            <button onClick={() => void copyTable(resource.data!, 'latex', focusMetricState || target || resource.data!.metric_keys[0])}>
              <Icon name="copy" size={14} />{copied === 'tex' ? 'Copied LaTeX' : 'LaTeX'}
            </button>
          </>
        )}
        <a className="button" href={api.csv(exp.id, query)} download><Icon name="download" />CSV</a>
      </div>
    </div>
    {actionError && <div className="error" role="alert">{actionError}</div>}
    {showOpts && (
      <div className="panel stats-opts row">
        <label><input type="checkbox" checked={paired} onChange={e => setPaired(e.target.checked)} />Paired seeds</label>
        <label>Test<select value={test} onChange={e => setTest(e.target.value as StatTest)}>
          <option value="t">t-test (paired / Welch)</option>
          <option value="bootstrap">Bootstrap</option>
          <option value="permutation">Permutation</option>
        </select></label>
        <label>Correction<select value={correction} onChange={e => setCorrection(e.target.value as StatCorrection)}>
          <option value="holm">Holm (FWER)</option>
          <option value="bh">Benjamini-Hochberg (FDR)</option>
          <option value="none">None (unadjusted)</option>
        </select></label>
        <label>CI<select value={ciLevel} onChange={e => setCiLevel(Number(e.target.value))}>
          <option value={0.9}>90%</option>
          <option value={0.95}>95%</option>
          <option value={0.99}>99%</option>
        </select></label>
        <label>Min Δ (ROPE)
          <input
            type="number"
            min="0"
            step="any"
            placeholder="off"
            className="rope-input"
            value={ropeInput}
            onChange={e => setRopeInput(e.target.value)}
          />
        </label>
      </div>
    )}
    <Load resource={resource}>{data => {
      const { rows, varying_keys, metric_keys, reference_method_id } = data
      const focusMetric = focusMetricState || (target && metric_keys.includes(target) ? target : metric_keys[0])
      const refRow = reference_method_id ? rows.find(r => r.method_id === reference_method_id) : undefined
      const showCmp = Boolean(refRow && focusMetric)
      const colSpan = 1 + varying_keys.length + metric_keys.length + (showCmp ? 4 : 0)
      return <>
        {showCmp && focusMetric && refRow && (
          <>
            {!target && metric_keys.length > 1 && (
              <div className="row" style={{ marginBottom: 10 }}>
                <label>Compare metric<select value={focusMetric} onChange={e => setFocusMetric(e.target.value)}>
                  {metric_keys.map(k => <option key={k} value={k}>{k}</option>)}
                </select></label>
              </div>
            )}
            <ForestPlot
              rows={rows}
              metric={focusMetric}
              refLabel={refRow.is_baseline ? 'Baseline' : refRow.label}
              ciLevel={data.params.ci_level}
              correction={data.params.correction}
              rope={data.params.rope}
              colorAt={colorAt}
              onSelect={methodId => toggle(methodId)}
            />
          </>
        )}
        <div className="panel results"><table>
          <thead><tr>
            <th>Method</th>
            {varying_keys.map(k => <th key={k}>{k}</th>)}
            {metric_keys.map(k => (
              <th key={k}>{k} {k === target && (exp.metric?.goal === 'minimize' ? '↓' : '↑')}</th>
            ))}
            {showCmp && <>
              <th>Δ vs {refRow!.is_baseline ? 'Baseline' : refRow!.label}</th>
              <th>P(imp)</th>
              <th>{correction === 'none' ? 'p' : 'q'}</th>
              <th>Verdict</th>
            </>}
          </tr></thead>
          <tbody>{rows.map((row, i) => {
            const open = expanded.has(row.method_id)
            const isRef = row.method_id === reference_method_id
            const cmp = focusMetric ? row.comparisons?.[focusMetric] : undefined
            return <Fragment key={row.method_id}>
              <tr
                className={'result' + (isRef ? ' is-ref' : '') + (row.all_runs_archived ? ' is-archived' : '')}
                onClick={() => toggle(row.method_id)}
                onContextMenu={e => {
                  e.preventDefault()
                  openMethodMenu(row, isRef, e.clientX, e.clientY)
                }}
              >
                <td>
                  <div className="row arm-cell">
                    <button aria-expanded={open}><Icon name="chevron" /><i style={{ backgroundColor: colorAt(i) }} />
                      {row.is_baseline ? 'Baseline' : (row.label || '#' + (i + 1))}
                    </button>
                    {isRef && <span className="tag">ref</span>}
                    {row.all_runs_archived && <span className="tag">archived</span>}
                    {row.carried_from_experiment_id && (
                      <Link
                        className="tag carried-tag"
                        href={experimentPath(row.carried_from_experiment_id)}
                        title={'Carried over from ' + (row.carried_from_experiment_name ?? row.carried_from_experiment_id)}
                        onClick={e => e.stopPropagation()}
                      >
                        from {row.carried_from_experiment_name ?? row.carried_from_experiment_id.slice(0, 10)}
                      </Link>
                    )}
                    <DriftBadge
                      drift={row.drift}
                      onClick={() => setDriftTarget({ methodId: row.method_id, label: row.label, drift: row.drift })}
                    />
                    {row.available_new_seeds.length > 0 && (
                      <button
                        type="button"
                        className="mini primary-btn"
                        disabled={syncingId === row.method_id}
                        title={`Pull seeds [${row.available_new_seeds.join(', ')}] into this experiment's snapshot`}
                        onClick={e => {
                          e.stopPropagation()
                          void pullSeeds(row.method_id)
                        }}
                      >
                        <Icon name="plus" size={11} />
                        {syncingId === row.method_id ? 'Pulling…' : `${row.available_new_seeds.length} seed${row.available_new_seeds.length === 1 ? '' : 's'}`}
                      </button>
                    )}
                    {!isRef && !row.all_runs_archived && (
                      <button
                        type="button"
                        className="ghost-btn ref-pick"
                        title="Compare all methods against this method"
                        onClick={e => { e.stopPropagation(); setReference(row.method_id) }}
                      >
                        Set ref
                      </button>
                    )}
                    <button
                      type="button"
                      className="ghost-btn row-more"
                      aria-label={'Actions for ' + row.label}
                      onClick={e => {
                        e.stopPropagation()
                        const rect = e.currentTarget.getBoundingClientRect()
                        openMethodMenu(row, isRef, rect.right, rect.bottom + 4)
                      }}
                    >
                      <Icon name="more" size={14} />
                    </button>
                  </div>
                </td>
                {varying_keys.map(k => (
                  <td key={k}>
                    {Object.hasOwn(row.varying_kwargs, k) ? display(row.varying_kwargs[k]) : <small>—</small>}
                  </td>
                ))}
                {metric_keys.map(k => {
                  const stat = row.metrics[k]
                  const parts = estimateParts(stat, estimator, scope)
                  const isBetter = k === focusMetric && row.comparisons?.[k]?.verdict === 'better'
                  return <td key={k} className={isBetter ? 'best' : ''}>
                    <span>{fmtNum(parts.value)}</span>
                    {parts.lo != null && parts.hi != null && (
                      <small> [{fmtNum(parts.lo)}, {fmtNum(parts.hi)}]</small>
                    )}
                    {stat && (
                      <small className="n-tag">
                        {' '}n={stat.n}{stat.n < stat.n_expected ? `/${stat.n_expected}` : ''}
                        {parts.note ? ` · ${parts.note}` : ''}
                      </small>
                    )}
                  </td>
                })}
                {showCmp && (
                  isRef ? <>
                    <td><small>—</small></td>
                    <td><small>—</small></td>
                    <td><small>—</small></td>
                    <td><span className="tag">ref</span></td>
                  </> : <>
                    <td className={cmp?.verdict === 'better' ? 'best' : cmp?.verdict === 'worse' ? 'failed' : ''}>
                      {fmtSigned(cmp?.delta)}
                      {cmp?.ci_low != null && cmp?.ci_high != null && (
                        <small> [{fmtNum(cmp.ci_low)}, {fmtNum(cmp.ci_high)}]</small>
                      )}
                    </td>
                    <td>
                      {cmp?.prob_improvement != null ? `${Math.round(cmp.prob_improvement * 100)}%` : '—'}
                      {cmp?.paired_wins != null && cmp.paired_n > 0 && (
                        <small> ({cmp.paired_wins}/{cmp.paired_n})</small>
                      )}
                    </td>
                    <td title={cmp?.p_value != null ? `raw p = ${fmtP(cmp.p_value)}` : undefined}>
                      {fmtP(cmp?.q_value)}
                    </td>
                    <td>{cmp ? <VerdictPill cmp={cmp} /> : '—'}</td>
                  </>
                )}
              </tr>
              {open && <tr><td className="expanded" colSpan={colSpan}>
                <Breakdown row={row} target={focusMetric} reduction={reduction} onRunMenu={openRunMenu} />
              </td></tr>}
            </Fragment>
          })}</tbody>
        </table></div>
      </>
    }}</Load>
    <ContextMenu menu={menu} onClose={closeMenu} />
    <DriftDialog
      open={Boolean(driftTarget)}
      experimentId={exp.id}
      project={exp.project}
      methodId={driftTarget?.methodId ?? ''}
      methodLabel={driftTarget?.label ?? ''}
      drift={driftTarget?.drift ?? null}
      onClose={() => setDriftTarget(null)}
    />
    <AttachMethodDialog open={attachOpen} experiment={exp} onClose={() => setAttachOpen(false)} />
  </>
}

function Spec({ exp }: { exp: Experiment }) {
  const [copy, setCopy] = useState('Copy')
  const fixed = Object.fromEntries(Object.entries(exp.base_kwargs).filter(([key]) => !exp.varying_keys.includes(key)))
  const methodsById = new Map(exp.methods.map(m => [m.id, m]))
  const failures = exp.runs.filter(r => ['oom', 'failed', 'preempted'].includes(r.status))
  const executed = exp.runs.filter(r => r.status !== 'pending')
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
    <h2>Failed & preempted runs <small>{failures.length}</small></h2>
    {failures.length ? failures.map(r => {
      const m = methodsById.get(r.method_id)
      return <details className="panel failure" key={r.id}>
        <summary><Icon name="chevron" /><Badge status={r.status} />
          {m?.label ?? r.method_id} · Seed {r.seed}{r.retry_number > 1 ? ` · Retry #${r.retry_number}` : ''} · Exit {r.exit_code ?? '—'}
        </summary>
        <pre>{r.stderr_tail || 'No stderr captured'}</pre>
      </details>
    }) : <Empty>No failed or preempted runs</Empty>}
    {!!executed.length && <details className="panel attempts">
      <summary><Icon name="chevron" />Run provenance <small>{executed.length}</small></summary>
      <div className="details">{executed.map(r =>
        <Properties key={r.id} title={`${methodsById.get(r.method_id)?.label ?? r.method_id} · Seed ${r.seed}${r.retry_number > 1 ? ` #${r.retry_number}` : ''}`}
          values={{ worker: r.worker_id, ...r.provenance }} />)}</div>
    </details>}
  </>
}

export function ExperimentPage({ id, tab, focus }: { id: string; tab: string | null; focus: string | null }) {
  const resource = useResource(api.experiment(id))
  const summaryRes = useResource(api.results(id))
  return <Load resource={resource}>{exp => <>
    <Link className="crumb" href={projectPath(exp.project)}>{exp.project}</Link>
    <Title name={exp.name} actions={<><Progress exp={exp} /><Objective exp={exp} /></>}>
      <span className="method">{exp.sweep_method}</span><Badge status={exp.status} />
    </Title>
    <HypothesisBanner exp={exp} headline={summaryRes.data?.headline} />
    <Tabs active={tab || 'curves'} tabs={[
      ['curves', 'Curves', 'curves'], ['results', 'Results Table', 'table'],
      ['system', 'System & Profiling', 'chip'], ['spec', 'Spec & Errors', 'spec'],
    ]} />
    {tab === 'results' ? <ResultsTable exp={exp} /> : tab === 'spec' ? <Spec exp={exp} /> :
      <Charts exp={exp} id={id} system={tab === 'system'} focus={focus} />}
  </>}</Load>
}
