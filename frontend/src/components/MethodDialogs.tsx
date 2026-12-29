import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api/client'
import { refresh, useResource } from '../api/live'
import type { CodeDiffSummary, Experiment, MethodDrift } from '../api/types'
import { display } from '../format'
import { Icon } from './Icon'

export function driftSummaryLabel(drift: MethodDrift): string {
  if (drift.touched_imported_files.length > 0) {
    const n = drift.touched_imported_files.length
    return `Code diff · ${n} imported`
  }
  const parts: string[] = []
  if (drift.code_intra || drift.code_vs_other || drift.any_dirty || drift.diffs.length > 0) {
    parts.push(drift.any_dirty && !drift.code_vs_other && !drift.code_intra ? 'Dirty tree' : 'Code diff')
  }
  if (drift.config_missing_keys.length > 0) parts.push(`Config +${drift.config_missing_keys.length}`)
  if (drift.hardware_drift) parts.push('GPU drift')
  if (drift.env_drift) parts.push('Env drift')
  if (drift.topped_up) parts.push('Topped up')
  if (!parts.length) return 'Drift'
  return parts.length === 1 ? parts[0] : `${parts[0]} +${parts.length - 1}`
}

export function DriftBadge({
  drift,
  onClick,
}: {
  drift: MethodDrift
  onClick: () => void
}) {
  if (!drift.has_warning && !drift.diffs.length) return null
  const label = driftSummaryLabel(drift)
  const title = drift.reviewed
    ? 'Marked compatible — click to inspect code, config, and hardware details'
    : 'Click to inspect code diff, config drift, or hardware differences'
  return (
    <button
      type="button"
      className={drift.reviewed ? 'drift-pill reviewed' : 'warn-pill drift-pill'}
      title={title}
      onClick={e => {
        e.stopPropagation()
        onClick()
      }}
    >
      <Icon name={drift.reviewed ? 'check' : 'alert'} size={12} />
      <span>{label}</span>
    </button>
  )
}

function UnifiedDiff({ text }: { text: string }) {
  const lines = text.split('\n')
  return (
    <pre className="diff-view">
      {lines.map((line, i) => {
        const cls = line.startsWith('+++') || line.startsWith('---')
          ? 'diff-file'
          : line.startsWith('@@')
            ? 'diff-hunk'
            : line.startsWith('+')
              ? 'diff-add'
              : line.startsWith('-')
                ? 'diff-del'
                : ''
        return (
          <span key={i} className={cls}>
            {line}
            {'\n'}
          </span>
        )
      })}
    </pre>
  )
}

export function DriftDialog({
  open,
  experimentId,
  project,
  methodId,
  methodLabel,
  drift,
  onClose,
}: {
  open: boolean
  experimentId: string
  project: string
  methodId: string
  methodLabel: string
  drift: MethodDrift | null
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [selectedDiffId, setSelectedDiffId] = useState<string | null>(null)
  const [loadedDiff, setLoadedDiff] = useState<CodeDiffSummary | null>(null)
  const [dirtyBlob, setDirtyBlob] = useState<{ sha: string; content: string } | null>(null)
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (open && drift) {
      setError('')
      setLoadedDiff(null)
      setDirtyBlob(null)
      setSelectedDiffId(drift.diffs[0]?.id ?? null)
      if (!dialog.open) dialog.showModal()
    } else if (dialog.open) {
      dialog.close()
    }
  }, [open, methodId, drift])

  useEffect(() => {
    if (!open || !selectedDiffId) {
      setLoadedDiff(null)
      return
    }
    let cancelled = false
    setLoading(true)
    api.diff(selectedDiffId)
      .then(data => { if (!cancelled) setLoadedDiff(data) })
      .catch(err => { if (!cancelled) setError(String(err)) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [open, selectedDiffId])

  useEffect(() => {
    if (!open || !drift?.dirty_diff_shas.length || selectedDiffId) return
    let cancelled = false
    const sha = drift.dirty_diff_shas[0]
    api.blob(sha)
      .then(res => { if (!cancelled) setDirtyBlob({ sha, content: res.content }) })
      .catch(() => {})
    return () => { cancelled = true }
  }, [open, drift, selectedDiffId])

  async function toggleReviewed() {
    if (!drift) return
    setBusy(true)
    setError('')
    try {
      await api.reviewMethodDrift(experimentId, methodId, !drift.reviewed)
      refresh([{ type: 'experiment_updated', experiment_id: experimentId, project }])
      onClose()
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err))
    } finally {
      setBusy(false)
    }
  }

  const activeDiff = loadedDiff ?? drift?.diffs.find(d => d.id === selectedDiffId) ?? null

  return (
    <dialog ref={ref} className="drift-dialog" aria-label={`Drift & code diff for ${methodLabel}`} onCancel={onClose}>
      <header className="row dialog-head">
        <div>
          <h2>{methodLabel}</h2>
          <small>Code, config, hardware & top-up provenance</small>
        </div>
        <button type="button" className="ghost-btn" aria-label="Close" onClick={onClose}>
          <Icon name="close" size={16} />
        </button>
      </header>

      {drift && (
        <div className="drift-body">
          <div className="diag-grid">
            {(drift.code_intra || drift.code_vs_other || drift.any_dirty || drift.diffs.length > 0) && (
              <div className="diag-card">
                <h4>Code state</h4>
                <div className="diag-items">
                  {drift.git_shas.length > 0 && (
                    <span>
                      Commit{drift.git_shas.length > 1 ? 's' : ''}:{' '}
                      <code>{drift.git_shas.map(s => s.slice(0, 8)).join(', ')}</code>
                    </span>
                  )}
                  {drift.code_intra && <span className="warn-text">Runs within this method used different commits.</span>}
                  {drift.code_vs_other && <span className="warn-text">Commit differs from other methods in this experiment.</span>}
                  {drift.any_dirty && <span className="warn-text">Uncommitted changes (dirty working tree) present on ≥1 run.</span>}
                  {drift.touched_imported_files.length > 0 && (
                    <span>
                      Touched baseline-imported files:{' '}
                      <code>{drift.touched_imported_files.join(', ')}</code>
                    </span>
                  )}
                </div>
              </div>
            )}

            {(drift.config_missing_keys.length > 0 || drift.hardware_drift || drift.env_drift || drift.topped_up) && (
              <div className="diag-card">
                <h4>Environment & sampling</h4>
                <div className="diag-items">
                  {drift.config_missing_keys.length > 0 && (
                    <span>
                      Kwargs unset on this method (added later):{' '}
                      <code>{drift.config_missing_keys.join(', ')}</code>
                    </span>
                  )}
                  {drift.hardware_drift && (
                    <span className="warn-text">
                      Hardware drift ({drift.gpu_models.join(', ') || 'mixed GPUs'}): step curves remain valid,
                      but wall-time and profiling comparisons are not apples-to-apples.
                    </span>
                  )}
                  {drift.env_drift && (
                    <span className="warn-text">Dependency lockfile / package versions differ across runs.</span>
                  )}
                  {drift.topped_up && (
                    <span>
                      Includes topped-up seeds. Safe when driven by variance/MDE; avoid stopping early on borderline p-values.
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>

          {drift.diffs.length > 1 && (
            <div className="row diff-tabs">
              {drift.diffs.map((d, i) => (
                <button
                  key={d.id}
                  type="button"
                  className="mini"
                  aria-pressed={d.id === selectedDiffId}
                  onClick={() => setSelectedDiffId(d.id)}
                >
                  {d.scope_kind === 'method' ? 'Intra-method' : 'Cross-method'} #{i + 1}
                  {d.base_sha && d.head_sha ? ` (${d.base_sha.slice(0, 7)}..${d.head_sha.slice(0, 7)})` : ''}
                </button>
              ))}
            </div>
          )}

          {activeDiff && (
            <div className="diff-section">
              {activeDiff.changed_files.length > 0 && (
                <div className="changed-files">
                  <h4>Changed files ({activeDiff.changed_files.length})</h4>
                  <div className="file-pills">
                    {activeDiff.changed_files.map(f => (
                      <span
                        key={f.path}
                        className={f.imported_by_base ? 'warn-pill' : 'tag'}
                        title={f.imported_by_base ? 'Imported at runtime by baseline' : undefined}
                      >
                        {f.status} {f.path}
                        {f.imported_by_base && ' · imported'}
                      </span>
                    ))}
                  </div>
                </div>
              )}
              {loading ? (
                <p>Loading diff…</p>
              ) : loadedDiff?.diff_text ? (
                <>
                  {loadedDiff.truncated && (
                    <small className="warn-text">Patch truncated at 256 KB; all changed files are listed above.</small>
                  )}
                  <UnifiedDiff text={loadedDiff.diff_text} />
                </>
              ) : activeDiff.base_sha && activeDiff.head_sha ? (
                <div className="diag-card">
                  <small>
                    No patch uploaded (method attached from UI or shallow clone). Inspect locally with:
                  </small>
                  <code>git diff {activeDiff.base_sha.slice(0, 10)}..{activeDiff.head_sha.slice(0, 10)}</code>
                </div>
              ) : null}
            </div>
          )}

          {!activeDiff && dirtyBlob && (
            <div className="diff-section">
              <h4>Working-tree diff (HEAD)</h4>
              <UnifiedDiff text={dirtyBlob.content} />
            </div>
          )}
        </div>
      )}

      {error && <p role="alert">{error}</p>}
      <footer className="row">
        <button type="button" onClick={onClose}>Close</button>
        {drift && (
          <button
            type="button"
            disabled={busy}
            className={drift.reviewed ? '' : 'primary-btn'}
            onClick={() => void toggleReviewed()}
          >
            <Icon name="check" size={14} />
            {drift.reviewed ? 'Unmark compatible' : 'Mark compatible'}
          </button>
        )}
      </footer>
    </dialog>
  )
}

export function AttachMethodDialog({
  open,
  experiment,
  onClose,
}: {
  open: boolean
  experiment: Experiment
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [filter, setFilter] = useState('')
  const [asBaseline, setAsBaseline] = useState(true)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [error, setError] = useState('')

  const resource = useResource(
    api.projectMethods(experiment.project, { experiment_id: experiment.id }),
  )

  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (open) {
      setFilter('')
      setAsBaseline(!experiment.methods.some(m => m.is_baseline))
      setError('')
      resource.retry()
      if (!dialog.open) dialog.showModal()
    } else if (dialog.open) {
      dialog.close()
    }
  }, [open, experiment.id])

  const methods = useMemo(() => {
    const raw = resource.data?.methods ?? []
    const q = filter.trim().toLowerCase()
    return raw.filter(m => {
      if (m.attached) return false
      if (!q) return true
      const hay = [
        m.id,
        m.name ?? '',
        m.entrypoint,
        ...m.experiments.map(e => e.name),
        JSON.stringify(m.resolved_kwargs),
      ].join(' ').toLowerCase()
      return hay.includes(q)
    })
  }, [resource.data, filter])

  async function attach(methodId: string) {
    setBusyId(methodId)
    setError('')
    try {
      await api.attachMethod(experiment.id, { method_id: methodId, is_baseline: asBaseline })
      refresh([{ type: 'experiment_updated', experiment_id: experiment.id, project: experiment.project }])
      onClose()
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err))
    } finally {
      setBusyId(null)
    }
  }

  return (
    <dialog ref={ref} className="attach-dialog" aria-label="Attach existing method" onCancel={onClose}>
      <header className="row dialog-head">
        <div>
          <h2>Attach method</h2>
          <small>Reuse an existing method (and its completed runs) from {experiment.project}</small>
        </div>
        <button type="button" className="ghost-btn" aria-label="Close" onClick={onClose}>
          <Icon name="close" size={16} />
        </button>
      </header>

      <div className="row attach-controls">
        <input
          type="search"
          placeholder="Filter by experiment, name, or kwargs…"
          value={filter}
          onChange={e => setFilter(e.target.value)}
        />
        <label>
          <input type="checkbox" checked={asBaseline} onChange={e => setAsBaseline(e.target.checked)} />
          Set as baseline
        </label>
      </div>

      {error && <p role="alert">{error}</p>}

      <div className="attach-list">
        {!resource.data && !resource.error && <p>Loading project methods…</p>}
        {resource.error && <p role="alert">{resource.error}</p>}
        {resource.data && methods.length === 0 && (
          <p>No other methods available in {experiment.project}.</p>
        )}
        {methods.map(m => {
          const kwPreview = Object.entries(m.resolved_kwargs)
            .slice(0, 5)
            .map(([k, v]) => `${k}=${display(v)}`)
            .join(', ')
          return (
            <div key={m.id} className="attach-item">
              <div className="attach-info">
                <div className="row">
                  <strong>{m.name || m.id}</strong>
                  {m.suggestion_score >= 1.5 && <span className="stat-pill better">Suggested</span>}
                  <span className="tag">
                    {m.completed_seeds.length}/{m.seeds.length} seeds
                  </span>
                  {m.latest_git_sha && <code>{m.latest_git_sha.slice(0, 7)}</code>}
                </div>
                <code>{kwPreview || m.entrypoint}</code>
                {m.experiments.length > 0 && (
                  <small>From {m.experiments.map(e => e.name).slice(0, 2).join(', ')}</small>
                )}
              </div>
              <button
                type="button"
                className="mini primary-btn"
                disabled={busyId !== null}
                onClick={() => void attach(m.id)}
              >
                {busyId === m.id ? 'Attaching…' : 'Attach'}
              </button>
            </div>
          )
        })}
      </div>

      <footer className="row">
        <button type="button" onClick={onClose}>Close</button>
      </footer>
    </dialog>
  )
}
