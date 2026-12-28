import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { api } from '../api/client'
import { refresh } from '../api/live'
import type { ExperimentSummary, HypothesisStatus, ResultsHeadline } from '../api/types'
import { number } from '../format'
import { Icon, type SymbolName } from './Icon'

export const HYPOTHESIS_STATUSES: readonly HypothesisStatus[] = ['validated', 'inconclusive', 'false']

export const HYPOTHESIS_META: Record<HypothesisStatus | 'unreviewed', { label: string; icon: SymbolName }> = {
  validated: { label: 'Validated', icon: 'check' },
  inconclusive: { label: 'Inconclusive', icon: 'help' },
  false: { label: 'False', icon: 'close' },
  unreviewed: { label: 'Unreviewed', icon: 'circle' },
}

export function HypothesisBadge({ status }: { status: HypothesisStatus }) {
  const meta = HYPOTHESIS_META[status]
  return (
    <span className={'verdict-badge ' + status} title={'Hypothesis: ' + meta.label}>
      <Icon name={meta.icon} size={12} />
      {meta.label}
    </span>
  )
}

export function HypothesisMenu({ exp }: { exp: ExperimentSummary }) {
  const [open, setOpen] = useState(false)
  const [up, setUp] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [optimistic, setOptimistic] = useState<HypothesisStatus | null | undefined>(undefined)
  const wrapRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setOptimistic(undefined)
  }, [exp.id, exp.hypothesis_status])

  useEffect(() => {
    if (!open) return
    const items = menuRef.current?.querySelectorAll<HTMLButtonElement>('[role=menuitemradio]')
    const active = menuRef.current?.querySelector<HTMLButtonElement>('[aria-checked=true]')
    ;(active ?? items?.[0])?.focus()

    function onPointerDown(event: PointerEvent) {
      if (!wrapRef.current?.contains(event.target as Node)) setOpen(false)
    }
    function onKeyDown(event: globalThis.KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        setOpen(false)
        triggerRef.current?.focus()
      }
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const status = optimistic !== undefined ? optimistic : exp.hypothesis_status
  const stateKey = status ?? 'unreviewed'
  const current = HYPOTHESIS_META[stateKey]

  function toggle() {
    if (!open && triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect()
      setUp(window.innerHeight - rect.bottom < 195 && rect.top > 195)
    }
    setOpen(prev => !prev)
  }

  async function choose(next: HypothesisStatus | null) {
    setOpen(false)
    triggerRef.current?.focus()
    if (next === status) return
    setOptimistic(next)
    setBusy(true)
    setError('')
    try {
      await api.editExperiment(exp.id, { hypothesis_status: next })
      refresh([{ type: 'experiment_updated', experiment_id: exp.id, project: exp.project }])
    } catch (e) {
      setOptimistic(undefined)
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  function onMenuKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const items = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>('[role=menuitemradio]') ?? [])
    if (!items.length) return
    const index = items.indexOf(document.activeElement as HTMLButtonElement)
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      items[(index + 1) % items.length].focus()
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      items[(index - 1 + items.length) % items.length].focus()
    } else if (event.key === 'Home') {
      event.preventDefault()
      items[0].focus()
    } else if (event.key === 'End') {
      event.preventDefault()
      items[items.length - 1].focus()
    } else if (event.key === 'Tab') {
      setOpen(false)
    }
  }

  return (
    <div className={'verdict-wrap' + (open ? ' open' : '')} ref={wrapRef}>
      <button
        ref={triggerRef}
        type="button"
        disabled={busy}
        className={'verdict-trigger ' + stateKey}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={'Hypothesis verdict for ' + exp.name + ': ' + current.label}
        onClick={toggle}
        onKeyDown={e => {
          if (e.key === 'ArrowDown' && !open) {
            e.preventDefault()
            toggle()
          }
        }}
      >
        <Icon name={current.icon} size={13} />
        <span>{current.label}</span>
        <Icon name="chevronDown" size={13} />
      </button>
      {open && (
        <div
          ref={menuRef}
          role="menu"
          aria-label={'Set hypothesis verdict for ' + exp.name}
          className={'verdict-menu panel' + (up ? ' up' : '')}
          onKeyDown={onMenuKeyDown}
        >
          {HYPOTHESIS_STATUSES.map(value => {
            const meta = HYPOTHESIS_META[value]
            const selected = status === value
            return (
              <button
                key={value}
                type="button"
                role="menuitemradio"
                aria-checked={selected}
                className={'verdict-option ' + value + (selected ? ' active' : '')}
                onClick={() => void choose(value)}
              >
                <Icon name={meta.icon} size={14} />
                <span>{meta.label}</span>
                {selected && <Icon name="check" size={13} />}
              </button>
            )
          })}
          {status !== null && (
            <>
              <hr />
              <button
                type="button"
                role="menuitemradio"
                aria-checked={false}
                className="verdict-option unreviewed"
                onClick={() => void choose(null)}
              >
                <Icon name="circle" size={14} />
                <span>Clear verdict</span>
              </button>
            </>
          )}
        </div>
      )}
      {error && <small className="verdict-error" role="alert">{error}</small>}
    </div>
  )
}

export function HypothesisBanner({ exp, headline }: { exp: ExperimentSummary; headline?: ResultsHeadline | null }) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(exp.hypothesis ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    setEditing(false)
    setDraft(exp.hypothesis ?? '')
    setError('')
  }, [exp.id])

  useEffect(() => {
    if (editing) inputRef.current?.focus()
  }, [editing])

  function startEdit() {
    setDraft(exp.hypothesis ?? '')
    setError('')
    setEditing(true)
  }

  async function save() {
    setBusy(true)
    setError('')
    const next = draft.trim() || null
    try {
      await api.editExperiment(exp.id, { hypothesis: next })
      setEditing(false)
      refresh([{ type: 'experiment_updated', experiment_id: exp.id, project: exp.project }])
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section
      className={'panel hypothesis-banner' + (exp.hypothesis_status ? ' verdict-' + exp.hypothesis_status : '')}
    >
      <div className="hypothesis-banner-body">
        <div className="row hypothesis-banner-head">
          <h4>Hypothesis</h4>
          {!editing && (
            <button type="button" className="ghost-btn" onClick={startEdit}>
              <Icon name="edit" size={13} />
              {exp.hypothesis ? 'Edit' : 'Add hypothesis'}
            </button>
          )}
        </div>
        {editing ? (
          <div className="hypothesis-editor">
            <textarea
              ref={inputRef}
              rows={2}
              value={draft}
              disabled={busy}
              placeholder="State the falsifiable hypothesis tested by this experiment…"
              onChange={e => setDraft(e.target.value)}
              onKeyDown={e => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault()
                  void save()
                } else if (e.key === 'Escape') {
                  e.preventDefault()
                  setEditing(false)
                }
              }}
            />
            <div className="row">
              <button type="button" disabled={busy} className="primary-btn" onClick={() => void save()}>
                Save
              </button>
              <button type="button" disabled={busy} onClick={() => setEditing(false)}>
                Cancel
              </button>
              {error && <small role="alert">{error}</small>}
            </div>
          </div>
        ) : exp.hypothesis ? (
          <p className="hypothesis-statement">{exp.hypothesis}</p>
        ) : (
          <p className="hypothesis-statement missing">
            No hypothesis statement yet. Add one here or set <code>hypothesis:</code> in the experiment YAML.
          </p>
        )}
        {headline && headline.reference_label && (
          <div className="row hypothesis-stat-readout">
            <code>{headline.metric} vs {headline.reference_label}:</code>
            {headline.better > 0 && <span className="stat-pill better">▲ {headline.better} better</span>}
            {headline.worse > 0 && <span className="stat-pill worse">▼ {headline.worse} worse</span>}
            {headline.ns > 0 && <span className="stat-pill ns">~ {headline.ns} ns</span>}
            {headline.underpowered > 0 && <span className="stat-pill ns">{headline.underpowered} underpowered</span>}
            {headline.best_significant && (
              <small>
                Best: <b>{headline.best_significant.label}</b>{' '}
                ({headline.best_significant.delta > 0 ? '+' : ''}{number(headline.best_significant.delta)}
                {headline.best_significant.ci_low != null && headline.best_significant.ci_high != null &&
                  ` [${number(headline.best_significant.ci_low)}, ${number(headline.best_significant.ci_high)}]`}
                {headline.best_significant.q_value != null &&
                  `, q=${headline.best_significant.q_value < 0.001 ? '<0.001' : number(headline.best_significant.q_value)}`})
              </small>
            )}
            {headline.interim && <span className="warn-pill">Interim</span>}
            {headline.any_variance_floor_warning && (
              <span className="warn-pill" title="Between-seed variance is smaller than expected from eval-item noise alone">
                Seed variance below eval noise floor
              </span>
            )}
          </div>
        )}
      </div>
      <HypothesisMenu exp={exp} />
    </section>
  )
}
