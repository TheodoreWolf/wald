import { useEffect, useRef, useState } from 'react'
import type { Status } from './types'

interface Filters {
  project?: string
  experiment_id?: string
  dev_run_id?: string
  clusters?: boolean
}
const updates = ['metrics', 'run_status', 'experiment_updated', 'dev_updated', 'clusters_updated'] as const
export interface LiveEvent {
  type: typeof updates[number] | 'ping'
  project?: string | null
  experiment_id?: string
  dev_run_id?: string
  attempt_id?: string
  run_kind?: 'attempt' | 'dev'
  run_id?: string
  keys?: string[]
  status?: Status
  deleted?: boolean
  clusters?: string[]
}

export function useSSE(params: Filters, onEvent: (events: LiveEvent[]) => void) {
  const [live, setLive] = useState(false)
  const callback = useRef(onEvent)
  callback.current = onEvent
  const search = new URLSearchParams(
    Object.entries(params).filter((entry): entry is [string, string] => typeof entry[1] === 'string')
  ).toString()
  useEffect(() => {
    let source: EventSource
    let reconnect: number | undefined
    let timer: number | undefined
    let first = 0
    const pending = new Map<string, LiveEvent>()
    function schedule(event: LiveEvent) {
      if (pending.size === 0) first = Date.now()
      const id = event.experiment_id ?? event.dev_run_id ?? ''
      pending.set(event.type + ':' + id, event)
      clearTimeout(timer)
      // Bound the debounce so sustained logging can't starve the charts.
      timer = window.setTimeout(() => {
        callback.current([...pending.values()])
        pending.clear()
      }, Math.min(350, first + 1500 - Date.now()))
    }
    function connect() {
      source = new EventSource('/api/v1/sse' + (search ? '?' + search : ''))
      source.onopen = () => {
        setLive(true)
        updates.forEach(type => schedule({ type }))
      }
      source.addEventListener('ping', () => setLive(true))
      for (const type of updates) source.addEventListener(type, event => {
        try {
          schedule({ ...JSON.parse((event as MessageEvent).data), type })
        } catch {
          schedule({ type })
        }
      })
      source.onerror = () => {
        setLive(false)
        // Native EventSource retries interrupted streams, but stops on e.g. 502.
        if (source.readyState === EventSource.CLOSED) {
          reconnect = window.setTimeout(connect, 3000)
        }
      }
    }
    connect()
    const resume = () => {
      if (!document.hidden) updates.forEach(type => schedule({ type }))
    }
    document.addEventListener('visibilitychange', resume)
    return () => {
      source.close()
      clearTimeout(timer)
      clearTimeout(reconnect)
      document.removeEventListener('visibilitychange', resume)
    }
  }, [search])
  return live
}

const changes = new EventTarget()
export function refresh(events: LiveEvent[]) {
  changes.dispatchEvent(new CustomEvent('refresh', { detail: events }))
}

export interface Resource<T> {
  data?: T
  error?: string
  retry: () => void
}
export interface Endpoint<T> {
  url: string
  scope?: Filters
  read: (signal: AbortSignal) => Promise<T>
}

export function useResource<T>(endpoint: Endpoint<T>, metrics = false): Resource<T> {
  const [state, set] = useState<{ url: string; data?: T; error?: string }>({ url: '' })
  const retry = useRef(() => {})
  const { url } = endpoint
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let busy = false
    let queued = false
    async function load() {
      if (busy) {
        queued = true
        return
      }
      busy = true
      try {
        const data = await endpoint.read(signal)
        if (!signal.aborted) set({ url, data })
      } catch (e) {
        if (!signal.aborted) set(prev => ({
          url, data: prev.url === url ? prev.data : undefined, error: String(e),
        }))
      } finally {
        busy = false
        if (queued && !signal.aborted) {
          queued = false
          void load()
        }
      }
    }
    retry.current = load
    void load()
    function update(event: Event) {
      if (document.hidden) return
      const events = (event as CustomEvent<LiveEvent[]>).detail
      const scope = endpoint.scope
      const relevant = events.some(e => {
        if (e.type === 'clusters_updated') return Boolean(scope?.clusters)
        if (!metrics && e.type === 'metrics') return false
        if (scope?.project && e.project !== undefined && e.project !== scope.project) return false
        if (scope?.experiment_id && (e.dev_run_id || (e.experiment_id && e.experiment_id !== scope.experiment_id))) return false
        if (scope?.dev_run_id && (e.experiment_id || (e.dev_run_id && e.dev_run_id !== scope.dev_run_id))) return false
        return true
      })
      if (relevant) void load()
    }
    changes.addEventListener('refresh', update)
    return () => {
      controller.abort()
      changes.removeEventListener('refresh', update)
    }
  }, [url, metrics])
  return { ...(state.url === url ? state : {}), retry: () => retry.current() }
}
