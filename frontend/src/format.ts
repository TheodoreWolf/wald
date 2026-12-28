export function number(value?: number | null) {
  if (value == null || !Number.isFinite(value)) return '—'
  if (value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 1e6)) return value.toExponential(3)
  return String(Number(value.toPrecision(5)))
}
export function display(value: unknown) {
  if (value === undefined) return '—'
  return typeof value === 'string' ? value : JSON.stringify(value)
}
export function time(value: string) {
  return new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}
export function duration(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds)) return '—'
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return s + 's'
  const m = Math.floor(s / 60)
  const remS = s % 60
  if (m < 60) return remS ? m + 'm ' + remS + 's' : m + 'm'
  const h = Math.floor(m / 60)
  const remM = m % 60
  if (h < 24) return remM ? h + 'h ' + remM + 'm' : h + 'h'
  const d = Math.floor(h / 24)
  const remH = h % 24
  return remH ? d + 'd ' + remH + 'h' : d + 'd'
}
export function relative(iso?: string | null, now = Date.now()) {
  if (!iso) return 'never'
  const ms = Date.parse(iso)
  if (!Number.isFinite(ms)) return '—'
  const s = Math.max(0, Math.round((now - ms) / 1000))
  if (s < 10) return 'just now'
  if (s < 60) return s + 's ago'
  const m = Math.floor(s / 60)
  if (m < 60) return m + 'm ago'
  const h = Math.floor(m / 60)
  if (h < 24) return h + 'h ago'
  return Math.floor(h / 24) + 'd ago'
}
