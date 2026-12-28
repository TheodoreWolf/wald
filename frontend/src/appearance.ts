import { createContext, useContext, useEffect, useLayoutEffect, useMemo, useState } from 'react'

export const backgrounds = { Dark: '#0b0e14', Light: '#f5f7fb' }
export const presets = {
  Mint: '#67e4bd', Cyan: '#52d6f5', Blue: '#86b7ff', Violet: '#af9aff', Orchid: '#e29afa',
  Rose: '#ff92b7', Coral: '#ff867f', Amber: '#ffbb62', Lemon: '#e3e575',
}
export const defaultColors = { background: backgrounds.Dark, accent: presets.Mint }
export type Colors = typeof defaultColors
const storageKey = 'wald.appearance'

export function parseColor(value: unknown) {
  if (typeof value !== 'string' || !/^#?[0-9a-f]{6}$/i.test(value)) return null
  return '#' + value.slice(-6).toLowerCase()
}

function readColors(): Colors {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? 'null')
    const background = parseColor(saved?.background)
    const accent = parseColor(saved?.accent)
    if (background && accent) return { background, accent }
    // Earlier settings stored the accent as primary and the running color as secondary.
    const previous = parseColor(saved?.primary)
    if (previous && parseColor(saved?.secondary)) return { ...defaultColors, accent: previous }
  } catch {
    // Storage can be unavailable or contain invalid JSON.
  }
  return defaultColors
}

function rgb(hex: string) {
  return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16))
}

function luminance(channels: number[]) {
  const [r, g, b] = channels.map(v => v <= 10 ? v / 3294.6 : ((v / 255 + .055) / 1.055) ** 2.4)
  return .2126 * r + .7152 * g + .0722 * b
}

// Keep the selected swatch intact. Shift ink toward black or white only when
// the original color would be hard to read on the dashboard's surfaces.
function ink(hex: string, light: boolean) {
  const channels = rgb(hex)
  const target = light ? 0 : 255
  for (let step = 0; step <= 20; step++) {
    const mix = channels.map(c => Math.round(c + (target - c) * step / 20))
    if (light ? luminance(mix) <= .13 : luminance(mix) >= .31) {
      return '#' + mix.map(c => c.toString(16).padStart(2, '0')).join('')
    }
  }
  return hex
}

function makeTheme({ background, accent }: Colors) {
  const light = luminance(rgb(background)) > .18
  const series = [accent, presets.Blue, presets.Amber, presets.Orchid, presets.Coral,
    presets.Cyan, presets.Lemon, presets.Violet, presets.Mint]
  const palette = [...new Set(series.map(color => ink(color, light)))]
  return {
    scheme: light ? 'light' : 'dark',
    axis: light ? '#536179' : '#98a6bb',
    grid: light ? '#dce2eb' : '#242d3d',
    colorAt: (i: number) => palette[i % palette.length],
  }
}

export const ThemeContext = createContext(makeTheme(defaultColors))
export function useColorAt() {
  return useContext(ThemeContext).colorAt
}

export function useAppearance() {
  const [colors, setColors] = useState(readColors)
  const [saveError, setSaveError] = useState(false)
  const theme = useMemo(() => makeTheme(colors), [colors])

  useLayoutEffect(() => {
    const root = document.documentElement
    root.dataset.theme = theme.scheme
    root.style.setProperty('--primary', colors.background)
    root.style.setProperty('--secondary', colors.accent)
    root.style.setProperty('--accent', theme.colorAt(0))
    root.style.setProperty('--running', theme.colorAt(1))
    document.querySelector('meta[name=theme-color]')?.setAttribute('content', colors.background)
  }, [colors, theme])

  useEffect(() => {
    function sync(event: StorageEvent) {
      if (event.key !== storageKey && event.key !== null) return
      setColors(readColors())
      setSaveError(false)
    }
    window.addEventListener('storage', sync)
    return () => window.removeEventListener('storage', sync)
  }, [])

  function update(next: Colors) {
    setColors(next)
    try {
      if (next.background === defaultColors.background && next.accent === defaultColors.accent) {
        localStorage.removeItem(storageKey)
      } else {
        localStorage.setItem(storageKey, JSON.stringify(next))
      }
      setSaveError(false)
    } catch {
      setSaveError(true)
    }
  }
  return { colors, theme, update, saveError }
}
