import { memo, useState } from 'react'
import { backgrounds, defaultColors, parseColor, presets, useColorAt, type Colors } from '../appearance'
import { Badge, Title } from '../components/Common'
import { Icon } from '../components/Icon'
import { UPlotChart } from '../components/UPlotChart'

function ColorField({ label, description, color, background, onChange }: {
  label: string
  description: string
  color: string
  background?: boolean
  onChange: (value: string) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const invalid = draft !== null && !parseColor(draft)
  return <div className="color-field">
    <div className="color-heading">
      <h3>{label}</h3>
      <p>{description}</p>
      <div className="color-input">
        <input type="color" aria-label={label} title={'Choose ' + label.toLowerCase()}
          value={color} onChange={event => onChange(event.target.value)} />
        <input type="text" aria-label={label + ' hex'} spellCheck={false} autoComplete="off"
          value={draft ?? color} aria-invalid={invalid} onFocus={event => event.target.select()}
          onChange={event => {
            setDraft(event.target.value)
            const next = parseColor(event.target.value)
            if (next) onChange(next)
          }}
          onBlur={() => setDraft(null)}
          onKeyDown={event => {
            if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur()
          }} />
      </div>
    </div>
    <div className={background ? 'scheme-options' : 'swatches'} role="radiogroup" aria-label={label + ' presets'}>
      {Object.entries(background ? backgrounds : presets).map(([name, value]) =>
        <label key={name} title={name}>
          <input type="radio" name={label} aria-label={name} value={value}
            style={background ? undefined : { backgroundColor: value }}
            checked={color === value} onChange={() => onChange(value)} />
          {background ? <><Icon name={name === 'Dark' ? 'moon' : 'sun'} />{name}</>
            : color === value && <Icon name="check" />}
        </label>)}
    </div>
    {invalid && <small role="alert">Enter a six-digit hex color, such as #67E4BD.</small>}
  </div>
}

const completed = [
  1.32, 1.12, 1.16, .91, .86, .73, .78, .65, .56, .61, .48, .42, .45,
  .34, .29, .32, .25, .21, .24, .18, .16, .19, .14, .12, .1,
]
const running = [
  1.46, 1.39, 1.17, 1.22, 1.04, 1.08, .93, .86, .91, .74,
  .69, .74, .6, .56, .61, .53, .47, .5, .42, .39,
]

const Preview = memo(function Preview() {
  const colorAt = useColorAt()
  function line(label: string, y: number[], color: string) {
    return { label, color, x: y.map((_, i) => i * 50), y, y_low: null, y_high: null }
  }
  return <section className="appearance-preview">
    <div className="row">
      <h4>Live preview</h4>
      <Badge status="completed" /><Badge status="running" />
    </div>
    <UPlotChart title="train/loss" axis="step" log={false} lines={[
      line('Completed', completed, colorAt(0)), line('Running', running, colorAt(1)),
    ]} />
  </section>
})

export function SettingsPage({ colors, update, saveError }: {
  colors: Colors
  update: (colors: Colors) => void
  saveError: boolean
}) {
  return <>
    <Title name="Settings" />
    <section className="panel appearance">
      <header>
        <h2>Appearance</h2>
        {saveError ? <p role="alert">Couldn’t save colors. Changes will last until you reload.</p>
          : <p>Changes are saved automatically in this browser.</p>}
        <button onClick={() => update(defaultColors)}><Icon name="refresh" size={15} />Reset to defaults</button>
      </header>
      <div className="appearance-body">
        <div>
          <ColorField label="Primary color" description="Dashboard background" background
            color={colors.background} onChange={background => update({ ...colors, background })} />
          <ColorField label="Secondary color" description="Accent for tabs, highlights and charts"
            color={colors.accent} onChange={accent => update({ ...colors, accent })} />
        </div>
        <Preview />
      </div>
    </section>
  </>
}
