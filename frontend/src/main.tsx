import { createRoot } from 'react-dom/client'
import { api } from './api/client'
import { refresh, useResource, useSSE } from './api/live'
import { ThemeContext, useAppearance } from './appearance'
import { Link, useRoute } from './router'
import { Icon, type SymbolName } from './components/Icon'
import { ActiveExperimentsPage } from './pages/ActiveExperiments'
import { ProjectPage, ProjectsPage } from './pages/Projects'
import { DevPage, DevDetailPage } from './pages/Dev'
import { ExperimentPage } from './pages/Experiment'
import { SettingsPage } from './pages/Settings'
import './style.css'

const nav: [string, string, SymbolName][] = [
  ['/', 'Projects', 'projects'], ['/dev', 'Dev / Debug', 'code'], ['/active', 'Active Experiments', 'pulse'],
]
function App() {
  const { pathname, searchParams } = useRoute()
  const [section, part, extra] = pathname.split('/').filter(Boolean)
  const id = part && decodeURIComponent(part)
  const tab = searchParams.get('tab')
  const current = !section || section === 'projects' || section === 'experiments' ? '/' : '/' + section
  const appearance = useAppearance()
  const active = useResource(api.active())
  const count = active.data && active.data.runs.length + active.data.dev_runs.length
  const live = useSSE({}, refresh)
  function page() {
    if (!extra) {
      if (!section) return <ProjectsPage />
      if (section === 'active' && !id) return <ActiveExperimentsPage />
      if (section === 'settings' && !id) return <SettingsPage {...appearance} />
      if (section === 'projects' && id) return <ProjectPage name={id} dev={tab === 'dev'} />
      if (section === 'dev') return id ? <DevDetailPage id={id} tab={tab} /> : <DevPage project={searchParams.get('project') || undefined} />
      if (section === 'experiments' && id) {
        return <ExperimentPage id={id} tab={tab} focus={searchParams.get('run') || searchParams.get('attempt')} />
      }
    }
    return <p>Page not found. <Link href="/">View projects</Link></p>
  }
  return <ThemeContext value={appearance.theme}>
    <header className="top"><div className="shell">
      <Link className="brand" href="/"><img src="/wald.svg" width="40" height="40" alt="" />wald</Link>
      <nav>{nav.map(([path, label, icon]) =>
        <Link href={path} key={path} aria-current={current === path ? 'page' : undefined}>
          <Icon name={icon} size={17} />{label}
          {path === '/active' && <small>{count ?? '–'}</small>}
        </Link>)}</nav>
      <div className="top-actions">
        <span role="status" className={'live' + (live ? ' online' : '')}><i />{live ? 'Live' : 'Reconnecting'}</span>
        <Link className="settings-link" href="/settings" aria-label="Settings" aria-current={current === '/settings' ? 'page' : undefined}>
          <Icon name="settings" size={17} /><span>Settings</span>
        </Link>
      </div>
    </div></header>
    <main className="shell" key={pathname}>{page()}</main>
  </ThemeContext>
}
createRoot(document.getElementById('root')!).render(<App />)
