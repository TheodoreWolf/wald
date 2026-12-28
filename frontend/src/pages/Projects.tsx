import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { useResource } from '../api/live'
import type { HypothesisStatus, Project } from '../api/types'
import { Badge, Empty, Load, Objective, Progress, Tabs, Title } from '../components/Common'
import { HYPOTHESIS_META, HYPOTHESIS_STATUSES, HypothesisBadge, HypothesisMenu } from '../components/Hypothesis'
import { Icon } from '../components/Icon'
import { experimentPath, Link, projectPath } from '../router'
import { DevList } from './Dev'

function Recent({ name }: { name: string }) {
  const resource = useResource(api.project(name))
  return <Load resource={resource}>{({ experiments }) => experiments.slice(0, 3).map(exp =>
    <Link className="recent" key={exp.id} href={experimentPath(exp.id)}>
      <div className="recent-main">
        <span>{exp.name}</span>
        {exp.hypothesis && <small className="recent-hypothesis">{exp.hypothesis}</small>}
      </div>
      <div className="row recent-badges">
        {exp.hypothesis_status && <HypothesisBadge status={exp.hypothesis_status} />}
        <Badge status={exp.status} />
      </div>
    </Link>)}</Load>
}

function ProjectCard({ project: p }: { project: Project }) {
  // The projects index contains counts only. Load previews as cards approach the viewport.
  const ref = useRef<HTMLElement>(null)
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        setVisible(true)
        observer.disconnect()
      }
    }, { rootMargin: '200px' })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])
  return <article className="panel project" ref={ref}>
    <Link className="project-name" href={projectPath(p.name)}>
      <Icon name="folder" size={22} /><h2>{p.name}</h2><Icon name="arrow" />
    </Link>
    <div className="stats">
      <div><b>{p.experiment_count}</b>Experiments</div>
      <div><b>{p.active_attempts}</b>Active attempts</div>
      <Link href={projectPath(p.name) + '?tab=dev'}><b>{p.active_dev_runs}</b>Active dev</Link>
    </div>
    <h4>Recent experiments</h4>
    {p.experiment_count ? visible && <Recent name={p.name} /> : <p>No experiments yet</p>}
  </article>
}
export function ProjectsPage() {
  const resource = useResource(api.projects())
  return <>
    <Title name="Projects"><small>{resource.data?.projects.length}</small></Title>
    <Load resource={resource}>{({ projects }) => projects.length ?
      <div className="projects">{projects.map(p => <ProjectCard key={p.name} project={p} />)}</div> :
      <Empty>No projects yet. Create an experiment or log a dev run with a project name.</Empty>}</Load>
  </>
}

type VerdictFilter = 'all' | HypothesisStatus | 'unreviewed'

export function ProjectPage({ name, dev }: { name: string; dev: boolean }) {
  const resource = useResource(api.project(name))
  const [filter, setFilter] = useState<VerdictFilter>('all')
  useEffect(() => { setFilter('all') }, [name])

  return <>
    <Link className="crumb" href="/">Projects</Link>
    <Title name={name} />
    <Tabs active={dev ? 'dev' : 'experiments'} tabs={[
      ['experiments', 'Experiments', 'curves', resource.data?.experiment_count],
      ['dev', 'Dev / Debug', 'code', resource.data?.dev_run_count],
    ]} />
    <Load resource={resource}>{({ experiments }) => {
      if (dev) return <DevList project={name} />
      if (!experiments.length) return <Empty>No experiments in this project yet</Empty>
      const counts = {
        all: experiments.length,
        validated: experiments.filter(e => e.hypothesis_status === 'validated').length,
        inconclusive: experiments.filter(e => e.hypothesis_status === 'inconclusive').length,
        false: experiments.filter(e => e.hypothesis_status === 'false').length,
        unreviewed: experiments.filter(e => !e.hypothesis_status).length,
      }
      const visible = filter === 'all' ? experiments
        : filter === 'unreviewed' ? experiments.filter(e => !e.hypothesis_status)
        : experiments.filter(e => e.hypothesis_status === filter)
      const filters: [VerdictFilter, string][] = [
        ['all', 'All'],
        ...HYPOTHESIS_STATUSES.map(s => [s, HYPOTHESIS_META[s].label] as [VerdictFilter, string]),
        ['unreviewed', HYPOTHESIS_META.unreviewed.label],
      ]
      return <>
        <div className="row list-controls hypothesis-filters" role="group" aria-label="Filter by hypothesis verdict">
          {filters.map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={'filter-pill ' + key}
              aria-pressed={filter === key}
              onClick={() => setFilter(prev => prev === key && key !== 'all' ? 'all' : key)}
            >
              {key !== 'all' && <i />}
              {label}
              <small>{counts[key]}</small>
            </button>
          ))}
        </div>
        {visible.length ? <div className="list panel">{visible.map(exp =>
          <article
            key={exp.id}
            className={'experiment item' + (exp.hypothesis_status ? ' verdict-' + exp.hypothesis_status : '')}
          >
            <Link className="exp-main" href={experimentPath(exp.id)}>
              <div className="exp-body">
                <div className="row exp-head">
                  <h3>{exp.name}</h3>
                  <Badge status={exp.status} />
                  <span className="method">{exp.sweep_method}</span>
                  {!!exp.varying_keys.length && <code>{exp.varying_keys.join(', ')}</code>}
                </div>
                {exp.hypothesis ? (
                  <p className="hypothesis-statement">{exp.hypothesis}</p>
                ) : (
                  <p className="hypothesis-statement missing">No hypothesis statement</p>
                )}
              </div>
              <Progress exp={exp} />
              <Objective exp={exp} />
            </Link>
            <div className="exp-aside">
              <HypothesisMenu exp={exp} />
              <Link className="exp-go" href={experimentPath(exp.id)} aria-label={'Open ' + exp.name}>
                <Icon name="chevron" />
              </Link>
            </div>
          </article>)}</div> : <Empty>No {filter} experiments in this project</Empty>}
      </>
    }}</Load>
  </>
}
