import { useEffect, useState, type AnchorHTMLAttributes } from 'react'

export const projectPath = (name: string) => '/projects/' + encodeURIComponent(name)
export const experimentPath = (id: string) => '/experiments/' + encodeURIComponent(id)
export const devPath = (id: string) => '/dev/' + encodeURIComponent(id)

export function navigate(href: string, replace = false) {
  if (replace) history.replaceState(null, '', href)
  else history.pushState(null, '', href)
  window.dispatchEvent(new Event('popstate'))
}
export function useRoute() {
  const [url, set] = useState(() => new URL(location.href))
  useEffect(() => {
    const change = () => set(new URL(location.href))
    window.addEventListener('popstate', change)
    return () => window.removeEventListener('popstate', change)
  }, [])
  useEffect(() => { window.scrollTo(0, 0) }, [url.pathname])
  return url
}
export function Link({ href, ...props }: AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) {
  return <a {...props} href={href} onClick={event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    navigate(href)
  }} />
}
