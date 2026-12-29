import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Icon, type SymbolName } from './Icon'

export interface MenuAction {
  id: string
  label: string
  icon?: SymbolName
  tone?: 'default' | 'accent' | 'warning' | 'danger'
  disabled?: boolean
  dividerBefore?: boolean
  onSelect: () => void
}

export interface ContextMenuState {
  x: number
  y: number
  title?: string
  items: MenuAction[]
}

export function ContextMenu({
  menu,
  onClose,
}: {
  menu: ContextMenuState | null
  onClose: () => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null)

  useLayoutEffect(() => {
    if (!menu || !ref.current) return
    const rect = ref.current.getBoundingClientRect()
    const pad = 8
    const left = Math.max(pad, Math.min(menu.x, window.innerWidth - rect.width - pad))
    const top = Math.max(pad, Math.min(menu.y, window.innerHeight - rect.height - pad))
    setPos({ left, top })
  }, [menu])

  useEffect(() => {
    if (!menu) {
      setPos(null)
      return
    }
    const first = ref.current?.querySelector<HTMLButtonElement>('[role=menuitem]:not(:disabled)')
    first?.focus()

    function onPointerDown(event: PointerEvent) {
      if (!ref.current?.contains(event.target as Node)) onClose()
    }
    function onKeyDown(event: globalThis.KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        onClose()
      }
    }
    function onScroll() {
      onClose()
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    window.addEventListener('scroll', onScroll, true)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('scroll', onScroll, true)
    }
  }, [menu, onClose])

  if (!menu) return null

  function onMenuKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const items = Array.from(
      ref.current?.querySelectorAll<HTMLButtonElement>('[role=menuitem]:not(:disabled)') ?? [],
    )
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
      onClose()
    }
  }

  return (
    <div
      ref={ref}
      role="menu"
      aria-label={menu.title ?? 'Actions'}
      className="verdict-menu context-menu panel"
      style={{ left: pos?.left ?? menu.x, top: pos?.top ?? menu.y }}
      onKeyDown={onMenuKeyDown}
    >
      {menu.title && <div className="context-menu-title">{menu.title}</div>}
      {menu.items.map(item => (
        <div key={item.id}>
          {item.dividerBefore && <hr />}
          <button
            type="button"
            role="menuitem"
            disabled={item.disabled}
            className={
              'verdict-option ' +
              (item.tone === 'accent'
                ? 'validated'
                : item.tone === 'warning'
                  ? 'inconclusive'
                  : item.tone === 'danger'
                    ? 'false'
                    : '')
            }
            onClick={() => {
              onClose()
              item.onSelect()
            }}
          >
            {item.icon && <Icon name={item.icon} size={14} />}
            <span>{item.label}</span>
          </button>
        </div>
      ))}
    </div>
  )
}
