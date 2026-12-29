const paths = {
  projects: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  folder: 'M2 6a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z M2 10h20',
  pulse: 'M2 12h5l3-8 4 16 3-8h5',
  code: 'M7 7l-5 5 5 5 M17 7l5 5-5 5 M14 4l-4 16',
  arrow: 'M4 12h16m-7-7 7 7-7 7',
  chevron: 'M9 6l6 6-6 6',
  curves: 'M3 3v17h18M6 15l5-6 4 3 6-8',
  table: 'M3 4h18v16H3z M3 10h18 M3 15h18 M10 10v10',
  chip: 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3 M2 9h3m-3 6h3M19 9h3m-3 6h3',
  spec: 'M5 2h9l5 5v15H5z M14 2v6h5 M9 12h6m-6 4h4',
  copy: 'M9 9h12v12H9z M5 15H3V3h12v2',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  pin: 'M8 3h8l-1 7 4 4v1H5v-1l4-4z M12 15v7',
  delete: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15 M10 10v7m4-7v7',
  drawer: 'M3 4h18v16H3z M10 4v16',
  close: 'M6 6l12 12M6 18 18 6',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 7v5l3 2',
  check: 'M5 13l4 4L19 7',
  help: 'M9.2 9a2.8 2.8 0 1 1 4.4 2.3c-.9.6-1.6 1.1-1.6 2.2m0 3.5h.01',
  circle: 'M12 5a7 7 0 1 0 0 14 7 7 0 0 0 0-14z',
  edit: 'M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z',
  chevronDown: 'M6 9l6 6 6-6',
  server: 'M3 4h18v6H3z M3 14h18v6H3z M7 7h.01 M7 17h.01',
  refresh: 'M21 12a9 9 0 1 1-2.64-6.36L21 8 M21 3v5h-5',
  plus: 'M12 5v14 M5 12h14',
  moon: 'M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z',
  sun: 'M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
  settings: 'M10 2h4l.6 2.5 2.4 1.4 2.5-.7 2 3.5-1.9 1.8v3l1.9 1.8-2 3.5-2.5-.7-2.4 1.4L14 22h-4l-.6-2.5L7 18.1l-2.5.7-2-3.5 1.9-1.8v-3L2.5 8.7l2-3.5 2.5.7 2.4-1.4z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  alert: 'M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z M12 9v4 m0 4h.01',
  archive: 'M21 8v13H3V8 M1 3h22v5H1z M10 12h4',
  more: 'M12 6h.01 M12 12h.01 M12 18h.01',
}
export type SymbolName = keyof typeof paths
export function Icon({ name, size = 16 }: { name: SymbolName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>
}
