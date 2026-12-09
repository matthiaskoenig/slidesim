// The voxel viewer's view state, kept in the page's URL (`?v=`, JSON) so that a view can be shared:
// the stores, the panels (store, image, view, slice axis, colormap, a pinned range), the time
// index, the slice positions, the 3D camera and the 2D slice's zoom.
import { COLORMAP_NAMES, type ColormapName } from '../../src/gpu/colormap'
import type { Orbit } from '../../src/gpu3d/orbit'
import type { RangeChoice } from './ranges'

export interface PanelState {
  store: number
  image: string
  view: 'volume' | 'slice'
  /** The slice's normal: 0 x, 1 y, 2 z. */
  axis: 0 | 1 | 2
  colormap: ColormapName
  /** A pinned range; else the image's default. */
  range?: RangeChoice
}

export interface ViewState {
  stores: string[]
  panels: PanelState[]
  /** The output time's index. */
  time: number
  /** The slice positions along x, y and z, um. */
  slice: [number, number, number]
  orbit?: Orbit
  /** The 2D slice view per axis (`'0'` x, `'1'` y, `'2'` z): its centre in the plane, um, and its scale. */
  zooms?: Partial<Record<'0' | '1' | '2', Zoom>>
}

export interface Zoom {
  centre: [number, number]
  umPerPixel: number
}

export function defaultState(stores: string[]): ViewState {
  return { stores, panels: [], time: 0, slice: [0, 0, 0] }
}

export function encodeState(state: ViewState): string {
  return JSON.stringify(state)
}

function isPanel(v: unknown): v is PanelState {
  if (typeof v !== 'object' || v === null) return false
  const p = v as Record<string, unknown>
  return (
    typeof p.store === 'number' &&
    Number.isInteger(p.store) &&
    p.store >= 0 &&
    typeof p.image === 'string' &&
    (p.view === 'volume' || p.view === 'slice') &&
    (p.axis === 0 || p.axis === 1 || p.axis === 2) &&
    (COLORMAP_NAMES as readonly unknown[]).includes(p.colormap)
  )
}

function isState(v: unknown): v is ViewState {
  if (typeof v !== 'object' || v === null) return false
  const s = v as Record<string, unknown>
  return (
    Array.isArray(s.stores) &&
    Array.isArray(s.panels) &&
    typeof s.time === 'number' &&
    Array.isArray(s.slice)
  )
}

/** The state of `text` (the URL's `v`); the default where it is missing or broken. */
export function decodeState(text: string | null | undefined): ViewState {
  if (!text) return defaultState([])
  try {
    const parsed: unknown = JSON.parse(text)
    if (!isState(parsed)) return defaultState([])
    // a panel the viewer cannot draw (a colormap, view or axis it does not know) is dropped
    return { ...parsed, panels: (parsed.panels as unknown[]).filter(isPanel) }
  } catch {
    return defaultState([])
  }
}
