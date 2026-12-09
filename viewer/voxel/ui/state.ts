// The voxel viewer's view state, kept in the page's URL (`?v=`, JSON) so that a view can be shared:
// the stores, the panels (store, image, view, slice axis, colormap, a pinned range), the time
// index, the slice positions, the 3D camera and the 2D slice's zoom.
import type { ColormapName } from '../../src/gpu/colormap'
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
  /** The 2D slice view: its centre in the plane, um, and its scale. */
  zoom?: { centre: [number, number]; umPerPixel: number }
}

export function defaultState(stores: string[]): ViewState {
  return { stores, panels: [], time: 0, slice: [0, 0, 0] }
}

export function encodeState(state: ViewState): string {
  return JSON.stringify(state)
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
    return isState(parsed) ? parsed : defaultState([])
  } catch {
    return defaultState([])
  }
}
