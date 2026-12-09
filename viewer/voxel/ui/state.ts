// The voxel viewer's view state, kept in the page's URL (`?v=`, JSON) so that a view can be shared:
// the stores, the panels (store, image, view, slice axis, colormap, a pinned range, how the vessels
// are drawn), the time index, the slice positions, the 3D camera, the 2D slice's zoom, and
// playback's speed and loop.
import { COLORMAP_NAMES, type ColormapName } from '../../src/gpu/colormap'
import type { Orbit } from '../../src/gpu3d/orbit'
import type { RangeChoice } from './ranges'

/** A panel's view: the volume, a slice, or iso-surfaces in 3D. */
export type PanelViewMode = 'volume' | 'slice' | 'iso'

/** How a 3D view draws the vessels: as tubes of their radii, as lines, or not. */
export type VesselStyle = 'tubes' | 'lines' | 'none'
export const VESSEL_STYLES: readonly VesselStyle[] = ['tubes', 'lines', 'none']

/** What the vessels are coloured by: their lumen concentration of the panel's field, or tree. */
export type VesselColour = 'lumen' | 'tree'
export const VESSEL_COLOURS: readonly VesselColour[] = ['lumen', 'tree']

/** Playback's speeds, output times per second. */
export const SPEEDS: readonly number[] = [0.5, 1, 2, 5, 10]
/** Playback's speed where the state names none. */
export const DEFAULT_SPEED = 1

export interface PanelState {
  store: number
  image: string
  view: PanelViewMode
  /** The slice's normal: 0 x, 1 y, 2 z. */
  axis: 0 | 1 | 2
  colormap: ColormapName
  /** A pinned range; else the image's default. */
  range?: RangeChoice
  /** The image whose iso-lines a slice shows (the pressure lines), by name. */
  lines?: string
  /** The iso-surfaces' levels of the iso view; else levels inside the range. */
  iso?: number[]
  /** The flow layers: flow lines from seeds on the slice plane, arrows of the velocity. */
  flow?: { lines?: boolean; arrows?: boolean }
  /** The cutaway of the volume and the iso-surfaces: what lies before the slice plane is cut. */
  cut?: boolean
  /** How a 3D view draws the vessels; else as tubes. */
  vessels?: VesselStyle
  /** What the vessels are coloured by; else their lumen concentration. */
  vesselColour?: VesselColour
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
  /** Playback's speed, output times per second (one of `SPEEDS`); else `DEFAULT_SPEED`. */
  speed?: number
  /** Playback starts again at the first time after the last; else it stops there. */
  loop?: boolean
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

function isFlow(v: unknown): boolean {
  if (typeof v !== 'object' || v === null) return false
  const f = v as Record<string, unknown>
  return (
    (f.lines === undefined || typeof f.lines === 'boolean') &&
    (f.arrows === undefined || typeof f.arrows === 'boolean')
  )
}

function isPanel(v: unknown): v is PanelState {
  if (typeof v !== 'object' || v === null) return false
  const p = v as Record<string, unknown>
  return (
    typeof p.store === 'number' &&
    Number.isInteger(p.store) &&
    p.store >= 0 &&
    typeof p.image === 'string' &&
    (p.view === 'volume' || p.view === 'slice' || p.view === 'iso') &&
    (p.axis === 0 || p.axis === 1 || p.axis === 2) &&
    (COLORMAP_NAMES as readonly unknown[]).includes(p.colormap) &&
    (p.lines === undefined || typeof p.lines === 'string') &&
    (p.iso === undefined ||
      (Array.isArray(p.iso) &&
        p.iso.length >= 1 &&
        p.iso.length <= 4 &&
        p.iso.every((l) => typeof l === 'number' && Number.isFinite(l)))) &&
    (p.flow === undefined || isFlow(p.flow)) &&
    (p.cut === undefined || typeof p.cut === 'boolean') &&
    (p.vessels === undefined || (VESSEL_STYLES as readonly unknown[]).includes(p.vessels)) &&
    (p.vesselColour === undefined ||
      (VESSEL_COLOURS as readonly unknown[]).includes(p.vesselColour))
  )
}

/** A state as the URL may hold it: its time may be missing. */
type StateText = Omit<ViewState, 'time'> & { time?: number }

function isState(v: unknown): v is StateText {
  if (typeof v !== 'object' || v === null) return false
  const s = v as Record<string, unknown>
  return (
    Array.isArray(s.stores) &&
    Array.isArray(s.panels) &&
    (s.time === undefined || typeof s.time === 'number') &&
    Array.isArray(s.slice)
  )
}

/** The state of `text` parsed, where it is one; else undefined. */
function parseState(text: string | null | undefined): StateText | undefined {
  if (!text) return undefined
  try {
    const parsed: unknown = JSON.parse(text)
    return isState(parsed) ? parsed : undefined
  } catch {
    return undefined
  }
}

/**
 * The state of `text` (the URL's `v`); the default where it is missing or broken. A time it does
 * not name is the first (`timeNamed` tells); a speed it does not offer, or a loop not on or off,
 * is left out (the defaults).
 */
export function decodeState(text: string | null | undefined): ViewState {
  const parsed = parseState(text)
  if (!parsed) return defaultState([])
  const { speed, loop, ...rest } = parsed
  return {
    ...rest,
    time: parsed.time ?? 0,
    // a panel the viewer cannot draw (a colormap, view or axis it does not know) is dropped
    panels: (parsed.panels as unknown[]).filter(isPanel),
    ...(speed !== undefined && SPEEDS.includes(speed) ? { speed } : {}),
    ...(typeof loop === 'boolean' ? { loop } : {}),
  }
}

/** Whether the state of `text` names a time (a fresh view opens where its first image shows). */
export function timeNamed(text: string | null | undefined): boolean {
  return parseState(text)?.time !== undefined
}
