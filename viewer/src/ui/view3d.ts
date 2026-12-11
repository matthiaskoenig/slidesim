// The view of a 3D result and its state in the page's URL: `view=3d` (the 3D view; else the 2D
// slice), `mode=cutaway|iso|volume` (the mode of the 3D view; another falls back to the default
// mode of the result, the cutaway of a mesh and the volume of a voxel store, said), the camera
// `cam=` (orbit.ts `formatOrbit`), `clip=on|off` and the side of the plane the clip keeps,
// `side=below|above`. The plane of the clip is the slice's (`slice=`); the levels of
// the iso mode, `iso=`, are iso.ts's. A value which is none of these is shown as the default,
// with a note which says so.
import type { Mode3d } from '../gpu3d/renderer3d'
import type { Vec3 } from '../gpu3d/orbit'
import type { VesselHit } from '../gpu3d/tubes'
import { formatSlice, type Box3, type SlicePlane } from '../slice/plane'

/** The 2D slice or the 3D view. */
export type View = '2d' | '3d'

/** The side of the plane the clip keeps. */
export type Side = 'below' | 'above'

/** The modes the 3D view of a mesh has, the default first. */
export const MODES_3D: readonly Mode3d[] = ['cutaway', 'iso', 'volume']

/** The modes the 3D view of a voxel store has, the default first: no cutaway of its grid yet. */
export const VOXEL_MODES: readonly Mode3d[] = ['volume', 'iso']

/** What a mode shows, in words. */
const MODE_WORDS: Record<Mode3d, string> = {
  cutaway: 'the cutaway',
  iso: 'the iso-surfaces',
  volume: 'the volume',
}

/** `text` with its first letter capitalised. */
function capitalised(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** A value of the URL as the view takes it, and what to say when it is not one it knows. */
export interface Parsed<T> {
  value: T
  /** Empty when the value is known or none. */
  note: string
}

/** The view of `view=`: `2d` or `3d`; else the 2D slice. */
export function parseView(text: string | undefined): Parsed<View> {
  if (text === '3d' || text === '2d') return { value: text, note: '' }
  return {
    value: '2d',
    note: text ? `The view ${text} is not known: the 2D slice is shown.` : '',
  }
}

/** The mode of `mode=` among `modes`; another falls back to the first of them, said. */
export function parseMode(
  text: string | undefined,
  modes: readonly Mode3d[] = MODES_3D,
): Parsed<Mode3d> {
  const known = modes.find((m) => m === text)
  if (known) return { value: known, note: '' }
  const value = modes[0] ?? 'cutaway'
  const shown = MODE_WORDS[value]
  // a mode of a mesh's that a voxel store does not offer
  const other = MODES_3D.find((m) => m === text)
  const note = other
    ? `${capitalised(MODE_WORDS[other])} is not offered for a voxel store yet: ${shown} is shown.`
    : text
      ? `The 3D mode ${text} is not known: ${shown} is shown.`
      : ''
  return { value, note }
}

/** The clip of `clip=`: `on` or `off`; else on. */
export function parseClip(text: string | undefined): Parsed<boolean> {
  if (text === 'on' || text === 'off') return { value: text === 'on', note: '' }
  return {
    value: true,
    note: text ? `The clip ${text} is neither on nor off: the clip is on.` : '',
  }
}

/** The side of `side=`: `below` or `above`; else below. */
export function parseSide(text: string | undefined): Parsed<Side> {
  if (text === 'below' || text === 'above') return { value: text, note: '' }
  return {
    value: 'below',
    note: text ? `The side ${text} is neither below nor above: the side below is kept.` : '',
  }
}

/** The note of a camera of the URL (`cam=`) which is none: the default view instead. */
export function camNote(text: string): string {
  return `The camera ${text} is not one: the default view is shown.`
}

/**
 * The part of the box the 3D view shows: cut by the plane of the clip on the side it keeps when
 * the clip is on, else all of it. The default view fits it.
 */
export function keptBox(box: Box3, plane: SlicePlane, clip: boolean, side: Side): Box3 {
  const min: Box3['min'] = [box.min[0], box.min[1], box.min[2]]
  const max: Box3['max'] = [box.max[0], box.max[1], box.max[2]]
  if (clip) {
    const a = plane.axis
    const p = Math.min(Math.max(plane.position, box.min[a]), box.max[a])
    if (side === 'below') max[a] = p
    else min[a] = p
  }
  return { min, max }
}

/** The centre of box `b`. */
export function boxCentre(b: Box3): Vec3 {
  return [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2]
}

/**
 * The points of the part of a mesh the clip keeps, which its default view fits (`fitOrbit`): of
 * the boundary surface's edges (`edges`, `[E, 2]` vertex pairs of `vertices`, boundary.ts
 * `Surface.edges`), the vertices on the kept side (all of them with the clip off), each once, and
 * where the edges cross the plane. The picture of the kept part is that of the kept part of the
 * boundary and of the cut face, whose outline is the plane's cut of the boundary: its extremes
 * lie among these points. One pass over the boundary's edges, a fraction of the tetrahedra's.
 */
export function keptPoints(
  vertices: Float64Array,
  edges: Uint32Array,
  plane: SlicePlane,
  clip: boolean,
  side: Side,
): Float64Array {
  const a = plane.axis
  const sign = side === 'below' ? 1 : -1
  /** How far vertex `v` lies into the removed side (> 0 removed); none with the clip off. */
  const into = (v: number) => (clip ? sign * ((vertices[3 * v + a] ?? 0) - plane.position) : -1)
  const taken = new Uint8Array(vertices.length / 3)
  const out: number[] = []
  for (let e = 0; e + 1 < edges.length; e += 2) {
    const p = edges[e] ?? 0
    const q = edges[e + 1] ?? 0
    const [dp, dq] = [into(p), into(q)]
    for (const [v, d] of [
      [p, dp],
      [q, dq],
    ] as const) {
      if (d > 0 || taken[v]) continue
      taken[v] = 1
      out.push(vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0)
    }
    if (dp > 0 === dq > 0 || dp === dq) continue
    // the crossing of the edge p q with the plane
    const t = dp / (dp - dq)
    for (let k = 0; k < 3; k++) {
      const x = vertices[3 * p + k] ?? 0
      out.push(x + t * ((vertices[3 * q + k] ?? 0) - x))
    }
  }
  return Float64Array.from(out)
}

/**
 * What a panel of the 3D view shows besides its values, as it reports it once drawn: the plane
 * of the clip and the side it keeps (`3d:z:150:below`), `3d:off` without the clip.
 */
export function scene3d(plane: SlicePlane, clip: boolean, side: Side): string {
  return clip ? `3d:${formatSlice(plane)}:${side}` : '3d:off'
}

/** A point of the surface read under the pointer, and how it was seen. */
export interface Picked {
  um: Vec3
  /** The direction of the view through it, from the eye (a unit vector). */
  ray: Vec3
  /** Two pixels at its depth, um: how far it may lie from the surface drawn. */
  reach: number
  /** The vessel's segment it lies on, where it is on a tube of the vessel trees. */
  vessel?: VesselHit | undefined
}
