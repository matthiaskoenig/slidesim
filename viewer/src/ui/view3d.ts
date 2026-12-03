// The view of a 3D result and its state in the page's URL: `view=3d` (the 3D view; else the 2D
// slice), `mode=cutaway|iso` (the mode of the 3D view; another falls back to the cutaway, said),
// the camera `cam=` (orbit.ts `formatOrbit`), `clip=on|off` and the side of the plane the clip
// keeps, `side=below|above`. The plane of the clip is the slice's (`slice=`); the levels of the
// iso mode, `iso=`, are iso.ts's. A value which is none of these is shown as the default, with a
// note which says so.
import type { Mode3d } from '../gpu3d/renderer3d'
import type { Vec3 } from '../gpu3d/orbit'
import { formatSlice, type Box3, type SlicePlane } from '../slice/plane'
import type { Mesh } from '../source/types'

/** The 2D slice or the 3D view. */
export type View = '2d' | '3d'

/** The side of the plane the clip keeps. */
export type Side = 'below' | 'above'

/** The modes the 3D view has (the volume comes with a later view). */
export const MODES_3D: readonly Mode3d[] = ['cutaway', 'iso']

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

/** The mode of `mode=`; another falls back to the cutaway. */
export function parseMode(text: string | undefined): Parsed<Mode3d> {
  const known = MODES_3D.find((m) => m === text)
  if (known) return { value: known, note: '' }
  return {
    value: 'cutaway',
    note: text ? `The 3D mode ${text} is not known: the cutaway is shown.` : '',
  }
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

/**
 * The points of the part of `mesh` the clip keeps, which its default view fits (`fitOrbit`): the
 * vertices on the kept side (all of them with the clip off), and where the edges of the
 * tetrahedra cross the plane. The picture of the kept part is that of its boundary, the kept part
 * of the boundary surface and the cut face, whose corners are among these points; the others lie
 * inside it and move none of its extremes, so these fit the view as the boundary's would, without
 * waiting for the boundary (found on a worker).
 */
export function keptPoints(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  plane: SlicePlane,
  clip: boolean,
  side: Side,
): Float64Array {
  const { vertices, cells } = mesh
  if (!clip) return Float64Array.from(vertices)
  const a = plane.axis
  const sign = side === 'below' ? 1 : -1
  /** How far each vertex lies into the removed side (> 0 removed). */
  const nv = vertices.length / 3
  const into = new Float64Array(nv)
  const out: number[] = []
  for (let v = 0; v < nv; v++) {
    into[v] = sign * ((vertices[3 * v + a] ?? 0) - plane.position)
    if ((into[v] ?? 0) <= 0)
      out.push(vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0)
  }
  for (let c = 0; c + 3 < cells.length; c += 4) {
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 4; j++) {
        const p = cells[c + i] ?? 0
        const q = cells[c + j] ?? 0
        const [dp, dq] = [into[p] ?? 0, into[q] ?? 0]
        if (dp > 0 === dq > 0 || dp === dq) continue
        // the crossing of the edge p q with the plane
        const t = dp / (dp - dq)
        for (let k = 0; k < 3; k++) {
          const x = vertices[3 * p + k] ?? 0
          out.push(x + t * ((vertices[3 * q + k] ?? 0) - x))
        }
      }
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
}
