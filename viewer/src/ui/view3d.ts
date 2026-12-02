// The view of a 3D result and its state in the page's URL: `view=3d` (the 3D view; else the 2D
// slice), `mode=cutaway` (the mode of the 3D view; another falls back to the cutaway, said), the
// camera `cam=` (orbit.ts `formatOrbit`), `clip=on|off` and the side of the plane the clip keeps,
// `side=below|above`. The plane of the clip is the slice's (`slice=`).
import type { Mode3d } from '../gpu3d/renderer3d'
import type { Vec3 } from '../gpu3d/orbit'
import { formatSlice, type SlicePlane } from '../slice/plane'

/** The 2D slice or the 3D view. */
export type View = '2d' | '3d'

/** The side of the plane the clip keeps. */
export type Side = 'below' | 'above'

/** The modes the 3D view has (the others come with later views). */
export const MODES_3D: readonly Mode3d[] = ['cutaway']

/** The view of `view=`: the 3D view by name, else the 2D slice. */
export function parseView(text: string | undefined): View {
  return text === '3d' ? '3d' : '2d'
}

/** The mode of `mode=`, and what to say when it is one the view does not have. */
export function parseMode(text: string | undefined): { mode: Mode3d; note: string } {
  const known = MODES_3D.find((m) => m === text)
  if (known) return { mode: known, note: '' }
  return {
    mode: 'cutaway',
    note: text ? `The 3D mode ${text} is not known: the cutaway is shown.` : '',
  }
}

/** The clip of `clip=`: on unless `off`. */
export function parseClip(text: string | undefined): boolean {
  return text !== 'off'
}

/** The side of `side=`: below unless `above`. */
export function parseSide(text: string | undefined): Side {
  return text === 'above' ? 'above' : 'below'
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
