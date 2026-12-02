// The slice of a 3D result the viewer shows: an axis and a position on it, um. In the page's URL
// and the element's attribute it is `slice=z:150` (the axis by name, the position rounded to
// 0.1 um). A position is clamped to the mesh's bounds on its axis; a 3D result opens on the
// plane z at mid-height. The picture of a slice is 2D: its axes are the other two in increasing
// order (slice.ts `planeAxes`), drawn as the view draws a 2D mesh (its second axis downwards, as y
// in the slide frame). On a slice across x or y that second axis is z, which reads naturally
// upwards: the picture's coordinate there is minus z (`pictureSign`). The probe, the pins and the
// view take points of the picture; `onPlane` and `inPlane` turn them into 3D points and back.
import type { Bounds } from '../gpu/geometry'
import { planeAxes } from './slice'

export type Axis = 0 | 1 | 2

/** The axes by name, as the URL and the slice bar write them. */
export const AXIS_NAMES = ['x', 'y', 'z'] as const

/** An axis-aligned plane: `x[axis] = position` um. */
export interface SlicePlane {
  axis: Axis
  position: number
}

/** An axis-aligned box in 3D, um. */
export interface Box3 {
  min: [number, number, number]
  max: [number, number, number]
}

/** The box of `[V, 3]` vertices; a box of no extent at the origin for none. */
export function box3(vertices: Float64Array): Box3 {
  if (vertices.length < 3) return { min: [0, 0, 0], max: [0, 0, 0] }
  const min: [number, number, number] = [Infinity, Infinity, Infinity]
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity]
  for (let k = 0; k + 2 < vertices.length; k += 3) {
    for (let a = 0; a < 3; a++) {
      const x = vertices[k + a] ?? 0
      if (x < (min[a] ?? 0)) min[a] = x
      if (x > (max[a] ?? 0)) max[a] = x
    }
  }
  return { min, max }
}

/** `v` rounded to 0.1, as the URL writes it. */
export function tenth(v: number): number {
  const r = Math.round(v * 10) / 10
  return r === 0 ? 0 : r
}

/** `plane` with its position within the box on its axis (NaN: at mid-height). */
export function clampSlice(plane: SlicePlane, box: Box3): SlicePlane {
  const lo = box.min[plane.axis]
  const hi = box.max[plane.axis]
  const p = Number.isFinite(plane.position) ? plane.position : (lo + hi) / 2
  return { axis: plane.axis, position: Math.min(Math.max(p, lo), hi) }
}

/** The slice a 3D result opens on: z at mid-height, to 0.1 um. */
export function defaultSlice(box: Box3): SlicePlane {
  return clampSlice({ axis: 2, position: tenth((box.min[2] + box.max[2]) / 2) }, box)
}

/** `z:150`: the plane as the URL holds it, to 0.1 um. */
export function formatSlice(plane: SlicePlane): string {
  return `${AXIS_NAMES[plane.axis]}:${String(tenth(plane.position))}`
}

/** The plane of `text` (`z:150`); undefined when it is none. */
export function parseSlice(text: string | null | undefined): SlicePlane | undefined {
  const match = /^\s*([xyz])\s*:\s*(\S+)\s*$/.exec(text ?? '')
  if (!match) return undefined
  const axis = AXIS_NAMES.indexOf(match[1] as 'x')
  const position = Number(match[2])
  if (axis < 0 || !Number.isFinite(position)) return undefined
  return { axis: axis as Axis, position }
}

/**
 * The plane of a URL's `text` on a mesh of `box`, clamped to it; the default slice when the text
 * is none.
 */
export function sliceFromUrl(text: string | null | undefined, box: Box3): SlicePlane {
  const plane = parseSlice(text)
  return plane ? clampSlice(plane, box) : defaultSlice(box)
}

/**
 * The sign of the picture's second coordinate on the slices across `axis`: -1 where it is z (on x
 * and y: z upwards), 1 on z (y downwards, as in 2D).
 */
export function pictureSign(axis: Axis): 1 | -1 {
  return axis === 2 ? 1 : -1
}

/** The point of the picture of the plane's point `uw` (its axes' coordinates, `planeAxes`). */
export function toPicture(uw: readonly [number, number], axis: Axis): [number, number] {
  // 0 - w: no -0
  return [uw[0], pictureSign(axis) === 1 ? uw[1] : 0 - uw[1]]
}

/** The plane's point (its axes' coordinates) of the picture's point `xy`. */
export function fromPicture(xy: readonly [number, number], axis: Axis): [number, number] {
  return toPicture(xy, axis)
}

/** The box of the picture of the slices on `axis`: the box's extent on the other two axes. */
export function planeBounds(box: Box3, axis: Axis): Bounds {
  const [u, w] = planeAxes(axis)
  const [lo, hi] = [box.min[w] ?? 0, box.max[w] ?? 0]
  const [y0, y1] = pictureSign(axis) === 1 ? [lo, hi] : [0 - hi, 0 - lo]
  return { min: [box.min[u] ?? 0, y0], max: [box.max[u] ?? 0, y1] }
}

/** The 3D point on `plane` of the picture's point `xy` (um). */
export function onPlane(
  xy: readonly [number, number],
  plane: SlicePlane,
): [number, number, number] {
  const [u, w] = planeAxes(plane.axis)
  const [pu, pw] = fromPicture(xy, plane.axis)
  const out: [number, number, number] = [0, 0, 0]
  out[plane.axis] = plane.position
  out[u] = pu
  out[w] = pw
  return out
}

/** The picture's point of the slices on `axis` where the 3D point `p` lies (along the axis). */
export function inPlane(p: readonly number[], axis: Axis): [number, number] {
  const [u, w] = planeAxes(axis)
  return toPicture([p[u] ?? 0, p[w] ?? 0], axis)
}
