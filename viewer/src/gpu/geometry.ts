// What the renderer derives from a mesh on the CPU: its bounds, its edges once each, the
// outlines of its tags, the cell values per fine triangle, and values normalised to a range.
import type { Mesh } from '../source/types'

/** An axis-aligned box in um. */
export interface Bounds {
  min: [number, number]
  max: [number, number]
}

/** The bounds of `[V, 2]` vertices; a box of no extent at the origin for none. */
export function bounds(vertices: Float64Array): Bounds {
  if (vertices.length < 2) return { min: [0, 0], max: [0, 0] }
  const min: [number, number] = [Infinity, Infinity]
  const max: [number, number] = [-Infinity, -Infinity]
  for (let k = 0; k + 1 < vertices.length; k += 2) {
    const x = vertices[k] ?? 0
    const y = vertices[k + 1] ?? 0
    if (x < min[0]) min[0] = x
    if (y < min[1]) min[1] = y
    if (x > max[0]) max[0] = x
    if (y > max[1]) max[1] = y
  }
  return { min, max }
}

/** The edges of `triangles` (`[N, 3]`) as vertex pairs `[min, max]`, each edge once. */
export function uniqueEdges(triangles: Uint32Array, vertices: number): Uint32Array {
  const keys = new Float64Array(triangles.length)
  for (let k = 0; k < triangles.length; k += 3) {
    const a = triangles[k] ?? 0
    const b = triangles[k + 1] ?? 0
    const c = triangles[k + 2] ?? 0
    keys[k] = key(a, b, vertices)
    keys[k + 1] = key(b, c, vertices)
    keys[k + 2] = key(c, a, vertices)
  }
  keys.sort()
  const out: number[] = []
  for (let k = 0; k < keys.length; k++) {
    if (k === 0 || keys[k] !== keys[k - 1]) pushPair(out, keys[k] ?? 0, vertices)
  }
  return Uint32Array.from(out)
}

/**
 * The outline of tag `name` of a 2D mesh as vertex pairs: a tag of the edges its pairs; for a
 * tag of the triangles the boundary of its triangles (the edges of exactly one of them).
 */
export function outline(mesh: Mesh, name: string): Uint32Array {
  const facets = mesh.facets.find((tag) => tag.name === name)
  if (facets) return facets.vertices.slice()
  const tag = mesh.tags.find((t) => t.name === name)
  if (!tag) throw new Error(`the mesh has no tag ${name}`)
  const V = mesh.vertices.length / 2
  const keys = new Float64Array(3 * tag.cells.length)
  tag.cells.forEach((t, i) => {
    const a = mesh.cells[3 * t] ?? 0
    const b = mesh.cells[3 * t + 1] ?? 0
    const c = mesh.cells[3 * t + 2] ?? 0
    keys[3 * i] = key(a, b, V)
    keys[3 * i + 1] = key(b, c, V)
    keys[3 * i + 2] = key(c, a, V)
  })
  keys.sort()
  const out: number[] = []
  for (let k = 0; k < keys.length;) {
    let j = k + 1
    while (j < keys.length && keys[j] === keys[k]) j++
    if (j - k === 1) pushPair(out, keys[k] ?? 0, V)
    k = j
  }
  return Uint32Array.from(out)
}

/** Whether `mesh` has a tag (of its cells or its facets) named `name`. */
export function hasTag(mesh: Mesh, name: string): boolean {
  return mesh.tags.some((t) => t.name === name) || mesh.facets.some((t) => t.name === name)
}

/**
 * `[N]` the index into `cellElement` of each fine triangle's coarse element (`mesh.element`), -1
 * for a triangle whose element holds no cells.
 */
export function cellIndexOfTriangles(
  element: BigUint64Array | Uint32Array,
  cellElement: BigUint64Array,
): Int32Array {
  const index = new Map<bigint, number>()
  cellElement.forEach((id, i) => index.set(id, i))
  const out = new Int32Array(element.length)
  for (let t = 0; t < element.length; t++) out[t] = index.get(BigInt(element[t] ?? 0)) ?? -1
  return out
}

/** `[N]` the cell values per fine triangle, NaN where `index` is -1. */
export function perTriangle(index: Int32Array, cells: Float64Array): Float64Array {
  const out = new Float64Array(index.length)
  for (let t = 0; t < index.length; t++) {
    const i = index[t] ?? -1
    out[t] = i < 0 ? NaN : (cells[i] ?? NaN)
  }
  return out
}

/** The normalised value of a missing one (NaN or infinite): not drawn. */
export const INVALID = Math.fround(-1e30)

/**
 * The bound of a normalised value. Not [0, 1]: the GPU interpolates the normalised values over
 * each triangle before the colormap clamps them, so a value beyond the range must stay where it
 * is for the colour to saturate where the field leaves the range (exact P1). The bound only keeps
 * the values finite in f32 and away from `INVALID`; at 1e6 a triangle's saturation boundary is
 * off by at most a millionth of its size. The cost is in the ramp zone of such a triangle, the
 * part of it whose values lie in [0, 1]: there the interpolated value carries the f32 error of
 * its corners, about the bound times 2^-24 (0.06 at 1e6), so its colours can be off by that much
 * of the colormap. That zone is a millionth of the triangle wide: under a pixel unless the
 * triangle is drawn a million pixels wide.
 */
export const NORMALISED_BOUND = 1e6

/**
 * `values` normalised to `[lo, hi]` in f32: lo is 0, hi 1, clamped to +-`NORMALISED_BOUND`.
 * `INVALID` marks the values that are not finite. A range of no width puts its value in the
 * middle.
 */
export function normalise(values: Float64Array, lo: number, hi: number): Float32Array {
  const out = new Float32Array(values.length)
  const width = hi - lo
  for (let k = 0; k < values.length; k++) {
    const v = values[k] ?? NaN
    if (!Number.isFinite(v)) {
      out[k] = INVALID
      continue
    }
    const t = width !== 0 ? (v - lo) / width : v < lo ? 0 : v > lo ? 1 : 0.5
    out[k] = Math.min(Math.max(t, -NORMALISED_BOUND), NORMALISED_BOUND)
  }
  return out
}

function key(a: number, b: number, vertices: number): number {
  return a < b ? a * vertices + b : b * vertices + a
}

function pushPair(out: number[], k: number, vertices: number): void {
  const a = Math.floor(k / vertices)
  out.push(a, k - a * vertices)
}
