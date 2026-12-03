// The sizes of the buffers of the pressure lines (contour-pass.ts), on the CPU: the values as the
// GPU takes them, the widest span of a field over a tetrahedron (the reference of the GPU's
// `tet_spans`), the most levels within a span and on the boundary's triangles. No GPU here, so that
// the tests (in Node too) take them.
import { levelsCrossing } from '../flow/pressure-levels'

/** What a missing value is uploaded as (slice.wgsl `MISSING_BELOW` and below). */
export const MISSING = -3e38

/**
 * The lowest and highest finite value of `values`, and the values less the lowest in f32 (a
 * missing one as `MISSING`).
 */
export function fieldInputs(values: Float64Array): {
  lo: number
  hi: number
  inputs: Float32Array<ArrayBuffer>
} {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const inputs = new Float32Array(values.length)
  for (let k = 0; k < values.length; k++) {
    const v = values[k] ?? NaN
    inputs[k] = Number.isFinite(v) ? v - lo : MISSING
  }
  return { lo, hi, inputs }
}

/**
 * The widest span of the values `values` (`[V]`) over one tetrahedron of `cells` (`[N, 4]`); a
 * tetrahedron with a missing value counts none. The CPU reference of the GPU's (`tet_spans`).
 */
export function widestTetSpan(cells: Uint32Array, values: Float64Array): number {
  let widest = 0
  for (let c = 0; c + 3 < cells.length; c += 4) {
    const f = [0, 1, 2, 3].map((k) => values[cells[c + k] ?? 0] ?? NaN)
    const span = Math.max(...f) - Math.min(...f)
    // NaN (a missing value) draws nothing
    if (span > widest) widest = span
  }
  return widest
}

/**
 * The most of the ascending `levels` within a span `widest` wide (and `tol` either side): the most
 * which may cross a tetrahedron of values that far apart; none for a span of none (all of its
 * values on one side of every level).
 */
export function mostWithin(widest: number, levels: readonly number[], tol: number): number {
  if (levels.length === 0 || !(widest > 0)) return 0
  // the most within a span of that width: one which starts at a level
  let most = 0
  for (const from of levels) most = Math.max(most, levelsCrossing(from, from + widest, levels, tol))
  return most
}

/**
 * The most segments of the ascending `levels` on the first `count` of `triangles` (`[T, 3]`):
 * per triangle, the levels its values span (and `tol` either side).
 */
export function mostOnTriangles(
  triangles: Uint32Array,
  count: number,
  values: Float64Array,
  levels: readonly number[],
  tol: number,
): number {
  let total = 0
  for (let t = 0; t < count; t++) {
    const a = values[triangles[3 * t] ?? 0] ?? NaN
    const b = values[triangles[3 * t + 1] ?? 0] ?? NaN
    const c = values[triangles[3 * t + 2] ?? 0] ?? NaN
    const lo = Math.min(a, b, c)
    const hi = Math.max(a, b, c)
    if (hi > lo) total += levelsCrossing(lo, hi, levels, tol)
  }
  return total
}
