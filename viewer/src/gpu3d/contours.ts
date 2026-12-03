// The pressure lines of the 3D view: contour lines of the steady nodal pressure (P1) at levels
// evenly spaced over its range, on the boundary surface and on the cut face. Their levels, their
// look, and the CPU reference of the lines (marching triangles), which the GPU's (contour-pass.ts,
// shaders/contour.wgsl) follow step by step: the oracle of their tests.
//
// The levels are round values (`niceLevels`): multiples of a step of 1, 2, 2.5 or 5 times a power
// of ten, the one whose count of levels strictly inside the range is nearest `PRESSURE_LINE_LEVELS`
// (the fewer lines on a tie). A level on a bound of the range (within `CONTOUR_TOL` of its span) is
// left out: a wall at a constant pressure (a Dirichlet wall at the lowest or highest pressure)
// would otherwise draw a line along all of its triangles.
//
// Marching triangles: per triangle and level, a vertex is above the level when its value is more
// than the level by more than `tol`, else below (on the level, or within `tol` of it, counts as
// below). A triangle with vertices on both sides is crossed by one segment, between the points of
// its two edges from the vertex apart (the one alone on its side) to the other two, each at
// `t = (level - below) / (above - below)` from the edge's vertex below (clamped to [0, 1]; the
// same point from either triangle of an edge). A segment of no length (two vertices on the level)
// is dropped, and so is a triangle with a point twice (no area) or a missing value. So a region of
// a constant value gives no line, however near a level its value is (within `tol`), and a plateau
// on a level next to a slope gives one line, along its border.
import type { LineStyle } from '../gpu/line-pass'

/** The number of pressure levels asked for (`niceLevels`): about this many are drawn. */
export const PRESSURE_LINE_LEVELS = 10

/** The most levels the GPU takes (shaders/contour.wgsl). */
export const MAX_CONTOUR_LEVELS = 64

/**
 * Within this share of the pressure's span a value counts as on a level (below it), and a level
 * as on a bound of the range: far above the rounding of f32 (the GPU's values), far below a step.
 */
export const CONTOUR_TOL = 1e-6

/** The levels of the lines, ascending, and their spacing. */
export interface ContourLevels {
  levels: number[]
  step: number
}

/** The multiples of a power of ten a step may be. */
const NICE = [1, 2, 2.5, 5]

/**
 * About `n` levels strictly inside `lo` to `hi` (`lo < hi`), at the multiples of a round step
 * (see above).
 */
export function niceLevels(lo: number, hi: number, n: number): ContourLevels {
  const span = hi - lo
  const tol = CONTOUR_TOL * span
  const decade = 10 ** Math.floor(Math.log10(span / n))
  let best: ContourLevels | undefined
  for (const scale of [decade / 10, decade, decade * 10]) {
    for (const nice of NICE) {
      const step = nice * scale
      const levels: number[] = []
      for (let k = Math.ceil((lo + tol) / step); k * step < hi - tol; k++) {
        const level = Number((k * step).toPrecision(12))
        if (level > lo + tol) levels.push(level)
      }
      const off = Math.abs(levels.length - n)
      const bestOff = best ? Math.abs(best.levels.length - n) : Infinity
      if (off < bestOff || (off === bestOff && best && levels.length < best.levels.length)) {
        best = { levels, step: Number(step.toPrecision(12)) }
      }
    }
  }
  return best ?? { levels: [], step: span }
}

/** The levels of the finite values of `values` (`niceLevels`); none when they are all one. */
export function contourLevels(
  values: Float64Array,
  n: number = PRESSURE_LINE_LEVELS,
): ContourLevels | undefined {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  if (!(hi > lo)) return undefined
  return niceLevels(lo, hi, n)
}

/**
 * How many of the ascending `levels` lie within `lo - tol` to `hi + tol`: at most this many lines
 * cross a triangle whose values lie in `lo` to `hi`.
 */
export function levelsCrossing(lo: number, hi: number, levels: readonly number[], tol = 0): number {
  return upper(levels, hi + tol) - lower(levels, lo - tol)
}

/** The first index of `levels` whose level is at least `v`. */
function lower(levels: readonly number[], v: number): number {
  let [a, b] = [0, levels.length]
  while (a < b) {
    const m = (a + b) >> 1
    if ((levels[m] ?? 0) < v) a = m + 1
    else b = m
  }
  return a
}

/** The first index of `levels` whose level is more than `v`. */
function upper(levels: readonly number[], v: number): number {
  let [a, b] = [0, levels.length]
  while (a < b) {
    const m = (a + b) >> 1
    if ((levels[m] ?? 0) <= v) a = m + 1
    else b = m
  }
  return a
}

/** Lines of a field on triangles: segments, and the level and triangle of each. */
export interface ContourLines {
  /** `[k, 2 dim]` the two ends of each segment. */
  segments: Float64Array
  /** `[k]` the index of the level of each segment. */
  level: Uint32Array
  /** `[k]` the triangle of each segment. */
  triangle: Uint32Array
}

/**
 * The lines of `values` (`[V]`, at `points`, `[V, dim]`) on `triangles` (`[T, 3]`) at `levels`,
 * by marching triangles (see above); in the order of the triangles, then of the levels.
 */
export function marchTriangles(
  points: Float64Array,
  dim: 2 | 3,
  triangles: Uint32Array,
  values: Float64Array,
  levels: readonly number[],
  tol: number,
): ContourLines {
  const segments: number[] = []
  const level: number[] = []
  const triangle: number[] = []
  const T = triangles.length / 3
  const at = (v: number, k: number) => points[dim * v + k] ?? NaN
  /** The point of the edge from `b` (below) to `a` (above) on `value`. */
  const crossing = (b: number, a: number, value: number): number[] => {
    const vb = values[b] ?? NaN
    const t = Math.min(Math.max((value - vb) / ((values[a] ?? NaN) - vb), 0), 1)
    return Array.from({ length: dim }, (_, k) => at(b, k) + t * (at(a, k) - at(b, k)))
  }
  for (let t = 0; t < T; t++) {
    const v = [0, 1, 2].map((k) => triangles[3 * t + k] ?? 0)
    const f = v.map((i) => values[i] ?? NaN)
    if (!f.every(Number.isFinite)) continue
    const same = (i: number, j: number) =>
      Array.from({ length: dim }, (_, k) => at(v[i] ?? 0, k) === at(v[j] ?? 0, k)).every(Boolean)
    if (same(0, 1) || same(1, 2) || same(0, 2)) continue
    levels.forEach((value, index) => {
      const above = f.map((x) => x > value + tol)
      const count = above.filter(Boolean).length
      if (count === 0 || count === 3) return
      // the vertex alone on its side, and the other two
      const lone = above.findIndex((x) => x === (count === 1))
      const others = [1, 2].map((d) => (lone + d) % 3)
      const ends = others.map((o) => {
        const [i, j] = [v[lone] ?? 0, v[o] ?? 0]
        return above[lone] ? crossing(j, i, value) : crossing(i, j, value)
      })
      const [p = [], q = []] = ends
      if (p.every((x, k) => x === q[k])) return
      segments.push(...p, ...q)
      level.push(index)
      triangle.push(t)
    })
  }
  return {
    segments: Float64Array.from(segments),
    level: Uint32Array.from(level),
    triangle: Uint32Array.from(triangle),
  }
}

/**
 * The look of the pressure lines: a thin white line in a dark casing, opaque (round caps, so that
 * the segments of a line join), the family of the edges' and the outlines' lines and unlike both
 * (the edges: a faint dark line; the outlines: a tag's colour, 2 px in a 4 px halo). A white core
 * of 1.25 CSS px in a 2.75 px casing of 85 % black reads on every colour of a map.
 */
export const PRESSURE_LINE_STYLES: readonly LineStyle[] = [
  { colour: [0.06, 0.06, 0.06, 1], width: 2.75, extend: 1.375 },
  { colour: [1, 1, 1, 1], width: 1.25, extend: 0.625 },
]

/**
 * Over the volume mode's see-through cloud: the same, faint (as the outlines there), so that the
 * cloud reads through it; the casing keeps the line on a light page where the cloud is clear.
 */
export const FAINT_PRESSURE_LINE_STYLES: readonly LineStyle[] = [
  { colour: [0.06, 0.06, 0.06, 0.3], width: 2.75, extend: 0 },
  { colour: [1, 1, 1, 0.7], width: 1.25, extend: 0 },
]
