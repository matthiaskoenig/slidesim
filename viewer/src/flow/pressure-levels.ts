// The levels of the pressure lines and their CPU path, shared by the 2D and the 3D view (the 3D
// view's GPU path, gpu3d/contour-pass.ts and shaders/contour.wgsl, follows it step by step; it is
// the oracle of its tests). Self-contained: no imports.
//
// The levels are round values (`niceLevels`): multiples of a step of 1, 2, 2.5 or 5 times a power
// of ten, the one whose count of levels strictly inside the range is nearest `PRESSURE_LINE_LEVELS`
// (the fewer lines on a tie): about ten. A level on a bound of the range (within `CONTOUR_TOL` of
// its span) is left out: a wall at a constant pressure (a Dirichlet wall at the lowest or highest
// pressure) would otherwise draw a line along all of its triangles.
//
// Marching triangles (`marchTriangles`): per triangle and level, a vertex is above the level when
// its value is more than the level by more than `tol` (`CONTOUR_TOL` of the span), below when less
// by more, else on it. A triangle with vertices above and the others below or on it is crossed by
// one segment, between the points of its two edges from the vertex apart (the one alone on its
// side, on counting as below) to the other two, each at `t = (level - below) / (above - below)`
// from the edge's vertex below (clamped to [0, 1]; the same point from either triangle of an edge),
// at a vertex on the level itself (no sliver of a segment beside it). An edge whose two vertices
// are on the level (a ridge, a valley, the border of a plateau on the level, or a slope's line
// through two vertices) is drawn once: by the first triangle on it whose third vertex is above,
// else by the first whose third is below, never by one whose third is on it too. A segment of no
// length is dropped, and so is a triangle with a point twice (no area) or a missing value. So a
// region of a constant value gives no line inside it, however near a level its value is (within
// `tol`), and one along its border where the values beside it differ.

/** The number of pressure levels asked for (`niceLevels`): about this many are drawn. */
export const PRESSURE_LINE_LEVELS = 10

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

/** The extent of the finite values of each array asked for: one pass over it, once. */
const extents = new WeakMap<Float64Array, { lo: number; hi: number }>()

/** The levels of each array asked for, by their count: the same object each time. */
const taken = new WeakMap<Float64Array, Map<number, ContourLevels>>()

/**
 * The levels of the finite values of `values` (`niceLevels`), the same object for the same array
 * and count; none when they are all one.
 */
export function contourLevels(
  values: Float64Array,
  n: number = PRESSURE_LINE_LEVELS,
): ContourLevels | undefined {
  let extent = extents.get(values)
  if (!extent) {
    let lo = Infinity
    let hi = -Infinity
    for (const v of values) {
      if (!Number.isFinite(v)) continue
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
    extent = { lo, hi }
    extents.set(values, extent)
  }
  const { lo, hi } = extent
  if (!(hi > lo)) return undefined
  let known = taken.get(values)
  if (!known) taken.set(values, (known = new Map<number, ContourLevels>()))
  let levels = known.get(n)
  if (!levels) known.set(n, (levels = niceLevels(lo, hi, n)))
  return levels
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
    const va = values[a] ?? NaN
    // a vertex on the level (within `tol`) is the crossing itself: no sliver beside it
    const t =
      Math.abs(vb - value) <= tol
        ? 0
        : Math.abs(va - value) <= tol
          ? 1
          : Math.min(Math.max((value - vb) / (va - vb), 0), 1)
    return Array.from({ length: dim }, (_, k) => at(b, k) + t * (at(a, k) - at(b, k)))
  }
  const V = points.length / dim
  /** The vertices of triangle `t`, and whether it is drawn (no point twice, no missing value). */
  const corners = (t: number) => [0, 1, 2].map((k) => triangles[3 * t + k] ?? 0)
  const drawn = (t: number) => {
    const v = corners(t)
    if (!v.every((i) => Number.isFinite(values[i] ?? NaN))) return false
    const same = (i: number, j: number) =>
      Array.from({ length: dim }, (_, k) => at(v[i] ?? 0, k) === at(v[j] ?? 0, k)).every(Boolean)
    return !(same(0, 1) || same(1, 2) || same(0, 2))
  }
  /** The side of `x` about `value`: 1 above, -1 below, 0 on it (within `tol`). */
  const side = (x: number, value: number) => (x > value + tol ? 1 : x < value - tol ? -1 : 0)
  /** The triangles drawn on each edge (by its two vertices), made when first asked for. */
  let edges: Map<number, number[]> | undefined
  const edgeKey = (a: number, b: number) => Math.min(a, b) * V + Math.max(a, b)
  const trianglesOn = (a: number, b: number): number[] => {
    if (!edges) {
      const made = new Map<number, number[]>()
      for (let t = 0; t < T; t++) {
        if (!drawn(t)) continue
        const v = corners(t)
        for (let k = 0; k < 3; k++) {
          const key = edgeKey(v[k] ?? 0, v[(k + 1) % 3] ?? 0)
          const list = made.get(key)
          if (list) list.push(t)
          else made.set(key, [t])
        }
      }
      edges = made
    }
    return edges.get(edgeKey(a, b)) ?? []
  }
  /**
   * The triangle which draws the edge `a` `b` on `value` (both its vertices on it): of those on
   * it whose third vertex lies above, the first; else of those whose third lies below, the first.
   */
  const drawer = (a: number, b: number, value: number): number | undefined => {
    let below: number | undefined
    for (const t of trianglesOn(a, b)) {
      const third = corners(t).find((i) => i !== a && i !== b) ?? 0
      const s = side(values[third] ?? NaN, value)
      if (s > 0) return t
      if (s < 0) below ??= t
    }
    return below
  }
  for (let t = 0; t < T; t++) {
    if (!drawn(t)) continue
    const v = corners(t)
    const f = v.map((i) => values[i] ?? NaN)
    levels.forEach((value, index) => {
      const sides = f.map((x) => side(x, value))
      const on = sides.filter((x) => x === 0).length
      let ends: number[][]
      if (on === 2) {
        // an edge on the level: drawn once, by the triangle `drawer` names
        const third = sides.findIndex((x) => x !== 0)
        const [i = 0, j = 0] = [0, 1, 2].filter((k) => k !== third).map((k) => v[k] ?? 0)
        const w = v[third] ?? 0
        if (drawer(i, j, value) !== t) return
        ends =
          (sides[third] ?? 0) > 0
            ? [crossing(i, w, value), crossing(j, w, value)]
            : [crossing(w, i, value), crossing(w, j, value)]
      } else {
        const above = sides.map((x) => x > 0)
        const count = above.filter(Boolean).length
        if (count === 0 || count === 3) return
        // the vertex alone on its side, and the other two
        const lone = above.findIndex((x) => x === (count === 1))
        ends = [1, 2].map((d) => {
          const [i, j] = [v[lone] ?? 0, v[(lone + d) % 3] ?? 0]
          return above[lone] ? crossing(j, i, value) : crossing(i, j, value)
        })
      }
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
