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
  const T = triangles.length / 3
  const V = points.length / dim
  const ascending = levels.every((value, k) => k === 0 || (levels[k - 1] ?? NaN) <= value)
  // the segments, their levels and triangles, in buffers which double when full: no allocation
  // per triangle (the 2D view marches every slice)
  let segments = new Float64Array(2 * dim * 64)
  let level = new Uint32Array(64)
  let triangle = new Uint32Array(64)
  let count = 0
  const grow = () => {
    if (count < level.length) return
    const more = new Float64Array(2 * segments.length)
    more.set(segments)
    segments = more
    const levelMore = new Uint32Array(2 * level.length)
    levelMore.set(level)
    level = levelMore
    const triangleMore = new Uint32Array(2 * triangle.length)
    triangleMore.set(triangle)
    triangle = triangleMore
  }
  /** The point of the edge from `b` (below) to `a` (above) on `value`, into `segments` at `out`. */
  const crossing = (b: number, a: number, value: number, out: number) => {
    const vb = values[b] ?? NaN
    const va = values[a] ?? NaN
    // a vertex on the level (within `tol`) is the crossing itself: no sliver beside it
    const t =
      Math.abs(vb - value) <= tol
        ? 0
        : Math.abs(va - value) <= tol
          ? 1
          : Math.min(Math.max((value - vb) / (va - vb), 0), 1)
    for (let k = 0; k < dim; k++) {
      const pb = points[dim * b + k] ?? NaN
      segments[out + k] = pb + t * ((points[dim * a + k] ?? NaN) - pb)
    }
  }
  /** Whether points `i` and `j` are the same. */
  const same = (i: number, j: number) => {
    for (let k = 0; k < dim; k++) if (points[dim * i + k] !== points[dim * j + k]) return false
    return true
  }
  /** Whether triangle `t` is drawn: no point twice, no missing value. */
  const drawn = (t: number) => {
    const [a = 0, b = 0, c = 0] = [triangles[3 * t], triangles[3 * t + 1], triangles[3 * t + 2]]
    const finite =
      Number.isFinite(values[a] ?? NaN) &&
      Number.isFinite(values[b] ?? NaN) &&
      Number.isFinite(values[c] ?? NaN)
    return finite && !(same(a, b) || same(b, c) || same(a, c))
  }
  /** The side of `x` about `value`: 1 above, -1 below, 0 on it (within `tol`). */
  const side = (x: number, value: number) => (x > value + tol ? 1 : x < value - tol ? -1 : 0)
  /**
   * The edges of the drawn triangles (by their two vertices, `min * V + max`) and the triangle of
   * each, sorted by edge, then triangle: made when first asked for (an edge on a level is rare).
   */
  let edges: { keys: Float64Array; triangles: Uint32Array } | undefined
  const edgesNow = () => {
    if (edges) return edges
    const keys = new Float64Array(3 * T)
    const of = new Uint32Array(3 * T)
    let n = 0
    for (let t = 0; t < T; t++) {
      if (!drawn(t)) continue
      for (let k = 0; k < 3; k++) {
        const a = triangles[3 * t + k] ?? 0
        const b = triangles[3 * t + ((k + 1) % 3)] ?? 0
        keys[n] = Math.min(a, b) * V + Math.max(a, b)
        of[n++] = t
      }
    }
    const order = new Uint32Array(n)
    for (let k = 0; k < n; k++) order[k] = k
    order.sort((x, y) => (keys[x] ?? 0) - (keys[y] ?? 0) || (of[x] ?? 0) - (of[y] ?? 0))
    edges = { keys: new Float64Array(n), triangles: new Uint32Array(n) }
    for (let k = 0; k < n; k++) {
      edges.keys[k] = keys[order[k] ?? 0] ?? 0
      edges.triangles[k] = of[order[k] ?? 0] ?? 0
    }
    return edges
  }
  /**
   * The triangle which draws the edge `a` `b` on `value` (both its vertices on it): of those on
   * it whose third vertex lies above, the first; else of those whose third lies below, the first.
   */
  const drawer = (a: number, b: number, value: number): number | undefined => {
    const { keys, triangles: on } = edgesNow()
    const key = Math.min(a, b) * V + Math.max(a, b)
    let [lo, hi] = [0, keys.length]
    while (lo < hi) {
      const m = (lo + hi) >> 1
      if ((keys[m] ?? 0) < key) lo = m + 1
      else hi = m
    }
    let below: number | undefined
    for (let e = lo; e < keys.length && keys[e] === key; e++) {
      const t = on[e] ?? 0
      let third = 0
      for (let k = 0; k < 3; k++) {
        const v = triangles[3 * t + k] ?? 0
        if (v !== a && v !== b) {
          third = v
          break
        }
      }
      const s = side(values[third] ?? NaN, value)
      if (s > 0) return t
      if (s < 0) below ??= t
    }
    return below
  }
  for (let t = 0; t < T; t++) {
    if (!drawn(t)) continue
    const v0 = triangles[3 * t] ?? 0
    const v1 = triangles[3 * t + 1] ?? 0
    const v2 = triangles[3 * t + 2] ?? 0
    const f0 = values[v0] ?? NaN
    const f1 = values[v1] ?? NaN
    const f2 = values[v2] ?? NaN
    // of ascending levels those which may cross it (the others leave all three vertices on one
    // side, a margin of `tol` beyond the rounding of its test), else all
    const first = ascending ? lower(levels, Math.min(f0, f1, f2) - 2 * tol) : 0
    const last = ascending ? upper(levels, Math.max(f0, f1, f2) + 2 * tol) : levels.length
    for (let index = first; index < last; index++) {
      const value = levels[index] ?? NaN
      const s0 = side(f0, value)
      const s1 = side(f1, value)
      const s2 = side(f2, value)
      grow()
      const out = 2 * dim * count
      if ((s0 === 0 ? 1 : 0) + (s1 === 0 ? 1 : 0) + (s2 === 0 ? 1 : 0) === 2) {
        // an edge on the level: drawn once, by the triangle `drawer` names
        const [i, j, w, sw] =
          s0 !== 0 ? [v1, v2, v0, s0] : s1 !== 0 ? [v0, v2, v1, s1] : [v0, v1, v2, s2]
        if (drawer(i, j, value) !== t) continue
        if (sw > 0) {
          crossing(i, w, value, out)
          crossing(j, w, value, out + dim)
        } else {
          crossing(w, i, value, out)
          crossing(w, j, value, out + dim)
        }
      } else {
        const count3 = (s0 > 0 ? 1 : 0) + (s1 > 0 ? 1 : 0) + (s2 > 0 ? 1 : 0)
        if (count3 === 0 || count3 === 3) continue
        // the vertex alone on its side (the first above of one above, else the first not above),
        // and the other two after it
        const alone = count3 === 1
        const lone = s0 > 0 === alone ? 0 : s1 > 0 === alone ? 1 : 2
        const vs = [v0, v1, v2] as const
        const i = vs[lone]
        for (let d = 1; d <= 2; d++) {
          const j = vs[(lone + d) % 3] ?? 0
          if (alone) crossing(j, i, value, out + (d - 1) * dim)
          else crossing(i, j, value, out + (d - 1) * dim)
        }
      }
      // a segment of no length is none
      let point = true
      for (let k = 0; k < dim; k++) point &&= segments[out + k] === segments[out + dim + k]
      if (point) continue
      level[count] = index
      triangle[count] = t
      count++
    }
  }
  return {
    segments: segments.slice(0, 2 * dim * count),
    level: level.slice(0, count),
    triangle: triangle.slice(0, count),
  }
}
