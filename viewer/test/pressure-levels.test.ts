// The pressure levels (src/flow/pressure-levels.ts, the 2D and the 3D view's): evenly spaced at
// round values over the pressure's range, about ten of them, strictly inside it; and the CPU
// reference of the lines (marching triangles), the oracle of the GPU's (contour-pass.ts,
// e2e/contours.spec.ts): a linear field gives straight lines at the exact positions, a region of a
// constant value none, however close to a level its values are.
import { describe, expect, it } from 'vitest'
import {
  contourLevels,
  CONTOUR_TOL,
  levelsCrossing,
  marchTriangles,
  niceLevels,
  PRESSURE_LINE_LEVELS,
} from '../src/flow/pressure-levels'

/** A grid of `n x n` squares on `[0, side]^2`, two triangles each: `[V, 2]` points, triangles. */
function grid(n: number, side: number): { points: Float64Array; triangles: Uint32Array } {
  const points: number[] = []
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) points.push((i * side) / n, (j * side) / n)
  }
  const triangles: number[] = []
  const at = (i: number, j: number) => i + (n + 1) * j
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      triangles.push(at(i, j), at(i + 1, j), at(i + 1, j + 1))
      triangles.push(at(i, j), at(i + 1, j + 1), at(i, j + 1))
    }
  }
  return { points: Float64Array.from(points), triangles: Uint32Array.from(triangles) }
}

/** The values of `f` at the `[V, dim]` points. */
function valuesOf(points: Float64Array, dim: number, f: (p: number[]) => number): Float64Array {
  return Float64Array.from({ length: points.length / dim }, (_, v) =>
    f(Array.from(points.subarray(dim * v, dim * v + dim))),
  )
}

/** The length of the segments of level `index`. */
function lengthOf(lines: ReturnType<typeof marchTriangles>, dim: number, index: number): number {
  let total = 0
  for (let s = 0; s < lines.level.length; s++) {
    if (lines.level[s] !== index) continue
    let d2 = 0
    for (let k = 0; k < dim; k++) {
      const d =
        (lines.segments[2 * dim * s + dim + k] ?? 0) - (lines.segments[2 * dim * s + k] ?? 0)
      d2 += d * d
    }
    total += Math.sqrt(d2)
  }
  return total
}

describe('the levels of the pressure lines', () => {
  it('are round values, evenly spaced, about ten, strictly inside the range', () => {
    expect(PRESSURE_LINE_LEVELS).toBe(10)
    expect(niceLevels(0, 1000, 10)).toEqual({
      levels: [100, 200, 300, 400, 500, 600, 700, 800, 900],
      step: 100,
    })
    // the fixture's pressure, 800 to 2450 Pa
    expect(niceLevels(800, 2450, 10)).toEqual({
      levels: [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400],
      step: 200,
    })
    expect(niceLevels(-3, 7, 10).step).toBe(1)
    expect(niceLevels(-3, 7, 10).levels).toEqual([-2, -1, 0, 1, 2, 3, 4, 5, 6])
    // small and odd ranges: round values as printed, no 0.30000000000000004
    const small = niceLevels(0.0013, 0.0027, 10)
    for (const level of small.levels) {
      expect(String(level).length).toBeLessThan(8)
      expect(Math.abs(level / small.step - Math.round(level / small.step))).toBeLessThan(1e-9)
      expect(level).toBeGreaterThan(0.0013)
      expect(level).toBeLessThan(0.0027)
    }
    for (const [lo, hi] of [
      [0, 1],
      [12.5, 13.1],
      [-7e4, 3e5],
      [1499.7, 1510.2],
    ] as const) {
      const { levels, step } = niceLevels(lo, hi, 10)
      expect(levels.length).toBeGreaterThanOrEqual(5)
      expect(levels.length).toBeLessThanOrEqual(15)
      for (let k = 1; k < levels.length; k++) {
        expect((levels[k] ?? 0) - (levels[k - 1] ?? 0)).toBeCloseTo(step, 9)
      }
      expect(levels[0]).toBeGreaterThan(lo)
      expect(levels.at(-1)).toBeLessThan(hi)
    }
  })

  it('leave out a level on the bound of the range, where a constant wall lies', () => {
    // 0 and 1000 are levels of step 100, the walls' pressures: no line along a wall
    expect(niceLevels(0, 1000, 10).levels).not.toContain(0)
    expect(niceLevels(0, 1000, 10).levels).not.toContain(1000)
    // within the tolerance of the bound counts as on it
    expect(niceLevels(1e-9, 1000 - 1e-9, 10).levels).toEqual(niceLevels(0, 1000, 10).levels)
  })

  it('of the finite values of a field; none of a constant one', () => {
    expect(contourLevels(Float64Array.of(800, NaN, 2450, Infinity, 1200))).toEqual(
      niceLevels(800, 2450, PRESSURE_LINE_LEVELS),
    )
    expect(contourLevels(Float64Array.of(5, 5, 5))).toBeUndefined()
    expect(contourLevels(Float64Array.of(NaN))).toBeUndefined()
    expect(contourLevels(new Float64Array(0))).toBeUndefined()
  })

  it('a span counts the levels which may cross it', () => {
    const levels = [100, 200, 300]
    expect(levelsCrossing(150, 250, levels)).toBe(1)
    expect(levelsCrossing(50, 350, levels)).toBe(3)
    expect(levelsCrossing(201, 299, levels)).toBe(0)
    // a level on the span's bound counts (the bounds are widened by the tolerance)
    expect(levelsCrossing(200, 250, levels, 1)).toBe(1)
    expect(levelsCrossing(150, 200, levels, 1)).toBe(1)
  })
})

describe('the lines of a field on triangles (marching triangles)', () => {
  it('of a linear field: straight, at the exact positions, across the whole mesh', () => {
    const side = 600
    const { points, triangles } = grid(7, side)
    // p = 2000 - 1.5 x + 0.75 y: the lines of a level lie on 1.5 x - 0.75 y = 2000 - level
    const p = ([x = 0, y = 0]: number[]) => 2000 - 1.5 * x + 0.75 * y
    const values = valuesOf(points, 2, p)
    const { levels } = niceLevels(1100, 2450, 10)
    const tol = CONTOUR_TOL * 1350
    const lines = marchTriangles(points, 2, triangles, values, levels, tol)
    expect(lines.level.length).toBeGreaterThan(0)
    for (let s = 0; s < lines.level.length; s++) {
      const level = levels[lines.level[s] ?? 0] ?? NaN
      for (const e of [0, 1]) {
        const x = lines.segments[4 * s + 2 * e] ?? NaN
        const y = lines.segments[4 * s + 2 * e + 1] ?? NaN
        expect(Math.abs(p([x, y]) - level)).toBeLessThan(1e-9)
        expect(x).toBeGreaterThanOrEqual(0)
        expect(x).toBeLessThanOrEqual(side)
      }
    }
    // each level's line crosses the square from side to side: its length that of the chord
    levels.forEach((level, k) => {
      // x = (2000 - level + 0.75 y) / 1.5 within [0, side] for y in [0, side]
      const xs = [0, side].map((y) => (2000 - level + 0.75 * y) / 1.5)
      const ys = (x: number) => (1.5 * x - 2000 + level) / 0.75
      const ends = [...xs.map((x, e) => [x, e * side]), ...[0, side].map((x) => [x, ys(x)])].filter(
        ([x = 0, y = 0]) => x >= -1e-9 && x <= side + 1e-9 && y >= -1e-9 && y <= side + 1e-9,
      )
      const [a = [0, 0], b = [0, 0]] = ends
      const chord = Math.hypot((b[0] ?? 0) - (a[0] ?? 0), (b[1] ?? 0) - (a[1] ?? 0))
      expect(lengthOf(lines, 2, k)).toBeCloseTo(chord, 9)
    })
  })

  it('evenly spaced lines of a linear field lie evenly spaced', () => {
    const { points, triangles } = grid(10, 100)
    const values = valuesOf(points, 2, ([x = 0]) => 3 * x)
    const { levels, step } = niceLevels(0, 300, 10)
    expect(step).toBe(25)
    const lines = marchTriangles(points, 2, triangles, values, levels, CONTOUR_TOL * 300)
    for (let s = 0; s < lines.level.length; s++) {
      const k = lines.level[s] ?? 0
      expect(lines.segments[4 * s]).toBeCloseTo((25 * (k + 1)) / 3, 12)
      expect(lines.segments[4 * s + 2]).toBeCloseTo((25 * (k + 1)) / 3, 12)
    }
    levels.forEach((_, k) => {
      expect(lengthOf(lines, 2, k)).toBeCloseTo(100, 9)
    })
  })

  it('in 3D, on triangles of a surface', () => {
    // the face y = 0 of a box: x along, z up, p = x + z
    const points = Float64Array.of(0, 0, 0, 10, 0, 0, 10, 0, 10, 0, 0, 10)
    const triangles = Uint32Array.of(0, 1, 2, 0, 2, 3)
    const values = valuesOf(points, 3, ([x = 0, , z = 0]) => x + z)
    const lines = marchTriangles(points, 3, triangles, values, [5], 1e-9)
    // the line x + z = 5, y = 0, from (5, 0, 0) to (0, 0, 5), through both triangles
    expect(lengthOf(lines, 3, 0)).toBeCloseTo(Math.hypot(5, 5), 12)
    for (let s = 0; s < lines.level.length; s++) {
      for (const e of [0, 1]) {
        const [x = 0, y = 0, z = 0] = lines.segments.subarray(6 * s + 3 * e, 6 * s + 3 * e + 3)
        expect(x + z).toBeCloseTo(5, 12)
        expect(y).toBe(0)
      }
    }
    expect(Array.from(lines.triangle).sort()).toEqual([0, 1])
  })

  it('a constant region gives none, at a level or within the tolerance of one', () => {
    const { points, triangles } = grid(6, 60)
    for (const value of [500, 500 + 1e-7, 500 - 1e-7]) {
      const flat = new Float64Array(points.length / 2).fill(value)
      expect(marchTriangles(points, 2, triangles, flat, [400, 500, 600], 1e-4).level).toHaveLength(
        0,
      )
    }
    // noise about a level, smaller than the tolerance: none
    const noisy = valuesOf(points, 2, ([x = 0, y = 0]) => 500 + 1e-6 * Math.sin(x * 7 + y * 3))
    expect(marchTriangles(points, 2, triangles, noisy, [500], 1e-4).level).toHaveLength(0)
  })

  it('a plateau on a level next to a slope: one line, along its border', () => {
    const { points, triangles } = grid(6, 60)
    // 500 for x <= 30 (a wall's region), rising beyond
    const values = valuesOf(points, 2, ([x = 0]) => 500 + Math.max(0, x - 30))
    const lines = marchTriangles(points, 2, triangles, values, [500, 510], 1e-6)
    // level 500: the border x = 30 once (60 um), not each triangle of the plateau
    expect(lengthOf(lines, 2, 0)).toBeCloseTo(60, 9)
    for (let s = 0; s < lines.level.length; s++) {
      if (lines.level[s] !== 0) continue
      expect(lines.segments[4 * s]).toBeCloseTo(30, 12)
      expect(lines.segments[4 * s + 2]).toBeCloseTo(30, 12)
    }
    expect(lengthOf(lines, 2, 1)).toBeCloseTo(60, 9)
  })

  it('an edge on the level is drawn once: ridge, valley, slope, plateau', () => {
    const { points, triangles } = grid(6, 60)
    // the grid line x = 30 on the level 10 (six edges of 10 um): a ridge (both sides below), a
    // valley (both above), a slope (one each), the border of a plateau on the level beside
    // values below it and beside values above it
    for (const [name, f] of [
      ['ridge', (x: number) => 10 - Math.abs(x - 30)],
      ['valley', (x: number) => 10 + Math.abs(x - 30)],
      ['slope', (x: number) => x - 20],
      ['plateau over lower values', (x: number) => Math.min(x - 20, 10)],
      ['plateau under higher values', (x: number) => Math.max(x - 20, 10)],
    ] as const) {
      const values = valuesOf(points, 2, ([x = 0]) => f(x))
      const lines = marchTriangles(points, 2, triangles, values, [10], 1e-9)
      expect(lines.level.length, name).toBe(6)
      expect(lengthOf(lines, 2, 0), name).toBeCloseTo(60, 12)
      for (let s = 0; s < lines.level.length; s++) {
        expect(lines.segments[4 * s], name).toBe(30)
        expect(lines.segments[4 * s + 2], name).toBe(30)
      }
    }
    // inside a plateau on the level: none
    const flat = valuesOf(points, 2, ([x = 0]) => Math.max(x, 30))
    const plateau = marchTriangles(points, 2, triangles, flat, [30], 1e-9)
    expect(plateau.level.length).toBe(6)
  })

  it('a vertex within the tolerance of the level is on it: no sliver of a segment', () => {
    const points = Float64Array.of(0, 0, 10, 0, 0, 10)
    const triangles = Uint32Array.of(0, 1, 2)
    // just below and just above the level 5, within the tolerance; the others above or below
    for (const [near, others] of [
      [5 - 1e-7, 9],
      [5 + 1e-7, 1],
    ] as const) {
      const values = Float64Array.of(near, others, others)
      expect(marchTriangles(points, 2, triangles, values, [5], 1e-6).level).toHaveLength(0)
    }
    // one vertex near the level, one above, one below: the line ends exactly at that vertex
    const lines = marchTriangles(points, 2, triangles, Float64Array.of(5 - 1e-7, 9, 1), [5], 1e-6)
    expect(lines.level).toHaveLength(1)
    const ends = [0, 1].map((e) => Array.from(lines.segments.subarray(2 * e, 2 * e + 2)))
    expect(ends).toContainEqual([0, 0])
    // an edge on the level drawn by a triangle whose third vertex is below: its very vertices
    const edge = marchTriangles(
      points,
      2,
      triangles,
      Float64Array.of(1, 5 + 1e-7, 5 - 1e-7),
      [5],
      1e-6,
    )
    expect(Array.from(edge.segments)).toEqual([10, 0, 0, 10])
  })

  it('a triangle with a point twice, or a missing value, gives none', () => {
    const points = Float64Array.of(0, 0, 10, 0, 10, 0, 0, 10)
    const values = Float64Array.of(0, 10, 10, NaN)
    // (0, 1, 2): points 1 and 2 the same; (0, 1, 3): a missing value
    const lines = marchTriangles(points, 2, Uint32Array.of(0, 1, 2, 0, 1, 3), values, [5], 1e-9)
    expect(lines.level).toHaveLength(0)
  })

  it('a vertex on the level counts as below: a line through it, once', () => {
    // a fan of two triangles about the vertex (5, 5) of value 5, below to the left
    const points = Float64Array.of(0, 0, 10, 0, 10, 10, 0, 10, 5, 5)
    const values = Float64Array.of(0, 10, 10, 0, 5)
    const triangles = Uint32Array.of(0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4)
    const lines = marchTriangles(points, 2, triangles, values, [5], 1e-9)
    // the line x = 5 from (5, 0) to (5, 10), through the vertex
    expect(lengthOf(lines, 2, 0)).toBeCloseTo(10, 12)
    for (let s = 0; s < lines.level.length; s++) {
      expect(lines.segments[4 * s]).toBeCloseTo(5, 12)
      expect(lines.segments[4 * s + 2]).toBeCloseTo(5, 12)
    }
  })

  it('levels in any order give the segments of the ascending ones, each with its own level', () => {
    // a grid of 20 x 20 squares of rounded values: many vertices and edges on a level
    const n = 20
    const points = new Float64Array(2 * (n + 1) ** 2)
    const values = new Float64Array((n + 1) ** 2)
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        const v = j * (n + 1) + i
        points.set([10 * i, 10 * j], 2 * v)
        values[v] = Math.round(10 * Math.sin(i / 3) * Math.cos(j / 4) + i)
      }
    }
    const corners: number[] = []
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const a = j * (n + 1) + i
        corners.push(a, a + 1, a + n + 1, a + 1, a + n + 2, a + n + 1)
      }
    }
    const triangles = Uint32Array.from(corners)
    const ascending = [-6, -2, 0, 3, 7, 12, 16]
    const scrambled = [12, -2, 16, 0, -6, 7, 3]
    /** Each segment as text with its level's value, sorted. */
    const described = (levels: number[]) => {
      const lines = marchTriangles(points, 2, triangles, values, levels, 1e-9)
      return Array.from(lines.level, (k, s) =>
        [levels[k], lines.triangle[s], ...lines.segments.subarray(4 * s, 4 * s + 4)].join(','),
      ).sort()
    }
    const seen = described(ascending)
    expect(seen.length).toBeGreaterThan(100)
    expect(described(scrambled)).toEqual(seen)
  })
})
