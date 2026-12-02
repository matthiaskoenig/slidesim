// The iso-surfaces by marching tetrahedra on the CPU (src/gpu3d/iso.ts), the exact reference of
// the GPU's (iso-pass.ts): the cases of one tetrahedron; on the Kuhn box of the 3D fixture the
// plane of a linear field at a level between the vertices' values (x + 2 y + 3 z, n = 4) and at
// levels on the grid, where the plane passes through vertices only (x + 2 y + 3 z, n = 6), along
// edges (x + y) or along whole faces (x); a ridge and a valley of the field on the level (each
// face drawn once); no triangle of no area; the triangles turned towards the larger values, and
// missing values.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dMesh } from '../scripts/fixture-result'
import { isoPoints, isoTriangles } from '../src/gpu3d/iso'

const L = BOX3D_SIDE

/** The cross product of the edges of triangle `t` of `points` (twice its area, along its normal). */
function crossOf(points: ArrayLike<number>, t: number): [number, number, number] {
  const p = (k: number, x: number) => points[9 * t + 3 * k + x] ?? NaN
  const u = [0, 1, 2].map((x) => p(1, x) - p(0, x))
  const w = [0, 1, 2].map((x) => p(2, x) - p(0, x))
  const [u0 = 0, u1 = 0, u2 = 0] = u
  const [w0 = 0, w1 = 0, w2 = 0] = w
  return [u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0]
}

function areaOf(points: ArrayLike<number>): number {
  let sum = 0
  for (let t = 0; t < points.length / 9; t++) sum += Math.hypot(...crossOf(points, t)) / 2
  return sum
}

/** The unit tetrahedron: the origin and the three unit vectors. */
const TET = {
  vertices: Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1),
  cells: Uint32Array.of(0, 1, 2, 3),
}

/** The Kuhn box of `n` cubes per side and `f` at its vertices. */
function boxField(n: number, f: (x: number, y: number, z: number) => number) {
  const { vertices, cells } = box3dMesh(n)
  const nodal = new Float64Array(vertices.length / 3)
  for (let v = 0; v < nodal.length; v++) {
    nodal[v] = f(vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0)
  }
  return { mesh: { vertices, cells }, nodal }
}

/**
 * The iso-surface of `f` at `level` on the box of `n` is a plane of normal `normal` and `area`:
 * each vertex on it, the area exact, each triangle of some area, none twice, each turned along
 * `normal`.
 */
function expectPlane(
  n: number,
  f: (x: number, y: number, z: number) => number,
  level: number,
  normal: [number, number, number],
  area: number,
): Float64Array {
  const { mesh, nodal } = boxField(n, f)
  const points = isoPoints(mesh, nodal, level)
  expect(points.length).toBeGreaterThan(0)
  const scale = Math.max(Math.abs(level), 1)
  for (let k = 0; k < points.length; k += 3) {
    const value = f(points[k] ?? NaN, points[k + 1] ?? NaN, points[k + 2] ?? NaN)
    expect(Math.abs(value - level) / scale).toBeLessThan(1e-9)
  }
  expect(Math.abs(areaOf(points) - area) / area).toBeLessThan(1e-9)
  const seen = new Set<string>()
  for (let t = 0; t < points.length / 9; t++) {
    const c = crossOf(points, t)
    expect(Math.hypot(...c)).toBeGreaterThan(0)
    expect(c[0] * normal[0] + c[1] * normal[1] + c[2] * normal[2]).toBeGreaterThan(0)
    const key = [0, 1, 2]
      .map((k) => [...points.subarray(9 * t + 3 * k, 9 * t + 3 * k + 3)].join(','))
      .sort()
      .join(';')
    expect(seen.has(key)).toBe(false)
    seen.add(key)
  }
  return points
}

describe('isoPoints', () => {
  it('a vertex apart gives a triangle, two apart a quad', () => {
    // f = x: the vertex (1, 0, 0) above 0.5
    const one = isoPoints(TET, Float64Array.of(0, 1, 0, 0), 0.5)
    expect(one.length).toBe(9)
    expect(areaOf(one)).toBeCloseTo(0.125, 14)
    // f = 1 - x: the same, below
    expect(areaOf(isoPoints(TET, Float64Array.of(1, 0, 1, 1), 0.5))).toBeCloseTo(0.125, 14)
    // f = x + y: a rectangle of sides sqrt(2) / 2 and 1 / 2
    const two = isoPoints(TET, Float64Array.of(0, 1, 1, 0), 0.5)
    expect(two.length).toBe(18)
    expect(areaOf(two)).toBeCloseTo(Math.SQRT2 / 4, 14)
  })

  it('a cut through vertices on the level gives no triangle of no area', () => {
    // a vertex on the level, one below: the triangle of the other two edges and the vertex
    expect(isoPoints(TET, Float64Array.of(0, 1, 0.5, 1), 0.5).length).toBe(9)
    // two below, two above of which one on the level: the quad's triangle of no area dropped
    expect(isoPoints(TET, Float64Array.of(0, 0, 1, 0.5), 0.5).length).toBe(9)
    // the only one above on the level, or an edge on it with the others below: nothing
    expect(isoPoints(TET, Float64Array.of(0, 0.5, 0, 0), 0.5).length).toBe(0)
    expect(isoPoints(TET, Float64Array.of(0, 0.5, 0.5, 0), 0.5).length).toBe(0)
  })

  it('a face on the level is drawn, whichever side the fourth vertex is', () => {
    expect(areaOf(isoPoints(TET, Float64Array.of(0, 0.5, 0.5, 0.5), 0.5))).toBeCloseTo(
      Math.sqrt(3) / 2,
      14,
    )
    const above = isoPoints(TET, Float64Array.of(1, 0.5, 0.5, 0.5), 0.5)
    expect(areaOf(above)).toBeCloseTo(Math.sqrt(3) / 2, 14)
    // turned towards the larger values: towards the origin
    const [a, b, c] = crossOf(above, 0)
    expect(a + b + c).toBeLessThan(0)
  })

  it('a level outside the values draws nothing', () => {
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, 0), 1.5).length).toBe(0)
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, 0), -0.5).length).toBe(0)
  })

  it('a tetrahedron with a missing value draws nothing', () => {
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, NaN), 0.5).length).toBe(0)
    expect(isoPoints(TET, Float64Array.of(0, 1, Infinity, 0), 0.5).length).toBe(0)
  })

  // the plane x + 2 y <= level in the square below it (z from 0 to 600 there), lifted by
  // |(1, 2, 3)| / 3
  const tilted = (level: number) => ((level * L - (L * L) / 2) / 2) * (Math.sqrt(14) / 3)
  const linear = (x: number, y: number, z: number) => x + 2 * y + 3 * z

  it('iso of a linear field is the exact plane (n = 4: between the values)', () => {
    expectPlane(4, linear, 1000, [1, 2, 3], tilted(1000))
  })

  it('iso of a linear field is the exact plane (n = 6: through vertices)', () => {
    expectPlane(6, linear, 1000, [1, 2, 3], tilted(1000))
  })

  it('iso of a linear field is the exact plane (along edges)', () => {
    // x + y = 600 through the vertices i + j = 4 and the edges along z between them
    expectPlane(4, (x, y) => x + y, 600, [1, 1, 0], L * L * Math.SQRT2)
  })

  it('iso of a linear field is the exact plane (along faces)', () => {
    // x = 300: the faces of the cubes there, 2 triangles per square, each once
    const points = expectPlane(4, (x) => x, 300, [1, 0, 0], L * L)
    expect(points.length / 9).toBe(2 * 4 * 4)
  })

  it('a ridge and a valley on the level draw each face once', () => {
    // below on both sides of x = 300, then above on both sides
    const ridge = expectPlane(4, (x) => -Math.abs(x - 300), 0, [1, 0, 0], L * L)
    expect(ridge.length / 9).toBe(2 * 4 * 4)
    // drawn by the tetrahedra of smaller index (x < 300), towards their larger values
    const valley = expectPlane(4, (x) => Math.abs(x - 300), 0, [-1, 0, 0], L * L)
    expect(valley.length / 9).toBe(2 * 4 * 4)
  })
})

describe('isoTriangles', () => {
  it('is the f32 of the exact points', () => {
    const { mesh, nodal } = boxField(
      3,
      (x, y, z) => (x - 300) ** 2 + (y - 300) ** 2 + (z - 300) ** 2,
    )
    const exact = isoPoints(mesh, nodal, 200 ** 2)
    const triangles = isoTriangles(mesh, nodal, 200 ** 2)
    expect(triangles).toBeInstanceOf(Float32Array)
    expect([...triangles]).toEqual([...Float32Array.from(exact)])
  })
})
