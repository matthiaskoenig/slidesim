// The iso-surfaces by marching tetrahedra on the CPU (src/gpu3d/iso.ts), the exact reference of
// the GPU's (iso-pass.ts): the cases of one tetrahedron, the plane of a linear field on the Kuhn
// box of the 3D fixture (at a level between the vertices' values and at one through vertices,
// edges and faces), the triangles turned towards the larger values, and missing values.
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

  it('a level outside the values draws nothing', () => {
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, 0), 1.5).length).toBe(0)
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, 0), -0.5).length).toBe(0)
  })

  it('a tetrahedron with a missing value draws nothing', () => {
    expect(isoPoints(TET, Float64Array.of(0, 1, 1, NaN), 0.5).length).toBe(0)
    expect(isoPoints(TET, Float64Array.of(0, 1, Infinity, 0), 0.5).length).toBe(0)
  })

  // between the vertices' values (h = 150) and through vertices, edges and faces (h = 100)
  for (const n of [4, 6]) {
    it(`iso of a linear field is the exact plane (n = ${String(n)})`, () => {
      const { vertices, cells } = box3dMesh(n)
      const V = vertices.length / 3
      const f = (x: number, y: number, z: number) => x + 2 * y + 3 * z
      const nodal = new Float64Array(V)
      for (let v = 0; v < V; v++) {
        nodal[v] = f(vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0)
      }
      const level = 1000
      const points = isoPoints({ vertices, cells }, nodal, level)
      expect(points.length).toBeGreaterThan(0)
      for (let k = 0; k < points.length; k += 3) {
        const value = f(points[k] ?? NaN, points[k + 1] ?? NaN, points[k + 2] ?? NaN)
        expect(Math.abs(value - level) / level).toBeLessThan(1e-9)
      }
      // the plane in the cube: x + 2 y <= 1000 in the square below it (z from 0 to 600 there),
      // 210,000 um^2, lifted by |(1, 2, 3)| / 3
      const exact = ((1000 * L - (L * L) / 2) / 2) * (Math.sqrt(14) / 3)
      expect(Math.abs(areaOf(points) - exact) / exact).toBeLessThan(1e-9)
      // each triangle turned towards the larger values (counterclockwise seen from there)
      for (let t = 0; t < points.length / 9; t++) {
        const [a, b, c] = crossOf(points, t)
        expect(a + 2 * b + 3 * c).toBeGreaterThanOrEqual(0)
      }
    })
  }
})

describe('isoTriangles', () => {
  it('is the f32 of the exact points', () => {
    const { vertices, cells } = box3dMesh(3)
    const V = vertices.length / 3
    const nodal = new Float64Array(V)
    for (let v = 0; v < V; v++) {
      const [x = 0, y = 0, z = 0] = vertices.subarray(3 * v, 3 * v + 3)
      nodal[v] = (x - 300) ** 2 + (y - 300) ** 2 + (z - 300) ** 2
    }
    const exact = isoPoints({ vertices, cells }, nodal, 200 ** 2)
    const triangles = isoTriangles({ vertices, cells }, nodal, 200 ** 2)
    expect(triangles).toBeInstanceOf(Float32Array)
    expect([...triangles]).toEqual([...Float32Array.from(exact)])
  })
})
