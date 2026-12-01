// The CPU slice of tetrahedra (src/slice/slice.ts) on the Kuhn box of the 3D fixture: the cut
// covers the square, carries the linear fields exactly, and a plane through vertices, edges and
// whole faces gives no zero-area and no duplicate triangle.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dField, box3dMesh } from '../scripts/fixture-result'
import { planeAxes, sliceTets, sliceValues, type Slice } from '../src/slice/slice'

const L = BOX3D_SIDE

/** The signed areas of the triangles of `slice`. */
function areas(slice: Slice): number[] {
  const { points: P, triangles: T } = slice
  const out: number[] = []
  for (let q = 0; q < T.length; q += 3) {
    const [i = 0, j = 0, k = 0] = T.subarray(q, q + 3)
    const ax = P[2 * i] ?? 0
    const ay = P[2 * i + 1] ?? 0
    out.push(
      ((P[2 * j] ?? 0) - ax) * ((P[2 * k + 1] ?? 0) - ay) -
        ((P[2 * k] ?? 0) - ax) * ((P[2 * j + 1] ?? 0) - ay),
    )
  }
  return out.map((a) => a / 2)
}

describe('sliceTets', () => {
  const n = 4
  const { vertices, cells } = box3dMesh(n)
  const nodal = (t: number) =>
    Float64Array.from({ length: vertices.length / 3 }, (_, v) =>
      box3dField('S', vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0, t),
    )

  for (const axis of [0, 1, 2] as const) {
    for (const position of [0.5 * L, 0.37 * L, L / n, L]) {
      it(`covers the square once, axis ${String(axis)} at ${position.toFixed(1)} um`, () => {
        const slice = sliceTets(vertices, cells, axis, position)
        const a = areas(slice)
        expect(a.every((x) => x > 1e-9)).toBe(true)
        expect(a.reduce((s, x) => s + x, 0)).toBeCloseTo(L * L, 6)
        // no triangle twice
        const keys = new Set<string>()
        for (let q = 0; q < slice.triangles.length; q += 3) {
          keys.add([...slice.triangles.subarray(q, q + 3)].sort((p, r) => p - r).join(','))
        }
        expect(keys.size).toBe(slice.triangles.length / 3)
        // the linear field exact at every point
        const values = sliceValues(slice, nodal(2))
        const [u, w] = planeAxes(axis)
        for (let p = 0; p < values.length; p++) {
          const x = [0, 0, 0]
          x[axis] = position
          x[u] = slice.points[2 * p] ?? 0
          x[w] = slice.points[2 * p + 1] ?? 0
          const exact = box3dField('S', x[0] ?? 0, x[1] ?? 0, x[2] ?? 0, 2)
          expect(Math.abs((values[p] ?? 0) - exact)).toBeLessThanOrEqual(1e-12 * Math.abs(exact))
        }
      })
    }
  }

  it('cuts nothing below the mesh and at its lowest face', () => {
    expect(sliceTets(vertices, cells, 2, -5).triangles.length).toBe(0)
    expect(sliceTets(vertices, cells, 2, 0).triangles.length).toBe(0)
  })

  it('gives the tetrahedron of each triangle, its vertices around it', () => {
    const slice = sliceTets(vertices, cells, 2, 0.37 * L)
    expect(slice.tet.length).toBe(slice.triangles.length / 3)
    for (let q = 0; q < slice.tet.length; q++) {
      const tet = new Set(cells.subarray(4 * (slice.tet[q] ?? 0), 4 * (slice.tet[q] ?? 0) + 4))
      for (const p of slice.triangles.subarray(3 * q, 3 * q + 3)) {
        expect(tet.has(slice.edge[2 * p] ?? -1)).toBe(true)
        expect(tet.has(slice.edge[2 * p + 1] ?? -1)).toBe(true)
      }
    }
  })
})
