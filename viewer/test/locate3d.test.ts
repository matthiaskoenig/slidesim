// The tetrahedron at a 3D point (src/slice/locate3d.ts) on the Kuhn box of the 3D fixture: points
// inside (their weights reproduce the point and a linear field), on faces, edges and vertices
// (a tetrahedron which has them, the one preferred when asked), and outside.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dField, box3dMesh } from '../scripts/fixture-result'
import { locateTet, TetLocator } from '../src/slice/locate3d'

const L = BOX3D_SIDE
const n = 5
const mesh = box3dMesh(n)
const { vertices, cells, centroids } = mesh

/** The point of `weights` in tetrahedron `tet`. */
function at(tet: number, weights: readonly number[]): number[] {
  return [0, 1, 2].map((x) =>
    weights.reduce((s, w, k) => s + w * (vertices[3 * (cells[4 * tet + k] ?? 0) + x] ?? 0), 0),
  )
}

describe('locateTet', () => {
  it('points inside: their tetrahedron, weights of the point', () => {
    for (let c = 0; c < cells.length / 4; c += 7) {
      // towards a corner of the tetrahedron from its centroid: inside it only
      const centre = [...centroids.subarray(3 * c, 3 * c + 3)]
      const corner = [0, 1, 2].map((x) => vertices[3 * (cells[4 * c + 1] ?? 0) + x] ?? 0)
      const p = centre.map((v, x) => v + 0.4 * ((corner[x] ?? 0) - v)) as [number, number, number]
      const hit = locateTet(mesh, p)
      expect(hit?.tet).toBe(c)
      const w = hit?.weights ?? [0, 0, 0, 0]
      expect(w.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12)
      expect(Math.min(...w)).toBeGreaterThan(0)
      at(c, w).forEach((v, x) => {
        expect(v).toBeCloseTo(p[x] ?? 0, 9)
      })
      // a linear field from the corners' values: exact
      const S = (q: number[]) => box3dField('S', q[0] ?? 0, q[1] ?? 0, q[2] ?? 0, 1)
      const value = w.reduce(
        (s, wk, k) =>
          s +
          wk *
            S([...vertices.subarray(3 * (cells[4 * c + k] ?? 0), 3 * (cells[4 * c + k] ?? 0) + 3)]),
        0,
      )
      expect(Math.abs(value - S(p))).toBeLessThanOrEqual(1e-12 * Math.abs(S(p)))
    }
  })

  it('points on faces, edges and vertices: a tetrahedron which has them', () => {
    const h = L / n
    const points: [number, number, number][] = [
      // a vertex inside, one on the box's corner and far corner
      [2 * h, 2 * h, 2 * h],
      [0, 0, 0],
      [L, L, L],
      // on an edge of the grid, on the face z = 2h between layers, on the box's faces
      [2 * h, 2 * h, 2.5 * h],
      [1.3 * h, 2.6 * h, 2 * h],
      [0, 0.5 * L, 0.3 * L],
      [0.4 * L, 0.7 * L, L],
    ]
    for (const p of points) {
      const hit = locateTet(mesh, p)
      expect(hit, p.join(',')).toBeDefined()
      const w = hit?.weights ?? [0, 0, 0, 0]
      expect(Math.min(...w)).toBeGreaterThanOrEqual(-1e-9)
      at(hit?.tet ?? 0, w).forEach((v, x) => {
        expect(v).toBeCloseTo(p[x] ?? 0, 9)
      })
    }
  })

  it('prefers the tetrahedron asked for on a face between two', () => {
    // the face z = 2h: one tetrahedron below and one above it share it
    const h = L / n
    const p: [number, number, number] = [1.3 * h, 2.6 * h, 2 * h]
    const locator = new TetLocator(mesh)
    const below = (c: number) =>
      [0, 1, 2, 3].some((k) => (vertices[3 * (cells[4 * c + k] ?? 0) + 2] ?? 0) < 2 * h)
    const above = (c: number) =>
      [0, 1, 2, 3].some((k) => (vertices[3 * (cells[4 * c + k] ?? 0) + 2] ?? 0) > 2 * h)
    const b = locator.find(p, below)
    const a = locator.find(p, above)
    expect(b && below(b.tet)).toBe(true)
    expect(a && above(a.tet)).toBe(true)
    expect(a?.tet).not.toBe(b?.tet)
  })

  it('points outside: none', () => {
    for (const p of [
      [-1, 10, 10],
      [L + 0.001, 10, 10],
      [10, -1e-3, 10],
      [10, 10, L * 2],
      [-1e9, 1e9, 0],
    ] as [number, number, number][]) {
      expect(locateTet(mesh, p), p.join(',')).toBeUndefined()
    }
  })
})
