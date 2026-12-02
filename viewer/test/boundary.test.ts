// The boundary of a tetrahedral mesh (src/gpu3d/boundary.ts) on the Kuhn box of the 3D fixture.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dMesh } from '../scripts/fixture-result'
import { boundaryFaces, facetTriangles } from '../src/gpu3d/boundary'
import type { Mesh } from '../src/source/types'

const N = 3
const SIDE = BOX3D_SIDE

/** The signed volume of the tetrahedron of vertices `v`, and the normal and area of a triangle. */
function normalOf(vertices: Float64Array, t: ArrayLike<number>, o: number) {
  const p = (k: number) => [0, 1, 2].map((a) => vertices[3 * (t[o + k] ?? 0) + a] ?? 0)
  const [a, b, c] = [p(0), p(1), p(2)] as [number[], number[], number[]]
  const u = [0, 1, 2].map((i) => (b[i] ?? 0) - (a[i] ?? 0))
  const v = [0, 1, 2].map((i) => (c[i] ?? 0) - (a[i] ?? 0))
  const n = [
    (u[1] ?? 0) * (v[2] ?? 0) - (u[2] ?? 0) * (v[1] ?? 0),
    (u[2] ?? 0) * (v[0] ?? 0) - (u[0] ?? 0) * (v[2] ?? 0),
    (u[0] ?? 0) * (v[1] ?? 0) - (u[1] ?? 0) * (v[0] ?? 0),
  ]
  const centroid = [0, 1, 2].map((i) => ((a[i] ?? 0) + (b[i] ?? 0) + (c[i] ?? 0)) / 3)
  return { n, area: Math.hypot(...n) / 2, centroid }
}

describe('boundary_faces', () => {
  const { vertices, cells } = box3dMesh(N)
  const boundary = boundaryFaces({ vertices, cells })

  it('a box is its 6 faces', () => {
    // 6 sides of N x N squares, 2 triangles each.
    expect(boundary.triangles.length / 3).toBe(6 * N * N * 2)
    let area = 0
    for (let k = 0; k < boundary.cell.length; k++) {
      const { n, area: a, centroid } = normalOf(vertices, boundary.triangles, 3 * k)
      area += a
      const out = [0, 1, 2].reduce((s, i) => s + (n[i] ?? 0) * ((centroid[i] ?? 0) - SIDE / 2), 0)
      expect(out).toBeGreaterThan(0)
    }
    expect(Math.abs(area - 6 * SIDE * SIDE) / (6 * SIDE * SIDE)).toBeLessThan(1e-9)
  })

  it('each triangle is a face of its owner', () => {
    for (let k = 0; k < boundary.cell.length; k++) {
      const owner = new Set(
        cells.subarray(4 * (boundary.cell[k] ?? 0), 4 * (boundary.cell[k] ?? 0) + 4),
      )
      for (let j = 0; j < 3; j++) expect(owner.has(boundary.triangles[3 * k + j] ?? 0)).toBe(true)
    }
  })

  it('an inner face is not boundary', () => {
    // Two tetrahedra on the face (1 2 3): of its 8 faces, 6 are boundary, that one is not.
    const v = Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1])
    const c = Uint32Array.from([0, 1, 2, 3, 4, 1, 2, 3])
    const b = boundaryFaces({ vertices: v, cells: c })
    expect(b.triangles.length / 3).toBe(6)
    const faces = Array.from({ length: 6 }, (_, k) =>
      [...b.triangles.subarray(3 * k, 3 * k + 3)].sort().join(),
    )
    expect(faces).not.toContain('1,2,3')
    // The second tetrahedron has negative volume against the first's orientation; both are
    // wound outward all the same.
    for (let k = 0; k < 6; k++) {
      const owner = [...c.subarray(4 * (b.cell[k] ?? 0), 4 * (b.cell[k] ?? 0) + 4)]
      const opposite = owner.find((x) => !b.triangles.subarray(3 * k, 3 * k + 3).includes(x)) ?? 0
      const { n, centroid } = normalOf(v, b.triangles, 3 * k)
      const d = [0, 1, 2].reduce(
        (s, i) => s + (n[i] ?? 0) * ((v[3 * opposite + i] ?? 0) - (centroid[i] ?? 0)),
        0,
      )
      expect(d).toBeLessThan(0)
    }
  })

  it("facet triangles are the tag's faces", () => {
    const wall = new Set<number>()
    for (let v = 0; v < vertices.length / 3; v++) if (vertices[3 * v] === 0) wall.add(v)
    // The faces of the boundary which lie on x = 0, vertices ascending as in the store.
    const faces: number[] = []
    for (let k = 0; k < boundary.cell.length; k++) {
      const t = [...boundary.triangles.subarray(3 * k, 3 * k + 3)]
      if (t.every((v) => wall.has(v))) faces.push(...t.sort((a, b) => a - b))
    }
    const mesh = {
      dimension: 3,
      vertices,
      cells,
      facets: [{ name: 'portal_wall', vertices: Uint32Array.from(faces) }],
    } as unknown as Mesh
    const got = facetTriangles(mesh, 'portal_wall')
    expect(got).toEqual(Uint32Array.from(faces))
    expect(got).not.toBe(mesh.facets[0]?.vertices)
    expect(got.length / 3).toBe(2 * N * N)
    expect(() => facetTriangles(mesh, 'nope')).toThrow(/nope/)
  })
})
