// The boundary of a tetrahedral mesh (src/gpu3d/boundary.ts) on the Kuhn box of the 3D fixture.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dMesh, box3dWall } from '../scripts/fixture-result'
import { boundaryFaces, SURFACE_TAGS, surfaceOf } from '../src/gpu3d/boundary'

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
})

describe('surface_of', () => {
  const { vertices, cells } = box3dMesh(N)
  const h = SIDE / N
  // the facet tags as the store has them: central (x = SIDE), portal (x = 0), and one inside
  const facets = [
    { name: 'central_wall', vertices: box3dWall(N, N) },
    { name: 'portal_wall', vertices: box3dWall(N, 0) },
    { name: 'inner', vertices: box3dWall(N, 1) },
  ]
  const surface = surfaceOf({ vertices, cells, facets })
  const boundary = boundaryFaces({ vertices, cells })
  const B = boundary.cell.length
  const triangle = (k: number) => [...surface.triangles.subarray(3 * k, 3 * k + 3)]
  const xs = (k: number) => triangle(k).map((v) => vertices[3 * v] ?? NaN)

  it('is the boundary, then the inner walls from both sides', () => {
    expect(surface.triangles.subarray(0, 3 * B)).toEqual(boundary.triangles)
    expect(surface.cell.subarray(0, B)).toEqual(boundary.cell)
    expect(surface.boundary).toBe(B)
    // the inner wall's 2 N^2 faces, twice
    expect(surface.cell.length).toBe(B + 2 * 2 * N * N)
    for (let k = B; k < surface.cell.length; k += 2) {
      expect(xs(k)).toEqual([h, h, h])
      expect([...triangle(k)].sort()).toEqual([...triangle(k + 1)].sort())
      // wound out of each of the two tetrahedra, one on each side of x = h
      const { n } = normalOf(vertices, surface.triangles, 3 * k)
      const { n: m } = normalOf(vertices, surface.triangles, 3 * (k + 1))
      expect(Math.sign(n[0] ?? 0)).toBe(-Math.sign(m[0] ?? 0))
      for (const j of [k, k + 1]) {
        const owner = cells.subarray(4 * (surface.cell[j] ?? 0), 4 * (surface.cell[j] ?? 0) + 4)
        const opposite = [...owner].find((v) => !triangle(j).includes(v)) ?? 0
        const { n: out, centroid } = normalOf(vertices, surface.triangles, 3 * j)
        const d = [0, 1, 2].reduce(
          (s, i) => s + (out[i] ?? 0) * ((vertices[3 * opposite + i] ?? 0) - (centroid[i] ?? 0)),
          0,
        )
        expect(d).toBeLessThan(0)
      }
    }
  })

  it('knows the tags of its triangles', () => {
    for (let k = 0; k < surface.cell.length; k++) {
      const x = xs(k)
      const on = (at: number) => x.every((v) => v === at)
      const expected = (on(SIDE) ? 1 : 0) | (on(0) ? 2 : 0) | (on(h) ? 4 : 0)
      expect(surface.tags[k], `triangle ${String(k)} at x ${String(x)}`).toBe(expected)
    }
  })

  it("has the edges of the boundary's triangles once, with their faces and sizes", () => {
    // the inner walls' edges are apart (`innerEdges`): drawn only while their tag is
    const pairs = new Set<string>()
    for (let k = 0; k < B; k++) {
      const [a = 0, b = 0, c = 0] = triangle(k)
      for (const [p, q] of [
        [a, b],
        [b, c],
        [c, a],
      ] as const) {
        pairs.add(`${String(Math.min(p, q))},${String(Math.max(p, q))}`)
      }
    }
    const E = surface.edges.segments.length / 2
    expect(E).toBe(pairs.size)
    // the triangles of the box: right isosceles of legs h, 4 area / perimeter
    const size = (4 * (h * h)) / 2 / (h * (2 + Math.SQRT2))
    for (let e = 0; e < E; e++) {
      const a = surface.edges.segments[2 * e] ?? 0
      const b = surface.edges.segments[2 * e + 1] ?? 0
      expect(a).toBeLessThan(b)
      expect(pairs.has(`${String(a)},${String(b)}`)).toBe(true)
      for (const f of [surface.edges.faces[2 * e] ?? 0, surface.edges.faces[2 * e + 1] ?? 0]) {
        expect(f).toBeLessThan(B)
        expect(triangle(f)).toContain(a)
        expect(triangle(f)).toContain(b)
      }
      expect(surface.edges.sizes[2 * e]).toBeCloseTo(size, 4)
      expect(surface.edges.sizes[2 * e + 1]).toBeCloseTo(size, 4)
    }
    // the boundary is closed: each of its edges between two of its triangles
    expect(E).toBe((3 * B) / 2)
    for (let e = 0; e < E; e++) {
      expect(surface.edges.faces[2 * e]).not.toBe(surface.edges.faces[2 * e + 1])
    }
  })

  it("has the box's 12 edges as its features, not the diagonals of its faces", () => {
    const { segments, faces, sizes } = surface.features
    // the edges along the box's edges: N segments each
    expect(segments.length / 2).toBe(12 * N)
    expect(faces.length).toBe(segments.length)
    expect(sizes.length).toBe(segments.length)
    for (let e = 0; e < segments.length / 2; e++) {
      const [p, q] = [segments[2 * e] ?? 0, segments[2 * e + 1] ?? 0].map((v) =>
        [0, 1, 2].map((a) => vertices[3 * v + a] ?? NaN),
      ) as [number[], number[]]
      // on two faces of the box at once, along one axis
      const onFaces = [0, 1, 2].filter(
        (a) => [0, SIDE].includes(p[a] ?? NaN) && p[a] === q[a],
      ).length
      expect(onFaces, `edge ${String(e)}`).toBe(2)
    }
  })

  it('has the edges of the walls inside once, but those on the boundary', () => {
    // the wall x = h: N x N squares of two triangles; its edges inside the box, not those of its
    // border on the box's faces (the boundary's edges)
    const at = (v: number) => [0, 1, 2].map((a) => vertices[3 * v + a] ?? NaN)
    /** Whether the edge `p q` lies along a face of the box (y or z at a bound at both ends). */
    const border = (p: number, q: number) =>
      [1, 2].some((a) => at(p)[a] === at(q)[a] && [0, SIDE].includes(at(p)[a] ?? NaN))
    const pairs = new Set<string>()
    for (let k = B; k < surface.cell.length; k += 2) {
      const [a = 0, b = 0, c = 0] = triangle(k)
      for (const [p, q] of [
        [a, b],
        [b, c],
        [c, a],
      ] as const) {
        if (!border(p, q)) pairs.add(`${String(Math.min(p, q))},${String(Math.max(p, q))}`)
      }
    }
    const { segments, faces, sizes } = surface.innerEdges
    const E = segments.length / 2
    // the 2 N (N + 1) edges of the squares and their N^2 diagonals, but the 4 N of the border
    expect(E).toBe(pairs.size)
    expect(E).toBe(3 * N * N - 2 * N)
    const size = (4 * (h * h)) / 2 / (h * (2 + Math.SQRT2))
    for (let e = 0; e < E; e++) {
      const [a = 0, b = 0] = [segments[2 * e], segments[2 * e + 1]]
      expect(pairs.has(`${String(a)},${String(b)}`)).toBe(true)
      // between two triangles of the wall, the first of each face's two
      expect(faces[2 * e]).not.toBe(faces[2 * e + 1])
      for (const f of [faces[2 * e] ?? 0, faces[2 * e + 1] ?? 0]) {
        expect(f).toBeGreaterThanOrEqual(B)
        expect((f - B) % 2).toBe(0)
        expect(triangle(f)).toContain(a)
        expect(triangle(f)).toContain(b)
      }
      expect(sizes[2 * e]).toBeCloseTo(size, 4)
      expect(sizes[2 * e + 1]).toBeCloseTo(size, 4)
    }
    // none without walls inside
    expect(surfaceOf({ vertices, cells, facets: facets.slice(0, 2) }).innerEdges.segments).toEqual(
      new Uint32Array(),
    )
  })

  it('leaves out a facet which is no face, and tags past the 32nd', () => {
    const many = Array.from({ length: SURFACE_TAGS + 1 }, (_, k) => ({
      vertices: k === SURFACE_TAGS ? box3dWall(N, 0) : Uint32Array.of(0, 1, 2 * (N + 1) + 5),
    }))
    const s = surfaceOf({ vertices, cells, facets: many })
    expect(s.cell.length).toBe(B)
    expect(s.tags.every((t) => t === 0)).toBe(true)
  })
})
