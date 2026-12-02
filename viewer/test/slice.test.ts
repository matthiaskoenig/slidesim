// The CPU slice of tetrahedra (src/slice/slice.ts), the exact reference of the GPU's: every case
// of one tetrahedron, and the Kuhn box of the 3D fixture, whose cut covers the square, carries the
// linear fields exactly, and gives no zero-area and no duplicate triangle on a plane through
// vertices, edges and whole faces; the plane of the viewer (plane.ts) clamped to the mesh.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dField, box3dMesh } from '../scripts/fixture-result'
import {
  box3,
  clampSlice,
  defaultSlice,
  formatSlice,
  inPlane,
  onPlane,
  parseSlice,
  planeBounds,
  sliceFromUrl,
} from '../src/slice/plane'
import {
  cutsTet,
  planeAxes,
  planeRule,
  sliceTets,
  sliceValues,
  type Slice,
} from '../src/slice/slice'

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

/** The area of `slice` and its triangles' smallest, and whether a triangle repeats. */
function check(slice: Slice): { area: number; smallest: number; duplicate: boolean } {
  const a = areas(slice)
  const keys = new Set<string>()
  for (let q = 0; q < slice.triangles.length; q += 3) {
    keys.add([...slice.triangles.subarray(q, q + 3)].sort((p, r) => p - r).join(','))
  }
  return {
    area: a.reduce((s, x) => s + x, 0),
    smallest: Math.min(Infinity, ...a),
    duplicate: keys.size !== a.length,
  }
}

/** The largest relative error of `field` (linear) at the points of `slice` on `axis`. */
function fieldError(
  slice: Slice,
  vertices: Float64Array,
  axis: 0 | 1 | 2,
  position: number,
  field: (x: number[]) => number,
): number {
  const nodal = Float64Array.from({ length: vertices.length / 3 }, (_, v) =>
    field([...vertices.subarray(3 * v, 3 * v + 3)]),
  )
  const values = sliceValues(slice, nodal)
  const [u, w] = planeAxes(axis)
  let worst = 0
  for (let p = 0; p < values.length; p++) {
    const x = [0, 0, 0]
    x[axis] = position
    x[u] = slice.points[2 * p] ?? 0
    x[w] = slice.points[2 * p + 1] ?? 0
    const exact = field(x)
    worst = Math.max(worst, Math.abs((values[p] ?? 0) - exact) / Math.max(Math.abs(exact), 1))
  }
  return worst
}

describe('slice_of_one_tetrahedron', () => {
  /** One tetrahedron of corners `p`. */
  const one = (...p: [number, number, number][]) => ({
    vertices: Float64Array.from(p.flat()),
    cells: Uint32Array.of(0, 1, 2, 3),
  })
  const linear = (x: number[]) => 1.5 + 2 * (x[0] ?? 0) - 3 * (x[1] ?? 0) + 0.7 * (x[2] ?? 0)
  const unit = one([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])
  /** The slice on z at `h` of `tet`: its area, triangles and the field's error. */
  const cut = (tet: ReturnType<typeof one>, h: number, axis: 0 | 1 | 2 = 2) => {
    const slice = sliceTets(tet.vertices, tet.cells, axis, h)
    const c = check(slice)
    return {
      ...c,
      triangles: slice.triangles.length / 3,
      points: slice.t.length,
      error: fieldError(slice, tet.vertices, axis, h, linear),
    }
  }

  it('no_cut: above and below', () => {
    expect(cut(unit, 2).triangles).toBe(0)
    expect(cut(unit, -1).triangles).toBe(0)
  })

  it('one_vertex_on_the_plane: the apex touches it, nothing', () => {
    expect(cut(unit, 1).triangles).toBe(0)
  })

  it('a_triangle_cut', () => {
    for (const h of [0.25, 0.5, 0.75]) {
      const c = cut(unit, h)
      expect(c.triangles).toBe(1)
      expect(c.area).toBeCloseTo(0.5 * (1 - h) ** 2, 12)
      expect(c.error).toBeLessThanOrEqual(1e-12)
    }
  })

  it('a_face_on_the_plane: at the lowest bound by the mirror rule, at the highest as the rule', () => {
    // the face z = 0 is the lowest of the mesh
    const low = cut(unit, 0)
    expect(low.triangles).toBe(1)
    expect(low.area).toBeCloseTo(0.5, 12)
    expect(low.error).toBeLessThanOrEqual(1e-12)
    // a face at the top: the apex below
    const top = one([0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 0])
    const high = cut(top, 1)
    expect(high.triangles).toBe(1)
    expect(high.area).toBeCloseTo(0.5, 12)
    expect(high.error).toBeLessThanOrEqual(1e-12)
  })

  it('an_edge_on_the_plane: the rest above, no area', () => {
    const tet = one([0, 0, 0], [1, 0, 0], [0, 1, 1], [0, -1, 1])
    // at the lowest bound (the mirror rule: the edge counts below)
    expect(cut(tet, 0).triangles).toBe(0)
    // inside a mesh (a vertex of no tetrahedron far below: the rule, on the plane is above)
    const vertices = Float64Array.from([...tet.vertices, 0, 0, -5])
    expect(sliceTets(vertices, tet.cells, 2, 0).triangles.length).toBe(0)
  })

  it('an_edge_on_the_plane: the other two on either side', () => {
    const tet = one([0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 1, -1])
    const c = cut(tet, 0)
    expect(c.triangles).toBe(1)
    expect(c.area).toBeCloseTo(0.5, 12)
    expect(c.error).toBeLessThanOrEqual(1e-12)
  })

  it('a_quad_cut', () => {
    // the midpoints of four edges: a parallelogram of area |ab x cd| / 4
    const tet = one([0, 0, -1], [1, 0, -1], [0, 1, 1], [0.3, 2, 1])
    const c = cut(tet, 0)
    expect(c.triangles).toBe(2)
    expect(c.points).toBe(4)
    expect(c.area).toBeCloseTo(0.25, 12)
    expect(c.smallest).toBeGreaterThan(0)
    expect(c.error).toBeLessThanOrEqual(1e-12)
  })

  it('every_axis', () => {
    for (const axis of [0, 1, 2] as const) {
      const c = cut(unit, 0.5, axis)
      expect(c.area).toBeCloseTo(0.125, 12)
      expect(c.error).toBeLessThanOrEqual(1e-12)
    }
  })
})

describe('slice_through_vertices_edges_faces', () => {
  // Review Focus 2: the Kuhn box n = 4 at z = 0.5 L lies exactly on a layer of vertices, edges
  // and faces of the tetrahedra
  const n = 4
  const { vertices, cells } = box3dMesh(n)
  const S = (x: number[]) => box3dField('S', x[0] ?? 0, x[1] ?? 0, x[2] ?? 0, 2)

  for (const axis of [0, 1, 2] as const) {
    it(`axis ${String(axis)} at 0.5 L`, () => {
      const slice = sliceTets(vertices, cells, axis, 0.5 * L)
      const c = check(slice)
      expect(Math.abs(c.area - L * L)).toBeLessThanOrEqual(1e-9 * L * L)
      expect(c.smallest).toBeGreaterThan(1e-9)
      expect(c.duplicate).toBe(false)
      expect([...slice.points].every(Number.isFinite)).toBe(true)
      expect(fieldError(slice, vertices, axis, 0.5 * L, S)).toBeLessThanOrEqual(1e-12)
    })
  }

  it('cutsTet: exactly the tetrahedra sliceTets draws, none of those which only touch the plane', () => {
    // through faces (0.5 L), between layers (0.37 L), at the bounds (the mirror rule at 0)
    for (const axis of [0, 1, 2] as const) {
      for (const position of [0.5 * L, 0.37 * L, L, 0]) {
        const drawn = new Set(sliceTets(vertices, cells, axis, position).tet)
        const rule = planeRule(0, L, position)
        for (let c = 0; c < cells.length / 4; c++) {
          expect(cutsTet(vertices, cells, c, axis, position, rule), String(c)).toBe(drawn.has(c))
        }
      }
    }
    // an edge in the plane, the other two vertices below: it touches the plane, is not drawn
    const touching = Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, -1, 0, -1, -1, 0, 0, 5])
    const tet = Uint32Array.of(0, 1, 2, 3)
    expect(sliceTets(touching, tet, 2, 0).triangles.length).toBe(0)
    expect(cutsTet(touching, tet, 0, 2, 0, planeRule(-1, 5, 0))).toBe(false)
  })
})

describe('slice_position_is_clamped', () => {
  // Review Focus 3: a position outside the mesh is clamped to its bounds, and the slices at the
  // lowest and the highest bound both show the boundary face
  const { vertices, cells } = box3dMesh(4)
  const box = box3(vertices)

  it('clamps to the bounds of the axis', () => {
    expect(clampSlice({ axis: 2, position: -5 }, box)).toEqual({ axis: 2, position: 0 })
    expect(clampSlice({ axis: 0, position: 1e9 }, box)).toEqual({ axis: 0, position: L })
    expect(clampSlice({ axis: 1, position: NaN }, box)).toEqual({ axis: 1, position: L / 2 })
    expect(sliceFromUrl('z:-5', box)).toEqual({ axis: 2, position: 0 })
    expect(sliceFromUrl('y:1000', box)).toEqual({ axis: 1, position: L })
  })

  it('the picture of a slice across x or y has z upwards', () => {
    expect(planeBounds(box, 2)).toEqual({ min: [0, 0], max: [L, L] })
    expect(planeBounds(box, 0)).toEqual({ min: [0, -L], max: [L, 0] })
    expect(planeBounds(box, 1)).toEqual({ min: [0, -L], max: [L, 0] })
    expect(onPlane([10, -20], { axis: 1, position: 5 })).toEqual([10, 5, 20])
    expect(inPlane([10, 5, 20], 1)).toEqual([10, -20])
    expect(onPlane([10, 20], { axis: 2, position: 5 })).toEqual([10, 20, 5])
    expect(inPlane([3, 10, 20], 0)).toEqual([10, -20])
  })

  it('reads and writes the URL, the default z at mid-height', () => {
    expect(parseSlice('z:150')).toEqual({ axis: 2, position: 150 })
    expect(parseSlice(' x : -2.5 ')).toEqual({ axis: 0, position: -2.5 })
    for (const bad of ['', 'w:3', 'z', 'z:', 'z:abc', 'z:1e400', undefined, null]) {
      expect(parseSlice(bad)).toBeUndefined()
      expect(sliceFromUrl(bad, box)).toEqual(defaultSlice(box))
    }
    expect(defaultSlice(box)).toEqual({ axis: 2, position: L / 2 })
    expect(formatSlice({ axis: 1, position: 123.456 })).toBe('y:123.5')
    expect(formatSlice({ axis: 0, position: -0.04 })).toBe('x:0')
  })

  for (const axis of [0, 1, 2] as const) {
    it(`axis ${String(axis)}: the lowest and the highest bound show the boundary face`, () => {
      for (const position of [-5, 1e9]) {
        const plane = clampSlice({ axis, position }, box)
        const slice = sliceTets(vertices, cells, axis, plane.position)
        const c = check(slice)
        expect(Math.abs(c.area - L * L)).toBeLessThanOrEqual(1e-9 * L * L)
        expect(c.smallest).toBeGreaterThan(1e-9)
        expect(c.duplicate).toBe(false)
      }
      // beyond the bounds unclamped: nothing
      expect(sliceTets(vertices, cells, axis, -5).triangles.length).toBe(0)
      expect(sliceTets(vertices, cells, axis, L + 5).triangles.length).toBe(0)
    })
  }
})

describe('a_mesh_whose_faces_are_not_quite_flat', () => {
  // a mesher's coordinates: the top face at L within 1e-14 relative, a vertex a hair above the
  // middle; the bounds and the plane through that vertex as for an exact mesh
  const { vertices, cells } = box3dMesh(4)
  const noisy = vertices.slice()
  for (let v = 0; v < noisy.length / 3; v++) {
    if (noisy[3 * v + 2] === L) noisy[3 * v + 2] = L + (v % 3) * 1e-12
    if (noisy[3 * v + 2] === L / 2 && v % 2 === 0) noisy[3 * v + 2] = L / 2 + 9e-16 * L
  }
  const box = box3(noisy)

  it('the highest bound shows the top face, the middle the whole square', () => {
    for (const position of [box.max[2], L / 2, box.min[2]]) {
      const slice = sliceTets(noisy, cells, 2, position)
      const c = check(slice)
      expect(Math.abs(c.area - L * L), String(position)).toBeLessThanOrEqual(1e-6 * L * L)
      expect(c.smallest).toBeGreaterThan(1e-6)
      expect(c.duplicate).toBe(false)
    }
  })
})
