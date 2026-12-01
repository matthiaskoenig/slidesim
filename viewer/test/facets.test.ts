// The cut of the facet tags (src/slice/facets.ts), the CPU reference of the GPU's: the walls of
// the Kuhn box of the 3D fixture (`portal_wall` at x = 0, `central_wall` at x = L), crossed by
// a plane, along a plane through their edges, and lying in the plane (outlined).
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dMesh, box3dWall } from '../scripts/fixture-result'
import { cutFacets } from '../src/slice/facets'
import type { Mesh } from '../src/source/types'

const L = BOX3D_SIDE
const n = 4

function mesh(): Mesh {
  const { vertices, cells } = box3dMesh(n)
  return {
    dimension: 3,
    vertices,
    cells,
    element: new Uint32Array(cells.length / 4),
    tags: [],
    facets: [
      { name: 'central_wall', vertices: box3dWall(n, n) },
      { name: 'portal_wall', vertices: box3dWall(n, 0) },
    ],
  }
}

/** The segments `[k, 4]` as rows, each with its points in order, sorted. */
function rows(segments: Float64Array): number[][] {
  const out: number[][] = []
  for (let k = 0; k < segments.length; k += 4) {
    const [a = 0, b = 0, c = 0, d = 0] = segments.subarray(k, k + 4)
    out.push(a < c || (a === c && b <= d) ? [a, b, c, d] : [c, d, a, b])
  }
  return out.sort((p, q) => p.join(',').localeCompare(q.join(',')))
}

const length = (r: number[]) => Math.hypot((r[2] ?? 0) - (r[0] ?? 0), (r[3] ?? 0) - (r[1] ?? 0))

describe('cutFacets', () => {
  const box = mesh()

  it('the_cut_of_portal_wall_at_mid_height_is_the_segment_x_0', () => {
    // z = 0.5 L lies on a layer of the wall's edges: each edge once, along x = 0
    const segments = rows(cutFacets(box, { axis: 2, position: 0.5 * L }, 'portal_wall'))
    expect(segments).toHaveLength(n)
    for (const r of segments) {
      expect(r[0]).toBe(0)
      expect(r[2]).toBe(0)
    }
    expect(segments.reduce((s, r) => s + length(r), 0)).toBeCloseTo(L, 9)
    // they tile [0, L] in y without overlap
    const ys = segments.map((r) => [r[1] ?? 0, r[3] ?? 0].sort((a, b) => a - b))
    ys.sort((a, b) => (a[0] ?? 0) - (b[0] ?? 0))
    ys.forEach((y, k) => {
      expect(y[0]).toBeCloseTo((k * L) / n, 9)
      expect(y[1]).toBeCloseTo(((k + 1) * L) / n, 9)
    })
  })

  it('a plane between the layers crosses the wall along x = 0 once', () => {
    const segments = rows(cutFacets(box, { axis: 2, position: 0.37 * L }, 'portal_wall'))
    for (const r of segments) {
      expect(r[0]).toBe(0)
      expect(r[2]).toBe(0)
    }
    expect(segments.reduce((s, r) => s + length(r), 0)).toBeCloseTo(L, 9)
    // a slice on y: the line z from 0 to L at x = 0, (x, z) in the plane
    const onY = rows(cutFacets(box, { axis: 1, position: 0.37 * L }, 'central_wall'))
    for (const r of onY) {
      expect(r[0]).toBeCloseTo(L, 12)
      expect(r[2]).toBeCloseTo(L, 12)
    }
    expect(onY.reduce((s, r) => s + length(r), 0)).toBeCloseTo(L, 9)
  })

  it('a_wall_in_the_plane_is_outlined', () => {
    // x = L: central_wall lies in the plane (the highest bound); x = 0: portal_wall (the
    // lowest, by the mirror rule): the square's border, not its triangles
    for (const [position, name] of [
      [L, 'central_wall'],
      [0, 'portal_wall'],
    ] as const) {
      const segments = rows(cutFacets(box, { axis: 0, position }, name))
      expect(segments).toHaveLength(4 * n)
      expect(segments.reduce((s, r) => s + length(r), 0)).toBeCloseTo(4 * L, 9)
      const border = (v: number | undefined) => v === 0 || v === L
      for (const r of segments) {
        // along the border: y constant at 0 or L, or z
        const alongY = r[1] === r[3] && border(r[1])
        const alongZ = r[0] === r[2] && border(r[0])
        expect(alongY || alongZ, r.join(',')).toBe(true)
      }
    }
    // the other wall is not in the plane: nothing at x = L for portal_wall
    expect(cutFacets(box, { axis: 0, position: L }, 'portal_wall').length).toBe(0)
  })
})
