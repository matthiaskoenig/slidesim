// The sizes of the GPU's buffers of the pressure lines (src/gpu3d/contour-bounds.ts): never short
// of the segments the reference (contours.ts `marchTriangles`) finds, on the cut (per slot, the
// most levels across a tetrahedron, twice) and on the boundary; and the values as the GPU takes
// them, less the lowest.
import { describe, expect, it } from 'vitest'
import { box3dMesh } from '../scripts/fixture-result'
import { surfaceOf } from '../src/gpu3d/boundary'
import {
  fieldInputs,
  mostOnTriangles,
  mostWithin,
  widestTetSpan,
} from '../src/gpu3d/contour-bounds'
import { CONTOUR_TOL, contourLevels, marchTriangles, niceLevels } from '../src/flow/pressure-levels'
import { sliceTets, sliceValues } from '../src/slice/slice'

const box = box3dMesh(5)
/** The most levels across a tetrahedron, as the GPU's span gives it (`tet_spans`). */
const mostAcrossTet = (
  cells: Uint32Array,
  values: Float64Array,
  levels: readonly number[],
  tol: number,
) => mostWithin(widestTetSpan(cells, values), levels, tol)
const valuesOf = (p: (x: number, y: number, z: number) => number) =>
  Float64Array.from({ length: box.vertices.length / 3 }, (_, v) => {
    const [x = 0, y = 0, z = 0] = box.vertices.subarray(3 * v, 3 * v + 3)
    return p(x, y, z)
  })

describe('the buffers of the pressure lines', () => {
  for (const [name, p] of [
    ['linear', (x: number, y: number, z: number) => 2000 - 1.5 * x + 0.75 * y - 0.5 * z],
    ['curved', (x: number, y: number, z: number) => Math.sin(x / 90) * 300 + y * z * 0.002],
    ['a plateau', (x: number) => Math.min(Math.max(x, 200), 400)],
  ] as const) {
    it(`hold every segment of the reference: ${name}`, () => {
      const pressure = valuesOf(p)
      const { levels } = contourLevels(pressure) ?? { levels: [] }
      const span = Math.max(...pressure) - Math.min(...pressure)
      const tol = CONTOUR_TOL * span
      const perSlot = 2 * mostAcrossTet(box.cells, pressure, levels, 2 * tol)
      for (const axis of [0, 1, 2] as const) {
        for (const position of [0, 77, 120, 333.3, 600]) {
          const s = sliceTets(box.vertices, box.cells, axis, position)
          const lines = marchTriangles(
            s.points,
            2,
            s.triangles,
            sliceValues(s, pressure),
            levels,
            tol,
          )
          // a slot per cut tetrahedron
          const slots = new Set(s.tet).size
          expect(lines.level.length).toBeLessThanOrEqual(perSlot * slots)
          // and per tetrahedron
          const per = new Map<number, number>()
          for (const t of lines.triangle) {
            const tet = s.tet[t] ?? 0
            per.set(tet, (per.get(tet) ?? 0) + 1)
          }
          for (const count of per.values()) expect(count).toBeLessThanOrEqual(perSlot)
        }
      }
      const surface = surfaceOf({ ...box, facets: [] })
      const boundary = surface.triangles.subarray(0, 3 * surface.boundary)
      const most = mostOnTriangles(surface.triangles, surface.boundary, pressure, levels, 2 * tol)
      const lines = marchTriangles(box.vertices, 3, boundary, pressure, levels, tol)
      expect(lines.level.length).toBeLessThanOrEqual(most)
      expect(lines.level.length).toBeGreaterThan(0)
    })
  }

  it('the most levels across a tetrahedron: those within its widest span', () => {
    expect(widestTetSpan(Uint32Array.of(0, 1, 2, 3), Float64Array.of(3, 9, 4, 1))).toBe(8)
    // the widest tetrahedron spans 250, which three levels 100 apart fit in (100 to 350)
    const cells = Uint32Array.of(0, 1, 2, 3, 0, 1, 2, 4)
    const values = Float64Array.of(0, 10, 20, 250, 30)
    expect(mostAcrossTet(cells, values, [100, 200, 300], 0)).toBe(3)
    // 150: two
    expect(mostAcrossTet(cells, Float64Array.of(0, 10, 20, 150, 30), [100, 200, 300], 0)).toBe(2)
    expect(mostAcrossTet(cells, values, niceLevels(0, 1000, 10).levels, 0)).toBe(3)
    // a missing value: that tetrahedron draws nothing
    expect(mostAcrossTet(Uint32Array.of(0, 1, 2, 3), Float64Array.of(0, 1, NaN, 900), [1], 0)).toBe(
      0,
    )
  })

  it('take the values less the lowest, a missing one far below', () => {
    const { lo, hi, inputs } = fieldInputs(Float64Array.of(1500, NaN, 1510.25, Infinity, 1490))
    expect([lo, hi]).toEqual([1490, 1510.25])
    expect(Array.from(inputs.subarray(0, 1))).toEqual([10])
    expect(inputs[2]).toBe(20.25)
    expect(inputs[4]).toBe(0)
    expect(inputs[1]).toBeLessThan(-1e37)
    expect(inputs[3]).toBeLessThan(-1e37)
  })
})
