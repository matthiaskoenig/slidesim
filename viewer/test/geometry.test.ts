import { describe, expect, test } from 'vitest'
import {
  INVALID,
  NORMALISED_BOUND,
  bounds,
  cellIndexOfTriangles,
  normalise,
  outline,
  perTriangle,
  uniqueEdges,
} from '../src/gpu/geometry'
import type { Mesh } from '../src/source/types'

/** A unit square of two triangles, plus a third triangle on its right. */
const MESH: Mesh = {
  dimension: 2,
  vertices: Float64Array.from([0, 0, 1, 0, 1, 1, 0, 1, 2, 0.5]),
  cells: Uint32Array.from([0, 1, 2, 0, 2, 3, 1, 4, 2]),
  element: BigUint64Array.from([7n, 7n, 9n]),
  tags: [{ name: 'square', cells: Uint32Array.from([0, 1]) }],
  facets: [{ name: 'wall', vertices: Uint32Array.from([0, 1, 0, 3]) }],
}

/** Sorted `[min, max]` pairs of a pair list, to compare sets of edges. */
function pairs(data: Uint32Array): string[] {
  const out: string[] = []
  for (let k = 0; k < data.length; k += 2) {
    const a = data[k] ?? 0
    const b = data[k + 1] ?? 0
    out.push(`${String(Math.min(a, b))}-${String(Math.max(a, b))}`)
  }
  return out.sort()
}

describe('geometry', () => {
  test('the edges of the mesh, each once', () => {
    expect(pairs(uniqueEdges(MESH.cells, 5))).toEqual(
      ['0-1', '1-2', '2-3', '0-3', '0-2', '1-4', '2-4'].sort(),
    )
  })

  test('the outline of a tag of the triangles is its boundary, of the edges its pairs', () => {
    expect(pairs(outline(MESH, 'square'))).toEqual(['0-1', '1-2', '2-3', '0-3'].sort())
    expect(pairs(outline(MESH, 'wall'))).toEqual(['0-1', '0-3'])
    expect(() => outline(MESH, 'none')).toThrow(/none/)
  })

  test('the bounds of the vertices', () => {
    expect(bounds(MESH.vertices)).toEqual({ min: [0, 0], max: [2, 1] })
  })

  test('cell values go to the triangles of their coarse element, none elsewhere', () => {
    const index = cellIndexOfTriangles(MESH.element, BigUint64Array.from([3n, 7n]))
    expect([...index]).toEqual([1, 1, -1])
    const values = perTriangle(index, Float64Array.from([0.25, 4.5]))
    expect([...values]).toEqual([4.5, 4.5, NaN])
    // the u32 ids of a live mesh
    expect([
      ...cellIndexOfTriangles(Uint32Array.from([9, 7, 9]), BigUint64Array.from([9n])),
    ]).toEqual([0, -1, 0])
  })

  test('values beyond a narrow range keep their place for the interpolation', () => {
    // an edge from 0 to 10 with the range [0, 1]: the colour saturates at a tenth of the edge,
    // where the interpolated normalised value reaches 1
    const [a = 0, b = 0] = normalise(Float64Array.from([0, 10]), 0, 1)
    expect([a, b]).toEqual([0, 10])
    const saturates = (1 - a) / (b - a)
    expect(saturates).toBeCloseTo(0.1, 12)
  })

  test('values are normalised to the range in f32, the missing ones marked', () => {
    const out = normalise(
      Float64Array.from([1e6, 1e6 + 0.25, 1e6 + 1, NaN, Infinity, -5e9]),
      1e6,
      1e6 + 1,
    )
    expect(out).toBeInstanceOf(Float32Array)
    expect([...out.subarray(0, 3)]).toEqual([0, 0.25, 1])
    expect(out[3]).toBe(INVALID)
    expect(out[4]).toBe(INVALID)
    // far out of the range: clamped to a bounded value, still drawn (as the low colour)
    expect(out[5]).toBe(-NORMALISED_BOUND)
    // a range of no width: the middle colour
    expect([...normalise(Float64Array.from([2, 2]), 2, 2)]).toEqual([0.5, 0.5])
  })
})
