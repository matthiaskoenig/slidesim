import { describe, expect, test } from 'vitest'
import { fixtureGrid, GRID } from '../scripts/fixture-result'
import { interpolate, Locator } from '../src/ui/locate'

describe('locator', () => {
  const mesh = fixtureGrid()
  const locator = new Locator({ vertices: mesh.vertices, cells: mesh.triangles })
  const N = mesh.triangles.length / 3
  const corner = (k: number, i: number): [number, number] => {
    const v = mesh.triangles[3 * k + i] ?? 0
    return [mesh.vertices[2 * v] ?? 0, mesh.vertices[2 * v + 1] ?? 0]
  }

  test('finds_the_triangle_of_every_centroid', () => {
    for (let k = 0; k < N; k++) {
      const corners = [0, 1, 2].map((i) => corner(k, i))
      const x = corners.reduce((sum, [cx]) => sum + cx, 0) / 3
      const y = corners.reduce((sum, [, cy]) => sum + cy, 0) / 3
      const hit = locator.find(x, y)
      expect(hit?.triangle).toBe(k)
      for (const w of hit?.weights ?? []) expect(w).toBeCloseTo(1 / 3, 12)
    }
  })

  test('a_vertex_gives_its_value', () => {
    const values = Float64Array.from({ length: mesh.vertices.length / 2 }, (_, v) => Math.sqrt(v))
    for (let v = 0; v < values.length; v++) {
      const hit = locator.find(mesh.vertices[2 * v] ?? 0, mesh.vertices[2 * v + 1] ?? 0)
      expect(hit, `vertex ${String(v)}`).toBeDefined()
      if (hit) expect(interpolate(hit, values)).toBeCloseTo(values[v] ?? NaN, 12)
    }
  })

  test('linear_values_are_exact_inside', () => {
    const values = Float64Array.from(
      { length: mesh.vertices.length / 2 },
      (_, v) => 3 * (mesh.vertices[2 * v] ?? 0) - 2 * (mesh.vertices[2 * v + 1] ?? 0),
    )
    for (const [x, y] of [
      [GRID.x0 + 123.4, GRID.y0 + 211.1],
      [GRID.x0 + 777.7, GRID.y0 + 5.5],
      [GRID.x0 + 0, GRID.y0 + 400],
    ] as const) {
      const hit = locator.find(x, y)
      expect(hit).toBeDefined()
      if (hit) expect(interpolate(hit, values)).toBeCloseTo(3 * x - 2 * y, 6)
    }
  })

  test('off_the_mesh_is_nothing', () => {
    expect(locator.find(GRID.x0 - 1, GRID.y0 + 10)).toBeUndefined()
    expect(locator.find(GRID.x0 + 10, GRID.y0 + 401)).toBeUndefined()
    // a hole: two triangles, a gap between them
    const holed = new Locator({
      vertices: Float64Array.of(0, 0, 1, 0, 0, 1, 3, 0, 4, 0, 4, 1),
      cells: Uint32Array.of(0, 1, 2, 3, 4, 5),
    })
    expect(holed.find(2, 0.1)).toBeUndefined()
    expect(holed.find(0.2, 0.2)?.triangle).toBe(0)
    expect(holed.find(3.9, 0.5)?.triangle).toBe(1)
  })
})
