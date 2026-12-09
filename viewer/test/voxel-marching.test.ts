// The marching cubes' table of the voxel viewer's iso-surfaces (voxel/gpu/marching.ts): its
// triangles close every surface (each edge of the mesh shared by two triangles, in opposite
// directions), on any field, the cells agreeing on their shared faces.
import { describe, expect, test } from 'vitest'
import { CUBE_EDGES, MAX_CASE_ENTRIES, marchingTable } from '../voxel/gpu/marching'

/** A pseudo-random sequence in [0, 1) of a fixed seed (a 32-bit linear congruential one). */
function sequence(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 2 ** 32
  }
}

/**
 * The triangles of the iso-surface at `level` of `field` on a grid of `n`^3 voxels, each vertex
 * named by the grid edge it lies on ("x,y,z,axis" of the edge's low end).
 */
function surface(n: number, field: (i: number, j: number, k: number) => number, level: number) {
  const table = marchingTable()
  const triangles: [string, string, string][] = []
  for (let k = 0; k + 1 < n; k++)
    for (let j = 0; j + 1 < n; j++)
      for (let i = 0; i + 1 < n; i++) {
        let index = 0
        for (let c = 0; c < 8; c++) {
          if (field(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)) > level) index |= 1 << c
        }
        const name = (e: number): string => {
          const [a, b] = CUBE_EDGES[e] ?? [0, 0]
          const low = Math.min(a, b)
          const axis = Math.log2(a ^ b)
          return `${String(i + (low & 1))},${String(j + ((low >> 1) & 1))},${String(k + ((low >> 2) & 1))},${String(axis)}`
        }
        for (let t = 0; t < MAX_CASE_ENTRIES; t += 3) {
          const e0 = table[index * MAX_CASE_ENTRIES + t] ?? -1
          if (e0 < 0) break
          const e1 = table[index * MAX_CASE_ENTRIES + t + 1] ?? -1
          const e2 = table[index * MAX_CASE_ENTRIES + t + 2] ?? -1
          triangles.push([name(e0), name(e1), name(e2)])
        }
      }
  return triangles
}

describe('marching cubes', () => {
  test('each case crosses exactly the edges whose corners differ', () => {
    const table = marchingTable()
    for (let index = 0; index < 256; index++) {
      const crossed = new Set<number>()
      for (let t = 0; t < MAX_CASE_ENTRIES; t++) {
        const e = table[index * MAX_CASE_ENTRIES + t] ?? -1
        if (e >= 0) crossed.add(e)
      }
      const expected = new Set<number>()
      CUBE_EDGES.forEach(([a, b], e) => {
        if (((index >> a) & 1) !== ((index >> b) & 1)) expected.add(e)
      })
      expect(
        [...crossed].sort((x, y) => x - y),
        `case ${String(index)}`,
      ).toEqual([...expected].sort((x, y) => x - y))
    }
  })

  test('the_marching_table_makes_closed_surfaces', () => {
    // a random field inside a box of 10^3 voxels, its border below the level: every surface is
    // closed, each mesh edge used once in each direction
    for (const seed of [1, 2, 3, 4]) {
      const random = sequence(seed)
      const n = 10
      const values = Array.from({ length: n ** 3 }, () => random())
      const field = (i: number, j: number, k: number): number => {
        const border = [i, j, k].some((c) => c === 0 || c === n - 1)
        return border ? -1 : (values[i + n * (j + n * k)] ?? 0)
      }
      const triangles = surface(n, field, 0.5)
      expect(triangles.length).toBeGreaterThan(100)
      const edges = new Map<string, number>()
      for (const [a, b, c] of triangles) {
        for (const [p, q] of [
          [a, b],
          [b, c],
          [c, a],
        ] as const) {
          edges.set(`${p}|${q}`, (edges.get(`${p}|${q}`) ?? 0) + 1)
        }
      }
      for (const [edge, count] of edges) {
        const [p, q] = edge.split('|')
        expect(count, `seed ${String(seed)}: ${edge}`).toBe(1)
        expect(edges.get(`${q ?? ''}|${p ?? ''}`), `seed ${String(seed)}: ${edge}`).toBe(1)
      }
    }
  })
})
