// The GPU slicer (src/slice/gpu-slice.ts, the viewer's) against the CPU slice (slice.ts, the
// exact reference) in Chromium with WebGPU (SwiftShader, as CI): on the Kuhn box of the 3D
// fixture at planes through vertices, edges and whole faces and between them, on every axis.
// The same area and the same cut tetrahedra, the values within f32, no zero-area or duplicate
// triangle once the empty triangle of a cut of three points is dropped (the GPU's slots keep
// it), the edges of the cut each once (a quad's four sides, never its diagonal) with the size of
// the larger of their cuts, the cut of the walls as facets.ts cuts them, and a slice
// which did not fit its slots grown into them, after which it fits. And on the tiny 3D lobule of
// `voxstrata run` (global-setup.ts), whose coordinates a mesher made: the same cut tetrahedra and
// walls at the bounds and between.
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, box3dCells, box3dField, box3dMesh, box3dWall } from '../scripts/fixture-result'
import { serve } from '../scripts/serve'
import { cutFacets } from '../src/slice/facets'
import { box3 } from '../src/slice/plane'
import { planeAxes, sliceTets, type Slice } from '../src/slice/slice'
import type { Mesh } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'
import { LOBULE3D_RUN_ENV } from './global-setup'
import type { SliceRead } from './harness/slice'

const L = BOX3D_SIDE
const n = 4
const { vertices, cells, centroids } = box3dMesh(n)
const V = vertices.length / 3
const N = cells.length / 4
const MESH: Mesh = {
  dimension: 3,
  vertices,
  cells,
  element: new Uint32Array(N),
  tags: [],
  facets: [
    { name: 'central_wall', vertices: box3dWall(n, n) },
    { name: 'portal_wall', vertices: box3dWall(n, 0) },
  ],
}
const at = (v: number) => [...vertices.subarray(3 * v, 3 * v + 3)] as [number, number, number]
const NODAL = Array.from({ length: V }, (_, v) => box3dField('S', ...at(v), 1))
const CELLS = Array.from({ length: N }, (_, c) => {
  const [x = 0, y = 0, z = 0] = centroids.subarray(3 * c, 3 * c + 3)
  return box3dCells(x, y, z, 1)
})
/** f32 against f64: relative to the values' magnitude (a few units). */
const F32 = 1e-6

let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

async function load(page: Page, capacity?: number, mesh: Mesh = MESH): Promise<void> {
  await page.goto('/e2e/harness/slice.html')
  await page.waitForFunction(() => 'slicer' in window)
  const plain = {
    vertices: [...mesh.vertices],
    cells: [...mesh.cells],
    facets: mesh.facets.map((f) => ({ name: f.name, vertices: [...f.vertices] })),
  }
  await page.evaluate(([m, c]) => window.slicer.load(m, c), [plain, capacity] as const)
}

function slice(
  page: Page,
  axis: 0 | 1 | 2,
  position: number,
  nodal = NODAL,
  cellValues = CELLS,
): Promise<SliceRead> {
  return page.evaluate(([a, p, v, c]) => window.slicer.slice(a, p, v, c), [
    axis,
    position,
    nodal,
    cellValues,
  ] as const)
}

/** The triangles of the GPU's slots, `[k, 6]` coordinates, without the empty ones. */
function gpuTriangles(read: SliceRead): { points: number[][]; empty: number } {
  const P = read.points
  const out: number[][] = []
  let empty = 0
  for (let s = 0; s < read.slots; s++) {
    for (const t of [
      [0, 1, 2],
      [0, 2, 3],
    ]) {
      const tri = t.map((k) => [P[2 * (4 * s + k)] ?? NaN, P[2 * (4 * s + k) + 1] ?? NaN])
      // a cut of three points repeats one: its empty triangle
      const keys = new Set(tri.map((p) => p.join(',')))
      if (keys.size < 3) {
        empty++
        continue
      }
      out.push(tri.flat())
    }
  }
  return { points: out, empty }
}

/** The area of a triangle; the GPU's are counterclockwise in the picture, z upwards on x and y. */
function area(t: readonly number[]): number {
  const [ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0] = t
  return Math.abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2
}

function cpuArea(s: Slice): number {
  let sum = 0
  for (let q = 0; q < s.triangles.length; q += 3) {
    const [i = 0, j = 0, k = 0] = s.triangles.subarray(q, q + 3)
    sum += area([
      ...s.points.subarray(2 * i, 2 * i + 2),
      ...s.points.subarray(2 * j, 2 * j + 2),
      ...s.points.subarray(2 * k, 2 * k + 2),
    ])
  }
  return sum
}

/** The edges of the CPU slice's polygons, each once: `[k]` lengths. */
function cpuEdges(s: Slice): number[] {
  // the triangles of a tetrahedron's cut share the quad's diagonal: within it, counted twice
  const byTet = new Map<number, Map<string, number>>()
  for (let q = 0; q < s.tet.length; q++) {
    const tet = s.tet[q] ?? 0
    let edges = byTet.get(tet)
    if (!edges) byTet.set(tet, (edges = new Map<string, number>()))
    const tri = [...s.triangles.subarray(3 * q, 3 * q + 3)]
    for (let k = 0; k < 3; k++) {
      const pair = [tri[k] ?? 0, tri[(k + 1) % 3] ?? 0].sort((a, b) => a - b).join(',')
      edges.set(pair, (edges.get(pair) ?? 0) + 1)
    }
  }
  const all = new Set<string>()
  for (const edges of byTet.values()) {
    for (const [pair, count] of edges) if (count === 1) all.add(pair)
  }
  return [...all].map((pair) => {
    const [i = 0, j = 0] = pair.split(',').map(Number)
    return Math.hypot(
      (s.points[2 * j] ?? 0) - (s.points[2 * i] ?? 0),
      (s.points[2 * j + 1] ?? 0) - (s.points[2 * i + 1] ?? 0),
    )
  })
}

/**
 * The edges of the CPU slice's polygons, each once, with the smaller and the larger size of the
 * cuts they bound (4 area / perimeter of a tetrahedron's cut, as slice.wgsl `slot_size`; one cut:
 * its size twice), by their midpoints: `[x, y, smaller, larger]`.
 */
function cpuEdgeSizes(s: Slice): [number, number, number, number][] {
  const point = (i: number) => [s.points[2 * i] ?? 0, s.points[2 * i + 1] ?? 0] as const
  const byTet = new Map<number, { area: number; counts: Map<string, number> }>()
  for (let q = 0; q < s.tet.length; q++) {
    const tet = s.tet[q] ?? 0
    let cut = byTet.get(tet)
    if (!cut) byTet.set(tet, (cut = { area: 0, counts: new Map<string, number>() }))
    const tri = [...s.triangles.subarray(3 * q, 3 * q + 3)]
    cut.area += area(tri.flatMap((i) => [...point(i)]))
    for (let k = 0; k < 3; k++) {
      const pair = [tri[k] ?? 0, tri[(k + 1) % 3] ?? 0].sort((a, b) => a - b).join(',')
      cut.counts.set(pair, (cut.counts.get(pair) ?? 0) + 1)
    }
  }
  const sizes = new Map<string, number[]>()
  for (const { area: a, counts } of byTet.values()) {
    const sides = [...counts].filter(([, count]) => count === 1).map(([pair]) => pair)
    let perimeter = 0
    for (const pair of sides) {
      const [i = 0, j = 0] = pair.split(',').map(Number)
      const [ax, ay] = point(i)
      const [bx, by] = point(j)
      perimeter += Math.hypot(bx - ax, by - ay)
    }
    for (const pair of sides) sizes.set(pair, [...(sizes.get(pair) ?? []), (4 * a) / perimeter])
  }
  return [...sizes].map(([pair, list]) => {
    const [i = 0, j = 0] = pair.split(',').map(Number)
    const [ax, ay] = point(i)
    const [bx, by] = point(j)
    return [(ax + bx) / 2, (ay + by) / 2, Math.min(...list), Math.max(...list)]
  })
}

/**
 * Each edge of the GPU's slice has the sizes of the CPU's edge at its midpoint, within `tol`
 * (relative to `scale`; f32 by default). The CPU's edges are found by their midpoints in a grid
 * of cells of the tolerance (the nearest among those of the 3 x 3 cells around a GPU edge's
 * midpoint, all that lie within it), and the worst of the edges is expected: a slice has
 * thousands of edges, which one by one (each against all, each expected) took seconds a slice.
 */
function expectEdgeSizes(
  gpu: SliceRead,
  cpu: Slice,
  scale: number,
  where: string,
  tol = 1e-5,
): void {
  const expected = cpuEdgeSizes(cpu)
  expect(gpu.edgeSizes.length, where).toBe(2 * expected.length)
  const within = tol * scale
  const cell = (x: number) => Math.floor(x / within)
  const grid = new Map<string, [number, number, number, number][]>()
  for (const e of expected) {
    const key = `${String(cell(e[0]))},${String(cell(e[1]))}`
    grid.set(key, [...(grid.get(key) ?? []), e])
  }
  let [far, smaller, larger] = [0, 0, 0]
  for (let k = 0; 4 * k < gpu.edges.length; k++) {
    const [ax = 0, ay = 0, bx = 0, by = 0] = gpu.edges.slice(4 * k, 4 * k + 4)
    const [mx, my] = [(ax + bx) / 2, (ay + by) / 2]
    let best: [number, number, number, number] | undefined
    let distance = Infinity
    for (let i = cell(mx) - 1; i <= cell(mx) + 1; i++) {
      for (let j = cell(my) - 1; j <= cell(my) + 1; j++) {
        for (const e of grid.get(`${String(i)},${String(j)}`) ?? []) {
          const d = Math.hypot(e[0] - mx, e[1] - my)
          if (d < distance) [best, distance] = [e, d]
        }
      }
    }
    far = Math.max(far, distance)
    if (!best) continue
    smaller = Math.max(smaller, Math.abs((gpu.edgeSizes[2 * k] ?? NaN) - best[2]))
    larger = Math.max(larger, Math.abs((gpu.edgeSizes[2 * k + 1] ?? NaN) - best[3]))
  }
  expect(far, `${where}: the farthest GPU edge from a CPU edge`).toBeLessThanOrEqual(within)
  expect(smaller, `${where}: the smaller sizes`).toBeLessThanOrEqual(within)
  expect(larger, `${where}: the larger sizes`).toBeLessThanOrEqual(within)
}

function lengths(segments: readonly number[]): number[] {
  const out: number[] = []
  for (let k = 0; k < segments.length; k += 4) {
    const [a = 0, b = 0, c = 0, d = 0] = segments.slice(k, k + 4)
    out.push(Math.hypot(c - a, d - b))
  }
  return out
}

const sum = (xs: readonly number[]) => xs.reduce((s, x) => s + x, 0)

for (const capacity of [undefined, 1]) {
  test(`gpu_slice_equals_cpu_slice${capacity ? '_after_it_grew' : ''}`, async ({ page }) => {
    await load(page, capacity)
    for (const axis of [0, 1, 2] as const) {
      for (const position of [0.5 * L, 0.37 * L, L / n, L, 0]) {
        const where = `axis ${String(axis)} at ${position.toFixed(1)}`
        const cpu = sliceTets(vertices, cells, axis, position)
        const gpu = await slice(page, axis, position)
        // fitted: the slots asked for are all there, a fit after finds nothing to grow
        expect(gpu.fitted, where).toBe(true)
        expect(gpu.capacity, where).toBeGreaterThanOrEqual(gpu.slots)
        expect(gpu.tets.length, where).toBe(gpu.slots)
        // the same cut tetrahedra, each once
        expect(new Set(gpu.tets).size, where).toBe(gpu.slots)
        expect(
          [...gpu.tets].sort((a, b) => a - b),
          where,
        ).toEqual([...new Set(cpu.tet)].sort((a, b) => a - b))
        // the same area; no zero-area or duplicate triangle but the empty ones of the slots
        const { points: tris, empty } = gpuTriangles(gpu)
        const a = tris.map(area)
        expect(Math.min(...a), where).toBeGreaterThan(1e-6)
        expect(Math.abs(sum(a) - cpuArea(cpu)), where).toBeLessThanOrEqual(1e-5 * L * L)
        expect(Math.abs(sum(a) - L * L), where).toBeLessThanOrEqual(1e-5 * L * L)
        expect(tris.length + empty, where).toBe(2 * gpu.slots)
        expect(tris.length, where).toBe(cpu.triangles.length / 3)
        const keys = new Set(
          tris.map((t) =>
            [0, 1, 2]
              .map((k) => `${String(t[2 * k])},${String(t[2 * k + 1])}`)
              .sort()
              .join(';'),
          ),
        )
        expect(keys.size, where).toBe(tris.length)
        // the values: the linear field at the points, a cell's value on both its triangles
        const [u, w] = planeAxes(axis)
        for (let p = 0; p < 4 * gpu.slots; p++) {
          const x = [0, 0, 0]
          x[axis] = position
          x[u] = gpu.points[2 * p] ?? NaN
          x[w] = gpu.points[2 * p + 1] ?? NaN
          const exact = box3dField('S', x[0] ?? 0, x[1] ?? 0, x[2] ?? 0, 1)
          expect(
            Math.abs((gpu.values[p] ?? NaN) - exact),
            `${where} point ${String(p)}`,
          ).toBeLessThanOrEqual(F32 * Math.abs(exact))
        }
        for (let s = 0; s < gpu.slots; s++) {
          const exact = CELLS[gpu.tets[s] ?? 0] ?? NaN
          for (const k of [0, 1]) {
            expect(Math.abs((gpu.cellValues[2 * s + k] ?? NaN) - exact), where).toBeLessThanOrEqual(
              F32 * exact,
            )
          }
        }
        // the edges of the cut, each once: as many and as long as the CPU's
        const edges = cpuEdges(cpu)
        const gpuEdges = lengths(gpu.edges)
        expect(gpuEdges.length, where).toBe(edges.length)
        expect(Math.abs(sum(gpuEdges) - sum(edges)), where).toBeLessThanOrEqual(1e-5 * sum(edges))
        // each with the smaller and the larger size of its cuts, whichever slot drew it
        expectEdgeSizes(gpu, cpu, L, where)
        // the walls, as facets.ts cuts them
        for (const name of ['portal_wall', 'central_wall']) {
          const expected = lengths([...cutFacets(MESH, { axis, position }, name)])
          const got = lengths(gpu.outlines[name] ?? [])
          expect(got.length, `${where} ${name}`).toBe(expected.length)
          expect(Math.abs(sum(got) - sum(expected)), `${where} ${name}`).toBeLessThanOrEqual(
            1e-5 * L,
          )
        }
      }
    }
  })
}

test('a_quad_cut_draws_its_four_sides', async ({ page }) => {
  // one tetrahedron, two vertices on each side of z = 50: its cut is a square of side 50, drawn
  // as two triangles; its edges are the square's four sides, without the diagonal between them,
  // each of the size of the square (4 area / perimeter: its side) on both sides
  const tet: Mesh = {
    dimension: 3,
    vertices: Float64Array.of(0, 0, 0, 100, 0, 0, 0, 100, 100, 0, 0, 100),
    cells: Uint32Array.of(0, 1, 2, 3),
    element: new Uint32Array(1),
    tags: [],
    facets: [],
  }
  await load(page, undefined, tet)
  const gpu = await slice(page, 2, 50, [0, 0, 0, 0], [0])
  expect(gpu.slots).toBe(1)
  const { points: tris } = gpuTriangles(gpu)
  expect(tris.length).toBe(2)
  expect(sum(tris.map(area))).toBeCloseTo(2500, 3)
  const sides = lengths(gpu.edges)
  expect(sides.length).toBe(4)
  for (const side of sides) expect(side).toBeCloseTo(50, 4)
  // the square bounds each alone: its size twice
  expect(gpu.edgeSizes).toHaveLength(8)
  for (const size of gpu.edgeSizes) expect(size).toBeCloseTo(50, 3)
  // the CPU's cut alike: four sides, the diagonal shared by its triangles not among them
  const cpu = sliceTets(tet.vertices, tet.cells, 2, 50)
  expect(cpu.triangles.length / 3).toBe(2)
  expect(cpuEdges(cpu).map((e) => e.toFixed(3))).toEqual(['50.000', '50.000', '50.000', '50.000'])
})

test('two_callers_of_one_plane_slice_once', async ({ page }) => {
  // the panels of a mesh ask for the same plane, each with an object of its own
  await load(page)
  expect(await page.evaluate(() => window.slicer.twice(2, 222))).toBe(1)
})

test('a_plane_overtaken_is_drawable_before_the_next_slice', async ({ page }) => {
  // a drag: the first plane fitted while the second waits is told (its frame drawn) before the
  // second is sliced; the last asked for settles
  await load(page)
  const { told, settled } = await page.evaluate(() => window.slicer.overtaken(2, 111, 333))
  expect(told).toEqual([111])
  expect(settled).toBe(333)
})

test.describe('on the tiny 3D lobule of voxstrata run', () => {
  const run = process.env[LOBULE3D_RUN_ENV]
  test.skip(run === undefined, 'needs target/release/voxstrata (scripts/check.sh)')

  test('gpu_slice_equals_cpu_slice_on_a_meshed_lobule', async ({ page }) => {
    if (run === undefined) return
    const server = await serve(run)
    try {
      const mesh = (await openZarrResult(`${server.url}result.zarr`)).mesh
      await load(page, undefined, mesh)
      const zeros = new Array<number>(mesh.vertices.length / 3).fill(0)
      const cellZeros = new Array<number>(mesh.cells.length / 4).fill(0)
      const box = box3(mesh.vertices)
      for (const axis of [0, 1, 2] as const) {
        const lo = box.min[axis]
        const hi = box.max[axis]
        for (const f of [0, 0.13, 0.5, 0.77, 1]) {
          const position = f === 0 ? lo : f === 1 ? hi : lo + f * (hi - lo)
          const where = `axis ${String(axis)} at ${position.toFixed(3)}`
          const cpu = sliceTets(mesh.vertices, mesh.cells, axis, position)
          const gpu = await slice(page, axis, position, zeros, cellZeros)
          expect(gpu.fitted, where).toBe(true)
          // the slab's flat top and bottom show at the bounds of z; on x and y a bound touches
          // the hexagon in an edge or a vertex: nothing
          if (axis === 2) expect(gpu.slots, where).toBeGreaterThan(0)
          expect(
            [...gpu.tets].sort((a, b) => a - b),
            where,
          ).toEqual([...new Set(cpu.tet)].sort((a, b) => a - b))
          const a = gpuTriangles(gpu).points.map(area)
          expect(Math.abs(sum(a) - cpuArea(cpu)), where).toBeLessThanOrEqual(1e-5 * cpuArea(cpu))
          expect(lengths(gpu.edges).length, where).toBe(cpuEdges(cpu).length)
          // a mesher's coordinates: a point on an edge nearly in the plane moves with the f32
          // of its ends (the area above is a sum, its error averages out)
          const extent = Math.max(...[0, 1, 2].map((k) => (box.max[k] ?? 0) - (box.min[k] ?? 0)))
          expectEdgeSizes(gpu, cpu, extent, where, 1e-3)
          for (const { name } of mesh.facets) {
            const expected = lengths([...cutFacets(mesh, { axis, position }, name)])
            const got = lengths(gpu.outlines[name] ?? [])
            expect(got.length, `${where} ${name}`).toBe(expected.length)
          }
        }
      }
    } finally {
      await server.close()
    }
  })
})
