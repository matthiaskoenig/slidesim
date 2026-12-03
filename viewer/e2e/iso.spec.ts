// The iso-surfaces on the GPU (src/gpu3d/iso-pass.ts, marching tetrahedra) against the CPU's
// (iso.ts, the exact reference) in Chromium with WebGPU (SwiftShader, as CI), on the Kuhn box of
// the 3D fixture: a sphere's field at three levels in one extraction, with a slab of missing
// values, gives the same triangles per level (each vertex within f32 of the CPU's), the same
// area, and unit normals on the side of the larger values, which the renderer's WGSL unpacks as
// the CPU does. Levels on the grid (the plane through vertices only, along edges, along faces; a
// ridge and a valley of the field on the level) give the CPU's triangles, all of some area, each
// face once, also when the faces outgrow their table (or a table the device has not the memory
// for: each drawn). The cell values averaged to the vertices on the GPU equal the CPU's average,
// and their iso-surface the CPU's. An extraction which did not fit its buffer grows into it, and
// a buffer far larger than a few extractions in a row asked for shrinks again; one beyond the
// limit is drawn cut short and says so, and the next one works; a second extraction asked for
// while one runs takes its place; one under way when the pass is destroyed resolves.
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, box3dCells, box3dMesh } from '../scripts/fixture-result'
import { vertexAverage } from '../src/gpu3d/average'
import { isoPoints } from '../src/gpu3d/iso'
import type { IsoRead } from './harness/iso'

const L = BOX3D_SIDE
const n = 8
const MESH = box3dMesh(n)
const { cells, centroids } = MESH
type Field = (x: number, y: number, z: number) => number
const fieldOf = (f: Field, mesh: { vertices: Float64Array } = MESH) =>
  Array.from({ length: mesh.vertices.length / 3 }, (_, v) => {
    const [x = 0, y = 0, z = 0] = mesh.vertices.subarray(3 * v, 3 * v + 3)
    return f(x, y, z)
  })
/** A sphere's field about the cube's centre, missing in the slab x < 100 um. */
const SPHERE = fieldOf((x, y, z) =>
  x < 100 ? NaN : (x - L / 2) ** 2 + (y - L / 2) ** 2 + (z - L / 2) ** 2,
)
/** Between the vertices' values (multiples of 75^2): no vertex on a level. */
const SPHERE_LEVELS = [100 ** 2 + 123, 200 ** 2 + 77, 260 ** 2 + 5]
/** Within f32 of the coordinates (um, up to 600). */
const POINT_TOL = 1e-3
const AREA_TOL = 1e-5
/** The 14-bit octahedral normals: within a few 1e-4. */
const NORMAL_TOL = 1e-3
/** iso-pass.ts `SHRINK_AFTER`: the extractions in a row far below the buffer which shrink it. */
const SHRINK_AFTER = 3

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

async function load(
  page: Page,
  options: { capacity?: number; maxTriangles?: number; maxTableEntries?: number } = {},
  mesh: { vertices: Float64Array; cells: Uint32Array } = MESH,
): Promise<void> {
  await page.goto('/e2e/harness/iso.html')
  await page.waitForFunction(() => 'iso' in window)
  const plain = { vertices: [...mesh.vertices], cells: [...mesh.cells] }
  await page.evaluate(([m, o]) => window.iso.load(m, o), [plain, options] as const)
}

function extract(page: Page, nodal: number[], levels: number[]): Promise<IsoRead> {
  return page.evaluate(([v, l]) => window.iso.extract(v, l), [nodal, levels] as const)
}

function cross(p: ArrayLike<number>, t: number): [number, number, number] {
  const c = (k: number, x: number) => p[9 * t + 3 * k + x] ?? NaN
  const u = [0, 1, 2].map((x) => c(1, x) - c(0, x))
  const w = [0, 1, 2].map((x) => c(2, x) - c(0, x))
  const [u0 = 0, u1 = 0, u2 = 0] = u
  const [w0 = 0, w1 = 0, w2 = 0] = w
  return [u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0]
}

function area(p: ArrayLike<number>): number {
  let sum = 0
  for (let t = 0; t < p.length / 9; t++) sum += Math.hypot(...cross(p, t)) / 2
  return sum
}

/**
 * Each triangle of `cpu` has one of `gpu`, each once, with the same vertices in the same turn
 * (any first), within `POINT_TOL`; with `subset`, `gpu` may have fewer (each one of `cpu`'s).
 */
function expectSameTriangles(gpu: number[], cpu: Float64Array, subset = false): void {
  if (!subset) expect(gpu.length).toBe(cpu.length)
  const centroid = (p: ArrayLike<number>, t: number) =>
    [0, 1, 2].map(
      (x) => ((p[9 * t + x] ?? 0) + (p[9 * t + 3 + x] ?? 0) + (p[9 * t + 6 + x] ?? 0)) / 3,
    )
  // the CPU's triangles by the cell of 1 um of their centroids
  const byCell = new Map<string, number[]>()
  for (let t = 0; t < cpu.length / 9; t++) {
    const key = centroid(cpu, t)
      .map((x) => Math.floor(x))
      .join(',')
    byCell.set(key, [...(byCell.get(key) ?? []), t])
  }
  const used = new Set<number>()
  const close = (g: number, c: number) =>
    [0, 1, 2].every((x) => Math.abs((gpu[3 * g + x] ?? NaN) - (cpu[3 * c + x] ?? NaN)) < POINT_TOL)
  const matches = (g: number, c: number) =>
    [0, 1, 2].some((r) => [0, 1, 2].every((k) => close(3 * g + ((k + r) % 3), 3 * c + k)))
  let missing = 0
  for (let g = 0; g < gpu.length / 9; g++) {
    const [x = 0, y = 0, z = 0] = centroid(gpu, g).map((v) => Math.floor(v))
    let found = -1
    search: for (const dx of [-1, 0, 1]) {
      for (const dy of [-1, 0, 1]) {
        for (const dz of [-1, 0, 1]) {
          for (const c of byCell.get([x + dx, y + dy, z + dz].join(',')) ?? []) {
            if (!used.has(c) && matches(g, c)) {
              found = c
              break search
            }
          }
        }
      }
    }
    if (found < 0) missing++
    else used.add(found)
  }
  expect(missing).toBe(0)
}

/** Each triangle has some area and no two the same vertices. */
function expectNoEmptyOrTwice(gpu: number[]): void {
  const seen = new Set<string>()
  for (let t = 0; t < gpu.length / 9; t++) {
    expect(Math.hypot(...cross(gpu, t))).toBeGreaterThan(1e-6)
    const key = [0, 1, 2]
      .map((k) => gpu.slice(9 * t + 3 * k, 9 * t + 3 * k + 3).join(','))
      .sort()
      .join(';')
    expect(seen.has(key)).toBe(false)
    seen.add(key)
  }
}

/** The normals of `gpu` unit, across each triangle, on the side it turns to. */
function expectNormals(gpu: number[], normals: number[]): void {
  for (let t = 0; t < gpu.length / 9; t++) {
    const c = cross(gpu, t)
    const size = Math.hypot(...c)
    for (let k = 0; k < 3; k++) {
      const nk = normals.slice(9 * t + 3 * k, 9 * t + 3 * k + 3)
      expect(Math.abs(Math.hypot(...nk) - 1)).toBeLessThan(1e-5)
      if (size > 1) {
        const along = c.reduce((s, v, x) => s + v * (nk[x] ?? 0), 0) / size
        expect(along).toBeGreaterThan(1 - NORMAL_TOL)
      }
    }
  }
}

test('GPU iso equals the CPU reference', async ({ page }) => {
  await load(page)
  const read = await extract(page, SPHERE, SPHERE_LEVELS)
  let total = 0
  for (const [l, level] of SPHERE_LEVELS.entries()) {
    const cpu = isoPoints(MESH, Float64Array.from(SPHERE), level)
    const gpu = read.points[l] ?? []
    expect(cpu.length).toBeGreaterThan(0)
    expectSameTriangles(gpu, cpu)
    expect(Math.abs(area(gpu) - area(cpu)) / area(cpu)).toBeLessThan(AREA_TOL)
    expectNormals(gpu, read.normals[l] ?? [])
    total += cpu.length / 9
  }
  expect(read.triangles).toBe(total)
  expect(read.asked).toBe(total)
  expect(read.truncated).toBe(false)
  expect(read.drawn).toBe(3 * total)
  // the renderer's WGSL unpacks the vertices as the CPU does
  const unpacked = await page.evaluate(() => window.iso.unpackOnGpu())
  expect(unpacked.vertices).toBe(3 * total)
  expect(unpacked.normal).toBeLessThan(1e-6)
  expect(unpacked.levels).toBe(0)
})

/** The cases of a level on the grid (h = 75): the field, the level, its plane's normal and area. */
const TIES: { name: string; f: Field; level: number; normal: number[]; area: number }[] = [
  {
    name: 'through vertices only',
    f: (x, y, z) => x + 2 * y + 3 * z,
    level: 1050,
    normal: [1, 2, 3],
    // x + 2 y <= 1050 in the square below the plane, lifted by |(1, 2, 3)| / 3
    area: ((1050 * L - (L * L) / 2) / 2) * (Math.sqrt(14) / 3),
  },
  {
    name: 'along edges',
    f: (x, y) => x + y,
    level: 600,
    normal: [1, 1, 0],
    area: L * L * Math.SQRT2,
  },
  { name: 'along faces', f: (x) => x, level: 300, normal: [1, 0, 0], area: L * L },
  { name: 'a ridge', f: (x) => -Math.abs(x - 300), level: 0, normal: [1, 0, 0], area: L * L },
  // drawn by the tetrahedra of smaller index (x < 300), towards their larger values
  { name: 'a valley', f: (x) => Math.abs(x - 300), level: 0, normal: [-1, 0, 0], area: L * L },
]

test('GPU iso equals the CPU reference at levels on the grid', async ({ page }) => {
  await load(page)
  for (const { name, f, level, normal, area: exact } of TIES) {
    const nodal = fieldOf(f)
    const read = await extract(page, nodal, [level])
    const gpu = read.points[0] ?? []
    expectSameTriangles(gpu, isoPoints(MESH, Float64Array.from(nodal), level))
    expectNoEmptyOrTwice(gpu)
    expect(Math.abs(area(gpu) - exact) / exact, name).toBeLessThan(AREA_TOL)
    const unit = normal.map((v) => v / Math.hypot(...normal))
    const normals = read.normals[0] ?? []
    for (let k = 0; k < normals.length; k++) {
      expect(Math.abs((normals[k] ?? NaN) - (unit[k % 3] ?? NaN)), name).toBeLessThan(NORMAL_TOL)
    }
  }
})

test('faces on the levels beyond their table are drawn once', async ({ page }) => {
  // 4 levels of x on the grid of a box of 24 (h = 25): 4 x 1152 faces, more than the 4096
  // entries of the table at first
  const box = box3dMesh(24)
  await load(page, {}, box)
  const levels = [150, 300, 450, 525]
  const read = await extract(
    page,
    fieldOf((x) => x, box),
    levels,
  )
  for (const l of levels.keys()) {
    const gpu = read.points[l] ?? []
    expect(gpu.length / 9).toBe(2 * 24 * 24)
    expect(Math.abs(area(gpu) - L * L) / (L * L)).toBeLessThan(AREA_TOL)
    expectNoEmptyOrTwice(gpu)
  }
})

test('faces on the levels beyond the most entries of their table are each drawn', async ({
  page,
}) => {
  // as above, the table held at its 4096 entries at first, as a device's limits would hold it:
  // the extraction settles, every face drawn (those the table misses by both their tetrahedra)
  const box = box3dMesh(24)
  await load(page, { maxTableEntries: 4096 }, box)
  const levels = [150, 300, 450, 525]
  const field = fieldOf((x) => x, box)
  const read = await extract(page, field, levels)
  expect(read.tableLimit).toBe(4096)
  expect(read.table).toBe(4096)
  for (const [l, level] of levels.entries()) {
    expectSameTriangles(
      distinctTriangles(read.points[l] ?? []),
      isoPoints(box, Float64Array.from(field), level),
    )
  }
})

/** The triangles of `gpu` (`[3k, 3]`), each once: those drawn twice in the same place as one. */
function distinctTriangles(gpu: number[]): number[] {
  const once = new Map<string, number[]>()
  for (let t = 0; t < gpu.length / 9; t++) {
    const triangle = gpu.slice(9 * t, 9 * t + 9)
    const key = [0, 1, 2]
      .map((k) => triangle.slice(3 * k, 3 * k + 3).join(','))
      .sort()
      .join(';')
    once.set(key, triangle)
  }
  return [...once.values()].flat()
}

test('faces beyond a table the device has not the memory for are each drawn', async ({ page }) => {
  // as above, the table at its 4096 entries at first, and the device without the memory for a
  // larger one: the extraction settles, every face drawn, the table's limit come down to it
  const box = box3dMesh(24)
  await load(page, {}, box)
  await page.evaluate(() => {
    window.iso.refuseTables()
  })
  const levels = [150, 300, 450, 525]
  const field = fieldOf((x) => x, box)
  const read = await extract(page, field, levels)
  expect(read.table).toBe(4096)
  expect(read.tableLimit).toBe(4096)
  for (const [l, level] of levels.entries()) {
    expectSameTriangles(
      distinctTriangles(read.points[l] ?? []),
      isoPoints(box, Float64Array.from(field), level),
    )
  }
})

test('GPU vertex average equals the CPU average, and its iso-surface the CPU one', async ({
  page,
}) => {
  await load(page)
  const N = cells.length / 4
  // missing: every 7th cell, and all those around vertex 0 (missing there)
  const values = Array.from({ length: N }, (_, c) => {
    const [x = 0, y = 0, z = 0] = centroids.subarray(3 * c, 3 * c + 3)
    const touches = cells.subarray(4 * c, 4 * c + 4).includes(0)
    return c % 7 === 3 || touches ? NaN : box3dCells(x, y, z, 1) + ((c * 37) % 11) / 50
  })
  const cpu = vertexAverage(MESH, Float64Array.from(values))
  const gpu = await page.evaluate((v) => window.iso.average(v), values)
  expect(gpu.length).toBe(cpu.length)
  for (const [v, expected] of cpu.entries()) {
    const got = gpu[v] ?? NaN
    if (Number.isNaN(expected)) expect(got).toBeLessThan(-1e37)
    else expect(Math.abs(got - expected) / Math.abs(expected)).toBeLessThan(1e-6)
  }
  expect(gpu[0]).toBeLessThan(-1e37)
  // the iso-surface of the averaged values the GPU holds (f32), as the CPU makes it of them
  const level = 1.6123
  const read = await page.evaluate(([v, l]) => window.iso.extractCells(v, l), [
    values,
    [level],
  ] as const)
  const held = Float64Array.from(gpu, (v) => (v < -1e37 ? NaN : v))
  const expected = isoPoints(MESH, held, level)
  expect(expected.length).toBeGreaterThan(0)
  expectSameTriangles(read.points[0] ?? [], expected)
})

test('an extraction which did not fit grows into its buffer', async ({ page }) => {
  await load(page)
  const fitted = await extract(page, SPHERE, SPHERE_LEVELS)
  await load(page, { capacity: 16 })
  const grown = await extract(page, SPHERE, SPHERE_LEVELS)
  expect(grown.triangles).toBe(fitted.triangles)
  expect(grown.truncated).toBe(false)
  expect(grown.capacity).toBeGreaterThanOrEqual(grown.triangles)
  expect(grown.version).toBeGreaterThan(1)
  for (const [l, points] of fitted.points.entries()) {
    expectSameTriangles(grown.points[l] ?? [], Float64Array.from(points))
  }
  // again: fits at once
  const again = await extract(page, SPHERE, SPHERE_LEVELS)
  expect(again.version).toBe(grown.version)
  expect(again.triangles).toBe(fitted.triangles)
})

test('a buffer grown far beyond the extractions shrinks again, after a few', async ({ page }) => {
  await load(page, { capacity: 16 })
  const grown = await extract(page, SPHERE, SPHERE_LEVELS)
  expect(grown.capacity).toBeGreaterThan(16)
  // the smallest sphere alone: less than a quarter of the buffer
  const level = SPHERE_LEVELS[0] ?? 0
  const cpu = isoPoints(MESH, Float64Array.from(SPHERE), level)
  expect(4 * (cpu.length / 9)).toBeLessThan(grown.capacity)
  const small: IsoRead[] = []
  for (let k = 0; k < SHRINK_AFTER + 2; k++) small.push(await extract(page, SPHERE, [level]))
  // kept while fewer than SHRINK_AFTER asked for less, then smaller at once, then kept
  for (const [k, read] of small.entries()) {
    const shrunk = k >= SHRINK_AFTER - 1
    expect(read.capacity, `extraction ${String(k)}`).toBe(
      shrunk ? Math.max(16, 2 * read.triangles) : grown.capacity,
    )
    expect(read.version, `extraction ${String(k)}`).toBe(grown.version + (shrunk ? 1 : 0))
    expect(read.truncated).toBe(false)
    expectSameTriangles(read.points[0] ?? [], cpu)
  }
  // and it grows again when asked
  const again = await extract(page, SPHERE, SPHERE_LEVELS)
  expect(again.triangles).toBe(grown.triangles)
  expect(again.truncated).toBe(false)
})

test('an extraction beyond the limit is drawn cut short and says so', async ({ page }) => {
  await load(page, { capacity: 16, maxTriangles: 400 })
  const [small = 0, , large = 0] = SPHERE_LEVELS
  const cpu = isoPoints(MESH, Float64Array.from(SPHERE), large)
  expect(cpu.length / 9).toBeGreaterThan(400)
  const cut = await extract(page, SPHERE, [large])
  expect(cut.truncated).toBe(true)
  expect(cut.triangles).toBe(400)
  expect(cut.asked).toBe(cpu.length / 9)
  expect(cut.capacity).toBe(400)
  expect(cut.drawn).toBe(3 * 400)
  expectSameTriangles(cut.points[0] ?? [], cpu, true)
  // a smaller one after it: whole
  const whole = await extract(page, SPHERE, [small])
  expect(whole.truncated).toBe(false)
  expectSameTriangles(whole.points[0] ?? [], isoPoints(MESH, Float64Array.from(SPHERE), small))
})

test('a second extraction asked for takes the place of the first', async ({ page }) => {
  await load(page)
  const one = await extract(page, SPHERE, [SPHERE_LEVELS[1] ?? 0])
  const both = await page.evaluate(([v, a, b]) => window.iso.overtaken(v, a, b), [
    SPHERE,
    SPHERE_LEVELS,
    [SPHERE_LEVELS[1] ?? 0],
  ] as const)
  expect(both.resolved).toEqual([one.triangles, one.triangles])
  expect(both.levels).toEqual([SPHERE_LEVELS[1]])
  expect(both.triangles).toBe(one.triangles)
})

test('an extraction under way when the pass is destroyed resolves', async ({ page }) => {
  await load(page)
  const outcome = await page.evaluate(([v, l]) => window.iso.destroyedMidway(v, l), [
    SPHERE,
    SPHERE_LEVELS,
  ] as const)
  expect(outcome).toBe('resolved 0')
  // the page's next pass works
  expect((await extract(page, SPHERE, SPHERE_LEVELS)).triangles).toBeGreaterThan(0)
})

test('no level, a level outside the values or missing values draw nothing', async ({ page }) => {
  await load(page)
  expect((await extract(page, SPHERE, [])).drawn).toBe(0)
  expect((await extract(page, SPHERE, [1e9])).drawn).toBe(0)
  expect((await extract(page, SPHERE, [-1])).drawn).toBe(0)
  expect(
    (
      await extract(
        page,
        SPHERE.map(() => NaN),
        SPHERE_LEVELS,
      )
    ).drawn,
  ).toBe(0)
})
