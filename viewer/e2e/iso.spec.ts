// The iso-surfaces on the GPU (src/gpu3d/iso-pass.ts, marching tetrahedra) against the CPU's
// (iso.ts, the exact reference) in Chromium with WebGPU (SwiftShader, as CI), on the Kuhn box of
// the 3D fixture: a sphere's field at three levels in one extraction, with a slab of missing
// values, gives the same triangles per level (each vertex within f32 of the CPU's), the same
// area, and normals of unit length on the side of the larger values; a linear field at a level
// through vertices, edges and faces gives the exact plane; an extraction which did not fit its
// buffer grows into it; a second extraction asked for while one runs takes its place.
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, box3dMesh } from '../scripts/fixture-result'
import { isoPoints } from '../src/gpu3d/iso'
import type { IsoRead } from './harness/iso'

const L = BOX3D_SIDE
const n = 8
const { vertices, cells } = box3dMesh(n)
const V = vertices.length / 3
const at = (v: number) => [...vertices.subarray(3 * v, 3 * v + 3)] as [number, number, number]
/** A sphere's field about the cube's centre, missing in the slab x < 100 um. */
const SPHERE = Array.from({ length: V }, (_, v) => {
  const [x, y, z] = at(v)
  return x < 100 ? NaN : (x - L / 2) ** 2 + (y - L / 2) ** 2 + (z - L / 2) ** 2
})
/** Between the vertices' values (multiples of 75^2): no vertex on a level. */
const SPHERE_LEVELS = [100 ** 2 + 123, 200 ** 2 + 77, 260 ** 2 + 5]
const LINEAR = Array.from({ length: V }, (_, v) => {
  const [x, y, z] = at(v)
  return x + 2 * y + 3 * z
})
/** Within f32 of the coordinates (um, up to 600). */
const POINT_TOL = 1e-3
const AREA_TOL = 1e-5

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

async function load(page: Page, capacity?: number): Promise<void> {
  await page.goto('/e2e/harness/iso.html')
  await page.waitForFunction(() => 'iso' in window)
  const plain = { vertices: [...vertices], cells: [...cells] }
  await page.evaluate(([m, c]) => window.iso.load(m, c), [plain, capacity] as const)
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
 * (any first), within `POINT_TOL`.
 */
function expectSameTriangles(gpu: number[], cpu: Float64Array): void {
  expect(gpu.length).toBe(cpu.length)
  const T = cpu.length / 9
  const centroid = (p: ArrayLike<number>, t: number) =>
    [0, 1, 2].map(
      (x) => ((p[9 * t + x] ?? 0) + (p[9 * t + 3 + x] ?? 0) + (p[9 * t + 6 + x] ?? 0)) / 3,
    )
  // the GPU's triangles by the cell of 1 um of their centroids
  const cell = (c: number[]) => c.map((x) => Math.floor(x)).join(',')
  const byCell = new Map<string, number[]>()
  for (let t = 0; t < T; t++) {
    const key = cell(centroid(gpu, t))
    byCell.set(key, [...(byCell.get(key) ?? []), t])
  }
  const used = new Set<number>()
  const close = (a: number, b: number) =>
    [0, 1, 2].every((x) => Math.abs((gpu[3 * a + x] ?? NaN) - (cpu[3 * b + x] ?? NaN)) < POINT_TOL)
  const matches = (g: number, c: number) =>
    [0, 1, 2].some((r) => [0, 1, 2].every((k) => close(3 * g + ((k + r) % 3), 3 * c + k)))
  let missing = 0
  for (let t = 0; t < T; t++) {
    const [x = 0, y = 0, z = 0] = centroid(cpu, t).map((v) => Math.floor(v))
    let found = -1
    search: for (const dx of [-1, 0, 1]) {
      for (const dy of [-1, 0, 1]) {
        for (const dz of [-1, 0, 1]) {
          for (const g of byCell.get([x + dx, y + dy, z + dz].join(',')) ?? []) {
            if (!used.has(g) && matches(g, t)) {
              found = g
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

test('GPU iso equals the CPU reference', async ({ page }) => {
  await load(page)
  const read = await extract(page, SPHERE, SPHERE_LEVELS)
  const mesh = { vertices, cells }
  let total = 0
  for (const [l, level] of SPHERE_LEVELS.entries()) {
    const cpu = isoPoints(mesh, Float64Array.from(SPHERE), level)
    const gpu = read.points[l] ?? []
    expect(cpu.length).toBeGreaterThan(0)
    expectSameTriangles(gpu, cpu)
    expect(Math.abs(area(gpu) - area(cpu)) / area(cpu)).toBeLessThan(AREA_TOL)
    // the normals: unit, across the triangle, on the side it turns to (the larger values)
    const normals = read.normals[l] ?? []
    for (let t = 0; t < gpu.length / 9; t++) {
      const c = cross(gpu, t)
      const size = Math.hypot(...c)
      for (let k = 0; k < 3; k++) {
        const nk = normals.slice(9 * t + 3 * k, 9 * t + 3 * k + 3)
        expect(Math.abs(Math.hypot(...nk) - 1)).toBeLessThan(1e-5)
        if (size > 1)
          expect(c.reduce((s, v, x) => s + v * (nk[x] ?? 0), 0) / size).toBeGreaterThan(0.999)
      }
    }
    total += cpu.length / 9
  }
  expect(read.triangles).toBe(total)
  expect(read.drawn).toBe(3 * total)
})

test('GPU iso of a linear field is the exact plane', async ({ page }) => {
  await load(page)
  // h = 75: vertices, edges and faces on the level
  const level = 1050
  const read = await extract(page, LINEAR, [level])
  const gpu = read.points[0] ?? []
  expectSameTriangles(gpu, isoPoints({ vertices, cells }, Float64Array.from(LINEAR), level))
  for (let k = 0; k < gpu.length; k += 3) {
    const f = (gpu[k] ?? NaN) + 2 * (gpu[k + 1] ?? NaN) + 3 * (gpu[k + 2] ?? NaN)
    expect(Math.abs(f - level) / level).toBeLessThan(1e-6)
  }
  // x + 2 y <= 1050 in the square below the plane: 1050 L - L^2 / 2 halved, lifted by sqrt(14) / 3
  const exact = ((level * L - (L * L) / 2) / 2) * (Math.sqrt(14) / 3)
  expect(Math.abs(area(gpu) - exact) / exact).toBeLessThan(AREA_TOL)
  const unit = [1, 2, 3].map((v) => v / Math.sqrt(14))
  const normals = read.normals[0] ?? []
  for (let k = 0; k < normals.length; k++) {
    expect(Math.abs((normals[k] ?? NaN) - (unit[k % 3] ?? NaN))).toBeLessThan(1e-5)
  }
})

test('an extraction which did not fit grows into its buffer', async ({ page }) => {
  await load(page)
  const fitted = await extract(page, SPHERE, SPHERE_LEVELS)
  await load(page, 16)
  const grown = await extract(page, SPHERE, SPHERE_LEVELS)
  expect(grown.triangles).toBe(fitted.triangles)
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
