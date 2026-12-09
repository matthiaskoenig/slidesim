// The voxel viewer's iso-surfaces (voxel/gpu/iso-pass.ts) in Chromium with WebGPU (SwiftShader, as
// CI): marching cubes on the GPU over the bricks of a level, on a grid of 128 x 64 x 8 voxels of
// 1 um whose bricks hold a linear field (harness/voxel-iso.ts). The surface of a level of a linear
// field is a piece of a plane: every vertex lies on it, and the triangles cover the plane where it
// crosses the box of the voxel centres, across the border of the two bricks.
import { expect, test, type Page } from '@playwright/test'

type Vec3 = [number, number, number]
const linear = (p: Vec3): number => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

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

async function open(page: Page, nanFromX?: number, capacity?: number): Promise<void> {
  await page.goto('/e2e/harness/voxel-iso.html')
  await page.waitForFunction(() => 'voxelIso' in window)
  await page.evaluate(({ nanFromX, capacity }) => window.voxelIso.init(nanFromX, capacity), {
    nanFromX,
    capacity,
  })
}

/** The triangles of `vertices` (x, y, z, level per vertex). */
function triangles(vertices: number[]): { p: Vec3[]; level: number }[] {
  const out: { p: Vec3[]; level: number }[] = []
  for (let i = 0; i + 12 <= vertices.length; i += 12) {
    const v = (k: number): Vec3 => [
      vertices[i + 4 * k] ?? NaN,
      vertices[i + 4 * k + 1] ?? NaN,
      vertices[i + 4 * k + 2] ?? NaN,
    ]
    out.push({ p: [v(0), v(1), v(2)], level: vertices[i + 3] ?? -1 })
  }
  return out
}

function area([a, b, c]: Vec3[]): number {
  const u = [0, 1, 2].map((k) => (b?.[k] ?? 0) - (a?.[k] ?? 0))
  const v = [0, 1, 2].map((k) => (c?.[k] ?? 0) - (a?.[k] ?? 0))
  const n = [
    (u[1] ?? 0) * (v[2] ?? 0) - (u[2] ?? 0) * (v[1] ?? 0),
    (u[2] ?? 0) * (v[0] ?? 0) - (u[0] ?? 0) * (v[2] ?? 0),
    (u[0] ?? 0) * (v[1] ?? 0) - (u[1] ?? 0) * (v[0] ?? 0),
  ]
  return 0.5 * Math.hypot(n[0] ?? 0, n[1] ?? 0, n[2] ?? 0)
}

test('the_iso_surface_of_a_linear_field_is_its_plane', async ({ page }) => {
  await open(page)
  // the levels 40 and 60: the planes x = 78 - y/2 - z/4 (from x = 44 to 78 um, across the border
  // of the bricks at x = 64 um) and x = 118 - y/2 - z/4, both wholly inside the box of the voxel
  // centres
  const levels = [40, 60]
  const { vertices } = await page.evaluate((levels) => window.voxelIso.build(levels), levels)
  const all = triangles(vertices)
  expect(all.length).toBeGreaterThan(100)
  const areas = new Map<number, number>()
  for (const t of all) {
    const level = levels[t.level]
    expect(level, `level index ${String(t.level)}`).toBeDefined()
    for (const p of t.p) {
      expect(Math.abs(linear(p) - (level ?? 0)), `vertex ${p.join(', ')}`).toBeLessThan(1e-4 * 60)
    }
    areas.set(t.level, (areas.get(t.level) ?? 0) + area(t.p))
  }
  // the plane over y in [0.5, 63.5] and z in [0.5, 7.5]: 63 x 7 um^2 by sqrt(1 + 1/4 + 1/16)
  const expected = 63 * 7 * Math.sqrt(1 + 0.25 + 0.0625)
  for (const k of [0, 1]) {
    expect(Math.abs((areas.get(k) ?? 0) - expected) / expected, `level ${String(k)}`).toBeLessThan(
      1e-3,
    )
  }
})

test('no_surface_crosses_a_voxel_without_tissue', async ({ page }) => {
  // no tissue from x = 60 um on: the plane of 40 (x from 44 to 78 um) stops at the last cell
  // whose corners all hold tissue, x <= 59.5 um
  await open(page, 60)
  const { vertices } = await page.evaluate(() => window.voxelIso.build([40]))
  const all = triangles(vertices)
  expect(all.length).toBeGreaterThan(50)
  for (const t of all) for (const p of t.p) expect(p[0]).toBeLessThanOrEqual(59.5 + 1e-4)
})

test('a_full_buffer_keeps_whole_triangles_of_the_new_build_and_says_so', async ({ page }) => {
  // a buffer of 300 vertices: the plane of 40 fills it; the plane of 60 built next fills it again,
  // every vertex on the new plane (none left of the first build), and the build says it was cut
  await open(page, undefined, 300)
  await page.evaluate(() => window.voxelIso.build([40]))
  const { vertices, truncated } = await page.evaluate(() => window.voxelIso.build([60]))
  expect(truncated).toBe(true)
  expect(vertices.length).toBe(300 * 4)
  for (const t of triangles(vertices)) {
    for (const p of t.p) expect(Math.abs(linear(p) - 60)).toBeLessThan(1e-2)
  }
})
