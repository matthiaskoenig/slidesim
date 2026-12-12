// The voxel viewer's slices (voxel/gpu/slice-pass.ts) in Chromium with WebGPU (SwiftShader, as
// CI): a plane through the atlas drawn in value mode (r and g: the value and the level drawn) and in
// colour mode, on a grid of 128 x 64 x 8 voxels of 1 um whose bricks the harness fills
// (harness/voxel-slice.ts), as the FEM viewer's picture (y downwards across z, z upwards across x
// and y; the harness's row 0 is the picture's bottom): at level 0 every pixel centre on a voxel
// centre reads the stored value exactly, a coarse slice its coarse values, NaN the background, a
// log range decades evenly; and a flat store (a 2D lobule's) in the viewer's page: it opens in a
// slice which draws its values, its volume and iso views say they need more than one layer.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import { fixtureVoxel, flatFixture, flatValue } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'

type Vec3 = [number, number, number]
const linear = (p: Vec3): number => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    // a store without vessels (a lobule's): the browser logs the 404 of their group, which the
    // viewer reads as none
    const absent = message.location().url.includes('/vessels/') && /\b404\b/.test(message.text())
    if (message.type() === 'error' && !absent) errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

async function open(page: Page, field: 'linear' | 'decades' = 'linear'): Promise<void> {
  await page.goto('/e2e/harness/voxel-slice.html')
  await page.waitForFunction(() => 'slice' in window)
  await page.evaluate((f) => window.slice.init(f), field)
}

test('a_level_0_slice_equals_the_stored_values', async ({ page }) => {
  await open(page)
  await page.evaluate(() => window.slice.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.slice.upload(0, [1, 0, 0]))
  // the plane z = 3.5 um (voxel centres of z index 3), 128 x 64 px over the grid's 128 x 64 um,
  // y downwards: the bottom row is y = 63
  const { values, levels } = await page.evaluate(() =>
    window.slice.values({ axis: 2, positionUm: 3.5, width: 128, height: 64, finest: 0 }),
  )
  for (let y = 0; y < 64; y++)
    for (let x = 0; x < 128; x++) {
      const i = (63 - y) * 128 + x
      expect(levels[i]).toBe(0)
      expect(values[i]).toBe(Math.fround(linear([x + 0.5, y + 0.5, 3.5])))
    }
})

test('a_coarse_slice_equals_the_stored_coarse_values', async ({ page }) => {
  await open(page)
  await page.evaluate(() => window.slice.upload(1, [0, 0, 0]))
  // level 1's voxel centres: x, y = 1, 3, 5, ... um; the plane z = 3 um; 64 x 32 px
  const { values, levels } = await page.evaluate(() =>
    window.slice.values({ axis: 2, positionUm: 3, width: 64, height: 32, finest: 0 }),
  )
  for (let y = 0; y < 32; y++)
    for (let x = 0; x < 64; x++) {
      const i = (31 - y) * 64 + x
      expect(levels[i]).toBe(1)
      expect(values[i]).toBe(Math.fround(linear([2 * x + 1, 2 * y + 1, 3])))
    }
})

test('a_slice_along_x_reads_its_plane', async ({ page }) => {
  await open(page)
  await page.evaluate(() => window.slice.upload(0, [1, 0, 0]))
  // the plane x = 100.5 um: its in-plane axes y (width, 64 px) and z (height, 8 px, upwards)
  const { values, levels } = await page.evaluate(() =>
    window.slice.values({ axis: 0, positionUm: 100.5, width: 64, height: 8, finest: 0 }),
  )
  for (let z = 0; z < 8; z++)
    for (let y = 0; y < 64; y++) {
      const i = z * 64 + y
      expect(levels[i]).toBe(0)
      expect(values[i]).toBe(Math.fround(linear([100.5, y + 0.5, z + 0.5])))
    }
})

test('nan_draws_as_the_background', async ({ page }) => {
  await open(page)
  await page.evaluate(() => window.slice.upload(0, [0, 0, 0], true))
  await page.evaluate(() => window.slice.upload(0, [1, 0, 0]))
  const rgba = await page.evaluate(() =>
    window.slice.colours({
      axis: 2,
      positionUm: 3.5,
      width: 128,
      height: 64,
      range: [0, 200],
      log: false,
      colormap: 'grey',
    }),
  )
  // left half absent: the background (transparent); right half the field, opaque
  expect(rgba.slice(0, 4)).toEqual([0, 0, 0, 0])
  const right = (10 * 128 + 100) * 4
  expect(rgba[right + 3]).toBe(255)
})

test('a_log_range_maps_decades_evenly', async ({ page }) => {
  await open(page, 'decades')
  await page.evaluate(() => window.slice.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.slice.upload(0, [1, 0, 0]))
  // the field is 1 for x < 32 um, 10 below 64, 100 below 96, 1000 beyond; log range [1, 100]
  const rgba = await page.evaluate(() =>
    window.slice.colours({
      axis: 2,
      positionUm: 3.5,
      width: 128,
      height: 64,
      range: [1, 100],
      log: true,
      colormap: 'grey',
    }),
  )
  const grey = (x: number) => rgba[(10 * 128 + x) * 4] ?? -1
  expect(grey(16)).toBe(0)
  expect(Math.abs(grey(48) - 128)).toBeLessThanOrEqual(1)
  expect(grey(80)).toBe(255)
  // past the range: clamped to its end
  expect(grey(112)).toBe(255)
})

test('pressure_lines_on_a_slice_lie_on_the_level_set', async ({ page }) => {
  await open(page)
  await page.evaluate(() => window.slice.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.slice.upload(0, [1, 0, 0]))
  // the lines of the levels 10, 30 and 50 of the linear field on the plane z = 3.5 um, drawn alone
  // over a transparent picture, 256 x 128 px (2 px per um): each pixel a line covers lies within
  // a line's width of a level, every level has its line, and pixels far from every level are
  // clear
  const levels = [10, 30, 50]
  const alpha = await page.evaluate(
    (levels) => window.slice.lines({ axis: 2, positionUm: 3.5, width: 256, height: 128, levels }),
    levels,
  )
  const hits = new Map<number, number>(levels.map((l) => [l, 0]))
  for (let y = 0; y < 128; y++)
    for (let x = 0; x < 256; x++) {
      // y downwards: the bottom row is the plane's highest y
      const a = alpha[(127 - y) * 256 + x] ?? 0
      const v = linear([(x + 0.5) / 2, (y + 0.5) / 2, 3.5])
      // the field changes by about 0.28 per pixel (its gradient 0.5, 0.25 at 2 px per um)
      const nearest = levels.reduce((m, l) => (Math.abs(v - l) < Math.abs(v - m) ? l : m))
      const px = Math.abs(v - nearest) / 0.28
      if (a > 0) {
        expect(px, `pixel ${String(x)}, ${String(y)}: ${String(v)}`).toBeLessThan(2.5)
        if (a > 128) hits.set(nearest, (hits.get(nearest) ?? 0) + 1)
      }
      if (px > 3) expect(a, `pixel ${String(x)}, ${String(y)}`).toBe(0)
    }
  for (const [level, n] of hits) expect(n, `level ${String(level)}`).toBeGreaterThan(50)
})

// A flat store, as the voxel engine writes for a 2D lobule (scripts/fixture-voxel.ts, flatFixture:
// 100 x 80 x 1 voxels of 10 um), opened in the viewer's page over HTTP.
test.describe('a flat store', () => {
  let dir: string
  let server: Served
  test.beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-flat-'))
    await fixtureVoxel(join(dir, 'flat.zarr'), flatFixture())
    server = await serve(dir)
  })
  test.afterAll(async () => {
    await server.close()
    await rm(dir, { recursive: true, force: true })
  })

  test('a_flat_store_opens_in_the_slice_view', async ({ page }) => {
    await page.goto(
      `/voxel.html?${new URLSearchParams({ store: `${server.url}flat.zarr` }).toString()}`,
    )
    await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
    await page.waitForFunction(
      () => {
        const s = window.voxelViewer?.stats()
        return s?.loading === 0 && s.resident > 0 && s.frames > 0
      },
      null,
      { timeout: 30_000 },
    )
    // a slice across z, its one plane through the voxels' centres; no note of what it cannot draw
    const state = await page.evaluate(() => window.voxelViewer?.state())
    expect(state?.panels.map((p) => [p.image, p.view, p.axis])).toEqual([['S', 'slice', 2]])
    expect(state?.slice[2]).toBe(5)
    const viewer = page.locator('voxstrata-voxel-viewer')
    await expect(viewer.locator('input[aria-label="plane position"]')).toBeDisabled()
    await expect(viewer.locator('.panel-note')).not.toContainText('layer')
    // the slice's values at voxel centres are the stored ones, at level 0
    const time = state?.time ?? 0
    for (const [x, y] of [
      [50, 40],
      [30, 25],
      [70, 60],
    ] as const) {
      const got = await page.evaluate((p) => window.voxelViewer?.probeAt(0, p), [
        10 * x + 5,
        10 * y + 5,
        5,
      ] as [number, number, number])
      // within the rounding of the probe's position (the value grows by 0.5 per voxel along x)
      expect(got?.level).toBe(0)
      expect(got?.value).toBeCloseTo(flatValue(0, time, x, y), 4)
    }
    // drawn: a grey slice over the values' range, each pixel at a voxel's centre its value's grey
    const [lo, hi] = [20, 80]
    await page.evaluate(
      (r) => {
        window.voxelViewer?.setPanel(0, { colormap: 'grey', range: { range: r, log: false } })
      },
      [lo, hi] as [number, number],
    )
    await page.waitForFunction(() => window.voxelViewer?.drawnLog(0) === false)
    await page.waitForTimeout(300)
    const png = PNG.sync.read(await viewer.locator('canvas').first().screenshot())
    for (const [x, y] of [
      [50, 40],
      [40, 30],
      [65, 50],
    ] as const) {
      const at = await page.evaluate((p) => window.voxelViewer?.screenOf(0, p), [
        10 * x + 5,
        10 * y + 5,
        5,
      ] as [number, number, number])
      if (!at) throw new Error('the voxel is not on the canvas')
      const i = (Math.floor(at[1]) * png.width + Math.floor(at[0])) * 4
      const grey = (255 * (flatValue(0, time, x, y) - lo)) / (hi - lo)
      expect(Math.abs((png.data[i] ?? 0) - grey), `voxel ${String(x)}, ${String(y)}`).toBeLessThan(
        2,
      )
      expect(png.data[i + 3]).toBe(255)
    }
    // the volume and the iso-surfaces say why they draw nothing
    for (const [view, says] of [
      ['volume', 'the volume view needs more than one layer'],
      ['iso', 'iso-surfaces need more than one layer'],
    ] as const) {
      await page.evaluate((v) => window.voxelViewer?.setPanel(0, { view: v }), view)
      await expect(viewer.locator('.panel-note')).toHaveText(
        `${says}, and this store is one voxel thick along z: the slice view shows it`,
      )
    }
    // a slice across x or y, one line of voxels: not drawn, said
    await page.evaluate(() => window.voxelViewer?.setPanel(0, { view: 'slice', axis: 0 }))
    await expect(viewer.locator('.panel-note')).toHaveText(
      'this store is one voxel thick along z: the slice across z shows it, not one across x',
    )
  })
})
