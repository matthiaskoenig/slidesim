// The voxel viewer's page (voxel.html, voxel/ui/VoxelApp.vue) in Chromium with WebGPU
// (SwiftShader, as CI) on result/3 stores of scripts/fixture-voxel.ts served over HTTP: a store
// opens in a volume panel and its bricks arrive; panels share the time; panels on two grids say
// they cannot share their slices; the probe reads a stored value and its level; the vessels are
// drawn; the totals plot shows a time course; playback advances the time. The page's test hook
// `window.voxelViewer` reads its state.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { fixtureVoxel, type VoxelFixture } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'

const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

function fixture(dims: [number, number, number]): VoxelFixture {
  return {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims },
    times: [0, 60, 120],
    fields: [
      { name: 'ged', levels: 2, value, units: 'mM' },
      { name: 'mri', levels: 2, value: (_level, _t, x) => 0.2 + 0.001 * x },
    ],
    properties: [{ name: 'pressure', levels: 2, value: (_level, x) => 400 + x, units: 'Pa' }],
    vessels: {
      start: [0, 0, 0, 100, 100, 50],
      end: [100, 100, 50, 300, 200, 100],
      radius: [20, 10],
      tree: [0, 3],
      trees: ['A', 'P', 'V', 'B'],
      values: { ged: (t, i) => t + i, mri: () => 0.2 },
    },
    totals: {
      time: [0, 30, 60, 90, 120],
      series: { 'ged_bile.outflow.B_root': [0, 1, 2, 3, 4], 'ged.residual': [0, 0, 0, 0, 0] },
    },
  }
}

let dir: string
let server: Served

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-voxel-app-'))
  await fixtureVoxel(join(dir, 'a.zarr'), fixture([80, 70, 30]))
  await fixtureVoxel(join(dir, 'b.zarr'), fixture([40, 40, 20]))
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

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

async function open(page: Page, stores: string[], v?: object): Promise<void> {
  const params = new URLSearchParams({
    store: stores.map((s) => `${server.url}${s}`).join(','),
    budget: '64',
  })
  if (v) params.set('v', JSON.stringify(v))
  await page.goto(`/voxel.html?${params.toString()}`)
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
}

/** Waits until the viewer has loaded what it wants (nothing in flight, something resident). */
async function settled(page: Page): Promise<void> {
  await page.waitForFunction(
    () => {
      const s = window.voxelViewer?.stats()
      return s?.loading === 0 && s.resident > 0 && s.frames > 0
    },
    null,
    { timeout: 30_000 },
  )
}

test('the_viewer_shows_a_store_in_a_volume_panel', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels.map((p) => [p.image, p.view])).toEqual([['ged', 'volume']])
  await expect(page.locator('slidesim-voxel-viewer').locator('canvas')).toHaveCount(1)
})

test('panels_share_the_time', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' },
      { store: 0, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' },
      { store: 0, image: 'pressure', view: 'slice', axis: 0, colormap: 'magma' },
      { store: 0, image: 'ged', view: 'slice', axis: 1, colormap: 'viridis' },
    ],
  })
  await settled(page)
  const viewer = page.locator('slidesim-voxel-viewer')
  await expect(viewer.locator('canvas')).toHaveCount(4)
  await viewer.locator('input[name="time"]').fill('2')
  await page.waitForFunction(() => window.voxelViewer?.state().time === 2)
  await expect(viewer.locator('.time-label')).toHaveText('120 s')
})

test('panels_of_two_grids_are_not_synchronized', async ({ page }) => {
  await open(page, ['a.zarr', 'b.zarr'], {
    stores: [],
    time: 0,
    slice: [200, 200, 100],
    panels: [
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
      { store: 1, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
    ],
  })
  await settled(page)
  await expect(page.locator('slidesim-voxel-viewer').locator('.panel-note').nth(1)).toContainText(
    'another grid',
  )
})

test('the_probe_reads_the_stored_value_and_its_level', async ({ page }) => {
  // the plane z = 155 um (voxel centres of z index 15), the whole x-y extent of 800 x 700 um
  await open(page, ['a.zarr'], {
    stores: [],
    time: 1,
    slice: [0, 0, 155],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
    zoom: { centre: [400, 350], umPerPixel: 1 },
  })
  await settled(page)
  // the voxel (12, 34, 15) at its centre: (125, 345, 155) um
  const got = await page.evaluate(() => window.voxelViewer?.probeAt(0, [125, 345, 155]))
  expect(got?.level).toBe(0)
  expect(got?.value).toBe(value(0, 1, 12, 34, 15))
})

test('the_vessels_are_drawn_coloured_by_the_lumen_concentration', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  const s = await page.evaluate(() => window.voxelViewer?.stats())
  expect(s?.vessels).toBe(2)
})

test('the_totals_plot_shows_a_time_course', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  const plot = page.locator('slidesim-voxel-viewer').locator('.totals')
  await expect(plot.locator('select option')).toHaveCount(2)
  await expect(plot.locator('path.course')).toHaveCount(1)
})

test('playback_advances_the_time', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  await page.locator('slidesim-voxel-viewer').locator('button[name="play"]').click()
  await page.waitForFunction(() => (window.voxelViewer?.state().time ?? 0) >= 1, null, {
    timeout: 20_000,
  })
})
