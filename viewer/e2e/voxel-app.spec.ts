// The voxel viewer's page (voxel.html, voxel/ui/VoxelApp.vue) in Chromium with WebGPU
// (SwiftShader, as CI) on result/3 stores of scripts/fixture-voxel.ts served over HTTP: a store
// opens in a volume panel and its bricks arrive; panels share the time; panels on two grids say
// they cannot share their slices; the probe reads a stored value and its level; the vessels are
// drawn; the totals plot shows a time course; playback advances the time; the About panel shows
// the record of the run and a panel's information button its image's description. The page's
// test hook `window.voxelViewer` reads its state.
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  exampleProvenance,
  fixtureVoxel,
  GED_INFO,
  MRI_INFO,
  type FieldFixture,
  type VoxelFixture,
} from '../scripts/fixture-voxel'
import type { Provenance } from '../voxel/store/meta'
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

/** The inputs the recorded store holds: its cell model's copy is missing, as a damaged store's. */
const STORED_INPUTS = {
  'inputs/voxel.study.json': '{"version": "study/1", "scene": "voxel.scene.json"}\n',
  'inputs/voxel.scene.json': '{"version": "scene/1"}\n',
  'inputs/study.resolved.json': '{"version": "study/1", "time": {"end": 600}}\n',
}

let dir: string
let server: Served

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-voxel-app-'))
  await fixtureVoxel(join(dir, 'a.zarr'), fixture([80, 70, 30]))
  await fixtureVoxel(join(dir, 'b.zarr'), fixture([40, 40, 20]))
  // a store with the tissue's velocity: 3, 1 and 0.5 um/s everywhere
  const base = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'flow.zarr'), {
    ...base,
    // a field written at the first time only
    fields: [
      ...base.fields,
      { name: 'early', levels: 2, value, written: (_level, t) => t === 0, units: 'mM' },
    ],
    ...(base.vessels
      ? {
          vessels: {
            ...base.vessels,
            values: { ...base.vessels.values, early: (t: number, i: number) => t + i },
          },
        }
      : {}),
    properties: [
      ...(base.properties ?? []),
      { name: 'velocity_x', levels: 2, value: () => 3, units: 'um/s' },
      { name: 'velocity_y', levels: 2, value: () => 1, units: 'um/s' },
      { name: 'velocity_z', levels: 2, value: () => 0.5, units: 'um/s' },
    ],
  })
  await fixtureVoxel(join(dir, 'long.zarr'), {
    ...fixture([80, 70, 30]),
    times: Array.from({ length: 12 }, (_, t) => 10 * t),
  })
  // a store with the record of its run, its images described, its inputs stored; as the engine
  // writes them, its arrays have no units of their own (the descriptions have them)
  const recorded = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'recorded.zarr'), {
    ...recorded,
    fields: recorded.fields.map((f) => {
      const described: FieldFixture = { ...f, info: f.name === 'ged' ? GED_INFO : MRI_INFO }
      delete described.units
      return described
    }),
    provenance: exampleProvenance(recorded.grid),
    inputs: STORED_INPUTS,
  })
  // a record with damaged sections: the composition lacks its pieces, the engine's cuda is text
  const damaged = exampleProvenance(recorded.grid) as unknown as Record<
    string,
    Record<string, unknown>
  >
  delete damaged.composition?.pieces
  if (damaged.engine) damaged.engine.cuda = 'yes'
  await fixtureVoxel(join(dir, 'damaged.zarr'), {
    ...recorded,
    provenance: damaged as unknown as Provenance,
  })
  // a store whose first chunk does not decode (a damaged file)
  await fixtureVoxel(join(dir, 'broken.zarr'), fixture([80, 70, 30]))
  await writeFile(join(dir, 'broken.zarr', 'fields', 'ged', '1', 'c', '0', '0', '0', '0'), 'nope')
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
  // every panel draws the new time, the property's too (its bricks are those of time 0)
  await page.waitForFunction(() => window.voxelViewer?.shownAt(2) === true, null, {
    timeout: 30_000,
  })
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
    zooms: { '2': { centre: [400, 350], umPerPixel: 1 } },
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

test('stepping_through_many_times_keeps_the_tables_bounded', async ({ page }) => {
  await open(page, ['long.zarr'])
  await settled(page)
  for (let t = 1; t < 12; t++) {
    await page.evaluate((t) => window.voxelViewer?.setTime(t), t)
    await page.waitForFunction((t) => window.voxelViewer?.shownAt(t) === true, t, {
      timeout: 30_000,
    })
  }
  // the tables of the times no longer shown are dropped after about 2 s of frames
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.tables ?? 99) <= 3, null, {
    timeout: 30_000,
  })
})

test('a_failed_brick_is_shown_to_the_user', async ({ page }) => {
  await open(page, ['broken.zarr'])
  await expect(page.locator('slidesim-voxel-viewer').locator('.trouble')).toContainText(
    'failed to load',
    { timeout: 30_000 },
  )
})

test('a_store_that_fails_does_not_shift_the_others', async ({ page }) => {
  await open(page, ['missing.zarr', 'a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 1, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' }],
  })
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels.map((p) => [p.store, p.image])).toEqual([[0, 'mri']])
  await expect(page.locator('slidesim-voxel-viewer').locator('.error[role="alert"]')).toContainText(
    'missing.zarr',
  )
  // the browser logs the 404s of the missing store itself
  errors = errors.filter((e) => !/404|Failed to load resource/.test(e))
})

test('the_view_restores_from_the_url_alone', async ({ page }) => {
  const v = {
    stores: [`${server.url}a.zarr`],
    time: 1,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'pressure', view: 'slice', axis: 0, colormap: 'magma' }],
  }
  await page.goto(`/voxel.html?budget=64&v=${encodeURIComponent(JSON.stringify(v))}`)
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.stores).toEqual([`${server.url}a.zarr`])
  expect(state?.panels.map((p) => p.image)).toEqual(['pressure'])
  expect(state?.time).toBe(1)
})

test('an_iso_panel_builds_its_surfaces_at_the_finest_whole_level', async ({ page }) => {
  // the field ged at levels 300 and 500 (1 + x + 3 y + 7 z at level 0 and time 0 spans 1 to 490
  // over 80 x 70 x 30 voxels, so only the plane of 300 exists): the grid's two bricks along x at
  // level 0 are few enough, so the surface is built there and the canvas shows it; new levels
  // build it again
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis', iso: [300, 500] },
    ],
  })
  await page.waitForFunction(() => window.voxelViewer?.stats()?.iso?.level === 0, null, {
    timeout: 30_000,
  })
  const vertices = await page.evaluate(() => window.voxelViewer?.isoVertices(0))
  expect(vertices).toBeGreaterThan(300)
  // the canvas shows the surface: pixels far from the page's background
  const png = PNG.sync.read(
    await page.locator('slidesim-voxel-viewer').locator('canvas').screenshot(),
  )
  let shown = 0
  for (let i = 0; i < png.data.length; i += 4) {
    const [r, g, b] = [png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0]
    if (r < 120 && g > 40 && b > 40) shown++
  }
  const lit = shown / (png.width * png.height)
  expect(lit).toBeGreaterThan(0.02)
  // the panel's field of values: typed in, the surfaces built again
  const values = page.locator('slidesim-voxel-viewer').locator('input[aria-label="iso values"]')
  await expect(values).toHaveValue('300, 500')
  await values.fill('200')
  await values.press('Enter')
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.iso).toEqual([200])
  await page.waitForFunction(
    () => (window.voxelViewer?.stats()?.iso?.key ?? '').includes('[200]'),
    null,
    { timeout: 30_000 },
  )
})

test('pressure_lines_are_drawn_on_a_slice', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'grey', lines: 'pressure' },
    ],
  })
  await settled(page)
  // the menu shows the lines, and the pressure's bricks are resident
  await expect(
    page.locator('slidesim-voxel-viewer').locator('select[aria-label="lines"]'),
  ).toHaveValue('pressure')
  await page.waitForFunction(() =>
    (window.voxelViewer?.residentImages() ?? []).includes('pressure'),
  )
})

test('flow_lines_and_arrows_are_drawn_from_the_store_s_velocity', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        flow: { lines: true, arrows: true },
      },
    ],
  })
  // 16 x 16 seeds on the plane, lines traced through the velocity's bricks once they arrived
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  const viewer = page.locator('slidesim-voxel-viewer')
  await expect(viewer.locator('input[aria-label="flow lines"]')).toBeChecked()
  await expect(viewer.locator('input[aria-label="arrows"]')).toBeChecked()
  await expect(viewer.locator('.panel-note')).not.toContainText('no velocity')
})

test('a_store_without_velocities_turns_flow_off_with_a_note', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        flow: { lines: true, arrows: true },
      },
    ],
  })
  await settled(page)
  const viewer = page.locator('slidesim-voxel-viewer')
  await expect(viewer.locator('input[aria-label="flow lines"]')).toBeDisabled()
  await expect(viewer.locator('input[aria-label="flow lines"]')).not.toBeChecked()
  await expect(viewer.locator('.panel-note')).toContainText('no velocity in this store')
  expect(await page.evaluate(() => window.voxelViewer?.stats()?.flow)).toBeUndefined()
})

test('the_cutaway_cuts_the_volume_before_the_slice_plane', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' }],
  })
  await settled(page)
  const viewer = page.locator('slidesim-voxel-viewer')
  await viewer.locator('input[aria-label="cut"]').check()
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.cut).toBe(true)
  expect(await page.evaluate(() => window.voxelViewer?.clipOf(0))).toEqual({
    min: [0, 0, 150],
    max: [800, 700, 300],
  })
})

test('pressure_lines_and_flow_on_one_slice_draw_both', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        lines: 'pressure',
        flow: { lines: true },
      },
    ],
  })
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  await page.waitForFunction(() =>
    (window.voxelViewer?.residentImages() ?? []).includes('pressure'),
  )
})

test('an_iso_view_left_frees_its_buffers', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis', iso: [300] }],
  })
  await page.waitForFunction(() => window.voxelViewer?.stats()?.iso?.level === 0, null, {
    timeout: 30_000,
  })
  expect(await page.evaluate(() => window.voxelViewer?.stats()?.panelBytes)).toBeGreaterThan(0)
  await page.evaluate(() => window.voxelViewer?.setPanel(0, { view: 'volume' }))
  await page.waitForFunction(() => window.voxelViewer?.stats()?.panelBytes === 0, null, {
    timeout: 10_000,
  })
})

test('an_iso_view_of_a_time_not_written_shows_no_old_surfaces', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'early', view: 'iso', axis: 2, colormap: 'viridis', iso: [300] }],
  })
  await page.waitForFunction(() => window.voxelViewer?.isoShown(0) === true, null, {
    timeout: 30_000,
  })
  await page.evaluate(() => window.voxelViewer?.setTime(1))
  await page.waitForFunction(() => window.voxelViewer?.isoShown(0) === false, null, {
    timeout: 10_000,
  })
  await expect(page.locator('slidesim-voxel-viewer').locator('.panel-note')).toContainText(
    'not written at this time',
  )
  // and it stays so
  await page.waitForTimeout(500)
  expect(await page.evaluate(() => window.voxelViewer?.isoShown(0))).toBe(false)
})

test('a_volume_panel_moves_its_cut_plane_along_its_axis', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis', cut: true }],
  })
  await settled(page)
  const viewer = page.locator('slidesim-voxel-viewer')
  await viewer.locator('select[aria-label="axis"]').selectOption('0')
  const plane = viewer.locator('input[aria-label="plane position"]')
  await plane.fill('600')
  await plane.dispatchEvent('input')
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels[0]?.axis).toBe(0)
  expect(state?.slice[0]).toBe(600)
  expect(await page.evaluate(() => window.voxelViewer?.clipOf(0))).toEqual({
    min: [600, 0, 0],
    max: [800, 700, 300],
  })
})

test('the_about_panel_shows_the_run_s_record', async ({ page }) => {
  await open(page, ['recorded.zarr'])
  const viewer = page.locator('slidesim-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about).toBeVisible()
  const sections = about.locator('section h3')
  await expect(sections).toHaveText([
    'Simulation',
    'Voxels',
    'Composition',
    'Run',
    'Runtimes',
    'Engine',
    'Infrastructure',
    'Settings',
  ])
  const fact = (section: string, label: string) =>
    about.locator(`[data-section="${section}"] dt:text-is("${label}") + dd`)
  // the numbers with their units
  await expect(fact('Voxels', 'Voxels')).toHaveText('168\u202f000 (80 \u00d7 70 \u00d7 30)')
  await expect(fact('Voxels', 'Voxel edge')).toHaveText('10\u00a0µm')
  await expect(fact('Composition', 'Tissue volume')).toHaveText('188\u00a0mL')
  await expect(fact('Composition', 'Blood volume')).toHaveText(
    '28.2\u00a0mL (15.0\u00a0% of the tissue)',
  )
  await expect(about.locator('[data-tree="B"] td').last()).toHaveText('12.9\u00a0µL')
  await expect(fact('Run', 'Wall time')).toHaveText('34.7\u00a0s')
  await expect(fact('Run', 'Precision')).toHaveText('double (asked for single)')
  await expect(about.locator('[data-phase="transport"] td').last()).toHaveText('27.9\u00a0s')
  await expect(fact('Runtimes', 'Host memory')).toHaveText('157\u00a0MiB at its peak')
  await expect(fact('Engine', 'Commit')).toHaveText('ede008a9dea0')
  await expect(fact('Infrastructure', 'CPU')).toHaveText(
    '12th Gen Intel(R) Core(TM) i7-12700, 20 logical CPUs',
  )
  await expect(fact('Infrastructure', 'Memory')).toHaveText('62.5\u00a0GiB')
  // the vessel set is not stored; the study is, and its link downloads its bytes
  await expect(about.locator('[data-input="Vessel set"]')).toContainText('not stored')
  const study = about.locator('[data-input="Study"]')
  await expect(study).toContainText('voxel.study.json')
  await expect(study).toContainText('1.89\u00a0KiB')
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    study.getByRole('link', { name: 'Download' }).click(),
  ])
  expect(download.suggestedFilename()).toBe('voxel.study.json')
  expect(await readFile(await download.path(), 'utf8')).toBe(
    STORED_INPUTS['inputs/voxel.study.json'],
  )
  // the settings: the study as the run loaded it
  const [resolved] = await Promise.all([
    page.waitForEvent('download'),
    about.getByRole('link', { name: 'Download study.resolved.json' }).click(),
  ])
  expect(resolved.suggestedFilename()).toBe('study.resolved.json')
  expect(await readFile(await resolved.path(), 'utf8')).toBe(
    STORED_INPUTS['inputs/study.resolved.json'],
  )
  // an input whose copy is missing says so beside its own link, nowhere else
  const model = about.locator('[data-input="Cell model"]')
  await model.getByRole('link', { name: 'Download' }).click()
  await expect(model.getByRole('alert')).toHaveText('inputs/gdeobdtpa_liver_bile.xml is missing')
  await expect(about.getByRole('alert')).toHaveCount(1)
  // the browser reports the 404 of the missing copy
  errors = errors.filter((e) => !e.includes('404'))
  await page.keyboard.press('Escape')
  await expect(about).toBeHidden()
})

test('the_mri_info_names_its_inputs_and_r1_with_sources', async ({ page }) => {
  await open(page, ['recorded.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' },
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
    ],
  })
  const viewer = page.locator('slidesim-voxel-viewer')
  // the legend's units are the description's (the arrays have none): ged's mM, none for the MRI
  // signal (its range alone)
  await expect(viewer.locator('.legend').nth(1)).toHaveText(/ mM$/)
  await expect(viewer.locator('.legend').nth(0)).toHaveText(/^[\d.e-]+ to [\d.e-]+$/)
  await viewer.getByRole('button', { name: 'about mri' }).click()
  const info = viewer.getByRole('dialog', { name: 'about mri' })
  await expect(info).toBeVisible()
  await expect(info.locator('.long-name')).toHaveText(MRI_INFO.long_name)
  await expect(info.locator('.description')).toHaveText(MRI_INFO.description)
  await expect(info.locator('.level')).toHaveText('Made at level 1 of the pyramid.')
  await expect(info.locator('[data-input]')).toHaveText([
    'ged in blood: agent concentration',
    'cells.ged in cells: agent concentration',
    'ged_bile in bile: agent concentration',
  ])
  const r1 = info.locator('[data-parameter="r1 of ged in blood"]')
  await expect(r1.locator('td')).toHaveText(['6.4', '1/(mM s)', '[4]'])
  // the sources, each once: Ziemian 2021 the fourth, its DOI a link
  const sources = info.locator('[data-source]')
  await expect(sources).toHaveCount(5)
  await expect(sources.nth(3)).toContainText('Ziemian S, Green C, Sourbron S')
  await expect(sources.nth(3).getByRole('link')).toHaveAttribute(
    'href',
    'https://doi.org/10.1002/nbm.4401',
  )
  await expect(info.locator('[data-parameter="r2* of ged in blood"] td').last()).toHaveText('model')
  await page.keyboard.press('Escape')
  await expect(info).toBeHidden()
})

test('an_old_store_says_not_recorded', async ({ page }) => {
  await open(page, ['a.zarr'])
  const viewer = page.locator('slidesim-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about).toContainText('Not recorded')
  await expect(about.locator('section')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await viewer.getByRole('button', { name: 'about ged' }).click()
  await expect(viewer.getByRole('dialog', { name: 'about ged' })).toContainText('Not recorded')
  // the legend keeps the units of the store's arrays
  await expect(viewer.locator('.legend')).toContainText('mM')
})

test('a_damaged_section_of_the_record_says_not_recorded_and_the_others_show', async ({ page }) => {
  await open(page, ['damaged.zarr'])
  const viewer = page.locator('slidesim-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about.locator('[data-section="Composition"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Engine"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Voxels"] dd').first()).toHaveText(
    '168\u202f000 (80 \u00d7 70 \u00d7 30)',
  )
  await expect(about.locator('[data-section="Run"] dt')).not.toHaveCount(0)
  await expect(about.locator('.section-missing')).toHaveCount(2)
})

test('the_info_opens_and_closes_from_the_keyboard', async ({ page }) => {
  await open(page, ['recorded.zarr'])
  const viewer = page.locator('slidesim-voxel-viewer')
  const button = viewer.getByRole('button', { name: 'about ged' })
  const info = viewer.getByRole('dialog', { name: 'about ged' })
  for (const key of ['Enter', ' ']) {
    await button.focus()
    await page.keyboard.press(key)
    await expect(info).toBeVisible()
    await expect(button).toHaveAttribute('aria-expanded', 'true')
    // the popover takes the focus, so that it scrolls by the keyboard
    await expect(info).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(info).toBeHidden()
    await expect(button).toBeFocused()
    await expect(button).toHaveAttribute('aria-expanded', 'false')
  }
})
