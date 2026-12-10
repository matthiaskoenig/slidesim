// The one viewer's shell (index.html, ResultViewer.vue) on result/3 stores of the voxel engine
// (scripts/fixture-voxel.ts) served over HTTP, in Chromium with WebGPU (SwiftShader, as CI): a
// voxel store opens as a 3D FEM result does, on its slice at mid-height, its images the chips of
// the FEM viewer's variables; its panels draw through the one voxel engine of the page in the 2D
// slice and in the 3D volume and iso modes, share the time and the camera, and restore from the
// URL alone; a z slice is the FEM picture (y downwards); a brick that fails is said.
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Locator, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import { fixtureVoxel, type VoxelFixture } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap, tableStep } from '../src/gpu/colormap'
import { View } from '../src/gpu/view'
import { planeBounds, toPicture, type Box3 } from '../src/slice/plane'

/** The value of every image of the fixture: exact in float32 for its small integers. */
const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

const DIMS: [number, number, number] = [128, 64, 8]
const VOXEL_UM = 10
const BOX: Box3 = {
  min: [0, 0, 0],
  max: [DIMS[0] * VOXEL_UM, DIMS[1] * VOXEL_UM, DIMS[2] * VOXEL_UM],
}

/** The images of a run of the gadoxetate model with its perfusion, a zonation and vessel trees. */
function fixture(): VoxelFixture {
  return {
    grid: { minUm: [0, 0, 0], voxelUm: VOXEL_UM, dims: DIMS },
    times: [0, 60, 120],
    fields: [
      { name: 'ged', levels: 2, value, units: 'mM' },
      { name: 'ged_bile', levels: 2, value, units: 'mM' },
      { name: 'cells.ged', levels: 2, value, units: 'mM' },
      { name: 'mri', levels: 2, value: (_level, _t, x) => 0.2 + 0.001 * x },
    ],
    properties: [
      { name: 'pressure', levels: 2, value: (_level, x) => 400 + x, units: 'Pa' },
      { name: 'velocity_x', levels: 2, value: () => 3, units: 'um/s' },
      { name: 'velocity_y', levels: 2, value: () => 1, units: 'um/s' },
      { name: 'velocity_z', levels: 2, value: () => 0.5, units: 'um/s' },
      { name: 'zonation', levels: 2, value: (_level, x) => x / 128 },
    ],
    vessels: {
      start: [0, 0, 40, 600, 300, 40],
      end: [600, 300, 40, 1200, 600, 40],
      radius: [20, 10],
      tree: [0, 2],
      trees: ['A', 'P', 'V', 'B'],
      // the lumen of every field, as the engine writes it
      values: Object.fromEntries(
        ['ged', 'ged_bile', 'cells.ged', 'mri'].map((name) => [
          name,
          (t: number, i: number) => t + i,
        ]),
      ),
    },
  }
}

let dir: string
let server: Served

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-shell-voxel-'))
  await fixtureVoxel(join(dir, 'a.zarr'), fixture())
  // a store whose coarse chunk of the first time does not decode (a damaged file)
  await fixtureVoxel(join(dir, 'broken.zarr'), fixture())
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

const CANVAS = '.voxel-view canvas'
const viewer = (page: Page): Locator => page.locator('.viewer')

/** Opens the app on `store` with `query` (`&vars=...`), the panels drawn as `drawn` says. */
async function open(
  page: Page,
  query = '',
  drawn = 'field:ged@0',
  store = 'a.zarr',
): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(`${server.url}${store}`)}&budget=64${query}`)
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, drawn)
}

/** Waits until the panels show `drawn` (`field:ged@1 cells:ged@1`) and nothing loads. */
async function settled(page: Page, drawn: string): Promise<void> {
  await expect(viewer(page)).toHaveAttribute('data-drawn', drawn, { timeout: 30_000 })
  await expect(viewer(page)).toHaveAttribute('data-busy', 'false', { timeout: 30_000 })
}

async function shot(page: Page, panel = 0): Promise<PNG> {
  return PNG.sync.read(await page.locator(CANVAS).nth(panel).screenshot({ animations: 'disabled' }))
}

function pixel(png: PNG, [x, y]: [number, number]): [number, number, number] {
  const i = 4 * (Math.round(y) * png.width + Math.round(x))
  return [png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0]
}

const timeSlider = (page: Page): Locator => page.getByRole('slider', { name: 'Time' })

test('a_voxel_store_opens_on_its_slice_at_mid_height', async ({ page }) => {
  await open(page)
  // 8 layers of 10 um: the plane z = 40 um
  await expect(viewer(page)).toHaveAttribute('data-drawn-slice', 'z:40')
  await expect(page.locator(CANVAS)).toHaveCount(1)
  await expect(page.locator('.chip')).toHaveCount(1)
  await expect(page.locator('.chip[data-layer="field:ged"]')).toHaveCount(1)
  // the slice bar: the 2D slice, the 3D view offers the volume and the iso-surfaces
  await page.getByRole('radio', { name: '3D view' }).click()
  await expect(page.getByLabel('3D mode').locator('option')).toHaveText(['Iso-surfaces', 'Volume'])
  await expect(page.getByLabel('3D mode')).toHaveValue('volume')
  await settled(page, 'field:ged@0')
})

test('the_variables_of_a_voxel_store_are_chips_grouped_as_for_fem', async ({ page }) => {
  await open(page)
  await page.getByRole('button', { name: 'Add variable' }).click()
  const groups = page.getByRole('menu', { name: 'Variables to add' }).getByRole('group')
  // grouped as the FEM viewer's: its perfusion's group is the flow of the voxel store
  await expect(groups.locator('.menu-heading')).toHaveText([
    'Fields',
    'Cell values',
    'Imaging',
    'Perfusion',
    'Properties',
  ])
  const items = (name: string) => page.getByRole('group', { name }).getByRole('menuitem')
  await expect(items('Fields')).toHaveText(['ged_bile (mM)'])
  await expect(items('Cell values')).toHaveText(['cells.ged (mM)'])
  await expect(items('Imaging')).toHaveText(['mri'])
  await expect(items('Perfusion')).toHaveText([
    'pressure (Pa)',
    'velocity_x (µm/s)',
    'velocity_y (µm/s)',
    'velocity_z (µm/s)',
  ])
  await expect(items('Properties')).toHaveText(['zonation'])
  await items('Imaging').getByText('mri').click()
  await settled(page, 'field:ged@0 imaging:mri@0')
  expect(new URL(page.url()).searchParams.get('vars')).toBe('ged,mri')
  await expect(page.locator(CANVAS)).toHaveCount(2)
})

test('the_viewer_shows_a_store_in_a_volume_panel', async ({ page }) => {
  await open(page, '&view=3d&mode=volume')
  await expect(viewer(page)).toHaveAttribute('data-drawn-slice', '3d:z:40:below')
  const resident = await page.evaluate(() => window.voxelEngine?.stats()?.resident ?? 0)
  expect(resident).toBeGreaterThan(0)
  // the volume: pixels of other colours than the background's at the corner
  const png = await shot(page)
  const background = pixel(png, [1, 1])
  let shown = 0
  for (let y = 0; y < png.height; y += 4)
    for (let x = 0; x < png.width; x += 4) {
      const p = pixel(png, [x, y])
      if (Math.max(...p.map((c, k) => Math.abs(c - (background[k] ?? 0)))) > 16) shown++
    }
  expect(shown).toBeGreaterThan(200)
})

test('panels_share_the_time', async ({ page }) => {
  await open(page, '&vars=ged,cells.ged', 'field:ged@0 cells:ged@0')
  await timeSlider(page).focus()
  await page.keyboard.press('ArrowRight')
  await settled(page, 'field:ged@1 cells:ged@1')
  await expect(page.locator('.time-now')).toHaveText('60 s')
  expect(new URL(page.url()).searchParams.get('time')).toBe('60')
})

test('a_z_slice_is_drawn_as_the_fem_picture_with_y_down', async ({ page }) => {
  await open(page, '&slice=z:45&time=0')
  await expect(viewer(page)).toHaveAttribute('data-drawn-slice', 'z:45')
  await page.getByLabel('Range of ged', { exact: true }).selectOption('fixed')
  await page.getByLabel('Range minimum of ged').fill('0')
  await page.getByLabel('Range maximum of ged').fill('1000')
  await page.getByLabel('Range maximum of ged').press('Enter')
  await expect(viewer(page)).toHaveAttribute('data-drawn-range', '0,1000')
  await settled(page, 'field:ged@0')
  const rect = await page.locator(CANVAS).boundingBox()
  if (!rect) throw new Error('no canvas')
  // the fitted picture of the plane z, as the FEM viewer fits it: y downwards
  const view = new View()
  view.setSize({ width: rect.width, height: rect.height, dpr: 1 })
  view.setBounds(planeBounds(BOX, 2))
  const [left, top] = view.toPx(toPicture([0, 0], 2))
  const [, bottom] = view.toPx(toPicture([0, DIMS[1] * VOXEL_UM], 2))
  const png = await shot(page)
  const viridis = colormaps.viridis
  const step = tableStep(viridis) + 2
  const near = (at: [number, number], v: number) => {
    const got = pixel(png, at)
    const want = sampleColormap(viridis, v / 1000)
    for (let c = 0; c < 3; c++) {
      expect(
        Math.abs((got[c] ?? 0) - (want[c] ?? 0)),
        `${String(v)} at ${at.join(',')}`,
      ).toBeLessThanOrEqual(step)
    }
  }
  // voxel (0, 0, 4) at the top left, (0, 63, 4) at the bottom left
  near([left + 2, top + 2], value(0, 0, 0, 0, 4))
  near([left + 2, bottom - 2], value(0, 0, 0, 63, 4))
})

test('fit_view_fits_the_grid', async ({ page }) => {
  // the 2D slice: a pan, then Fit view shows the fitted picture again
  await open(page)
  const fitted = await shot(page)
  const box = await page.locator(CANVAS).boundingBox()
  if (!box) throw new Error('no canvas')
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 2 + 30, { steps: 4 })
  await page.mouse.up()
  // (a screenshot of SwiftShader's canvas takes about a second on a loaded machine)
  const same = async () => (await shot(page)).data.equals(fitted.data)
  await expect.poll(same, { timeout: 15_000 }).toBe(false)
  await page.getByRole('button', { name: 'Fit view' }).click()
  await expect.poll(same, { timeout: 15_000 }).toBe(true)

  // the 3D view: a pan, then Fit view goes back to the camera it opened with
  await page.getByRole('radio', { name: '3D view' }).click()
  await settled(page, 'field:ged@0')
  const panels = page.locator('.view-panels')
  await expect(panels).toHaveAttribute('data-cam', /./)
  const opened = await panels.getAttribute('data-cam')
  await page.keyboard.down('Shift')
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 2 + 30, { steps: 4 })
  await page.mouse.up()
  await page.keyboard.up('Shift')
  await expect(panels).not.toHaveAttribute('data-cam', opened ?? '')
  await page.getByRole('button', { name: 'Fit view' }).click()
  await expect(panels).toHaveAttribute('data-cam', opened ?? '')
})

test('the_view_restores_from_the_url_alone', async ({ page }) => {
  const query =
    '&vars=ged,cells.ged&view=3d&mode=iso&cam=640.0,320.0,40.0,-60.0,35.0,2500.0&time=60'
  await open(page, query, 'field:ged@1 cells:ged@1')
  const cam = await page.locator('.view-panels').getAttribute('data-cam')
  expect(cam).toBe('640.0,320.0,40.0,-60.0,35.0,2500.0')
  await expect(page.getByLabel('3D mode')).toHaveValue('iso')
  await page.reload()
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@1 cells:ged@1')
  await expect(page.locator('.view-panels')).toHaveAttribute('data-cam', cam ?? '')
  await expect(page.getByLabel('3D mode')).toHaveValue('iso')
})

test('the_cutaway_of_a_voxel_store_falls_back_to_the_volume', async ({ page }) => {
  await open(page, '&view=3d&mode=cutaway')
  await expect(page.getByLabel('3D mode')).toHaveValue('volume')
  await expect(page.locator('.stage-notice')).toHaveText([
    'The 3D mode cutaway is not known: the volume is shown.',
  ])
  expect(new URL(page.url()).searchParams.get('mode')).toBe('volume')
})

test('a_failed_brick_is_shown_to_the_user', async ({ page }) => {
  await page.goto(`/?result=${encodeURIComponent(`${server.url}broken.zarr`)}&budget=64&time=0`)
  await expect(page.locator('.stage-errors')).toContainText('failed to load', { timeout: 30_000 })
})
