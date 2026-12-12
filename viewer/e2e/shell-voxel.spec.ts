// The one viewer's shell (index.html, ResultViewer.vue) on result/5 stores of the voxel engine
// (scripts/fixture-voxel.ts) served over HTTP, in Chromium with WebGPU (SwiftShader, as CI): a
// voxel store opens as a 3D FEM result does, on its slice at mid-height, its images the chips of
// the FEM viewer's variables; its panels draw through the one voxel engine of the page in the 2D
// slice and in the 3D volume and iso modes, share the time and the camera, and restore from the
// URL alone; a z slice is the FEM picture (y downwards); a brick that fails is said. The play bar
// plays a voxel store as an FEM result, on the voxel engine's clock and plan: at its speed, in a
// loop, a step only once its time has arrived, slower where the store cannot keep up, said.
import { mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Locator, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  exampleProvenance,
  fixtureVoxel,
  flatFixture,
  GED_INFO,
  MRI_INFO,
  type FieldFixture,
  type VoxelFixture,
} from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap, tableStep } from '../src/gpu/colormap'
import { View } from '../src/gpu/view'
import { fromPicture, planeBounds, toPicture, type Box3 } from '../src/slice/plane'
import type { Provenance } from '../voxel/store/meta'

/** The value of every image of the fixture: exact in float32 for its small integers. */
const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

type Vec3 = [number, number, number]

const DIMS: Vec3 = [128, 64, 8]
const VOXEL_UM = 10
const BOX: Box3 = {
  min: [0, 0, 0],
  max: [DIMS[0] * VOXEL_UM, DIMS[1] * VOXEL_UM, DIMS[2] * VOXEL_UM],
}

/**
 * The images of a run of the gadoxetate model with its perfusion, a zonation and vessel trees, and
 * its totals, as the engine writes them for every run it finishes (a store without them asks for
 * them in vain, which the browser logs).
 */
function fixture(dims: [number, number, number] = DIMS): VoxelFixture {
  return {
    grid: { minUm: [0, 0, 0], voxelUm: VOXEL_UM, dims },
    times: [0, 60, 120],
    totals: {
      time: [0, 60, 120],
      series: { 'ged.amount.blood': [0, 1e12, 2e12] },
      units: { 'ged.amount.blood': 'mM um^3' },
    },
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

/** The inputs the recorded store holds: its cell model's copy is missing, as a damaged store's. */
const STORED_INPUTS = {
  'inputs/voxel.study.json': '{"version": "study/1", "scene": "voxel.scene.json"}\n',
  'inputs/voxel.scene.json': '{"version": "scene/1"}\n',
  'inputs/study.resolved.json': '{"version": "study/1", "time": {"end": 600}}\n',
}

let dir: string
let server: Served
/**
 * The same directory, `decades.zarr`'s coarsest bricks of ged held back until one of its finer
 * bricks has been answered (`fineAnswered`): its sample, and so its range, decided after the
 * panel's own bricks have arrived.
 */
let sampled: Served
/** Answered once a brick of the panel's own level of decades.zarr's ged has been answered. */
let fineAnswered = Promise.resolve()
let answerFine: () => void = () => undefined
/** Every brick of deep.zarr waits for this, where a test holds them. */
let deepHeld = Promise.resolve()

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-shell-voxel-'))
  await fixtureVoxel(join(dir, 'a.zarr'), fixture())
  // the values alike at every level (a gradient along x in um, the highest at x = 0): a moving
  // view's coarser levels draw the volume as at rest
  const even = fixture()
  await fixtureVoxel(join(dir, 'even.zarr'), {
    ...even,
    fields: even.fields.map((f) => ({
      ...f,
      value: (level: number, _t: number, x: number) => 10 - 0.05 * (x + 0.5) * 2 ** level,
    })),
  })
  // a store whose coarse chunk of the first time does not decode (a damaged file)
  await fixtureVoxel(join(dir, 'broken.zarr'), fixture())
  // a lumen without values: x from 600 to 700 um of ged has none (NaN) at level 0
  const lumen = fixture()
  await fixtureVoxel(join(dir, 'lumen.zarr'), {
    ...lumen,
    fields: lumen.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level: number, t: number, x: number, y: number, z: number) =>
              level === 0 && x >= 60 && x < 70 ? NaN : value(level, t, x, y, z),
          }
        : f,
    ),
  })
  await writeFile(join(dir, 'broken.zarr', 'fields', 'ged', '1', 'c', '0', '0', '0', '0'), 'nope')
  // 12 times 10 s apart on a small grid: quick frames on SwiftShader
  const small: [number, number, number] = [80, 70, 30]
  await fixtureVoxel(join(dir, 'long.zarr'), {
    ...fixture(small),
    times: Array.from({ length: 12 }, (_, t) => 10 * t),
  })
  // three levels of 256 x 192 x 8 voxels: a z slice wants 12 bricks an image at level 0, 4 at
  // level 1 and 1 at level 2 (playback's levels to choose from)
  const deep = fixture([256, 192, 8])
  await fixtureVoxel(join(dir, 'deep.zarr'), {
    ...deep,
    times: Array.from({ length: 6 }, (_, t) => 10 * t),
    fields: deep.fields.map((f) => ({ ...f, levels: 3 })),
    properties: (deep.properties ?? []).map((f) => ({ ...f, levels: 3 })),
  })
  // a dose: nothing at the first time, the most at the third, less after it
  const dose = fixture(small)
  const peak = [0, 2, 5, 1]
  await fixtureVoxel(join(dir, 'dose.zarr'), {
    ...dose,
    times: [0, 60, 120, 180],
    fields: dose.fields.map((f) =>
      f.name === 'ged' ? { ...f, value: (_level, t, x) => (peak[t] ?? 0) * (1 + 0.01 * x) } : f,
    ),
  })
  // a field written at the first time only, the store finished (`voxel-app.spec.ts`'s flow.zarr)
  const gap = fixture(small)
  await fixtureVoxel(join(dir, 'gap.zarr'), {
    ...gap,
    fields: [
      ...gap.fields,
      { name: 'early', levels: 2, value, written: (_level, t) => t === 0, units: 'mM' },
    ],
  })
  // a 2D lobule's store, one voxel thick along z and without vessels; a store one voxel thick
  // along x
  await fixtureVoxel(join(dir, 'flat.zarr'), flatFixture())
  await fixtureVoxel(join(dir, 'flat-x.zarr'), fixture([1, 64, 8]))
  // a field whose bulk lies from 0.1 to 0.5 but one voxel, far from the vessels, at 1e-40 at
  // every time (as set 100 at 100 um): its stored ranges span 40 decades at each time
  const remote = fixture(small)
  await fixtureVoxel(join(dir, 'remote.zarr'), {
    ...remote,
    fields: remote.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level, _t, x, y, z) =>
              level === 0 && x === 79 && y === 69 && z === 29 ? 1e-40 : 0.1 + 0.005 * x,
          }
        : f,
    ),
  })
  // a field which grows over time, 0 at one voxel: its log range from 0 starts at the bulk's low
  // end, of the last time written whatever time the session opened at
  const growing = fixture(small)
  await fixtureVoxel(join(dir, 'growing.zarr'), {
    ...growing,
    fields: growing.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level, t, x, y, z) =>
              level === 0 && x === 79 && y === 69 && z === 29 ? 0 : (t + 1) * (0.1 + 0.005 * x),
          }
        : f,
    ),
  })
  // a field over six decades along x: its default range log, once its sample is in
  const decades = fixture(small)
  await fixtureVoxel(join(dir, 'decades.zarr'), {
    ...decades,
    fields: decades.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level, t, x) =>
              (t + 1) * 1e-6 * 10 ** ((6 * Math.min(x * 2 ** level, 79)) / 79),
          }
        : f,
    ),
  })
  // the time courses of the run's totals, over times of their own between the output times
  await fixtureVoxel(join(dir, 'totals.zarr'), {
    ...fixture(small),
    totals: {
      time: [0, 30, 60, 90, 120],
      // an amount as the engine writes it, in mM um^3 (amol): 20.3 umol at the end
      series: {
        'ged_bile.outflow.B_root': [0, 5e12, 1e13, 1.5e13, 2.03e13],
        'ged.residual': [0, 0, 0, 0, 0],
      },
      units: { 'ged_bile.outflow.B_root': 'mM um^3', 'ged.residual': '1' },
    },
  })
  // a store with the record of its run, its images described, its inputs stored; as the engine
  // writes them, its arrays have no units of their own (the descriptions have them)
  const recorded = fixture(small)
  const described = {
    ...recorded,
    fields: recorded.fields.map((f) => {
      const image: FieldFixture = { ...f, info: f.name === 'mri' ? MRI_INFO : GED_INFO }
      delete image.units
      return image
    }),
  }
  await fixtureVoxel(join(dir, 'recorded.zarr'), {
    ...described,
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
    ...described,
    provenance: damaged as unknown as Provenance,
  })
  server = await serve(dir)
  // the sample's bricks (the coarsest, level 1) of decades.zarr's ged are answered after one of
  // the panel's own (level 0): a state, not a delay, which a loaded machine could outrun
  sampled = await serve(dir, {
    before: async (path) => {
      if (path.includes('/deep.zarr/') && path.includes('/c/')) await deepHeld
      if (!path.includes('/decades.zarr/fields/ged/')) return
      if (path.includes('/ged/1/c/')) await fineAnswered
      // once this response has left
      else setTimeout(answerFine, 0)
    },
  })
})

test.afterAll(async () => {
  await server.close()
  await sampled.close()
  await rm(dir, { recursive: true, force: true })
})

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

const CANVAS = '.voxel-view canvas'
const viewer = (page: Page): Locator => page.locator('.viewer')

/** Opens the app on `store` with `query` (`&vars=...`), the panels drawn as `drawn` says. */
async function open(
  page: Page,
  query = '',
  drawn = 'field:ged@2',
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
  await settled(page, 'field:ged@2')
})

test('four_panels_at_1400_x_900_keep_their_legends_within_the_side_panel', async ({ page }) => {
  // four legends with their iso levels and the probe: the side panel scrolls on its own where they
  // are taller than it (the page does not), and the last legend scrolled to lies whole within it,
  // the time bar still on the page; no time course is offered (a voxel canvas pins no point yet)
  await page.setViewportSize({ width: 1400, height: 900 })
  await open(
    page,
    '&view=3d&mode=iso&vars=ged,cells.ged,ged_bile,mri',
    ['field:ged@2', 'cells:ged@2', 'field:ged_bile@2', 'imaging:mri@2'].join(' '),
  )
  await expect(page.getByRole('region', { name: 'Time course' })).toHaveCount(0)
  // the iso mode reads a surface only
  await expect(page.getByText('Point at a surface')).toBeVisible()
  await page.locator('.legends > *').last().scrollIntoViewIfNeeded()
  const box = await page.evaluate(() => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot ?? document
    const side = root.querySelector('.side')
    const last = root.querySelector('.legends > :last-child')
    const slider = root.querySelector('input[aria-label="Time"]')
    if (!side || !last || !slider) throw new Error('no side panel')
    const s = side.getBoundingClientRect()
    const l = last.getBoundingClientRect()
    return {
      side: [s.top, s.bottom],
      last: [l.top, l.bottom],
      slider: slider.getBoundingClientRect().bottom,
      page: document.documentElement.scrollHeight,
    }
  })
  expect(box.page).toBeLessThanOrEqual(900)
  expect(box.last[0]).toBeGreaterThanOrEqual(box.side[0] ?? 0)
  expect(box.last[1]).toBeLessThanOrEqual(box.side[1] ?? 0)
  expect(box.side[1]).toBeLessThanOrEqual(900)
  expect(box.slider).toBeLessThanOrEqual(900)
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
  await settled(page, 'field:ged@2 imaging:mri@2')
  expect(new URL(page.url()).searchParams.get('vars')).toBe('ged,mri')
  await expect(page.locator(CANVAS)).toHaveCount(2)
})

test('a_turning_volume_draws_its_tubes_with_the_volume_over_them', async ({ page }) => {
  // seen from above, the clip off: tree A's tube halfway down the grid of 80 um. While the view
  // turns (each frame a little: the engine's moving frames, the volume drawn over the tubes
  // resolved into the canvas, a ray a pixel), the tube's pixels keep its colour under the volume
  // before it and the pixels beside it show the volume, as at rest
  await open(
    page,
    '&view=3d&mode=volume&clip=off&cam=640,320,40,-90,89.4,2400',
    'field:ged@0',
    'even.zarr',
  )
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.tubes ?? 0), { timeout: 30_000 })
    .toBeGreaterThan(0)
  await settled(page, 'field:ged@0')
  await page.waitForTimeout(500)
  const rest = await shot(page)
  // tree A's axis from (0, 0) to (600, 300) um at z = 40 um, its radius 20 um; beside it 60 um
  // off its axis on either side
  const side: [number, number] = [-300 / Math.hypot(600, 300), 600 / Math.hypot(600, 300)]
  const along = [0.3, 0.5, 0.7].map((f) => [600 * f, 300 * f] as const)
  const at = (p: Vec3) =>
    page
      .evaluate((p) => window.voxelEngine?.screenOf(0, p), p)
      .then((xy) => {
        if (!xy) throw new Error(`${String(p)} is behind the eye`)
        return xy
      })
  const tube = await Promise.all(along.map(([x, y]) => at([x, y, 40])))
  const beside = await Promise.all(
    along.flatMap(([x, y]) => [60, -60].map((d) => at([x + d * side[0], y + d * side[1], 40]))),
  )
  // turning: a thousandth of a degree each frame, to and fro (the picture stays where it is)
  await page.evaluate(() => {
    const w = window as unknown as { turning?: { on: boolean; resolved: number[] } }
    const state = { on: true, resolved: [] as number[] }
    w.turning = state
    let k = 0
    const step = () => {
      if (!state.on) return
      window.voxelEngine?.turn(k++ % 2 === 0 ? 0.001 : -0.001)
      state.resolved.push(window.voxelEngine?.stats()?.resolved ?? 0)
      requestAnimationFrame(step)
    }
    requestAnimationFrame(step)
  })
  await page.waitForTimeout(400)
  const moving = await shot(page)
  const resolved = await page.evaluate(() => {
    const w = window as unknown as { turning: { on: boolean; resolved: number[] } }
    w.turning.on = false
    return w.turning.resolved
  })
  // every frame from the second on drew the moving path
  expect(resolved.length).toBeGreaterThan(3)
  expect(resolved.slice(2).every((n) => n === 1)).toBe(true)
  const far = (a: number[], b: number[]) => Math.max(...a.map((v, c) => Math.abs(v - (b[c] ?? 0))))
  for (const [k, xy] of tube.entries()) {
    const still = pixel(rest, xy)
    // the tube shows at rest: not the volume beside it
    expect(far(still, pixel(rest, beside[2 * k] ?? xy))).toBeGreaterThan(40)
    expect(far(pixel(moving, xy), still), `tube at ${String(xy)}`).toBeLessThanOrEqual(12)
  }
  const background = pixel(rest, [1, 1])
  for (const xy of beside) {
    const still = pixel(rest, xy)
    // the volume shows beside the tube at rest: not the background
    expect(far(still, background)).toBeGreaterThan(20)
    expect(far(pixel(moving, xy), still), `beside at ${String(xy)}`).toBeLessThanOrEqual(12)
  }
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
  await open(page, '&vars=ged,cells.ged&time=0', 'field:ged@0 cells:ged@0')
  await timeSlider(page).focus()
  await page.keyboard.press('ArrowRight')
  await settled(page, 'field:ged@1 cells:ged@1')
  await expect(page.locator('.time-now')).toHaveText('60 s')
  expect(new URL(page.url()).searchParams.get('time')).toBe('60')
})

test('a_z_slice_is_drawn_as_the_fem_picture_with_y_down', async ({ page }) => {
  await open(page, '&slice=z:45&time=0', 'field:ged@0')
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

/**
 * The first panel's canvas on the page and its fitted z slice: the page point of a point of the
 * plane (um), and the plane's point (um) of a page point.
 */
async function fittedZ(page: Page) {
  const rect = await page.locator(CANVAS).first().boundingBox()
  if (!rect) throw new Error('no canvas')
  const view = new View()
  view.setSize({ width: rect.width, height: rect.height, dpr: 1 })
  view.setBounds(planeBounds(BOX, 2))
  return {
    rect,
    at: (um: [number, number]): [number, number] => {
      const [x, y] = view.toPx(toPicture(um, 2))
      return [rect.x + x, rect.y + y]
    },
    umAt: ([x, y]: [number, number]): [number, number] =>
      fromPicture(view.toUm([x - rect.x, y - rect.y]), 2),
  }
}

/** The probe's point, um, as it reads (none: it reads no point). */
async function probePoint(page: Page): Promise<number[] | undefined> {
  const where = await page.locator('.probe-where').textContent()
  return /^x (\S+), y (\S+), z (\S+) µm$/
    .exec(where ?? '')
    ?.slice(1)
    .map(Number)
}

test('the_probe_reads_the_stored_value_and_its_level', async ({ page }) => {
  // the plane z = 45 um (voxel centres of z index 4) at t 1
  await open(page, '&slice=z:45&time=60', 'field:ged@1')
  const probe = page.getByRole('region', { name: 'Probe' })
  await expect(probe.locator('.probe-where')).toHaveText('Point at the grid')
  const { rect, at } = await fittedZ(page)
  // the voxel (12, 3, 4) at its centre: (125, 35, 45) um
  await page.mouse.move(...at([125, 35]))
  const row = probe.locator('.probe-cursor[data-layer="field:ged"]')
  await expect(row).toHaveAttribute('data-value', String(value(0, 1, 12, 3, 4)))
  expect(value(0, 1, 12, 3, 4)).toBe(150)
  await expect(row.locator('.probe-value')).toHaveText('150\u00a0mM')
  await expect(row.locator('.probe-level')).toHaveText('level 0')
  // the point, within the pointer's whole pixels of the canvas (closer than 1.58 um)
  const point = await probePoint(page)
  expect(point?.[0]).toBeCloseTo(125, -0.5)
  expect(point?.[1]).toBeCloseTo(35, -0.5)
  expect(point?.[2]).toBe(45)
  // off the grid (beside it on the canvas): no value; the pointer away: none either
  const inside = ([x, y]: [number, number]) =>
    x > rect.x + 2 && x < rect.x + rect.width - 2 && y > rect.y + 2 && y < rect.y + rect.height - 2
  const off = [at([-20, 35]), at([125, -20]), at([1300, 35]), at([125, 660])].find(inside)
  if (!off) throw new Error('the grid fills the canvas')
  await page.mouse.move(...off)
  await expect(row).not.toHaveAttribute('data-value')
  await expect(row.locator('.probe-level')).toHaveCount(0)
  await expect(probe.locator('.probe-where')).toHaveText('Off the grid')
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height + 200)
  await expect(probe.locator('.probe-where')).toHaveText('Point at the grid')
})

test('a_voxel_without_a_value_reads_no_value_at_its_point', async ({ page }) => {
  // ged has no value at level 0 from x 600 to 700 um (a lumen): the probe says so at the point
  await open(
    page,
    '&slice=z:45&time=60&vars=ged,cells.ged',
    'field:ged@1 cells:ged@1',
    'lumen.zarr',
  )
  const { at } = await fittedZ(page)
  await page.mouse.move(...at([645, 35]))
  const ged = page.locator('.probe-cursor[data-layer="field:ged"]')
  const cells = page.locator('.probe-cursor[data-layer="cells:ged"]')
  await expect(cells).toHaveAttribute('data-value', String(value(0, 1, 64, 3, 4)))
  await expect(ged.locator('.probe-value')).toHaveText('no value')
  await expect(ged).not.toHaveAttribute('data-value')
  await expect(ged.locator('.probe-level')).toHaveCount(0)
  await expect(ged).not.toHaveAttribute('data-reading')
  const point = await probePoint(page)
  expect(point?.[0]).toBeCloseTo(645, -0.5)
  expect(point?.[2]).toBe(45)
  // ged alone: still the point, not "Off the grid"
  await page
    .locator('.chip[data-layer="cells:ged"]')
    .getByRole('button', { name: /Remove/ })
    .click()
  await settled(page, 'field:ged@1')
  // one panel now: the canvas's picture is fitted again
  const alone = await fittedZ(page)
  await page.mouse.move(...alone.at([655, 45]))
  await expect(ged.locator('.probe-value')).toHaveText('no value')
  expect((await probePoint(page))?.[0]).toBeCloseTo(655, -0.5)
})

test('the_probe_follows_the_view_under_a_resting_pointer', async ({ page }) => {
  await open(page, '&slice=z:45&time=60', 'field:ged@1')
  const { rect, at, umAt } = await fittedZ(page)
  const canvas = page.locator(CANVAS).first()
  // a wheel over the canvas, the pointer never moved there: the probe reads the point under it
  const a = at([125, 35])
  await canvas.dispatchEvent('wheel', { clientX: a[0], clientY: a[1], deltaY: -200 })
  await expect.poll(() => probePoint(page)).toBeDefined()
  expect((await probePoint(page))?.[0]).toBeCloseTo(125, -0.5)
  await expect(page.locator('.probe-cursor[data-layer="field:ged"]')).toHaveAttribute(
    'data-value',
    String(value(0, 1, 12, 3, 4)),
  )
  // zoomed in, the pointer moved; a double click fits the view: the probe reads the point now
  // under the pointer, of the fitted view
  const b: [number, number] = [rect.x + rect.width * 0.6, rect.y + rect.height * 0.55]
  await page.mouse.move(...b)
  const zoomed = await probePoint(page)
  await page.mouse.dblclick(...b)
  const want = umAt(b)
  await expect.poll(async () => (await probePoint(page))?.[0]).not.toBe(zoomed?.[0])
  const fitted = await probePoint(page)
  expect(fitted?.[0]).toBeCloseTo(want[0], -0.5)
  expect(fitted?.[1]).toBeCloseTo(want[1], -0.5)
  // a drag let go of beyond the canvas: the pointer is away
  await page.mouse.down()
  await page.mouse.move(b[0], rect.y + rect.height + 150, { steps: 4 })
  await page.mouse.up()
  await expect(page.locator('.probe-where')).toHaveText('Point at the grid')
})

test('a_tap_on_a_touch_screen_reads_the_probe_there', async ({ browser }) => {
  // a phone: no hover, a tap (no move beyond the slop) probes where it lands, and pans nothing
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    hasTouch: true,
  })
  const page = await context.newPage()
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
  try {
    await open(page, '&slice=z:45&time=60', 'field:ged@1')
    const { at } = await fittedZ(page)
    const row = page.locator('.probe-cursor[data-layer="field:ged"]')
    await page.touchscreen.tap(...at([125, 35]))
    await expect(row).toHaveAttribute('data-value', String(value(0, 1, 12, 3, 4)))
    expect((await probePoint(page))?.[1]).toBeCloseTo(35, -0.5)
    // the view did not move: a second tap reads the fitted view's point too
    await page.touchscreen.tap(...at([305, 205]))
    await expect(row).toHaveAttribute('data-value', String(value(0, 1, 30, 20, 4)))
    expect((await probePoint(page))?.[0]).toBeCloseTo(305, -0.5)
  } finally {
    await context.close()
  }
})

test('the_probe_in_3d_reads_the_surface_under_the_pointer', async ({ page }) => {
  // even.zarr's ged is 10 - 0.005 x um at every level and time: its iso-surface at 7 is the plane
  // x = 600 um. The pointer over that plane: the point picked lies on it, the value read there at
  // level 0 within 1 % of 7, no vessel. A new time picks again, the point of that time's surface
  await open(
    page,
    '&view=3d&mode=iso&iso=7&clip=off&cam=640,320,40,-60,35,2500&time=60',
    'field:ged@1',
    'even.zarr',
  )
  await expect.poll(() => page.evaluate(() => window.voxelEngine?.isoShown(0))).toBe(true)
  const canvas = page.locator(CANVAS).first()
  const rect = await canvas.boundingBox()
  if (!rect) throw new Error('no canvas')
  const at = async (p: Vec3): Promise<[number, number]> => {
    const xy = await page.evaluate((p) => window.voxelEngine?.screenOf(0, p), p)
    if (!xy) throw new Error(`${String(p)} is behind the eye`)
    return [rect.x + xy[0], rect.y + xy[1]]
  }
  const probe = page.getByRole('region', { name: 'Probe' })
  const row = probe.locator('.probe-cursor[data-layer="field:ged"]')
  const onSurface = async (): Promise<void> => {
    await expect(row).toHaveAttribute('data-value', /\d/)
    expect(Math.abs(Number(await row.getAttribute('data-value')) - 7)).toBeLessThanOrEqual(0.07)
    await expect(row.locator('.probe-level')).toHaveText('level 0')
    const point = await probePoint(page)
    expect(Math.abs((point?.[0] ?? NaN) - 600)).toBeLessThanOrEqual(VOXEL_UM)
    expect(Math.abs((point?.[1] ?? NaN) - 450)).toBeLessThanOrEqual(VOXEL_UM)
    expect(Math.abs((point?.[2] ?? NaN) - 40)).toBeLessThanOrEqual(VOXEL_UM)
    await expect(probe.locator('.probe-vessel[data-vessel="tree"]')).not.toHaveAttribute(
      'data-value',
    )
    // the iso mode picks no point where a ray enters the grid: no line for it
    await expect(probe.locator('.probe-surface')).toHaveCount(0)
  }
  await page.mouse.move(...(await at([600, 450, 40])))
  await onSurface()
  await expect(probe.locator('.probe-time')).toHaveText('at 60 s')
  await page.evaluate(() => window.voxelEngine?.setTime(2))
  await expect(probe.locator('.probe-time')).toHaveText('at 120 s')
  await onSurface()
  // on the canvas with no surface under the pointer: no point; the iso mode reads a surface only
  await page.mouse.move(rect.x + 4, rect.y + 4)
  await expect(probe.locator('.probe-where')).toHaveText('Point at a surface')
  // the pointer away: no point
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height + 200)
  await expect(probe.locator('.probe-where')).toHaveText('Point at a surface')
  await expect(row).not.toHaveAttribute('data-value')

  // the volume: a tube under the pointer names its tree and radius (tree A's top, halfway along
  // it); elsewhere the point is where the ray enters the grid, on its top face, said so
  await page.getByLabel('3D mode').selectOption('volume')
  await settled(page, 'field:ged@2')
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.tubes ?? 0), { timeout: 30_000 })
    .toBeGreaterThan(0)
  await page.mouse.move(...(await at([300, 150, 60])))
  const tree = probe.locator('.probe-vessel[data-vessel="tree"]')
  await expect(tree).toHaveAttribute('data-value', 'A')
  await expect(probe.locator('.probe-vessel[data-vessel="radius"]')).toHaveAttribute(
    'data-value',
    '20',
  )
  await expect(probe.locator('.probe-surface')).toHaveText('')
  await page.mouse.move(...(await at([1000, 100, 80])))
  await expect(probe.locator('.probe-surface')).toHaveText('where the ray enters the grid')
  await expect(tree).not.toHaveAttribute('data-value')
  const entry = await probePoint(page)
  expect(entry?.[2]).toBe(80)
  expect(Math.abs((entry?.[0] ?? NaN) - 1000)).toBeLessThanOrEqual(VOXEL_UM)
  expect(Math.abs((entry?.[1] ?? NaN) - 100)).toBeLessThanOrEqual(VOXEL_UM)
  await expect(row).toHaveAttribute('data-value', /\d/)
  // the engine never ran more than one pick at once
  expect(await page.evaluate(() => window.voxelEngine?.stats()?.picks.most)).toBe(1)
})

test('a_resting_pointer_reads_a_tube_once_the_tubes_are_drawn', async ({ page }) => {
  // the vessels' pieces held back: the volume drawn whole without its tubes, the pointer resting
  // where tree A's tube is to be reads where the ray enters the grid. The pieces let through and
  // the tubes drawn, the probe names the tube under it: the pointer never moved
  let release = (): void => undefined
  const held = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route(/\/even\.zarr\/vessels\/start\/c\//, async (route) => {
    await held
    await route.continue()
  })
  await open(
    page,
    '&view=3d&mode=volume&clip=off&cam=640,320,40,-60,35,2500&time=60',
    'field:ged@1',
    'even.zarr',
  )
  const rect = await page.locator(CANVAS).first().boundingBox()
  if (!rect) throw new Error('no canvas')
  const xy = await page.evaluate(() => window.voxelEngine?.screenOf(0, [300, 150, 60]))
  if (!xy) throw new Error('the tube is behind the eye')
  await page.mouse.move(rect.x + xy[0], rect.y + xy[1])
  const probe = page.getByRole('region', { name: 'Probe' })
  await expect(probe.locator('.probe-surface')).toHaveText('where the ray enters the grid')
  expect(await page.evaluate(() => window.voxelEngine?.stats()?.tubes)).toBe(0)
  release()
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.tubes ?? 0), { timeout: 30_000 })
    .toBeGreaterThan(0)
  await expect(probe.locator('.probe-vessel[data-vessel="tree"]')).toHaveAttribute(
    'data-value',
    'A',
  )
  await expect(probe.locator('.probe-surface')).toHaveText('')
})

test('a_tap_in_another_panel_takes_the_3d_probe_there', async ({ browser }) => {
  // two panels of the volume on a touch screen. The mouse from one panel to the other at once:
  // one pick in flight at a time. A tap in A, then one in B: the probe is B's, where it tapped. B
  // turned by a finger: B picks again at its tap once the turn ends, and A, whose tap is no longer
  // the probe, never picks again. Two panels of SwiftShader's volumes through a dozen pictures:
  // more than a minute on a loaded machine
  test.setTimeout(120_000)
  const context = await browser.newContext({
    viewport: { width: 1400, height: 900 },
    hasTouch: true,
  })
  const page = await context.newPage()
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
  try {
    await open(
      page,
      '&vars=ged,cells.ged&view=3d&mode=volume&clip=off&cam=640,320,40,-60,35,2500&time=60',
      'field:ged@1 cells:ged@1',
      'even.zarr',
    )
    const canvases = page.locator(CANVAS)
    const rects = [await canvases.nth(0).boundingBox(), await canvases.nth(1).boundingBox()]
    const [ra, rb] = rects
    if (!ra || !rb) throw new Error('no canvases')
    /** Where `p` (um) lies in panel `i`'s canvas, CSS px of the canvas. */
    const local = async (i: number, p: number[]): Promise<[number, number]> => {
      const xy = await page.evaluate(([i, p]) => window.voxelEngine?.screenOf(i, p), [
        i,
        p as [number, number, number],
      ] as const)
      if (!xy) throw new Error(`${String(p)} is behind the eye`)
      return xy
    }
    const onPage = async (i: number, p: number[]): Promise<[number, number]> => {
      const r = rects[i]
      const [x, y] = await local(i, p)
      if (!r || x < 0 || y < 0 || x > r.width || y > r.height) throw new Error(`${String(p)} off`)
      return [r.x + x, r.y + y]
    }
    const stats = () => page.evaluate(() => window.voxelEngine?.stats()?.picks)
    // the mouse over A, then over B at once, then away
    await page.mouse.move(...(await onPage(0, [1000, 100, 80])))
    await page.mouse.move(...(await onPage(1, [300, 500, 80])))
    await expect(page.locator('.probe-surface')).toHaveText('where the ray enters the grid')
    await page.mouse.move(ra.x + ra.width / 2, ra.y + ra.height + 200)
    await expect(page.locator('.probe-where')).toHaveText('Point at the grid')
    expect((await stats())?.most).toBe(1)

    /** Whether the probe's point lies under `at` (CSS px of panel `i`'s canvas), to 2 px. */
    const under = async (i: number, at: [number, number]): Promise<boolean> => {
      const point = await probePoint(page)
      if (!point) return false
      const [x, y] = await local(i, point)
      return Math.hypot(x - at[0], y - at[1]) <= 2
    }
    const tapA = await local(0, [1000, 100, 80])
    const tapB = await local(1, [300, 500, 80])
    await page.touchscreen.tap(ra.x + tapA[0], ra.y + tapA[1])
    await expect.poll(() => under(0, tapA)).toBe(true)
    await page.touchscreen.tap(rb.x + tapB[0], rb.y + tapB[1])
    await expect.poll(() => under(1, tapB)).toBe(true)
    const before = (await stats())?.run ?? 0
    const held = await probePoint(page)

    // B turned by a finger, 80 px to the right
    const cdp = await context.newCDPSession(page)
    const from = { x: rb.x + rb.width / 2, y: rb.y + rb.height / 2 }
    const steps = 8
    await cdp.send('Input.dispatchTouchEvent', {
      type: 'touchStart',
      touchPoints: [{ ...from, id: 0 }],
    })
    for (let k = 1; k <= steps; k++) {
      await cdp.send('Input.dispatchTouchEvent', {
        type: 'touchMove',
        touchPoints: [{ x: from.x + (80 * k) / steps, y: from.y, id: 0 }],
      })
    }
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    await cdp.detach()
    // the point under B's tap in the view turned, picked once
    // (the pick waits for the frames of the turned view: on SwiftShader under load 2 to 4 s)
    await expect
      .poll(async () => String(await probePoint(page)), { timeout: 30_000 })
      .not.toBe(String(held))
    await settled(page, 'field:ged@1 cells:ged@1')
    await expect.poll(() => under(1, tapB)).toBe(true)
    expect(((await stats())?.run ?? 0) - before).toBe(1)
    expect((await stats())?.most).toBe(1)
  } finally {
    await context.close()
  }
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
  await settled(page, 'field:ged@2')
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
    'The cutaway is not offered for a voxel store yet: the volume is shown.',
  ])
  expect(new URL(page.url()).searchParams.get('mode')).toBe('volume')
})

test('another_budget_makes_the_atlas_again_at_the_view_shown', async ({ page }) => {
  await open(page, '&vars=ged,cells.ged&time=60', 'field:ged@1 cells:ged@1')
  const bytes = () => page.evaluate(() => window.voxelEngine?.stats()?.atlasBytes ?? 0)
  const before = await bytes()
  expect(before).toBeGreaterThan(0)
  await page.evaluate(() =>
    document.querySelector('voxstrata-viewer')?.setAttribute('budget', '32'),
  )
  await expect.poll(bytes, { timeout: 30_000 }).toBeLessThan(before)
  await settled(page, 'field:ged@1 cells:ged@1')
})

test('a_budget_which_is_none_is_said_and_the_default_used', async ({ page }) => {
  for (const budget of ['abc', '-5']) {
    await page.goto(`/?result=${encodeURIComponent(`${server.url}a.zarr`)}&budget=${budget}`)
    await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
    await settled(page, 'field:ged@2')
    await expect(page.locator('.stage-notice')).toHaveText([
      `The budget ${budget} is not a number of MiB above 0: 256 MiB are used.`,
    ])
  }
})

test('the_tool_bar_offers_no_edges_or_tissue_opacity_of_a_voxel_store', async ({ page }) => {
  await open(page)
  await expect(page.getByRole('checkbox', { name: 'Edges' })).toHaveCount(0)
  await expect(page.getByLabel('Tissue opacity')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Fit view' })).toBeVisible()
})

test('a_failed_brick_is_shown_to_the_user', async ({ page }) => {
  await page.goto(`/?result=${encodeURIComponent(`${server.url}broken.zarr`)}&budget=64&time=0`)
  await expect(page.locator('.stage-errors')).toContainText('failed to load', { timeout: 30_000 })
})

// playback: the play bar of the FEM viewer on the voxel engine's clock and plan

const play = (page: Page): Locator => page.getByRole('button', { name: 'Play' })
const pause = (page: Page): Locator => page.getByRole('button', { name: 'Pause' })
const speed = (page: Page): Locator => page.getByLabel('Speed')
/** What a panel the atlas holds only in part at rest says (voxel-shell.ts). */
const HELD_IN_PART =
  'The GPU budget holds the picture only in part: open with a larger budget (MiB).'
const playNote = (page: Page): Locator => page.locator('.play-note[role="status"]')
/** The time index the slider shows. */
const shownTime = async (page: Page): Promise<number> => Number(await timeSlider(page).inputValue())
/** Playback's steps so far: the time stepped to and when (ms). */
const steps = (page: Page) => page.evaluate(() => window.voxelEngine?.playback().steps ?? [])
const stepCount = async (page: Page): Promise<number> => (await steps(page)).length
/**
 * A step taken on time: in the first frame at its beat (8 ms early at most, as the clock takes
 * it); a frame before it found it due with its time not there yet where not.
 */
const onTime = (s: { at: number; due: number; after: number }): boolean =>
  s.at >= s.due - 8 && s.after < s.due - 8

/** Opens `long.zarr` (12 times, 10 s apart) at time index `time`, its 2D slice. */
async function openLong(page: Page, time: number, vars = ''): Promise<void> {
  const drawn = (vars ? vars.split(',') : ['ged'])
    .map((name) => `${name === 'mri' ? 'imaging' : 'field'}:${name}@${String(time)}`)
    .join(' ')
  await open(page, `&time=${String(10 * time)}${vars ? `&vars=${vars}` : ''}`, drawn, 'long.zarr')
}

/** Every chunk of `long.zarr`'s fields 3 s on its way: a few bricks a second. */
async function slowStore(page: Page): Promise<void> {
  await page.route(/long\.zarr\/fields\/.*\/c\//, async (route) => {
    await new Promise((done) => setTimeout(done, 3000))
    await route.continue()
  })
}

test('playback_advances_the_time', async ({ page }) => {
  await open(page, '&time=0&view=3d&mode=volume', 'field:ged@0')
  await play(page).click()
  await expect.poll(() => shownTime(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(1)
})

test('a_fresh_view_opens_where_its_first_image_shows_the_most', async ({ page }) => {
  // no time in the URL: the dose's largest values, at 120 s, not its first time's zeros
  await open(page, '', 'field:ged@2', 'dose.zarr')
  await expect(timeSlider(page)).toHaveValue('2')
  await expect(page.locator('.time-now')).toHaveText('120 s')
  // a time the URL names is kept, the first one too
  await open(page, '&time=0', 'field:ged@0', 'dose.zarr')
  await expect(timeSlider(page)).toHaveValue('0')
})

test('a_store_opened_later_opens_where_its_image_shows_the_most', async ({ page }) => {
  await page.goto('/?budget=64')
  await page.getByLabel('Result URL').fill(`${server.url}dose.zarr`)
  await page.getByRole('button', { name: 'Open', exact: true }).click()
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@2')
  await expect(timeSlider(page)).toHaveValue('2')
})

test('playback_loops_to_the_first_time', async ({ page }) => {
  await openLong(page, 9)
  const loop = page.getByRole('button', { name: 'Loop' })
  // looping, as an FEM result plays
  await expect(loop).toHaveAttribute('aria-pressed', 'true')
  await speed(page).selectOption('10')
  await play(page).click()
  // past the last time (11) to the first, and on
  await expect
    .poll(async () => (await steps(page)).map((s) => s.time).join(','), { timeout: 20_000 })
    .toContain('10,11,0,1')
  // without the loop it stops at the last time; Play there shows the first at once, and plays on
  // from it
  await loop.click()
  await expect(loop).toHaveAttribute('aria-pressed', 'false')
  await expect(play(page)).toBeVisible({ timeout: 20_000 })
  expect(await page.evaluate(() => window.voxelEngine?.playback().playing)).toBe(false)
  await expect(timeSlider(page)).toHaveValue('11')
  const before = await stepCount(page)
  await speed(page).selectOption('0.5')
  await play(page).click()
  await expect(timeSlider(page)).toHaveValue('0')
  expect(await stepCount(page)).toBe(before)
  await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThan(before)
  expect((await steps(page)).at(before)?.time).toBe(1)
})

test('playback_at_a_speed_steps_at_its_interval', async ({ page }) => {
  await openLong(page, 0)
  // 2 a second at first, as an FEM result plays
  await expect(speed(page)).toHaveValue('2')
  await expect(speed(page).locator('option')).toHaveText(['0.5/s', '1/s', '2/s', '5/s', '10/s'])
  await speed(page).selectOption('5')
  expect(await page.evaluate(() => window.voxelEngine?.playback().speed)).toBe(5)
  await play(page).click()
  // a step on time: in the first frame at its beat (8 ms early at most), no frame before it found
  // it due with its time not there yet. The bricks of the times ahead are asked for at Play: the
  // first steps may wait for them (on a loaded machine), from the first on time on every one is
  await expect
    .poll(
      async () => {
        const all = await steps(page)
        const from = all.findIndex(onTime)
        return from < 0 ? 0 : all.length - from
      },
      { timeout: 20_000 },
    )
    .toBeGreaterThanOrEqual(7)
  const taken = await steps(page)
  expect(taken.slice(0, 7).map((s) => s.time)).toEqual([1, 2, 3, 4, 5, 6, 7])
  // on the beat, 200 ms apart: when the machine's frames come late (SwiftShader on a loaded
  // machine), a step comes with its frame and the beat stays, unless the frame is a whole
  // interval late, from which the beat starts again (no burst to catch up). The wall clock
  // between steps is the frames', which the timing gates (voxel.perf.ts) measure
  const from = taken.findIndex(onTime)
  const kept = taken.slice(from, from + 7)
  const seen = taken
    .map(
      (s) =>
        `${String(s.time)}: due ${s.due.toFixed(0)}, at ${s.at.toFixed(0)}, after ${s.after.toFixed(0)}`,
    )
    .join('; ')
  kept.forEach((s, k) => {
    expect(onTime(s), seen).toBe(true)
    const before = kept[k - 1]
    if (!before) return
    const beat = before.at - before.due > 200 ? before.at + 200 : before.due + 200
    expect(s.due, seen).toBeCloseTo(beat, 6)
  })
  // each step's time had arrived when it was drawn, and no note: the store keeps 5/s
  expect(
    await page.evaluate(() => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Time"]')
      return window.voxelEngine?.readyAt(Number(slider?.value))
    }),
  ).toBe(true)
  await expect(playNote(page)).toHaveText('')
})

test('a_store_too_slow_for_the_speed_slows_playback_and_says_so', async ({ page }) => {
  // opened at the store's own pace, then every chunk 3 s on its way: a few bricks a second, too
  // few for 10 times a second of two images even at their coarsest (opened through the slow
  // store, a loaded machine spent the test's minute before Play)
  await openLong(page, 0, 'ged,mri')
  await slowStore(page)
  await speed(page).selectOption('10')
  await play(page).click()
  // waiting first, then the rate of the last steps
  await expect(playNote(page)).toContainText('The store cannot keep 10/s', { timeout: 20_000 })
  await expect.poll(() => stepCount(page), { timeout: 60_000 }).toBeGreaterThanOrEqual(5)
  await expect(playNote(page)).toContainText('The store cannot keep 10/s: playing at')
  const taken = await steps(page)
  const gaps = taken.slice(1).map((s, k) => s.at - (taken[k]?.at ?? 0))
  // slower than the speed's 100 ms, yet every step's time there when it was drawn
  expect(gaps.reduce((a, b) => a + b, 0) / gaps.length).toBeGreaterThan(110)
  expect(
    await page.evaluate(() => {
      const steps = window.voxelEngine?.playback().steps ?? []
      return window.voxelEngine?.readyAt(steps.at(-1)?.time ?? -1)
    }),
  ).toBe(true)
  await pause(page).click()
  await expect(playNote(page)).toHaveText('')
})

/** Watches the playback note in the page each frame: every text it shows, until `notesSeen`. */
async function watchNote(page: Page): Promise<void> {
  await page.evaluate(() => {
    const seen: string[] = []
    const w = window as unknown as { notesSeen: string[]; stopNotes: boolean }
    w.notesSeen = seen
    w.stopNotes = false
    const look = () => {
      const note = window.voxelEngine?.playback().note ?? ''
      if (note && !seen.includes(note)) seen.push(note)
      if (!w.stopNotes) requestAnimationFrame(look)
    }
    requestAnimationFrame(look)
  })
}

async function notesSeen(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const w = window as unknown as { notesSeen: string[]; stopNotes: boolean }
    w.stopNotes = true
    return w.notesSeen
  })
}

/**
 * Plays once through every time of the store (it loops), until the note is gone: the bricks of
 * the times ahead are asked for at Play, and on a loaded machine the first steps may wait for
 * them, which the note rightly says of the store. After the first round every time is held: no
 * step waits for its time.
 */
async function playEveryTimeOnce(page: Page): Promise<void> {
  await play(page).click()
  await expect
    .poll(async () => (await steps(page)).some((s) => s.time === 0), { timeout: 30_000 })
    .toBe(true)
  await expect(playNote(page)).toHaveText('', { timeout: 20_000 })
}

/**
 * Every frame of the page made `ms` slower, as on SwiftShader with one CPU (CI): a step comes on
 * the first frame past its beat, late by up to a frame, its time there all along.
 */
async function slowFrames(page: Page, ms: number): Promise<void> {
  await page.evaluate((ms) => {
    const slow = () => {
      const until = performance.now() + ms
      while (performance.now() < until) {
        // the frame's work
      }
      requestAnimationFrame(slow)
    }
    requestAnimationFrame(slow)
  }, ms)
}

test('playback_after_a_hidden_page_says_nothing_of_the_store', async ({ page }) => {
  await openLong(page, 0)
  await playEveryTimeOnce(page)
  await watchNote(page)
  // slow frames: no step is late for want of its time, and no word of a slow store
  await slowFrames(page, 120)
  const playing = await stepCount(page)
  await expect.poll(() => stepCount(page)).toBeGreaterThanOrEqual(playing + 2)
  // the page hidden for 3 s (a headless page keeps its frames: hidden as a browser tells it)
  const hide = (hidden: boolean) =>
    page.evaluate((hidden) => {
      Object.defineProperty(document, 'hidden', { value: hidden, configurable: true })
      Object.defineProperty(document, 'visibilityState', {
        value: hidden ? 'hidden' : 'visible',
        configurable: true,
      })
      document.dispatchEvent(new Event('visibilitychange'))
    }, hidden)
  await hide(true)
  const before = await stepCount(page)
  await page.waitForTimeout(3000)
  expect(await stepCount(page)).toBe(before)
  await hide(false)
  // on the beat again from the return, with no word of a slow store
  await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(before + 5)
  expect(await notesSeen(page)).toEqual([])
})

test('playback_holds_while_the_time_is_dragged', async ({ page }) => {
  await openLong(page, 0)
  await playEveryTimeOnce(page)
  await watchNote(page)
  // slow frames: no step is late for want of its time, and no word of a slow store
  await slowFrames(page, 120)
  const box = await timeSlider(page).boundingBox()
  if (!box) throw new Error('no time slider')
  // held for 2 s on the middle of the times
  await page.mouse.move(box.x + 4, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 5 })
  const held = await shownTime(page)
  const before = await stepCount(page)
  await page.waitForTimeout(2000)
  expect(await stepCount(page)).toBe(before)
  expect(await shownTime(page)).toBe(held)
  await page.mouse.up()
  // played on from where it was let go, with no word of a slow store
  await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(before + 3)
  expect((await steps(page)).at(before)?.time).toBe(held + 1)
  expect(await notesSeen(page)).toEqual([])
})

test('a_time_let_go_outside_the_slider_plays_on', async ({ page }) => {
  await openLong(page, 0)
  await play(page).click()
  await expect.poll(() => stepCount(page)).toBeGreaterThanOrEqual(1)
  // pressed on the slider, let go where the slider does not hear it (another element, as a
  // release outside the window comes): the hold ends all the same
  await page.evaluate(() => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    const slider = root?.querySelector('input[aria-label="Time"]')
    slider?.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, composed: true }))
    document.body.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, composed: true }))
  })
  const before = await stepCount(page)
  await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(before + 2)
})

test('the_playback_note_moves_nothing', async ({ page }) => {
  // the note over the panels, of no room of its own
  await page.setViewportSize({ width: 1024, height: 700 })
  await slowStore(page)
  await openLong(page, 0)
  await speed(page).selectOption('10')
  const note = playNote(page)
  await expect(note).toHaveCount(1)
  await expect(note).toHaveText('')
  // empty, it stays a live region in the accessibility tree (not display: none), unseen
  await expect(note).toHaveRole('status')
  await expect(note).toBeVisible()
  await expect(note).toHaveCSS('opacity', '0')
  const layout = () =>
    page.evaluate(() => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const size = (e: Element | null | undefined) => {
        const r = e?.getBoundingClientRect()
        return [r?.x, r?.y, r?.width, r?.height]
      }
      return {
        bar: size(root?.querySelector('.time-bar')),
        canvases: [...(root?.querySelectorAll('canvas') ?? [])].map(size),
      }
    })
  const still = await layout()
  await play(page).click()
  await expect(note).toContainText('The store cannot keep 10/s', { timeout: 20_000 })
  expect(await layout()).toEqual(still)
})

test('playback_never_stalls_where_flow_and_lines_fill_a_small_atlas', async ({ page }) => {
  // the volumes of two images in the 3D view (the flow and the lines over them come with the
  // Lines bar): at 3 MiB the time shown takes most of the atlas, the next time no longer fits
  // beside it even at its coarsest; at 32 MiB it does
  for (const [budget, partial] of [
    ['32', false],
    ['3', true],
  ] as const) {
    await page.goto(
      `/?result=${encodeURIComponent(`${server.url}long.zarr`)}&budget=${budget}` +
        '&time=0&view=3d&mode=volume&vars=ged,cells.ged',
    )
    await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
    await expect
      .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.loading ?? 1), {
        timeout: 30_000,
      })
      .toBe(0)
    await play(page).click()
    await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(4)
    const note = await page.evaluate(() => window.voxelEngine?.playback().note ?? '')
    // (a loaded machine may slow it, and that note is a true one: not the atlas's)
    if (partial) expect(note).toContain('The GPU budget holds the next times only in part')
    else expect(note).not.toContain('GPU budget')
  }
})

test('play_keeps_the_picture_until_the_first_step', async ({ page }) => {
  // two volumes in an atlas of 16 MiB (10 bricks at rest): playback's plan draws a level coarser
  // than at rest, as the next time at rest's 8 bricks have no room beside the time shown, its 2
  // a level coarser do (where not even those had, the time shown would give way at once: the
  // test below)
  await page.goto(
    `/?result=${encodeURIComponent(`${server.url}long.zarr`)}&budget=16` +
      '&time=0&view=3d&mode=volume&vars=ged,cells.ged',
  )
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@0 cells:ged@0')
  await speed(page).selectOption('0.5')
  expect(await page.evaluate(() => window.voxelEngine?.playback().coarser)).toBe(0)
  await play(page).click()
  // the first step 2 s away: the time shown drawn as at rest meanwhile
  for (let k = 0; k < 5; k++) {
    expect(await page.evaluate(() => window.voxelEngine?.playback().coarser)).toBe(0)
    expect(await stepCount(page)).toBe(0)
    await page.waitForTimeout(200)
  }
  // from the first step on, at the plan's level
  await expect.poll(() => stepCount(page), { timeout: 20_000 }).toBeGreaterThanOrEqual(1)
  expect(await page.evaluate(() => window.voxelEngine?.playback().coarser)).toBeGreaterThan(0)
})

/**
 * Opens `deep.zarr` at its first time, four z slices in an atlas of 40 MiB (36 bricks with room to
 * turn over): at rest the time shown wants 48 bricks (held in part); playing, the time shown a
 * level coarser (16) leaves the next time room for its 16 at that level too.
 */
async function openDeep(page: Page): Promise<void> {
  await page.goto(
    `/?result=${encodeURIComponent(`${server.url}deep.zarr`)}&budget=40` +
      '&time=0&vars=ged,cells.ged,ged_bile,mri',
  )
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await expect(page.locator(CANVAS)).toHaveCount(4)
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.loading ?? 1), {
      timeout: 30_000,
    })
    .toBe(0)
}

/**
 * The next `n` steps playback takes, each checked in the frame it is seen in: the times stepped to
 * whose bricks had not all arrived at playback's level, and those of which a panel's bricks were
 * left out of the atlas (drawn in part), and the notes of the budget said meanwhile.
 */
async function nextSteps(
  page: Page,
  n: number,
): Promise<{ early: number[]; cut: number[]; budget: string[] }> {
  return page.evaluate(async (n) => {
    const v = window.voxelEngine
    if (!v) throw new Error('no engine')
    const seen: number[] = []
    const early: number[] = []
    const cut: number[] = []
    const budget = new Set<string>()
    let last = v.time()
    const end = performance.now() + 20_000
    while (seen.length < n && performance.now() < end) {
      await new Promise((done) => requestAnimationFrame(done))
      const note = v.playback().note
      if (note.includes('GPU budget')) budget.add(note)
      const t = v.time()
      if (t === last) continue
      last = t
      seen.push(t)
      if (!v.readyAt(t)) early.push(t)
      if ([0, 1, 2, 3].some((i) => v.cutOf(i) > 0)) cut.push(t)
    }
    if (seen.length < n) throw new Error(`${String(seen.length)} steps in 20 s`)
    return { early, cut, budget: [...budget] }
  }, n)
}

test('a_flat_store_opens_as_a_2d_result_on_its_one_layer', async ({ page }) => {
  // a 2D lobule's store (`flatAxis`: one voxel thick along z) is a 2D result: its slice through
  // its one layer, no 3D view; drawn without a note, its tissue in the middle of the picture
  await open(page, '', 'field:S@1', 'flat.zarr')
  await expect(page.getByRole('radio', { name: '3D view' })).toHaveCount(0)
  await expect(page.locator('.stage-notice')).toHaveCount(0)
  const png = await shot(page)
  const background = pixel(png, [1, 1])
  const middle = pixel(png, [png.width / 2, png.height / 2])
  expect(Math.max(...middle.map((c, k) => Math.abs(c - (background[k] ?? 0))))).toBeGreaterThan(16)
})

test('a_store_flat_along_x_says_why_its_volume_draws_nothing', async ({ page }) => {
  // one voxel thick along x: a 3D result, whose volume and iso-surfaces cannot draw it
  await open(page, '&view=3d&mode=volume', 'field:ged@2', 'flat-x.zarr')
  const says = (what: string) =>
    `${what} more than one layer, and this store is one voxel thick along x: the slice view shows it.`
  await expect(page.locator('.stage-notice')).toContainText(says('The volume view needs'))
  await page.getByLabel('3D mode').selectOption('iso')
  await expect(page.locator('.stage-notice')).toContainText(says('Iso-surfaces need'))
})

test('a_panel_the_atlas_holds_in_part_at_rest_says_so', async ({ page }) => {
  // four slices of level 0 in an atlas of 40 MiB: some panels drawn coarser in part, said as
  // playback says it of the times it plays; playing, playback's note says it instead
  const said = page.locator('.stage-notice', { hasText: HELD_IN_PART })
  await openDeep(page)
  const cut = await page.evaluate(() => [0, 1, 2, 3].map((i) => window.voxelEngine?.cutOf(i) ?? 0))
  expect(cut.some((n) => n > 0)).toBe(true)
  const labels = await page.locator('.view-panel-label').allTextContents()
  // the variables by name, without their units
  const named = labels.filter((_, i) => (cut[i] ?? 0) > 0).map((l) => l.replace(/ \(.*\)$/, ''))
  await expect(said).toHaveText(
    named.length === labels.length ? HELD_IN_PART : `${named.join(', ')}: ${HELD_IN_PART}`,
  )
  await play(page).click()
  await expect(said).toHaveCount(0)
  await pause(page).click()
  await expect(said).toHaveCount(1)
  // an atlas which holds the four slices says nothing
  await page.goto(
    `/?result=${encodeURIComponent(`${server.url}deep.zarr`)}&budget=256` +
      '&time=0&vars=ged,cells.ged,ged_bile,mri',
  )
  await settled(page, 'field:ged@0 cells:ged@0 field:ged_bile@0 imaging:mri@0')
  await expect(page.locator('.stage-notice')).toHaveCount(0)
})

test('a_time_shown_that_fills_the_atlas_gives_way_to_playback', async ({ page }) => {
  // on play the time shown gives way to the least level at which the next time fits beside it
  // (level 1 of 0 to 2, not the coarsest), so the next time loads whole, the first steps wait for
  // it, and the plan holds from Play on (no note of the budget)
  await openDeep(page)
  await play(page).click()
  expect(await page.evaluate(() => window.voxelEngine?.playback().coarser)).toBe(1)
  expect(await nextSteps(page, 3)).toEqual({ early: [], cut: [], budget: [] })
})

test('every_step_shows_its_time_whole_after_a_new_speed_and_a_time_picked', async ({ page }) => {
  // a step only to a time whose bricks have arrived at playback's level, none left out: after a
  // new speed (a new plan) and a time the user picks while playing (shown at the plan's level)
  await openDeep(page)
  await play(page).click()
  const whole = { early: [], cut: [], budget: [] }
  expect(await nextSteps(page, 2)).toEqual(whole)
  await speed(page).selectOption('5')
  expect(await nextSteps(page, 3)).toEqual(whole)
  await page.evaluate(() => window.voxelEngine?.setTime(1))
  expect(await nextSteps(page, 3)).toEqual(whole)
})

test('playback_colours_the_tubes_of_the_times_ahead_before_their_steps', async ({ page }) => {
  // the tubes' colours of each time ahead worked out while the page is idle: a step sets them
  // ready made instead of working them out in its frame
  await page.goto(
    `/?result=${encodeURIComponent(`${server.url}long.zarr`)}&budget=64` +
      '&time=0&view=3d&mode=volume&vars=ged',
  )
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@0')
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.tubes ?? 0), { timeout: 30_000 })
    .toBeGreaterThan(0)
  expect(await page.evaluate(() => window.voxelEngine?.stats()?.coloursReady)).toBe(0)
  await speed(page).selectOption('1')
  await play(page).click()
  await expect.poll(() => stepCount(page), { timeout: 30_000 }).toBeGreaterThanOrEqual(4)
  // the first step may come before the page was idle; the later ones find theirs made
  expect(
    await page.evaluate(() => window.voxelEngine?.stats()?.coloursReady),
  ).toBeGreaterThanOrEqual(2)
})

test('a_panel_added_while_playing_is_waited_for', async ({ page }) => {
  await openLong(page, 0)
  // the new panel's image 3 s on its way
  await page.route(/long\.zarr\/fields\/mri\/.*\/c\//, async (route) => {
    await new Promise((done) => setTimeout(done, 3000))
    await route.continue()
  })
  await play(page).click()
  await expect.poll(() => stepCount(page)).toBeGreaterThanOrEqual(1)
  await page.getByRole('button', { name: 'Add variable' }).click()
  await page.getByRole('menuitem', { name: 'mri' }).click()
  await expect(page.locator(CANVAS)).toHaveCount(2)
  // the next time is not there for the panel just added: playback waits for it
  const at = await shownTime(page)
  expect(await page.evaluate((t) => window.voxelEngine?.readyAt(t + 1), at)).toBe(false)
  const before = await stepCount(page)
  await page.waitForTimeout(1500)
  expect(await stepCount(page)).toBeLessThanOrEqual(before + 1)
  // and plays on once it has arrived
  await expect.poll(() => stepCount(page), { timeout: 30_000 }).toBeGreaterThan(before + 2)
})

test('a_store_with_an_image_written_at_one_time_offers_every_time', async ({ page }) => {
  // the store is written whole: its three times, though `early` is written at the first alone
  await open(page, '&vars=early,ged&time=0', 'field:early@0 field:ged@0', 'gap.zarr')
  await expect(timeSlider(page)).toHaveAttribute('max', '2')
  // nothing more to look for: no refresh offered
  await expect(page.locator('.state .status')).toHaveText('3 times')
  await expect(page.locator('.state button')).toHaveCount(0)
  await page.evaluate(() => window.voxelEngine?.setTime(1))
  await settled(page, 'field:early@1 field:ged@1')
  await expect(timeSlider(page)).toHaveAttribute('aria-valuetext', '60 s')
  // `early` at a time it is not written at: nothing of the first time's values
  const blank = await shot(page, 0)
  await page.evaluate(() => window.voxelEngine?.setTime(0))
  await settled(page, 'field:early@0 field:ged@0')
  const drawn = await shot(page, 0)
  const centre: [number, number] = [blank.width / 2, blank.height / 2]
  expect(pixel(blank, centre)).not.toEqual(pixel(drawn, centre))
})

test('the_time_bar_reads_as_it_shows', async ({ page }) => {
  await openLong(page, 3)
  // Play's state is its name alone (no pressed state beside it); the slider reads in seconds
  await expect(play(page)).not.toHaveAttribute('aria-pressed')
  await expect(timeSlider(page)).toHaveAttribute('aria-valuetext', '30 s')
  await play(page).click()
  await expect(pause(page)).not.toHaveAttribute('aria-pressed')
})

test('stepping_through_many_times_keeps_the_tables_bounded', async ({ page }) => {
  await openLong(page, 0)
  for (let t = 1; t < 12; t++) {
    await page.evaluate((t) => window.voxelEngine?.setTime(t), t)
    await expect
      .poll(() => page.evaluate((t) => window.voxelEngine?.shownAt(t), t), { timeout: 30_000 })
      .toBe(true)
  }
  // the tables of the times no longer shown are dropped after about 2 s of frames
  await expect
    .poll(() => page.evaluate(() => window.voxelEngine?.stats()?.tables ?? 99), {
      timeout: 30_000,
    })
    .toBeLessThanOrEqual(3)
})

// The colour scale of a voxel panel: linear or log by default as a sample of its values (the
// coarsest bricks of the time it opens at) has it, decided before the first picture; the log
// switch of its legend on a range from 0 starts at the bulk's low.

/** The legend of the first panel and its log switch. */
const legend = (page: Page): Locator => page.locator('.legend').first()
const logSwitch = (page: Page): Locator =>
  legend(page).getByRole('checkbox', { name: 'Log scale of ged' })

test('a_field_whose_least_voxel_is_far_below_its_bulk_opens_on_a_linear_range', async ({
  page,
}) => {
  // the stored ranges' lows are each time's least voxel: the sample of the values decides, its
  // bulk within a decade: linear, not log from the least voxel up (every panel solid yellow)
  await open(page, '&view=3d&mode=iso', 'field:ged@0', 'remote.zarr')
  await expect(viewer(page)).toHaveAttribute('data-drawn-scale', 'linear')
  await expect(logSwitch(page)).not.toBeChecked()
  // from the zero a voxel's few molecules are, to the bulk's top
  await expect(legend(page)).toHaveAttribute('data-lo', '0')
  expect(Number(await legend(page).getAttribute('data-hi'))).toBeCloseTo(0.495, 6)
  await expect(legend(page).locator('.tick-lo')).toHaveText('0.00 mM')
  await expect(legend(page).locator('.tick-hi')).toHaveText('0.495 mM')
  // the iso values where the values are, not evenly from 1e-40
  const levels = await legend(page)
    .locator('.iso-body input')
    .evaluateAll((inputs) => inputs.map((i) => Number((i as HTMLInputElement).value)))
  expect(levels).toHaveLength(3)
  for (const v of levels) {
    expect(v).toBeGreaterThan(0.1)
    expect(v).toBeLessThan(0.5)
  }
})

test('a_range_that_turns_log_with_its_sample_is_log_from_the_first_picture', async ({ page }) => {
  // the sample's bricks (the coarsest) arrive after one of the panel's finer ones: the panel waits
  // for them (at most 0.7 s), so its first picture is in the log range it keeps, not linear and log
  // after it. Every scale drawn is seen, from the page's first frame on.
  fineAnswered = new Promise((done) => (answerFine = done))
  await page.addInitScript(() => {
    const seen: boolean[] = []
    ;(window as unknown as { scalesSeen: boolean[] }).scalesSeen = seen
    const look = () => {
      const log = window.voxelEngine?.drawnLog(0)
      if (log !== undefined && seen.at(-1) !== log) seen.push(log)
      requestAnimationFrame(look)
    }
    requestAnimationFrame(look)
  })
  await page.goto(`/?result=${encodeURIComponent(`${sampled.url}decades.zarr`)}&budget=64&time=0`)
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@0')
  await expect(viewer(page)).toHaveAttribute('data-drawn-scale', 'log')
  // the frame which drew it seen too (the look runs on the frame after a draw)
  const scalesSeen = () =>
    page.evaluate(() => (window as unknown as { scalesSeen: boolean[] }).scalesSeen)
  await expect.poll(async () => (await scalesSeen()).length).toBeGreaterThan(0)
  expect(await scalesSeen()).toEqual([true])
  await expect(logSwitch(page)).toBeChecked()
  await expect(legend(page).locator('.note')).toContainText('log')
})

test('a_voxel_log_range_is_the_same_whichever_time_the_session_opened_at', async ({ page }) => {
  // the bulk's low end comes from the sample of the last time written (2: three times the values
  // of time 0), not of the time the session opened at
  const lows: number[] = []
  for (const t of [0, 2]) {
    await open(page, `&time=${String(60 * t)}`, `field:ged@${String(t)}`, 'growing.zarr')
    await expect(legend(page)).toHaveAttribute('data-lo', '0')
    await logSwitch(page).check()
    await expect(viewer(page)).toHaveAttribute('data-drawn-scale', 'log')
    await expect(viewer(page)).toHaveAttribute('data-busy', 'false')
    await expect(legend(page).locator('.note')).toHaveText(
      "Range of all 3 times, log from the bulk's low end",
    )
    lows.push((await page.evaluate(() => window.voxelEngine?.rangeOf(0)))?.[0] ?? NaN)
  }
  expect(lows[1]).toBe(lows[0])
  // the coarsest level's 1st percentile at time 2: 3 (0.1 + 0.005 x) near x = 0
  expect(lows[0]).toBeGreaterThan(0.29)
  expect(lows[0]).toBeLessThan(0.33)
})

test('the_sample_of_the_last_time_is_read_with_the_first_bricks_shown', async ({ page }) => {
  // deep.zarr: 3 levels, 6 times; opened at the first, its sample is of the last (index 5). The
  // panel waits for it (at most 0.7 s), so it is among the first bricks asked for, not behind
  // the picture's own and the next time's: with no brick answered yet, it is asked for
  let release = () => undefined as unknown
  deepHeld = new Promise((done) => (release = done))
  const asked: string[] = []
  page.on('request', (r) => {
    const path = r.url().split('deep.zarr')[1]
    if (path?.includes('/c/')) asked.push(path)
  })
  try {
    await page.goto(`/?result=${encodeURIComponent(`${sampled.url}deep.zarr`)}&budget=64&time=0`)
    await expect
      .poll(() => asked.some((p) => p.startsWith('/fields/ged/2/c/5/')), { timeout: 15_000 })
      .toBe(true)
  } finally {
    release()
  }
  await expect(viewer(page)).toHaveAttribute('data-state', 'ready', { timeout: 30_000 })
  await settled(page, 'field:ged@0')
})

test('log_ticked_on_a_range_from_0_starts_at_the_bulk_s_low', async ({ page }) => {
  // the linear default of remote.zarr from 0: log from 0 would draw every voxel at the top, the
  // panel solid; its low is the sample's 1st percentile instead
  await open(page, '', 'field:ged@0', 'remote.zarr')
  await expect(legend(page)).toHaveAttribute('data-lo', '0')
  await logSwitch(page).check()
  await expect(viewer(page)).toHaveAttribute('data-drawn-scale', 'log')
  await expect(viewer(page)).toHaveAttribute('data-busy', 'false')
  await expect(legend(page).locator('.note')).toContainText('log')
  const range = await page.evaluate(() => window.voxelEngine?.rangeOf(0))
  expect(range?.[0]).toBeGreaterThan(0.09)
  expect(range?.[0]).toBeLessThan(0.2)
  expect(Number(await legend(page).getAttribute('data-lo'))).toBe(range?.[0])
})

// The side panel of a voxel store, as the FEM viewer's: a colour bar per variable with the range
// modes, the information of each image, the totals over time and the record of the run.

test('each_voxel_variable_has_a_colour_bar_with_the_fem_range_modes', async ({ page }) => {
  await open(page, '&vars=ged,cells.ged&time=0', 'field:ged@0 cells:ged@0')
  await expect(page.locator('.legend')).toHaveCount(2)
  await expect(page.locator('.legend .bar')).toHaveCount(2)
  const mode = page.getByLabel('Range of ged', { exact: true })
  await expect(mode.locator('option')).toHaveText(['Auto, this time', 'Auto, all times', 'Fixed'])
  // this time: the finest level's range at t 0 (1 to 1 + 127 + 3 * 63 + 7 * 7); all times: to t 2
  await mode.selectOption('time')
  await expect(page.locator('.legend').first()).toHaveAttribute('data-hi', '366')
  await mode.selectOption('all')
  await expect(page.locator('.legend').first()).toHaveAttribute('data-hi', '566')
  await page.getByLabel('Range minimum of ged').fill('0')
  await page.getByLabel('Range maximum of ged').fill('500')
  await page.getByLabel('Range maximum of ged').press('Enter')
  await expect(mode).toHaveValue('fixed')
  await expect(viewer(page)).toHaveAttribute('data-drawn-range', /^0,500 /)
  // the other panel's legend keeps its own mode and range: cells.ged's values are ged's, over all
  // times (566), not ged's Fixed 500
  await expect(
    page.locator('.legend').nth(1).locator('select[aria-label^="Range of"]'),
  ).toHaveValue('all')
  await expect(page.locator('.legend').nth(1)).toHaveAttribute('data-hi', '566')
})

test('a_steady_voxel_property_offers_auto_and_fixed', async ({ page }) => {
  await open(page, '&vars=pressure&time=0', 'flow:pressure')
  const mode = page.getByLabel('Range of pressure', { exact: true })
  await expect(mode.locator('option')).toHaveText(['Auto', 'Fixed'])
  // its one range, from its finest level: 400 to 400 + 127
  await expect(page.locator('.legend')).toHaveAttribute('data-lo', '400')
  await expect(page.locator('.legend')).toHaveAttribute('data-hi', '527')
  await mode.selectOption('fixed')
  await page.getByLabel('Range minimum of pressure').fill('300')
  await page.getByLabel('Range maximum of pressure').fill('600')
  await page.getByLabel('Range maximum of pressure').press('Enter')
  await expect(viewer(page)).toHaveAttribute('data-drawn-range', '300,600')
})

test('the_totals_plot_shows_a_time_course', async ({ page }) => {
  await open(page, '', 'field:ged@2', 'totals.zarr')
  const totals = page.locator('.totals-plot')
  await expect(totals.getByRole('heading', { name: 'Totals over time' })).toBeVisible()
  await totals.getByRole('button', { name: 'Choose' }).click()
  await expect(totals.locator('.totals-choice input')).toHaveCount(2)
  // the store has no amount of a field: its first total, over the totals' own five times
  const line = totals.locator('.line[data-total="ged_bile.outflow.B_root"]')
  await expect(line).toHaveCount(1)
  await expect(line.locator('.point')).toHaveCount(5)
  // the amount in mol with an SI prefix, not 2.03e13 mM µm³
  await expect(totals.locator('.lane-name')).toHaveText('Amounts (µmol)')
  await expect(totals.locator('.total-value')).toHaveText('20.3\u00a0µmol')
  // the time shown, 120 s, is the totals' fifth time; at 60 s their third
  await expect(line.locator('.current')).toHaveAttribute('data-t', '4')
  await timeSlider(page).focus()
  await page.keyboard.press('ArrowLeft')
  await settled(page, 'field:ged@1')
  await expect(line.locator('.current')).toHaveAttribute('data-t', '2')
  await expect(totals.locator('.total-value')).toHaveText('10.0\u00a0µmol')
  // at the first time none has come out yet: a zero in the lane's µmol, not the bare mol
  await page.keyboard.press('Home')
  await settled(page, 'field:ged@0')
  await expect(totals.locator('.total-value')).toHaveText('0.00\u00a0µmol')
})

test('a_store_still_written_shows_its_totals_once_it_is_whole', async ({ page }) => {
  // the engine writes the totals once, at its end: a store at its first two times has none, and
  // asks for none (each request a 404 the browser logs, which afterEach fails on)
  const whole = fixture([80, 70, 30])
  const written = (times: number): VoxelFixture => ({
    ...whole,
    fields: whole.fields.map((f) => ({ ...f, written: (_level: number, t: number) => t < times })),
  })
  const writing = written(2)
  delete writing.totals
  await fixtureVoxel(join(dir, 'writing.zarr'), writing)
  await open(page, '&time=60', 'field:ged@1', 'writing.zarr')
  await expect(page.locator('.state .status')).toHaveText('2 of 3 times written')
  await page.locator('.state').getByRole('button', { name: 'Refresh' }).click()
  await expect(page.locator('.state .status')).toHaveText('2 of 3 times written')
  await expect(page.getByRole('heading', { name: 'Totals over time' })).toHaveCount(0)
  // every time written, the totals with them: the store is whole and its totals are read
  // written aside and moved in at once: a look while it is written finds the store whole or not
  await fixtureVoxel(join(dir, 'writing-next.zarr'), written(3))
  await rm(join(dir, 'writing-old.zarr'), { recursive: true, force: true })
  await rename(join(dir, 'writing.zarr'), join(dir, 'writing-old.zarr'))
  await rename(join(dir, 'writing-next.zarr'), join(dir, 'writing.zarr'))
  // the viewer looks again by itself every few seconds
  await expect(page.locator('.state .status')).toHaveText('3 times', { timeout: 15_000 })
  await expect(page.getByRole('heading', { name: 'Totals over time' })).toBeVisible()
})

test('the_about_panel_shows_the_run_s_record', async ({ page }) => {
  await open(page, '', 'field:ged@2', 'recorded.zarr')
  const button = page.getByRole('button', { name: 'About this run' })
  // a button which opens a dialog: no disclosure's triangle, which promises an expand in place
  expect(await button.evaluate((b) => getComputedStyle(b, '::before').content)).toBe('none')
  await button.click()
  const about = page.getByRole('dialog', { name: 'About this run' })
  await expect(about).toBeVisible()
  // the store's name, its URL in its tooltip
  await expect(about.locator('.store-name')).toHaveAttribute('title', `${server.url}recorded.zarr`)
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
  await open(page, '&vars=mri,ged&time=0', 'imaging:mri@0 field:ged@0', 'recorded.zarr')
  // the legend's units are the description's (the arrays have none): ged's mM, none for the MRI
  // signal
  await expect(page.locator('.legend .heading')).toHaveText(['mri', 'ged (mM)'])
  await page.getByRole('button', { name: 'about mri' }).click()
  const info = page.getByRole('dialog', { name: 'about mri' })
  await expect(info).toBeVisible()
  await expect(info.locator('.long-name')).toHaveText(MRI_INFO.long_name)
  await expect(info.locator('.description')).toHaveText(MRI_INFO.description)
  await expect(info.locator('.level')).toHaveText('Made at level 1 of the pyramid.')
  await expect(info.locator('[data-input]')).toHaveText([
    'ged in blood: agent concentration',
    'cells.ged in cells: agent concentration',
    'ged_bile in bile: agent concentration',
  ])
  // every image's name alike, in the text's font: none in code font (`cells.ged` and `ged_bile`
  // read as code beside a `ged` that did not)
  await expect(info.locator('code')).toHaveCount(0)
  const fonts = await info.evaluate((dialog) => {
    const font = (e: Element): string => getComputedStyle(e).fontFamily
    return {
      text: font(dialog.querySelector('.description') ?? dialog),
      names: [...dialog.querySelectorAll('.image-name, [data-input] .name')].map(font),
    }
  })
  expect(fonts.names).toHaveLength(4)
  expect(new Set(fonts.names)).toEqual(new Set([fonts.text]))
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
  await open(page, '', 'field:ged@2', 'a.zarr')
  await page.getByRole('button', { name: 'About this run' }).click()
  const about = page.getByRole('dialog', { name: 'About this run' })
  await expect(about).toContainText('Not recorded')
  await expect(about.locator('section')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'about ged' }).click()
  await expect(page.getByRole('dialog', { name: 'about ged' })).toContainText('Not recorded')
  // the legend keeps the units of the store's arrays
  await expect(page.locator('.legend .heading')).toHaveText('ged (mM)')
})

test('a_damaged_section_of_the_record_says_not_recorded_and_the_others_show', async ({ page }) => {
  await open(page, '', 'field:ged@2', 'damaged.zarr')
  await page.getByRole('button', { name: 'About this run' }).click()
  const about = page.getByRole('dialog', { name: 'About this run' })
  await expect(about.locator('[data-section="Composition"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Engine"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Voxels"] dd').first()).toHaveText(
    '168\u202f000 (80 \u00d7 70 \u00d7 30)',
  )
  await expect(about.locator('[data-section="Run"] dt')).not.toHaveCount(0)
  await expect(about.locator('.section-missing')).toHaveCount(2)
})

test('the_info_opens_and_closes_from_the_keyboard', async ({ page }) => {
  await open(page, '', 'field:ged@2', 'recorded.zarr')
  const button = page.getByRole('button', { name: 'about ged' })
  const info = page.getByRole('dialog', { name: 'about ged' })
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
