// The shell of the viewer on 3D results in Chromium with WebGPU (SwiftShader): the app page on
// the Kuhn box of the 3D fixture (n = 8) and on the tiny 3D lobule of `voxstrata run`
// (global-setup.ts), driven as a user does, and checked against the store's values at the points
// of the slice, which the tests know or interpolate themselves; a slab whose slice outgrows the
// slots of its slicer, shared by two panels; a turned box whose plane at a bound cuts nothing.
// And a 2D result in the same viewer: no slice controls, the same pixels.
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  BOX3D_TAGS,
  box3dCells,
  box3dField,
  box3dMesh,
  FIXTURE_CELL_VALUE,
  fixtureBox3d,
  fixtureGrid,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import {
  corners,
  defaultOrbit,
  eye,
  parseOrbit,
  project,
  type Orbit,
  type Vec3,
} from '../src/gpu3d/orbit'
import { HEADLIGHT, tagColour } from '../src/gpu/style'
import { View } from '../src/gpu/view'
import { vertexAverage } from '../src/gpu3d/average'
import { gridFor, TARGET_MARGIN, VOLUME_BUDGET, volumeBytes } from '../src/gpu3d/resample'
import { tetLocator } from '../src/slice/locate3d'
import { distinctDigits, formatQuantity } from '../src/ui/format'
import { autoLevels, DEFAULT_ISO, levelText } from '../src/ui/iso'
import { keptBox } from '../src/ui/view3d'
import { box3, onPlane, planeBounds, toPicture, type Axis, type Box3 } from '../src/slice/plane'
import { sliceTets } from '../src/slice/slice'
import type { Mesh } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'
import { FIRST_FRAMES_TIMEOUT } from './first-load'
import { REST_FRAME_TIMEOUT } from './rest-frame'
import { LOBULE3D_RUN_ENV, LOBULE3D_TIMES } from './global-setup'

const CANVAS = '.mesh-view canvas'
const BOX_N = 8
const TIMES = [0, 60, 120, 180]
const BOX = box3dMesh(BOX_N)
const BOX_BOUNDS = box3(BOX.vertices)
/** A slab of 64 x 64 x 1 cubes: its slice between the layers cuts all 24,576 tetrahedra, more
 * than the slots its slicer starts with (8 N^(2/3) = 6,760). */
const SLAB = { n: 64, nz: 1 }
const SLAB_BOUNDS = box3(box3dMesh(SLAB.n, SLAB.nz).vertices)

let dir: string
let server: Served
let boxUrl: string
let gridUrl: string
let slabUrl: string
let turnedUrl: string
let blockUrl: string
let solidUrl: string
let hollowUrl: string
/** The box with one hot cell (10, the others 0), near its centre. */
let hotUrl: string
/** The box whose fields are uniform at each time: 0, then 1. */
let lowUrl: string
/** The box whose S runs from 1 at x = 0 to 1000 at its far side, linear in x. */
let decadesUrl: string
const decades = (x: number) => 1 + (999 * x) / 600
/**
 * The box whose S is uniform at t = 0 (0.5, as a solver's: but for its last digit at x > 300),
 * and `box3dField` after.
 */
let stillUrl: string
/** S of the box of `stillUrl`. */
const still = (id: string, x: number, y: number, z: number, t: number) =>
  id === 'S' && t === 0 ? 0.5 + (x > 300 ? 2.5e-16 : 0) : box3dField(id, x, y, z, t)
/** The tetrahedron of the hot cell: the one whose centroid is nearest the box's centre. */
const HOT = (() => {
  let [best, distance] = [0, Infinity]
  for (let c = 0; c < BOX.centroids.length / 3; c++) {
    const [x = 0, y = 0, z = 0] = BOX.centroids.subarray(3 * c, 3 * c + 3)
    const d = Math.hypot(x - 300, y - 300, z - 300)
    if (d < distance) [best, distance] = [c, d]
  }
  return best
})()

/** A block of 100,000 x 100,000 x 20,000 um, of the tree block's size, in cubes of 20,000 um. */
const BLOCK = { n: 5, nz: 1, side: 100_000 }
/** The block in cubes of 2,500 um, whole, and with a cavity under its top layer of cubes. */
const LAYERED = { n: 40, nz: 8, side: 100_000 }
const CAVITY: { from: [number, number, number]; to: [number, number, number] } = {
  from: [10, 10, 6],
  to: [30, 30, 7],
}

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-shell3d-'))
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: TIMES, written: TIMES.length })
  await writeFixtureResult(join(dir, 'grid'), { ...fixtureGrid(), times: [0, 60], written: 2 })
  await fixtureBox3d(join(dir, 'slab'), { ...SLAB, times: [0], written: 1 })
  // turned by 45 degrees: the lowest x is a vertical edge
  await fixtureBox3d(join(dir, 'turned'), { n: 4, turn: Math.PI / 4, times: [0], written: 1 })
  server = await serve(dir)
  boxUrl = `${server.url}box/result.zarr`
  gridUrl = `${server.url}grid/result.zarr`
  slabUrl = `${server.url}slab/result.zarr`
  turnedUrl = `${server.url}turned/result.zarr`
  await fixtureBox3d(join(dir, 'block1e5'), { ...BLOCK, times: [0, 60], written: 2 })
  await fixtureBox3d(join(dir, 'solid1e5'), { ...LAYERED, times: [0], written: 1 })
  await fixtureBox3d(join(dir, 'hollow1e5'), { ...LAYERED, hollow: CAVITY, times: [0], written: 1 })
  blockUrl = `${server.url}block1e5/result.zarr`
  solidUrl = `${server.url}solid1e5/result.zarr`
  hollowUrl = `${server.url}hollow1e5/result.zarr`
  await fixtureBox3d(join(dir, 'hot'), {
    n: BOX_N,
    times: [0],
    written: 1,
    cellValue: (c) => (c === HOT ? 10 : 0),
  })
  hotUrl = `${server.url}hot/result.zarr`
  // uniform at each time: 0 at the first, 1 at the second
  await fixtureBox3d(join(dir, 'low'), {
    n: BOX_N,
    times: [0, 60],
    written: 2,
    field: (_id, _x, _y, _z, t) => t,
  })
  lowUrl = `${server.url}low/result.zarr`
  await fixtureBox3d(join(dir, 'decades'), {
    n: BOX_N,
    times: [0],
    written: 1,
    field: (id, x, y, z, t) => (id === 'S' ? decades(x) : box3dField(id, x, y, z, t)),
  })
  decadesUrl = `${server.url}decades/result.zarr`
  await fixtureBox3d(join(dir, 'still'), {
    n: BOX_N,
    times: TIMES,
    written: TIMES.length,
    field: still,
  })
  stillUrl = `${server.url}still/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test.
let errors: string[] = []
test.beforeEach(async ({ page }) => {
  errors = []
  await page.addInitScript(() => {
    addEventListener('error', (event) => {
      console.error(`window error: ${event.message}`)
    })
  })
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

/**
 * Opens the app on `store` with `query` (`&slice=...`), and waits for the panels of `layers` at
 * time `t` on the slice `slice`.
 */
async function open(
  page: Page,
  store: string,
  query = '',
  slice = 'z:300',
  layers = ['field:S'],
): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(store)}${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page, layers, 0, slice, 20_000)
}

/** Waits until the panels show `layers` at time `t` on `slice`, and nothing loads. */
async function drawn(
  page: Page,
  layers: string[],
  t: number,
  slice: string,
  timeout?: number,
): Promise<void> {
  const viewer = page.locator('.viewer')
  const options = timeout === undefined ? {} : { timeout }
  await expect(viewer).toHaveAttribute(
    'data-drawn',
    layers.map((layer) => `${layer}@${String(t)}`).join(' '),
    options,
  )
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    layers.map(() => slice).join(' '),
    options,
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false', options)
}

async function shot(page: Page, panel = 0): Promise<PNG> {
  return PNG.sync.read(await page.locator(CANVAS).nth(panel).screenshot({ animations: 'disabled' }))
}

/**
 * The page point of the plane's point `uw` (um, its axes' coordinates) in panel `panel`, from the
 * fitted view: its picture (z upwards on x and y).
 */
async function pagePoint(
  page: Page,
  uw: [number, number],
  axis: Axis,
  box: Box3 = BOX_BOUNDS,
  panel = 0,
): Promise<[number, number]> {
  const rect = await page.locator(CANVAS).nth(panel).boundingBox()
  if (!rect) throw new Error('no canvas')
  const view = new View()
  view.setSize({ width: rect.width, height: rect.height, dpr: 1 })
  view.setBounds(planeBounds(box, axis))
  const [x, y] = view.toPx(toPicture(uw, axis))
  return [rect.x + x, rect.y + y]
}

function relative1e6(actual: number, expected: number): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-6 * Math.abs(expected))
}

const axisButton = (page: Page, name: string) => page.getByRole('radio', { name })
const sliceSlider = (page: Page) => page.getByRole('slider', { name: 'Slice position' })
const sliceField = (page: Page) => page.getByLabel('Slice position, µm')
const sliceParam = (page: Page) => new URL(page.url()).searchParams.get('slice')
const probe = (page: Page) => page.locator('.probe-cursor').first()

/** Whether two pictures differ. */
const differ = (a: PNG, b: PNG) => !a.data.equals(b.data)

/** The share of the pixels of `png` which are not the stage's background (its top left). */
function covered(png: PNG): number {
  const bg = png.data.subarray(0, 3).join()
  let n = 0
  for (let k = 0; k < png.data.length; k += 4) {
    if (png.data.subarray(k, k + 3).join() !== bg) n++
  }
  return n / (png.width * png.height)
}

test.describe('the shell on a 3D store', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('opens_on_z_at_mid_height', async ({ page }) => {
    await open(page, boxUrl)
    await expect(page.getByRole('group', { name: 'Slice' })).toBeVisible()
    await expect(axisButton(page, 'z')).toHaveAttribute('aria-checked', 'true')
    await expect(axisButton(page, 'x')).toHaveAttribute('aria-checked', 'false')
    await expect(sliceField(page)).toHaveValue('300')
    await expect(sliceSlider(page)).toHaveAttribute('aria-valuetext', 'z 300.0 µm')
    await expect(page.locator(CANVAS)).toHaveAttribute(
      'aria-label',
      /^S on the slice z = 300\.0 µm at /,
    )
    // the square of the box fills the stage's narrower side
    expect(covered(await shot(page))).toBeGreaterThan(0.5)
    // the slice given by none leaves the address as it was
    expect(sliceParam(page)).toBeNull()
  })

  test('axes_and_slider_change_the_picture', async ({ page }) => {
    await open(page, boxUrl)
    const z = await shot(page)
    await axisButton(page, 'x').click()
    await drawn(page, ['field:S'], 0, 'x:300')
    expect(sliceParam(page)).toBe('x:300')
    const x = await shot(page)
    expect(differ(x, z)).toBe(true)
    await axisButton(page, 'y').click()
    await drawn(page, ['field:S'], 0, 'y:300')
    const y = await shot(page)
    expect(differ(y, x)).toBe(true)
    // the slider: an arrow a hundredth of the extent, End the highest bound
    await sliceSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S'], 0, 'y:306')
    expect(differ(await shot(page), y)).toBe(true)
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], 0, 'y:600')
    expect(sliceParam(page)).toBe('y:600')
    // the field: a position typed
    await sliceField(page).fill('123.45')
    await sliceField(page).press('Enter')
    await drawn(page, ['field:S'], 0, 'y:123.5')
    await expect(sliceField(page)).toHaveValue('123.5')
    // each axis keeps its position: back on x at 300
    await axisButton(page, 'x').click()
    await drawn(page, ['field:S'], 0, 'x:300')
    await axisButton(page, 'y').click()
    await drawn(page, ['field:S'], 0, 'y:123.5')
    // a reload shows the slice of the address
    await page.reload()
    await drawn(page, ['field:S'], 0, 'y:123.5', 20_000)
    await expect(axisButton(page, 'y')).toHaveAttribute('aria-checked', 'true')
  })

  test('scrubbing_and_looping_on_a_slice', async ({ page }) => {
    await open(page, boxUrl, '&slice=z:222', 'z:222')
    const first = await shot(page)
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S'], 1, 'z:222')
    expect(differ(await shot(page), first)).toBe(true)
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], 3, 'z:222')
    // looping: from the last time, play goes on at the first
    await page.evaluate(() => {
      const viewer = document
        .querySelector('voxstrata-viewer')
        ?.shadowRoot?.querySelector('.viewer')
      if (!viewer) throw new Error('no viewer')
      const seen: string[] = []
      ;(window as unknown as { seen: string[] }).seen = seen
      new MutationObserver(() => {
        const key = viewer.getAttribute('data-drawn') ?? ''
        if (seen.at(-1) !== key) seen.push(key)
      }).observe(viewer, { attributes: true, attributeFilter: ['data-drawn'] })
    })
    await page.getByLabel('Speed').selectOption('10')
    await page.getByRole('button', { name: 'Play' }).click()
    await expect
      .poll(() => page.evaluate(() => (window as unknown as { seen: string[] }).seen.length), {
        timeout: 20_000,
      })
      .toBeGreaterThanOrEqual(5)
    await page.getByRole('button', { name: 'Pause' }).click()
    const seen = await page.evaluate(() => (window as unknown as { seen: string[] }).seen)
    expect(seen.slice(0, 5)).toEqual([
      'field:S@0',
      'field:S@1',
      'field:S@2',
      'field:S@3',
      'field:S@0',
    ])
    await expect(page.locator('.viewer')).toHaveAttribute('data-drawn-slice', 'z:222')
  })

  test('probe_reads_the_store_on_the_slice', async ({ page }) => {
    await open(page, boxUrl, '&slice=z:222', 'z:222')
    const t = 2
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S'], t, 'z:222')
    for (const uw of [
      [123.4, 456.7],
      [37.5, 590],
      [599, 1],
    ] as [number, number][]) {
      await page.mouse.move(...(await pagePoint(page, uw, 2)))
      await expect(probe(page)).toHaveAttribute('data-value', /./)
      relative1e6(
        Number(await probe(page).getAttribute('data-value')),
        box3dField('S', ...uw, 222, t),
      )
    }
    await expect(page.locator('.probe-where')).toHaveText('x 599.0, y 1.0, z 222.0 µm')

    // cell values: flat per tetrahedron, the tetrahedron of the slice's triangle
    await page.getByLabel('Variable of panel 1').selectOption(`cells:${FIXTURE_CELL_VALUE}`)
    await drawn(page, [`cells:${FIXTURE_CELL_VALUE}`], t, 'z:222')
    const slice = sliceTets(BOX.vertices, BOX.cells, 2, 222)
    for (const q of [0, 17, Math.floor(slice.tet.length / 2), slice.tet.length - 1]) {
      const corners = [0, 1, 2].map((k) => {
        const p = slice.triangles[3 * q + k] ?? 0
        return [slice.points[2 * p] ?? 0, slice.points[2 * p + 1] ?? 0]
      })
      const c = slice.tet[q] ?? 0
      const [cx = 0, cy = 0, cz = 0] = BOX.centroids.subarray(3 * c, 3 * c + 3)
      const value = box3dCells(cx, cy, cz, t)
      // the centroid of the triangle, and points towards its corners
      for (const f of [0, 0.4, 0.7]) {
        for (const [ax = 0, ay = 0] of f === 0 ? [corners[0] ?? []] : corners) {
          const mx = corners.reduce((s, p) => s + (p[0] ?? 0), 0) / 3
          const my = corners.reduce((s, p) => s + (p[1] ?? 0), 0) / 3
          const uw: [number, number] = [mx + f * (ax - mx), my + f * (ay - my)]
          await page.mouse.move(...(await pagePoint(page, uw, 2)))
          await expect(probe(page)).toHaveAttribute('data-value', String(value))
        }
      }
    }
  })

  test('pin_on_a_slice_plots_its_time_course', async ({ page }) => {
    await open(page, boxUrl, '&slice=z:222', 'z:222')
    const uw: [number, number] = [210.3, 333.3]
    const [x, y] = await pagePoint(page, uw, 2)
    await page.mouse.click(x, y)
    await expect(page).toHaveURL(/pins=210\.3,333\.3,222(&|$)/)
    const points = page.locator('.course .point')
    await expect(points).toHaveCount(TIMES.length)
    for (let t = 0; t < TIMES.length; t++) {
      relative1e6(
        Number(await points.nth(t).getAttribute('data-value')),
        box3dField('S', ...uw, 222, t),
      )
    }
    await expect(page.getByRole('list', { name: 'Pinned points' })).toContainText(
      'x 210.3, y 333.3, z 222.0 µm',
    )
    // on the plane: its marker at the point; another plane: there, faded
    const marker = page.locator('.pin-marker')
    await expect(marker).not.toHaveClass(/off/)
    await sliceField(page).fill('100')
    await sliceField(page).press('Enter')
    await drawn(page, ['field:S'], 0, 'z:100')
    await expect(marker).toHaveClass(/off/)
    const box = await marker.boundingBox()
    expect((box?.x ?? 0) + (box?.width ?? 0) / 2).toBeCloseTo(x, 0)
    expect((box?.y ?? 0) + (box?.height ?? 0) / 2).toBeCloseTo(y, 0)
    // the course stays the point's
    for (let t = 0; t < TIMES.length; t++) {
      relative1e6(
        Number(await points.nth(t).getAttribute('data-value')),
        box3dField('S', ...uw, 222, t),
      )
    }
  })

  test('two_panels_share_the_slice', async ({ page }) => {
    const layers = ['field:S', 'field:P']
    await open(page, boxUrl, '&vars=S,P', 'z:300', layers)
    const s = await shot(page, 0)
    const p = await shot(page, 1)
    expect(differ(s, p)).toBe(true)
    await axisButton(page, 'x').click()
    await drawn(page, layers, 0, 'x:300')
    expect(differ(await shot(page, 0), s)).toBe(true)
    expect(differ(await shot(page, 1), p)).toBe(true)
    // the probe of one panel reads both, at the point of the plane
    const uw: [number, number] = [250, 400]
    await page.mouse.move(...(await pagePoint(page, uw, 0, BOX_BOUNDS, 1)))
    const point = onPlane(toPicture(uw, 0), { axis: 0, position: 300 })
    const rows = page.locator('.probe-cursor')
    await expect(rows.nth(0)).toHaveAttribute('data-value', /./)
    relative1e6(Number(await rows.nth(0).getAttribute('data-value')), box3dField('S', ...point, 0))
    relative1e6(Number(await rows.nth(1).getAttribute('data-value')), box3dField('P', ...point, 0))
    // and the other panel marks it
    await expect(page.locator('.view-panel').nth(0).locator('.cursor-marker')).toBeVisible()
  })

  test('slice_position_is_clamped', async ({ page }) => {
    // Review Focus 3: below and above the mesh, clamped; the bounds show the boundary faces
    await open(page, boxUrl, '&slice=z:-5', 'z:0')
    expect(sliceParam(page)).toBe('z:0')
    expect(covered(await shot(page))).toBeGreaterThan(0.5)
    await expect(page.locator('.stage-note')).toHaveCount(0)
    await open(page, boxUrl, '&slice=x:9999', 'x:600')
    expect(sliceParam(page)).toBe('x:600')
    expect(covered(await shot(page))).toBeGreaterThan(0.5)
    // the slider's ends alike
    await sliceSlider(page).focus()
    await page.keyboard.press('Home')
    await drawn(page, ['field:S'], 0, 'x:0')
    expect(covered(await shot(page))).toBeGreaterThan(0.5)
    // a slice of nothing parses as the default
    await open(page, boxUrl, '&slice=w:12', 'z:300')
    expect(sliceParam(page)).toBe('z:300')
  })

  test('a_growing_3d_run_shows_its_times_as_they_arrive', async ({ page }) => {
    // Review Focus 1: the extents of the times not written are NaN; the range and the picture
    // follow the times as they arrive
    const growing = join(dir, 'growing')
    await fixtureBox3d(growing, { n: 4, times: TIMES, written: 2 })
    const url = `${server.url}growing/result.zarr`
    await open(page, url)
    await expect(page.locator('.state .status')).toHaveText('2 of 4 times written')
    await expect(page.getByText('Range of all 2 times')).toBeVisible()
    await fixtureBox3d(growing, { n: 4, times: TIMES, written: 4 })
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(page.locator('.state .status')).toHaveText('4 times')
    await expect(page.getByText('Range of all 4 times')).toBeVisible()
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], 3, 'z:300')
    // the range of all times: S of the last time at its top
    const hi = Number(
      (await page.locator('.viewer').getAttribute('data-drawn-range'))?.split(',')[1],
    )
    expect(hi).toBeCloseTo(box3dField('S', 600, 600, 600, 3), 2)
  })

  test('the_slots_grow_for_two_panels_which_share_the_slicer', async ({ page }) => {
    // amendments 3 and 6: one slicer for both panels, grown before the first frame, the passes
    // of both on its new buffers
    const layers = ['field:S', 'field:P']
    await open(page, slabUrl, '&vars=S,P', 'z:4.7', layers)
    const slicers = () =>
      page.evaluate(async () => {
        // the module of the page, as the viewer imported it (Vite's dev server)
        const path = '/src/slice/gpu-slice.ts'
        const module = (await import(path)) as typeof import('../src/slice/gpu-slice')
        return module.liveSlicers()
      })
    const live = await slicers()
    expect(live).toHaveLength(1)
    expect(live[0]?.capacity).toBeGreaterThanOrEqual(6 * SLAB.n * SLAB.n * SLAB.nz)
    expect(live[0]?.version).toBeGreaterThan(1)
    // the fields at points of the plane, the edges off
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    const ranges = ((await page.locator('.viewer').getAttribute('data-drawn-range')) ?? '')
      .split(' ')
      .map((r) => r.split(',').map(Number))
    for (const [panel, id] of ['S', 'P'].entries()) {
      const png = await shot(page, panel)
      const rect = await page.locator(CANVAS).nth(panel).boundingBox()
      const [lo = 0, hi = 1] = ranges[panel] ?? []
      let worst = 0
      for (let i = 1; i < 10; i++) {
        for (let j = 1; j < 10; j++) {
          const uw: [number, number] = [60 * i + 3.7, 60 * j + 1.3]
          const [x, y] = await pagePoint(page, uw, 2, SLAB_BOUNDS, panel)
          const v = box3dField(id, uw[0], uw[1], 4.7, 0)
          const expected = sampleColormap(colormaps.viridis, (v - lo) / (hi - lo))
          const k =
            4 * (Math.floor(y - (rect?.y ?? 0)) * png.width + Math.floor(x - (rect?.x ?? 0)))
          const got = [...png.data.subarray(k, k + 3)]
          worst = Math.max(worst, ...got.map((c, n) => Math.abs(c - (expected[n] ?? 0))))
        }
      }
      expect(worst, id).toBeLessThanOrEqual(2)
    }
    // the edges and the walls on the grown buffers, in both panels
    await page.getByRole('checkbox', { name: 'Edges' }).check()
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    for (const panel of [0, 1]) {
      const png = await shot(page, panel)
      const rect = await page.locator(CANVAS).nth(panel).boundingBox()
      const at = async (uw: [number, number]) => {
        const [x, y] = await pagePoint(page, uw, 2, SLAB_BOUNDS, panel)
        const k = 4 * (Math.round(y - (rect?.y ?? 0)) * png.width + Math.round(x - (rect?.x ?? 0)))
        return [...png.data.subarray(k, k + 3)]
      }
      const near = async (uw: [number, number], colour: readonly number[]) => {
        let best = Infinity
        for (const d of [-1.5, -0.5, 0.5, 1.5]) {
          const c = await at([uw[0] + d, uw[1]])
          best = Math.min(best, Math.max(...c.map((v, n) => Math.abs(v - (colour[n] ?? 0)))))
        }
        return best
      }
      expect(
        await near([0, 300], tagColour('portal_wall', BOX3D_TAGS)),
        `panel ${String(panel)}`,
      ).toBeLessThanOrEqual(3)
      expect(
        await near([600, 300], tagColour('central_wall', BOX3D_TAGS)),
        `panel ${String(panel)}`,
      ).toBeLessThanOrEqual(3)
    }
    // one slicer still: a panel removed, the other draws on
    await page.getByRole('button', { name: 'Remove P' }).click()
    await drawn(page, ['field:S'], 0, 'z:4.7')
    expect(await slicers()).toHaveLength(1)
  })

  test('a_plane_which_cuts_nothing_says_so', async ({ page }) => {
    // Review Focus 3: the lowest x of the turned box is an edge: the plane there cuts nothing
    const lowest = box3(box3dMesh(4, 4, Math.PI / 4).vertices).min[0]
    const text = `x:${String(Math.round(lowest * 10) / 10)}`
    await open(page, turnedUrl, '&slice=x:-9999', text)
    const note = page.locator('.stage-note')
    await expect(note).toContainText('cuts nothing of the mesh')
    expect(covered(await shot(page))).toBeLessThan(0.01)
    // another plane: the note goes with the old count, the new one draws
    await sliceSlider(page).focus()
    await page.keyboard.press('PageUp')
    await expect(page.locator('.viewer')).not.toHaveAttribute('data-drawn-slice', text)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await expect(note).toHaveCount(0)
    expect(covered(await shot(page))).toBeGreaterThan(0.05)
  })

  test('pins_of_the_other_dimension', async ({ page }) => {
    // Review Focus 4: a 2D point on a 3D result is dropped, named
    await open(page, boxUrl, '&pins=100,200;100,200,300')
    await expect(page.locator('.course-status')).toHaveText(
      'A 2D point dropped, the result is 3D: 100,200.',
    )
    await expect(page.locator('.pin-marker')).toHaveCount(1)
    await expect(page).toHaveURL(/pins=100,200,300(&|$)/)
  })
})

test.describe('a 2D result in the 3D-capable viewer', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('two_d_result_has_no_slice_controls', async ({ page }) => {
    // Review Focus 5: no slice bar, the same pixels with a slice in the address as without
    await page.goto(`/?result=${encodeURIComponent(gridUrl)}`)
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0', { timeout: 20_000 })
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    await expect(viewer).toHaveAttribute('data-drawn-slice', '')
    await expect(page.getByRole('group', { name: 'Slice' })).toHaveCount(0)
    const plain = await shot(page)
    await page.goto(`/?result=${encodeURIComponent(gridUrl)}&slice=z:5&pins=30100,20100,7`)
    await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0', { timeout: 20_000 })
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    await expect(page.getByRole('group', { name: 'Slice' })).toHaveCount(0)
    expect((await shot(page)).data.equals(plain.data)).toBe(true)
    // and a 3D point dropped, named
    await expect(page.locator('.course-status')).toHaveText(
      'A 3D point dropped, the result is 2D: 30100,20100,7.',
    )
    await expect(page.locator('.pin-marker')).toHaveCount(0)
  })
})

test.describe('the shell on the tiny 3D lobule of voxstrata run', () => {
  const run = process.env[LOBULE3D_RUN_ENV]
  test.skip(run === undefined, 'needs target/release/voxstrata (scripts/check.sh)')
  let lobule: Served | undefined
  let mesh: Mesh
  let bounds: Box3
  let url = ''
  let field: (t: number) => Promise<Float64Array>

  test.beforeAll(async () => {
    if (run === undefined) return
    lobule = await serve(run)
    url = `${lobule.url}result.zarr`
    const source = await openZarrResult(url)
    mesh = source.mesh
    bounds = box3(mesh.vertices)
    field = (t) => source.field('S', t)
  })
  test.afterAll(async () => {
    await lobule?.close()
  })

  /** The value of S at time `t` at the 3D point `p`, interpolated in its tetrahedron. */
  async function storeAt(p: [number, number, number], t: number): Promise<number> {
    const hit = tetLocator(mesh).find(p)
    if (!hit) throw new Error(`${p.join(',')} is off the mesh`)
    const values = await field(t)
    return hit.weights.reduce(
      (s, w, k) => s + w * (values[mesh.cells[4 * hit.tet + k] ?? 0] ?? NaN),
      0,
    )
  }

  test('the hexagonal lobule fills the panel in the 3D view', async ({ page }) => {
    // the default view fits the kept part's geometry, not its box: the hexagon, inscribed in its
    // box, fills at least 80 % of the panel's axis it limits, at both widths
    const mid = Math.round(((bounds.min[2] + bounds.max[2]) / 2) * 10) / 10
    for (const [width, height] of [
      [1280, 800],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height })
      await open3d(page, url, '', scene3d(`z:${String(mid)}`))
      const [w, h] = spans(await shot3d(page))
      expect(Math.max(w, h), `the lobule at ${String(width)} px`).toBeGreaterThanOrEqual(0.8)
    }
  })

  test('a_3d_run_on_its_slice', async ({ page }, testInfo) => {
    test.setTimeout(120_000)
    await page.setViewportSize({ width: 1280, height: 800 })
    const mid = Math.round(((bounds.min[2] + bounds.max[2]) / 2) * 10) / 10
    const slice = `z:${String(mid)}`
    await open(page, url, '', slice)
    expect(covered(await shot(page))).toBeGreaterThan(0.3)
    await review(page, testInfo, 'lobule3d-desktop.png')
    // the probe and a pinned point read the store at the point of the plane
    const last = LOBULE3D_TIMES.length - 1
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], last, slice)
    // inside the lobule, beside the central vein
    const uw: [number, number] = [
      bounds.min[0] + 0.3 * (bounds.max[0] - bounds.min[0]),
      bounds.min[1] + 0.45 * (bounds.max[1] - bounds.min[1]),
    ]
    const point = onPlane(uw, { axis: 2, position: mid })
    const [x, y] = await pagePoint(page, uw, 2, bounds)
    await page.mouse.move(x, y)
    await expect(probe(page)).toHaveAttribute('data-value', /./)
    relative1e6(Number(await probe(page).getAttribute('data-value')), await storeAt(point, last))
    await page.mouse.click(x, y)
    const points = page.locator('.course .point')
    await expect(points).toHaveCount(LOBULE3D_TIMES.length)
    for (let t = 0; t < LOBULE3D_TIMES.length; t++) {
      const value = await storeAt(point, t)
      const shown = Number(await points.nth(t).getAttribute('data-value'))
      // S is 0 at first: absolutely there
      expect(Math.abs(shown - value)).toBeLessThanOrEqual(1e-6 * Math.max(Math.abs(value), 1e-3))
    }
    // the walls outlined on x and y as on z
    await axisButton(page, 'x').click()
    const xMid = Math.round(((bounds.min[0] + bounds.max[0]) / 2) * 10) / 10
    await drawn(page, ['field:S'], last, `x:${String(xMid)}`)
    expect(covered(await shot(page))).toBeGreaterThan(0.02)
    await review(page, testInfo, 'lobule3d-x.png')
    // the lowest bound of x touches the hexagon in an edge: an empty picture, a note
    await sliceSlider(page).focus()
    await page.keyboard.press('Home')
    const low = `x:${String(Math.round(bounds.min[0] * 10) / 10)}`
    await drawn(page, ['field:S'], last, low)
    await expect(page.locator('.stage-note')).toContainText('cuts nothing of the mesh')
    // at phone width: every control of the slice bar inside the page
    await page.setViewportSize({ width: 390, height: 844 })
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], last, `x:${String(Math.round(bounds.max[0] * 10) / 10)}`)
    await axisButton(page, 'z').click()
    await drawn(page, ['field:S'], last, slice)
    for (const control of [
      axisButton(page, 'x'),
      axisButton(page, 'z'),
      sliceSlider(page),
      sliceField(page),
    ]) {
      const box = await control.boundingBox()
      expect((box?.x ?? -1) >= 0 && (box?.x ?? 0) + (box?.width ?? 0) <= 390).toBe(true)
    }
    const width = await page.evaluate(() => document.documentElement.scrollWidth)
    expect(width).toBeLessThanOrEqual(390)
    await review(page, testInfo, 'lobule3d-phone.png')
  })
})

/** A screenshot of the whole page with the test's results, for the review by eye. */
async function review(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  await writeFile(testInfo.outputPath(name), await page.screenshot({ fullPage: true }))
}

// The 3D view: the switch in the slice bar, the orbit camera the panels share, the clip by the
// slice's plane, pins on the surface, and the view in the URL.
const CANVAS3D = '.mesh-view3d canvas'
/** Looking straight down at the box's centre (x to the right, y up), and up from below. */
const FROM_ABOVE = '300,300,300,-90,89.4,2400'
const FROM_BELOW = '300,300,300,-90,-89.4,2400'

/** The orbit of a camera of the URL. */
function orbitOf(cam: string): Orbit {
  const o = parseOrbit(cam)
  if (!o) throw new Error(`${cam} is no camera`)
  return o
}

/** The scene of the 3D view as the panels report it: the clip plane and the side kept. */
const scene3d = (slice: string, side = 'below') => `3d:${slice}:${side}`

/** Opens the app on `store` with `query` in the 3D view, and waits for `scene` drawn. */
async function open3d(
  page: Page,
  store: string,
  query: string,
  scene = scene3d('z:300'),
  layers = ['field:S'],
): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(store)}&view=3d${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page, layers, 0, scene, 20_000)
  await settled(page)
}

/** Waits until every 3D panel shows the camera the panels share now (within `timeout` ms). */
async function settled(page: Page, timeout?: number): Promise<string> {
  const cam = (await page.locator('.view-panels').getAttribute('data-cam')) ?? ''
  expect(cam).not.toBe('')
  const panels = page.locator('.mesh-view3d')
  const options = timeout === undefined ? {} : { timeout }
  for (let k = 0; k < (await panels.count()); k++) {
    await expect(panels.nth(k)).toHaveAttribute('data-cam', cam, options)
  }
  return cam
}

async function shot3d(page: Page, panel = 0): Promise<PNG> {
  return PNG.sync.read(
    await page.locator(CANVAS3D).nth(panel).screenshot({ animations: 'disabled' }),
  )
}

/** The page point of the 3D point `p` (um) under the orbit `o` in panel `panel`. */
async function toPage(page: Page, o: Orbit, p: Vec3, panel = 0): Promise<[number, number]> {
  const rect = await page.locator(CANVAS3D).nth(panel).boundingBox()
  if (!rect) throw new Error('no canvas')
  const q = project(o, rect.width / rect.height, p)
  if (!q) throw new Error('behind the eye')
  return [rect.x + ((q[0] + 1) / 2) * rect.width, rect.y + ((1 - q[1]) / 2) * rect.height]
}

/** The um of a pixel at the depth of the point `p` under the orbit `o` in panel `panel`. */
async function pixelUm(page: Page, o: Orbit, p: Vec3, panel = 0): Promise<number> {
  const rect = await page.locator(CANVAS3D).nth(panel).boundingBox()
  const depth = project(o, (rect?.width ?? 1) / (rect?.height ?? 1), p)?.[2] ?? NaN
  return (2 * depth * Math.tan(Math.PI / 12)) / (rect?.height ?? 1)
}

/**
 * The worst difference (0-255) between the colours of panel `panel` at the 3D points `points`
 * and the colormap of `value` there in the range drawn, each the best of the 3 x 3 pixels around
 * it (an edge of the mesh is a line of a pixel).
 */
async function worstColour(
  page: Page,
  o: Orbit,
  points: Vec3[],
  value: (p: Vec3) => number,
  panel = 0,
): Promise<number> {
  const png = await shot3d(page, panel)
  const rect = await page.locator(CANVAS3D).nth(panel).boundingBox()
  const range = ((await page.locator('.viewer').getAttribute('data-drawn-range')) ?? '')
    .split(' ')
    [panel]?.split(',')
    .map(Number) ?? [0, 1]
  const [lo = 0, hi = 1] = range
  let worst = 0
  for (const p of points) {
    const [x, y] = await toPage(page, o, p, panel)
    const expected = sampleColormap(colormaps.viridis, (value(p) - lo) / (hi - lo))
    let best = Infinity
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const px = Math.floor(x - (rect?.x ?? 0)) + dx
        const py = Math.floor(y - (rect?.y ?? 0)) + dy
        const k = 4 * (py * png.width + px)
        const got = [...png.data.subarray(k, k + 3)]
        best = Math.min(best, Math.max(...got.map((c, n) => Math.abs(c - (expected[n] ?? 0)))))
      }
    }
    worst = Math.max(worst, best)
  }
  return worst
}

/** Points of the plane `axis = position` of the box, away from its rim and its edges. */
function planePoints(axis: Axis, position: number): Vec3[] {
  // inside the triangles of the box's cubes of 75 um (their diagonals u = w), 16 px or more off
  // their edges, where the edges' lines do not reach
  const out: Vec3[] = []
  for (let i = 1; i < 7; i++) {
    for (let j = 1; j < 7; j++) {
      const [u, w] = [75 * i + 20, 75 * j + 50]
      const p: Vec3 =
        axis === 0 ? [position, u, w] : axis === 1 ? [u, position, w] : [u, w, position]
      out.push(p)
    }
  }
  return out
}

/** The share of the canvas's width and height the mesh spans (pixels not the background). */
function spans(png: PNG): [number, number] {
  const bg = png.data.subarray(0, 3).join()
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity]
  for (let y = 0; y < png.height; y++) {
    for (let x = 0; x < png.width; x++) {
      const k = 4 * (y * png.width + x)
      if (png.data.subarray(k, k + 3).join() === bg) continue
      x0 = Math.min(x0, x)
      x1 = Math.max(x1, x)
      y0 = Math.min(y0, y)
      y1 = Math.max(y1, y)
    }
  }
  return [(x1 - x0 + 1) / png.width, (y1 - y0 + 1) / png.height]
}

/**
 * The share of the pixels which the mesh covers in one of two pictures and not within a pixel of
 * them in the other (covered: not the background), of those it covers in either:
 * two panels of one grid may differ in size by a pixel, and their pictures by half of one. The
 * rim of 2 px is left out: a screenshot of a canvas at a fraction of a pixel takes in the line
 * between the panels.
 */
function shapeDiff(a: PNG, b: PNG): number {
  const covered = (png: PNG) => {
    // the background inside the rim
    const at = 4 * (3 * png.width + 3)
    const bg = [...png.data.subarray(at, at + 3)]
    const out = new Uint8Array(png.width * png.height)
    for (let k = 0; k < out.length; k++) {
      out[k] = [0, 1, 2].some((c) => png.data[4 * k + c] !== bg[c]) ? 1 : 0
    }
    return out
  }
  const [ca, cb] = [covered(a), covered(b)]
  const near = (m: Uint8Array, png: PNG, x: number, y: number) => {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const [u, v] = [x + dx, y + dy]
        if (u >= 0 && v >= 0 && u < png.width && v < png.height && m[v * png.width + u]) return true
      }
    }
    return false
  }
  const [width, height] = [Math.min(a.width, b.width), Math.min(a.height, b.height)]
  let [either, one] = [0, 0]
  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const [x1, x2] = [ca[y * a.width + x], cb[y * b.width + x]]
      if (!x1 && !x2) continue
      either++
      if ((x1 && !near(cb, b, x, y)) || (x2 && !near(ca, a, x, y))) one++
    }
  }
  return one / Math.max(either, 1)
}

const viewRadio = (page: Page, name: string) =>
  page.getByRole('radiogroup', { name: 'View' }).getByRole('radio', { name, exact: true })
const clipBox = (page: Page) => page.getByRole('checkbox', { name: 'Clip', exact: true })
const flipButton = (page: Page) => page.getByRole('button', { name: 'Flip the clip' })
const param = (page: Page, name: string) => new URL(page.url()).searchParams.get(name)

test.describe('the 3D view', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the switch shows for 3D only', async ({ page }) => {
    await open(page, boxUrl)
    await expect(viewRadio(page, '2D slice')).toHaveAttribute('aria-checked', 'true')
    await expect(viewRadio(page, '3D view')).toHaveAttribute('aria-checked', 'false')
    // the controls of the 3D view only in it
    await expect(clipBox(page)).toHaveCount(0)
    await expect(page.getByRole('combobox', { name: '3D mode' })).toHaveCount(0)
    await viewRadio(page, '3D view').click()
    await drawn(page, ['field:S'], 0, scene3d('z:300'))
    expect(param(page, 'view')).toBe('3d')
    await expect(clipBox(page)).toBeChecked()
    // the menu of the modes, on the cutaway
    await expect(page.getByRole('combobox', { name: '3D mode' })).toHaveValue('cutaway')
    await expect(page.locator(CANVAS3D)).toHaveAttribute(
      'aria-label',
      /^S in 3D, cut at z = 300\.0 µm, at /,
    )
    // a 2D result has none
    await page.goto(`/?result=${encodeURIComponent(gridUrl)}&view=3d`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@0', {
      timeout: 20_000,
    })
    await expect(page.getByRole('radiogroup', { name: 'View' })).toHaveCount(0)
    await expect(page.locator(CANVAS3D)).toHaveCount(0)
  })

  test('the 2D slice bar of a 3D result is two rows on a phone', async ({ page }) => {
    // the views, the axes and the field in one row, the slider under them; one row when wide
    const middle = async (locator: ReturnType<typeof sliceSlider>) => {
      const box = await locator.boundingBox()
      return (box?.y ?? NaN) + (box?.height ?? NaN) / 2
    }
    for (const [width, rows] of [
      [1280, 1],
      [390, 2],
    ] as const) {
      await page.setViewportSize({ width, height: 844 })
      await open(page, boxUrl)
      const row = await middle(viewRadio(page, '2D slice'))
      for (const control of [viewRadio(page, '3D view'), axisButton(page, 'z'), sliceField(page)]) {
        expect(Math.abs((await middle(control)) - row), `${String(width)} px`).toBeLessThan(2)
      }
      const below = (await middle(sliceSlider(page))) - row
      if (rows === 1) expect(Math.abs(below)).toBeLessThan(2)
      else expect(below).toBeGreaterThan(20)
      const bar = await page.getByRole('group', { name: 'Slice' }).boundingBox()
      if (rows === 2) expect(bar?.height ?? Infinity).toBeLessThan(80)
      const scroll = await page.evaluate(() => document.documentElement.scrollWidth)
      expect(scroll).toBeLessThanOrEqual(width)
    }
  })

  test('3D view opens from the URL with camera and clip', async ({ page }) => {
    // from above, the side below the plane kept: the cut face, the field on it unlit
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&slice=z:222`, scene3d('z:222'))
    expect(param(page, 'cam')).toBe(FROM_ABOVE)
    await expect(viewRadio(page, '3D view')).toHaveAttribute('aria-checked', 'true')
    await expect(clipBox(page)).toBeChecked()
    await expect(flipButton(page)).toHaveAttribute('aria-pressed', 'false')
    const above = orbitOf(FROM_ABOVE)
    const S = (p: Vec3) => box3dField('S', ...p, 0)
    expect(await worstColour(page, above, planePoints(2, 222), S)).toBeLessThanOrEqual(2)
    // from below, the side above kept: the same plane from the other side
    await open3d(
      page,
      boxUrl,
      `&cam=${FROM_BELOW}&slice=z:222&side=above&clip=on`,
      scene3d('z:222', 'above'),
    )
    await expect(flipButton(page)).toHaveAttribute('aria-pressed', 'true')
    const below = orbitOf(FROM_BELOW)
    expect(await worstColour(page, below, planePoints(2, 222), S)).toBeLessThanOrEqual(2)
    // the clip off: the bottom face, facing the light
    await open3d(page, boxUrl, `&cam=${FROM_BELOW}&slice=z:222&clip=off`, '3d:off')
    await expect(clipBox(page)).not.toBeChecked()
    expect(await worstColour(page, below, planePoints(2, 0), S)).toBeLessThanOrEqual(2)
  })

  test('a mode not known falls back to the cutaway', async ({ page }) => {
    await open3d(page, boxUrl, '&mode=cloud')
    await expect(page.locator('.stage-notices')).toContainText(
      'The 3D mode cloud is not known: the cutaway is shown.',
    )
    expect(param(page, 'mode')).toBe('cutaway')
  })

  test('turning one panel turns all', async ({ page }) => {
    const layers = ['field:S', 'field:P']
    await open3d(page, boxUrl, '&vars=S,P', scene3d('z:300'), layers)
    // the panels' names over their corners are not of the canvas
    await page.locator('.view-panel-label').evaluateAll((labels) => {
      for (const label of labels) (label as HTMLElement).style.visibility = 'hidden'
    })
    const before = await settled(page)
    const [s, p] = [await shot3d(page, 0), await shot3d(page, 1)]
    expect(shapeDiff(s, p)).toBeLessThanOrEqual(0.002)
    const rect = await page.locator(CANVAS3D).nth(0).boundingBox()
    const [x, y] = [(rect?.x ?? 0) + 100, (rect?.y ?? 0) + 100]
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + 120, y + 40, { steps: 6 })
    await page.mouse.up()
    const after = await settled(page)
    expect(after).not.toBe(before)
    const [s2, p2] = [await shot3d(page, 0), await shot3d(page, 1)]
    expect(shapeDiff(s2, p2)).toBeLessThanOrEqual(0.002)
    expect(shapeDiff(s2, s)).toBeGreaterThan(0.05)
    expect(shapeDiff(p2, p)).toBeGreaterThan(0.05)
    // the turn in the URL, and no point pinned by the drag
    await expect(page).toHaveURL(/[?&]cam=[-\d.,]+(&|$)/)
    expect(param(page, 'pins')).toBeNull()
    // the keys of the focused canvas: an arrow turns, + zooms; in both panels
    await page.locator(CANVAS3D).nth(1).focus()
    await page.keyboard.press('ArrowLeft')
    const turned = await settled(page)
    expect(turned).not.toBe(after)
    await page.keyboard.press('+')
    const zoomed = await settled(page)
    const [d0, d1] = [parseOrbit(turned)?.distance ?? 0, parseOrbit(zoomed)?.distance ?? 0]
    expect(d1).toBeCloseTo(d0 / 1.1, 0)
  })

  test('double click resets the view', async ({ page }) => {
    await open3d(page, boxUrl, '')
    const fitted = await settled(page)
    const start = await shot3d(page)
    const rect = await page.locator(CANVAS3D).boundingBox()
    const [x, y] = [(rect?.x ?? 0) + 60, (rect?.y ?? 0) + 60]
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + 200, y + 80, { steps: 5 })
    await page.mouse.up()
    expect(await settled(page)).not.toBe(fitted)
    await expect(page).toHaveURL(/[?&]cam=/)
    const box = await page.locator(CANVAS3D).boundingBox()
    const centre: [number, number] = [
      (box?.x ?? 0) + (box?.width ?? 0) / 2,
      (box?.y ?? 0) + (box?.height ?? 0) / 2,
    ]
    // on the mesh: the clicks of a double click pin nothing
    await page.mouse.dblclick(...centre)
    expect(await settled(page)).toBe(fitted)
    await expect(page).not.toHaveURL(/[?&]cam=/)
    expect((await shot3d(page)).data.equals(start.data)).toBe(true)
    // a click after it pins one point, the only one
    await page.mouse.click(centre[0] + 5, centre[1] + 5)
    await expect(page).toHaveURL(/[?&]pins=[-\d.]+,[-\d.]+,[-\d.]+(&|$)/)
    await expect(page.locator('.pin-marker')).toHaveCount(1)
  })

  test('a click pins a 3D point and its time course appears', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&slice=z:222`, scene3d('z:222'))
    const above = orbitOf(FROM_ABOVE)
    const target: Vec3 = [210.3, 333.3, 222]
    const [x, y] = await toPage(page, above, target)
    await page.mouse.click(x, y)
    await expect(page).toHaveURL(/[?&]pins=[-\d.]+,[-\d.]+,222(&|$)/)
    const pinned = (param(page, 'pins') ?? '').split(',').map(Number) as Vec3
    const reach = await pixelUm(page, above, target)
    expect(Math.abs(pinned[0] - target[0])).toBeLessThanOrEqual(reach + 0.05)
    expect(Math.abs(pinned[1] - target[1])).toBeLessThanOrEqual(reach + 0.05)
    const points = page.locator('.course .point')
    await expect(points).toHaveCount(TIMES.length)
    for (let t = 0; t < TIMES.length; t++) {
      relative1e6(
        Number(await points.nth(t).getAttribute('data-value')),
        box3dField('S', ...pinned, t),
      )
    }
    // its marker at the point, in front
    const marker = page.locator('.pin-marker')
    await expect(marker).not.toHaveClass(/behind/)
    const m = await marker.boundingBox()
    expect(Math.abs((m?.x ?? 0) + (m?.width ?? 0) / 2 - x)).toBeLessThanOrEqual(1.5)
    expect(Math.abs((m?.y ?? 0) + (m?.height ?? 0) / 2 - y)).toBeLessThanOrEqual(1.5)
    // seen from below, the bottom of the box hides it
    await open3d(
      page,
      boxUrl,
      `&cam=${FROM_BELOW}&slice=z:222&pins=${pinned.join(',')}`,
      scene3d('z:222'),
    )
    await expect(page.locator('.pin-marker')).toHaveClass(/behind/)
    // a point on a side face of the default view, its course the store's there
    await open3d(page, boxUrl, '')
    const rect = await page.locator(CANVAS3D).boundingBox()
    const kept = keptBox(BOX_BOUNDS, { axis: 2, position: 300 }, true, 'below')
    const o = defaultOrbit(kept, (rect?.width ?? 1) / (rect?.height ?? 1))
    const side: Vec3 = [600, 300, 150]
    await page.mouse.click(...(await toPage(page, o, side)))
    await expect(page).toHaveURL(/[?&]pins=[-\d.]+,[-\d.]+,[-\d.]+(&|$)/)
    const onSide = (param(page, 'pins') ?? '').split(',').map(Number) as Vec3
    const um = await pixelUm(page, o, side)
    for (let a = 0; a < 3; a++) {
      expect(Math.abs((onSide[a] ?? NaN) - (side[a] ?? 0))).toBeLessThanOrEqual(2 * um + 0.1)
    }
    expect(onSide[0]).toBeLessThanOrEqual(600)
    await expect(points).toHaveCount(TIMES.length)
    for (let t = 0; t < TIMES.length; t++) {
      relative1e6(
        Number(await points.nth(t).getAttribute('data-value')),
        box3dField('S', ...onSide, t),
      )
    }
  })

  test('thin slab fills the panel', async ({ page }) => {
    // Review Focus 1: a slab 75 um high and 600 um wide, and a block of the tree's shape (5:1),
    // at their real aspect; the default view fits the part the clip keeps (the lower half) to the
    // axis of the panel it fills first (wide panels: the height)
    const shapes = [
      { name: 'thin', n: 8, nz: 1, slice: 'z:37.5' },
      { name: 'block', n: 10, nz: 2, slice: 'z:60' },
    ]
    for (const { name, n, nz, slice } of shapes) {
      await fixtureBox3d(join(dir, name), { n, nz, times: [0], written: 1 })
      const bounds = box3(box3dMesh(n, nz).vertices)
      const kept = keptBox(bounds, { axis: 2, position: bounds.max[2] / 2 }, true, 'below')
      for (const [width, height] of [
        [1280, 800],
        [390, 844],
      ] as const) {
        await page.setViewportSize({ width, height })
        await open3d(page, `${server.url}${name}/result.zarr`, '', scene3d(slice))
        const rect = await page.locator(CANVAS3D).boundingBox()
        const aspect = (rect?.width ?? 1) / (rect?.height ?? 1)
        const o = defaultOrbit(kept, aspect)
        const ndc = corners(kept).map((c): Vec3 => project(o, aspect, c) ?? [0, 0, 0])
        const extent = (a: 0 | 1) =>
          Math.max(...ndc.map((q) => q[a])) - Math.min(...ndc.map((q) => q[a]))
        const limits = extent(0) >= extent(1) ? 0 : 1
        const fill = spans(await shot3d(page))
        const what = `${name} at ${String(width)} px`
        expect(fill[limits], what).toBeGreaterThanOrEqual(0.8)
        if (width === 390) expect(fill[0], what).toBeGreaterThanOrEqual(0.8)
      }
    }
    // the clip reaches every z of the slab
    await page.setViewportSize({ width: 1280, height: 800 })
    await open3d(page, `${server.url}thin/result.zarr`, '', scene3d('z:37.5'))
    await sliceSlider(page).focus()
    await page.keyboard.press('Home')
    await drawn(page, ['field:S'], 0, scene3d('z:0'))
    await page.keyboard.press('End')
    await drawn(page, ['field:S'], 0, scene3d('z:75'))
  })

  test('switching views keeps pins and releases buffers', async ({ page }) => {
    // Review Focus 5, on two panels: one slicer and one surface for the mesh, whatever the panels
    // and the switches. The surface is found once (one worker, at the first 3D view), and is on
    // the device while the 3D view shows: the last panel to leave it frees it.
    await page.addInitScript(() => {
      const made = { workers: 0, surfaces: new Set<GPUBuffer>() }
      Object.assign(window, { made })
      const NativeWorker = window.Worker
      window.Worker = class extends NativeWorker {
        constructor(url: string | URL, options?: WorkerOptions) {
          super(url, options)
          if (String(url).includes('boundary.worker')) made.workers++
        }
      }
      const create = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'createBuffer')
        ?.value as (this: GPUDevice, descriptor: GPUBufferDescriptor) => GPUBuffer
      GPUDevice.prototype.createBuffer = function (this: GPUDevice, descriptor) {
        const buffer = create.call(this, descriptor)
        if (descriptor.label === 'surface triangles') {
          made.surfaces.add(buffer)
          const destroy = buffer.destroy.bind(buffer)
          buffer.destroy = () => {
            made.surfaces.delete(buffer)
            destroy()
          }
        }
        return buffer
      }
    })
    const pins = '210.3,333.3,222;100,500,40.5'
    const layers = ['field:S', 'field:P']
    await open(page, boxUrl, `&vars=S,P&pins=${pins}`, 'z:300', layers)
    const counts = () =>
      page.evaluate(async () => {
        const path = '/src/slice/gpu-slice.ts'
        const module = (await import(path)) as typeof import('../src/slice/gpu-slice')
        const { made } = window as unknown as { made: { workers: number; surfaces: Set<unknown> } }
        return {
          slicers: module.liveSlicers().length,
          workers: made.workers,
          surfaces: made.surfaces.size,
        }
      })
    expect(await counts()).toEqual({ slicers: 1, workers: 0, surfaces: 0 })
    for (let k = 0; k < 10; k++) {
      await viewRadio(page, '3D view').click()
      // the first 3D view of the page builds the pipelines of its renderers, as the first frames
      // of a store do; those after it take them (compiled.ts), on the same device (device.ts)
      await drawn(page, layers, 0, scene3d('z:300'), k === 0 ? FIRST_FRAMES_TIMEOUT : undefined)
      await expect(page.locator('.pin-marker')).toHaveCount(4)
      expect(await counts()).toEqual({ slicers: 1, workers: 1, surfaces: 1 })
      await viewRadio(page, '2D slice').click()
      await drawn(page, layers, 0, 'z:300')
      await expect(page.locator('.pin-marker')).toHaveCount(4)
      expect(await counts()).toEqual({ slicers: 1, workers: 1, surfaces: 0 })
      expect(param(page, 'pins')).toBe(pins)
    }
    await expect(
      page.getByRole('list', { name: 'Pinned points' }).getByRole('listitem'),
    ).toHaveCount(2)
  })

  test('the slice controls move the clip', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}`)
    const above = orbitOf(FROM_ABOVE)
    const S = (p: Vec3) => box3dField('S', ...p, 0)
    await sliceSlider(page).focus()
    await page.keyboard.press('PageDown')
    await drawn(page, ['field:S'], 0, scene3d('z:240'))
    expect(sliceParam(page)).toBe('z:240')
    expect(await worstColour(page, above, planePoints(2, 240), S)).toBeLessThanOrEqual(2)
    await sliceField(page).fill('123.4')
    await sliceField(page).press('Enter')
    await drawn(page, ['field:S'], 0, scene3d('z:123.4'))
    expect(await worstColour(page, above, planePoints(2, 123.4), S)).toBeLessThanOrEqual(2)
    // flipped: the side above kept, seen from above: the top face, lit straight on
    await flipButton(page).click()
    await drawn(page, ['field:S'], 0, scene3d('z:123.4', 'above'))
    expect(param(page, 'side')).toBe('above')
    expect(await worstColour(page, above, planePoints(2, 600), S)).toBeLessThanOrEqual(2)
    // the clip off and on again
    await clipBox(page).uncheck()
    await drawn(page, ['field:S'], 0, '3d:off')
    expect(param(page, 'clip')).toBe('off')
    await expect(sliceSlider(page)).toBeDisabled()
    await clipBox(page).check()
    await drawn(page, ['field:S'], 0, scene3d('z:123.4', 'above'))
    // another axis: the plane x at its middle
    await flipButton(page).click()
    await axisButton(page, 'x').click()
    await drawn(page, ['field:S'], 0, scene3d('x:300'))
    expect(sliceParam(page)).toBe('x:300')
  })

  test('the probe reads where the mouse rests, by picks alone', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&slice=z:222`, scene3d('z:222'))
    const above = orbitOf(FROM_ABOVE)
    const target: Vec3 = [210.3, 333.3, 222]
    const [x, y] = await toPage(page, above, target)
    const stats = () =>
      page.evaluate(async () => {
        const path = '/src/gpu3d/renderer3d.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
        return module.renderer3dStats()
      })
    const before = await stats()
    // moves a frame or two apart, each within the rest of the one before: none is read. A move
    // which came later than the rest (a busy machine) lets the probe read once, and is counted.
    const moving = await page.evaluate(
      async ({ px, py }) => {
        const path = '/src/gpu3d/renderer3d.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
        const host = document.querySelector('voxstrata-viewer')
        const canvas = host?.shadowRoot?.querySelector('.mesh-view3d canvas')
        if (!canvas) throw new Error('no 3D canvas')
        const frame = () => new Promise((done) => requestAnimationFrame(done))
        let rests = 0
        let last = performance.now()
        for (let k = 10; k >= 0; k--) {
          const now = performance.now()
          // the wait of the probe (80 ms) passed since the move before
          if (k < 10 && now - last >= 80) rests++
          last = now
          canvas.dispatchEvent(
            new PointerEvent('pointermove', {
              clientX: px + 2 * k,
              clientY: py,
              pointerType: 'mouse',
              pointerId: 1,
              bubbles: true,
            }),
          )
          await frame()
          await frame()
        }
        return { rests, stats: module.renderer3dStats() }
      },
      { px: x, py: y },
    )
    expect(moving.stats.picks - before.picks).toBeLessThanOrEqual(moving.rests)
    // at rest: one pick, and no frame drawn for it
    const probe = page.locator('.probe-cursor').first()
    await expect(probe).toHaveAttribute('data-value', /./)
    const after = await stats()
    expect(after.picks).toBe(moving.stats.picks + 1)
    expect(after.frames).toBe(before.frames)
    const value = Number(await probe.getAttribute('data-value'))
    expect(Math.abs(value - box3dField('S', ...target, 0))).toBeLessThanOrEqual(0.01)
  })

  test('a point in the part the clip removes is faded', async ({ page }) => {
    // on the cut face, below it, and above the plane where the clip removes the mesh: drawn there
    // as on the 2D slice off its plane, faded
    await open3d(
      page,
      boxUrl,
      `&cam=${FROM_ABOVE}&slice=z:222&pins=210.3,333.3,222;300,300,100;300,300,500`,
      scene3d('z:222'),
    )
    const markers = page.locator('.pin-marker')
    await expect(markers).toHaveCount(3)
    /** Each marker faded or not, in the order of the points. */
    const faded = async (expected: boolean[]) => {
      for (const [k, off] of expected.entries()) {
        if (off) await expect(markers.nth(k)).toHaveClass(/\boff\b/)
        else await expect(markers.nth(k)).not.toHaveClass(/\boff\b/)
      }
    }
    await faded([false, false, true])
    // the other side kept: the point below is removed, the one above kept
    await flipButton(page).click()
    await drawn(page, ['field:S'], 0, scene3d('z:222', 'above'))
    await faded([false, true, false])
    // without the clip none is
    await clipBox(page).uncheck()
    await drawn(page, ['field:S'], 0, '3d:off')
    await faded([false, false, false])
  })

  test('a click on a marker removes its point', async ({ page }) => {
    await open3d(
      page,
      boxUrl,
      `&cam=${FROM_ABOVE}&slice=z:222&pins=210.3,333.3,222`,
      scene3d('z:222'),
    )
    const marker = page.locator('.pin-marker')
    await expect(marker).toHaveCount(1)
    await expect(marker).not.toHaveClass(/behind/)
    const box = await marker.boundingBox()
    await page.mouse.click(
      (box?.x ?? 0) + (box?.width ?? 0) / 2,
      (box?.y ?? 0) + (box?.height ?? 0) / 2,
    )
    await expect(marker).toHaveCount(0)
    expect(param(page, 'pins')).toBeNull()
  })

  test('the keys of the canvas reset the view', async ({ page }) => {
    await open3d(page, boxUrl, '')
    const fitted = await settled(page)
    const canvas = page.locator(CANVAS3D)
    await expect(canvas).toHaveAttribute('aria-keyshortcuts', /ArrowLeft.*Home/)
    await expect(canvas).toHaveAccessibleDescription(/the arrows turn/)
    // focused: its ring in the picture before as after
    await canvas.focus()
    const start = await shot3d(page)
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('Shift+ArrowUp')
    expect(await settled(page)).not.toBe(fitted)
    await expect(page).toHaveURL(/[?&]cam=/)
    await page.keyboard.press('Home')
    expect(await settled(page)).toBe(fitted)
    await expect(page).not.toHaveURL(/[?&]cam=/)
    expect((await shot3d(page)).data.equals(start.data)).toBe(true)
    await page.keyboard.press('-')
    expect(await settled(page)).not.toBe(fitted)
    await page.keyboard.press('0')
    expect(await settled(page)).toBe(fitted)
  })

  test('values of the URL the view does not know are said and rewritten', async ({ page }) => {
    await open(page, boxUrl, '&view=4d&mode=cloud&clip=maybe&side=left&cam=abc')
    // told, not alerted: in a region of the status, no alert
    const notes = page.locator('.stage-notices .stage-notice')
    await expect(page.locator('.stage-notices')).toHaveAttribute('role', 'status')
    await expect(notes.first()).toBeVisible()
    await expect(page.getByRole('alert')).toHaveCount(0)
    for (const text of [
      'The view 4d is not known: the 2D slice is shown.',
      'The 3D mode cloud is not known: the cutaway is shown.',
      'The clip maybe is neither on nor off: the clip is on.',
      'The side left is neither below nor above: the side below is kept.',
      'The camera abc is not one: the default view is shown.',
    ]) {
      await expect(notes.filter({ hasText: text })).toHaveCount(1)
    }
    expect(param(page, 'view')).toBe('2d')
    expect(param(page, 'mode')).toBe('cutaway')
    expect(param(page, 'clip')).toBe('on')
    expect(param(page, 'side')).toBe('below')
    expect(param(page, 'cam')).toBeNull()
    // a choice of the user ends its note
    await viewRadio(page, '3D view').click()
    await drawn(page, ['field:S'], 0, scene3d('z:300'))
    await expect(notes.filter({ hasText: 'The view 4d' })).toHaveCount(0)
    await expect(notes.filter({ hasText: 'The 3D mode cloud' })).toHaveCount(1)
    // the 2D view with a mode it does not know says so too
    await open(page, boxUrl, '&view=2d&mode=cloud')
    await expect(notes).toHaveText(['The 3D mode cloud is not known: the cutaway is shown.'])
    expect(param(page, 'mode')).toBe('cutaway')
  })

  test('a moved clip keeps the view, in the address and on a resize', async ({ page }) => {
    await open3d(page, boxUrl, '')
    const fitted = await settled(page)
    expect(param(page, 'cam')).toBeNull()
    await sliceSlider(page).focus()
    await page.keyboard.press('PageDown')
    await drawn(page, ['field:S'], 0, scene3d('z:240'))
    // the view as it was, now one of its own: in the address
    expect(await settled(page)).toBe(fitted)
    await expect(page).toHaveURL(/[?&]cam=[-\d.,]+(&|$)/)
    expect(param(page, 'cam')).toBe(fitted)
    // a link opens the same picture
    await page.reload()
    await drawn(page, ['field:S'], 0, scene3d('z:240'), 20_000)
    expect(await settled(page)).toBe(fitted)
    // a resize leaves it: compared once the canvas has its new size and a frame of it is drawn
    const before = await page.locator(CANVAS3D).boundingBox()
    await page.setViewportSize({ width: 1100, height: 760 })
    await expect
      .poll(async () => (await page.locator(CANVAS3D).boundingBox())?.width)
      .not.toBe(before?.width)
    await page.evaluate(
      () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
    )
    await drawn(page, ['field:S'], 0, scene3d('z:240'))
    expect(await settled(page)).toBe(fitted)
  })

  test('a camera which comes with another store is kept', async ({ page }) => {
    const slab = `${server.url}slab/result.zarr`
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}`)
    const cam = '32,32,4.7,-90,60,400'
    await page.evaluate(
      ({ url, at }) => {
        const viewer = document.querySelector('voxstrata-viewer')
        viewer?.setAttribute('cam', at)
        viewer?.setAttribute('result', url)
      },
      { url: slab, at: cam },
    )
    await drawn(page, ['field:S'], 0, scene3d('z:4.7'), 20_000)
    expect(await settled(page)).toBe('32.0,32.0,4.7,-90.0,60.0,400.0')
    // the other order alike
    await page.evaluate(
      ({ url, at }) => {
        const viewer = document.querySelector('voxstrata-viewer')
        viewer?.setAttribute('result', url)
        viewer?.setAttribute('cam', at)
      },
      { url: boxUrl, at: FROM_ABOVE },
    )
    await drawn(page, ['field:S'], 0, scene3d('z:300'), 20_000)
    expect(await settled(page)).toBe('300.0,300.0,300.0,-90.0,89.4,2400.0')
  })

  test('another store forgets the camera', async ({ page }) => {
    const slab = `${server.url}slab/result.zarr`
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}`)
    expect(param(page, 'cam')).toBe(FROM_ABOVE)
    await page.evaluate((url) => {
      document.querySelector('voxstrata-viewer')?.setAttribute('result', url)
    }, slab)
    await drawn(page, ['field:S'], 0, scene3d('z:4.7'), 20_000)
    expect(param(page, 'cam')).toBeNull()
    expect(param(page, 'view')).toBe('3d')
    // the default view of the slab, fitted to it
    const rect = await page.locator(CANVAS3D).boundingBox()
    const kept = keptBox(SLAB_BOUNDS, { axis: 2, position: 4.7 }, true, 'below')
    const o = defaultOrbit(kept, (rect?.width ?? 1) / (rect?.height ?? 1))
    const cam = parseOrbit(await settled(page))
    expect(cam?.distance).toBeCloseTo(o.distance, 0)
  })

  for (const [width, height] of [
    [1280, 800],
    [390, 844],
  ] as const) {
    for (const theme of ['light', 'dark']) {
      test(`looks right at ${String(width)} px, ${theme}`, async ({ page }, testInfo) => {
        await page.setViewportSize({ width, height })
        await open3d(
          page,
          boxUrl,
          `&theme=${theme}&vars=S,P&pins=210.3,333.3,300;600,200,150&slice=z:300`,
          scene3d('z:300'),
          ['field:S', 'field:P'],
        )
        await expect(page.locator('.pin-marker')).toHaveCount(4)
        // every control of the slice bar inside the page, nothing wider than it
        for (const control of [
          viewRadio(page, '2D slice'),
          viewRadio(page, '3D view'),
          clipBox(page),
          axisButton(page, 'x'),
          axisButton(page, 'z'),
          flipButton(page),
          sliceSlider(page),
          sliceField(page),
        ]) {
          const box = await control.boundingBox()
          expect((box?.x ?? -1) >= 0 && (box?.x ?? 0) + (box?.width ?? 0) <= width).toBe(true)
        }
        const scroll = await page.evaluate(() => document.documentElement.scrollWidth)
        expect(scroll).toBeLessThanOrEqual(width)
        await review(page, testInfo, `view3d-${String(width)}-${theme}.png`)
      })
    }
  }
})

// What the 3D view tells its host: a camera which comes with another store, in either order of
// the attributes, is that store's, and the host is not told that it was forgotten.
test.describe('a log colour scale on a 3D store', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  /** S is 31.6 at this point of the slice z = 300: half way along [1, 1000] in log. */
  const AT: Vec3 = [(600 * 30.6) / 999, 337.5, 300]
  const worst = (a: readonly number[], b: readonly number[]) =>
    Math.max(...a.map((v, c) => Math.abs(v - (b[c] ?? 0))))
  /** The best match to `expected` of the 3 x 3 pixels of `png` about the page point `xy`. */
  async function bestAround(
    page: Page,
    canvas: string,
    png: PNG,
    [x, y]: [number, number],
    expected: [number, number, number],
  ): Promise<number> {
    const rect = await page.locator(canvas).boundingBox()
    if (!rect) throw new Error('no canvas')
    let best = Infinity
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const i = 4 * ((Math.floor(y - rect.y) + dy) * png.width + Math.floor(x - rect.x) + dx)
        best = Math.min(
          best,
          worst([png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0], expected),
        )
      }
    }
    return best
  }

  test('the_log_switch_colours_decades_evenly', async ({ page }) => {
    const middle = sampleColormap(colormaps.viridis, 0.5)
    const linear = sampleColormap(colormaps.viridis, 30.6 / 999)
    const viewer = page.locator('.viewer')
    const legend = page.locator('.legend').first()
    const logBox = legend.getByRole('checkbox', { name: 'Log scale of S' })
    // the slice: linear, then log
    await open(page, decadesUrl)
    await expect(viewer).toHaveAttribute('data-drawn-range', '1,1000')
    const onSlice = await pagePoint(page, [AT[0], AT[1]], 2)
    expect(await bestAround(page, CANVAS, await shot(page), onSlice, linear)).toBeLessThanOrEqual(2)
    await logBox.check()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'log')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    await expect(viewer).toHaveAttribute('data-drawn-range', '1,1000')
    expect(await bestAround(page, CANVAS, await shot(page), onSlice, middle)).toBeLessThanOrEqual(2)
    await expect(legend.locator('.note')).toContainText('log')
    // the 3D view's cut face, from above: the same colours
    const cam = '300,300,300,-90,89.4,1200'
    await open3d(page, decadesUrl, `&cam=${cam}&slice=z:300`)
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await logBox.check()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'log')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const above = orbitOf(cam)
    const onFace = await toPage(page, above, AT)
    expect(
      await bestAround(page, CANVAS3D, await shot3d(page), onFace, middle),
    ).toBeLessThanOrEqual(2)
    await logBox.uncheck()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    expect(
      await bestAround(page, CANVAS3D, await shot3d(page), onFace, linear),
    ).toBeLessThanOrEqual(2)
  })
})

test.describe('the 3D view and its host', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('a camera which comes with another store is not forgotten', async ({ page }) => {
    const slab = `${server.url}slab/result.zarr`
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}`)
    await page.evaluate(() => {
      const told: string[] = []
      Object.assign(window, { told })
      document.querySelector('voxstrata-viewer')?.addEventListener('cam', (event) => {
        told.push((event as CustomEvent<[string]>).detail[0])
      })
    })
    const told = () => page.evaluate(() => (window as unknown as { told: string[] }).told.splice(0))
    for (const [first, url, cam, scene, shown] of [
      ['cam', slab, '32,32,4.7,-90,60,400', 'z:4.7', '32.0,32.0,4.7,-90.0,60.0,400.0'],
      ['result', boxUrl, FROM_ABOVE, 'z:300', '300.0,300.0,300.0,-90.0,89.4,2400.0'],
    ] as const) {
      await page.evaluate(
        ({ order, store, at }) => {
          const viewer = document.querySelector('voxstrata-viewer')
          for (const name of order === 'cam' ? ['cam', 'result'] : ['result', 'cam']) {
            viewer?.setAttribute(name, name === 'cam' ? at : store)
          }
        },
        { order: first, store: url, at: cam },
      )
      await drawn(page, ['field:S'], 0, scene3d(scene), 20_000)
      expect(await settled(page)).toBe(shown)
      // the host's camera is not taken back: no default view told (at most the camera shown, in
      // the form of the URL)
      for (const text of await told()) expect(text).toBe(shown)
    }
  })
})

// The 3D view on a phone, by touch: one finger turns, two pinch and pan, a lifted finger of two
// leaves the other turning; a tap pins once no second tap follows, a double tap resets, a tap
// beside a marker highlights it and a second removes its point.
test.describe('the 3D view by touch', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true })

  /**
   * The fingers `from` (page px) moved to `to` in `steps` (by CDP, as a touch screen sends them),
   * then lifted, or (`keep`) all but the first of them lifted, which then moves by `then`.
   */
  async function fingers(
    page: Page,
    from: [number, number][],
    to: [number, number][],
    lift?: { keep: true; then: [number, number] },
  ): Promise<void> {
    const cdp = await page.context().newCDPSession(page)
    const at = (t: number) =>
      from.map(([x, y], id) => {
        const [tx, ty] = to[id] ?? [x, y]
        return { x: x + t * (tx - x), y: y + t * (ty - y), id }
      })
    const steps = 8
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: at(0) })
    for (let k = 1; k <= steps; k++) {
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: at(k / steps) })
    }
    if (lift) {
      // the others lifted (a touch end names the points which end), the first one moving on
      const [first = { x: 0, y: 0, id: 0 }, ...others] = at(1)
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: others })
      for (let k = 1; k <= steps; k++) {
        const t = k / steps
        const point = { x: first.x + t * lift.then[0], y: first.y + t * lift.then[1], id: 0 }
        await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [point] })
      }
    }
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    await cdp.detach()
  }

  /** The middle of the canvas of the first panel, page px. */
  async function middle(page: Page): Promise<[number, number]> {
    const rect = await page.locator(CANVAS3D).boundingBox()
    return [(rect?.x ?? 0) + (rect?.width ?? 0) / 2, (rect?.y ?? 0) + (rect?.height ?? 0) / 2]
  }

  test('one finger turns, two pinch and pan, one of two lifted turns', async ({ page }) => {
    await open3d(page, boxUrl, '')
    const fitted = orbitOf(await settled(page))
    const [x, y] = await middle(page)
    const deg = (r: number) => (r * 180) / Math.PI
    // one finger, 100 px to the right: the turn of a drag (0.005 rad a px)
    await fingers(page, [[x - 50, y]], [[x + 50, y]])
    const turned = orbitOf(await settled(page))
    expect(deg(turned.yaw - fitted.yaw)).toBeCloseTo(deg(-0.5), 0)
    expect(turned.distance).toBe(fitted.distance)
    await expect(page).toHaveURL(/[?&]cam=[-\d.,]+(&|$)/)
    // two fingers apart, from 60 to 180 px about the same middle: 3 times nearer
    await fingers(
      page,
      [
        [x - 30, y],
        [x + 30, y],
      ],
      [
        [x - 90, y],
        [x + 90, y],
      ],
    )
    const pinched = orbitOf(await settled(page))
    expect(pinched.distance / turned.distance).toBeCloseTo(1 / 3, 2)
    expect(pinched.yaw).toBe(turned.yaw)
    expect(pinched.target).toEqual(turned.target)
    // two fingers together 60 px to the right: the scene follows, as near as it was
    await fingers(
      page,
      [
        [x - 30, y],
        [x + 30, y],
      ],
      [
        [x + 30, y],
        [x + 90, y],
      ],
    )
    const panned = orbitOf(await settled(page))
    expect(panned.distance).toBeCloseTo(pinched.distance, 0)
    expect(panned.yaw).toBe(pinched.yaw)
    const moved = Math.hypot(...panned.target.map((v, a) => v - (pinched.target[a] ?? 0)))
    const rect = await page.locator(CANVAS3D).boundingBox()
    const perPx = (2 * pinched.distance * Math.tan(Math.PI / 12)) / (rect?.height ?? 1)
    expect(moved / perPx).toBeCloseTo(60, 0)
    // a pinch whose second finger lifts: the first turns on, 40 px to the left
    await fingers(
      page,
      [
        [x - 30, y],
        [x + 30, y],
      ],
      [
        [x - 30, y],
        [x + 30, y],
      ],
      { keep: true, then: [-40, 0] },
    )
    const handed = orbitOf(await settled(page))
    expect(deg(handed.yaw - panned.yaw)).toBeCloseTo(deg(0.2), 0)
    // and none of it pinned a point
    expect(param(page, 'pins')).toBeNull()
  })

  test('a tap pins, a double tap resets', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&slice=z:222`, scene3d('z:222'))
    const above = orbitOf(FROM_ABOVE)
    const target: Vec3 = [210.3, 333.3, 222]
    const [x, y] = await toPage(page, above, target)
    await page.touchscreen.tap(x, y)
    // once no second tap follows: the point of the cut face, on the plane
    await expect(page).toHaveURL(/[?&]pins=[-\d.]+,[-\d.]+,222(&|$)/)
    await expect(page.locator('.pin-marker')).toHaveCount(1)
    const pinned = (param(page, 'pins') ?? '').split(',').map(Number) as Vec3
    const reach = await pixelUm(page, above, target)
    expect(Math.abs(pinned[0] - target[0])).toBeLessThanOrEqual(reach + 0.05)
    expect(Math.abs(pinned[1] - target[1])).toBeLessThanOrEqual(reach + 0.05)
    // the default view, moved by a finger, back by a double tap; which pins nothing
    await open3d(page, boxUrl, '')
    const fitted = await settled(page)
    const [mx, my] = await middle(page)
    await fingers(page, [[mx, my]], [[mx + 80, my + 30]])
    expect(await settled(page)).not.toBe(fitted)
    await page.touchscreen.tap(mx + 5, my + 5)
    await page.touchscreen.tap(mx + 15, my + 10)
    expect(await settled(page)).toBe(fitted)
    await expect(page).not.toHaveURL(/[?&]cam=/)
    // longer than the wait of a double tap: still no point
    await page.waitForTimeout(400)
    expect(param(page, 'pins')).toBeNull()
    await expect(page.locator('.pin-marker')).toHaveCount(0)
  })

  test('a tap beside a marker highlights it, a second removes its point', async ({ page }) => {
    await open3d(
      page,
      boxUrl,
      `&cam=${FROM_ABOVE}&slice=z:222&pins=210.3,333.3,222;400,200,222`,
      scene3d('z:222'),
    )
    const marker = page.locator('.pin-marker[data-pin="1"]')
    await expect(page.locator('.pin-marker')).toHaveCount(2)
    await expect(marker).not.toHaveClass(/behind/)
    const box = await marker.boundingBox()
    // a fingertip beside it, 14 px off its middle
    const [x, y] = [
      (box?.x ?? 0) + (box?.width ?? 0) / 2 + 12,
      (box?.y ?? 0) + (box?.height ?? 0) / 2 + 7,
    ]
    await page.touchscreen.tap(x, y)
    await expect(page.locator('.pin-marker.highlighted')).toHaveAttribute('data-pin', '1')
    await expect(page.locator('.pin-marker')).toHaveCount(2)
    // again: removed, the other kept
    await page.touchscreen.tap(x, y)
    await expect(page.locator('.pin-marker')).toHaveCount(1)
    await expect(page.locator('.pin-marker.highlighted')).toHaveCount(0)
    expect(param(page, 'pins')).toBe('400,200,222')
  })
})

// The 3D view of a mesh of the size of the tree block (1e5 um), whose coordinates the GPU holds
// relative to the mesh's centre: the cut face shows the field of the plane, a pick lands on the
// plane, and the edges of the faces behind the front faces stay hidden at the overview.
test.describe('the 3D view at 1e5 um', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the cut is the slice and a pick lands on the plane', async ({ page }) => {
    const cam = '50000,50000,12345.6,-90,89.4,200000'
    await open3d(page, blockUrl, `&cam=${cam}&slice=z:12345.6`, scene3d('z:12345.6'))
    const above = orbitOf(cam)
    const S = (p: Vec3) => box3dField('S', ...p, 0)
    // inside the Kuhn triangles of the cubes of 20,000 um, off their edges
    const points: Vec3[] = []
    for (let i = 1; i < 4; i++) {
      for (let j = 1; j < 4; j++) points.push([20_000 * i + 5_333, 20_000 * j + 13_333, 12345.6])
    }
    expect(await worstColour(page, above, points, S)).toBeLessThanOrEqual(2)
    // a click on the cut face pins its point: exactly on the plane, within the pixel's um
    const target: Vec3 = [30123.4, 50321.7, 12345.6]
    await page.mouse.click(...(await toPage(page, above, target)))
    await expect(page).toHaveURL(/[?&]pins=[-\d.]+,[-\d.]+,12345\.6(&|$)/)
    const pinned = (param(page, 'pins') ?? '').split(',').map(Number) as Vec3
    const reach = await pixelUm(page, above, target)
    expect(Math.abs(pinned[0] - target[0])).toBeLessThanOrEqual(reach + 0.05)
    expect(Math.abs(pinned[1] - target[1])).toBeLessThanOrEqual(reach + 0.05)
    const course = page.locator('.course .point')
    await expect(course).toHaveCount(2)
    for (let t = 0; t < 2; t++) {
      relative1e6(
        Number(await course.nth(t).getAttribute('data-value')),
        box3dField('S', ...pinned, t),
      )
    }
  })

  test('edges behind the front faces stay hidden at the overview', async ({ page }, testInfo) => {
    // the block with a cavity under its top layer of cubes, 2,500 um below the top face, against
    // the whole block: the cavity's floor and walls face the eye, behind the top face or the cut
    // face, and nothing of them (their faces, their edges) may show through: with the clip off,
    // with the cut above the cavity, and with the cut 1 um above its top, where the cavity's walls
    // end within the lift of their lines from the cut face. The two pictures are the same, to the
    // last bit: the two meshes number their tetrahedra otherwise, so that the GPU's slice appends
    // the cut's segments in another order (as no two slices keep one), which the lines of the cut
    // do not show.
    for (const [query, scene] of [
      ['&clip=off', '3d:off'],
      ['&slice=z:18000', scene3d('z:18000')],
      ['&slice=z:17501', scene3d('z:17501')],
    ] as const) {
      await open3d(page, solidUrl, query, scene)
      const solid = await shot3d(page)
      const cam = await settled(page)
      await open3d(page, hollowUrl, query, scene)
      expect(await settled(page)).toBe(cam)
      const hollow = await shot3d(page)
      let differ = 0
      for (let k = 0; k < solid.data.length; k += 4) {
        if (diffAt(solid, hollow, k) > 0) differ++
      }
      if (differ > 0) {
        const name = scene.replaceAll(':', '-')
        await writeFile(testInfo.outputPath(`solid-${name}.png`), PNG.sync.write(solid))
        await writeFile(testInfo.outputPath(`hollow-${name}.png`), PNG.sync.write(hollow))
      }
      expect(differ, `pixels which differ, ${query}`).toBe(0)
    }
  })

  test('edges meet at the concave corners of a cavity', async ({ page }) => {
    // the cavity opened by the cut, looked into at its far corner, where its floor and two walls
    // meet (a concave vertex): the edges of the floor and the walls reach the corner, each
    // drawn on its own face up to it, no notch where the faces meet
    const corner: Vec3 = [25_000, 75_000, 15_000]
    const cam = `${corner.join(',')},-45,50,40000`
    const query = `&slice=z:16250&cam=${cam}`
    await open3d(page, hollowUrl, query, scene3d('z:16250'))
    const on = await shot3d(page)
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:on /)
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    // the frame without the edges drawn
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:off /)
    const off = await shot3d(page)
    expect(off.data.equals(on.data)).toBe(false)
    const o = orbitOf(cam)
    const um = await pixelUm(page, o, corner)
    // along the floor's two edges and the walls' edge out of the corner, 1 to 4 px from it
    for (const along of [
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, 1],
    ] as const) {
      for (let px = 1; px <= 4; px++) {
        const p: Vec3 = [0, 1, 2].map((a) => corner[a as 0] + along[a as 0] * px * um) as Vec3
        // the pixel the edge passes through, alone: a pixel beside it could be another edge's
        const [x, y] = canvasPx(o, on.width, on.height, p)
        const k = 4 * (Math.floor(y) * on.width + Math.floor(x))
        expect(
          diffAt(on, off, k),
          `the edge along ${String(along)} at ${String(px)} px`,
        ).toBeGreaterThan(8)
      }
    }
  })
})

/** The px of a canvas `width` x `height` where the point `p` (um) is drawn under the orbit `o`. */
function canvasPx(o: Orbit, width: number, height: number, p: Vec3): [number, number] {
  const q = project(o, width / height, p)
  if (!q) throw new Error('behind the eye')
  return [((q[0] + 1) / 2) * width, ((1 - q[1]) / 2) * height]
}

/** The largest difference of a channel of two pictures at the byte `k` of a pixel. */
function diffAt(a: PNG, b: PNG, k: number): number {
  return Math.max(...[0, 1, 2].map((c) => Math.abs((a.data[k + c] ?? 0) - (b.data[k + c] ?? 0))))
}

// The iso mode of the 3D view: the iso-surfaces of each panel's variable at its own levels, in
// its legend, under the boundary seen through by the opacity slider; in the URL.
test.describe('the iso mode', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  const modeSelect = (page: Page) => page.getByRole('combobox', { name: '3D mode' })
  const isoInput = (page: Page, k: number, label = 'S') =>
    page.getByLabel(`Iso level ${String(k)} of ${label}`)
  const opacitySlider = (page: Page) => page.getByLabel('Tissue opacity')
  /** The edges off: the iso-surfaces alone without the boundary, its edges not over them. */
  const noEdges = (page: Page) => page.getByRole('checkbox', { name: 'Edges' }).uncheck()

  /** The range of the legend of panel `panel`. */
  async function legendRange(page: Page, panel = 0): Promise<[number, number]> {
    const legend = page.locator('.legend').nth(panel)
    return [
      Number(await legend.getAttribute('data-lo')),
      Number(await legend.getAttribute('data-hi')),
    ]
  }

  /**
   * The pixels of `a` and `b` which differ inside the mesh: those whose 3 x 3 neighbours are all
   * covered in `b` (not the background).
   */
  function differInside(a: PNG, b: PNG): number {
    const at = (x: number, y: number) => 4 * (y * b.width + x)
    const bg = b.data.subarray(0, 3).join()
    const isBg = (x: number, y: number) => b.data.subarray(at(x, y), at(x, y) + 3).join() === bg
    let n = 0
    for (let y = 1; y < b.height - 1; y++) {
      for (let x = 1; x < b.width - 1; x++) {
        let inside = true
        for (let dy = -1; dy <= 1 && inside; dy++) {
          for (let dx = -1; dx <= 1 && inside; dx++) inside = !isBg(x + dx, y + dy)
        }
        const k = at(x, y)
        if (inside && !a.data.subarray(k, k + 3).equals(b.data.subarray(k, k + 3))) n++
      }
    }
    return n
  }

  /**
   * Writes `shot`, `reference`, the pixels which differ (red, over the reference in grey) and the
   * page to the test's results as `<name>-*.png`, for a failure (on CI) to be looked at.
   */
  async function writeDiff(
    page: Page,
    testInfo: TestInfo,
    name: string,
    shot: PNG,
    reference: PNG,
  ): Promise<void> {
    const diff = new PNG({ width: reference.width, height: reference.height })
    for (let k = 0; k < diff.data.length; k += 4) {
      const same = shot.data.subarray(k, k + 3).equals(reference.data.subarray(k, k + 3))
      const [r = 0, g = 0, b = 0] = reference.data.subarray(k, k + 3)
      const grey = Math.round((r + g + b) / 6)
      diff.data.set(same ? [grey, grey, grey, 255] : [255, 0, 0, 255], k)
    }
    const write = (suffix: string, png: PNG) =>
      writeFile(testInfo.outputPath(`${name}-${suffix}.png`), PNG.sync.write(png))
    await write('reference', reference)
    await write('shot', shot)
    await write('diff', diff)
    await review(page, testInfo, `${name}-page.png`)
  }

  /** `shot` is `reference` inside the mesh (`differInside`); else both written (`writeDiff`). */
  async function expectSameInside(
    page: Page,
    testInfo: TestInfo,
    name: string,
    shot: PNG,
    reference: PNG,
  ): Promise<void> {
    const n = differInside(shot, reference)
    if (n > 0) await writeDiff(page, testInfo, name, shot, reference)
    expect(n, `pixels inside the mesh unlike the reference (${name}-*.png)`).toBe(0)
  }

  /** The default levels of panel `panel`: 25, 50 and 75 % of its colour range now. */
  async function defaultsOf(page: Page, panel = 0): Promise<number[]> {
    return autoLevels(DEFAULT_ISO, await legendRange(page, panel)) as number[]
  }

  /** The cell value `protein` of the box at time index `t`, per tetrahedron. */
  function protein(t: number): Float64Array {
    const out = new Float64Array(BOX.centroids.length / 3)
    for (let c = 0; c < out.length; c++) {
      const [x = 0, y = 0, z = 0] = BOX.centroids.subarray(3 * c, 3 * c + 3)
      out[c] = box3dCells(x, y, z, t)
    }
    return out
  }

  /** The lowest and the highest of the finite `values`. */
  function spanOf(values: Float64Array): [number, number] {
    const finite = [...values].filter(Number.isFinite)
    return [Math.min(...finite), Math.max(...finite)]
  }

  /** Moves the time to index `t` by the slider, until the panels of `layers` show it. */
  async function toTime(page: Page, t: number, layers: string[], scene: string): Promise<void> {
    await page.getByRole('slider', { name: 'Time' }).fill(String(t))
    await drawn(page, layers, t, scene)
  }

  /** Waits until panel `panel` shows the iso-surfaces of `levels`. */
  async function isoDrawn(page: Page, levels: number[], panel = 0): Promise<void> {
    await expect(page.locator('.mesh-view3d').nth(panel)).toHaveAttribute(
      'data-iso',
      levels.map(String).join(','),
    )
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
  }

  test('iso levels default to 25/50/75 % of the colour range, and follow it', async ({ page }) => {
    await open3d(page, boxUrl, '')
    await expect(isoInput(page, 1)).toHaveCount(0)
    await modeSelect(page).selectOption('iso')
    expect(param(page, 'mode')).toBe('iso')
    // S of all times spans 0 to 6.6
    expect(await legendRange(page)).toEqual([0, 6.6])
    const levels = [1.65, 3.3, 4.95]
    expect(await defaultsOf(page)).toEqual(levels)
    for (const [k, text] of ['1.65', '3.30', '4.95'].entries()) {
      await expect(isoInput(page, k + 1)).toHaveValue(text)
      // in the soft colour of what follows the range
      await expect(isoInput(page, k + 1)).toHaveClass(/\bauto\b/)
    }
    await isoDrawn(page, levels)
    // the default levels are none in the URL
    expect(param(page, 'iso')).toBeNull()
    await expect(page.locator(CANVAS3D)).toHaveAttribute(
      'aria-label',
      /^S in 3D, cut at z = 300\.0 µm, iso-surfaces at 1\.65, 3\.30 and 4\.95\smM, at /,
    )
    // the range of all times: the same levels at another time
    await toTime(page, 2, ['field:S'], scene3d('z:300'))
    await isoDrawn(page, levels)
    // the range of this time (S at t = 2 from 2 to 5.6): they follow it, and the time
    await page.getByRole('combobox', { name: 'Range of S' }).selectOption('time')
    await isoDrawn(page, [2.9, 3.8, 4.7])
    await expect(isoInput(page, 1)).toHaveValue('2.90')
    await toTime(page, 1, ['field:S'], scene3d('z:300'))
    await isoDrawn(page, [1.9, 2.8, 3.7])
    expect(param(page, 'iso')).toBeNull()
  })

  test('an edited level stays in units when the range changes', async ({ page }) => {
    await open3d(page, boxUrl, '&mode=iso')
    await isoDrawn(page, [1.65, 3.3, 4.95])
    await isoInput(page, 1).fill('2')
    await isoInput(page, 1).press('Enter')
    expect(param(page, 'iso')).toBe('2,,')
    await expect(isoInput(page, 1)).not.toHaveClass(/\bauto\b/)
    // the range of this time (0 to 3.6): the others follow it, the one entered stays
    await page.getByRole('combobox', { name: 'Range of S' }).selectOption('time')
    await expect(page.locator('.legend').first()).toHaveAttribute('data-hi', '3.6')
    await expect(isoInput(page, 1)).toHaveValue('2.00')
    await expect(isoInput(page, 2)).toHaveValue('1.80')
    await expect(isoInput(page, 3)).toHaveValue('2.70')
    await isoDrawn(page, [2, 1.8, 2.7])
    // a level emptied is off
    await isoInput(page, 2).fill('')
    await isoInput(page, 2).press('Enter')
    expect(param(page, 'iso')).toBe('2,off,')
    await isoDrawn(page, [2, 2.7])
    // under the range of all times, at another time, then a reload of the address: the same
    // levels, the same picture (the range's mode is not in the address: all times again)
    await page.getByRole('combobox', { name: 'Range of S' }).selectOption('all')
    await toTime(page, 2, ['field:S'], scene3d('z:300'))
    await isoDrawn(page, [2, 4.95])
    const before = await shot3d(page)
    await page.reload()
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    await drawn(page, ['field:S'], 2, scene3d('z:300'), 20_000)
    await isoDrawn(page, [2, 4.95])
    await expect(isoInput(page, 1)).toHaveValue('2.00')
    await expect(isoInput(page, 2)).toHaveValue('')
    await expect(isoInput(page, 3)).toHaveValue('4.95')
    expect(param(page, 'iso')).toBe('2,off,')
    expect(differ(await shot3d(page), before)).toBe(false)
  })

  test('a field uniform at the first time draws its iso-surfaces at the later ones', async ({
    page,
  }) => {
    // S is 0.5 everywhere at t = 0 (but for its last digit), as the GED block's fields
    await open3d(page, stillUrl, '&clip=off', '3d:off')
    await modeSelect(page).selectOption('iso')
    // the range of all times, 0.5 to 6.6: levels there, which nothing at t = 0 reaches
    const levels = await defaultsOf(page)
    expect(await legendRange(page)).toEqual([0.5, 6.6])
    await isoDrawn(page, levels)
    expect(param(page, 'iso')).toBeNull()
    await expect(page.locator('.stage-notices')).toContainText(
      /No iso-surface of S at 0\ss: its values are uniform there \(0\.500\smM\)\./,
    )
    await opacitySlider(page).fill('0')
    await noEdges(page)
    // played on: the same levels, drawn at each later time, and nothing said
    for (const t of [1, 2, 3]) {
      await toTime(page, t, ['field:S'], '3d:off')
      await isoDrawn(page, levels)
      await expect(page.locator('.stage-notice')).toHaveCount(0)
      await expect.poll(async () => covered(await shot3d(page))).toBeGreaterThan(0.05)
    }
    // the range of this time at t = 0 has no width: no default levels, which is said
    await toTime(page, 0, ['field:S'], '3d:off')
    await page.getByRole('combobox', { name: 'Range of S' }).selectOption('time')
    const why = new RegExp(
      'S is uniform at 0\\ss \\(0\\.500\\smM\\): its default iso levels, of the colour range of ' +
        'this time, are drawn at the times where it varies\\.',
    )
    await expect(page.locator('.stage-notices')).toContainText(why)
    await expect(page.locator(CANVAS3D)).toHaveAttribute('aria-label', why)
    await isoDrawn(page, [])
    for (const k of [1, 2, 3]) await expect(isoInput(page, k)).toHaveValue('')
    await toTime(page, 1, ['field:S'], '3d:off')
    await isoDrawn(page, [1.9, 2.8, 3.7])
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('a field uniform at the times written so far says so, and draws once it varies', async ({
    page,
  }) => {
    // the box of stillUrl, written up to t = 0 (S uniform there), then to its end
    const growing = join(dir, 'still-growing')
    await fixtureBox3d(growing, { n: BOX_N, times: TIMES, written: 1, field: still })
    await open3d(page, `${server.url}still-growing/result.zarr`, '&clip=off&mode=iso', '3d:off')
    await expect(page.locator('.state .status')).toHaveText('1 of 4 times written')
    const why =
      'S is uniform at the one time written so far (0.500\u00a0mM): ' +
      'it has no default iso levels yet.'
    await expect(page.locator('.stage-notices')).toHaveText(why)
    await isoDrawn(page, [])
    await fixtureBox3d(growing, { n: BOX_N, times: TIMES, written: 4, field: still })
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(page.locator('.state .status')).toHaveText('4 times')
    // the range of all times now varies: its levels, which nothing at t = 0 reaches
    await expect.poll(() => legendRange(page)).toEqual([0.5, 6.6])
    await isoDrawn(page, await defaultsOf(page))
    await expect(page.locator('.stage-notices')).not.toContainText('is uniform at')
  })

  test('the iso mode opened again keeps the levels entered', async ({ page }) => {
    await open3d(page, boxUrl, '')
    await modeSelect(page).selectOption('iso')
    await isoDrawn(page, [1.65, 3.3, 4.95])
    await isoInput(page, 1).fill('2')
    await isoInput(page, 1).press('Enter')
    await isoInput(page, 2).fill('')
    await isoInput(page, 2).press('Enter')
    await isoDrawn(page, [2, 4.95])
    // the mode opened again: the entered level and the one emptied stay, the default one too
    await modeSelect(page).selectOption('cutaway')
    await modeSelect(page).selectOption('iso')
    await isoDrawn(page, [2, 4.95])
    await expect(isoInput(page, 1)).toHaveValue('2.00')
    await expect(isoInput(page, 2)).toHaveValue('')
    await expect(isoInput(page, 3)).toHaveValue('4.95')
    expect(param(page, 'iso')).toBe('2,off,')
  })

  test('the iso mode opened again keeps the levels of a link', async ({ page }) => {
    // a number or off in the link was entered (a default level is empty there): as one typed
    await open3d(page, boxUrl, '&mode=iso&iso=2,off,')
    await isoDrawn(page, [2, 4.95])
    await page.reload()
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    await isoDrawn(page, [2, 4.95])
    await modeSelect(page).selectOption('cutaway')
    await modeSelect(page).selectOption('iso')
    await isoDrawn(page, [2, 4.95])
    await expect(isoInput(page, 1)).toHaveValue('2.00')
    await expect(isoInput(page, 2)).toHaveValue('')
    await expect(isoInput(page, 3)).toHaveValue('4.95')
    expect(param(page, 'iso')).toBe('2,off,')
  })

  test('another store forgets the iso levels', async ({ page }) => {
    await open3d(page, boxUrl, '')
    await modeSelect(page).selectOption('iso')
    await isoInput(page, 1).fill('3.3')
    await isoInput(page, 1).press('Enter')
    await expect.poll(() => param(page, 'iso')).toBe('3.3,,')
    // the slab: its own default levels, of its colour range (S up to 1.83 there)
    await page.evaluate((url) => {
      document.querySelector('voxstrata-viewer')?.setAttribute('result', url)
    }, slabUrl)
    await drawn(page, ['field:S'], 0, scene3d('z:4.7'), 20_000)
    const slab = await defaultsOf(page)
    expect(slab[2]).toBeLessThan(1.83)
    await isoDrawn(page, slab)
    await expect.poll(() => param(page, 'iso')).toBeNull()
    // levels which come with another store are that store's
    await page.evaluate((url) => {
      const viewer = document.querySelector('voxstrata-viewer')
      viewer?.setAttribute('result', url)
      viewer?.setAttribute('iso', '3.3,off,off')
    }, boxUrl)
    await drawn(page, ['field:S'], 0, scene3d('z:300'), 20_000)
    await isoDrawn(page, [3.3])
    await expect(isoInput(page, 1)).toHaveValue('3.30')
    await expect(isoInput(page, 2)).toHaveValue('')
  })

  test('a failed table of the average leaves the iso-surfaces out, and says why', async ({
    page,
  }) => {
    // the worker of the average's table (and of its spans) fails each request
    await page.route(/average\.worker/, (route) =>
      route.fulfill({
        contentType: 'text/javascript',
        body: "self.onmessage = () => { throw new Error('no table here') }",
      }),
    )
    await open3d(page, boxUrl, '&vars=protein&mode=iso&iso=1,off,off&clip=off', '3d:off', [
      'cells:protein',
    ])
    await isoDrawn(page, [1])
    await expect(page.locator('.stage-notices')).toContainText(
      /The iso-surfaces could not be drawn \(.*no table here\)\./,
    )
    // the viewer goes on: the boundary drawn, the camera turns
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    expect(covered(await shot3d(page))).toBeGreaterThan(0.1)
    await page.locator(CANVAS3D).focus()
    await page.keyboard.press('ArrowLeft')
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await settled(page)
  })

  test('iso levels close together are labelled on the bar of the legend', async ({ page }) => {
    await open3d(page, boxUrl, '&mode=iso&iso=2.002,2,2.001')
    await isoDrawn(page, [2.002, 2, 2.001])
    const legend = page.locator('.legend').first()
    await expect(legend.locator('.iso-mark')).toHaveCount(3)
    // one place on the bar: each mark labelled by its field's number, in their order on the bar,
    // apart (at least 8 px between two labels: they read as numbers of their own, not one
    // number), over the bar and within it
    const labels = legend.locator('.iso-label-tick')
    await expect(labels).toHaveText(['2', '3', '1'])
    const bar = await legend.locator('.bar').boundingBox()
    const boxes = await Promise.all([0, 1, 2].map((k) => labels.nth(k).boundingBox()))
    for (const [k, box] of boxes.entries()) {
      expect(box).not.toBeNull()
      if (!box || !bar) continue
      expect(box.y + box.height).toBeLessThanOrEqual(bar.y)
      expect(box.x).toBeGreaterThanOrEqual(bar.x)
      expect(box.x + box.width).toBeLessThanOrEqual(bar.x + bar.width)
      const before = boxes[k - 1]
      if (before) expect(box.x).toBeGreaterThanOrEqual(before.x + before.width + 8)
    }
    await expect(labels.first()).toHaveAttribute('title', /^Iso level 2: 2\.00\smM$/)
    // levels apart: the marks alone
    await isoInput(page, 2).fill('5')
    await isoInput(page, 2).press('Enter')
    await isoInput(page, 3).fill('1')
    await isoInput(page, 3).press('Enter')
    await isoDrawn(page, [2.002, 5, 1])
    await expect(legend.locator('.iso-mark')).toHaveCount(3)
    await expect(labels).toHaveCount(0)
  })

  test('each panel has its own levels, in its units', async ({ page }) => {
    await open3d(page, boxUrl, '&vars=S,P&mode=iso&iso=1,,off;101,off,', scene3d('z:300'), [
      'field:S',
      'field:P',
    ])
    await expect(isoInput(page, 1)).toHaveValue('1.00')
    await expect(isoInput(page, 3)).toHaveValue('')
    await expect(isoInput(page, 1, 'P')).toHaveValue('101')
    await expect(isoInput(page, 2, 'P')).toHaveValue('')
    // the default ones of each in its own range
    const p = (await defaultsOf(page, 1))[2] ?? NaN
    await isoDrawn(page, [1, 3.3], 0)
    await isoDrawn(page, [101, p], 1)
    expect(param(page, 'iso')).toBe('1,,off;101,off,')
    // P gone: S's levels alone in the address
    await page.getByRole('button', { name: 'Remove P' }).click()
    await expect.poll(() => param(page, 'iso')).toBe('1,,off')
  })

  test('the boundary is see-through by the opacity slider', async ({ page }, testInfo) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&clip=off`, '3d:off')
    const cutaway = await shot3d(page)
    await modeSelect(page).selectOption('iso')
    await isoDrawn(page, [1.65, 3.3, 4.95])
    // opaque, the boundary hides the iso-surfaces: the picture of the cutaway, but for the
    // pixels of its outline, which the edges of its inner side drawn under it may touch
    await expectSameInside(page, testInfo, 'opaque', await shot3d(page), cutaway)
    await opacitySlider(page).fill('0.5')
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await expect.poll(async () => differ(await shot3d(page), cutaway)).toBe(true)
    const half = await shot3d(page)
    await opacitySlider(page).fill('0')
    await expect.poll(async () => differ(await shot3d(page), half)).toBe(true)
    await noEdges(page)
    // without the boundary: the iso-surfaces alone, in the box
    expect(covered(await shot3d(page))).toBeGreaterThan(0.1)
  })

  test('an opaque boundary is the cutaway at its silhouette, at any size of the canvas', async ({
    page,
  }, testInfo) => {
    // the inner side meets the outer one at the silhouette, seen edge-on there: it stays behind
    // in every sample of the pixels the silhouette crosses, wherever it crosses them (the canvas
    // a pixel wider each time); without lines, the whole picture is the cutaway's
    for (const width of [1280, 1281, 1282, 1283, 1284, 1285]) {
      await page.setViewportSize({ width, height: 800 })
      await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&clip=off`, '3d:off')
      await noEdges(page)
      await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
      await settled(page)
      const cutaway = await shot3d(page)
      await modeSelect(page).selectOption('iso')
      await isoDrawn(page, [1.65, 3.3, 4.95])
      const shot = await shot3d(page)
      const name = `opaque-${String(width)}`
      const same = shot.data.equals(cutaway.data)
      if (!same) await writeDiff(page, testInfo, name, shot, cutaway)
      expect(same, `the picture of the iso mode at ${String(width)} px (${name}-*.png)`).toBe(true)
    }
  })

  test('iso colours are their levels', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&clip=off&mode=iso&iso=2,off,off`, '3d:off')
    await opacitySlider(page).fill('0')
    await noEdges(page)
    await isoDrawn(page, [2])
    // the plane x + 2y + 3z = 2000 at t = 0, lit by the light at the camera on its normal
    const o = orbitOf(FROM_ABOVE)
    const e = eye(o)
    const normal: Vec3 = [1 / Math.sqrt(14), 2 / Math.sqrt(14), 3 / Math.sqrt(14)]
    const toEye = e.map((v, a) => v - (o.target[a] ?? 0))
    const cos =
      Math.abs(toEye.reduce((s, v, a) => s + v * (normal[a] ?? 0), 0)) / Math.hypot(...toEye)
    const lit = HEADLIGHT.ambient + HEADLIGHT.diffuse * cos
    const [lo, hi] = await legendRange(page)
    const expected = sampleColormap(colormaps.viridis, (2 - lo) / (hi - lo)).map((c) => c * lit)
    const png = await shot3d(page)
    const rect = await page.locator(CANVAS3D).boundingBox()
    let checked = 0
    for (let x = 40; x <= 560; x += 40) {
      for (let y = 40; y <= 560; y += 40) {
        const z = (2000 - x - 2 * y) / 3
        if (z < 30 || z > 570) continue
        const [px, py] = await toPage(page, o, [x, y, z])
        const k =
          4 * (Math.floor(py - (rect?.y ?? 0)) * png.width + Math.floor(px - (rect?.x ?? 0)))
        const got = [...png.data.subarray(k, k + 3)]
        expect(
          Math.max(...got.map((c, n) => Math.abs(c - (expected[n] ?? 0)))),
          `at ${String([x, y, z])}`,
        ).toBeLessThanOrEqual(2)
        checked++
      }
    }
    expect(checked).toBeGreaterThan(20)
  })

  test('a level outside the field draws nothing, and says why', async ({ page }) => {
    await open3d(page, boxUrl, `&clip=off&mode=iso&iso=1000,off,off`, '3d:off')
    await opacitySlider(page).fill('0')
    await noEdges(page)
    await isoDrawn(page, [1000])
    const why = /No iso-surface of S at 0\ss: its values lie between 0\.00\smM and 3\.60\smM\./
    await expect(page.locator('.stage-notices')).toContainText(why)
    await expect(page.locator(CANVAS3D)).toHaveAttribute('aria-label', why)
    // the canvas below the note over it (and its shadow): the page alone
    const note = await page.locator('.stage-notices').boundingBox()
    const canvas = await page.locator(CANVAS3D).boundingBox()
    const below = Math.ceil((note?.y ?? 0) + (note?.height ?? 0) - (canvas?.y ?? 0)) + 4
    const png = await shot3d(page)
    const rows = new PNG({ width: png.width, height: png.height - below })
    png.data.copy(rows.data, 0, 4 * below * png.width)
    expect(covered(rows)).toBe(0)
    // a level within it draws, and nothing is said
    await isoInput(page, 1).fill('2')
    await isoInput(page, 1).press('Enter')
    await isoDrawn(page, [2])
    await expect.poll(async () => covered(await shot3d(page))).toBeGreaterThan(0.05)
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('the note over two panels leaves their labels free', async ({ page }) => {
    await open3d(page, boxUrl, '&vars=S,P&mode=iso&iso=1000,off,off;,,', scene3d('z:300'), [
      'field:S',
      'field:P',
    ])
    await expect(page.locator('.stage-notices')).toContainText(/No iso-surface of S at 0\ss/)
    const note = await page.locator('.stage-notices').boundingBox()
    const labels = page.locator('.view-panel-label')
    await expect(labels).toHaveCount(2)
    for (const k of [0, 1]) {
      const label = await labels.nth(k).boundingBox()
      expect(note && label, `label ${String(k)}`).toBeTruthy()
      if (!note || !label) continue
      const apart =
        label.y + label.height <= note.y ||
        note.y + note.height <= label.y ||
        label.x + label.width <= note.x ||
        note.x + note.width <= label.x
      expect(apart, `label ${String(k)}`).toBe(true)
    }
  })

  test('the levels of one hot cell, of its range, draw nothing; said with its average', async ({
    page,
  }) => {
    // the cells span 0 to 10; their average at the vertices far less: the levels of the colour
    // range of the cells (2.5, 5 and 7.5) draw nothing, which is said with the average's span
    await open3d(page, hotUrl, '&vars=protein&mode=iso&clip=off', '3d:off', ['cells:protein'])
    const cells = new Float64Array(BOX.centroids.length / 3)
    cells[HOT] = 10
    const average = spanOf(vertexAverage(BOX, cells))
    expect(average[1]).toBeLessThan(2.5)
    await isoDrawn(page, [2.5, 5, 7.5])
    const digits = distinctDigits(average)
    const [a, b] = average.map((v) => formatQuantity(v, '', digits))
    await expect(page.locator('.stage-notices')).toContainText(
      'No iso-surface of protein at 0\u00a0s: its values averaged to the vertices lie between ' +
        `${a ?? ''} and ${b ?? ''}.`,
    )
    // a level within the average: drawn, nothing said
    await isoInput(page, 1, 'protein').fill(String(average[1] / 2))
    await isoInput(page, 1, 'protein').press('Enter')
    await isoDrawn(page, [average[1] / 2, 5, 7.5])
    await opacitySlider(page).fill('0')
    await noEdges(page)
    await expect.poll(async () => covered(await shot3d(page))).toBeGreaterThan(0)
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('playing a cells panel which draws nothing starts no worker per time', async ({ page }) => {
    // the workers of the average (average.worker.ts) the page makes
    await page.addInitScript(() => {
      const Native = window.Worker
      const made: string[] = []
      Object.assign(window, { averageWorkers: made })
      window.Worker = class extends Native {
        constructor(...args: ConstructorParameters<typeof Worker>) {
          super(...args)
          if (String(args[0]).includes('average.worker')) made.push(String(args[0]))
        }
      }
    })
    const workers = () =>
      page.evaluate(() => (window as unknown as { averageWorkers: string[] }).averageWorkers.length)
    // the average of protein lies far below 100: nothing drawn at any time, which is said with
    // the span of the average, read from the GPU
    await open3d(page, boxUrl, '&vars=protein&mode=iso&iso=100,off,off', scene3d('z:300'), [
      'cells:protein',
    ])
    const note = page.locator('.stage-notices')
    await expect(note).toContainText(/No iso-surface of protein at 0\ss: its values averaged/)
    // the table of the average, once
    expect(await workers()).toBe(1)
    for (const [t, time] of [
      [1, '60'],
      [2, '120'],
      [3, '180'],
    ] as const) {
      await toTime(page, t, ['cells:protein'], scene3d('z:300'))
      const span = spanOf(vertexAverage(BOX, protein(t)))
      const digits = distinctDigits(span)
      const [a, b] = span.map((v) => formatQuantity(v, '', digits))
      await expect(note).toContainText(
        `No iso-surface of protein at ${time}\u00a0s: its values averaged to the vertices lie ` +
          `between ${a ?? ''} and ${b ?? ''}.`,
      )
    }
    expect(await workers()).toBe(1)
  })

  test('turning the camera over panels which draw nothing finds their spans once', async ({
    page,
  }) => {
    // the reads of an average's span from the GPU, and the calls of Number.isFinite, which the
    // span of nodal values makes once per vertex
    await page.addInitScript(() => {
      const calls = { reads: 0, finite: 0 }
      Object.assign(window, { spanCalls: calls })
      const create = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'createBuffer')
        ?.value as (this: GPUDevice, descriptor: GPUBufferDescriptor) => GPUBuffer
      GPUDevice.prototype.createBuffer = function (this: GPUDevice, descriptor) {
        if (descriptor.label === 'average span read') calls.reads++
        return create.call(this, descriptor)
      }
      const finite = Number.isFinite
      Number.isFinite = (v: unknown) => {
        calls.finite++
        return finite(v)
      }
    })
    const spanCalls = () =>
      page.evaluate(() => ({
        ...(window as unknown as { spanCalls: { reads: number; finite: number } }).spanCalls,
      }))
    const layers = ['field:S', 'cells:protein']
    await open3d(
      page,
      boxUrl,
      '&vars=S,protein&mode=iso&iso=1000,off,off;100,off,off',
      scene3d('z:300'),
      layers,
    )
    const note = page.locator('.stage-notices')
    await expect(note).toContainText(/No iso-surface of S at 0\ss: its values lie between/)
    await expect(note).toContainText(/No iso-surface of protein at 0\ss: its values averaged/)
    const before = await spanCalls()
    expect(before.reads).toBe(1)
    const cam = await settled(page)
    const rect = await page.locator(CANVAS3D).nth(0).boundingBox()
    const [x, y] = [(rect?.x ?? 0) + 100, (rect?.y ?? 0) + 100]
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + 120, y + 40, { steps: 6 })
    await page.mouse.up()
    expect(await settled(page)).not.toBe(cam)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await expect(note).toContainText(/No iso-surface of S at 0\ss/)
    await expect(note).toContainText(/No iso-surface of protein at 0\ss/)
    // no read again, and fewer calls than one scan of the nodal values over all frames
    const after = await spanCalls()
    expect(after.reads).toBe(before.reads)
    expect(after.finite - before.finite).toBeLessThan(BOX.vertices.length / 3)
    // values of another time: their spans, once each
    await toTime(page, 1, layers, scene3d('z:300'))
    await expect(note).toContainText(/No iso-surface of protein at 60\ss/)
    expect((await spanCalls()).reads).toBe(before.reads + 1)
  })

  test('a level field being edited is not rewritten while the range moves', async ({ page }) => {
    /** The time `t` set without the focus leaving the field, as the time playing sets it. */
    async function playTo(t: number): Promise<void> {
      await page.getByRole('slider', { name: 'Time' }).evaluate((slider, t) => {
        const input = slider as HTMLInputElement
        input.value = String(t)
        input.dispatchEvent(new Event('input', { bubbles: true }))
        input.dispatchEvent(new Event('change', { bubbles: true }))
      }, t)
      await drawn(page, ['field:S'], t, scene3d('z:300'))
    }
    await open3d(page, boxUrl, '&mode=iso')
    await page.getByRole('combobox', { name: 'Range of S' }).selectOption('time')
    const shown = (levels: number[]) => levels.map(levelText)
    const at0 = await defaultsOf(page)
    await isoDrawn(page, at0)
    // typed into, not entered: the text stays while the others follow the range
    await isoInput(page, 1).fill('2.5')
    await playTo(1)
    const at1 = await defaultsOf(page)
    expect(at1).not.toEqual(at0)
    await isoDrawn(page, at1)
    await expect(isoInput(page, 1)).toBeFocused()
    await expect(isoInput(page, 1)).toHaveValue('2.5')
    await expect(isoInput(page, 2)).toHaveValue(shown(at1)[1] ?? '')
    // entered: that level, fixed
    await isoInput(page, 1).press('Enter')
    await isoDrawn(page, [2.5, at1[1] ?? 0, at1[2] ?? 0])
    // focused only: its text stays until it is left
    await isoInput(page, 2).focus()
    await playTo(2)
    const at2 = await defaultsOf(page)
    await isoDrawn(page, [2.5, at2[1] ?? 0, at2[2] ?? 0])
    await expect(isoInput(page, 2)).toHaveValue(shown(at1)[1] ?? '')
    await expect(isoInput(page, 3)).toHaveValue(shown(at2)[2] ?? '')
    await isoInput(page, 2).blur()
    await expect(isoInput(page, 2)).toHaveValue(shown(at2)[1] ?? '')
    expect(param(page, 'iso')).toBe('2.5,,')
    // the range's minimum alike: typed into, not entered, the range of the time drawn
    const minimum = page.getByLabel('Range minimum of S')
    await minimum.fill('0.25')
    await playTo(3)
    await isoDrawn(page, [2.5, ...(await defaultsOf(page)).slice(1)])
    expect((await legendRange(page))[0]).not.toBe(0.25)
    await expect(minimum).toHaveValue('0.25')
    // entered: the range fixed from it
    await minimum.press('Enter')
    await expect.poll(async () => (await legendRange(page))[0]).toBe(0.25)
  })

  test('the legend says averaged to the vertices for cell values', async ({ page }) => {
    const averaged = (page: Page, panel: number) =>
      page.locator('.legend').nth(panel).getByText('Averaged to the vertices')
    await open3d(page, boxUrl, '&vars=S,protein', scene3d('z:300'), ['field:S', 'cells:protein'])
    await expect(averaged(page, 1)).toHaveCount(0)
    await modeSelect(page).selectOption('iso')
    await expect(averaged(page, 1)).toBeVisible()
    await expect(averaged(page, 0)).toHaveCount(0)
    await isoDrawn(page, await defaultsOf(page, 1), 1)
    // the iso-surfaces of the average are drawn
    await opacitySlider(page).fill('0')
    await noEdges(page)
    await expect.poll(async () => covered(await shot3d(page, 1))).toBeGreaterThan(0.05)
    await modeSelect(page).selectOption('cutaway')
    await expect(averaged(page, 1)).toHaveCount(0)
    // and the volume of the average
    await modeSelect(page).selectOption('volume')
    await expect(averaged(page, 1)).toHaveText('Averaged to the vertices for the volume')
    await expect(averaged(page, 0)).toHaveCount(0)
  })
})

test.describe('the volume mode', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  const modeSelect = (page: Page) => page.getByRole('combobox', { name: '3D mode' })
  const opacitySlider = (page: Page) => page.getByLabel('Tissue opacity')

  /** Panel `panel`'s canvas below the notes over it (and their shadow). */
  async function belowNotes(page: Page, panel = 0): Promise<PNG> {
    const notes = await page.locator('.stage-notices').boundingBox()
    const canvas = await page.locator(CANVAS3D).nth(panel).boundingBox()
    const shown = (await page.locator('.stage-notice').count()) > 0
    const below = shown
      ? Math.ceil((notes?.y ?? 0) + (notes?.height ?? 0) - (canvas?.y ?? 0)) + 4
      : 0
    const png = await shot3d(page, panel)
    const rows = new PNG({ width: png.width, height: png.height - below })
    png.data.copy(rows.data, 0, 4 * below * png.width)
    return rows
  }

  /** The mean of the largest difference of a pixel's channels from the background. */
  function ink(png: PNG): number {
    const bg = [...png.data.subarray(0, 3)]
    let sum = 0
    for (let k = 0; k < png.data.length; k += 4) {
      sum += Math.max(...[0, 1, 2].map((c) => Math.abs((png.data[k + c] ?? 0) - (bg[c] ?? 0))))
    }
    return sum / (png.width * png.height)
  }

  /**
   * Waits until every panel drew the volume mode, and nothing loads: the first frame of the mode
   * waits for the grid, its tetrahedra found on the GPU (the grid sized by the mesh: 203^3 voxels
   * for the box), within the first frames' time (first-load.ts).
   */
  async function volumeDrawn(page: Page): Promise<void> {
    const panels = page.locator('.mesh-view3d')
    for (let k = 0; k < (await panels.count()); k++) {
      await expect(panels.nth(k)).toHaveAttribute('data-mode', 'volume', {
        timeout: FIRST_FRAMES_TIMEOUT,
      })
    }
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
  }

  /** The coarse frames of moving views drawn so far (renderer3d.ts `renderer3dStats`). */
  function coarse(page: Page): Promise<number> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      return module.renderer3dStats().coarse
    })
  }

  /**
   * The frames at rest which ray marched their cloud so far, and the frames drawn which the GPU
   * has not done yet (renderer3d.ts `renderer3dStats`).
   */
  function marches(page: Page): Promise<{ marched: number; pending: number }> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      const stats = module.renderer3dStats()
      return { marched: stats.marched, pending: stats.frames - stats.timed }
    })
  }

  /**
   * The frames at rest which ray marched their cloud so far, the bands of such marches before
   * their last, and the coarse frames (renderer3d.ts `renderer3dStats`).
   */
  function bands(page: Page): Promise<{ marched: number; bands: number; coarse: number }> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      const { marched, bands, coarse } = module.renderer3dStats()
      return { marched, bands, coarse }
    })
  }

  /** The grids of the volume made so far (shared-volume.ts `volumeStats`). */
  function made(page: Page): Promise<number> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/shared-volume.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/shared-volume')
      return module.volumeStats().made
    })
  }

  /** The grids of the volume on the GPU now (shared-volume.ts `volumeStats`). */
  function grids(page: Page): Promise<{ grid: number[]; panels: number; bytes: number }[]> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/shared-volume.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/shared-volume')
      return module.volumeStats().grids
    })
  }

  test('the menu opens the volume, in the address, outlined by its lines', async ({ page }) => {
    await open3d(page, boxUrl, '')
    const edges = page.getByRole('checkbox', { name: 'Edges' })
    await expect(edges).toBeEnabled()
    await expect(page.getByRole('list', { name: 'Outlines' })).toBeVisible()
    await modeSelect(page).selectOption('volume')
    expect(param(page, 'mode')).toBe('volume')
    await volumeDrawn(page)
    await expect(page.locator(CANVAS3D)).toHaveAttribute(
      'aria-label',
      /^S in 3D, cut at z = 300\.0 µm, as a cloud, at 0\ss, viridis from /,
    )
    expect(covered(await shot3d(page))).toBeGreaterThan(0.1)
    // the lines act on the volume's outline: the edges of its features, the walls' cuts
    await expect(edges).toBeEnabled()
    await expect(edges).toBeChecked()
    await expect(page.getByRole('list', { name: 'Outlines' })).toBeVisible()
    // the cloud at rest marched, its frame done
    await expect
      .poll(async () => {
        const { marched, pending } = await marches(page)
        return marched > 0 && pending === 0
      })
      .toBe(true)
    const outlined = await shot3d(page)
    const { marched: kept } = await marches(page)
    for (const name of ['Edges', 'portal wall', 'central wall']) {
      await page.getByRole('checkbox', { name }).uncheck()
    }
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:off .* tags:$/)
    await expect.poll(async () => differ(await shot3d(page), outlined)).toBe(true)
    // drawn over the cloud kept: not marched again for them
    expect((await marches(page)).marched).toBe(kept)
    for (const name of ['Edges', 'portal wall', 'central wall']) {
      await page.getByRole('checkbox', { name }).check()
    }
    await volumeDrawn(page)
    await expect.poll(async () => differ(await shot3d(page), outlined)).toBe(false)
    // the address opens it again
    const shown = await shot3d(page)
    await page.reload()
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    await drawn(page, ['field:S'], 0, scene3d('z:300'), 20_000)
    await expect(modeSelect(page)).toHaveValue('volume')
    await volumeDrawn(page)
    expect(differ(await shot3d(page), shown)).toBe(false)
  })

  test('a uniform low field is transparent', async ({ page }) => {
    await open3d(page, lowUrl, '&mode=volume&clip=off', '3d:off')
    // S is 0 everywhere at 0 s, the low end of its range (0 to 1, of both times)
    const note = page.locator('.stage-notices')
    const told =
      /^No cloud of S at 0\ss: its values lie at or below 0(\.0+)?\smM, /.source +
      /the low end of the colour range\.$/.source
    await expect(note).toContainText(new RegExp(told))
    await expect(page.locator(CANVAS3D)).toHaveAttribute('aria-label', /\. No cloud of S at 0\ss/)
    // the outline of the box alone: the faint edges of its features
    const outline = covered(await belowNotes(page))
    expect(outline).toBeGreaterThan(0)
    expect(outline).toBeLessThan(0.03)
    // without them, the page
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:off /)
    await expect.poll(async () => covered(await belowNotes(page))).toBe(0)
    // at 60 s it is 1 everywhere, the high end: the whole box
    await page.getByRole('slider', { name: 'Time' }).fill('1')
    await drawn(page, ['field:S'], 1, '3d:off', REST_FRAME_TIMEOUT)
    await expect(page.locator('.stage-notice')).toHaveCount(0)
    expect(covered(await belowNotes(page))).toBeGreaterThan(0.2)
  })

  test('the clip plane cuts the cloud', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&mode=volume&clip=off`, '3d:off')
    const whole = await shot3d(page)
    const o = orbitOf(FROM_ABOVE)
    const rect = await page.locator(CANVAS3D).boundingBox()
    /** Whether the pixels of the points of the box at x are all the page, or none of them. */
    const page0 = async (png: PNG, xs: number[]): Promise<boolean[]> => {
      const out: boolean[] = []
      for (const x of xs) {
        for (const y of [100, 300, 500]) {
          const [px, py] = await toPage(page, o, [x, y, 300])
          const k =
            4 * (Math.floor(py - (rect?.y ?? 0)) * png.width + Math.floor(px - (rect?.x ?? 0)))
          out.push(png.data.subarray(k, k + 3).join() === png.data.subarray(0, 3).join())
        }
      }
      return out
    }
    expect(await page0(whole, [100, 500])).toEqual(Array<boolean>(6).fill(false))
    // the clip at x = 300 keeps the side below: the rays of x > 300 cross nothing
    await clipBox(page).check()
    await axisButton(page, 'x').click()
    await sliceField(page).fill('300')
    await sliceField(page).press('Enter')
    // the clip moved: the cloud marched again at rest
    await drawn(page, ['field:S'], 0, scene3d('x:300'), REST_FRAME_TIMEOUT)
    const below = await shot3d(page)
    expect(await page0(below, [100, 150])).toEqual(Array<boolean>(6).fill(false))
    expect(await page0(below, [450, 500])).toEqual(Array<boolean>(6).fill(true))
    // flipped: the other side
    await flipButton(page).click()
    await drawn(page, ['field:S'], 0, scene3d('x:300', 'above'), REST_FRAME_TIMEOUT)
    const above = await shot3d(page)
    expect(await page0(above, [100, 150])).toEqual(Array<boolean>(6).fill(true))
    expect(await page0(above, [450, 500])).toEqual(Array<boolean>(6).fill(false))
  })

  test('the lines behind the cut face stay hidden', async ({ page }, testInfo) => {
    // the block with a cavity under its top layer of cubes, cut above the cavity and seen from
    // the removed side: the cavity's floor and walls face the eye behind the cut face, and its
    // edges are features of the boundary, which the cut face alone hides (the boundary's back
    // faces are culled, the cut face's depth only is drawn). So the pixels of the cut face,
    // inside its outline and farther from it than a line's width, are the same with the edges on
    // and off; outside it the front edges draw.
    const { side } = LAYERED
    const top = 18_000
    await open3d(
      page,
      hollowUrl,
      `&slice=z:${String(top)}&mode=volume`,
      scene3d(`z:${String(top)}`),
    )
    await volumeDrawn(page)
    const o = orbitOf(await settled(page))
    const rect = await page.locator(CANVAS3D).boundingBox()
    const on = await shot3d(page)
    const scale = on.width / (rect?.width ?? 1)
    const outline: [number, number][] = []
    for (const [x, y] of [
      [0, 0],
      [side, 0],
      [side, side],
      [0, side],
    ] as const) {
      const [px, py] = await toPage(page, o, [x, y, top])
      outline.push([(px - (rect?.x ?? 0)) * scale, (py - (rect?.y ?? 0)) * scale])
    }
    // the signed distance of a pixel's centre from each side, inward positive (either winding)
    const sides = outline.map((a, k) => [a, outline[(k + 1) % outline.length] ?? a] as const)
    const area = sides.reduce((sum, [a, b]) => sum + a[0] * b[1] - b[0] * a[1], 0)
    const inside = (x: number, y: number, margin: number) =>
      sides.every(([a, b]) => {
        const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
        const cross = dx * (y - a[1]) - dy * (x - a[0])
        return (Math.sign(area) * cross) / Math.hypot(dx, dy) > margin
      })
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:off /)
    await expect.poll(async () => differ(await shot3d(page), on)).toBe(true)
    const off = await shot3d(page)
    let [cut, through, front] = [0, 0, 0]
    for (let y = 0; y < on.height; y++) {
      for (let x = 0; x < on.width; x++) {
        const k = 4 * (y * on.width + x)
        const changed = diffAt(on, off, k) > 0
        if (inside(x + 0.5, y + 0.5, 6 * scale)) {
          cut++
          if (changed) through++
        } else if (changed && !inside(x + 0.5, y + 0.5, -6 * scale)) {
          front++
        }
      }
    }
    if (through > 0) {
      await writeFile(testInfo.outputPath('edges-on.png'), PNG.sync.write(on))
      await writeFile(testInfo.outputPath('edges-off.png'), PNG.sync.write(off))
    }
    expect(cut).toBeGreaterThan(0.1 * on.width * on.height)
    expect(through, 'pixels of the cut face changed by the edges').toBe(0)
    expect(front).toBeGreaterThan(0)
  })

  test('the opacity slider scales the cloud', async ({ page }) => {
    await open3d(page, boxUrl, `&cam=${FROM_ABOVE}&mode=volume&clip=off`, '3d:off')
    // the cloud alone, without the outline of the box
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-look', /^edges:off /)
    const full = await shot3d(page)
    let last = ink(full)
    for (const value of ['0.3', '0.05']) {
      const before = await shot3d(page)
      await opacitySlider(page).fill(value)
      // the value set, not the one before it: the picture at rest of this opacity
      await expect(page.locator('.mesh-view3d')).toHaveAttribute(
        'data-look',
        new RegExp(` opacity:${value.replace('.', '\\.')} `),
        { timeout: REST_FRAME_TIMEOUT },
      )
      await expect.poll(async () => differ(await shot3d(page), before)).toBe(true)
      const now = ink(await shot3d(page))
      expect(now, value).toBeLessThan(last)
      last = now
    }
    expect(last).toBeGreaterThan(0)
    await opacitySlider(page).fill('0')
    await expect.poll(async () => covered(await shot3d(page))).toBe(0)
  })

  test('a turn draws coarse frames, then the picture at rest', async ({ page }) => {
    await open3d(page, boxUrl, '&mode=volume&clip=off', '3d:off')
    await volumeDrawn(page)
    const before = await coarse(page)
    const canvas = page.locator(CANVAS3D)
    for (let k = 0; k < 6; k++) await canvas.press('ArrowLeft')
    await settled(page, REST_FRAME_TIMEOUT)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    expect(await coarse(page)).toBeGreaterThan(before)
    // at rest: the frame of full quality, as one drawn again without a move (the canvas's focus
    // ring away)
    await canvas.blur()
    const rest = await shot3d(page)
    const edges = page.getByRole('checkbox', { name: 'Edges' })
    await edges.uncheck()
    await expect.poll(async () => differ(await shot3d(page), rest)).toBe(true)
    await edges.check()
    await expect.poll(async () => differ(await shot3d(page), rest)).toBe(false)
  })

  test('a drag of the clip plane and a flip draw coarse frames, then the picture at rest', async ({
    page,
  }) => {
    await open3d(page, boxUrl, '&mode=volume')
    await volumeDrawn(page)
    const before = await coarse(page)
    // the slider dragged from 300 to 200 um, a position per animation frame
    await page.evaluate(async () => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!slider) throw new Error('no slice slider')
      for (let position = 290; position >= 200; position -= 10) {
        await new Promise((done) => requestAnimationFrame(done))
        slider.value = String(position)
        slider.dispatchEvent(new Event('input', { bubbles: true }))
      }
    })
    await drawn(page, ['field:S'], 0, scene3d('z:200'), REST_FRAME_TIMEOUT)
    const dragged = await coarse(page)
    expect(dragged).toBeGreaterThan(before)
    // the frame at rest: as one drawn again without a move
    const rest = await shot3d(page)
    const edges = page.getByRole('checkbox', { name: 'Edges' })
    await edges.uncheck()
    await expect.poll(async () => differ(await shot3d(page), rest)).toBe(true)
    await edges.check()
    await expect.poll(async () => differ(await shot3d(page), rest)).toBe(false)
    // the side flipped: a move as well
    await flipButton(page).click()
    await drawn(page, ['field:S'], 0, scene3d('z:200', 'above'), REST_FRAME_TIMEOUT)
    expect(await coarse(page)).toBeGreaterThan(dragged)
  })

  test('a move while the cloud at rest is marched waits for a band of it, not for all', async ({
    page,
  }) => {
    await open3d(page, boxUrl, '&mode=volume&clip=off', '3d:off')
    await volumeDrawn(page)
    const canvas = page.locator(CANVAS3D)
    const before = await bands(page)
    await canvas.press('ArrowLeft')
    // its march at rest under way: bands of it done, not the last (seconds on SwiftShader); or,
    // on a device fast enough, done whole in one band
    let under = false
    await expect
      .poll(async () => {
        const now = await bands(page)
        under = now.bands > before.bands && now.marched === before.marched
        return under || now.marched > before.marched
      })
      .toBe(true)
    test.skip(!under, 'the march at rest takes one band on this device: none to move during')
    // a move meanwhile: its coarse frames after the band in work, the march left for the one at
    // rest after it, which alone is drawn whole
    const during = await bands(page)
    await canvas.press('ArrowLeft')
    await settled(page, REST_FRAME_TIMEOUT)
    const after = await bands(page)
    expect(after.coarse).toBeGreaterThan(during.coarse)
    expect(after.marched).toBe(before.marched + 1)
  })

  test('the cloud of cell values is that of their average at the vertices', async ({ page }) => {
    // one hot cell of 10, the others 0: their average at the vertices far less than 10
    await open3d(page, hotUrl, '&vars=protein&mode=volume&clip=off', '3d:off', ['cells:protein'])
    await page.getByRole('combobox', { name: 'Range of protein' }).selectOption('fixed')
    const [lo, hi] = [
      page.getByLabel('Range minimum of protein'),
      page.getByLabel('Range maximum of protein'),
    ]
    await hi.fill('10')
    await lo.fill('3')
    await lo.press('Enter')
    // the cells reach 10, their average not 3: no cloud, said of the average
    const note = page.locator('.stage-notices')
    await expect(note).toContainText(
      /No cloud of protein at 0\ss: its values averaged to the vertices lie at or below 3(\.0+)?, /,
    )
    // below the average's highest: a cloud, nothing said
    await lo.fill('0.1')
    await lo.press('Enter')
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('the panels share one grid of the volume, sized by the mesh', async ({ page }) => {
    await open3d(page, boxUrl, '&vars=S,P&mode=volume', scene3d('z:300'), ['field:S', 'field:P'])
    // the box's 3,072 tetrahedra: the floor's grid, far below the memory of the volume
    const grid = gridFor(BOX_BOUNDS, BOX.cells.length / 4, VOLUME_BUDGET, 2)
    expect(grid).toEqual([203, 203, 203])
    await expect.poll(() => grids(page)).toEqual([{ grid, panels: 2, bytes: volumeBytes(grid, 2) }])
    expect(volumeBytes(grid, 2)).toBeLessThan(0.55 * (VOLUME_BUDGET - TARGET_MARGIN))
    for (const panel of [0, 1]) expect(covered(await shot3d(page, panel))).toBeGreaterThan(0.1)
    const before = await made(page)
    // P gone: the same grid serves S alone, kept rather than made again
    await page.getByRole('button', { name: 'Remove P' }).click()
    // the panel of S alone, larger: its cloud marched again at rest
    await drawn(page, ['field:S'], 0, scene3d('z:300'), REST_FRAME_TIMEOUT)
    await expect.poll(() => grids(page)).toEqual([{ grid, panels: 1, bytes: volumeBytes(grid, 1) }])
    expect(await made(page)).toBe(before)
    await expect.poll(async () => covered(await shot3d(page))).toBeGreaterThan(0.1)
    // another mode frees it
    await modeSelect(page).selectOption('cutaway')
    await expect.poll(() => grids(page)).toEqual([])
  })
})
