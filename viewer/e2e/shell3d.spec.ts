// The shell of the viewer on 3D results in Chromium with WebGPU (SwiftShader): the app page on
// the Kuhn box of the 3D fixture (n = 8) and on the tiny 3D lobule of `slidesim run`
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
import { tagColour } from '../src/gpu/style'
import { View } from '../src/gpu/view'
import { tetLocator } from '../src/slice/locate3d'
import { box3, onPlane, planeBounds, toPicture, type Axis, type Box3 } from '../src/slice/plane'
import { sliceTets } from '../src/slice/slice'
import type { Mesh } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'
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

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-shell3d-'))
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
      const viewer = document.querySelector('slidesim-viewer')?.shadowRoot?.querySelector('.viewer')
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
        await near([0, 300], tagColour('portal_wall')),
        `panel ${String(panel)}`,
      ).toBeLessThanOrEqual(3)
      expect(
        await near([600, 300], tagColour('central_wall')),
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

test.describe('the shell on the tiny 3D lobule of slidesim run', () => {
  const run = process.env[LOBULE3D_RUN_ENV]
  test.skip(run === undefined, 'needs target/release/slidesim (scripts/check.sh)')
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
