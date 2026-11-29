// The shell of the viewer in Chromium with WebGPU (SwiftShader): the app page (index.html) on a
// synthetic store, driven as a user does (keys, clicks, the pointer), and checked against the
// store's values, which the tests know, and against the pixels of the canvas.
import { cp, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Locator, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  FIXTURE_CELL_VALUE,
  fixtureCells,
  fixtureGrid,
  GRID,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'
import { formatQuantity, formatTime, timeUnit } from '../src/ui/format'
import { serve, type Served } from '../scripts/serve'
import { LOBULE_RUN_ENV, LOBULE_TIMES } from './global-setup'

const MESH = fixtureGrid()
const V = MESH.vertices.length / 2
const N = MESH.triangles.length / 3
/** The canvas of the mesh (the legend's bar is another). */
const CANVAS = '.mesh-view canvas'
const TIMES = [0, 60, 120, 180, 240]
const UNIT = timeUnit(TIMES)

/** Field S changes its shape over time (so that an auto range per time still changes pixels). */
function gridField(id: string, t: number): Float64Array {
  return Float64Array.from({ length: V }, (_, v) => {
    const x = (MESH.vertices[2 * v] ?? 0) - GRID.x0
    const y = (MESH.vertices[2 * v + 1] ?? 0) - GRID.y0
    const wave = Math.sin(x / 130 + 0.9 * t) * Math.cos(y / 110 - 0.4 * t)
    return id === 'S' ? 2 + 0.7 * wave + 0.05 * t : 100 + y / 77 + t / 3
  })
}

function extent(values: Float64Array): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  return [lo, hi]
}

let dir: string
let server: Served
/** The delay of each response by its path, in ms (0: none); a test sets it. */
let delay: (path: string) => number = () => 0
let gridUrl: string
let partialUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-shell-'))
  const options = { ...MESH, times: TIMES, field: gridField }
  await writeFixtureResult(join(dir, 'grid'), { ...options, written: 5 })
  await writeFixtureResult(join(dir, 'partial'), { ...options, written: 2 })
  await writeFixtureResult(join(dir, 'partial-next'), { ...options, written: 4 })
  server = await serve(dir, {
    before: async (path) => {
      const ms = delay(path)
      if (ms > 0) await new Promise((done) => setTimeout(done, ms))
    },
  })
  gridUrl = `${server.url}grid/result.zarr`
  partialUrl = `${server.url}partial/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test.
let errors: string[] = []
/** The console errors a test expects (a failed request it makes on purpose). */
let expectedErrors: RegExp[] = []
test.beforeEach(async ({ page }) => {
  errors = []
  expectedErrors = []
  delay = () => 0
  // the errors which reach the window without being thrown (a ResizeObserver loop) as well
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
  expect(errors.filter((error) => !expectedErrors.some((re) => re.test(error)))).toEqual([])
})

/** Opens the app on `store` and waits for its first frame (field S at time 0). */
async function open(page: Page, store: string = gridUrl): Promise<Locator> {
  await page.goto(`/?result=${encodeURIComponent(store)}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await drawn(page, 'field:S', 0)
  return viewer
}

/** Waits until the canvas shows `layer` at time index `t`, and nothing more is loading. */
async function drawn(page: Page, layer: string, t: number): Promise<void> {
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn', `${layer}@${String(t)}`)
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

/** The canvas as the page shows it. */
async function shot(page: Page): Promise<PNG> {
  return PNG.sync.read(await page.locator(CANVAS).screenshot({ animations: 'disabled' }))
}

/** The canvas point of `um`, from the fitted view of the canvas's size (the page's px). */
async function pagePoint(page: Page, um: [number, number]): Promise<[number, number]> {
  const box = await page.locator(CANVAS).boundingBox()
  if (!box) throw new Error('no canvas')
  const view = new View()
  view.setSize({ width: box.width, height: box.height, dpr: 1 })
  view.setBounds(bounds(MESH.vertices))
  const [x, y] = view.toPx(um)
  return [box.x + x, box.y + y]
}

function vertex(v: number): [number, number] {
  return [MESH.vertices[2 * v] ?? 0, MESH.vertices[2 * v + 1] ?? 0]
}

function centroid(k: number): [number, number] {
  const corners = [0, 1, 2].map((i) => vertex(MESH.triangles[3 * k + i] ?? 0))
  return [corners.reduce((s, [x]) => s + x, 0) / 3, corners.reduce((s, [, y]) => s + y, 0) / 3]
}

function timeSlider(page: Page): Locator {
  return page.getByRole('slider', { name: 'Time' })
}

function timeText(page: Page): Locator {
  return page.locator('.time-now')
}

function relative1e6(actual: number, expected: number): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-6 * Math.abs(expected))
}

test.describe('the shell on a synthetic store', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('open_draws_and_scrub_changes', async ({ page }) => {
    await open(page)
    await expect(timeText(page)).toHaveText(formatTime(0, UNIT))
    // 4 min of output times read in seconds
    expect(formatTime(60, UNIT)).toBe('60\u00a0s')
    const first = await shot(page)
    const colours = new Set<string>()
    for (let k = 0; k < first.data.length; k += 4 * 97) {
      colours.add(first.data.subarray(k, k + 3).join())
    }
    expect(colours.size).toBeGreaterThan(20)

    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 1)
    await expect(timeText(page)).toHaveText(formatTime(60, UNIT))
    await expect(timeSlider(page)).toHaveValue('1')
    const second = await shot(page)
    expect(second.data.equals(first.data)).toBe(false)
  })

  test('play_advances_and_stops_at_the_end', async ({ page }) => {
    await open(page)
    await page.getByLabel('Speed').selectOption('10')
    // every frame the canvas shows, in order
    await page.evaluate(() => {
      const root = document.querySelector('slidesim-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      if (!viewer) throw new Error('no viewer')
      const seen: string[] = []
      ;(window as unknown as { seen: string[] }).seen = seen
      new MutationObserver(() => {
        const key = viewer.getAttribute('data-drawn') ?? ''
        if (seen.at(-1) !== key) seen.push(key)
      }).observe(viewer, { attributes: true, attributeFilter: ['data-drawn'] })
    })
    await page.getByRole('button', { name: 'Play' }).click()
    await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible({ timeout: 10_000 })
    await expect(timeSlider(page)).toHaveValue('4')
    await expect(timeText(page)).toHaveText(formatTime(240, UNIT))
    await drawn(page, 'field:S', 4)
    const seen = await page.evaluate(() => (window as unknown as { seen: string[] }).seen)
    expect(seen).toEqual(['field:S@1', 'field:S@2', 'field:S@3', 'field:S@4'])

    // at the end, play starts again from the first time
    await page.getByRole('button', { name: 'Play' }).click()
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible({ timeout: 10_000 })
    await expect(timeSlider(page)).toHaveValue('4')
  })

  test('range_modes', async ({ page }) => {
    const viewer = await open(page)
    const legend = page.locator('.legend')
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 2)

    // auto per time: the extent of this time's values
    const [lo2, hi2] = extent(gridField('S', 2))
    await expect(legend).toHaveAttribute('data-lo', String(lo2))
    await expect(legend).toHaveAttribute('data-hi', String(hi2))
    await expect(viewer).toHaveAttribute('data-drawn-range', `${String(lo2)},${String(hi2)}`)
    await expect(legend.locator('.tick-lo')).toHaveText(formatQuantity(lo2, 'mM'))
    await expect(legend.locator('.tick-hi')).toHaveText(formatQuantity(hi2, 'mM'))
    const perTime = await shot(page)

    // auto over all written times
    const all = TIMES.map((_, t) => extent(gridField('S', t)))
    const lo = Math.min(...all.map(([a]) => a))
    const hi = Math.max(...all.map(([, b]) => b))
    await page.getByLabel('Range', { exact: true }).selectOption('all')
    await expect(legend).toHaveAttribute('data-lo', String(lo))
    await expect(legend).toHaveAttribute('data-hi', String(hi))
    await expect(viewer).toHaveAttribute('data-drawn-range', `${String(lo)},${String(hi)}`)
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const overAll = await shot(page)
    expect(overAll.data.equals(perTime.data)).toBe(false)

    // fixed values entered
    await page.getByLabel('Range', { exact: true }).selectOption('fixed')
    await page.getByLabel('Range minimum').fill('1.5')
    await page.getByLabel('Range maximum').fill('2.5')
    await page.getByLabel('Range maximum').press('Enter')
    await expect(legend).toHaveAttribute('data-lo', '1.5')
    await expect(legend).toHaveAttribute('data-hi', '2.5')
    await expect(viewer).toHaveAttribute('data-drawn-range', '1.5,2.5')
    await expect(legend.locator('.tick-lo')).toHaveText('1.50 mM')
    await expect(legend.locator('.tick-hi')).toHaveText('2.50 mM')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const fixed = await shot(page)
    expect(fixed.data.equals(overAll.data)).toBe(false)

    // a fixed range stays over time
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 3)
    await expect(viewer).toHaveAttribute('data-drawn-range', '1.5,2.5')
  })

  test('probe_reads_the_data', async ({ page }) => {
    await open(page)
    await timeSlider(page).focus()
    await page.keyboard.press('End')
    await page.keyboard.press('ArrowLeft')
    await drawn(page, 'field:S', 3)
    const probe = page.locator('.probe-cursor')

    const v = 2 * GRID.cols + 4
    const expected = gridField('S', 3)[v] ?? NaN
    await page.mouse.move(...(await pagePoint(page, vertex(v))))
    await expect(probe).toHaveAttribute('data-value', /./)
    relative1e6(Number(await probe.getAttribute('data-value')), expected)
    await expect(probe.locator('.probe-value')).toHaveText(formatQuantity(expected, 'mM'))

    // cell values: flat per triangle
    await page.getByLabel('Layer').selectOption(`cells:${FIXTURE_CELL_VALUE}`)
    await drawn(page, `cells:${FIXTURE_CELL_VALUE}`, 3)
    const k = 7
    await page.mouse.move(...(await pagePoint(page, centroid(k))))
    const cell = fixtureCells(FIXTURE_CELL_VALUE, 3, N)[k] ?? NaN
    await expect(probe).toHaveAttribute('data-value', String(cell))
    await expect(probe.locator('.probe-value')).toHaveText(formatQuantity(cell, ''))

    // off the mesh: no value
    await page.mouse.move(...(await pagePoint(page, [GRID.x0 - 30, GRID.y0 - 30])))
    await expect(probe).not.toHaveAttribute('data-value')
  })

  test('pinned_point_plots_its_time_course', async ({ page }) => {
    await open(page)
    const v = 3 * GRID.cols + 6
    const [x, y] = await pagePoint(page, vertex(v))
    await page.mouse.click(x, y)
    const points = page.locator('.course .point')
    await expect(points).toHaveCount(TIMES.length)
    for (let t = 0; t < TIMES.length; t++) {
      const point = points.nth(t)
      await expect(point).toHaveAttribute('data-t', String(t))
      relative1e6(Number(await point.getAttribute('data-value')), gridField('S', t)[v] ?? NaN)
    }
    // the marker sits on the pinned point
    const marker = await page.locator('.pin-marker').boundingBox()
    expect(marker).not.toBeNull()
    if (marker) {
      expect(Math.abs(marker.x + marker.width / 2 - x)).toBeLessThan(1)
      expect(Math.abs(marker.y + marker.height / 2 - y)).toBeLessThan(1)
    }
    // the current time is marked on the plot
    await expect(page.locator('.course .now')).toHaveAttribute('data-t', '0')
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await expect(page.locator('.course .now')).toHaveAttribute('data-t', '1')

    await page.getByRole('button', { name: 'Unpin' }).click()
    await expect(points).toHaveCount(0)
    await expect(page.locator('.pin-marker')).toHaveCount(0)
  })

  test('partial_store_slider_ends_at_written', async ({ page }) => {
    const viewer = await open(page, partialUrl)
    await expect(timeSlider(page)).toHaveAttribute('max', '1')
    await expect(page.locator('.status')).toHaveText('2 of 5 times written')
    await timeSlider(page).focus()
    await page.keyboard.press('End')
    await drawn(page, 'field:S', 1)
    await expect(timeText(page)).toHaveText(formatTime(60, UNIT))
    await expect(page.locator('.time-end')).toHaveText(formatTime(60, UNIT))

    // the run goes on: the chunks first, the root attributes last (as slidesim run writes them)
    const next = join(dir, 'partial-next/result.zarr')
    const store = join(dir, 'partial/result.zarr')
    for (const array of ['fields/S', 'fields/P', `cells/${FIXTURE_CELL_VALUE}`]) {
      await cp(join(next, array, 'c'), join(store, array, 'c'), { recursive: true })
    }
    await writeFile(join(store, 'zarr.json.tmp'), await readFile(join(next, 'zarr.json')))
    await rename(join(store, 'zarr.json.tmp'), join(store, 'zarr.json'))
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(timeSlider(page)).toHaveAttribute('max', '3')
    await expect(page.locator('.status')).toHaveText('4 of 5 times written')
    // at the last written time, the view follows the new times
    await drawn(page, 'field:S', 3)
    await expect(timeText(page)).toHaveText(formatTime(180, UNIT))
    await expect(viewer).toHaveAttribute('data-state', 'ready')
  })

  test('a_failed_refresh_shows_over_the_canvas', async ({ page }) => {
    expectedErrors = [/404/]
    await rm(join(dir, 'flaky'), { recursive: true, force: true })
    await cp(join(dir, 'partial'), join(dir, 'flaky'), { recursive: true })
    const store = join(dir, 'flaky/result.zarr')
    await open(page, `${server.url}flaky/result.zarr`)
    const canvas = await page.locator(CANVAS).boundingBox()
    // the root attributes are gone for a moment: the refresh fails, the layout stays
    await rename(join(store, 'zarr.json'), join(store, 'zarr.json.away'))
    await page.getByRole('button', { name: 'Refresh' }).click()
    const alert = page.locator('.stage-errors')
    await expect(alert).toContainText('No result/1 store at')
    expect(await page.locator(CANVAS).boundingBox()).toEqual(canvas)
    await rename(join(store, 'zarr.json.away'), join(store, 'zarr.json'))
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(alert).toHaveCount(0)
    await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@0')
  })

  test('scrub_draws_the_last_requested', async ({ page }) => {
    // the earlier a time, the later its chunk of S arrives
    const chunk = /\/grid\/result\.zarr\/fields\/S\/c\/(\d+)\/0$/
    delay = (path) => {
      const t = chunk.exec(path)?.[1]
      return t === undefined ? 0 : (5 - Number(t)) * 250
    }
    await open(page)
    await timeSlider(page).focus()
    for (let k = 0; k < 4; k++) await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 4)
    // the slower answers of the earlier times arrive (or were cancelled) after it
    await page.waitForTimeout(1_200)
    await drawn(page, 'field:S', 4)
    await expect(timeText(page)).toHaveText(formatTime(240, UNIT))
    await expect(timeSlider(page)).toHaveValue('4')
    const scrubbed = await shot(page)

    delay = () => 0
    await page.keyboard.press('Home')
    await drawn(page, 'field:S', 0)
    await page.keyboard.press('End')
    await drawn(page, 'field:S', 4)
    expect((await shot(page)).data.equals(scrubbed.data)).toBe(true)
  })

  test('drag_pans_wheel_zooms_click_pins', async ({ page }) => {
    await open(page)
    const box = await page.locator(CANVAS).boundingBox()
    if (!box) throw new Error('no canvas')
    const fitted = await shot(page)
    // a drag pans and pins nothing
    await page.mouse.move(box.x + 300, box.y + 300)
    await page.mouse.down()
    await page.mouse.move(box.x + 340, box.y + 320, { steps: 4 })
    await page.mouse.up()
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    const panned = await shot(page)
    expect(panned.data.equals(fitted.data)).toBe(false)
    await expect(page.locator('.pin-marker')).toHaveCount(0)
    // the wheel zooms about the pointer
    await page.mouse.wheel(0, -300)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await page.waitForTimeout(100)
    expect((await shot(page)).data.equals(panned.data)).toBe(false)
    // Fit view goes back to the fitted view
    await page.getByRole('button', { name: 'Fit view' }).click()
    await page.waitForTimeout(100)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    expect((await shot(page)).data.equals(fitted.data)).toBe(true)
    // a click pins, where the pointer is
    const v = 2 * GRID.cols + 3
    await page.mouse.click(...(await pagePoint(page, vertex(v))))
    await expect(page.locator('.pin-marker')).toHaveCount(1)
    await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
  })

  test('probe_follows_the_view', async ({ page }) => {
    await open(page)
    const probe = page.locator('.probe-cursor')
    const box = await page.locator(CANVAS).boundingBox()
    if (!box) throw new Error('no canvas')
    // whole px: a wheel event's coordinates are (a pointer move's are fractional)
    const a: [number, number] = [
      Math.round(box.x + box.width * 0.3),
      Math.round(box.y + box.height * 0.4),
    ]
    const b: [number, number] = [a[0] + 40, a[1] + 30]
    await page.mouse.move(...a)
    await expect(probe).toHaveAttribute('data-value', /./)
    const atA = await probe.getAttribute('data-value')
    // zoomed in about the pointer: the same point stays under it
    await page.mouse.wheel(0, -400)
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    await expect(probe).toHaveAttribute('data-value', atA ?? '')
    await page.mouse.move(...b)
    const zoomedB = await probe.getAttribute('data-value')
    // a double click fits the view while the pointer stays: the probe reads the point now under
    // it, as a new hover there does
    await page.mouse.dblclick(...b)
    await expect(probe).not.toHaveAttribute('data-value', zoomedB ?? '')
    const afterFit = await probe.getAttribute('data-value')
    await page.mouse.move(...a)
    await page.mouse.move(...b)
    await expect(probe).toHaveAttribute('data-value', afterFit ?? '')
  })

  test('a_missing_store_says_so', async ({ page }) => {
    expectedErrors = [/404/]
    const later = `${server.url}later/result.zarr`
    await rm(join(dir, 'later'), { recursive: true, force: true })
    await page.goto(`/?result=${encodeURIComponent(later)}`)
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-state', 'error')
    const alert = page.getByRole('alert')
    await expect(alert).toContainText(`No result/1 store at ${later}`)
    await expect(page.getByLabel('Result URL')).toHaveValue(later)
    // the same URL again, still missing: opened again, the same message
    let asked = 0
    page.on('request', (request) => {
      if (request.url() === `${later}/zarr.json`) asked++
    })
    await page.getByRole('button', { name: 'Open' }).click()
    await expect.poll(() => asked).toBe(1)
    await expect(viewer).toHaveAttribute('data-state', 'error')
    // the store appears: the same URL opens it
    await cp(join(dir, 'grid'), join(dir, 'later'), { recursive: true })
    await page.getByRole('button', { name: 'Open' }).click()
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await drawn(page, 'field:S', 0)
    // another store opens from the form, and goes into the page's URL
    await page.goto(`/?result=${encodeURIComponent(`${server.url}none/result.zarr`)}`)
    await expect(viewer).toHaveAttribute('data-state', 'error')
    await page.getByLabel('Result URL').fill(gridUrl)
    await page.getByRole('button', { name: 'Open' }).click()
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await drawn(page, 'field:S', 0)
    expect(new URL(page.url()).searchParams.get('result')).toBe(gridUrl)
  })

  test('an_unreachable_store_names_cors', async ({ page }) => {
    expectedErrors = [/ERR_CONNECTION_REFUSED|Failed to load resource/]
    // a port nothing listens on
    await page.goto(`/?result=${encodeURIComponent('http://127.0.0.1:9/x/result.zarr')}`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'error')
    await expect(page.getByRole('alert')).toHaveText(
      'Cannot read the result/1 store at http://127.0.0.1:9/x/result.zarr: the URL is ' +
        'unreachable, or its server does not let this page read it (CORS).',
    )
  })

  test('without_webgpu_the_browsers_are_named', async ({ page }) => {
    // a browser without WebGPU: no navigator.gpu
    await page.addInitScript(() => {
      delete (Navigator.prototype as { gpu?: unknown }).gpu
    })
    await page.goto(`/?result=${encodeURIComponent(gridUrl)}`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'error')
    await expect(page.getByRole('alert')).toContainText('WebGPU is not available')
    await expect(page.getByRole('alert')).toContainText('Chrome')
  })

  test('dark_mode_tokens', async ({ page }) => {
    await page.emulateMedia({ colorScheme: 'dark' })
    const viewer = await open(page)
    const colours = (locator: Locator) =>
      locator.evaluate((element) => {
        const style = getComputedStyle(element)
        return [style.backgroundColor, style.color]
      })
    expect(await colours(viewer)).toEqual(['rgb(20, 23, 28)', 'rgb(230, 233, 238)'])
    await page.emulateMedia({ colorScheme: 'light' })
    expect(await colours(viewer)).toEqual(['rgb(255, 255, 255)', 'rgb(27, 31, 36)'])
    // the theme attribute wins over the page's scheme
    await page.locator('slidesim-viewer').evaluate((element) => {
      element.setAttribute('theme', 'dark')
    })
    expect(await colours(viewer)).toEqual(['rgb(20, 23, 28)', 'rgb(230, 233, 238)'])
    // ?theme=dark on a light page: the page's surface too
    await page.goto(`/?result=${encodeURIComponent(gridUrl)}&theme=dark`)
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    expect(await colours(viewer)).toEqual(['rgb(20, 23, 28)', 'rgb(230, 233, 238)'])
    const root = await page.evaluate(
      () => getComputedStyle(document.documentElement).backgroundColor,
    )
    expect(root).toBe('rgb(20, 23, 28)')
  })
})

/** Every control of the shell is inside the page's width and can be reached. */
async function checkLayout(page: Page, width: number): Promise<void> {
  const overflow = await page.evaluate(() => ({
    page: document.documentElement.scrollWidth,
    viewer: document.querySelector('slidesim-viewer')?.shadowRoot?.querySelector('.viewer')
      ?.scrollWidth,
  }))
  expect(overflow.page).toBeLessThanOrEqual(width)
  expect(overflow.viewer).toBeLessThanOrEqual(width)
  const controls = page.locator('.viewer').locator('button, select, input')
  const count = await controls.count()
  expect(count).toBeGreaterThan(8)
  for (let k = 0; k < count; k++) {
    const control = controls.nth(k)
    if (!(await control.isVisible())) continue
    await control.scrollIntoViewIfNeeded()
    await expect(control).toBeInViewport()
    const box = await control.boundingBox()
    expect(box).not.toBeNull()
    if (box) {
      expect(box.x).toBeGreaterThanOrEqual(0)
      expect(box.x + box.width).toBeLessThanOrEqual(width)
      expect(box.width).toBeGreaterThan(0)
    }
  }
}

test.describe('the shell at 390 px', () => {
  test.use({ viewport: { width: 390, height: 844 } })

  test('layout_at_390_px', async ({ page }) => {
    await open(page)
    await checkLayout(page, 390)
    // the time bar works there
    await page.getByRole('button', { name: 'Play' }).click()
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible({ timeout: 10_000 })
    await expect(timeSlider(page)).toHaveValue('4')
    // and a pinned point's plot fits
    const [x, y] = await pagePoint(page, vertex(2 * GRID.cols + 4))
    await page.mouse.click(x, y)
    await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
    await checkLayout(page, 390)
  })
})

test.describe('the shell at 1280 px', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('a_narrow_element_sizes_its_canvas_by_its_own_width', async ({ page }) => {
    await open(page)
    // embedded 400 px wide in the wide page: the narrow layout, its canvas 72 % of the element's
    // width tall (not of the page's: 60 % of its height, 480 px)
    await page.locator('slidesim-viewer').evaluate((e: HTMLElement) => {
      e.style.width = '400px'
      e.style.height = 'auto'
    })
    await expect
      .poll(async () => (await page.locator('.stage').boundingBox())?.height)
      .toBeCloseTo(0.72 * 400, 0)
  })

  test('layout_at_1280_px', async ({ page }) => {
    await open(page)
    await checkLayout(page, 1280)
    // the whole shell is on the screen, without scrolling
    const height = await page.evaluate(() => document.documentElement.scrollHeight)
    expect(height).toBeLessThanOrEqual(800)
  })
})

/**
 * The screenshots of the review by eye: the page at 1280 and 390 px, light and dark, with a
 * pinned point. Into `VIEWER_SHOTS` when it is set, else with the test's results.
 */
async function review(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  const shots = process.env.VIEWER_SHOTS
  const path = shots ? join(shots, name) : testInfo.outputPath(name)
  if (shots) await mkdir(shots, { recursive: true })
  await page.screenshot({ path, fullPage: true, animations: 'disabled' })
}

const SIZES = [
  { width: 1280, height: 800, scale: 1 },
  { width: 390, height: 844, scale: 2 },
] as const

for (const size of SIZES) {
  for (const scheme of ['light', 'dark'] as const) {
    test.describe(`review ${String(size.width)} ${scheme}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_fixture_${String(size.width)}_${scheme}`, async ({ page }, testInfo) => {
        await open(page)
        await timeSlider(page).focus()
        await page.keyboard.press('ArrowRight')
        await page.keyboard.press('ArrowRight')
        await drawn(page, 'field:S', 2)
        const [x, y] = await pagePoint(page, vertex(2 * GRID.cols + 4))
        await page.mouse.click(x, y)
        await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
        await page.mouse.move(...(await pagePoint(page, vertex(3 * GRID.cols + 6))))
        await expect(page.locator('.probe-cursor')).toHaveAttribute('data-value', /./)
        await review(page, testInfo, `shell-fixture-${String(size.width)}-${scheme}.png`)
      })
    })
  }
}

test.describe('the shell on a store of slidesim run', () => {
  const run = process.env[LOBULE_RUN_ENV]
  test.skip(run === undefined, 'needs target/release/slidesim (scripts/check.sh)')

  let lobule: Served | undefined
  let store: string
  test.beforeAll(async () => {
    if (run === undefined) return
    lobule = await serve(run)
    store = `${lobule.url}result.zarr`
  })
  test.afterAll(async () => {
    await lobule?.close()
  })

  for (const size of SIZES) {
    for (const scheme of ['light', 'dark'] as const) {
      test.describe(`${String(size.width)} ${scheme}`, () => {
        test.use({
          viewport: { width: size.width, height: size.height },
          deviceScaleFactor: size.scale,
          colorScheme: scheme,
        })

        test(`review_lobule_${String(size.width)}_${scheme}`, async ({ page }, testInfo) => {
          await open(page, store)
          await timeSlider(page).focus()
          await page.keyboard.press('End')
          await drawn(page, 'field:S', LOBULE_TIMES.length - 1)
          const box = await page.locator(CANVAS).boundingBox()
          if (!box) throw new Error('no canvas')
          await page.mouse.click(box.x + box.width * 0.3, box.y + box.height * 0.4)
          await expect(page.locator('.course .point')).toHaveCount(LOBULE_TIMES.length)
          await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.55)
          await review(page, testInfo, `shell-lobule-${String(size.width)}-${scheme}.png`)
        })
      })
    }
  }
})
