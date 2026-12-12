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
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { View } from '../src/gpu/view'
import { formatQuantity, formatTime, timeUnit } from '../src/ui/format'
import { bounds, cellIndexOfTriangles } from '../src/gpu/geometry'
import { openZarrResult } from '../src/source/zarr'
import { interpolate, Locator as MeshLocator } from '../src/ui/locate'
import { sample } from '../src/ui/panel'
import { round3 } from '../src/ui/range'
import { serve, type Served } from '../scripts/serve'
import { firstFrames } from './first-load'
import { LOBULE_RUN_ENV, LOBULE_TIMES } from './global-setup'

const MESH = fixtureGrid()
const V = MESH.vertices.length / 2
const N = MESH.triangles.length / 3
/** The canvas of the mesh (the legend's bar is another). */
const CANVAS = '.mesh-view canvas'
const TIMES = [0, 60, 120, 180, 240]
const UNIT = timeUnit(TIMES)
/** A second cell value of the grid's store: four variables in all. */
const ATP = 'atp'
/** The width of the grid, um. */
const GRID_WIDTH = (GRID.cols - 1) * GRID.spacing
/** S of the decades store at `x`: from 1 at the grid's left edge to 1000 at its right, linear. */
const decadesS = (x: number) => 1 + (999 * (x - GRID.x0)) / GRID_WIDTH
/** S of the rising store at `x`: 0 on the left half of the grid, then up to 1000 at its right. */
const risingS = (x: number) =>
  Math.max(0, (1000 * (x - GRID.x0 - GRID_WIDTH / 2)) / (GRID_WIDTH / 2))
/** S of the flat store at `x`: from 1 at the grid's left edge to 1 + 5e-7 at its right. */
const flatS = (x: number) => 1 + (5e-7 * (x - GRID.x0)) / GRID_WIDTH
/** S of the tiny store at `x`: `risingS` times 1e-7, up to 1e-4. */
const tinyS = (x: number) => 1e-7 * risingS(x)
/** The times of a store of many: its range over all times takes a while. */
const LONG_TIMES = Array.from({ length: 40 }, (_, k) => 60 * k)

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
/** S over [1, 1000], `decadesS`. */
let decadesUrl: string
/** S over [0, 1000], `risingS`. */
let risingUrl: string
/** S over [1, 1 + 5e-7], `flatS`. */
let flatUrl: string
/** S over [0, 1e-4], `tinyS`. */
let tinyUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-shell-'))
  const options = { ...MESH, times: TIMES, field: gridField }
  await writeFixtureResult(join(dir, 'grid'), {
    ...options,
    written: 5,
    cellValues: [FIXTURE_CELL_VALUE, ATP],
  })
  await writeFixtureResult(join(dir, 'partial'), { ...options, written: 2 })
  await writeFixtureResult(join(dir, 'partial-next'), { ...options, written: 4 })
  server = await serve(dir, {
    before: async (path) => {
      const ms = delay(path)
      if (ms > 0) await new Promise((done) => setTimeout(done, ms))
    },
  })
  await writeFixtureResult(join(dir, 'long'), {
    ...MESH,
    times: LONG_TIMES,
    field: gridField,
    written: LONG_TIMES.length,
  })
  for (const [name, S] of [
    ['decades', decadesS],
    ['rising', risingS],
    ['flat', flatS],
    ['tiny', tinyS],
  ] as const) {
    await writeFixtureResult(join(dir, name), {
      ...MESH,
      times: [0],
      written: 1,
      field: (id, t) => (id === 'S' ? nodal(S) : gridField(id, t)),
    })
  }
  gridUrl = `${server.url}grid/result.zarr`
  partialUrl = `${server.url}partial/result.zarr`
  decadesUrl = `${server.url}decades/result.zarr`
  risingUrl = `${server.url}rising/result.zarr`
  flatUrl = `${server.url}flat/result.zarr`
  tinyUrl = `${server.url}tiny/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** The copies made so far (by this worker): each test which changes a store changes its own. */
let copies = 0

/**
 * The run of the copy `store` of `partial` goes on to the 4 written times of `partial-next`: the
 * chunks first, the root attributes last (as slidesim run writes them).
 */
async function growPartial(store: string): Promise<void> {
  const next = join(dir, 'partial-next/result.zarr')
  for (const array of [
    'fields/S',
    'fields/P',
    `cells/${FIXTURE_CELL_VALUE}`,
    'extents/fields/S',
    'extents/fields/P',
    `extents/cells/${FIXTURE_CELL_VALUE}`,
  ]) {
    await cp(join(next, array, 'c'), join(store, array, 'c'), { recursive: true })
  }
  await writeFile(join(store, 'zarr.json.tmp'), await readFile(join(next, 'zarr.json')))
  await rename(join(store, 'zarr.json.tmp'), join(store, 'zarr.json'))
}

/**
 * A place of the test's own for the store `name`: its directory and its URL; with `copy` (the
 * default), a copy of the store as beforeAll wrote it (which no test changes) is there.
 */
async function ownStore(
  name: string,
  copy = true,
): Promise<{ store: string; url: string; dir: string }> {
  const rel = `own-${String(++copies)}/${name}`
  if (copy) await cp(join(dir, name), join(dir, rel), { recursive: true })
  return {
    dir: join(dir, rel),
    store: join(dir, rel, 'result.zarr'),
    url: `${server.url}${rel}/result.zarr`,
  }
}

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

/**
 * Opens the app on `store`, with the variables `vars` (`?vars=`) when given, and waits for its
 * first frames (those of `layers` at time 0: field S without `vars`).
 */
async function open(
  page: Page,
  store: string = gridUrl,
  vars?: string,
  layers: string[] = ['field:S'],
): Promise<Locator> {
  return load(page, store, vars === undefined ? '' : `&vars=${vars}`, layers)
}

/**
 * Opens the app on `store` with the rest of its URL `query` (`&vars=S,P&pins=...`), and waits for
 * its first frames, those of `layers` at time 0 (first-load.ts).
 */
async function load(
  page: Page,
  store: string,
  query: string,
  layers: string[] = ['field:S'],
): Promise<Locator> {
  await page.goto(`/?result=${encodeURIComponent(store)}${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await firstFrames(page, layers)
  return viewer
}

/** Waits until the canvas shows `layer` at time index `t`, and nothing more is loading. */
async function drawn(page: Page, layer: string, t: number): Promise<void> {
  await drawnAll(page, [layer], t)
}

/**
 * Waits until the panels show `layers` (in order) at time index `t`, and nothing more loads,
 * within `timeout` ms (default: the default of `expect`).
 */
async function drawnAll(page: Page, layers: string[], t: number, timeout?: number): Promise<void> {
  const viewer = page.locator('.viewer')
  const options = timeout === undefined ? {} : { timeout }
  await expect(viewer).toHaveAttribute(
    'data-drawn',
    layers.map((layer) => `${layer}@${String(t)}`).join(' '),
    options,
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false', options)
}

/** The canvas of panel `panel` as the page shows it. */
async function shot(page: Page, panel = 0): Promise<PNG> {
  return PNG.sync.read(await page.locator(CANVAS).nth(panel).screenshot({ animations: 'disabled' }))
}

/** The canvas point of `um` in panel `panel`, from the fitted view of its size (the page's px). */
async function pagePoint(page: Page, um: [number, number], panel = 0): Promise<[number, number]> {
  const box = await page.locator(CANVAS).nth(panel).boundingBox()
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

/** Shows `layer` in the first panel: its chip's list, one action as a user switches it. */
async function switchFirst(page: Page, layer: string): Promise<void> {
  await page.getByLabel('Variable of panel 1').selectOption(layer)
}

/** Adds a panel of `layer` from the Add menu, by the pointer. */
async function addVariable(page: Page, layer: string): Promise<void> {
  await page.getByRole('button', { name: 'Add variable' }).click()
  await page.locator(`[role="menuitem"][data-layer="${layer}"]`).click()
}

/** The variables of the chips, in their order. */
async function chips(page: Page): Promise<string[]> {
  return page
    .locator('.chip')
    .evaluateAll((all) => all.map((c) => c.getAttribute('data-layer') ?? ''))
}

/** The centre of the box of `locator`, page px. */
async function centreOf(locator: Locator): Promise<[number, number]> {
  const box = await locator.boundingBox()
  if (!box) throw new Error('no box')
  return [box.x + box.width / 2, box.y + box.height / 2]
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
    // looping is on at first: off, playback stops at the last time
    const loop = page.getByRole('button', { name: 'Loop' })
    await expect(loop).toHaveAttribute('aria-pressed', 'true')
    await loop.click()
    await expect(loop).toHaveAttribute('aria-pressed', 'false')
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

  test('a_store_too_slow_for_the_speed_says_so_over_the_panels', async ({ page }) => {
    await open(page)
    // the frames of the later times 1 s on their way: 10 a second cannot be kept
    delay = (path) => (/\/result\.zarr\/fields\/S\/c\/[1-9]/.test(path) ? 1_000 : 0)
    await page.getByLabel('Speed').selectOption('10')
    await page.getByRole('button', { name: 'Play' }).click()
    const note = page.locator('.play-note[role="status"]')
    await expect(note).toContainText('The store cannot keep 10/s', { timeout: 10_000 })
    await page.getByRole('button', { name: 'Pause' }).click()
    await expect(note).toHaveText('')
  })

  test('range_modes', async ({ page }) => {
    const viewer = await open(page)
    const legend = page.locator('.legend')
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 2)

    // auto over all written times at first
    const all = TIMES.map((_, t) => extent(gridField('S', t)))
    const lo = Math.min(...all.map(([a]) => a))
    const hi = Math.max(...all.map(([, b]) => b))
    const mode = page.getByLabel('Range of S', { exact: true })
    await expect(mode).toHaveValue('all')
    await expect(legend).toHaveAttribute('data-lo', String(lo))
    await expect(legend).toHaveAttribute('data-hi', String(hi))
    await expect(viewer).toHaveAttribute('data-drawn-range', `${String(lo)},${String(hi)}`)
    const overAll = await shot(page)

    // auto per time: the extent of this time's values
    await mode.selectOption('time')
    const [lo2, hi2] = extent(gridField('S', 2))
    await expect(legend).toHaveAttribute('data-lo', String(lo2))
    await expect(legend).toHaveAttribute('data-hi', String(hi2))
    await expect(viewer).toHaveAttribute('data-drawn-range', `${String(lo2)},${String(hi2)}`)
    await expect(legend.locator('.tick-lo')).toHaveText(formatQuantity(lo2, 'mM'))
    await expect(legend.locator('.tick-hi')).toHaveText(formatQuantity(hi2, 'mM'))
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const perTime = await shot(page)
    expect(overAll.data.equals(perTime.data)).toBe(false)

    // fixed values entered
    await mode.selectOption('fixed')
    await page.getByLabel('Range minimum of S').fill('1.5')
    await page.getByLabel('Range maximum of S').fill('2.5')
    await page.getByLabel('Range maximum of S').press('Enter')
    await expect(legend).toHaveAttribute('data-lo', '1.5')
    await expect(legend).toHaveAttribute('data-hi', '2.5')
    await expect(viewer).toHaveAttribute('data-drawn-range', '1.5,2.5')
    await expect(legend.locator('.tick-lo')).toHaveText('1.50 mM')
    await expect(legend.locator('.tick-hi')).toHaveText('2.50 mM')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const fixed = await shot(page)
    expect(fixed.data.equals(perTime.data)).toBe(false)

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
    await switchFirst(page, `cells:${FIXTURE_CELL_VALUE}`)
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

    await page.getByRole('button', { name: 'Remove point 1' }).click()
    await expect(points).toHaveCount(0)
    await expect(page.locator('.pin-marker')).toHaveCount(0)
  })

  test('partial_store_slider_ends_at_written', async ({ page }) => {
    const { store, url } = await ownStore('partial')
    const viewer = await open(page, url)
    await expect(timeSlider(page)).toHaveAttribute('max', '1')
    await expect(page.locator('.status')).toHaveText('2 of 5 times written')
    await timeSlider(page).focus()
    await page.keyboard.press('End')
    await drawn(page, 'field:S', 1)
    await expect(timeText(page)).toHaveText(formatTime(60, UNIT))
    await expect(page.locator('.time-end')).toHaveText(formatTime(60, UNIT))

    await growPartial(store)
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(timeSlider(page)).toHaveAttribute('max', '3')
    await expect(page.locator('.status')).toHaveText('4 of 5 times written')
    // at the last written time, the view follows the new times
    await drawn(page, 'field:S', 3)
    await expect(timeText(page)).toHaveText(formatTime(180, UNIT))
    await expect(viewer).toHaveAttribute('data-state', 'ready')
  })

  test('time_of_the_url_is_shown_and_follows_the_view', async ({ page }) => {
    const urlTime = () => new URL(page.url()).searchParams.get('time')
    const at = async (store: string, time: string) => {
      await page.goto(`/?result=${encodeURIComponent(store)}&time=${time}`)
      await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    }
    // without one, the first time, and none in the URL
    await open(page)
    expect(urlTime()).toBeNull()
    // an output time: shown at once, the URL as it was
    await at(gridUrl, '180')
    await drawn(page, 'field:S', 3)
    await expect(timeSlider(page)).toHaveValue('3')
    await expect(timeText(page)).toHaveText(formatTime(180, UNIT))
    expect(urlTime()).toBe('180')
    // between two: the nearest, which the URL then holds; beyond the run: its end
    await at(gridUrl, '100')
    await drawn(page, 'field:S', 2)
    await expect(timeText(page)).toHaveText(formatTime(120, UNIT))
    await expect.poll(urlTime).toBe('120')
    await at(gridUrl, '1e9')
    await drawn(page, 'field:S', 4)
    await expect.poll(urlTime).toBe('240')
    // no time: the first, and the URL without it
    await at(gridUrl, 'soon')
    await drawn(page, 'field:S', 0)
    await expect.poll(urlTime).toBeNull()
    // moving the time puts it into the URL, by the keys and by playback paused
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, 'field:S', 1)
    await expect.poll(urlTime).toBe('60')
    await page.keyboard.press('End')
    await drawn(page, 'field:S', 4)
    await expect.poll(urlTime).toBe('240')
    // playback leaves the URL alone, frame after frame; pausing puts the time shown into it
    await page.evaluate(() => {
      const w = window as unknown as { urlTimes: (string | null)[]; frames: number }
      w.urlTimes = []
      w.frames = 0
      const replace = history.replaceState.bind(history)
      history.replaceState = (data: unknown, unused: string, url?: string | URL | null) => {
        w.urlTimes.push(url ? new URL(url, location.href).searchParams.get('time') : null)
        replace(data, unused, url)
      }
      const viewer = document.querySelector('slidesim-viewer')?.shadowRoot?.querySelector('.viewer')
      if (!viewer) throw new Error('no viewer')
      new MutationObserver(() => w.frames++).observe(viewer, {
        attributes: true,
        attributeFilter: ['data-drawn'],
      })
    })
    const played = () =>
      page.evaluate(() => {
        const w = window as unknown as { urlTimes: (string | null)[]; frames: number }
        return { urlTimes: w.urlTimes, frames: w.frames }
      })
    await page.getByRole('button', { name: 'Play' }).click()
    // looping (the default), so playback goes on through the run's end
    await expect.poll(async () => (await played()).frames, { timeout: 10_000 }).toBeGreaterThan(5)
    expect((await played()).urlTimes).toEqual([])
    expect(urlTime()).toBe('240')
    await page.getByRole('button', { name: 'Pause' }).click()
    const paused = Number(await timeSlider(page).inputValue())
    await expect.poll(async () => (await played()).urlTimes).toEqual([String(TIMES[paused])])
    await page.getByRole('button', { name: 'Play' }).click()
    await page.getByRole('button', { name: 'Pause' }).click()
    const shown = Number(await timeSlider(page).inputValue())
    await expect.poll(urlTime).toBe(String(TIMES[shown]))

    // a run still written: the last written time until the one asked for is written
    const { store, url } = await ownStore('partial')
    await at(url, '180')
    await drawn(page, 'field:S', 1)
    expect(urlTime()).toBe('180')
    await growPartial(store)
    await page.getByRole('button', { name: 'Refresh' }).click()
    await drawn(page, 'field:S', 3)
    await expect(timeText(page)).toHaveText(formatTime(180, UNIT))
    expect(urlTime()).toBe('180')
  })

  test('a_failed_refresh_shows_over_the_canvas', async ({ page }) => {
    expectedErrors = [/404/]
    const { store, url } = await ownStore('partial')
    await open(page, url)
    const canvas = await page.locator(CANVAS).boundingBox()
    // the root attributes are gone for a moment: the refresh fails, the layout stays
    await rename(join(store, 'zarr.json'), join(store, 'zarr.json.away'))
    await page.getByRole('button', { name: 'Refresh' }).click()
    const alert = page.locator('.stage-errors')
    await expect(alert).toContainText('No result/2 store at')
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
    // (a change of the view alone is not tracked by data-busy: the frames are polled for)
    await page.mouse.wheel(0, -300)
    await expect.poll(async () => (await shot(page)).data.equals(panned.data)).toBe(false)
    // Fit view goes back to the fitted view
    await page.getByRole('button', { name: 'Fit view' }).click()
    await expect.poll(async () => (await shot(page)).data.equals(fitted.data)).toBe(true)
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
    const { dir: laterDir, url: later } = await ownStore('grid', false)
    await page.goto(`/?result=${encodeURIComponent(later)}`)
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-state', 'error')
    const alert = page.getByRole('alert')
    await expect(alert).toContainText(`No store at ${later}`)
    await expect(page.getByLabel('Result URL')).toHaveValue(later)
    // the same URL again, still missing: opened again, the same message
    let asked = 0
    page.on('request', (request) => {
      if (request.url() === `${later}/zarr.json`) asked++
    })
    await page.getByRole('button', { name: 'Open', exact: true }).click()
    await expect.poll(() => asked).toBe(1)
    await expect(viewer).toHaveAttribute('data-state', 'error')
    // the store appears: the same URL opens it
    await cp(join(dir, 'grid'), laterDir, { recursive: true })
    await page.getByRole('button', { name: 'Open', exact: true }).click()
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await firstFrames(page, ['field:S'])
    // another store opens from the form, and goes into the page's URL
    await page.goto(`/?result=${encodeURIComponent(`${server.url}none/result.zarr`)}`)
    await expect(viewer).toHaveAttribute('data-state', 'error')
    await page.getByLabel('Result URL').fill(gridUrl)
    await page.getByRole('button', { name: 'Open', exact: true }).click()
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await firstFrames(page, ['field:S'])
    expect(new URL(page.url()).searchParams.get('result')).toBe(gridUrl)
  })

  test('a_store_opens_from_a_local_folder', async ({ page }) => {
    // the browser's folder picker answers with the grid's store: a directory handle over the test
    // server, as File System Access gives one over the disk
    await page.addInitScript((base: string) => {
      const directory = (url: string, name: string): unknown => ({
        kind: 'directory',
        name,
        getDirectoryHandle: (child: string) => Promise.resolve(directory(`${url}${child}/`, child)),
        async getFileHandle(child: string) {
          const response = await fetch(`${url}${child}`)
          if (!response.ok) throw new DOMException(`${child} not found`, 'NotFoundError')
          const bytes = await response.arrayBuffer()
          return {
            kind: 'file',
            name: child,
            getFile: () => Promise.resolve(new File([bytes], child)),
          }
        },
      })
      Object.assign(window, {
        showDirectoryPicker: () => Promise.resolve(directory(base, 'result.zarr')),
      })
    }, `${gridUrl}/`)
    expectedErrors = [/404/]
    await page.goto(`/?result=${encodeURIComponent(`${server.url}none/result.zarr`)}`)
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-state', 'error')
    await page.getByRole('button', { name: 'Open folder' }).click()
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await firstFrames(page, ['field:S'])
    // a folder has no URL: the page's stays as it was
    expect(new URL(page.url()).searchParams.get('result')).toBe(`${server.url}none/result.zarr`)
  })

  test('an_unreachable_store_names_cors', async ({ page }) => {
    expectedErrors = [/ERR_CONNECTION_REFUSED|Failed to load resource/]
    // a port nothing listens on
    await page.goto(`/?result=${encodeURIComponent('http://127.0.0.1:9/x/result.zarr')}`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'error')
    await expect(page.getByRole('alert')).toHaveText(
      'Cannot read the store at http://127.0.0.1:9/x/result.zarr: the URL is ' +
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

test.describe('several variables on a synthetic store', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  const S = 'field:S'
  const P = 'field:P'

  test('defaults_edges_on_range_all_times_loop_on', async ({ page }) => {
    await open(page)
    await expect(page.getByRole('checkbox', { name: 'Edges' })).toBeChecked()
    await expect(page.getByLabel('Range of S', { exact: true })).toHaveValue('all')
    await expect(page.getByRole('button', { name: 'Loop' })).toHaveAttribute('aria-pressed', 'true')
    const all = TIMES.map((_, t) => extent(gridField('S', t)))
    await expect(page.locator('.legend')).toHaveAttribute(
      'data-lo',
      String(Math.min(...all.map(([a]) => a))),
    )
    // one variable: one panel, no label over it, and its chip cannot be removed
    await expect(page.locator('.view-panel')).toHaveCount(1)
    await expect(page.locator('.view-panel-label')).toHaveCount(0)
    // the last chip has no remove button
    await expect(page.getByRole('button', { name: 'Remove S', exact: true })).toHaveCount(0)
    // the edges drawn: off, the canvas changes
    const withEdges = await shot(page)
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await expect.poll(async () => (await shot(page)).data.equals(withEdges.data)).toBe(false)
  })

  test('two_variables_two_synchronized_panels', async ({ page }) => {
    const viewer = await open(page, gridUrl, 'S,P', [S, P])
    const panels = page.locator('.view-panel')
    await expect(panels).toHaveCount(2)
    await expect(panels.nth(0)).toHaveAttribute('data-layer', S)
    await expect(panels.nth(1)).toHaveAttribute('data-layer', P)
    await expect(page.locator('.view-panel-label')).toHaveText(['S (mM)', 'P (mM)'])
    // side by side, of one size
    const [a, b] = [await panels.nth(0).boundingBox(), await panels.nth(1).boundingBox()]
    if (!a || !b) throw new Error('no panels')
    expect(b.y).toBeCloseTo(a.y, 0)
    expect(b.x).toBeGreaterThan(a.x + a.width - 2)
    expect(b.width).toBeCloseTo(a.width, 0)
    expect(b.height).toBeCloseTo(a.height, 0)
    // each its own legend, range and colormap
    await expect(page.locator('.legend')).toHaveCount(2)
    const [sLo] = extent(gridField('S', 0))
    const pAll = TIMES.map((_, t) => extent(gridField('P', t)))
    await expect(page.locator('.legend').nth(1)).toHaveAttribute(
      'data-hi',
      String(Math.max(...pAll.map(([, hi]) => hi))),
    )
    expect(Number(await page.locator('.legend').nth(0).getAttribute('data-lo'))).toBeLessThan(
      sLo + 1e-9,
    )
    const [before0, before1] = [await shot(page, 0), await shot(page, 1)]
    await page.getByLabel('Colormap of P').selectOption('magma')
    await expect.poll(async () => (await shot(page, 1)).data.equals(before1.data)).toBe(false)
    expect((await shot(page, 0)).data.equals(before0.data)).toBe(true)

    // one probe: the values of both at the point, wherever the pointer is
    const v = 2 * GRID.cols + 4
    for (const panel of [0, 1]) {
      await page.mouse.move(...(await pagePoint(page, vertex(v), panel)))
      for (const [layer, id] of [
        [S, 'S'],
        [P, 'P'],
      ] as const) {
        const row = page.locator(`.probe-cursor[data-layer="${layer}"]`)
        await expect(row).toHaveAttribute('data-value', /./)
        relative1e6(Number(await row.getAttribute('data-value')), gridField(id, 0)[v] ?? NaN)
      }
      // the point in the other panel is marked
      await expect(page.locator('.cursor-marker')).toHaveCount(1)
      const other = page
        .locator('.view-panel')
        .nth(1 - panel)
        .locator('.cursor-marker')
      const [x, y] = await centreOf(other)
      const [ex, ey] = await pagePoint(page, vertex(v), 1 - panel)
      expect(Math.abs(x - ex)).toBeLessThan(1)
      expect(Math.abs(y - ey)).toBeLessThan(1)
    }

    // one pinned point: marked in both, a lane of its time course per variable
    const w = 3 * GRID.cols + 6
    await page.mouse.click(...(await pagePoint(page, vertex(w), 1)))
    await expect(page.locator('.pin-marker')).toHaveCount(2)
    const lanes = page.locator('.course .lane')
    await expect(lanes).toHaveCount(2)
    for (const [k, id] of ['S', 'P'].entries()) {
      const points = lanes.nth(k).locator('.point')
      await expect(points).toHaveCount(TIMES.length)
      for (let t = 0; t < TIMES.length; t++) {
        relative1e6(
          Number(await points.nth(t).getAttribute('data-value')),
          gridField(id, t)[w] ?? NaN,
        )
      }
    }

    // one camera: a drag in the first panel moves the second as much
    await page.mouse.move(0, 0)
    const markers = [
      await centreOf(panels.nth(0).locator('.pin-marker')),
      await centreOf(panels.nth(1).locator('.pin-marker')),
    ]
    const still = await shot(page, 1)
    const box = await panels.nth(0).boundingBox()
    if (!box) throw new Error('no panel')
    await page.mouse.move(box.x + 200, box.y + 200)
    await page.mouse.down()
    await page.mouse.move(box.x + 240, box.y + 220, { steps: 4 })
    await page.mouse.up()
    for (const k of [0, 1]) {
      const [x, y] = await centreOf(panels.nth(k).locator('.pin-marker'))
      expect(x - (markers[k]?.[0] ?? 0)).toBeCloseTo(40, 0)
      expect(y - (markers[k]?.[1] ?? 0)).toBeCloseTo(20, 0)
    }
    await expect.poll(async () => (await shot(page, 1)).data.equals(still.data)).toBe(false)
    // the wheel in the second zooms both, a double click fits both again
    const zoomed = await shot(page, 0)
    await page.mouse.move(...(await centreOf(panels.nth(1))))
    await page.mouse.wheel(0, -300)
    await expect.poll(async () => (await shot(page, 0)).data.equals(zoomed.data)).toBe(false)
    await page.getByRole('button', { name: 'Fit view' }).click()
    for (const k of [0, 1]) {
      const [x, y] = await centreOf(panels.nth(k).locator('.pin-marker'))
      const [ex, ey] = await pagePoint(page, vertex(w), k)
      expect(Math.abs(x - ex)).toBeLessThan(1)
      expect(Math.abs(y - ey)).toBeLessThan(1)
    }

    // one time: a scrub changes both
    const [zero0, zero1] = [await shot(page, 0), await shot(page, 1)]
    await timeSlider(page).focus()
    await page.keyboard.press('ArrowRight')
    await drawnAll(page, [S, P], 1)
    expect((await shot(page, 0)).data.equals(zero0.data)).toBe(false)
    expect((await shot(page, 1)).data.equals(zero1.data)).toBe(false)
    await expect(page.locator('.course .now')).toHaveAttribute('data-t', '1')
    await expect(viewer).toHaveAttribute('data-state', 'ready')
  })

  test('variables_are_added_removed_and_in_the_url', async ({ page }) => {
    await open(page)
    await addVariable(page, P)
    await drawnAll(page, [S, P], 0)
    expect(await chips(page)).toEqual([S, P])
    expect(new URL(page.url()).searchParams.get('vars')).toBe('S,P')
    // the address shows the names as they are
    expect(new URL(page.url()).search).toContain('vars=S,P')
    // what is shown is not offered again, neither by Add nor by another chip
    await page.getByRole('button', { name: 'Add variable' }).click()
    await expect(page.locator(`[role="menuitem"][data-layer="${P}"]`)).toHaveCount(0)
    await page.keyboard.press('Escape')
    await expect(
      page.getByLabel('Variable of panel 1').locator(`option[value="${P}"]`),
    ).toHaveCount(0)
    await addVariable(page, `cells:${ATP}`)
    await drawnAll(page, [S, P, `cells:${ATP}`], 0)
    // a chip switches its panel in place
    await page.getByLabel('Variable of panel 2').selectOption(`cells:${FIXTURE_CELL_VALUE}`)
    await drawnAll(page, [S, `cells:${FIXTURE_CELL_VALUE}`, `cells:${ATP}`], 0)
    expect(new URL(page.url()).searchParams.get('vars')).toBe(`S,${FIXTURE_CELL_VALUE},${ATP}`)
    await page.getByRole('button', { name: 'Remove S', exact: true }).click()
    await drawnAll(page, [`cells:${FIXTURE_CELL_VALUE}`, `cells:${ATP}`], 0)
    await page.getByRole('button', { name: `Remove ${ATP}` }).click()
    await drawnAll(page, [`cells:${FIXTURE_CELL_VALUE}`], 0)
    expect(new URL(page.url()).searchParams.get('vars')).toBe(FIXTURE_CELL_VALUE)
    await expect(page.getByRole('button', { name: /^Remove / })).toHaveCount(0)
    // a reload shows the same
    await page.reload()
    await firstFrames(page, [`cells:${FIXTURE_CELL_VALUE}`])
    expect(await chips(page)).toEqual([`cells:${FIXTURE_CELL_VALUE}`])
    // an unknown name is left out, of the view and of the address
    await load(page, gridUrl, '&vars=X,P', [P])
    await expect.poll(() => new URL(page.url()).searchParams.get('vars')).toBe('P')
  })

  test('variables_by_keyboard', async ({ page }) => {
    await open(page)
    const panels = page.locator('.view-panel')
    const add = page.getByRole('button', { name: 'Add variable' })
    const menu = page.getByRole('menu')
    const items = page.getByRole('menuitem')
    await add.focus()
    await page.keyboard.press('Enter')
    await expect(menu).toBeVisible()
    await expect(add).toHaveAttribute('aria-expanded', 'true')
    await expect(items.first()).toBeFocused()
    // moving through the list adds nothing
    await page.keyboard.press('ArrowDown')
    await page.keyboard.press('ArrowDown')
    await expect(items.nth(2)).toBeFocused()
    await page.keyboard.press('End')
    await expect(items.last()).toBeFocused()
    await page.keyboard.press('Home')
    await expect(items.first()).toBeFocused()
    await page.keyboard.press('ArrowUp')
    await expect(items.last()).toBeFocused()
    await expect(panels).toHaveCount(1)
    await page.keyboard.press('Escape')
    await expect(menu).toBeHidden()
    await expect(add).toBeFocused()
    await expect(add).toHaveAttribute('aria-expanded', 'false')
    await expect(panels).toHaveCount(1)
    // ArrowDown opens it too; Enter on an item adds that one panel
    await page.keyboard.press('ArrowDown')
    await expect(items.first()).toBeFocused()
    await expect(items.first()).toHaveAttribute('data-layer', P)
    await page.keyboard.press('ArrowDown')
    await expect(items.nth(1)).toHaveAttribute('data-layer', `cells:${FIXTURE_CELL_VALUE}`)
    await page.keyboard.press('Enter')
    await drawnAll(page, [S, `cells:${FIXTURE_CELL_VALUE}`], 0)
    await expect(menu).toBeHidden()
    await expect(add).toBeFocused()
    // a click elsewhere closes it without adding
    await add.click()
    await expect(menu).toBeVisible()
    await page.locator('.head h1').click()
    await expect(menu).toBeHidden()
    await expect(panels).toHaveCount(2)
    // a chip's list switches its panel, one variable per choice: the arrow keys step through
    const first = page.getByLabel('Variable of panel 1')
    await first.focus()
    await page.keyboard.press('ArrowDown')
    await drawnAll(page, [P, `cells:${FIXTURE_CELL_VALUE}`], 0)
    await expect(panels).toHaveCount(2)
    // the list keeps the focus: the next arrow steps on
    await expect(first).toBeFocused()
    await expect(first.locator('option:checked')).toHaveText('P (mM)')
    // removed by keyboard: the focus goes to the chip which takes its place
    await page.getByRole('button', { name: 'Remove P', exact: true }).focus()
    await page.keyboard.press('Enter')
    await drawnAll(page, [`cells:${FIXTURE_CELL_VALUE}`], 0)
    await expect(page.getByLabel('Variable of panel 1')).toBeFocused()
  })

  test('adding_the_last_variable_focuses_its_chip', async ({ page }) => {
    const layers = [S, P, `cells:${FIXTURE_CELL_VALUE}`]
    await open(page, gridUrl, `S,P,${FIXTURE_CELL_VALUE}`, layers)
    const add = page.getByRole('button', { name: 'Add variable' })
    await add.focus()
    await page.keyboard.press('Enter')
    await expect(page.getByRole('menuitem')).toHaveCount(1)
    await page.keyboard.press('Enter')
    await drawnAll(page, [...layers, `cells:${ATP}`], 0)
    // Add has nothing more to offer: the focus is on the new chip's list
    await expect(add).toBeDisabled()
    await expect(page.getByLabel('Variable of panel 4')).toBeFocused()
  })

  test('the_range_over_all_times_is_shown_at_once', async ({ page }) => {
    // every frame but the first arrives slowly: the range comes from the stored extents
    const chunk = /\/long\/result\.zarr\/fields\/S\/c\/(\d+)\/0$/
    delay = (path) => {
      const t = chunk.exec(path)?.[1]
      return t === undefined || t === '0' ? 0 : 150
    }
    const frames: string[] = []
    page.on('request', (request) => {
      const t = chunk.exec(new URL(request.url()).pathname)?.[1]
      if (t !== undefined) frames.push(t)
    })
    await page.goto(`/?result=${encodeURIComponent(`${server.url}long/result.zarr`)}`)
    const viewer = page.locator('.viewer')
    const legend = page.locator('.legend')
    await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0', { timeout: 20_000 })
    const all = LONG_TIMES.map((_, t) => extent(gridField('S', t)))
    const lo = Math.min(...all.map(([a]) => a))
    const hi = Math.max(...all.map(([, b]) => b))
    await expect(legend).toHaveAttribute('data-lo', String(lo))
    await expect(legend).toHaveAttribute('data-hi', String(hi))
    await expect(legend.locator('.note')).toHaveText(
      `Range of all ${String(LONG_TIMES.length)} times`,
    )
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    // no other frame was loaded for it
    expect([...new Set(frames)]).toEqual(['0'])
  })

  test('the_session_keeps_its_choices_for_another_store', async ({ page }) => {
    await open(page, gridUrl, `S,${ATP}`, [S, `cells:${ATP}`])
    await page.getByRole('button', { name: 'Loop' }).click()
    await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
    await page.getByLabel('Colormap of S').selectOption('magma')
    // S fixed between values of this store; atp over the time shown
    await page.getByLabel('Range minimum of S').fill('1.5')
    await page.getByLabel('Range maximum of S').fill('2.5')
    await page.getByLabel('Range maximum of S').press('Enter')
    await page.getByLabel(`Range of ${ATP}`, { exact: true }).selectOption('time')
    await page.locator('slidesim-viewer').evaluate((element, url) => {
      element.setAttribute('result', url)
    }, partialUrl)
    await expect(page.locator('.status')).toHaveText('2 of 5 times written')
    // the partial store has no atp: it leaves the view and the address
    await firstFrames(page, ['field:S'])
    expect(await chips(page)).toEqual([S])
    await expect.poll(() => new URL(page.url()).searchParams.get('vars')).toBe('S')
    await expect(page.getByRole('button', { name: 'Loop' })).toHaveAttribute(
      'aria-pressed',
      'false',
    )
    await expect(page.getByRole('checkbox', { name: 'Edges' })).not.toBeChecked()
    await expect(page.getByLabel('Colormap of S')).toHaveValue('magma')
    // fixed, but from this store's values, not the other's numbers
    await expect(page.getByLabel('Range of S', { exact: true })).toHaveValue('fixed')
    const [lo, hi] = extent(gridField('S', 0))
    await expect(page.locator('.legend')).toHaveAttribute('data-lo', String(round3(lo)))
    await expect(page.locator('.legend')).toHaveAttribute('data-hi', String(round3(hi)))
  })

  test('the_time_course_keeps_its_size_and_its_lanes', async ({ page }) => {
    await open(page)
    const box = page.locator('.course .plot-box')
    const alone = (await box.boundingBox())?.height ?? 0
    await addVariable(page, P)
    await addVariable(page, `cells:${FIXTURE_CELL_VALUE}`)
    await addVariable(page, `cells:${ATP}`)
    await drawnAll(page, [S, P, `cells:${FIXTURE_CELL_VALUE}`, `cells:${ATP}`], 0)
    // nothing pinned: the hint at the size of one lane
    expect((await box.boundingBox())?.height).toBeCloseTo(alone, 0)
    await page.getByRole('button', { name: `Remove ${ATP}` }).click()
    await page.getByRole('button', { name: `Remove ${FIXTURE_CELL_VALUE}` }).click()
    await page.getByRole('button', { name: 'Remove P', exact: true }).click()
    // pinned: the lanes; a variable added then loads its lane while the others stay
    await page.mouse.click(...(await pagePoint(page, vertex(2 * GRID.cols + 4))))
    await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
    delay = (path) => (/\/result\.zarr\/fields\/P\/c\/[1-9]/.test(path) ? 1_500 : 0)
    await addVariable(page, P)
    const lanes = page.locator('.course .lane')
    await expect(lanes).toHaveCount(2)
    await expect(lanes.nth(0).locator('.point')).toHaveCount(TIMES.length)
    // its line grows as its times arrive (the first is there: the frame shown)
    await expect(page.locator('.course-loading')).toHaveText(/^Loading/)
    expect(await lanes.nth(1).locator('.point').count()).toBeLessThan(TIMES.length)
    await expect(lanes.nth(1).locator('.point')).toHaveCount(TIMES.length, { timeout: 15_000 })
    await expect(page.locator('.course-loading')).toHaveCount(0)
    expect((await box.boundingBox())?.height).toBeGreaterThan(alone)
  })

  test('loop_wraps_from_the_last_to_the_first', async ({ page }) => {
    await open(page, gridUrl, 'S,P', [S, P])
    await page.getByLabel('Speed').selectOption('10')
    await timeSlider(page).focus()
    await page.keyboard.press('End')
    await page.keyboard.press('ArrowLeft')
    await drawnAll(page, [S, P], 3)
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
    await expect
      .poll(
        () =>
          page.evaluate(
            () =>
              (window as unknown as { seen: string[] }).seen.filter((key) =>
                /^field:S@(\d) field:P@\1$/.test(key),
              ).length,
          ),
        { timeout: 10_000 },
      )
      .toBeGreaterThanOrEqual(4)
    await page.getByRole('button', { name: 'Pause' }).click()
    // both panels at each time (between them, one panel may be a time ahead of the other), the
    // last followed by the first
    const seen = (await page.evaluate(() => (window as unknown as { seen: string[] }).seen)).filter(
      (key) => /^field:S@(\d) field:P@\1$/.test(key),
    )
    expect(seen.slice(0, 4)).toEqual([
      'field:S@4 field:P@4',
      'field:S@0 field:P@0',
      'field:S@1 field:P@1',
      'field:S@2 field:P@2',
    ])
  })

  test('layout_by_the_number_of_variables', async ({ page }) => {
    const layers = [S, P, `cells:${FIXTURE_CELL_VALUE}`, `cells:${ATP}`]
    await open(page, gridUrl, `S,P,${FIXTURE_CELL_VALUE},${ATP}`, layers)
    const boxes = async () => {
      const out = []
      for (const panel of await page.locator('.view-panel').all())
        out.push(await panel.boundingBox())
      return out.map((box) => {
        if (!box) throw new Error('no panel')
        return box
      })
    }
    // 4: two by two, of one size
    const four = await boxes()
    expect(four).toHaveLength(4)
    const [p0, p1, p2, p3] = four
    if (!p0 || !p1 || !p2 || !p3) throw new Error('no panels')
    expect(p1.y).toBeCloseTo(p0.y, 0)
    expect(p2.x).toBeCloseTo(p0.x, 0)
    expect(p3.x).toBeCloseTo(p1.x, 0)
    expect(p2.y).toBeGreaterThan(p0.y + p0.height - 2)
    for (const p of four) {
      expect(p.width).toBeCloseTo(p0.width, 0)
      expect(p.height).toBeCloseTo(p0.height, 0)
    }
    // 3: the same grid, a cell left empty
    await page.getByRole('button', { name: `Remove ${ATP}` }).click()
    await drawnAll(page, layers.slice(0, 3), 0)
    const three = await boxes()
    expect(three[2]?.y).toBeCloseTo(p2.y, 0)
    expect(three[2]?.width).toBeCloseTo(p0.width, 0)
    // the shell keeps its size: the panels share the stage
    const height = await page.evaluate(() => document.documentElement.scrollHeight)
    expect(height).toBeLessThanOrEqual(800)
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

/** The points of `?pins=` in the page's URL, um. */
function urlPins(page: Page): [number, number][] {
  const text = new URL(page.url()).searchParams.get('pins') ?? ''
  return text
    .split(';')
    .filter(Boolean)
    .map((pair) => {
      const [x, y] = pair.split(',').map(Number)
      return [x ?? NaN, y ?? NaN]
    })
}

/** The points of a `pins` text. */
function parsePinsText(text: string): string[] {
  return text.split(';').filter(Boolean)
}

/** `um` rounded to 0.1 um, as the URL holds it. */
function tenth(um: [number, number]): [number, number] {
  return [Math.round(um[0] * 10) / 10, Math.round(um[1] * 10) / 10]
}

/** `?pins=` of `points`, as the viewer writes it. */
function pinsQuery(points: [number, number][]): string {
  return points.map((um) => tenth(um).join(',')).join(';')
}

/** The values of `S` (of x) at the vertices of the grid. */
function nodal(S: (x: number) => number): Float64Array {
  return Float64Array.from({ length: V }, (_, v) => S(MESH.vertices[2 * v] ?? 0))
}

/** The distance of `um` to the nearest edge of the grid's triangles. */
function edgeDistance([x, y]: [number, number]): number {
  let least = Infinity
  for (let k = 0; k < N; k++) {
    for (let e = 0; e < 3; e++) {
      const [ax, ay] = vertex(MESH.triangles[3 * k + e] ?? 0)
      const [bx, by] = vertex(MESH.triangles[3 * k + ((e + 1) % 3)] ?? 0)
      const [dx, dy] = [bx - ax, by - ay]
      const f = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0), 1)
      least = Math.min(least, Math.hypot(x - ax - f * dx, y - ay - f * dy))
    }
  }
  return least
}

/** The value of field `id` at time `t` at the point `um` of the mesh, as the store holds it. */
function fieldAt(id: string, t: number, um: [number, number]): number {
  const hit = new MeshLocator({ vertices: MESH.vertices, cells: MESH.triangles }).find(...um)
  if (!hit) throw new Error('off the mesh')
  return interpolate(hit, gridField(id, t))
}

/** Expects the line of point `n` in lane `lane` to be the values of `id` at `um` over time. */
async function expectLine(
  page: Page,
  lane: number,
  n: number,
  id: string,
  um: [number, number],
): Promise<void> {
  const points = page
    .locator('.course .lane')
    .nth(lane)
    .locator(`.line[data-pin="${String(n)}"] .point`)
  await expect(points).toHaveCount(TIMES.length)
  for (let t = 0; t < TIMES.length; t++) {
    await expect(points.nth(t)).toHaveAttribute('data-t', String(t))
    relative1e6(Number(await points.nth(t).getAttribute('data-value')), fieldAt(id, t, um))
  }
}

/** The numbers of the markers of panel `panel`, in their order. */
async function markers(page: Page, panel = 0): Promise<string[]> {
  return page
    .locator('.view-panel')
    .nth(panel)
    .locator('.pin-marker')
    .evaluateAll((all) => all.map((m) => m.getAttribute('data-pin') ?? ''))
}

test.describe('several pinned points on a synthetic store', () => {
  test.use({ viewport: { width: 1280, height: 800 } })
  const S = 'field:S'
  const P = 'field:P'
  /** Three vertices of the grid, the first on its border. */
  const POINTS: [number, number][] = [
    vertex(GRID.cols + 0),
    vertex(2 * GRID.cols + 4),
    vertex(3 * GRID.cols + 6),
  ]

  test('three_points_their_markers_lines_and_the_url', async ({ page }) => {
    await open(page, gridUrl, 'S,P', [S, P])
    // a click pins a point, further clicks further points, in either panel
    for (const [k, um] of POINTS.entries()) {
      await page.mouse.click(...(await pagePoint(page, um, k % 2)))
    }
    // a marker with its number in every panel, on its point
    for (const panel of [0, 1]) {
      await expect.poll(() => markers(page, panel)).toEqual(['1', '2', '3'])
      for (const [k, um] of POINTS.entries()) {
        const marker = page
          .locator('.view-panel')
          .nth(panel)
          .locator(`.pin-marker[data-pin="${String(k + 1)}"]`)
        await expect(marker).toHaveText(String(k + 1))
        const [x, y] = await centreOf(marker)
        const [ex, ey] = await pagePoint(page, um, panel)
        expect(Math.abs(x - ex)).toBeLessThan(1)
        expect(Math.abs(y - ey)).toBeLessThan(1)
      }
    }
    // a line per point in each variable's lane, the store's values there
    const lanes = page.locator('.course .lane')
    await expect(lanes).toHaveCount(2)
    for (const [lane, id] of ['S', 'P'].entries()) {
      await expect(lanes.nth(lane).locator('.line')).toHaveCount(3)
      for (const [k, um] of POINTS.entries()) await expectLine(page, lane, k + 1, id, um)
    }
    // and the probe reads the same there
    await page.mouse.move(...(await pagePoint(page, POINTS[1] ?? [0, 0], 0)))
    for (const [lane, layer] of [S, P].entries()) {
      const probe = Number(
        await page.locator(`.probe-cursor[data-layer="${layer}"]`).getAttribute('data-value'),
      )
      const line = lanes.nth(lane).locator('.line[data-pin="2"] .point').nth(0)
      relative1e6(Number(await line.getAttribute('data-value')), probe)
    }
    // the numbers in the legend, the point of each in the URL (to 0.1 um)
    await expect(page.locator('.pin-entry')).toHaveCount(3)
    await expect(page.locator('.pin-entry .pin-badge')).toHaveText(['1', '2', '3'])
    // a screen reader hears the number of each entry; each line has its number at its end
    await expect(page.locator('.pin-entry .pin-where').nth(1)).toHaveText(/^Point 2: x /)
    await expect(page.locator('.course .lane .end-label')).toHaveText([
      '1',
      '2',
      '3',
      '1',
      '2',
      '3',
    ])
    await expect.poll(() => urlPins(page).length).toBe(3)
    for (const [k, [x, y]] of urlPins(page).entries()) {
      expect(Math.abs(x - (POINTS[k]?.[0] ?? NaN))).toBeLessThanOrEqual(0.05 + 1e-9)
      expect(Math.abs(y - (POINTS[k]?.[1] ?? NaN))).toBeLessThanOrEqual(0.05 + 1e-9)
    }

    // a click on a marker removes its point, in every panel and the URL
    await page.mouse.click(
      ...(await centreOf(page.locator('.view-panel').nth(1).locator('.pin-marker[data-pin="2"]'))),
    )
    for (const panel of [0, 1]) await expect.poll(() => markers(page, panel)).toEqual(['1', '3'])
    await expect(lanes.nth(0).locator('.line')).toHaveCount(2)
    await expect.poll(() => urlPins(page).length).toBe(2)
    // the remove button of the legend: the others keep their numbers, colours and values
    const colour = await page
      .locator('.pin-entry[data-pin="3"] .pin-badge')
      .evaluate((e) => getComputedStyle(e).backgroundColor)
    await page.getByRole('button', { name: 'Remove point 1' }).click()
    for (const panel of [0, 1]) await expect.poll(() => markers(page, panel)).toEqual(['3'])
    await expect(page.locator('.pin-entry')).toHaveCount(1)
    expect(
      await page
        .locator('.pin-entry[data-pin="3"] .pin-badge')
        .evaluate((e) => getComputedStyle(e).backgroundColor),
    ).toBe(colour)
    await expectLine(page, 1, 3, 'P', POINTS[2] ?? [0, 0])
    // a new point takes the lowest free number
    await page.mouse.click(...(await pagePoint(page, POINTS[0] ?? [0, 0], 0)))
    await expect.poll(() => markers(page, 0)).toEqual(['1', '3'])
    await expectLine(page, 0, 1, 'S', POINTS[0] ?? [0, 0])
    // Clear removes all: the hint again, nothing in the URL
    await page.getByRole('button', { name: 'Clear' }).click()
    await expect(page.locator('.pin-marker')).toHaveCount(0)
    await expect(page.locator('.course .line')).toHaveCount(0)
    await expect(page.locator('.course .plot-note')).toHaveText(/Click the mesh to pin/)
    await expect.poll(() => new URL(page.url()).searchParams.has('pins')).toBe(false)
  })

  test('the_ninth_click_is_refused', async ({ page }) => {
    const eight = Array.from({ length: 8 }, (_, k) => centroid(4 * k + 3))
    await load(page, gridUrl, `&pins=${pinsQuery(eight)}`)
    await expect.poll(() => markers(page)).toEqual(['1', '2', '3', '4', '5', '6', '7', '8'])
    await expect(page.locator('.course .line')).toHaveCount(8)
    const status = page.locator('.course-status')
    await expect(status).toHaveText('')
    const ninth = vertex(2 * GRID.cols + 1)
    await page.mouse.click(...(await pagePoint(page, ninth)))
    await expect(status).toHaveText('At most 8 points: remove one first.')
    await expect.poll(() => markers(page)).toHaveLength(8)
    expect(urlPins(page)).toHaveLength(8)
    // one removed: the click pins again, under the freed number
    await page.getByRole('button', { name: 'Remove point 5' }).click()
    await expect(status).toHaveText('')
    await page.mouse.click(...(await pagePoint(page, ninth)))
    await expect(page.locator('.pin-marker')).toHaveCount(8)
    await expectLine(page, 0, 5, 'S', ninth)
  })

  test('points_of_the_url_are_shown_and_those_off_the_mesh_dropped', async ({ page }) => {
    // between the vertices: the values interpolated there
    const inside: [number, number] = [30_123.4, 20_234.5]
    const outside: [number, number] = [GRID.x0 + 100, GRID.y0 - 60]
    await load(page, gridUrl, `&vars=S,P&pins=${pinsQuery([outside, inside])}`, [S, P])
    await expect.poll(() => markers(page, 0)).toEqual(['1'])
    await expectLine(page, 0, 1, 'S', inside)
    await expectLine(page, 1, 1, 'P', inside)
    await expect(page.locator('.course-status')).toHaveText('The pinned point is off the mesh.')
    await expect.poll(() => urlPins(page)).toEqual([inside])
    // a click off the mesh pins nothing and says so
    await page.getByRole('button', { name: 'Remove point 1' }).click()
    await expect(page.locator('.course-status')).toHaveText('')
    await page.mouse.click(...(await pagePoint(page, outside)))
    await expect(page.locator('.course-status')).toHaveText('The pinned point is off the mesh.')
    await expect(page.locator('.pin-marker')).toHaveCount(0)
    // another URL's points: pinned anew, numbered in their order
    await load(page, gridUrl, `&pins=${pinsQuery([inside, POINTS[2] ?? [0, 0]])}`)
    await expect.poll(() => markers(page)).toEqual(['1', '2'])
  })

  test('the_legend_by_keyboard', async ({ page }) => {
    await load(page, gridUrl, `&pins=${pinsQuery(POINTS)}`)
    await expect(page.locator('.course .line')).toHaveCount(3)
    // Clear, then the remove buttons, in the order of the numbers
    await page.getByRole('button', { name: 'Clear' }).focus()
    await page.keyboard.press('Tab')
    await expect(page.getByRole('button', { name: 'Remove point 1' })).toBeFocused()
    // the focused entry's marker is highlighted
    await expect(page.locator('.pin-marker[data-pin="1"]')).toHaveClass(/highlighted/)
    await page.keyboard.press('Tab')
    await expect(page.getByRole('button', { name: 'Remove point 2' })).toBeFocused()
    await expect(page.locator('.pin-marker[data-pin="1"]')).not.toHaveClass(/highlighted/)
    // Enter removes it, the focus goes to the next
    await page.keyboard.press('Enter')
    await expect.poll(() => markers(page)).toEqual(['1', '3'])
    await expect(page.getByRole('button', { name: 'Remove point 3' })).toBeFocused()
    await page.keyboard.press('Space')
    // the last one: to the one before
    await expect(page.getByRole('button', { name: 'Remove point 1' })).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(page.locator('.pin-marker')).toHaveCount(0)
    await expect(page.locator('.course')).toBeFocused()
  })

  test('hover_a_line_or_an_entry_highlights_its_marker', async ({ page }) => {
    await load(page, gridUrl, `&vars=S,P&pins=${pinsQuery(POINTS)}`, [S, P])
    await expect(page.locator('.course .line')).toHaveCount(6)
    const highlighted = page.locator('.pin-marker.highlighted')
    await expect(highlighted).toHaveCount(0)
    // the legend's entry: its marker in both panels, its lines, the others dimmed
    await page.locator('.pin-entry[data-pin="2"]').hover()
    await expect(highlighted).toHaveCount(2)
    await expect(page.locator('.pin-marker.highlighted[data-pin="2"]')).toHaveCount(2)
    await expect(page.locator('.course .line.highlighted[data-pin="2"]')).toHaveCount(2)
    await expect(page.locator('.course .line.dimmed')).toHaveCount(4)
    // a line of the plot
    const point = page.locator('.course .lane').nth(1).locator('.line[data-pin="3"] .point').nth(2)
    await point.hover()
    await expect(page.locator('.pin-marker.highlighted[data-pin="3"]')).toHaveCount(2)
    await expect(page.locator('.pin-entry.highlighted')).toHaveAttribute('data-pin', '3')
    // a marker on the mesh: its entry and its lines
    await page.mouse.move(
      ...(await centreOf(page.locator('.view-panel').nth(0).locator('.pin-marker[data-pin="1"]'))),
    )
    await expect(page.locator('.pin-entry.highlighted')).toHaveAttribute('data-pin', '1')
    await page.mouse.move(0, 0)
    await expect(highlighted).toHaveCount(0)
    await expect(page.locator('.course .line.dimmed')).toHaveCount(0)
  })

  test('numbers_stay_when_another_store_opens_and_a_reload_numbers_anew', async ({ page }) => {
    const { url } = await ownStore('grid')
    await load(page, gridUrl, `&pins=${pinsQuery(POINTS)}`)
    await page.getByRole('button', { name: 'Remove point 2' }).click()
    await expect.poll(() => markers(page)).toEqual(['1', '3'])
    // another store of the same scene: the points keep their numbers and colours
    await page.locator('slidesim-viewer').evaluate((e, next) => {
      e.setAttribute('result', next)
    }, url)
    await firstFrames(page, [S])
    await expect(page.locator('.course .line')).toHaveCount(2)
    await expect.poll(() => markers(page)).toEqual(['1', '3'])
    await expectLine(page, 0, 3, 'S', tenth(POINTS[2] ?? [0, 0]))
    // a reload, a link: numbered in their order
    await page.reload()
    await firstFrames(page, [S])
    await expect.poll(() => markers(page)).toEqual(['1', '2'])
  })

  test('more_than_eight_in_the_url', async ({ page }) => {
    const ten = Array.from({ length: 10 }, (_, k) => centroid(6 * k + 3))
    await load(page, gridUrl, `&vars=S,P&pins=${pinsQuery(ten)}`, [S, P])
    await expect(page.locator('.pin-marker')).toHaveCount(16)
    await expect(page.locator('.course-status')).toHaveText('At most 8 points: 2 dropped.')
    // the legend runs on in the side column, which scrolls: the page keeps its height
    await expect(page.locator('.pin-entry')).toHaveCount(8)
    expect(await page.evaluate(() => document.documentElement.scrollHeight)).toBeLessThanOrEqual(
      800,
    )
    await expect.poll(() => urlPins(page)).toEqual(ten.slice(0, 8).map(tenth))
    // one off the mesh first: the eight after it
    const off: [number, number] = [GRID.x0 + 100, GRID.y0 - 60]
    await load(page, gridUrl, `&pins=${pinsQuery([off, ...ten.slice(0, 8)])}`)
    await expect(page.locator('.pin-marker')).toHaveCount(8)
    await expect(page.locator('.course-status')).toHaveText('The pinned point is off the mesh.')
  })

  test('clear_by_keyboard_and_the_ninth_click_said_each_time', async ({ page }) => {
    const eight = Array.from({ length: 8 }, (_, k) => centroid(4 * k + 3))
    await load(page, gridUrl, `&pins=${pinsQuery(eight)}`)
    await expect(page.locator('.course .line')).toHaveCount(8)
    // each refusal is a new message of the status: a screen reader says it again
    const status = page.locator('.course-status')
    await status.evaluate((element) => {
      const said: string[] = []
      new MutationObserver(() => {
        if (element.textContent) said.push(element.textContent)
      }).observe(element, { childList: true, characterData: true, subtree: true })
      ;(element as HTMLElement & { said?: string[] }).said = said
    })
    const ninth = await pagePoint(page, vertex(2 * GRID.cols + 1))
    await page.mouse.click(...ninth)
    await expect(status).toHaveText('At most 8 points: remove one first.')
    await page.mouse.click(...ninth)
    await expect
      .poll(() => status.evaluate((e) => (e as HTMLElement & { said?: string[] }).said?.length))
      .toBe(2)
    // Clear by the keyboard: the focus goes to the time course
    await page.getByRole('button', { name: 'Clear' }).focus()
    await page.keyboard.press('Enter')
    await expect(page.locator('.pin-marker')).toHaveCount(0)
    await expect(page.locator('.course')).toBeFocused()
  })

  test('the_host_sets_points_without_a_pins_event', async ({ page }) => {
    await open(page)
    const element = page.locator('slidesim-viewer')
    await element.evaluate((e) => {
      const events: string[] = []
      e.addEventListener('pins', (event) => events.push((event as CustomEvent<[string]>).detail[0]))
      ;(e as HTMLElement & { events?: string[] }).events = events
    })
    const events = () => element.evaluate((e) => (e as HTMLElement & { events?: string[] }).events)
    await element.evaluate(
      (e, text) => {
        e.setAttribute('pins', text)
      },
      pinsQuery(POINTS.slice(0, 2)),
    )
    await expect(page.locator('.pin-marker')).toHaveCount(2)
    expect(await events()).toEqual([])
    // the user's point: one event, with all points
    await page.mouse.click(...(await pagePoint(page, POINTS[2] ?? [0, 0])))
    await expect(page.locator('.pin-marker')).toHaveCount(3)
    await expect.poll(events).toHaveLength(1)
    expect(parsePinsText((await events())?.[0] ?? '')).toHaveLength(3)
  })

  test('the_lines_of_a_long_store_grow_as_their_times_arrive', async ({ page }) => {
    const longUrl = `${server.url}long/result.zarr`
    const three = [centroid(5), centroid(21), centroid(40)]
    // the later times arrive late
    delay = (path) => (/\/result\.zarr\/fields\/S\/c\/(2\d|3\d)\//.test(path) ? 2_000 : 0)
    await page.goto(`/?result=${encodeURIComponent(longUrl)}&pins=${pinsQuery(three)}`)
    const lines = page.locator('.course .line')
    await expect(lines).toHaveCount(3)
    // the first times are drawn while the later still load
    for (let k = 0; k < 3; k++) {
      await expect.poll(() => lines.nth(k).locator('.point').count()).toBeGreaterThanOrEqual(20)
    }
    await expect(page.locator('.course-loading')).toHaveText(/^Loading 20 of 40 times/)
    for (let k = 0; k < 3; k++) {
      await expect(lines.nth(k).locator('.point')).toHaveCount(LONG_TIMES.length, {
        timeout: 20_000,
      })
    }
    for (const [k, um] of three.entries()) {
      const points = lines.nth(k).locator('.point')
      for (const t of [0, 19, 39]) {
        relative1e6(
          Number(await points.nth(t).getAttribute('data-value')),
          fieldAt('S', t, tenth(um)),
        )
      }
    }
  })

  test('adding_points_keeps_the_layout', async ({ page }) => {
    await open(page, gridUrl, 'S,P', [S, P])
    await page.mouse.click(...(await pagePoint(page, POINTS[0] ?? [0, 0])))
    await expect(page.locator('.course .line')).toHaveCount(2)
    const plot = await page.locator('.course .plot-box').boundingBox()
    const stage = await page.locator('.stage').boundingBox()
    await page.mouse.click(...(await pagePoint(page, POINTS[1] ?? [0, 0])))
    await page.mouse.click(...(await pagePoint(page, POINTS[2] ?? [0, 0])))
    await expect(page.locator('.course .line')).toHaveCount(6)
    // the plot stays where it was, at its size: the legend grows below it
    expect(await page.locator('.course .plot-box').boundingBox()).toEqual(plot)
    expect(await page.locator('.stage').boundingBox()).toEqual(stage)
  })

  test('the_lines_grow_as_times_arrive_and_stay_while_they_load', async ({ page }) => {
    const { store, url } = await ownStore('partial')
    await load(page, url, `&pins=${pinsQuery(POINTS.slice(0, 2))}`)
    const lines = page.locator('.course .line')
    await expect(lines).toHaveCount(2)
    for (const k of [0, 1]) await expect(lines.nth(k).locator('.point')).toHaveCount(2)
    // the run goes on; the new times load slowly: the lines stay as they are meanwhile
    const next = join(dir, 'partial-next/result.zarr')
    for (const array of [
      'fields/S',
      'fields/P',
      `cells/${FIXTURE_CELL_VALUE}`,
      'extents/fields/S',
      'extents/fields/P',
      `extents/cells/${FIXTURE_CELL_VALUE}`,
    ]) {
      await cp(join(next, array, 'c'), join(store, array, 'c'), { recursive: true })
    }
    await writeFile(join(store, 'zarr.json.tmp'), await readFile(join(next, 'zarr.json')))
    await rename(join(store, 'zarr.json.tmp'), join(store, 'zarr.json'))
    delay = (path) => (/\/result\.zarr\/fields\/S\/c\/[23]/.test(path) ? 1_500 : 0)
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(page.locator('.course-loading')).toHaveText(/^Loading \d of 4 times/)
    for (const k of [0, 1]) await expect(lines.nth(k).locator('.point')).toHaveCount(2)
    for (const k of [0, 1]) {
      await expect(lines.nth(k).locator('.point')).toHaveCount(4, { timeout: 15_000 })
    }
    for (const [k, um] of POINTS.slice(0, 2).entries()) {
      const points = lines.nth(k).locator('.point')
      for (let t = 0; t < 4; t++) {
        relative1e6(
          Number(await points.nth(t).getAttribute('data-value')),
          fieldAt('S', t, tenth(um)),
        )
      }
    }
    await expect(page.locator('.course-loading')).toHaveCount(0)
  })
})

test.describe('pinned points by touch', () => {
  test.use({ viewport: { width: 1280, height: 800 }, hasTouch: true })

  test('a_tap_on_a_marker_highlights_it_a_second_removes_it', async ({ page }) => {
    const points: [number, number][] = [vertex(2 * GRID.cols + 4), vertex(3 * GRID.cols + 6)]
    await load(page, gridUrl, `&pins=${pinsQuery(points)}`)
    await expect(page.locator('.course .line')).toHaveCount(2)
    const [x, y] = await centreOf(page.locator('.pin-marker[data-pin="1"]'))
    // a fingertip beside the marker: it is highlighted, not removed
    await page.touchscreen.tap(x + 14, y + 6)
    await expect(page.locator('.pin-marker.highlighted')).toHaveAttribute('data-pin', '1')
    await expect(page.locator('.pin-marker')).toHaveCount(2)
    // a tap elsewhere ends the highlight and pins there
    const away = await pagePoint(page, vertex(GRID.cols + 1))
    await page.touchscreen.tap(...away)
    await expect(page.locator('.pin-marker.highlighted')).toHaveCount(0)
    await expect(page.locator('.pin-marker')).toHaveCount(3)
    // twice on the marker: removed
    await page.touchscreen.tap(x + 14, y + 6)
    await expect(page.locator('.pin-marker.highlighted')).toHaveCount(1)
    await page.touchscreen.tap(x + 14, y + 6)
    await expect.poll(() => markers(page)).toEqual(['2', '3'])
  })
})

test.describe('a log colour scale', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  /** The canvas's pixel at the point nearest `um` not within 4 um of an edge, and its centre. */
  async function pixelAt(
    page: Page,
    um: [number, number],
  ): Promise<{ colour: [number, number, number]; um: [number, number] }> {
    const png = await shot(page)
    const box = await page.locator(CANVAS).boundingBox()
    if (!box) throw new Error('no canvas')
    const view = new View()
    view.setSize({ width: box.width, height: box.height, dpr: 1 })
    view.setBounds(bounds(MESH.vertices))
    // up the column of `um` to the first place 4 um from every edge drawn
    const [x0, y0] = view.toPx(um)
    for (let dy = 0; dy < 40; dy++) {
      for (const y of [y0 + dy, y0 - dy]) {
        const [px, py] = [Math.floor(x0), Math.floor(y)]
        const centre = view.toUm([px + 0.5, py + 0.5])
        if (edgeDistance(centre) < 4) continue
        const i = 4 * (py * png.width + px)
        return {
          colour: [png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0],
          um: centre,
        }
      }
    }
    throw new Error('no pixel off the edges')
  }
  /** The P1 value of S of `S` at `um`, as the mesh draws it. */
  function sAt(S: (x: number) => number, um: [number, number]): number {
    const hit = new MeshLocator({ vertices: MESH.vertices, cells: MESH.triangles }).find(...um)
    if (!hit) throw new Error('off the mesh')
    return interpolate(hit, nodal(S))
  }
  const worst = (a: readonly number[], b: readonly number[]) =>
    Math.max(...a.map((v, c) => Math.abs(v - (b[c] ?? 0))))
  const logBox = (page: Page) =>
    page.locator('.legend').first().getByRole('checkbox', { name: 'Log scale of S' })

  test('the_log_switch_colours_decades_evenly', async ({ page }) => {
    const viewer = await open(page, decadesUrl)
    await expect(viewer).toHaveAttribute('data-drawn-range', '1,1000')
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    // S is 31.6 here: in log over [1, 1000] half way, the colormap's middle
    const x = GRID.x0 + (GRID_WIDTH * 30.6) / 999
    const linear = await pixelAt(page, [x, GRID.y0 + 200])
    const v = sAt(decadesS, linear.um)
    expect(Math.abs(v - 31.6)).toBeLessThan(1)
    expect(
      worst(linear.colour, sampleColormap(colormaps.viridis, (v - 1) / 999)),
    ).toBeLessThanOrEqual(2)
    await logBox(page).check()
    await expect(page.getByText('linear: the range is too narrow for log')).toBeVisible()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    await expect(viewer).toHaveAttribute('data-drawn-range', '1,1000')
    const log = await pixelAt(page, [x, GRID.y0 + 200])
    expect(worst(log.colour, sampleColormap(colormaps.viridis, 0.5))).toBeLessThanOrEqual(2)
    expect(
      worst(log.colour, sampleColormap(colormaps.viridis, Math.log(v) / Math.log(1000))),
    ).toBeLessThanOrEqual(2)
    // the legend says so, its ticks the ends and the decades between them
    const legend = page.locator('.legend').first()
    await expect(legend.locator('.note')).toHaveText('Range of the one time, log')
    expect(
      await legend
        .locator('.ticks > span')
        .evaluateAll((spans) => spans.map((s) => Number(s.getAttribute('data-value')))),
    ).toEqual([1, 10, 100, 1000])
    // off again: linear
    await logBox(page).uncheck()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    expect(
      worst((await pixelAt(page, [x, GRID.y0 + 200])).colour, linear.colour),
    ).toBeLessThanOrEqual(1)
  })

  test('log_on_a_range_from_0_starts_by_the_rule_of_its_mode', async ({ page }) => {
    // S is 0 on the left half of the grid and rises to 1000 on the right: its range is [0, 1000].
    // Over all times (the one time here) log starts six decades below the top, whatever was shown
    // before; over this time at its least value above 0. The values below the low end take the
    // first colour (P1 between a vertex of 0 and one above: the part below the low end), never
    // NaN's.
    const viewer = await open(page, risingUrl)
    const legend = page.locator('.legend').first()
    await expect(viewer).toHaveAttribute('data-drawn-range', '0,1000')
    await logBox(page).check()
    await expect(page.getByText('linear: the range is too narrow for log')).toBeVisible()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    const drawnRange = async () =>
      ((await viewer.getAttribute('data-drawn-range')) ?? '').split(',').map(Number)
    async function coloursFrom(lo: number) {
      const place = (v: number) => (v > lo ? Math.log(v / lo) / Math.log(1000 / lo) : 0)
      for (const x of [50, 250, 380, 450, 600, 700]) {
        const { colour, um } = await pixelAt(page, [GRID.x0 + x, GRID.y0 + 200])
        const expected = sampleColormap(colormaps.viridis, place(sAt(risingS, um)))
        expect(worst(colour, expected), `at x = ${String(x)}`).toBeLessThanOrEqual(2)
      }
    }
    expect(await drawnRange()).toEqual([1e-3, 1000])
    await expect(legend.locator('.note')).toHaveText('Range of the one time, log over 6 decades')
    await coloursFrom(1e-3)

    await page.getByLabel('Range of S', { exact: true }).selectOption('time')
    const lo = Math.min(...nodal(risingS).filter((v) => v > 0))
    await expect(viewer).toHaveAttribute('data-drawn-range', `${String(lo)},1000`)
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    await expect(legend.locator('.note')).toHaveText(
      'Range of this time, log from the least value above 0',
    )
    await coloursFrom(lo)
  })

  test('the_labels_of_a_log_scale_keep_apart', async ({ page }) => {
    // over [1e-10, 1e-4] (six decades below 1e-4): long labels at the ends, the decades between
    // thinned so that every label keeps 12 px from the next (TICK_GAP), measured in their font
    const viewer = await open(page, tinyUrl)
    await logBox(page).check()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'log')
    const legend = page.locator('.legend').first()
    await expect(legend.locator('.tick-lo')).toHaveText('1.00e\u221210 mM')
    const boxes = await legend
      .locator('.log-ticks > span')
      .evaluateAll((spans) => spans.map((s) => s.getBoundingClientRect()))
    expect(boxes.length).toBeGreaterThan(2)
    boxes.sort((a, b) => a.left - b.left)
    for (const [k, box] of boxes.entries()) {
      if (k > 0) expect(box.left - (boxes[k - 1]?.right ?? 0)).toBeGreaterThanOrEqual(11.5)
    }
  })

  test('a_nearly_flat_range_in_log_is_coloured_as_in_linear', async ({ page }) => {
    // S spans [1, 1 + 5e-7]: the f32 log of so near 1 is noise, and log and linear differ by less
    // than 1e-7 there; log asked for draws the linear places, smooth, and the status and the
    // legend say linear (range.ts `logRatio`: one rule for the legend, the status and the shaders)
    const viewer = await open(page, flatUrl)
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    const [lo = NaN, hi = NaN] = ((await viewer.getAttribute('data-drawn-range')) ?? '')
      .split(',')
      .map(Number)
    expect(hi / lo).toBeLessThan(1.000001)
    const xs = [0.15, 0.3, 0.45, 0.6, 0.85].map((f) => GRID.x0 + f * GRID_WIDTH)
    const linear = []
    for (const x of xs) linear.push(await pixelAt(page, [x, GRID.y0 + 200]))
    await logBox(page).check()
    await expect(page.getByText('linear: the range is too narrow for log')).toBeVisible()
    await expect(viewer).toHaveAttribute('data-drawn-scale', 'linear')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    for (const [k, x] of xs.entries()) {
      const { colour, um } = await pixelAt(page, [x, GRID.y0 + 200])
      const place = (sAt(flatS, um) - lo) / (hi - lo)
      expect(
        worst(colour, sampleColormap(colormaps.viridis, place)),
        `at x = ${String(x)}`,
      ).toBeLessThanOrEqual(2)
      expect(worst(colour, linear[k]?.colour ?? [])).toBeLessThanOrEqual(1)
    }
  })
})

test.describe('the shell at 390 px', () => {
  test.use({ viewport: { width: 390, height: 844 } })

  test('layout_at_390_px', async ({ page }) => {
    await open(page)
    await checkLayout(page, 390)
    // the time bar works there (not looping: playback ends at the last time)
    await page.getByRole('button', { name: 'Loop' }).click()
    await page.getByRole('button', { name: 'Play' }).click()
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible({ timeout: 10_000 })
    await expect(timeSlider(page)).toHaveValue('4')
    // and a pinned point's plot fits
    const [x, y] = await pagePoint(page, vertex(2 * GRID.cols + 4))
    await page.mouse.click(x, y)
    await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
    await checkLayout(page, 390)
  })

  test('several_variables_at_390_px', async ({ page }) => {
    await open(page, gridUrl, 'S,P', ['field:S', 'field:P'])
    // two: stacked, the full width each
    const panels = page.locator('.view-panel')
    const [a, b] = [await panels.nth(0).boundingBox(), await panels.nth(1).boundingBox()]
    if (!a || !b) throw new Error('no panels')
    expect(b.x).toBeCloseTo(a.x, 0)
    expect(b.y).toBeGreaterThan(a.y + a.height - 2)
    expect(a.width).toBeGreaterThan(380)
    await checkLayout(page, 390)
    // four: two by two
    await addVariable(page, `cells:${FIXTURE_CELL_VALUE}`)
    await addVariable(page, `cells:${ATP}`)
    await drawnAll(page, ['field:S', 'field:P', `cells:${FIXTURE_CELL_VALUE}`, `cells:${ATP}`], 0)
    const [c, d] = [await panels.nth(0).boundingBox(), await panels.nth(1).boundingBox()]
    if (!c || !d) throw new Error('no panels')
    expect(d.y).toBeCloseTo(c.y, 0)
    expect(d.x).toBeGreaterThan(c.x + c.width - 2)
    await checkLayout(page, 390)
    await panels.nth(3).scrollIntoViewIfNeeded()
    const [x, y] = await pagePoint(page, vertex(2 * GRID.cols + 4), 3)
    await page.mouse.click(x, y)
    await expect(page.locator('.course .lane')).toHaveCount(4)
    await expect(page.locator('.pin-marker')).toHaveCount(4)
    await checkLayout(page, 390)
  })

  test('several_points_at_390_px', async ({ page }) => {
    const eight = Array.from({ length: 8 }, (_, k) => centroid(4 * k + 3))
    await load(page, gridUrl, `&vars=S,P&pins=${pinsQuery(eight.slice(0, 3))}`, [
      'field:S',
      'field:P',
    ])
    await expect(page.locator('.course .line')).toHaveCount(6)
    await checkLayout(page, 390)
    await load(page, gridUrl, `&vars=S,P&pins=${pinsQuery(eight)}`, ['field:S', 'field:P'])
    await expect(page.locator('.course .line')).toHaveCount(16)
    await expect(page.locator('.pin-entry')).toHaveCount(8)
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

/** The variables of the screenshots: one, two and four panels. */
const REVIEW_VARS = ['S', 'S,P', `S,P,${FIXTURE_CELL_VALUE},${ATP}`]

for (const size of SIZES) {
  for (const scheme of ['light', 'dark'] as const) {
    test.describe(`review ${String(size.width)} ${scheme}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      for (const vars of REVIEW_VARS) {
        const n = vars.split(',').length
        const name = `${String(size.width)}_${scheme}_${String(n)}`
        test(`review_fixture_${name}`, async ({ page }, testInfo) => {
          const layers = vars
            .split(',')
            .map((id) => (id.length === 1 ? `field:${id}` : `cells:${id}`))
          await open(page, gridUrl, vars, layers)
          await timeSlider(page).focus()
          await page.keyboard.press('ArrowRight')
          await page.keyboard.press('ArrowRight')
          await drawnAll(page, layers, 2)
          const [x, y] = await pagePoint(page, vertex(2 * GRID.cols + 4))
          await page.mouse.click(x, y)
          await expect(page.locator('.course .point')).toHaveCount(n * TIMES.length)
          await page.mouse.move(...(await pagePoint(page, vertex(3 * GRID.cols + 6))))
          await expect(page.locator('.probe-cursor').first()).toHaveAttribute('data-value', /./)
          await review(page, testInfo, `shell-fixture-${name.replaceAll('_', '-')}.png`)
        })
      }
    })
  }
}

/**
 * The screenshots of several pinned points, 3 and 8, with one and two variables, the fourth
 * highlighted: for the review by eye, with `VIEWER_SHOTS` only.
 */
for (const size of SIZES) {
  for (const scheme of ['light', 'dark'] as const) {
    test.describe(`review pins ${String(size.width)} ${scheme}`, () => {
      test.skip(process.env.VIEWER_SHOTS === undefined, 'a review by eye: VIEWER_SHOTS')
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      for (const vars of ['S', 'S,P']) {
        for (const count of [3, 8]) {
          const layers = vars.split(',').map((id) => `field:${id}`)
          const name = `${String(size.width)}-${scheme}-${String(layers.length)}-${String(count)}`
          test(`review_pins_${name}`, async ({ page }, testInfo) => {
            const points = Array.from({ length: count }, (_, k) => centroid(8 * k + 3))
            const pins = points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(';')
            await load(page, gridUrl, `&vars=${vars}&pins=${pins}`, layers)
            await timeSlider(page).focus()
            await page.keyboard.press('ArrowRight')
            await page.keyboard.press('ArrowRight')
            await drawnAll(page, layers, 2)
            await expect(page.locator('.course .point')).toHaveCount(
              layers.length * count * TIMES.length,
            )
            if (count > 3) await page.locator('.pin-entry[data-pin="4"]').hover()
            else await page.mouse.move(0, 0)
            await review(page, testInfo, `shell-pins-${name}.png`)
          })
        }
      }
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

  test.describe('several points', () => {
    test.use({ viewport: { width: 1280, height: 800 } })

    test('the_range_over_all_times_of_the_lobule_is_shown_at_once', async ({ page }) => {
      // the range of the extents the Rust writer stored, against the frames read in Node
      const result = await openZarrResult(store)
      let lo = Infinity
      let hi = -Infinity
      for (let t = 0; t < LOBULE_TIMES.length; t++) {
        const [a, b] = extent(await result.field('S', t))
        lo = Math.min(lo, a)
        hi = Math.max(hi, b)
      }
      const frames: string[] = []
      const extentReads: string[] = []
      page.on('request', (request) => {
        const { pathname } = new URL(request.url())
        const frame = /\/fields\/S\/c\/(\d+)\/0$/.exec(pathname)?.[1]
        if (frame !== undefined) frames.push(frame)
        if (pathname.includes('/extents/fields/S/c/')) extentReads.push(pathname)
      })
      await open(page, store, 'S', ['field:S'])
      const legend = page.locator('.legend')
      await expect(legend.locator('.note')).toHaveText(
        `Range of all ${String(LOBULE_TIMES.length)} times`,
      )
      await expect(legend).toHaveAttribute('data-lo', String(lo))
      await expect(legend).toHaveAttribute('data-hi', String(hi))
      // no other frame was loaded for it, and the extents were one request
      expect([...new Set(frames)]).toEqual(['0'])
      expect(extentReads).toEqual(['/result.zarr/extents/fields/S/c/0/0'])
    })

    test('two_points_on_the_lobule_read_the_store', async ({ page }) => {
      const result = await openZarrResult(store)
      const cell = result.meta.cell_values[0]
      if (!cell) throw new Error('no cell value')
      const mesh = result.mesh
      const locator = new MeshLocator(mesh)
      const cellIndex = cellIndexOfTriangles(mesh.element, result.cellElement)
      // two triangles of cells, at their centroids (to 0.1 um, as the URL is)
      const middle = (k: number): [number, number] => {
        const corners = [0, 1, 2].map((i) => mesh.cells[3 * k + i] ?? 0)
        const c = (d: number) =>
          corners.reduce((sum, v) => sum + (mesh.vertices[2 * v + d] ?? 0), 0) / 3
        return tenth([c(0), c(1)])
      }
      const ofCells = Array.from(cellIndex.keys()).filter((k) => (cellIndex[k] ?? -1) >= 0)
      const points = [1 / 3, 2 / 3].map((f) => middle(ofCells[Math.floor(f * ofCells.length)] ?? 0))
      const layers = ['field:S', `cells:${cell}`]
      await load(page, store, `&vars=S,${cell}&pins=${pinsQuery(points)}`, layers)
      await expect(page.locator('.pin-marker')).toHaveCount(4)
      const lanes = page.locator('.course .lane')
      for (const [lane, layer] of layers.entries()) {
        const kind = layer.startsWith('field') ? 'field' : 'cells'
        const id = layer.slice(layer.indexOf(':') + 1)
        for (const [k, um] of points.entries()) {
          const hit = locator.find(...um)
          if (!hit) throw new Error('off the lobule')
          const line = lanes.nth(lane).locator(`.line[data-pin="${String(k + 1)}"] .point`)
          await expect(line).toHaveCount(LOBULE_TIMES.length, { timeout: 20_000 })
          for (let t = 0; t < LOBULE_TIMES.length; t++) {
            const values = kind === 'field' ? await result.field(id, t) : await result.cells(id, t)
            const expected = sample({ kind, id }, values, hit, cellIndex)
            const actual = Number(await line.nth(t).getAttribute('data-value'))
            if (expected === 0) expect(actual).toBe(0)
            else relative1e6(actual, expected)
          }
        }
      }
    })
  })

  for (const size of SIZES) {
    for (const scheme of ['light', 'dark'] as const) {
      test.describe(`${String(size.width)} ${scheme}`, () => {
        test.use({
          viewport: { width: size.width, height: size.height },
          deviceScaleFactor: size.scale,
          colorScheme: scheme,
        })

        for (const vars of ['S', 'S,P']) {
          const layers = vars.split(',').map((id) => `field:${id}`)
          const name = `${String(size.width)}-${scheme}-${String(layers.length)}`
          test(`review_lobule_${name}`, async ({ page }, testInfo) => {
            await open(page, store, vars, layers)
            await timeSlider(page).focus()
            await page.keyboard.press('End')
            await drawnAll(page, layers, LOBULE_TIMES.length - 1)
            // the focus of the time bar scrolled the page at 390 px: the canvas back in view, so
            // that the click lands on it whatever the height of the tool bar above
            const canvas = page.locator(CANVAS).first()
            await canvas.scrollIntoViewIfNeeded()
            const box = await canvas.boundingBox()
            if (!box) throw new Error('no canvas')
            await page.mouse.click(box.x + box.width * 0.3, box.y + box.height * 0.4)
            await expect(page.locator('.course .point')).toHaveCount(
              layers.length * LOBULE_TIMES.length,
            )
            await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.55)
            await review(page, testInfo, `shell-lobule-${name}.png`)
          })
        }
      })
    }
  }
})
