// The live page, the lobule demo (docs/demo/lobule), in Chromium: the bundle of
// scripts/wasm/bundle.sh, made once for this file where the browser build exists, served
// statically without the headers of cross-origin isolation, as GitHub Pages serves it (the page's
// service worker coi.js adds them). It runs on the kernel pool and on one thread, its results
// against the same run in Node, the time bar covering the frames computed so far; the isolation
// and the pool fall back as they should; the 3D slab (`?scene=slab3d`) draws its first frame
// in the 3D view, cut at its slice, which follows the frames as they come with the camera kept.
// At most 3 kernel workers, by `?workers=N`, for the CPU rules (docs/development.md).
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import {
  expect,
  test,
  type Browser,
  type BrowserContextOptions,
  type Locator,
  type Page,
  type Worker,
} from '@playwright/test'
import { PNG } from 'pngjs'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'
import { SLABS } from '../src/live/study'
import { grouped } from '../src/ui/format'
import { serve, type Served } from '../scripts/serve'
import {
  BUNDLE_MS,
  bundleSite,
  HAS_BROWSER_BUILD,
  LIVE_PAGE,
  REPO,
  slabFirstFrame,
  stopIfRunning,
} from './live-site'

test.skip(!HAS_BROWSER_BUILD, 'no browser build of voxstrata: scripts/wasm/build.sh')
test.describe.configure({ timeout: 240_000 })

let dir: string | undefined
let served: Served | undefined

test.beforeAll(async () => {
  test.setTimeout(BUNDLE_MS + 30_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-live-'))
  await bundleSite(dir)
  served = await serve(dir)
})

test.afterAll(async () => {
  await served?.close()
  if (dir) await rm(dir, { recursive: true, force: true })
})

/** What the page tells of its run (the `liveRun` of `<voxstrata-viewer live>`). */
interface LiveRun {
  inputs: { scene: unknown; study: unknown } | null
  /** The newest frame: its index and time, the L2 norm of S of voxstrata's summary, and the sum
   * of the squares of the nodal values of S (the page's arithmetic). */
  frame: { index: number; time: number; l2: number; squares: number } | null
  done: boolean
  mode: { cores: number; workers: number; reason: string | null; detail?: string } | null
  stats: { calls: number; pooled: number; local: number } | null
}

/** The page's run. */
function liveRun(page: Page): Promise<LiveRun> {
  return page.evaluate(() => {
    const viewer = document.querySelector('voxstrata-viewer') as unknown as { liveRun: LiveRun }
    return JSON.parse(JSON.stringify(viewer.liveRun)) as LiveRun
  })
}

interface Opened {
  page: Page
  /** The console errors, the page errors and the failed responses. */
  errors: string[]
  /** The documents the page loaded. */
  loads: () => number
  /** The paths of every worker the page started (the nested kernel workers too). */
  workers: string[]
  /** Those still running. */
  live: Set<Worker>
}

/**
 * A new page of the live page at `demo/lobule/index.html?<query>` in a context of its own
 * (`options`), once its Run button is enabled (the isolation settled, after the reload of the
 * service worker's first visit). `prepare(page)` runs before the page loads. The context closes
 * when the test ends, also when it fails, so that no kernel worker outlives it.
 */
async function openLive(
  browser: Browser,
  query: string,
  options: BrowserContextOptions = {},
  prepare: (page: Page) => Promise<void> = () => Promise.resolve(),
): Promise<Opened> {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, ...options })
  contexts.push(context)
  const page = await context.newPage()
  await prepare(page)
  const errors: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('response', (response) => {
    if (response.status() >= 400) errors.push(`${String(response.status())} ${response.url()}`)
  })
  // documents loaded: not the changes of the URL within one (`?vars=` as the variables change)
  let loads = 0
  page.on('domcontentloaded', () => {
    loads += 1
  })
  const workers: string[] = []
  const live = new Set<Worker>()
  page.on('worker', (worker) => {
    const path = new URL(worker.url()).pathname
    workers.push(path)
    // the simulation's workers: not the worker of the pressure lines and flow arrows (the page
    // shows them, plines=1 arrows=1), which stays while the view holds the run's perfusion
    if (workerName(path) === FLOW_WORKER) return
    live.add(worker)
    worker.on('close', () => live.delete(worker))
  })
  await page.goto(`${served?.url ?? ''}${LIVE_PAGE}?${query}`)
  await expect(page.locator('#run')).toBeEnabled({ timeout: 60_000 })
  return { page, errors, loads: () => loads, workers, live }
}

const contexts: { close(): Promise<void> }[] = []
test.afterEach(async () => {
  await Promise.all(contexts.splice(0).map((context) => context.close()))
})

/** Runs the page for `minutes` and gives its run at the end. */
async function runLive(page: Page, minutes: number): Promise<LiveRun> {
  await page.locator('#minutes').fill(String(minutes))
  await page.locator('#run').click()
  await page.waitForFunction(
    () => {
      const viewer = document.querySelector('voxstrata-viewer') as HTMLElement & {
        liveRun: LiveRun
      }
      return viewer.liveRun.done || viewer.shadowRoot?.querySelector('#error') != null
    },
    null,
    { timeout: 200_000, polling: 250 },
  )
  await expect(page.locator('#error')).toBeHidden()
  await expect(page.locator('#status')).toHaveText(
    new RegExp(`^Done: ${String(minutes)} min simulated in [\\d.]+ s\\.$`),
  )
  // the wall time of the run in the cells, in the transport and in all
  for (const id of ['#time-cells', '#time-transport', '#time-total']) {
    await expect(page.locator(id)).toHaveText(/^[\d.]+$/)
  }
  await expectTotals(page)
  return liveRun(page)
}

/** The totals of the run's summary, each in the one number format of the shell. */
async function expectTotals(page: Page): Promise<void> {
  await expect(page.locator('#totals dt')).toHaveText([
    'Amount of S',
    'Amount of P',
    'S from the cells',
    'P from the cells',
    'Cells',
    'Portal inflow',
  ])
  const values = await page.locator('#totals dd').allTextContents()
  // the cells counted, all their digits
  expect(values.at(4)).toMatch(/^\d{1,3}(\u202f\d{3})*$/)
  for (const value of values.filter((_, k) => k !== 4)) {
    // 3 significant digits, grouped in threes by a narrow space, an exponent only below 0.001 or
    // from 10^9 on, the units after a space which does not break: the amounts in mol with an SI
    // prefix per µm of the lobule's thickness, the inflow in µm²/s
    const number = /\u2212?(\d{1,3}(\u202f\d{3})*(\.\d+)?|\d\.\d{2}e\u2212?\d+)/.source
    expect(value).toMatch(new RegExp(`^${number}\u00a0([afpnµm]?mol/µm|µm²/s)$`))
    const mantissa = value.split('e')[0] ?? ''
    const digits = mantissa.replace(/\D/g, '').replace(/^0+/, '').replace(/0+$/, '')
    expect(digits.length, value).toBeLessThanOrEqual(3)
  }
}

function timeSlider(page: Page): Locator {
  return page.getByRole('slider', { name: 'Time' })
}

/**
 * The time bar covers the `n` output times of a run, `last` the text of the last one, the panels
 * of `layers` drawn at it.
 */
async function expectTimeBar(
  page: Page,
  n: number,
  last: string,
  layers: string[] = ['field:S'],
): Promise<void> {
  await expect(timeSlider(page)).toHaveAttribute('max', String(n - 1))
  await expect(timeSlider(page)).toHaveValue(String(n - 1))
  await expect(page.locator('.time-end')).toHaveText(last)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute(
    'data-drawn',
    layers.map((layer) => `${layer}@${String(n - 1)}`).join(' '),
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

interface Voxstrata {
  createSimulation(options: object): Promise<{
    step(): number | null
    readonly time: number
    readonly mesh: { vertices: Float64Array; cells: Uint32Array; element: BigUint64Array }
    readonly cellIds: BigUint64Array
    field(id: string): Float64Array
    cellValues(name: string): Float64Array
    summary(): { fields: Record<string, { l2_norm: number[] }> }
    free(): void
  }>
}

/** The modules and the SPT model, as `createSimulation` takes them (target/wasm/artifacts.env). */
async function modules(): Promise<object> {
  const text = await readFile(join(REPO, 'target/wasm/artifacts.env'), 'utf8')
  const paths = new Map(
    text
      .split('\n')
      .filter((line) => !line.startsWith('#') && line.includes('='))
      .map((line) => [line.slice(0, line.indexOf('=')), line.slice(line.indexOf('=') + 1)]),
  )
  const file = (key: string) => readFile(paths.get(key) ?? key)
  return {
    voxstrata: await file('VOXSTRATA_WASM'),
    compiler: await file('SBMLSIM_COMPILER'),
    mathlib: await file('SBMLSIM_MATHLIB'),
    sbml: await readFile(join(REPO, 'testdata/models/spt_liver_cell.xml'), 'utf8'),
  }
}

/** The end of a run in Node: what the page's is compared with. */
interface NodeRun {
  time: number
  l2: number
  squares: number
  vertices: Float64Array
  triangles: Uint32Array
  element: BigUint64Array
  cellIds: BigUint64Array
  /** The nodal values of S and the cell values of protein at the last output time. */
  S: Float64Array
  protein: Float64Array
}

const nodeRuns = new Map<string, Promise<NodeRun>>()
function nodeRun(inputs: object): Promise<NodeRun> {
  const key = JSON.stringify(inputs)
  let run = nodeRuns.get(key)
  if (!run) {
    run = (async () => {
      const url = pathToFileURL(join(REPO, 'wasm/js/voxstrata.mjs')).href
      const voxstrata = (await import(url)) as Voxstrata
      const sim = await voxstrata.createSimulation({ ...(await modules()), ...inputs })
      while (sim.step() !== null);
      const l2 = sim.summary().fields.S?.l2_norm.at(-1) ?? NaN
      let squares = 0
      for (const v of sim.field('S')) squares += v * v
      const time = sim.time
      // the mesh is the simulation's own: copied before it is freed
      const mesh = {
        vertices: Float64Array.from(sim.mesh.vertices),
        triangles: Uint32Array.from(sim.mesh.cells),
        element: BigUint64Array.from(sim.mesh.element),
        cellIds: BigUint64Array.from(sim.cellIds),
      }
      const S = sim.field('S')
      const protein = sim.cellValues('protein')
      sim.free()
      return { time, l2, squares, ...mesh, S, protein }
    })()
    nodeRuns.set(key, run)
  }
  return run
}

/** The bits of `x`, for an exact comparison. */
function bits(x: number): string {
  return Buffer.from(Float64Array.of(x).buffer).toString('hex')
}

/** The page's L2 norm of S and sum of squares against Node's, bit for bit. */
async function expectSameAsNode(run: LiveRun, label: string): Promise<void> {
  if (!run.inputs || !run.frame) throw new Error(`${label}: no run`)
  const node = await nodeRun(run.inputs)
  expect(run.frame.time).toBe(node.time)
  expect(bits(run.frame.l2), `${label}: L2 norm of S, page ${String(run.frame.l2)}`).toBe(
    bits(node.l2),
  )
  expect(bits(run.frame.squares), `${label}: sum of squares of S`).toBe(bits(node.squares))
}

/** The workers of `paths` by file name: `{"worker.mjs": 1, "kernel-worker.mjs": 2}`. */
/** The worker of the pressure lines and flow arrows of the 2D view (src/gpu/flow2d.worker.ts). */
const FLOW_WORKER = 'flow2d.worker.js'

/** The file name of a worker's script, without the hash the bundler gives a chunk. */
function workerName(path: string): string {
  return path.slice(path.lastIndexOf('/') + 1).replace(/-[\w-]{8}\.js$/, '.js')
}

function count(paths: string[]): Record<string, number> {
  const counts: Record<string, number> = {}
  for (const path of paths) {
    const name = workerName(path)
    counts[name] = (counts[name] ?? 0) + 1
  }
  return counts
}

/** Moves the time slider to `t`, as a user drags it. */
async function scrub(page: Page, t: number): Promise<void> {
  await timeSlider(page).evaluate((slider, value) => {
    const input = slider as HTMLInputElement
    input.value = String(value)
    input.dispatchEvent(new Event('input', { bubbles: true }))
  }, t)
}

/** Waits for the page's run to reach the frame of index `index`. */
async function frameAt(page: Page, index: number): Promise<void> {
  await page.waitForFunction(
    (k) => {
      const viewer = document.querySelector('voxstrata-viewer') as unknown as { liveRun: LiveRun }
      return (viewer.liveRun.frame?.index ?? -1) >= k
    },
    index,
    { timeout: 100_000, polling: 100 },
  )
}

const NBSP = '\u00a0'

const CANVAS = '.mesh-view canvas'

/** The number of distinct colours of the canvas as the page shows it. */
async function canvasColours(page: Page): Promise<number> {
  const png = PNG.sync.read(await page.locator(CANVAS).screenshot({ animations: 'disabled' }))
  const colours = new Set<number>()
  for (let k = 0; k < png.data.length; k += 4) {
    colours.add(((png.data[k] ?? 0) << 16) | ((png.data[k + 1] ?? 0) << 8) | (png.data[k + 2] ?? 0))
  }
  return colours.size
}

/** The page point of `um` (um) on the canvas fitted to `vertices`. */
async function pagePoint(
  page: Page,
  vertices: Float64Array,
  um: [number, number],
): Promise<[number, number]> {
  const box = await page.locator(CANVAS).boundingBox()
  if (!box) throw new Error('no canvas')
  const view = new View()
  view.setSize({ width: box.width, height: box.height, dpr: 1 })
  view.setBounds(bounds(vertices))
  const [x, y] = view.toPx(um)
  return [box.x + x, box.y + y]
}

/** The vertex of `vertices` nearest to `um`. */
function nearestVertex(vertices: Float64Array, um: [number, number]): number {
  let best = 0
  let distance = Infinity
  for (let v = 0; v < vertices.length / 2; v++) {
    const d = Math.hypot((vertices[2 * v] ?? 0) - um[0], (vertices[2 * v + 1] ?? 0) - um[1])
    if (d < distance) [best, distance] = [v, d]
  }
  return best
}

function relative1e6(actual: number, expected: number): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-6 * Math.abs(expected))
}

/** A promise and the function which resolves it. */
function deferred(): [Promise<void>, () => void] {
  let resolve = () => undefined as unknown
  const promise = new Promise<void>((done) => {
    resolve = done
  })
  return [promise, () => resolve()]
}

test('live_run_fills_the_time_bar', async ({ browser }) => {
  const { page, errors, loads, workers } = await openLive(browser, 'workers=2')
  expect(loads(), 'at most one reload').toBeLessThanOrEqual(2)
  // the built viewer has its theme: Run in the accent, the stage on its soft surface
  const background = (selector: string) =>
    page.locator(selector).evaluate((element) => getComputedStyle(element).backgroundColor)
  expect(await background('#run')).toBe('rgb(59, 91, 219)')
  expect(await background('.result-empty')).toBe('rgb(246, 247, 249)')
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true)
  await expect(page.locator('#mode')).toHaveText('3 cores')
  await expect(page.locator('#cores')).toHaveValue('3')
  // a count being typed (here out of range) leaves the mode at the last valid one
  await page.locator('#cores').fill('0')
  await expect(page.locator('#mode')).toHaveText('3 cores')
  await page.locator('#cores').fill('3')
  const run = await runLive(page, 5)
  expect(run.frame?.time).toBe(300)
  await expect(page.locator('#mode')).toHaveText('3 cores')
  expect(run.mode).toEqual({ cores: 3, workers: 2, reason: null })
  expect(run.stats?.pooled).toBeGreaterThan(0)
  expect(run.stats?.calls).toBe((run.stats?.pooled ?? 0) + (run.stats?.local ?? 0))
  expect(count(workers)).toEqual({
    'worker.mjs': 1,
    'kernel-worker.mjs': 2,
    [FLOW_WORKER]: 1,
  })
  // the 6 output times of 5 min, the newest drawn
  await expectTimeBar(page, 6, `300${NBSP}s`)
  await expect(page.locator('.status')).toHaveText('6 times')
  // the defaults: the edges drawn, the range over all times computed, playback looping
  await expect(page.getByRole('checkbox', { name: 'Edges' })).toBeChecked()
  await expect(page.getByLabel('Range of S', { exact: true })).toHaveValue('all')
  await expect(page.getByRole('button', { name: 'Loop' })).toHaveAttribute('aria-pressed', 'true')
  await expectSameAsNode(run, 'live page on 2 kernel workers')
  // the drawing is that of the worker's frame: a field which varies, and the probe at a vertex
  // reads the value of the same run in Node
  const node = await nodeRun(run.inputs ?? {})
  const colours = await canvasColours(page)
  expect(colours, `the canvas of S has ${String(colours)} colours`).toBeGreaterThan(50)
  const { min, max } = bounds(node.vertices)
  const centre: [number, number] = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2]
  const v = nearestVertex(node.vertices, [centre[0] + 0.3 * (max[0] - min[0]), centre[1]])
  const at: [number, number] = [node.vertices[2 * v] ?? 0, node.vertices[2 * v + 1] ?? 0]
  const probe = page.locator('.probe-cursor')
  await page.mouse.move(...(await pagePoint(page, node.vertices, at)))
  await expect(probe).toHaveAttribute('data-value', /./)
  relative1e6(Number(await probe.getAttribute('data-value')), node.S[v] ?? NaN)
  // the steady perfusion of the run, which its worker posts with the mesh: the pressure a
  // variable of the panel, drawn at its one time
  const variable = page.getByLabel('Variable of panel 1')
  await expect(variable.locator('option[value="flow:pressure"]')).toHaveCount(1)
  // its pressure lines and flow arrows drawn (the page's plines=1 arrows=1), with their legend
  await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', 'plines arrows')
  const legend = page.locator('.flow-legend')
  await expect(legend).toContainText('Pressure lines every')
  await expect(legend).toContainText('Flow speed')
  // a cell value: flat over the triangles of its element
  await page.getByLabel('Variable of panel 1').selectOption('cells:protein')
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'cells:protein@5')
  await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
  const cellColours = await canvasColours(page)
  expect(cellColours, `the canvas of protein has ${String(cellColours)} colours`).toBeGreaterThan(
    20,
  )
  const k = node.triangles.findIndex((corner) => corner === v) / 3
  const triangle = Math.floor(k)
  const corners = [0, 1, 2].map((i) => node.triangles[3 * triangle + i] ?? 0)
  const centroid: [number, number] = [
    corners.reduce((sum, c) => sum + (node.vertices[2 * c] ?? 0), 0) / 3,
    corners.reduce((sum, c) => sum + (node.vertices[2 * c + 1] ?? 0), 0) / 3,
  ]
  const cell = node.cellIds.indexOf(node.element[triangle] ?? -1n)
  expect(cell).toBeGreaterThanOrEqual(0)
  await page.mouse.move(...(await pagePoint(page, node.vertices, centroid)))
  await expect(probe).toHaveAttribute('data-value', String(node.protein[cell]))
  // the slider reaches every frame of the run
  await scrub(page, 2)
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'cells:protein@2')
  expect(loads(), 'at most one reload').toBeLessThanOrEqual(2)
  expect(errors, 'no console errors').toEqual([])
})

test('live_stop_and_restart', async ({ browser }) => {
  const { page, errors, workers, live } = await openLive(browser, 'workers=2')
  await page.locator('#minutes').fill('240')
  await page.locator('#run').click()
  await frameAt(page, 2)
  // following the newest frame
  const following = await timeSlider(page).evaluate((s) => {
    const input = s as HTMLInputElement
    return input.value === input.max
  })
  expect(following, 'the slider is on the newest frame').toBe(true)
  // scrubbed back, it stays there while the frames come
  await scrub(page, 1)
  const at = (await liveRun(page)).frame?.index ?? 0
  await frameAt(page, at + 2)
  await expect(timeSlider(page)).toHaveValue('1')
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@1')
  const max = Number(await timeSlider(page).getAttribute('max'))
  expect(max).toBeGreaterThanOrEqual(at + 1)
  expect(live.size, 'the simulation worker and 2 kernel workers run').toBe(3)
  // stopped, the simulation worker ends and its kernel workers with it
  await page.locator('#stop').click()
  await expect(page.locator('#status')).toHaveText(/^Stopped at t = [\d.]+\u00a0(s|min|h)\.$/)
  await expect(page.locator('#run')).toBeEnabled()
  await expect(page.locator('#stop')).toBeDisabled()
  await expect(page.locator('#minutes')).toBeEnabled()
  await expect.poll(() => live.size, { timeout: 10_000 }).toBe(0)
  // the frames computed stay
  const stopped = await liveRun(page)
  const frames = (stopped.frame?.index ?? 0) + 1
  await expect(timeSlider(page)).toHaveAttribute('max', String(frames - 1))
  await expect(page.locator('.status')).toHaveText(`${String(frames)} of 241 times computed`)
  // a new run covers its own times, with the variables chosen before it
  await page.getByRole('button', { name: 'Add variable' }).click()
  await page.locator('[role="menuitem"][data-layer="field:P"]').click()
  await expect(page.locator('.view-panel')).toHaveCount(2)
  // and the session's toggles: not looping, no edges
  await page.getByRole('button', { name: 'Loop' }).click()
  await page.getByRole('checkbox', { name: 'Edges' }).uncheck()
  await page.locator('#minutes').fill('1')
  await page.locator('#run').click()
  await page.waitForFunction(
    () =>
      (document.querySelector('voxstrata-viewer') as unknown as { liveRun: LiveRun }).liveRun.done,
    null,
    { timeout: 100_000 },
  )
  await expectTimeBar(page, 2, `60${NBSP}s`, ['field:S', 'field:P'])
  await expect(page.getByRole('button', { name: 'Loop' })).toHaveAttribute('aria-pressed', 'false')
  await expect(page.getByRole('checkbox', { name: 'Edges' })).not.toBeChecked()
  expect(new URL(page.url()).searchParams.get('vars')).toBe('S,P')
  // each run's perfusion its own flow worker, the first's ended with its view
  expect(count(workers)).toEqual({
    'worker.mjs': 2,
    'kernel-worker.mjs': 4,
    [FLOW_WORKER]: 2,
  })
  expect(errors).toEqual([])
})

test('live_pinned_points_grow_as_frames_arrive', async ({ browser }) => {
  const { page, errors } = await openLive(browser, 'workers=2')
  await page.locator('#minutes').fill('240')
  await page.locator('#run').click()
  await frameAt(page, 2)
  // two points pinned while the run goes on: a marker each, a line each
  const box = await page.locator('.mesh-view canvas').boundingBox()
  if (!box) throw new Error('no canvas')
  await page.mouse.click(box.x + box.width * 0.4, box.y + box.height * 0.45)
  await page.mouse.click(box.x + box.width * 0.6, box.y + box.height * 0.55)
  await expect(page.locator('.pin-marker')).toHaveCount(2)
  const lines = [1, 2].map((n) => page.locator(`.course .line[data-pin="${String(n)}"] .point`))
  for (const line of lines) await expect(line).not.toHaveCount(0)
  await expect.poll(() => new URL(page.url()).searchParams.get('pins')?.split(';').length).toBe(2)
  // both grow as the frames arrive
  const before = await lines[0]?.count()
  const at = (await liveRun(page)).frame?.index ?? 0
  await frameAt(page, at + 2)
  for (const line of lines) {
    await expect
      .poll(() => line.count(), { timeout: 20_000 })
      .toBeGreaterThanOrEqual((before ?? 0) + 2)
  }
  // stopped: each holds every frame computed, in order
  await page.locator('#stop').click()
  await expect(page.locator('#run')).toBeEnabled()
  const frames = ((await liveRun(page)).frame?.index ?? 0) + 1
  for (const line of lines) {
    await expect(line).toHaveCount(frames, { timeout: 20_000 })
    expect(await line.evaluateAll((all) => all.map((c) => c.getAttribute('data-t')))).toEqual(
      Array.from({ length: frames }, (_, k) => String(k)),
    )
    const values = await line.evaluateAll((all) =>
      all.map((c) => Number(c.getAttribute('data-value'))),
    )
    expect(values.every((v) => Number.isFinite(v))).toBe(true)
  }
  // a new run keeps the points with their numbers
  await page.getByRole('button', { name: 'Remove point 1' }).click()
  await page.locator('#minutes').fill('1')
  await page.locator('#run').click()
  await page.waitForFunction(
    () =>
      (document.querySelector('voxstrata-viewer') as unknown as { liveRun: LiveRun }).liveRun.done,
    null,
    { timeout: 100_000 },
  )
  await expect(page.locator('.course .line[data-pin="2"] .point')).toHaveCount(2)
  expect(
    await page
      .locator('.pin-marker')
      .evaluateAll((all) => all.map((m) => m.getAttribute('data-pin'))),
  ).toEqual(['2'])
  expect(errors).toEqual([])
})

test('live_page_without_isolation_runs_single_threaded', async ({ browser }) => {
  const { page, errors, loads, workers } = await openLive(browser, 'coi=0')
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(false)
  await expect(page.locator('#mode')).toHaveText('1 core: page not cross-origin isolated')
  await expect(page.locator('#cores')).toBeDisabled()
  const run = await runLive(page, 5)
  await expect(page.locator('#mode')).toHaveText('1 core: page not cross-origin isolated')
  expect(run.mode).toEqual({ cores: 1, workers: 0, reason: 'page not cross-origin isolated' })
  expect(run.stats).toBeNull()
  expect(count(workers)).toEqual({ 'worker.mjs': 1, [FLOW_WORKER]: 1 })
  await expectTimeBar(page, 6, `300${NBSP}s`)
  await expectSameAsNode(run, 'live page on one thread')
  expect(loads(), 'no reload').toBe(1)
  expect(errors, 'no console errors').toEqual([])
})

test('live_page_settles_without_service_worker', async ({ browser }) => {
  // a browser without service workers (or one which refuses the registration): the page settles
  // on one thread without a reload
  const { page, errors, loads } = await openLive(browser, 'workers=2', {
    serviceWorkers: 'block',
  })
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(false)
  await expect(page.locator('#mode')).toHaveText('1 core: page not cross-origin isolated')
  await expect(page.locator('#status')).toHaveText('Ready.')
  await page.waitForTimeout(500)
  expect(loads(), 'no reload').toBe(1)
  expect(errors, 'no console errors').toEqual([])
})

test('live_page_settles_when_the_service_worker_fails', async ({ browser }) => {
  // a service worker whose install fails: the page settles on one core at once, without a reload
  // or a wait, and its next load in the session does not try again
  const started = Date.now()
  const { page, errors, loads } = await openLive(browser, 'workers=2', {}, async (page) => {
    await page.context().route('**/coi.js', (route) =>
      route.fulfill({
        contentType: 'text/javascript',
        body:
          'self.addEventListener("install", ' +
          '(e) => e.waitUntil(Promise.reject(new Error("no"))));',
      }),
    )
  })
  expect(Date.now() - started).toBeLessThan(10_000)
  expect(loads(), 'no reload').toBe(1)
  await expect(page.locator('#mode')).toHaveText('1 core: page not cross-origin isolated')
  expect(await page.evaluate(() => sessionStorage.length), 'the guard is set').toBe(1)
  const again = Date.now()
  await page.reload()
  await expect(page.locator('#run')).toBeEnabled()
  expect(Date.now() - again).toBeLessThan(10_000)
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(false)
  await expect(page.locator('#mode')).toHaveText('1 core: page not cross-origin isolated')
  expect(loads(), "only the test's reload").toBe(2)
  expect(errors, 'no console errors').toEqual([])
})

test('live_falls_back_when_the_pool_does_not_start', async ({ browser }) => {
  // isolated, but the kernel workers cannot load: the run goes on one core and says why
  const { page, errors } = await openLive(browser, 'workers=2')
  let requests = 0
  await page.context().route('**/kernel-worker.mjs', (route) => {
    requests += 1
    return route.fulfill({ status: 404 })
  })
  const warnings: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'warning') warnings.push(message.text())
  })
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true)
  const run = await runLive(page, 2)
  await expect(page.locator('#mode')).toHaveText('1 core: the kernel workers did not start')
  expect(run.mode?.cores).toBe(1)
  expect(run.stats).toBeNull()
  expect(warnings).toHaveLength(1)
  expect(warnings[0]).toMatch(/^lobule demo: the kernel workers did not start: kernel worker/)
  await expectSameAsNode(run, 'live page after the pool failed')
  // the failure is remembered for 2 workers: the next run does not start them again
  const seen = requests
  expect(seen).toBeGreaterThanOrEqual(1)
  expect(seen).toBeLessThanOrEqual(2)
  await runLive(page, 1)
  await expect(page.locator('#mode')).toHaveText('1 core: the kernel workers did not start')
  expect(requests, 'no second start').toBe(seen)
  for (const error of errors) expect(error).toMatch(/kernel-worker\.mjs/)
})

test('live_falls_back_when_the_pool_cannot_attach', async ({ browser }) => {
  // the kernel workers start but refuse the simulation's kernel (as a worker which cannot receive
  // the Module would): the run is created again without the pool, on one core, and says why
  const { page, errors } = await openLive(browser, 'workers=2')
  let requests = 0
  await page.context().route('**/kernel-worker.mjs', (route) => {
    requests += 1
    return route.fulfill({
      contentType: 'text/javascript',
      body:
        'self.onmessage = ({ data }) => self.postMessage(data.type === "setup" ? ' +
        '{ type: "ready" } : { type: "error", message: "the attach is refused (test)" });',
    })
  })
  const warnings: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'warning') warnings.push(message.text())
  })
  const run = await runLive(page, 2)
  await expect(page.locator('#mode')).toHaveText('1 core: the kernel workers failed')
  expect(run.mode?.cores).toBe(1)
  expect(run.stats).toBeNull()
  expect(warnings).toHaveLength(1)
  expect(warnings[0]).toMatch(
    /^lobule demo: the kernel workers failed: .*the attach is refused \(test\)/,
  )
  await expectSameAsNode(run, 'live page after the attach failed')
  // remembered for 2 workers: the next run does not start them again
  expect(requests).toBe(2)
  await runLive(page, 1)
  await expect(page.locator('#mode')).toHaveText('1 core: the kernel workers failed')
  expect(requests, 'no second start').toBe(2)
  expect(errors, 'no console errors').toEqual([])
})

test('stop_while_loading_cancels_the_run', async ({ browser }) => {
  const { page, errors, workers } = await openLive(browser, 'workers=2')
  // voxstrata.wasm arrives only when the test lets it: the run is still loading. The service
  // worker fetches it, so the route is the context's.
  const [released, release] = deferred()
  const [wasmFetched, fetched] = deferred()
  await page.context().route('**/voxstrata.wasm', async (route) => {
    await released
    await route.continue()
    fetched()
  })
  await page.locator('#run').click()
  await expect(page.locator('#status')).toHaveText(/^Loading/)
  await expect(page.locator('#stop')).toBeEnabled()
  await page.locator('#stop').click()
  await expect(page.locator('#status')).toHaveText('Stopped while loading voxstrata.')
  await expect(page.locator('#run')).toBeEnabled()
  await expect(page.locator('#stop')).toBeDisabled()
  await expect(page.locator('#minutes')).toBeEnabled()
  await expect(page.locator('#cores')).toBeEnabled()
  // the load finishes: the stopped run starts no worker
  release()
  await wasmFetched
  await page.waitForTimeout(500)
  expect(workers).toEqual([])
  await expect(page.locator('#status')).toHaveText('Stopped while loading voxstrata.')
  await expect(page.locator('.result-note')).toHaveText(
    'Stopped before the first output time: press Run for a new run.',
  )
  // a new run starts and draws, on the simulation worker and its 2 kernel workers
  const run = await runLive(page, 1)
  expect(run.frame?.time).toBe(60)
  await expectTimeBar(page, 2, `60${NBSP}s`)
  expect(count(workers)).toEqual({
    'worker.mjs': 1,
    'kernel-worker.mjs': 2,
    [FLOW_WORKER]: 1,
  })
  expect(errors).toEqual([])
})

/** The boxes of `selectors` on the page (`null` for one not shown). */
function boxesOf(page: Page, selectors: string[]) {
  return Promise.all(selectors.map((s) => page.locator(s).boundingBox()))
}

/** Whether the page has no horizontal scroll. */
function noScroll(page: Page): Promise<boolean> {
  return page.evaluate(
    () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
  )
}

/** Waits for the end of the page's run. */
async function runDone(page: Page): Promise<void> {
  await page.waitForFunction(
    () =>
      (document.querySelector('voxstrata-viewer') as unknown as { liveRun: LiveRun }).liveRun.done,
    null,
    { timeout: 100_000 },
  )
}

/**
 * Holds voxstrata.wasm until the returned function lets it go: the run started meanwhile stays
 * loading, before its first output time. The service worker fetches it, so the route is the
 * context's.
 */
async function holdWasm(page: Page): Promise<() => void> {
  const [released, release] = deferred()
  await page.context().route('**/voxstrata.wasm', async (route) => {
    await released
    await route.continue()
  })
  return release
}

test('live_page_holds_at_390_px', async ({ browser }) => {
  // a phone: no horizontal scroll, and nothing of the panel moves while the frames come in
  const { page, errors } = await openLive(browser, 'workers=2', {
    viewport: { width: 390, height: 844 },
    colorScheme: 'dark',
  })
  expect(await noScroll(page)).toBe(true)
  // the panel, its totals among it, is all there before the run: from Run on nothing moves
  const panel = ['#run', '#stop', '#mode', '.timing', '#status', '#minutes', '.totals']
  const parts = [...panel, '.live-panel']
  await page.locator('#minutes').fill('20')
  const before = await boxesOf(page, parts)
  expect(before.every((box) => box !== null)).toBe(true)
  await expect(page.locator('#totals dd')).toHaveText(Array<string>(6).fill('-'))
  const release = await holdWasm(page)
  await page.locator('#run').click()
  // loading, before the first output time
  await expect(page.locator('#status')).toHaveText(/^Loading/)
  expect(await boxesOf(page, parts)).toEqual(before)
  release()
  await frameAt(page, 2)
  await expect(page.locator('#totals dd').first()).not.toHaveText('-')
  expect(await boxesOf(page, parts)).toEqual(before)
  expect(await noScroll(page)).toBe(true)
  await frameAt(page, 8)
  expect(await boxesOf(page, parts)).toEqual(before)
  await runDone(page)
  expect(await boxesOf(page, parts)).toEqual(before)
  expect(await noScroll(page)).toBe(true)
  expect(errors, 'no console errors').toEqual([])
})

test('live_page_holds_at_1280_px', async ({ browser }) => {
  // nothing moves while the frames come in: the header's count (from 1 to 2 digits), the time
  // bar with the slots of its texts (a time is as wide as its digits, 2 min or 14 min, in a slot
  // as wide as the widest, against the separator: the time shown at its slot's right edge, the
  // end at its left), the legend and the panel
  const { page, errors } = await openLive(browser, 'workers=2')
  const parts = [
    '.head .status',
    '.time-bar',
    '.time-bar .slider',
    '.time-bar .play',
    '.time-slot:has(.time-now)',
    '.time-slot:has(.time-end)',
    '.time-bar .speed',
    '.legend',
    '#run',
    '.timing',
    '#status',
    '.totals',
  ]
  // the panel's parts are there before the run, the totals' terms among them
  const panel = ['#run', '.timing', '#status', '.totals']
  await page.locator('#minutes').fill('20')
  const before = await boxesOf(page, panel)
  expect(before.every((box) => box !== null)).toBe(true)
  const release = await holdWasm(page)
  await page.locator('#run').click()
  await expect(page.locator('#status')).toHaveText(/^Loading/)
  expect(await boxesOf(page, panel)).toEqual(before)
  release()
  await frameAt(page, 3)
  await expect(page.locator('.head .status')).toHaveText(/^\d of 21 times computed$/)
  const early = await boxesOf(page, parts)
  expect(early.every((box) => box !== null)).toBe(true)
  expect(early.slice(-panel.length)).toEqual(before)
  await frameAt(page, 15)
  await expect(page.locator('.head .status')).toHaveText(/^\d\d of 21 times computed$/)
  expect(await boxesOf(page, parts)).toEqual(early)
  await runDone(page)
  // at the end the count says no more than the times: shorter, at the same right edge
  await expect(page.locator('.head .status')).toHaveText('21 times')
  const done = await boxesOf(page, parts)
  expect(done.slice(1)).toEqual(early.slice(1))
  const right = (box: { x: number; width: number } | null | undefined) =>
    box ? box.x + box.width : NaN
  expect(right(done[0])).toBeCloseTo(right(early[0]), 3)
  // the times against the separator: the time shown ends where its slot does, the end starts
  // where its slot does
  const [now, slot, end, endSlot] = await boxesOf(page, [
    '.time-now',
    '.time-slot:has(.time-now)',
    '.time-end',
    '.time-slot:has(.time-end)',
  ])
  expect(right(now)).toBeCloseTo(right(slot), 3)
  expect(end?.x).toBeCloseTo(endSlot?.x ?? NaN, 3)
  expect(errors, 'no console errors').toEqual([])
})

test('live_error_then_run_again', async ({ browser }) => {
  // an error of voxstrata (veins which would touch) ends the run with its message; the next run
  // goes on the same simulation worker, without the message
  const { page, errors, workers } = await openLive(browser, 'workers=2')
  await page.locator('#centreRadiusUm').fill('280')
  await page.locator('#minutes').fill('1')
  await page.locator('#run').click()
  await expect(page.locator('#error')).toHaveText(
    /^Cannot load the scene: .*the veins would touch\.$/,
  )
  await expect(page.locator('#status')).toHaveText('The run failed.')
  await expect(page.locator('#run')).toBeEnabled()
  await expect(page.locator('#stop')).toBeDisabled()
  await expect(page.locator('#centreRadiusUm')).toBeEnabled()
  await expect(page.locator('.result-note')).toHaveText(
    'Nothing to draw: the run failed, see the message in the panel.',
  )
  await page.locator('#centreRadiusUm').fill('30')
  const run = await runLive(page, 1)
  await expect(page.locator('#error')).toHaveCount(0)
  await expectTimeBar(page, 2, `60${NBSP}s`)
  await expectSameAsNode(run, 'live page after an error')
  // the worker stayed; it made its pool anew after the error
  expect(count(workers)).toEqual({
    'worker.mjs': 1,
    'kernel-worker.mjs': 4,
    [FLOW_WORKER]: 1,
  })
  expect(errors, 'no console errors').toEqual([])
})

test('live_slab_first_frame', async ({ browser }) => {
  // the 3D slab of `?scene=slab3d`: meshed, its flow solved and set up in the browser build, its
  // first frame drawn on its slice. The time from Run to that frame is recorded; on SwiftShader
  // (here and in CI) it is not gated, e2e/live-slab.perf.ts gates it on the machine's GPU.
  const { page, errors } = await openLive(browser, 'workers=2&scene=slab3d')
  // the slab chosen: the lobule's inputs show its fixed parameters, disabled
  await expect(page.locator('#scene-slab3d')).toBeChecked()
  await expect(page.locator('#study-hint')).toContainText(
    `of one lobule 75 µm high: ${grouped(SLABS.slab3d.tetrahedra)} tetrahedra, about 1.8 GiB ` +
      'of memory. The cell',
  )
  for (const [id, value] of [
    ['lobuleRadiusUm', '300'],
    ['rings', '0'],
    ['jitter', '0.1'],
    ['centreRadiusUm', '30'],
    ['cornerRadiusUm', '25'],
    ['wallSizeUm', '20'],
    ['interiorSizeUm', '50'],
  ] as const) {
    await expect(page.locator(`#${id}`)).toHaveValue(value)
    await expect(page.locator(`#${id}`)).toBeDisabled()
  }
  // 30 min: the run goes on while the page is looked at, and Stop ends it
  const ms = await slabFirstFrame(page, 30)
  const note = `first frame of the slab ${(ms / 1000).toFixed(1)} s (SwiftShader, not gated)`
  console.log(note)
  test.info().annotations.push({ type: 'live_slab_first_frame', description: note })
  const tetrahedra = grouped(SLABS.slab3d.tetrahedra)
  await expect(page.locator('#status')).toHaveText(
    new RegExp(
      `^Meshed in [\\d.]+ s: ${tetrahedra} tetrahedra, min dihedral angle [\\d.]+°\\. Running…$`,
    ),
  )
  const run = await liveRun(page)
  expect(run.inputs?.scene).toMatchObject({ dimension: 3, mesh: { axial: { height_um: 75 } } })
  expect(run.frame?.index).toBeGreaterThanOrEqual(0)
  // in the 3D view, cut at its slice: the slice bar, the plane at mid-height of the 75 um slab
  await expect(page.getByRole('group', { name: 'Slice' })).toBeVisible()
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn-slice', '3d:z:37.5:below')
  await expect(page.locator('.result-empty')).toHaveCount(0)
  expect(new URL(page.url()).searchParams.get('scene')).toBe('slab3d')
  // the slab's steady perfusion, posted with its mesh: the pressure a variable in 3D too
  const variable = page.getByLabel('Variable of panel 1')
  await expect(variable.locator('option[value="flow:pressure"]')).toHaveCount(1)
  // its pressure lines and flow arrows on the cut while it runs, with their legend
  const view = page.locator('.mesh-view3d')
  await expect(view).toHaveAttribute('data-plines', 'on')
  await expect(view).toHaveAttribute('data-arrows', /^[1-9]\d*$/, { timeout: 20_000 })
  const legend = page.locator('.flow-legend')
  await expect(legend).toContainText('Pressure lines every')
  await expect(legend).toContainText('on the cut')
  // stopped, unless it ended meanwhile (no race on a disabled Stop)
  await stopIfRunning(page)
  await expect(page.locator('#status')).toHaveText(/^(Stopped at t = |Done: )/)
  // the larger slab (e2e/live-slab.perf.ts runs it): its height, its mesh and its memory told,
  // its inputs fixed, in the address; the radio is the label's (hidden): a click on the label,
  // as a user's
  await page.getByText('3D 150 µm', { exact: true }).click()
  await expect(page.locator('#scene-slab3d150')).toBeChecked()
  await expect(page.locator('#study-hint')).toContainText(
    `of one lobule 150 µm high: ${grouped(SLABS.slab3d150.tetrahedra)} tetrahedra, about ` +
      '3.6 GiB of memory, more than some browsers give a page. The cell',
  )
  await expect(page.locator('#lobuleRadiusUm')).toHaveValue('300')
  await expect(page.locator('#lobuleRadiusUm')).toBeDisabled()
  expect(new URL(page.url()).searchParams.get('scene')).toBe('slab3d150')
  // back to the 2D lobule: its inputs as they were, and the address without the scene
  await page.getByRole('radiogroup', { name: 'Scene' }).getByText('2D', { exact: true }).click()
  await expect(page.locator('#scene-lobule2d')).toBeChecked()
  await expect(page.locator('#lobuleRadiusUm')).toBeEnabled()
  await expect(page.locator('#wallSizeUm')).toHaveValue('8')
  expect(new URL(page.url()).searchParams.get('scene')).toBeNull()
  expect(errors).toEqual([])
})

test('3D follows a growing run', async ({ browser }) => {
  // the slab in the 3D view, as the live page opens it: turned by the user while it runs, each
  // new frame drawn in the view the user left, the 2D slice one click away
  const { page, errors } = await openLive(browser, 'workers=2&scene=slab3d')
  await slabFirstFrame(page, 30)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn-slice', '3d:z:37.5:below')
  const views = page.getByRole('radiogroup', { name: 'View' })
  await expect(views.getByRole('radio', { name: '3D view', exact: true })).toHaveAttribute(
    'aria-checked',
    'true',
  )
  const canvas = page.locator('.mesh-view3d canvas').first()
  const rect = await canvas.boundingBox()
  const [x, y] = [(rect?.x ?? 0) + 80, (rect?.y ?? 0) + 80]
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 120, y + 30, { steps: 6 })
  await page.mouse.up()
  // the turn shown, and in the address once its reports (a few a second) caught up
  const panels = page.locator('.view-panels')
  const shown = await panels.getAttribute('data-cam')
  await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-cam', shown ?? '')
  const cam = () => new URL(page.url()).searchParams.get('cam')
  await expect.poll(cam).toBe(shown)
  /** The index of the frame drawn: the panel's `field:S@<index>`. */
  const drawnIndex = async () =>
    Number(/@(\d+)/.exec((await viewer.getAttribute('data-drawn')) ?? '')?.[1])
  // the picture of the turned camera (its data-cam is written once a frame of it is drawn), at
  // rest and of one output time: taken again if a newer frame came while it was taken
  let index = NaN
  let before: PNG | undefined
  while (before === undefined || (await drawnIndex()) !== index) {
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    index = await drawnIndex()
    before = PNG.sync.read(await canvas.screenshot())
  }
  // a newer frame: drawn in the same view, its picture another
  await expect.poll(drawnIndex, { timeout: 120_000 }).toBeGreaterThan(index)
  await expect(viewer).toHaveAttribute('data-busy', 'false')
  expect(await panels.getAttribute('data-cam')).toBe(shown)
  await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-cam', shown ?? '')
  expect(cam()).toBe(shown)
  const after = PNG.sync.read(await canvas.screenshot())
  expect(after.data.equals(before.data)).toBe(false)
  // the 2D slice one click away, the same frames on it
  await views.getByRole('radio', { name: '2D slice', exact: true }).click()
  await expect(viewer).toHaveAttribute('data-drawn-slice', 'z:37.5')
  expect(new URL(page.url()).searchParams.get('view')).toBe('2d')
  await stopIfRunning(page)
  expect(errors).toEqual([])
})

test('a field uniform at the times computed so far says so in the iso mode', async ({
  browser,
}) => {
  // P of the slab in the iso mode, stopped once its first frame is drawn (P none yet, uniform):
  // the run's other times not computed, its note says so instead of all times
  const { page, errors } = await openLive(browser, 'workers=2&scene=slab3d&mode=iso&vars=P')
  await expect(page.locator('#scene-slab3d')).toBeChecked()
  await page.locator('#minutes').fill('30')
  await page.evaluate(async () => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    const run = root?.querySelector<HTMLButtonElement>('#run')
    if (!root || !run) throw new Error('no live panel')
    // stopped in the task which sees the first frame drawn: no other frame comes
    await new Promise<void>((done) => {
      const observer = new MutationObserver(() => {
        const at = root.querySelector('.viewer')?.getAttribute('data-drawn') ?? ''
        if (!/@0(\s|$)/.test(at)) return
        observer.disconnect()
        root.querySelector<HTMLButtonElement>('#stop')?.click()
        done()
      })
      observer.observe(root, { attributes: true, subtree: true, attributeFilter: ['data-drawn'] })
      run.click()
    })
  })
  await expect(page.locator('#status')).toHaveText(/^Stopped at t = /)
  await expect(page.locator('.status')).toHaveText('1 of 31 times computed')
  await expect(page.locator('.stage-notices')).toHaveText(
    new RegExp(
      '^P is uniform at the one time computed so far \\([^)]+\\): ' +
        'it has no default iso levels yet\\.$',
    ),
  )
  await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-iso', '')
  expect(errors).toEqual([])
})
