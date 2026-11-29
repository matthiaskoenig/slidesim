// The live page, the lobule demo (docs/demo/lobule), in Chromium: the bundle of
// scripts/wasm/bundle.sh (global-setup.ts) served statically without the headers of cross-origin
// isolation, as GitHub Pages serves it (the page's service worker coi.js adds them). It runs on
// the kernel pool and on one thread, its results against the same run in Node, the time bar
// covering the frames computed so far; the isolation and the pool fall back as they should. At
// most 3 kernel workers, by `?workers=N`, for the CPU rules (docs/development.md).
import { readFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import {
  expect,
  test,
  type Browser,
  type BrowserContextOptions,
  type Locator,
  type Page,
  type Worker,
} from '@playwright/test'
import { serve, type Served } from '../scripts/serve'
import { LIVE_BUNDLE_ENV } from './global-setup'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const bundle = process.env[LIVE_BUNDLE_ENV]

test.skip(!bundle, 'no browser build of slidesim: scripts/wasm/build.sh')
test.describe.configure({ timeout: 240_000 })

let served: Served | undefined

test.beforeAll(async () => {
  if (bundle) served = await serve(bundle)
})

test.afterAll(async () => {
  await served?.close()
})

/** What the page tells of its run (the `liveRun` of `<slidesim-viewer live>`). */
interface LiveRun {
  inputs: { scene: unknown; study: unknown } | null
  /** The newest frame: its index and time, the L2 norm of S of slidesim's summary, and the sum
   * of the squares of the nodal values of S (the page's arithmetic). */
  frame: { index: number; time: number; l2: number; squares: number } | null
  done: boolean
  mode: { cores: number; workers: number; reason: string | null; detail?: string } | null
  stats: { calls: number; pooled: number; local: number } | null
}

/** The page's run. */
function liveRun(page: Page): Promise<LiveRun> {
  return page.evaluate(() => {
    const viewer = document.querySelector('slidesim-viewer') as unknown as { liveRun: LiveRun }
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
 * A new page of the live page at `index.html?<query>` in a context of its own (`options`), once
 * its Run button is enabled (the isolation settled, after the reload of the service worker's
 * first visit). `prepare(page)` runs before the page loads. The context closes when the test
 * ends, also when it fails, so that no kernel worker outlives it.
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
  let loads = 0
  page.on('framenavigated', (frame) => {
    if (frame === page.mainFrame()) loads += 1
  })
  const workers: string[] = []
  const live = new Set<Worker>()
  page.on('worker', (worker) => {
    workers.push(new URL(worker.url()).pathname)
    live.add(worker)
    worker.on('close', () => live.delete(worker))
  })
  await page.goto(`${served?.url ?? ''}index.html?${query}`)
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
      const viewer = document.querySelector('slidesim-viewer') as HTMLElement & { liveRun: LiveRun }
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
  return liveRun(page)
}

function timeSlider(page: Page): Locator {
  return page.getByRole('slider', { name: 'Time' })
}

/** The time bar covers the `n` output times of a run, `last` the text of the last one. */
async function expectTimeBar(page: Page, n: number, last: string): Promise<void> {
  await expect(timeSlider(page)).toHaveAttribute('max', String(n - 1))
  await expect(timeSlider(page)).toHaveValue(String(n - 1))
  await expect(page.locator('.time-end')).toHaveText(last)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn', `field:S@${String(n - 1)}`)
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

interface Slidesim {
  createSimulation(options: object): Promise<{
    step(): number | null
    readonly time: number
    field(id: string): Float64Array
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
    slidesim: await file('SLIDESIM_WASM'),
    compiler: await file('SBMLSIM_COMPILER'),
    mathlib: await file('SBMLSIM_MATHLIB'),
    sbml: await readFile(join(REPO, 'testdata/models/spt_liver_cell.xml'), 'utf8'),
  }
}

/** The run of `inputs` (the scene and the study of a page) in Node, on one thread. */
const nodeRuns = new Map<string, Promise<{ time: number; l2: number; squares: number }>>()
function nodeRun(inputs: object): Promise<{ time: number; l2: number; squares: number }> {
  const key = JSON.stringify(inputs)
  let run = nodeRuns.get(key)
  if (!run) {
    run = (async () => {
      const url = pathToFileURL(join(REPO, 'wasm/js/slidesim.mjs')).href
      const slidesim = (await import(url)) as Slidesim
      const sim = await slidesim.createSimulation({ ...(await modules()), ...inputs })
      while (sim.step() !== null);
      const l2 = sim.summary().fields.S?.l2_norm.at(-1) ?? NaN
      let squares = 0
      for (const v of sim.field('S')) squares += v * v
      const time = sim.time
      sim.free()
      return { time, l2, squares }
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
function count(paths: string[]): Record<string, number> {
  const counts: Record<string, number> = {}
  for (const path of paths) {
    const name = path.slice(path.lastIndexOf('/') + 1)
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
      const viewer = document.querySelector('slidesim-viewer') as unknown as { liveRun: LiveRun }
      return (viewer.liveRun.frame?.index ?? -1) >= k
    },
    index,
    { timeout: 100_000, polling: 100 },
  )
}

const NBSP = '\u00a0'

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
  expect(count(workers)).toEqual({ 'worker.mjs': 1, 'kernel-worker.mjs': 2 })
  // the 6 output times of 5 min, the newest drawn
  await expectTimeBar(page, 6, `5.00${NBSP}min`)
  await expect(page.locator('.status')).toHaveText('6 times')
  // the slider reaches every frame of the run
  await scrub(page, 2)
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@2')
  await page.getByRole('combobox', { name: 'Layer' }).selectOption('cells:protein')
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'cells:protein@2')
  await expectSameAsNode(run, 'live page on 2 kernel workers')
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
  // a new run covers its own times
  await page.locator('#minutes').fill('1')
  await page.locator('#run').click()
  await page.waitForFunction(
    () =>
      (document.querySelector('slidesim-viewer') as unknown as { liveRun: LiveRun }).liveRun.done,
    null,
    { timeout: 100_000 },
  )
  await expectTimeBar(page, 2, `60.0${NBSP}s`)
  expect(count(workers)).toEqual({ 'worker.mjs': 2, 'kernel-worker.mjs': 4 })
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
  expect(count(workers)).toEqual({ 'worker.mjs': 1 })
  await expectTimeBar(page, 6, `5.00${NBSP}min`)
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
        body: 'self.addEventListener("install", (e) => e.waitUntil(Promise.reject(new Error("no"))));',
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
  // slidesim.wasm arrives only when the test lets it: the run is still loading. The service
  // worker fetches it, so the route is the context's.
  const [released, release] = deferred()
  const [wasmFetched, fetched] = deferred()
  await page.context().route('**/slidesim.wasm', async (route) => {
    await released
    await route.continue()
    fetched()
  })
  await page.locator('#run').click()
  await expect(page.locator('#status')).toHaveText(/^Loading/)
  await expect(page.locator('#stop')).toBeEnabled()
  await page.locator('#stop').click()
  await expect(page.locator('#status')).toHaveText('Stopped while loading slidesim.')
  await expect(page.locator('#run')).toBeEnabled()
  await expect(page.locator('#stop')).toBeDisabled()
  await expect(page.locator('#minutes')).toBeEnabled()
  await expect(page.locator('#cores')).toBeEnabled()
  // the load finishes: the stopped run starts no worker
  release()
  await wasmFetched
  await page.waitForTimeout(500)
  expect(workers).toEqual([])
  await expect(page.locator('#status')).toHaveText('Stopped while loading slidesim.')
  await expect(page.locator('.result-note')).toHaveText(
    'Stopped before the first output time: press Run for a new run.',
  )
  // a new run starts and draws, on the simulation worker and its 2 kernel workers
  const run = await runLive(page, 1)
  expect(run.frame?.time).toBe(60)
  await expectTimeBar(page, 2, `60.0${NBSP}s`)
  expect(count(workers)).toEqual({ 'worker.mjs': 1, 'kernel-worker.mjs': 2 })
  expect(errors).toEqual([])
})

test('live_page_holds_at_390_px', async ({ browser }) => {
  // a phone: no horizontal scroll, and nothing of the panel moves while the frames come in
  const { page, errors } = await openLive(browser, 'workers=2', {
    viewport: { width: 390, height: 844 },
    colorScheme: 'dark',
  })
  const noScroll = () =>
    page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    )
  expect(await noScroll()).toBe(true)
  const boxes = () =>
    Promise.all(
      ['#run', '#stop', '#mode', '.timing', '#status', '#minutes', '.live-panel'].map((s) =>
        page.locator(s).boundingBox(),
      ),
    )
  await page.locator('#minutes').fill('20')
  const before = await boxes()
  await page.locator('#run').click()
  await frameAt(page, 2)
  const streaming = await boxes()
  expect(await noScroll()).toBe(true)
  await frameAt(page, 8)
  expect(await boxes()).toEqual(streaming)
  expect(streaming).toEqual(before)
  await page.waitForFunction(
    () =>
      (document.querySelector('slidesim-viewer') as unknown as { liveRun: LiveRun }).liveRun.done,
    null,
    { timeout: 100_000 },
  )
  expect(await boxes()).toEqual(before)
  expect(await noScroll()).toBe(true)
  expect(errors, 'no console errors').toEqual([])
})
