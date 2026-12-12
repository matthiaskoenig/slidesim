// The voxel engine's timing gates (docs/superpowers/specs/2026-12-09-voxel-viewer-design.md,
// "Budgets and gates") in the one viewer's shell (index.html, ResultViewer.vue), on this machine's
// GPU, on the stores of a hepatobiliary run read from a local server: `VOXSTRATA_VOXEL_STORE` (the
// run of set 10 at 200 um) and `VOXSTRATA_VOXEL_STORE_100` (at 100 um), by default the reference
// runs in /datam2/workspaces/slidesim-reference (docs/viewer.md, "The reference runs"). Skipped
// where a store is not there. On SwiftShader the numbers are printed, not gated.
//
// Four panels (the agent in blood, cells, bile and the MRI) in two scenes, as every panel follows
// the slice bar: the 2D scene, four z slices at mid-height (`view=2d&slice=z:<mid>`), and the 3D
// scene, four volumes (`view=3d&mode=volume`); each bound holds in each scene it is measured in.
// The iso-surfaces in their own scene of two panels (`view=3d&mode=iso&vars=ged,cells.ged`). In
// the 2D scene the pointer rests on a panel, so the probe reads with each new time and slice, and
// playback at the fastest speed runs once more with it resting there (the probe of four panels
// reads at every step); the
// 3D scene turns once more with the pointer moving over a panel every frame, so that the probe
// picks under it (`turning_with_the_pointer_moving_keeps_16_ms`). The gates read the engine
// through the shell's test hook `window.voxelEngine` and move the view through the viewer
// element's attributes, as a page embedding it does.
import { existsSync } from 'node:fs'
import { dirname } from 'node:path'
import { expect, test, type Page, type Request } from '@playwright/test'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'

const REFERENCE = '/datam2/workspaces/slidesim-reference'
const STORE_200 = process.env.VOXSTRATA_VOXEL_STORE ?? `${REFERENCE}/bile-200um/result.zarr`
const STORE_100 = process.env.VOXSTRATA_VOXEL_STORE_100 ?? `${REFERENCE}/bile-100um/result.zarr`
/**
 * A step's frame with the 118 000 tubes of set 10 000 (576 000 pieces), their colours new: about
 * 10 ms of the CPU (the pieces' colours, written to the GPU alone) and the tubes and the volume
 * drawn again, 40 to 50 ms on the integrated GPU; before, 80 to 130 ms and once 328 ms (every
 * piece's colour sampled one by one and every tube made again).
 */
const TUBES_STEP_MS = 80
/** A frame of panels at rest: within the display's 16.7 ms and a little. */
const IDLE_FRAME_MS = 20
/** Set 10 000 at 200 um: 118 000 of its vessels' pieces drawn as tubes. */
const STORE_10000 =
  process.env.VOXSTRATA_VOXEL_STORE_10000 ?? `${REFERENCE}/bile-set10000-200um/result.zarr`

/**
 * The first picture: from the store's opening (the page's `voxstrata:open` mark) to the first frame
 * with a brick drawn done on the GPU (`voxel:first-picture`).
 */
const FIRST_PICTURE_MS = 1000
const TURN_MS = 16
/**
 * The turning's warm-up, its first frames until no brick is loading (the coarser levels a moving
 * view draws arrive meanwhile): the 90th percentile of their times, a looser bound (on this
 * machine's integrated GPU about 30 to 34 ms over about 40 frames, the machine loaded).
 */
const TURN_WARMUP_P90_MS = 60
/** The most frames of the warm-up. */
const TURN_WARMUP_FRAMES = 600
const NEW_TIME_COARSE_MS = 100
const NEW_TIME_FULL_MS = 1000
/** The time index the scenes open at. */
const OPEN_TIME = 60
/** The times stepped to, three for the best of (not the next time: the viewer prefetches it). */
const NEW_TIMES = [120, 60, 150]
const SLICE_COARSE_MS = 50
const SLICE_FULL_MS = 500
const ISO_CHANGE_MS = 200
const ATLAS_MIB = 256
/** Playback's gate: 20 steps at 2 output times per second, each within 10 % of its interval. */
const PLAY_SPEED = 2
const PLAY_STEPS = 20
const PLAY_TOLERANCE = 0.1
/** The most steps of playback's warm-up (until the times ahead have arrived). */
const PLAY_WARMUP_STEPS = 40
/**
 * The fastest speed: the viewer keeps it (at coarser levels) with no note, or slows and its note
 * says so. The slowing itself is the e2e test
 * `a_store_too_slow_for_the_speed_slows_playback_and_says_so`.
 */
const PLAY_FAST = 10
/**
 * The frames while playing at the fastest speed: a frame later than half a frame of 60 Hz (25 ms)
 * is late; at most one a step (a step's frame presents four panels, which on the integrated GPU
 * comes about 23 ms after the frame before whatever they draw, four slices too; the frames between
 * steps are never late), and none late by a whole frame (50 ms).
 */
const PLAY_LATE_MS = 25
const PLAY_FRAME_MOST_MS = 50
/**
 * A step's frame (the frame the step is seen in and the one after it, the later of the two): the
 * median of them within 30 ms (about 23 ms measured); and the late frames between steps, at most
 * 1 a 2 s of them (none measured): a step that grows slower, or late frames drifting in between,
 * show here before the bound of 50 ms. Those that came (3 in a run, 1 run in 12, the machine
 * loaded) were the page's garbage collector, a major collection every few frames (27 in 6 s, up to
 * 15 ms each) that the bricks' buffers of 1 MiB set off, before the page gave them back to the
 * decoding workers (decode.worker.ts): now none in the same load.
 */
const PLAY_STEP_FRAME_MEDIAN_MS = 30
const PLAY_LATE_BETWEEN_PER_S = 0.5
/** The steps at the fast speed watched, 3 s of them. */
const PLAY_FAST_STEPS = 30

/** The four panels of the gates: the agent in blood, cells and bile, and the MRI. */
const FOUR = 'ged,cells.ged,ged_bile,mri'

/** A gates' scene: its name and the query of the shell's page. */
interface Scene {
  name: '2D' | '3D' | 'iso'
  query: string
}

/** What a store's root tells the gates: its grid and its output times. */
interface Grid {
  dims: [number, number, number]
  voxelUm: number
  times: number[]
}

/** The grid and times of the store at `url` (its root's `zarr.json`). */
async function gridOf(url: string): Promise<Grid> {
  const meta = JSON.parse(await (await fetch(`${url}/zarr.json`)).text()) as {
    attributes: {
      voxstrata: { grid: { dims: [number, number, number]; voxel_um: number }; times: number[] }
    }
  }
  const { grid, times } = meta.attributes.voxstrata
  return { dims: grid.dims, voxelUm: grid.voxel_um, times }
}

/** The z position, um, at fraction `f` of the grid's height: as the slice bar takes it. */
function zAt(grid: Grid, f: number): string {
  return String(Math.round(grid.dims[2] * grid.voxelUm * f * 10) / 10)
}

/** The scenes of four panels at time index `time`: four z slices at mid-height; four volumes. */
function scenes(grid: Grid, time = OPEN_TIME): Scene[] {
  const at = `vars=${FOUR}&time=${String(grid.times[time])}&slice=z:${zAt(grid, 0.5)}`
  return [
    { name: '2D', query: `${at}&view=2d` },
    { name: '3D', query: `${at}&view=3d&mode=volume` },
  ]
}

/** Opens the shell on the store at `url` in `scene`, until its engine is made. */
async function open(page: Page, base: string, url: string, scene: Scene): Promise<void> {
  await page.goto(
    `${base}/?result=${encodeURIComponent(url)}&budget=${String(ATLAS_MIB)}&${scene.query}`,
  )
  await until(page, 'ready', 60_000)
}

/** The first picture, ms from the store's opening (the page's marks). */
async function firstPicture(page: Page): Promise<number> {
  await page.waitForFunction(
    () => performance.getEntriesByName('voxel:first-picture').length > 0,
    null,
    { timeout: 60_000 },
  )
  return page.evaluate(() => {
    const open = performance.getEntriesByName('voxstrata:open').at(-1)?.startTime ?? NaN
    const first = performance.getEntriesByName('voxel:first-picture').at(-1)?.startTime ?? NaN
    return first - open
  })
}

/**
 * Waits for the Totals plot of a finished store: its reads (a request per series) start at the
 * first picture, and would be counted in the times measured after it. A store without totals logs
 * so.
 */
async function totalsShown(page: Page): Promise<void> {
  const start = Date.now()
  const plot = page.getByRole('heading', { name: 'Totals over time' })
  const shown = await plot.waitFor({ timeout: 60_000 }).then(
    () => true,
    () => false,
  )
  console.log(
    shown
      ? `totals shown ${String(Date.now() - start)} ms after the store loaded`
      : 'no totals plot: the times measured may overlap the read of the totals',
  )
}

function median(values: number[]): number {
  return percentile(values, 0.5)
}

/** The value of `values` at fraction `q` of them, sorted (the lower of two). */
function percentile(values: number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor((sorted.length - 1) * q)] ?? NaN
}

/**
 * Turns the camera by 2 degrees a frame, for `frames` frames, or (`until loaded`) until no brick
 * is loading (at most `TURN_WARMUP_FRAMES`); with `pointer`, the mouse moves over the first
 * panel's canvas every frame too (a pointer move before each turn, across its middle), so that
 * the probe picks what lies under it. The times of the frames drawn meanwhile, from their start
 * to the GPU done.
 */
async function turnFrames(
  page: Page,
  frames: number | 'until loaded',
  pointer = false,
): Promise<number[]> {
  const before = await page.evaluate(() => window.voxelEngine?.stats()?.frameMs.length ?? 0)
  await page.evaluate(
    async ({ frames, most, pointer }) => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot ?? document
      const canvas = root.querySelector('.voxel-view canvas')
      const r = canvas?.getBoundingClientRect()
      if (pointer && (!canvas || !r)) throw new Error('no canvas')
      for (let k = 0; k < (frames === 'until loaded' ? most : frames); k++) {
        if (canvas && r && pointer) {
          const f = (k % 60) / 60
          canvas.dispatchEvent(
            new PointerEvent('pointermove', {
              pointerType: 'mouse',
              pointerId: 1,
              isPrimary: true,
              bubbles: true,
              clientX: r.left + r.width * (0.3 + 0.4 * f),
              clientY: r.top + r.height * (0.4 + 0.2 * f),
            }),
          )
        }
        window.voxelEngine?.turn(2)
        await new Promise((done) => requestAnimationFrame(done))
        if (frames === 'until loaded' && k > 0 && window.voxelEngine?.stats()?.loading === 0) break
      }
    },
    { frames, most: TURN_WARMUP_FRAMES, pointer },
  )
  // the last frames' GPU work done
  await page.evaluate(() => new Promise((done) => setTimeout(done, 100)))
  return page.evaluate((n) => (window.voxelEngine?.stats()?.frameMs ?? []).slice(n), before)
}

/** The steps of playback in the page, as its clock took them: the time and when (ms). */
interface Step {
  time: number
  at: number
  /** When it was due on the beat, and the frame before it, ms. */
  due: number
  after: number
}

/** Playback's early margin: a step is taken from 8 ms before its beat (voxel/ui/playback.ts). */
const EARLY_MS = 8
/** The steps the clock tells its rate from (voxel/ui/playback.ts `STEPS_KEPT`). */
const STEPS_TOLD = 4
/**
 * Whether `step` waited for its time, as playback's clock counts it (voxel/ui/playback.ts): a
 * frame before it was already at its beat, and it came later than a tenth of `interval` (ms).
 */
const waitedForItsTime = (step: Step, interval: number): boolean =>
  step.after >= step.due - EARLY_MS && step.at - step.due > 0.1 * interval

/**
 * Watches playback in the page until `count` more steps (at most `timeout` ms, or once `warmup`
 * and no brick loads at a step: the times ahead have arrived); each step, the frame it was seen
 * in, whether every brick of its time had arrived at the playback's level. The steps as the clock
 * took them, and those seen before their bricks.
 */
async function watchSteps(
  page: Page,
  count: number,
  timeout: number,
  warmup = false,
): Promise<{
  steps: Step[]
  early: number[]
  frames: number[]
  stepped: boolean[]
  probed: number[]
}> {
  return page.evaluate(
    async ({ count, timeout, warmup }) => {
      const v = window.voxelEngine
      if (!v) throw new Error('no engine')
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot ?? document
      const before = v.playback().steps.at(-1)?.at ?? -1
      const early: number[] = []
      /** The intervals between the page's frames meanwhile, ms. */
      const frames: number[] = []
      /** Whether the time changed in each of those frames (a step's frame). */
      const stepped: boolean[] = []
      /** The probe's rows with a value of the time shown in each of those frames. */
      const probed: number[] = []
      let last = performance.now()
      let seen = v.time()
      const start = performance.now()
      for (;;) {
        await new Promise((done) => requestAnimationFrame(done))
        const now = performance.now()
        frames.push(now - last)
        last = now
        const t = v.time()
        stepped.push(t !== seen)
        probed.push(root.querySelectorAll('.probe-cursor[data-value]').length)
        if (t !== seen) {
          seen = t
          if (!v.readyAt(t)) early.push(t)
        }
        const steps = v.playback().steps.filter((s) => s.at > before)
        if (steps.length >= count)
          return { steps: steps.slice(0, count), early, frames, stepped, probed }
        if (warmup && steps.length > 1 && v.stats()?.loading === 0)
          return { steps, early, frames, stepped, probed }
        if (performance.now() - start > timeout) {
          throw new Error(
            `${String(steps.length)} of ${String(count)} steps in ${String(timeout)} ms`,
          )
        }
      }
    },
    { count, timeout, warmup },
  )
}

/**
 * Playback at the fastest speed in `page` (of the run `name`, its scene `scene`, `pointer` naming
 * where the pointer is): every step's time there when it was drawn; the note said where the store
 * is slower; the frames smooth while it steps (gated on the GPU, `hardware`); the probe's rows with
 * a value of the time shown, per frame, printed.
 */
async function playFast(
  page: Page,
  name: string,
  scene: string,
  hardware: boolean,
  pointer: string,
): Promise<void> {
  const fast = await watchSteps(page, PLAY_FAST_STEPS + 1, 120_000)
  const fastGaps = intervals(fast.steps)
  const mean = fastGaps.reduce((a, b) => a + b, 0) / fastGaps.length
  const fastPlan = await page.evaluate(() => window.voxelEngine?.playback())
  const note = fastPlan?.note ?? ''
  console.log(
    `playback at ${String(PLAY_FAST)}/s (${name}, ${scene}${pointer}): mean interval ${mean.toFixed(0)} ms (${fastGaps.map((ms) => ms.toFixed(0)).join(' ')}), ${String(fastPlan?.coarser)} levels coarser, ${String(fastPlan?.ahead)} ahead, note "${note}"`,
  )
  expect(fast.early).toEqual([])
  const playNote = page.locator('.play-note[role="status"]')
  // the store is said to be slower only where a step waited for its time: frames slower
  // than the speed alone (a loaded machine; the frame gates below bound them) are not
  // the store's. The clock tells its rate from its last steps
  const fastInterval = 1000 / PLAY_FAST
  const waited = (s: Step) => waitedForItsTime(s, fastInterval)
  const recent = fast.steps.slice(-STEPS_TOLD - 1)
  const recentGaps = intervals(recent)
  if (!fast.steps.some(waited)) {
    expect(note).toBe('')
    await expect(playNote).toHaveText('')
  } else if (
    recent.slice(1).some(waited) &&
    recentGaps.reduce((a, b) => a + b, 0) / recentGaps.length > (1 + PLAY_TOLERANCE) * fastInterval
  ) {
    expect(note).toContain(`cannot keep ${String(PLAY_FAST)}/s`)
  }
  // the frames stay smooth while it steps: at most the step's own late, none by a whole
  // frame
  const late = fast.frames.filter((ms) => ms > PLAY_LATE_MS).length
  const most = Math.max(...fast.frames)
  /** Frame k belongs to a step where the step is seen in it or in the frame before it. */
  const ofStep = (k: number) => fast.stepped[k] === true || fast.stepped[k - 1] === true
  const stepFrames: number[] = []
  fast.stepped.forEach((seen, k) => {
    if (seen) stepFrames.push(Math.max(fast.frames[k] ?? 0, fast.frames[k + 1] ?? 0))
  })
  const between = fast.frames.filter((ms, k) => !ofStep(k) && ms > PLAY_LATE_MS).length
  const seconds = fast.frames.reduce((a, b) => a + b, 0) / 1000
  const stepMedian = percentile(stepFrames, 0.5)
  console.log(
    `frames at ${String(PLAY_FAST)}/s (${name}, ${scene}${pointer}): p50 ${percentile(fast.frames, 0.5).toFixed(1)} ms, p90 ${percentile(fast.frames, 0.9).toFixed(1)} ms, max ${most.toFixed(1)} ms, ${String(late)} of ${String(fast.frames.length)} over ${String(PLAY_LATE_MS)} ms in ${String(fast.steps.length)} steps; step frames median ${stepMedian.toFixed(1)} ms, late between steps ${String(between)} in ${seconds.toFixed(1)} s`,
  )
  if (hardware) {
    expect.soft(late, 'late frames while playing').toBeLessThanOrEqual(fast.steps.length)
    expect.soft(most, 'the longest frame while playing').toBeLessThan(PLAY_FRAME_MOST_MS)
    expect.soft(stepMedian, "the steps' frames").toBeLessThan(PLAY_STEP_FRAME_MEDIAN_MS)
    expect
      .soft(between, 'late frames between steps')
      .toBeLessThanOrEqual(Math.ceil(PLAY_LATE_BETWEEN_PER_S * seconds))
  }
  if (pointer) {
    const rows = Math.max(...fast.probed)
    const full = fast.probed.filter((n) => n === rows).length
    console.log(
      `probe at ${String(PLAY_FAST)}/s (${name}, ${scene}${pointer}): ${String(rows)} rows with a value of the time shown, all of them in ${String(full)} of ${String(fast.probed.length)} frames (${((100 * full) / fast.probed.length).toFixed(0)} %)`,
    )
  }
}

/** The intervals between `steps`, ms. */
function intervals(steps: Step[]): number[] {
  return steps.slice(1).map((s, k) => s.at - (steps[k]?.at ?? 0))
}

/** What the gates wait for in the page. */
type Until = 'ready' | 'loaded' | { shownAt: number }

/** Waits until `what` holds in the page; the ms it took, measured in the page. */
async function until(page: Page, what: Until, timeout: number): Promise<number> {
  return page.evaluate(
    async ({ what, timeout }) => {
      const holds = (): boolean => {
        const v = window.voxelEngine
        if (what === 'ready') return v?.ready === true
        if (what === 'loaded') return v?.stats()?.loading === 0
        return v?.shownAt(what.shownAt) === true
      }
      const start = performance.now()
      while (!holds()) {
        if (performance.now() - start > timeout) {
          throw new Error(`${JSON.stringify(what)}: not within ${String(timeout)} ms`)
        }
        await new Promise((done) => requestAnimationFrame(done))
      }
      return performance.now() - start
    },
    { what, timeout },
  )
}

/**
 * Each panel's bricks the atlas left out of the picture now (`cutOf`): a "full" time measured
 * where one is above 0 is the picture the atlas holds, not every brick the view wants.
 */
async function cuts(page: Page): Promise<number[]> {
  return page.evaluate(() => {
    const v = window.voxelEngine
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot ?? document
    const panels = root.querySelectorAll('.voxel-view canvas').length
    return Array.from({ length: panels }, (_, i) => v?.cutOf(i) ?? 0)
  })
}

/**
 * A new time three times: from the step to every panel showing a brick of it (coarse), then to
 * every brick wanted arrived (`cut`: what the atlas left out of each panel then); the fetches and
 * the decoding run on the CPU, so the best of three is gated (another process's burst is not the
 * viewer's). `reads`: the range requests of each new time (a brick each, and a shard's index the
 * first time it is read), which tell what a scene fetches.
 */
async function newTimes(
  page: Page,
): Promise<{ coarse: number[]; full: number[]; cut: number[][]; reads: number[] }> {
  const coarse: number[] = []
  const full: number[] = []
  const cut: number[][] = []
  const reads: number[] = []
  let ranges = 0
  const count = (request: Request): void => {
    if (request.headers().range !== undefined) ranges++
  }
  page.on('request', count)
  for (const t of NEW_TIMES) {
    const before = ranges
    await page.evaluate((t) => window.voxelEngine?.setTime(t), t)
    coarse.push(await until(page, { shownAt: t }, 30_000))
    full.push(await until(page, 'loaded', 60_000))
    cut.push(await cuts(page))
    reads.push(ranges - before)
  }
  page.off('request', count)
  return { coarse, full, cut, reads }
}

for (const [name, store] of [
  ['200 um', STORE_200],
  ['100 um', STORE_100],
] as const) {
  test(`the voxel viewer's gates on the bile run at ${name}`, async ({ baseURL }) => {
    test.skip(!existsSync(store), `no store at ${store}`)
    test.setTimeout(900_000)
    const server: Served = await serve(dirname(store))
    const { browser, adapter, hardware } = await launchChromium(
      `${baseURL ?? ''}/e2e/harness/slice.html`,
    )
    /** Gate `value` in `scene`: every bound measured, then the test fails on those missed. */
    const gate = (scene: string, value: number, budget: number, what: string): void => {
      console.log(
        `${what} (${name}, ${scene}; ${adapter ?? 'no adapter'}): ${value.toFixed(1)} ms, budget ${String(budget)} ms`,
      )
      if (hardware) expect.soft(value, `${what} (${scene})`).toBeLessThan(budget)
    }
    try {
      const url = `${server.url}${store.split('/').at(-1) ?? ''}`
      const grid = await gridOf(url)
      for (const scene of scenes(grid)) {
        const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
        const errors: string[] = []
        page.on('pageerror', (error) => errors.push(String(error)))
        await open(page, baseURL ?? '', url, scene)
        gate(scene.name, await firstPicture(page), FIRST_PICTURE_MS, 'first picture')
        await until(page, 'loaded', 120_000)
        await totalsShown(page)
        if (scene.name === '2D') {
          // the pointer still over the first panel: the probe reads its point at each new time
          // and slice, its bricks beside the picture's
          const box = await page.locator('.voxel-view canvas').first().boundingBox()
          if (!box) throw new Error('no canvas')
          await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4)
          await expect
            .poll(() => page.locator('.probe-cursor[data-value]').count(), { timeout: 30_000 })
            .toBeGreaterThan(0)
        }

        if (scene.name === '3D') {
          // turning: a step per frame, the frames' times from their start to the GPU done; first
          // until the bricks of the moving view have arrived (the warm-up, its own looser bound),
          // then 90 frames
          const warmup = await turnFrames(page, 'until loaded')
          console.log(`warm-up frames: ${warmup.map((ms) => ms.toFixed(0)).join(' ')}`)
          gate(
            scene.name,
            percentile(warmup, 0.9),
            TURN_WARMUP_P90_MS,
            `turning's warm-up, 4 panels (p90 of ${String(warmup.length)} frames)`,
          )
          const turned = await turnFrames(page, 90)
          gate(
            scene.name,
            median(turned),
            TURN_MS,
            `turning, 4 panels (median of ${String(turned.length)} frames)`,
          )
          await until(page, 'loaded', 60_000)
          // the clip off: four whole volumes turning, after their own warm-up (the bricks the
          // clip left out arrive meanwhile)
          const viewer = page.locator('voxstrata-viewer')
          await viewer.evaluate((e) => {
            e.setAttribute('clip', 'off')
          })
          await expect(page.getByRole('checkbox', { name: 'Clip' })).not.toBeChecked()
          await until(page, 'loaded', 60_000)
          await turnFrames(page, 'until loaded')
          const whole = await turnFrames(page, 90)
          gate(
            scene.name,
            median(whole),
            TURN_MS,
            `turning, 4 panels, clip off (median of ${String(whole.length)} frames)`,
          )
          await viewer.evaluate((e) => {
            e.setAttribute('clip', 'on')
          })
          await until(page, 'loaded', 60_000)
        }

        const { coarse, full, cut, reads } = await newTimes(page)
        console.log(
          `new times ${NEW_TIMES.join(', ')} (${scene.name}): coarse ${coarse.map((ms) => ms.toFixed(1)).join(', ')} ms, full ${full.map((ms) => ms.toFixed(1)).join(', ')} ms; range reads ${reads.join(', ')}; bricks left out per panel ${cut.map((c) => c.join('/')).join(', ')}`,
        )
        gate(scene.name, Math.min(...coarse), NEW_TIME_COARSE_MS, 'new time, coarse (best of 3)')
        gate(scene.name, Math.min(...full), NEW_TIME_FULL_MS, 'new time, full (best of 3)')

        if (scene.name === '2D') {
          // the slice moved by the element's attribute to a third of the grid's height: the
          // first frame drawn after the move, then until everything it wants has arrived, both
          // from the move
          const moved = await page.evaluate(
            async (z) => {
              const v = window.voxelEngine
              if (!v) throw new Error('no engine')
              const frames = v.stats()?.frames ?? 0
              const start = performance.now()
              document.querySelector('voxstrata-viewer')?.setAttribute('slice', `z:${z}`)
              while ((v.stats()?.frames ?? 0) <= frames)
                await new Promise((done) => requestAnimationFrame(done))
              const first = performance.now() - start
              await new Promise((done) => requestAnimationFrame(done))
              while ((v.stats()?.loading ?? 0) > 0)
                await new Promise((done) => requestAnimationFrame(done))
              return { first, full: performance.now() - start }
            },
            zAt(grid, 1 / 3),
          )
          await expect(page.locator('input[aria-label="Slice position"]')).toHaveValue(
            zAt(grid, 1 / 3),
          )
          gate(scene.name, moved.first, SLICE_COARSE_MS, 'slice move, first frame')
          gate(scene.name, moved.full, SLICE_FULL_MS, 'slice move, full')
          console.log(`slice move: bricks left out per panel ${(await cuts(page)).join('/')}`)
        }

        const stats = await page.evaluate(() => window.voxelEngine?.stats())
        const bricks = [...(stats?.brickMs ?? [])].sort((a, b) => a - b)
        console.log(
          `bricks (${scene.name}): ${String(bricks.length)} timed, median ${String(bricks[Math.floor(bricks.length / 2)])} ms, p90 ${String(bricks[Math.floor(0.9 * bricks.length)])} ms; atlas ${String((stats?.atlasBytes ?? 0) / 1024 ** 2)} MiB, resident ${String(stats?.resident)}`,
        )
        expect(stats?.atlasBytes).toBeLessThanOrEqual(ATLAS_MIB * 1024 ** 2)
        expect(errors).toEqual([])
        await page.close()
      }

      // iso-surfaces: two panels in the iso mode, their level's bricks loaded; then new values of
      // the first panel on the resident bricks, from the change to the surfaces built (best of 3)
      const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
      const errors: string[] = []
      page.on('pageerror', (error) => errors.push(String(error)))
      const iso: Scene = {
        name: 'iso',
        query: `vars=ged,cells.ged&time=${String(grid.times[OPEN_TIME])}&slice=z:${zAt(grid, 0.5)}&view=3d&mode=iso`,
      }
      await open(page, baseURL ?? '', url, iso)
      await page.waitForFunction(() => window.voxelEngine?.stats()?.iso !== undefined, null, {
        timeout: 60_000,
      })
      await until(page, 'loaded', 60_000)
      const [lo, hi] = (await page.evaluate(() => window.voxelEngine?.rangeOf(0))) ?? [0, 1]
      const changes: number[] = []
      for (const k of [1, 2, 3]) {
        const values = [lo + ((hi - lo) * k) / 5, lo + ((hi - lo) * (k + 1)) / 5]
        changes.push(
          await page.evaluate(async (values) => {
            const v = window.voxelEngine
            if (!v) throw new Error('no engine')
            const start = performance.now()
            document
              .querySelector('voxstrata-viewer')
              ?.setAttribute('iso', `${values.map(String).join(',')},off;,,`)
            const key = JSON.stringify(values)
            while (!(v.stats()?.iso?.key ?? '').includes(key)) {
              if (performance.now() - start > 30_000) throw new Error('no iso build')
              await new Promise((done) => requestAnimationFrame(done))
            }
            return performance.now() - start
          }, values),
        )
      }
      const built = await page.evaluate(() => window.voxelEngine?.stats()?.iso)
      console.log(
        `iso: level ${String(built?.level)}, builds ${changes.map((c) => c.toFixed(1)).join(', ')} ms`,
      )
      gate('iso', Math.min(...changes), ISO_CHANGE_MS, 'iso change (best of 3)')
      expect(errors).toEqual([])
      await page.close()
    } finally {
      await browser.close()
      await server.close()
    }
  })
}

for (const [name, store] of [
  ['200 um', STORE_200],
  ['100 um', STORE_100],
] as const) {
  test(`turning_with_the_pointer_moving_keeps_16_ms at ${name}`, async ({ baseURL }) => {
    // the 3D scene of four volumes turning, as the turning gate has it, with a pointer move over
    // the first panel every frame: the probe picks under the pointer (one at a time, the latest
    // position winning), and no frame waits for a pick. The turning without the pointer is
    // measured in the same page first, for the cost of the picks
    test.skip(!existsSync(store), `no store at ${store}`)
    test.setTimeout(600_000)
    const server: Served = await serve(dirname(store))
    const { browser, adapter, hardware } = await launchChromium(
      `${baseURL ?? ''}/e2e/harness/slice.html`,
    )
    try {
      const url = `${server.url}${store.split('/').at(-1) ?? ''}`
      const scene = scenes(await gridOf(url)).find((s) => s.name === '3D')
      if (!scene) throw new Error('no 3D scene')
      const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
      const errors: string[] = []
      page.on('pageerror', (error) => errors.push(String(error)))
      await open(page, baseURL ?? '', url, scene)
      await until(page, 'loaded', 120_000)
      await totalsShown(page)
      await turnFrames(page, 'until loaded')
      const still = await turnFrames(page, 90)
      await until(page, 'loaded', 60_000)
      const picksBefore = await page.evaluate(() => window.voxelEngine?.stats()?.picks.run ?? 0)
      await turnFrames(page, 'until loaded', true)
      const before = await page.evaluate(() => window.voxelEngine?.stats()?.picks.run ?? 0)
      const moving = await turnFrames(page, 90, true)
      const stats = await page.evaluate(() => window.voxelEngine?.stats()?.picks)
      const picked = (stats?.run ?? 0) - before
      console.log(
        `turning, 4 panels (${name}; ${adapter ?? 'no adapter'}): ${median(still).toFixed(1)} ms without the pointer, ${median(moving).toFixed(1)} ms with it moving (median of ${String(moving.length)} frames; ${String(picked)} picks in them, ${String(before - picksBefore)} in the warm-up, at most ${String(stats?.most)} at once)`,
      )
      // the probe picked under the pointer while the view turned, one at a time
      expect(picked).toBeGreaterThan(10)
      expect(stats?.most).toBe(1)
      if (hardware) {
        expect.soft(median(moving), 'turning, 4 panels, the pointer moving').toBeLessThan(TURN_MS)
      }
      expect(errors).toEqual([])
      await page.close()
    } finally {
      await browser.close()
      await server.close()
    }
  })
}

test('flow_lines_from_256_seeds_take_under_200_ms', async ({ baseURL }) => {
  // the harness's uniform channel (e2e/harness/voxel-flow.ts), 16 x 16 seeds on a plane, 256
  // steps each (half each way): from the trace's start to its lines read back
  test.setTimeout(120_000)
  const { browser, adapter, hardware } = await launchChromium(
    `${baseURL ?? ''}/e2e/harness/slice.html`,
  )
  try {
    const page = await browser.newPage()
    await page.goto(`${baseURL ?? ''}/e2e/harness/voxel-flow.html`)
    await page.waitForFunction(() => 'voxelFlow' in window)
    await page.evaluate(() => window.voxelFlow.init([2, 1, 0.5]))
    const seeds: number[] = []
    for (let j = 0; j < 16; j++)
      for (let i = 0; i < 16; i++) seeds.push(4 + 7.5 * i, 2 + 3.75 * j, 4)
    const times: number[] = []
    for (let round = 0; round < 3; round++) {
      times.push((await page.evaluate((s) => window.voxelFlow.trace(s, 256, 0.5), seeds)).ms)
    }
    const best = Math.min(...times)
    console.log(
      `flow lines, 256 seeds (${adapter ?? 'no adapter'}): ${times.map((t) => t.toFixed(1)).join(', ')} ms, budget 200 ms`,
    )
    if (hardware) expect(best).toBeLessThan(200)
  } finally {
    await browser.close()
  }
})

for (const [name, store] of [
  ['200 um', STORE_200],
  ['100 um', STORE_100],
] as const) {
  test(`playback_of_the_reference_runs_shows_every_time at ${name}`, async ({ baseURL }) => {
    test.skip(!existsSync(store), `no store at ${store}`)
    test.setTimeout(900_000)
    const server: Served = await serve(dirname(store))
    const { browser, adapter, hardware } = await launchChromium(
      `${baseURL ?? ''}/e2e/harness/slice.html`,
    )
    try {
      const url = `${server.url}${store.split('/').at(-1) ?? ''}`
      const grid = await gridOf(url)
      for (const scene of scenes(grid)) {
        const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
        const errors: string[] = []
        page.on('pageerror', (error) => errors.push(String(error)))
        await open(page, baseURL ?? '', url, scene)
        await until(page, 'loaded', 120_000)
        // the shell plays at 2/s by default, in a loop
        expect((await page.evaluate(() => window.voxelEngine?.playback()))?.speed).toBe(PLAY_SPEED)
        await page.getByRole('button', { name: 'Play' }).click()

        // the warm-up: until a step finds the times ahead arrived (nothing loading), then 20 steps
        const warm = await watchSteps(page, PLAY_WARMUP_STEPS, 120_000, true)
        const plan = await page.evaluate(() => window.voxelEngine?.playback())
        const rate = await page.evaluate(() => window.voxelEngine?.stats()?.brickRate)
        console.log(
          `playback (${name}, ${scene.name}; ${adapter ?? 'no adapter'}): warm-up ${String(warm.steps.length)} steps (${intervals(
            warm.steps,
          )
            .map((ms) => ms.toFixed(0))
            .join(
              ' ',
            )} ms), brick rate ${rate?.toFixed(0) ?? '-'}/s, ${String(plan?.coarser)} levels coarser, ${String(plan?.ahead)} times ahead`,
        )
        const played = await watchSteps(page, PLAY_STEPS + 1, 120_000)
        const gaps = intervals(played.steps)
        const interval = 1000 / PLAY_SPEED
        const worst = Math.max(...gaps.map((ms) => Math.abs(ms - interval)))
        console.log(
          `playback at ${String(PLAY_SPEED)}/s (${name}, ${scene.name}): ${String(gaps.length)} steps, intervals ${gaps.map((ms) => ms.toFixed(0)).join(' ')} ms (worst ${worst.toFixed(1)} ms off), seen before their bricks: ${played.early.join(', ') || 'none'}`,
        )
        // every step: its time's bricks there when it was drawn, on any adapter
        expect(warm.early.concat(played.early)).toEqual([])
        if (hardware)
          expect
            .soft(worst, `the steps' intervals (${scene.name})`)
            .toBeLessThanOrEqual(PLAY_TOLERANCE * interval)

        if (scene.name === '2D') {
          // the fastest speed: kept, at coarser levels, or slower with the note saying so; every
          // step's time there when it was drawn either way
          await page.getByLabel('Speed').selectOption(String(PLAY_FAST))
          await playFast(page, name, scene.name, hardware, '')
          // the same with the pointer resting on the first panel (ruling V7-a): the probe reads
          // the finest level written of each of the four panels at every step, beside playback's
          // bricks; its rows say "reading" until a step's value arrives
          const box = await page.locator('.voxel-view canvas').first().boundingBox()
          if (!box) throw new Error('no canvas')
          await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4)
          await expect
            .poll(() => page.locator('.probe-cursor[data-value]').count(), { timeout: 30_000 })
            .toBeGreaterThan(0)
          await playFast(page, name, scene.name, hardware, ', the pointer resting')
          await page.mouse.move(0, 0)
        }
        await page.getByRole('button', { name: 'Pause' }).click()
        expect(errors).toEqual([])
        await page.close()
      }
    } finally {
      await browser.close()
      await server.close()
    }
  })
}

test('playback_of_118_000_tubes_steps_within_a_frame', async ({ baseURL }) => {
  // the tubes of set 10 000 coloured by their lumen at each new time: their colours only, not
  // the tubes again (a step took 80 to 130 ms, once 328 ms, of the pieces' colours worked out
  // through the colormap one by one and every tube made again for them)
  test.skip(!existsSync(STORE_10000), `no store at ${STORE_10000}`)
  test.setTimeout(600_000)
  const server: Served = await serve(dirname(STORE_10000))
  const { browser, adapter, hardware } = await launchChromium(
    `${baseURL ?? ''}/e2e/harness/slice.html`,
  )
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(String(error)))
    const url = `${server.url}${STORE_10000.split('/').at(-1) ?? ''}`
    const grid = await gridOf(url)
    await open(page, baseURL ?? '', url, {
      name: '3D',
      query: `vars=ged&time=0&slice=z:${zAt(grid, 0.5)}&view=3d&mode=volume`,
    })
    await page.waitForFunction(
      () => (window.voxelEngine?.stats()?.tubes ?? 0) > 100_000,
      undefined,
      { timeout: 120_000 },
    )
    await until(page, 'loaded', 120_000)
    await page.getByRole('button', { name: 'Play' }).click()
    await watchSteps(page, PLAY_WARMUP_STEPS, 120_000, true)
    const played = await watchSteps(page, PLAY_STEPS + 1, 120_000)
    const most = Math.max(...played.frames)
    console.log(
      `118 000 tubes at ${String(PLAY_SPEED)}/s (${adapter ?? 'no adapter'}): the longest frame ${most.toFixed(1)} ms of ${String(played.frames.length)}, ${String(await page.evaluate(() => window.voxelEngine?.stats()?.tubes))} tubes`,
    )
    if (hardware) expect(most, 'the longest frame while playing').toBeLessThan(TUBES_STEP_MS)
    expect(errors).toEqual([])
  } finally {
    await browser.close()
    await server.close()
  }
})

test('an_idle_iso_panel_on_its_default_values_keeps_the_frame', async ({ baseURL }) => {
  // iso panels of default values at rest: nothing to draw, the frames at the display's rate (the
  // default values were worked out again, the sample sorted, in every view of every frame: 20 to
  // 40 ms a frame)
  test.skip(!existsSync(STORE_200), `no store at ${STORE_200}`)
  test.setTimeout(300_000)
  const server: Served = await serve(dirname(STORE_200))
  const { browser, adapter, hardware } = await launchChromium(
    `${baseURL ?? ''}/e2e/harness/slice.html`,
  )
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    const url = `${server.url}${STORE_200.split('/').at(-1) ?? ''}`
    const grid = await gridOf(url)
    await open(page, baseURL ?? '', url, {
      name: 'iso',
      query: `vars=ged,cells.ged&time=${String(grid.times[30])}&slice=z:${zAt(grid, 0.5)}&view=3d&mode=iso`,
    })
    await until(page, 'loaded', 120_000)
    await page.evaluate(() => new Promise((done) => setTimeout(done, 2000)))
    const frames = await page.evaluate(async () => {
      const out: number[] = []
      let last = performance.now()
      const end = last + 2000
      while (performance.now() < end) {
        await new Promise((done) => requestAnimationFrame(done))
        const now = performance.now()
        out.push(now - last)
        last = now
      }
      return out
    })
    const p90 = percentile(frames, 0.9)
    console.log(
      `idle iso panels (${adapter ?? 'no adapter'}): frames p50 ${percentile(frames, 0.5).toFixed(1)} ms, p90 ${p90.toFixed(1)} ms of ${String(frames.length)}`,
    )
    if (hardware) expect(p90, 'the frames of idle iso panels').toBeLessThan(IDLE_FRAME_MS)
  } finally {
    await browser.close()
    await server.close()
  }
})
