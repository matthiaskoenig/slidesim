// The timing gates of the 3D view (local only: `npm run e2e:perf`, which scripts/check.sh runs and
// the CI viewer job does not), on the machine's GPU (e2e/gpu-browser.ts; on SwiftShader the
// numbers are printed and not gated):
//
// - turning the seven lobules (testdata/studies/lobules3d/perfusion.study.json, 451,779
//   tetrahedra, the largest example) in the viewer's page: a frame within 16 ms, the median of 60
//   frames of a turn by the arrow key, one per animation frame as a drag gives them, after 10
//   which warm it up, each timed from the start of its work to the GPU having done it
//   (`renderer3dStats().frameMs`); the intervals of the animation frames are printed beside.
//   The store is a run of slidesim kept outside the repository, at `SLIDESIM_PERF_LOBULES7`
//   (default ~/results/slidesim/lobules7-h150-174a949/result.zarr): without it the gate is
//   skipped, saying so;
// - a move of the clip plane on 10^6 tetrahedra (the Kuhn box of the 3D fixture, n = 55: 998,250)
//   drawn within 100 ms, from the slider's input to the frame on the screen, as the slice's gate
//   (slice.perf.ts);
// - 2e6 tetrahedra (n = 70: 2,058,000): turning and the clip, printed, not gated.
import { existsSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'

/** The store of the seven lobules. */
const LOBULES7 =
  process.env.SLIDESIM_PERF_LOBULES7 ??
  join(homedir(), 'results/slidesim/lobules7-h150-174a949/result.zarr')
/** The frames of a turn timed, after those which warm it up; the gate on their median, ms. */
const FRAMES = 60
const WARM = 10
const TURN_GATE_MS = 16
/** The clip moves measured, and the gate on their median, ms. */
const MOVES = 21
const CLIP_GATE_MS = 100
/** Cubes per side of the boxes: 10^6 and 2e6 tetrahedra. */
const MILLION = 55
const TWO_MILLION = 70

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(600_000)
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-perf3d-'))
  for (const n of [MILLION, TWO_MILLION]) {
    await fixtureBox3d(join(dir, `box${String(n)}`), { n, times: [0], written: 1 })
  }
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** Median and 95th percentile of `times`, and all of them, ms. */
function summary(times: number[]): { median: number; p95: number; text: string } {
  const sorted = [...times].sort((a, b) => a - b)
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))] ?? NaN
  const [median, p95] = [at(0.5), at(0.95)]
  return {
    median,
    p95,
    text: `median ${median.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms (${String(times.length)})`,
  }
}

/** Notes on the test that it ran on SwiftShader, whose times are not those of a GPU. */
function swiftShader(): void {
  test.info().annotations.push({
    type: 'backend',
    description: 'SwiftShader: no GPU found (or SLIDESIM_PERF_BACKEND=swiftshader), not gated',
  })
}

/** A gate of `ms` not held on SwiftShader: said in the log and on the test. */
function notGated(ms: number): void {
  console.log(`not gated: the ${String(ms)} ms are those of a GPU`)
  swiftShader()
}

/** Opens the viewer's page on `store` in the 3D view, until its first frame is drawn. */
async function open3d(page: Page, base: string, store: string): Promise<void> {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(String(error)))
  await page.goto(`${base}/?result=${encodeURIComponent(store)}&view=3d`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:/, { timeout: 180_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  expect(errors).toEqual([])
}

/** What a turn measured: the frames' times, and the intervals of the animation frames, ms. */
interface Turned {
  frames: number[]
  intervals: number[]
}

/**
 * Turns the view of the first panel by the arrow key, a step on each animation frame as a drag
 * does: `WARM` steps, until their frames are done, then `FRAMES` steps, whose frames' times
 * (from the start of their work to the GPU having done them) and animation frames' intervals it
 * gives, ms.
 */
async function turn(page: Page): Promise<Turned> {
  const cam = await page.locator('.view-panels').getAttribute('data-cam')
  const turned = await page.evaluate(
    async ({ count, warm }) => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      const root = document.querySelector('slidesim-viewer')?.shadowRoot
      const canvas = root?.querySelector('.mesh-view3d canvas')
      if (!canvas) throw new Error('no 3D canvas')
      const frame = () => new Promise<number>((done) => requestAnimationFrame(done))
      const task = () => new Promise((done) => setTimeout(done))
      /** Steps one per animation frame; the times of the animation frames. */
      const steps = async (n: number): Promise<number[]> => {
        const at: number[] = []
        for (let k = 0; k < n; k++) {
          // a step in a task after each frame, as the input events of a drag come: drawn in
          // the next animation frame
          at.push(await frame())
          await task()
          canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }))
        }
        return at
      }
      /** Waits until the frames drawn are done on the GPU: the frames timed then. */
      const done = async (): Promise<number> => {
        const end = performance.now() + 5_000
        let stats = module.renderer3dStats()
        while (stats.timed < stats.frames && performance.now() < end) {
          await frame()
          stats = module.renderer3dStats()
        }
        return stats.timed
      }
      await steps(warm)
      const start = await done()
      const at = await steps(count)
      const timed = (await done()) - start
      if (timed < count - 1) throw new Error(`${String(timed)} frames for ${String(count)} steps`)
      const stats = module.renderer3dStats()
      return {
        frames: stats.frameMs.slice(stats.frameMs.length - timed),
        intervals: at.slice(1).map((t, k) => t - (at[k] ?? t)),
      }
    },
    { count: FRAMES, warm: WARM },
  )
  // it turned
  await expect(page.locator('.view-panels')).not.toHaveAttribute('data-cam', cam ?? '')
  return turned
}

/**
 * Moves the clip plane of the box by the slider `MOVES` times: each from its input
 * to the frame of the new plane drawn, ms.
 */
function moveClip(page: Page): Promise<number[]> {
  return page.evaluate(
    async ({ moves, side }) => {
      const root = document.querySelector('slidesim-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!viewer || !slider) throw new Error('no viewer')
      const out: number[] = []
      for (let k = 0; k < moves; k++) {
        // from 1 % to 99 % of the side, between the layers of vertices, to 0.1 um
        const at = (0.01 + (0.98 * k) / (moves - 1)) * side + 0.37
        const position = Math.round(at * 10) / 10
        const expected = `3d:z:${String(position)}:below`
        const drawn = new Promise<void>((done) => {
          const observer = new MutationObserver(() => {
            if (viewer.getAttribute('data-drawn-slice') === expected) {
              observer.disconnect()
              done()
            }
          })
          observer.observe(viewer, { attributes: true, attributeFilter: ['data-drawn-slice'] })
        })
        const start = performance.now()
        slider.value = String(position)
        slider.dispatchEvent(new Event('input', { bubbles: true }))
        await drawn
        out.push(performance.now() - start)
        await new Promise((r) => setTimeout(r, 50))
      }
      return out
    },
    { moves: MOVES, side: BOX3D_SIDE },
  )
}

test('turning the seven lobules < 16 ms per frame', async ({ baseURL }) => {
  test.skip(
    !existsSync(LOBULES7),
    `no store of the seven lobules at ${LOBULES7} (SLIDESIM_PERF_LOBULES7): ` +
      'slidesim run testdata/studies/lobules3d/perfusion.study.json',
  )
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const lobules = await serve(dirname(LOBULES7))
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${lobules.url}${basename(LOBULES7)}`)
    const turned = await turn(page)
    const { median, text } = summary(turned.frames)
    console.log(
      `turning the seven lobules (${adapter ?? 'no adapter'}): ${text}; ` +
        `animation frames every ${summary(turned.intervals).text}`,
    )
    if (hardware) expect(median).toBeLessThan(TURN_GATE_MS)
    else notGated(TURN_GATE_MS)
  } finally {
    await browser.close()
    await lobules.close()
  }
})

test('clip move at 10^6 tets < 100 ms', async ({ baseURL }) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${server.url}box${String(MILLION)}/result.zarr`)
    const { median, text } = summary(await moveClip(page))
    console.log(
      `clip move on ${String(6 * MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'}): ${text}`,
    )
    if (hardware) expect(median).toBeLessThan(CLIP_GATE_MS)
    else notGated(CLIP_GATE_MS)
  } finally {
    await browser.close()
  }
})

test('2e6 reported', async ({ baseURL }) => {
  test.setTimeout(400_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  if (!hardware) swiftShader()
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${server.url}box${String(TWO_MILLION)}/result.zarr`)
    const what = `${String(6 * TWO_MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'})`
    const turned = await turn(page)
    console.log(
      `turning ${what}: ${summary(turned.frames).text}; animation frames every ` +
        `${summary(turned.intervals).text}, not gated`,
    )
    console.log(`clip move on ${what}: ${summary(await moveClip(page)).text}, not gated`)
  } finally {
    await browser.close()
  }
})
