// The timing gates of the flow arrows (local only: `npm run e2e:perf`, which scripts/check.sh runs
// and the CI viewer job does not), on 10^6 tetrahedra (the Kuhn box of the 3D fixture with its
// perfusion, n = 55: 998,250), on the machine's GPU (e2e/gpu-browser.ts; on SwiftShader the
// numbers are printed and not gated):
//
// - turning with the arrows on: a frame within 16 ms (the gate of turning the seven lobules,
//   view3d.perf.ts), the median of 60 frames of a turn by the arrow key, one per animation frame,
//   after 10 which warm it up, each from the start of its work to the GPU having done it; the
//   same turn without them printed beside (the arrows are not found again for a turn);
// - a move of the clip plane with the arrows on drawn within 100 ms, from the slider's input to
//   the frame of the plane with its arrows on the screen (the gate of the clip without them);
// - the first arrows of the mesh (the worker's copy of it and its locator) printed.
// Each gated time is measured on a GPU the other processes leave alone (gpu-share.ts).
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'
import { gateMessage, QuietGpu } from './gpu-share'

const N = 55
const FRAMES = 60
const WARM = 10
const TURN_GATE_MS = 16
const MOVES = 21
const CLIP_GATE_MS = 100

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(600_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-perf-arrows-'))
  await fixtureBox3d(join(dir, 'box'), { n: N, times: [0], written: 1, flow: true })
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** Median and 95th percentile of `times`, ms, as text. */
function summary(times: number[]): { median: number; text: string } {
  const sorted = [...times].sort((a, b) => a - b)
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))] ?? NaN
  const median = at(0.5)
  return {
    median,
    text: `median ${median.toFixed(1)} ms, p95 ${at(0.95).toFixed(1)} ms (${String(times.length)})`,
  }
}

/** A gate not held on SwiftShader: said in the log and on the test. */
function notGated(ms: number): void {
  console.log(`not gated: the ${String(ms)} ms are those of a GPU`)
  test.info().annotations.push({
    type: 'backend',
    description: 'SwiftShader: no GPU found (or VOXSTRATA_PERF_BACKEND=swiftshader), not gated',
  })
}

/** Opens the box in the 3D view with `query`, until its first frame is drawn. */
async function open(page: Page, base: string, query: string): Promise<void> {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(String(error)))
  const store = encodeURIComponent(`${server.url}box/result.zarr`)
  await page.goto(`${base}/?result=${store}&view=3d${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:/, { timeout: 180_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  expect(errors).toEqual([])
}

/**
 * Turns the view by the arrow key, a step on each animation frame as a drag does: `WARM` steps,
 * then `FRAMES`, whose frames' times it gives, ms (renderer3d.ts `renderer3dStats`).
 */
function turn(page: Page): Promise<number[]> {
  return page.evaluate(
    async ({ count, warm }) => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const canvas = root?.querySelector('.mesh-view3d canvas')
      if (!canvas) throw new Error('no 3D canvas')
      const frame = () => new Promise<number>((done) => requestAnimationFrame(done))
      const task = () => new Promise((done) => setTimeout(done))
      const steps = async (n: number) => {
        for (let k = 0; k < n; k++) {
          await frame()
          await task()
          canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }))
        }
      }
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
      await steps(count)
      const timed = (await done()) - start
      if (timed < count - 1) throw new Error(`${String(timed)} frames for ${String(count)} steps`)
      const stats = module.renderer3dStats()
      return stats.frameMs.slice(stats.frameMs.length - timed)
    },
    { count: FRAMES, warm: WARM },
  )
}

/** Moves the clip by the slider `MOVES` times: each from its input to its frame drawn, ms. */
function moveClip(page: Page): Promise<number[]> {
  return page.evaluate(
    async ({ moves, side }) => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      const view = root?.querySelector('.mesh-view3d')
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!viewer || !view || !slider) throw new Error('no viewer')
      const out: number[] = []
      for (let k = 0; k < moves; k++) {
        const position = Math.round((0.01 + (0.98 * k) / (moves - 1)) * side * 10 + 3.7) / 10
        const expected = `3d:z:${String(position)}:below`
        const drawn = new Promise<void>((done) => {
          const observer = new MutationObserver(() => {
            // its frame is drawn once its arrows are found (renderer3d.ts)
            if (
              viewer.getAttribute('data-drawn-slice') === expected &&
              Number(view.getAttribute('data-arrows')) > 0
            ) {
              observer.disconnect()
              done()
            }
          })
          observer.observe(viewer, { attributes: true, subtree: true })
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

test('turning and the clip at 10^6 tets with the flow arrows on', async ({ baseURL }) => {
  test.setTimeout(600_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  const on = adapter ?? 'no adapter'
  try {
    const plain = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open(plain, base, '')
    const without = summary(await turn(plain))
    await plain.close()

    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open(page, base, '')
    const view = page.locator('.mesh-view3d')
    const started = Date.now()
    await page.getByRole('checkbox', { name: 'Flow arrows' }).check()
    await expect(view).toHaveAttribute('data-arrows', /^[1-9]\d*$/, { timeout: 120_000 })
    console.log(
      `the first arrows of ${String(6 * N ** 3)} tetrahedra (${on}): ${String(Date.now() - started)} ms`,
    )
    const turning = await quiet.measure(() => turn(page))
    const turned = summary(turning.value)
    console.log(
      `turning ${String(6 * N ** 3)} tetrahedra with the arrows on (${on}): ${turned.text}; ` +
        `without them ${without.text}; ${turning.others}`,
    )
    if (hardware) expect(turned.median, gateMessage(turning)).toBeLessThan(TURN_GATE_MS)
    else notGated(TURN_GATE_MS)
    const moving = await quiet.measure(() => moveClip(page))
    const moved = summary(moving.value)
    console.log(`clip move with the arrows on (${on}): ${moved.text}; ${moving.others}`)
    if (hardware) expect(moved.median, gateMessage(moving)).toBeLessThan(CLIP_GATE_MS)
    else notGated(CLIP_GATE_MS)
  } finally {
    await browser.close()
  }
})
