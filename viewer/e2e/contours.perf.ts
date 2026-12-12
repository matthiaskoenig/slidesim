// The timing gates of the pressure lines (local only: `npm run e2e:perf`, as view3d.perf.ts), on
// the machine's GPU (e2e/gpu-browser.ts; on SwiftShader printed, not gated), with the lines on
// (`plines=1`):
//
// - turning 10^6 tetrahedra (the Kuhn box of the 3D fixture, n = 55: 998,250) with the fixture's
//   linear pressure: a frame within 16 ms, the median of 60 frames of a turn by the arrow key
//   after 10 which warm it up (`renderer3dStats().frameMs`), as view3d.perf.ts turns the seven
//   lobules: the lines are drawn, never extracted again;
// - a move of the clip plane on the same box drawn within 100 ms, from the slider's input to the
//   frame on the screen, the cut's lines extracted for each: the clip's gate of view3d.perf.ts;
// - turning the seven lobules with `plines=1`, the gate of view3d.perf.ts: its store has no
//   perfusion yet, so this holds that the parameter costs nothing there; printed beside.
// The time from the checkbox to the first frame with the lines (their buffers sized on the CPU,
// the surface's lines and the cut's extracted) is printed. Each gated time is measured on a GPU
// the other processes leave alone (gpu-share.ts).
import { existsSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'
import { gateMessage, QuietGpu } from './gpu-share'

const LOBULES7 =
  process.env.VOXSTRATA_PERF_LOBULES7 ??
  join(homedir(), 'results/voxstrata/lobules7-h150-308f3c9/result.zarr')
const FRAMES = 60
const WARM = 10
const TURN_GATE_MS = 16
const MOVES = 21
const CLIP_GATE_MS = 100
const MILLION = 55

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(600_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-perf-contours-'))
  await fixtureBox3d(join(dir, 'box'), { n: MILLION, times: [0], written: 1, flow: true })
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

function summary(times: number[]): { median: number; text: string } {
  const sorted = [...times].sort((a, b) => a - b)
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))] ?? NaN
  const [median, p95] = [at(0.5), at(0.95)]
  return {
    median,
    text: `median ${median.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms (${String(times.length)})`,
  }
}

function notGated(ms: number): void {
  console.log(`not gated: the ${String(ms)} ms are those of a GPU`)
  test.info().annotations.push({
    type: 'backend',
    description: 'SwiftShader: no GPU found (or VOXSTRATA_PERF_BACKEND=swiftshader), not gated',
  })
}

async function open3d(page: Page, base: string, store: string, query = ''): Promise<void> {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(String(error)))
  await page.goto(`${base}/?result=${encodeURIComponent(store)}&view=3d${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:/, { timeout: 180_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  expect(errors).toEqual([])
}

/** The extractions of lines dispatched on the page (contour-pass.ts `contourExtractions`). */
function extractions(page: Page): Promise<{ surface: number; cut: number }> {
  return page.evaluate(async () => {
    const path = '/src/gpu3d/contour-pass.ts'
    const module = (await import(path)) as typeof import('../src/gpu3d/contour-pass')
    return module.contourExtractions()
  })
}

/** The frames' times of a turn by the arrow key, one step per animation frame, ms. */
async function turn(page: Page): Promise<number[]> {
  const cam = await page.locator('.view-panels').getAttribute('data-cam')
  const frames = await page.evaluate(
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
  await expect(page.locator('.view-panels')).not.toHaveAttribute('data-cam', cam ?? '')
  return frames
}

/** Moves the clip plane by the slider `MOVES` times: each from its input to its frame, ms. */
function moveClip(page: Page): Promise<number[]> {
  return page.evaluate(
    async ({ moves, side }) => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!viewer || !slider) throw new Error('no viewer')
      const out: number[] = []
      for (let k = 0; k < moves; k++) {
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

test('turning and moving the clip of 10^6 tets with the pressure lines', async ({ baseURL }) => {
  test.setTimeout(600_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  const what = `${String(6 * MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'})`
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${server.url}box/result.zarr`)
    // without the lines, beside
    console.log(`turning ${what} without the pressure lines: ${summary(await turn(page)).text}`)
    // the lines turned on: to their first frame
    const box = page.locator('.mesh-view3d')
    const start = Date.now()
    await page.getByRole('checkbox', { name: 'Pressure lines' }).check()
    await expect(box).toHaveAttribute('data-plines', 'on', { timeout: 60_000 })
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    console.log(
      `the pressure lines on, to their first frame, on ${what}: ${String(Date.now() - start)} ms`,
    )
    const before = await extractions(page)
    const turning = await quiet.measure(() => turn(page))
    const turned = summary(turning.value)
    console.log(`turning ${what} with the pressure lines: ${turned.text}; ${turning.others}`)
    // a turn extracts nothing
    expect(await extractions(page)).toEqual(before)
    if (hardware) expect(turned.median, gateMessage(turning)).toBeLessThan(TURN_GATE_MS)
    else notGated(TURN_GATE_MS)
    const moving = await quiet.measure(() => moveClip(page))
    const moved = summary(moving.value)
    console.log(`clip move on ${what} with the pressure lines: ${moved.text}; ${moving.others}`)
    const after = await extractions(page)
    expect(after.cut - before.cut).toBeGreaterThanOrEqual(MOVES)
    expect(after.surface).toBe(before.surface)
    if (hardware) expect(moved.median, gateMessage(moving)).toBeLessThan(CLIP_GATE_MS)
    else notGated(CLIP_GATE_MS)
  } finally {
    await browser.close()
  }
})

test('turning the seven lobules with plines=1 < 16 ms per frame', async ({ baseURL }) => {
  test.skip(
    !existsSync(LOBULES7),
    `no store of the seven lobules at ${LOBULES7} (VOXSTRATA_PERF_LOBULES7): ` +
      'voxstrata run testdata/studies/lobules3d/perfusion.study.json',
  )
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const lobules = await serve(dirname(LOBULES7))
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${lobules.url}${basename(LOBULES7)}`, '&plines=1')
    const flow = await page.getByRole('checkbox', { name: 'Pressure lines' }).count()
    const turned = await quiet.measure(() => turn(page))
    const { median, text } = summary(turned.value)
    console.log(
      `turning the seven lobules with plines=1 (${flow ? 'with' : 'without'} a perfusion, ` +
        `${adapter ?? 'no adapter'}): ${text}; ${turned.others}`,
    )
    if (hardware) expect(median, gateMessage(turned)).toBeLessThan(TURN_GATE_MS)
    else notGated(TURN_GATE_MS)
  } finally {
    await browser.close()
    await lobules.close()
  }
})
