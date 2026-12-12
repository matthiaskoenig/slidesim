// The timing gate of the vessel trees in the 3D view (local only: `npm run e2e:perf`, as
// view3d.perf.ts; on SwiftShader the numbers are printed and not gated): turning a box of
// 384,000 tetrahedra (n = 40, about the seven lobules' 451,779) with 10^4 segments of vessel
// trees (`fixtureTrees`) in the viewer's page, a frame within 16 ms (the gate of turning the
// seven lobules), the median of 60 frames of a turn by the arrow key after 10 which warm it up,
// each timed from the start of its work to the GPU having done it (`renderer3dStats().frameMs`):
// the tissue opaque (the caps on the cut face) and see-through at 35 % (every tube in the box
// seen), the vessels opaque and see-through at 50 %, from the default view and from near the
// middle of the trees (their tubes filling the canvas). The volume mode with the trees, and the
// box without them: printed. Each measured on a GPU the other processes leave alone (gpu-share.ts).
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { fixtureBox3d, fixtureTrees } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'
import { gateMessage, QuietGpu } from './gpu-share'

const FRAMES = 60
const WARM = 10
const TURN_GATE_MS = 16
const SEGMENTS = 10_000
const N = 40
/** A camera near the middle of the trees (orbit.ts `formatOrbit`): their tubes fill the canvas. */
const NEAR = '300,300,300,-45,30,160'

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(300_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-perf-vessels-'))
  await fixtureBox3d(join(dir, 'box'), {
    n: N,
    times: [0],
    written: 1,
    vessels: fixtureTrees(SEGMENTS),
  })
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** The median and the 95th percentile of `times`, ms, as text. */
function summary(times: number[]): { median: number; text: string } {
  const sorted = [...times].sort((a, b) => a - b)
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))] ?? NaN
  const median = at(0.5)
  return {
    median,
    text: `median ${median.toFixed(1)} ms, p95 ${at(0.95).toFixed(1)} ms (${String(times.length)})`,
  }
}

/** Turns the first panel by the arrow key, a step per animation frame; the frames' times, ms. */
async function turn(page: Page): Promise<number[]> {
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

test(`turning ${String(N ** 3 * 6)} tets with 10^4 vessel segments < 16 ms per frame`, async ({
  baseURL,
}) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    // without the trees first: the tissue's own time, printed
    for (const [tissue, vop, mode, zoom] of [
      ['1', 'none', 'cutaway', false],
      ['1', '', 'cutaway', false],
      ['0.35', '', 'cutaway', false],
      ['0.35', '0.5', 'cutaway', false],
      // near the middle of the trees, the clip off: tubes fill the canvas
      ['0.35', '', 'cutaway', true],
      ['0.35', '0.5', 'cutaway', true],
      ['1', '', 'volume', false],
    ] as const) {
      const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
      const errors: string[] = []
      page.on('pageerror', (error) => errors.push(String(error)))
      const store = `${server.url}box/result.zarr`
      const vessels =
        (vop === 'none' ? '&trees=none' : vop ? `&vop=${vop}` : '') +
        (zoom ? `&clip=off&cam=${NEAR}` : '')
      await page.goto(`${base}/?result=${encodeURIComponent(store)}&view=3d&mode=${mode}${vessels}`)
      const viewer = page.locator('.viewer')
      await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:/, { timeout: 180_000 })
      await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
      await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-mode', mode, {
        timeout: 60_000,
      })
      await page.getByLabel('Tissue opacity').fill(tissue)
      await expect(page.locator('.mesh-view3d')).toHaveAttribute(
        'data-look',
        new RegExp(` opacity:${tissue} `),
      )
      const turned = await quiet.measure(() => turn(page))
      const { median, text } = summary(turned.value)
      const what = `tissue ${tissue}, vessels ${vop || '1'}, ${mode}${zoom ? ', near' : ''}`
      const gated = mode === 'cutaway' && vop !== 'none'
      console.log(
        `turning with 10^4 vessel segments (${what}; ${adapter ?? 'no adapter'}): ${text}; ` +
          turned.others,
      )
      expect(errors).toEqual([])
      if (gated) {
        if (hardware) expect(median, gateMessage(turned, what)).toBeLessThan(TURN_GATE_MS)
        else console.log(`not gated: the ${String(TURN_GATE_MS)} ms are those of a GPU`)
      }
      await page.close()
    }
  } finally {
    await browser.close()
  }
})
