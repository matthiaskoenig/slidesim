// The timing gate of the 3D slice (local only: `npm run e2e:perf`, which scripts/check.sh runs
// and the CI viewer job does not): a slider move on 10^6 tetrahedra (the Kuhn box of the 3D
// fixture, n = 55: 998,250) drawn by the viewer's page within 100 ms, from the input to the frame
// on the screen. On the machine's GPU (WebGPU on Vulkan) where Chromium finds one; else on
// SwiftShader (`SLIDESIM_PERF_BACKEND=swiftshader` takes it anyway), which runs the slice and
// draws the edges of the cut on the CPU, several times beyond the gate (about 300 ms on 19 cores,
// the edges two thirds of it): there the numbers are printed and not gated. The adapter and the
// numbers are printed either way.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium, expect, test, type Browser } from '@playwright/test'
import { fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'

const N = 55
/** The slider moves measured, and the gate on their median, ms. */
const MOVES = 21
const GATE_MS = 100

const HARDWARE = [
  '--enable-unsafe-webgpu',
  '--enable-features=Vulkan',
  '--use-angle=vulkan',
  '--ignore-gpu-blocklist',
]
const SWIFTSHADER = [
  '--enable-unsafe-webgpu',
  '--use-webgpu-adapter=swiftshader',
  '--use-angle=swiftshader',
  '--enable-features=Vulkan',
  '--use-vulkan=swiftshader',
]

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(300_000)
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-perf-'))
  await fixtureBox3d(join(dir, 'box'), { n: N, times: [0], written: 1 })
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** The adapter of a browser's WebGPU: `vendor architecture`, `fallback` when it is one. */
async function adapterOf(browser: Browser, baseURL: string): Promise<string | undefined> {
  const page = await browser.newPage()
  await page.goto(`${baseURL}/e2e/harness/slice.html`)
  const info = await page.evaluate(async () => {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return undefined
    const { vendor, architecture } = adapter.info
    return { vendor, architecture, fallback: adapter.info.isFallbackAdapter }
  })
  await page.close()
  if (!info) return undefined
  return `${info.vendor} ${info.architecture}${info.fallback ? ' (fallback)' : ''}`
}

test('a_slider_move_on_a_million_tetrahedra_within_100_ms', async ({ baseURL }) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  // the machine's GPU, else SwiftShader
  const forced = process.env.SLIDESIM_PERF_BACKEND === 'swiftshader'
  let browser = await chromium.launch({ args: forced ? SWIFTSHADER : HARDWARE })
  let adapter = await adapterOf(browser, base)
  if (!forced && (!adapter || /swiftshader|fallback/.test(adapter))) {
    await browser.close()
    browser = await chromium.launch({ args: SWIFTSHADER })
    adapter = await adapterOf(browser, base)
  }
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(String(error)))
    const store = `${server.url}box/result.zarr`
    await page.goto(`${base}/?result=${encodeURIComponent(store)}`)
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-drawn-slice', 'z:300', { timeout: 120_000 })
    await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
    // each move: the slider set, its input event, until the frame of the new plane is drawn
    const times = await page.evaluate(async (moves) => {
      const root = document.querySelector('slidesim-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!viewer || !slider) throw new Error('no viewer')
      const out: number[] = []
      for (let k = 0; k < moves; k++) {
        // from 1 % to 99 % of 600 um, between the layers of vertices, to 0.1 um
        const position = Math.round((6 + (588 * k) / (moves - 1) + 0.37) * 10) / 10
        const expected = `z:${String(position)}`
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
    }, MOVES)
    const sorted = [...times].sort((a, b) => a - b)
    const median = sorted[Math.floor(sorted.length / 2)] ?? NaN
    const p90 = sorted[Math.floor(0.9 * (sorted.length - 1))] ?? NaN
    const all = times.map((t) => t.toFixed(1)).join(' ')
    console.log(
      `slider move on ${String(6 * N ** 3)} tetrahedra (${adapter ?? 'no adapter'}): ` +
        `median ${median.toFixed(1)} ms, p90 ${p90.toFixed(1)} ms, all ${all}`,
    )
    expect(errors).toEqual([])
    if (adapter && !/swiftshader|fallback/.test(adapter)) expect(median).toBeLessThan(GATE_MS)
    else console.log(`not gated: the ${String(GATE_MS)} ms are those of a GPU`)
  } finally {
    await browser.close()
  }
})
