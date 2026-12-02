// The local gates of the live page's 3D slabs (`npm run e2e:perf`, which scripts/check.sh runs and
// the CI viewer job does not). The default slab's first frame, from Run to the output time 0 drawn
// on its slice, within 60 s: the mesh (Mmg's mmg3d in wasm), the flow and the setup of 32,035
// tetrahedra in the browser build, and the slice drawn. The 150 µm slab (63,974 tetrahedra) run to
// its end in Chromium and in Firefox, its wasm memory past 2 GiB and within the 4 GiB of wasm32:
// its wall time and its peak memory printed, its last frame on its slice saved as a screenshot
// (`tall-slab-<browser>.png` in the test's output directory); `SLIDESIM_PERF_TALL_MINUTES` sets
// its simulated minutes (default 2). Chromium on the machine's GPU (WebGPU on Vulkan) where it
// finds one; on SwiftShader (no GPU, or `SLIDESIM_PERF_BACKEND=swiftshader`) the first frame's time
// is printed and not gated, as e2e/live.spec.ts records it in CI. Firefox is Playwright's (`npx
// playwright install firefox`), without it its run is skipped. The bundle of scripts/wasm/bundle.sh
// is made here, where the browser build exists. 2 kernel workers, for the CPU rules
// (docs/development.md).
import { existsSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium, expect, firefox, test, type Browser, type TestInfo } from '@playwright/test'
import { SLABS } from '../src/live/study'
import { serve, type Served } from '../scripts/serve'
import {
  BUNDLE_MS,
  bundleSite,
  HAS_BROWSER_BUILD,
  LIVE_PAGE,
  slabFirstFrame,
  stopIfRunning,
} from './live-site'

const GATE_MS = 60_000

/** The simulated minutes of the 150 µm slab's runs. */
const TALL_MINUTES = Number(process.env.SLIDESIM_PERF_TALL_MINUTES ?? '2')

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

test.skip(!HAS_BROWSER_BUILD, 'no browser build of slidesim: scripts/wasm/build.sh')

let dir: string
let served: Served

test.beforeAll(async () => {
  test.setTimeout(BUNDLE_MS + 30_000)
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-live-perf-'))
  await bundleSite(dir)
  served = await serve(dir)
})

test.afterAll(async () => {
  await served.close()
  await rm(dir, { recursive: true, force: true })
})

/** The adapter of a browser's WebGPU on the live page: `vendor architecture`, `(fallback)`. */
async function adapterOf(browser: Browser): Promise<string | undefined> {
  const page = await browser.newPage()
  await page.goto(`${served.url}${LIVE_PAGE}?coi=0`)
  const info = await page.evaluate(async () => {
    // Firefox without WebGPU has no navigator.gpu
    if (!('gpu' in navigator)) return undefined
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return undefined
    const { vendor, architecture } = adapter.info
    return { vendor, architecture, fallback: adapter.info.isFallbackAdapter }
  })
  await page.close()
  if (!info) return undefined
  return `${info.vendor} ${info.architecture}${info.fallback ? ' (fallback)' : ''}`
}

/**
 * Chromium on the machine's GPU where it finds one, else on SwiftShader (and always with
 * `SLIDESIM_PERF_BACKEND=swiftshader`): the browser, its adapter and whether that is the GPU.
 */
async function launchChromium(): Promise<{
  browser: Browser
  adapter: string | undefined
  hardware: boolean
}> {
  const forced = process.env.SLIDESIM_PERF_BACKEND === 'swiftshader'
  let browser = await chromium.launch({ args: forced ? SWIFTSHADER : HARDWARE })
  let adapter = await adapterOf(browser)
  const hardware = !forced && adapter !== undefined && !/swiftshader|fallback/.test(adapter)
  if (!forced && !hardware) {
    await browser.close()
    browser = await chromium.launch({ args: SWIFTSHADER })
    adapter = await adapterOf(browser)
  }
  return { browser, adapter, hardware }
}

test('the_first_frame_of_the_slab_within_60_s', async () => {
  test.setTimeout(240_000)
  const { browser, adapter, hardware } = await launchChromium()
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } })
    const page = await context.newPage()
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(String(error)))
    await page.goto(`${served.url}${LIVE_PAGE}?workers=2&scene=slab3d`)
    await expect(page.locator('#run')).toBeEnabled({ timeout: 60_000 })
    // 30 min, as the page's default: the run goes on after its first frame, and stops here
    const ms = await slabFirstFrame(page, 30)
    console.log(
      `first frame of the slab (${adapter ?? 'no adapter'}): ${(ms / 1000).toFixed(1)} s` +
        (hardware ? `, gate ${String(GATE_MS / 1000)} s` : ', not gated'),
    )
    // the 30 min run still goes on at its first frame: it is stopped here (a Stop not found fails)
    expect(await stopIfRunning(page)).toBe(true)
    expect(errors).toEqual([])
    if (hardware) expect(ms).toBeLessThanOrEqual(GATE_MS)
    await context.close()
  } finally {
    await browser.close()
  }
})

/**
 * Runs the 150 µm slab for `TALL_MINUTES` on the live page in `browser` (`name`, `adapter` its
 * WebGPU) to its end, at 1280 × 900 in the light scheme: done without an error, its peak wasm
 * memory past 2 GiB and within 4 GiB, its last frame on the slice at mid-height (without WebGPU
 * the viewer's note why it shows none), the page saved as `tall-slab-<name>.png`, the wall time
 * from Run and the peak printed.
 */
async function runTallSlab(
  browser: Browser,
  name: string,
  adapter: string | undefined,
  info: TestInfo,
): Promise<void> {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    colorScheme: 'light',
  })
  try {
    const page = await context.newPage()
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(String(error)))
    await page.goto(`${served.url}${LIVE_PAGE}?workers=2&scene=slab3d150`)
    await expect(page.locator('#run')).toBeEnabled({ timeout: 60_000 })
    await expect(page.locator('#scene-slab3d150')).toBeChecked()
    await page.locator('#minutes').fill(String(TALL_MINUTES))
    const start = Date.now()
    await page.locator('#run').click()
    await page.waitForFunction(
      () => {
        const viewer = document.querySelector('slidesim-viewer') as HTMLElement & {
          liveRun: { done: boolean }
        }
        return viewer.liveRun.done || viewer.shadowRoot?.querySelector('#error') != null
      },
      null,
      { timeout: info.timeout, polling: 1000 },
    )
    const seconds = (Date.now() - start) / 1000
    await expect(page.locator('#error')).toHaveCount(0)
    await expect(page.locator('#status')).toHaveText(/^Done: /)
    const memory = await page.evaluate(
      () =>
        (document.querySelector('slidesim-viewer') as unknown as { liveRun: { memory: number } })
          .liveRun.memory,
    )
    const height = SLABS.slab3d150.scene.mesh.axial.height_um
    if (adapter === undefined) {
      // no WebGPU (Firefox on Linux): the run went on, the viewer says why it shows nothing
      await expect(page.locator('.result-note')).toContainText('WebGPU is not available')
    } else {
      const viewer = page.locator('.viewer')
      await expect(viewer).toHaveAttribute('data-drawn-slice', `z:${String(height / 2)}`)
      const last = new RegExp(`@${String(TALL_MINUTES)}(\\s|$)`)
      await expect(viewer).toHaveAttribute('data-drawn', last)
    }
    await page.screenshot({ path: info.outputPath(`tall-slab-${name}.png`) })
    console.log(
      `the 150 µm slab in ${name} (${adapter ?? 'no WebGPU adapter'}): ${String(TALL_MINUTES)} ` +
        `min in ${seconds.toFixed(0)} s, peak wasm memory ${String(memory)} bytes ` +
        `(${(memory / 2 ** 20).toFixed(1)} MiB)`,
    )
    expect(memory).toBeGreaterThan(2 ** 31)
    expect(memory).toBeLessThanOrEqual(2 ** 32)
    expect(errors).toEqual([])
  } finally {
    await context.close()
  }
}

test('the_tall_slab_runs_in_chromium', async () => {
  const info = test.info()
  test.setTimeout(300_000 + TALL_MINUTES * 60_000)
  const { browser, adapter } = await launchChromium()
  try {
    await runTallSlab(browser, 'chromium', adapter, info)
  } finally {
    await browser.close()
  }
})

test('the_tall_slab_runs_in_firefox', async () => {
  const info = test.info()
  test.skip(!existsSync(firefox.executablePath()), 'no Firefox: npx playwright install firefox')
  test.setTimeout(300_000 + TALL_MINUTES * 60_000)
  const browser = await firefox.launch()
  try {
    await runTallSlab(browser, 'firefox', await adapterOf(browser), info)
  } finally {
    await browser.close()
  }
})
