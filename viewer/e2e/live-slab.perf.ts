// The timing gate of the live page's 3D slab (local only: `npm run e2e:perf`, which
// scripts/check.sh runs and the CI viewer job does not): its first frame, from Run to the output
// time 0 drawn on its slice, within 60 s: the mesh (Mmg's mmg3d in wasm), the flow and the setup
// of 32,035 tetrahedra in the browser build, and the slice drawn. On the machine's GPU (WebGPU on
// Vulkan) where Chromium finds one; on SwiftShader (no GPU, or `SLIDESIM_PERF_BACKEND=swiftshader`)
// the time is printed and not gated, as e2e/live.spec.ts records it in CI. The bundle of
// scripts/wasm/bundle.sh is made here, where the browser build exists. 2 kernel workers, for the
// CPU rules (docs/development.md).
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium, expect, test, type Browser } from '@playwright/test'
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
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return undefined
    const { vendor, architecture } = adapter.info
    return { vendor, architecture, fallback: adapter.info.isFallbackAdapter }
  })
  await page.close()
  if (!info) return undefined
  return `${info.vendor} ${info.architecture}${info.fallback ? ' (fallback)' : ''}`
}

test('the_first_frame_of_the_slab_within_60_s', async () => {
  test.setTimeout(240_000)
  const forced = process.env.SLIDESIM_PERF_BACKEND === 'swiftshader'
  let browser = await chromium.launch({ args: forced ? SWIFTSHADER : HARDWARE })
  let adapter = await adapterOf(browser)
  const hardware = !forced && adapter !== undefined && !/swiftshader|fallback/.test(adapter)
  if (!forced && !hardware) {
    await browser.close()
    browser = await chromium.launch({ args: SWIFTSHADER })
    adapter = await adapterOf(browser)
  }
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
    await stopIfRunning(page)
    expect(errors).toEqual([])
    if (hardware) expect(ms).toBeLessThanOrEqual(GATE_MS)
    await context.close()
  } finally {
    await browser.close()
  }
})
