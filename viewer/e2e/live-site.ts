// The live page's site for the end-to-end tests (e2e/live.spec.ts) and the timing gate of the
// slab (e2e/live-slab.perf.ts): the bundle of scripts/wasm/bundle.sh, the page in demo/lobule/
// as on the documentation's site, and the first frame of the 3D slab.
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, type Page } from '@playwright/test'

export const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')

/** What bundle.sh copies of the browser build (scripts/wasm/build.sh makes them). */
const BROWSER_BUILD = [
  'target/wasm/voxstrata.wasm',
  'target/wasm/artifacts.env',
  'deps/install/sbmlsim-js/compiler.wasm',
  'deps/install/sbmlsim-js/mathlib.wasm',
  'wasm/js/sbmlsim-core/compile.mjs',
  'wasm/js/sbmlsim-core/kernel.mjs',
].map((path) => join(REPO, path))

/** Whether the browser build exists, which the bundle needs. */
export const HAS_BROWSER_BUILD = BROWSER_BUILD.every((file) => existsSync(file))

/** The longest the bundle may take. */
export const BUNDLE_MS = 180_000

/** The path of the live page in the site, below the site's URL. */
export const LIVE_PAGE = 'demo/lobule/index.html'

/**
 * Runs scripts/wasm/bundle.sh into the site `site` (the page in demo/lobule/, as on the
 * documentation's site). At the time limit it gets TERM: it runs in a process group of its own
 * (scripts/lib/proc.sh), whose cleanup ends the build with it, and it would end with this process
 * too.
 */
export async function bundleSite(site: string): Promise<void> {
  const child = spawn(join(REPO, 'scripts/wasm/bundle.sh'), [site], {
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  let output = ''
  child.stdout.on('data', (chunk: Buffer) => (output += chunk.toString()))
  child.stderr.on('data', (chunk: Buffer) => (output += chunk.toString()))
  const timer = setTimeout(() => child.kill('SIGTERM'), BUNDLE_MS)
  const [code, signal] = await new Promise<[number | null, NodeJS.Signals | null]>((done) => {
    child.on('close', (c, s) => {
      done([c, s])
    })
  })
  clearTimeout(timer)
  if (code !== 0) {
    throw new Error(`bundle.sh failed (${String(code ?? signal)}):\n${output}`)
  }
}

/**
 * Runs the slab on `page`, the live page opened with `?scene=slab3d`, for `minutes`, and waits
 * for its first frame (the output time 0) to be drawn in the 3D view, cut at its slice, as the
 * live page opens a slab: the milliseconds from Run to that frame on the screen, which take the
 * mesh, the flow and the setup in the browser build.
 */
export async function slabFirstFrame(page: Page, minutes: number): Promise<number> {
  await expect(page.locator('#scene-slab3d')).toBeChecked()
  await page.locator('#minutes').fill(String(minutes))
  const viewer = page.locator('.viewer')
  const ms = await page.evaluate(async () => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    const run = root?.querySelector<HTMLButtonElement>('#run')
    if (!root || !run) throw new Error('no live panel')
    const drawn = new Promise<void>((done) => {
      const check = () => {
        const at = root.querySelector('.viewer')?.getAttribute('data-drawn') ?? ''
        if (/@0(\s|$)/.test(at)) {
          observer.disconnect()
          done()
        }
      }
      const observer = new MutationObserver(check)
      observer.observe(root, { attributes: true, subtree: true, attributeFilter: ['data-drawn'] })
    })
    const start = performance.now()
    run.click()
    await drawn
    return performance.now() - start
  })
  await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:z:/)
  return ms
}

/**
 * Stops the run of `page` if it still runs: the check and the click in one task of the page, so
 * that a run which ends meanwhile (Stop disabled) is no wait. Whether it stopped one.
 */
export function stopIfRunning(page: Page): Promise<boolean> {
  return page.evaluate(() => {
    const stop = document
      .querySelector('voxstrata-viewer')
      ?.shadowRoot?.querySelector<HTMLButtonElement>('#stop')
    if (!stop || stop.disabled) return false
    stop.click()
    return true
  })
}
