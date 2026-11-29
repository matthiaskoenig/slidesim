// The viewer's page of the site (docs/viewer/app) in Chromium, as scripts/viewer/bundle.sh
// assembles it and GitHub Pages serves it, with a synthetic store as its example (the docs
// workflow bundles a run of slidesim): it opens its example by default, the store and the slide
// of its URL parameters otherwise, takes the colour scheme of the documentation's palette, and
// holds at 390 px without horizontal scroll.
import { spawn } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, test, type Page } from '@playwright/test'
import { fixtureGrid, writeFixtureResult } from '../scripts/fixture-result'
import { SLIDE_UM_PER_PX, smallSlide, writeFixtureSlide } from '../scripts/fixture-slide'
import { serve, type Served } from '../scripts/serve'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')

/** The longest the bundle may take (a build of the viewer). */
const BUNDLE_MS = 120_000

/** The output times of the example, and of the other store, s. */
const EXAMPLE_TIMES = [0, 60, 120, 180]
const OTHER_TIMES = [0, 600]

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(BUNDLE_MS + 60_000)
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-site-'))
  const grid = fixtureGrid()
  const example = await writeFixtureResult(join(dir, 'example'), {
    ...grid,
    times: EXAMPLE_TIMES,
    written: EXAMPLE_TIMES.length,
  })
  await bundle(join(dir, 'site/viewer/app'), example)
  await writeFixtureResult(join(dir, 'site/stores/other'), {
    ...grid,
    times: OTHER_TIMES,
    written: OTHER_TIMES.length,
  })
  // a scene in the frame of the slide `small` (Zarr v3: no probe of a missing zarr.json)
  const S = SLIDE_UM_PER_PX
  await writeFixtureResult(join(dir, 'site/stores/small'), {
    vertices: Float64Array.from([0, 0, 1024 * S, 0, 1024 * S, 1024 * S, 0, 1024 * S]),
    triangles: Uint32Array.from([0, 1, 2, 0, 2, 3]),
    times: [0],
    written: 1,
    field: () => Float64Array.from([0, 1, 2, 3]),
    slide: { name: 'small', um_per_px: S },
  })
  await writeFixtureSlide(join(dir, 'site/slides'), 'small.zarr', smallSlide('0.5'))
  server = await serve(join(dir, 'site'))
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/**
 * Runs scripts/viewer/bundle.sh into `out` with `store`. At the time limit it gets TERM: it runs
 * in a process group of its own (scripts/lib/proc.sh), whose cleanup ends the build with it.
 */
async function bundle(out: string, store: string): Promise<void> {
  const child = spawn(join(REPO, 'scripts/viewer/bundle.sh'), [out, store], {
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

// No console errors, page errors or failed responses in any test.
let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
  page.on('response', (response) => {
    if (response.status() >= 400) errors.push(`${String(response.status())} ${response.url()}`)
  })
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

/** Opens the viewer's page with `query` and waits for its first frame (field S at time 0). */
async function openPage(page: Page, query = ''): Promise<void> {
  await page.goto(`${server.url}viewer/app/${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0')
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

/** Whether the page has no horizontal scroll. */
function noScroll(page: Page): Promise<boolean> {
  return page.evaluate(
    () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
  )
}

test('site_page_opens_its_example', async ({ page }) => {
  await openPage(page)
  await expect(page).toHaveTitle('Viewer - slidesim')
  await expect(page.locator('body > header h1')).toHaveText('Viewer')
  await expect(page.getByRole('link', { name: 'about the viewer' })).toHaveAttribute('href', '../')
  await expect(page.locator('.head .status')).toHaveText(`${String(EXAMPLE_TIMES.length)} times`)
  // the example stays out of the URL: a link to the page is a link to whatever it shows first
  expect(new URL(page.url()).search).toBe('')
  // the viewer fills the page below its header, without scroll
  const viewer = await page.locator('slidesim-viewer').boundingBox()
  const header = await page.locator('body > header').boundingBox()
  expect(viewer && header && viewer.y).toBe(header && header.y + header.height)
  expect(viewer && viewer.y + viewer.height).toBe(page.viewportSize()?.height)
})

test('site_page_opens_the_store_and_slide_of_its_url', async ({ page }) => {
  await openPage(page, `?result=${encodeURIComponent('../../stores/other/result.zarr')}`)
  await expect(page.locator('.head .status')).toHaveText(`${String(OTHER_TIMES.length)} times`)
  const result = `${server.url}stores/small/result.zarr`
  const slide = `${server.url}slides/small.zarr`
  await openPage(page, `?${new URLSearchParams({ result, slide }).toString()}`)
  await expect(page.getByRole('checkbox', { name: 'Slide' })).toBeChecked()
  await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false', { timeout: 30_000 })
})

test('site_page_takes_the_palette_of_the_documentation', async ({ page }) => {
  // the documentation's toggle set to dark (its "slate") in a system scheme of light
  await page.emulateMedia({ colorScheme: 'light' })
  await page.addInitScript(() => {
    localStorage.setItem(
      '/slidesim/.__palette',
      JSON.stringify({ index: 2, color: { media: '', scheme: 'slate', primary: 'indigo' } }),
    )
  })
  await openPage(page)
  const surface = await page.evaluate(
    () => getComputedStyle(document.documentElement).backgroundColor,
  )
  expect(surface).toBe('rgb(20, 23, 28)')
})

for (const scheme of ['light', 'dark'] as const) {
  test.describe(`at 390 px, ${scheme}`, () => {
    test.use({ viewport: { width: 390, height: 844 }, colorScheme: scheme })

    test(`site_page_holds_at_390_px_${scheme}`, async ({ page }) => {
      await openPage(page)
      expect(await noScroll(page)).toBe(true)
      // the time bar plays through the example without moving the page's width
      await page.getByRole('slider', { name: 'Time' }).focus()
      await page.keyboard.press('End')
      await expect(page.locator('.viewer')).toHaveAttribute(
        'data-drawn',
        `field:S@${String(EXAMPLE_TIMES.length - 1)}`,
      )
      expect(await noScroll(page)).toBe(true)
    })
  })
}
