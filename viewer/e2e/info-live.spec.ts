// The fixed properties, the totals and the run information of a live run, the lobule demo
// (docs/demo/lobule) in Chromium on the bundle of scripts/wasm/bundle.sh: the properties with the
// mesh (variables as soon as the run has its mesh), the totals with each frame (the lines grow as
// the times arrive), the run information with the end (the About panel appears then); in the 2D
// lobule and in the 3D slab. At most 2 kernel workers, by `?workers=N`, for the CPU rules
// (docs/development.md).
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Browser, type Page } from '@playwright/test'
import { serve, type Served } from '../scripts/serve'
import { BUNDLE_MS, bundleSite, HAS_BROWSER_BUILD, LIVE_PAGE, slabFirstFrame } from './live-site'

test.skip(!HAS_BROWSER_BUILD, 'no browser build of voxstrata: scripts/wasm/build.sh')
test.describe.configure({ timeout: 300_000 })

let dir: string | undefined
let served: Served | undefined

test.beforeAll(async () => {
  test.setTimeout(BUNDLE_MS + 30_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-info-live-'))
  await bundleSite(dir)
  served = await serve(dir)
})

test.afterAll(async () => {
  await served?.close()
  if (dir) await rm(dir, { recursive: true, force: true })
})

const contexts: { close(): Promise<void> }[] = []
test.afterEach(async () => {
  await Promise.all(contexts.splice(0).map((context) => context.close()))
})

/**
 * The live page at `?<query>` in a context of its own, once Run is enabled, with its console
 * errors, page errors and failed responses.
 */
async function openLive(
  browser: Browser,
  query: string,
): Promise<{ page: Page; errors: string[] }> {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } })
  contexts.push(context)
  const page = await context.newPage()
  const errors: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('response', (response) => {
    if (response.status() >= 400) errors.push(`${String(response.status())} ${response.url()}`)
  })
  await page.goto(`${served?.url ?? ''}${LIVE_PAGE}?${query}`)
  await expect(page.locator('#run')).toBeEnabled({ timeout: 60_000 })
  return { page, errors }
}

/**
 * Records, from now on, each number of points of the line `name` of the Totals plot as the page
 * draws it; `counts()` gives them in the order seen, each once.
 */
async function recordPoints(page: Page, name: string): Promise<() => Promise<number[]>> {
  await page.evaluate((total) => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    if (!root) throw new Error('no viewer')
    const seen: number[] = []
    const look = () => {
      const n = root.querySelectorAll(`.totals-plot .line[data-total="${total}"] .point`).length
      if (seen.at(-1) !== n) seen.push(n)
    }
    new MutationObserver(look).observe(root, { childList: true, subtree: true, attributes: true })
    ;(window as unknown as { seenPoints: number[] }).seenPoints = seen
  }, name)
  return () => page.evaluate(() => (window as unknown as { seenPoints: number[] }).seenPoints)
}

/** Waits until the run of `page` is done. */
async function done(page: Page): Promise<void> {
  await page.waitForFunction(
    () => {
      const viewer = document.querySelector('voxstrata-viewer') as HTMLElement & {
        liveRun: { done: boolean }
      }
      return viewer.liveRun.done || viewer.shadowRoot?.querySelector('#error') != null
    },
    null,
    { timeout: 240_000, polling: 250 },
  )
  await expect(page.locator('#error')).toBeHidden()
}

/** The About panel of a finished run in the browser: one process, its end, its phases. */
async function expectRunInformation(page: Page): Promise<void> {
  const about = page.locator('.about')
  await expect(about).toHaveCount(1)
  await about.getByText('About this run').click()
  await expect(about.locator('dd[data-fact="Processes"]')).toHaveText('1')
  await expect(about.locator('dd[data-fact="PETSc options"]')).toHaveText('none')
  await expect(about.locator('dd[data-fact="Finished"]')).toHaveText(
    /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC$/,
  )
  await expect(about.locator('.phases th')).not.toHaveCount(0)
  await about.locator('details[data-json="study"] summary').click()
  const study = JSON.parse(
    (await about.locator('details[data-json="study"] pre').textContent()) ?? '',
  ) as {
    version?: string
  }
  expect(study.version).toBe('study/1')
}

test('live_2d_run_has_its_properties_totals_and_run_information', async ({ browser }) => {
  const { page, errors } = await openLive(browser, 'workers=2')
  const counts = await recordPoints(page, 'S.amount')
  await page.locator('#minutes').fill('5')
  await page.locator('#run').click()
  // the properties with the mesh: variables of their own group
  const variable = page.getByLabel('Variable of panel 1')
  await expect(
    variable.locator('optgroup[label="Properties"] option[value="property:mesh.volume"]'),
  ).toHaveText('element area (µm²)', { timeout: 120_000 })
  await expect(variable.locator('option[value="property:zonation"]')).toHaveCount(1)
  // no run information before the end
  await expect(page.locator('.about')).toHaveCount(0)
  await done(page)
  // the totals of the 6 output times, the line grown frame by frame
  const line = page.locator('.totals-plot .line[data-total="S.amount"]')
  await expect(line.locator('.point')).toHaveCount(6)
  const seen = (await counts()).filter((n) => n > 0)
  expect(seen.at(-1)).toBe(6)
  expect(seen.length, `the points seen: ${seen.join(', ')}`).toBeGreaterThan(2)
  const values = await line
    .locator('.point')
    .evaluateAll((all) => all.map((p) => Number(p.getAttribute('data-value'))))
  expect(values.every((v) => Number.isFinite(v) && v > 0)).toBe(true)
  // in mol per µm of the lobule's thickness, as the panel's totals: the amount of S at the last
  // time, the time shown, in the same words in both
  await expect(page.locator('.totals-plot .lane-name').first()).toHaveText(
    /^Amounts \([afpnµm]?mol\/µm\)$/,
  )
  const plotted = await page
    .locator('.totals-plot .total-entry[data-total="S.amount"] .total-value')
    .textContent()
  await expect(page.locator('#totals dd').first()).toHaveText(plotted ?? '')
  expect(plotted).toMatch(/mol\/µm$/)
  await expectRunInformation(page)
  // the zonation drawn: the same at every time
  await variable.selectOption('property:zonation')
  await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'property:zonation')
  await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
  expect(errors, 'no console errors').toEqual([])
})

test('live_slab_has_its_properties_totals_and_run_information', async ({ browser }) => {
  const { page, errors } = await openLive(browser, 'workers=2&scene=slab3d')
  await slabFirstFrame(page, 1)
  const variable = page.getByLabel('Variable of panel 1')
  await expect(variable.locator('option[value="property:mesh.volume"]')).toHaveText(
    'element volume (µm³)',
  )
  await expect(page.locator('.totals-plot .line[data-total="S.amount"] .point')).not.toHaveCount(0)
  await done(page)
  // the 2 output times of 1 min
  await expect(page.locator('.totals-plot .line[data-total="S.amount"] .point')).toHaveCount(2)
  await expect(page.locator('.totals-plot .lane-name').first()).toHaveText(
    /^Amounts \([afpnµm]?mol\)$/,
  )
  const plotted = await page
    .locator('.totals-plot .total-entry[data-total="S.amount"] .total-value')
    .textContent()
  await expect(page.locator('#totals dd').first()).toHaveText(plotted ?? '')
  await expectRunInformation(page)
  await expect(page.locator('.about dd[data-fact="Scene"]')).toHaveText(/3D\)$/)
  expect(errors, 'no console errors').toEqual([])
})
