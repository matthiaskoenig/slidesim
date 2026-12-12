// The viewer's page of the site (docs/viewer/app) in Chromium, as scripts/viewer/bundle.sh
// assembles it and GitHub Pages serves it, with a synthetic store as its example (the docs
// workflow bundles a run of voxstrata): it opens its example by default, on S and P at the time
// its page names, the store and the slide of its URL parameters otherwise (at their first time,
// the slide's tiles drawn), takes the colour scheme of the
// documentation's palette (its own site's, also inside the element's shadow root, so in the
// built bundle), and holds at 390 px without horizontal scroll. The page of the 3D example
// (docs/viewer/app3d) opens its store in the 3D view, cut at mid-height, at the same time, and
// on the slice at mid-height one click (or `?view=2d`) away: the 3D fixture, or the store of
// `voxstrata run` of testdata/studies/lobules3d/viewer_example.study.json which
// VOXSTRATA_VIEWER_SITE3D_STORE names (its result.zarr), as the docs workflow bundles it. The page
// of the vessel tree example (docs/viewer/vessels) opens its store in the 3D view on SI at 300 s,
// cut across z through the terminal beads: the store of the release which
// VOXSTRATA_VIEWER_SITE_VESSELS_STORE names (its result.zarr), else a 3D fixture of its times and
// walls.
// The site is served under /voxstrata/, as GitHub Pages serves a project site.
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, test, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import { fixtureBox3d, fixtureGrid, writeFixtureResult } from '../scripts/fixture-result'
import { SLIDE_UM_PER_PX, writeFixtureSlide, type Rgb } from '../scripts/fixture-slide'
import { exampleProvenance, fixtureVoxel, type VoxelFixture } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { tagColour, tagNamesOf } from '../src/gpu/style'
import { box3 } from '../src/slice/plane'
import { openZarrResult } from '../src/source/zarr'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')

/** The longest a bundle may take (a build of the viewer). */
const BUNDLE_MS = 120_000

/** The environment variable which names a store of the 3D example for its page, else the 3D
 * fixture. */
const SITE3D_STORE_ENV = 'VOXSTRATA_VIEWER_SITE3D_STORE'

/** The environment variable which names the store of the vessel tree example for its page (the
 * result.zarr of the release asset the docs workflow downloads), else a 3D fixture standing in for
 * it, with its times and its walls. */
const VESSELS_STORE_ENV = 'VOXSTRATA_VIEWER_SITE_VESSELS_STORE'
/** The store of the voxel viewer's page (a result/5 store), as the docs workflow bundles it. */
const VOXEL_STORE_ENV = 'VOXSTRATA_VIEWER_SITE_VOXEL_STORE'
/** A directory of the runs the voxel viewer's page offers, `<name>/result.zarr` each (the stores
 * of the releases the docs workflow downloads), else the page's store standing in for each. */
const VOXEL_RUNS_ENV = 'VOXSTRATA_VIEWER_SITE_VOXEL_RUNS'
/** The runs of the releases the voxel viewer's page offers: the names of its links
 * `?store=<name>/result.zarr` but its own example's (`example`, the run of the docs workflow). */
const VOXEL_RUNS = [
  ...new Set(
    [
      ...readFileSync(join(REPO, 'docs/viewer/voxel/index.html'), 'utf8').matchAll(
        /href="\?store=([a-z0-9-]+)\/result\.zarr"/g,
      ),
    ].flatMap((m) => (m[1] && m[1] !== 'example' ? [m[1]] : [])),
  ),
]
/** The output times of the vessel tree example, s, and the walls of its block. */
const VESSELS_TIMES = [0, 5, 15, 30, 60, 120, 300]
const VESSELS_WALLS = ['A_terminal', 'P_terminal', 'V_terminal', 'block']
/** The plane of the page of the vessel tree example, z in um: through 12 of the 33 terminal
 * beads. */
const VESSELS_CUT = 10_500
/** The side of the fixture standing in for the store, um. */
const VESSELS_SIDE = 21_000

/** The output times of the example, and of the other store, s. */
const EXAMPLE_TIMES = [0, 480, 960, 1440]
/** The time (s) and the variables the pages open their example at (docs/viewer/app*). */
const EXAMPLE_TIME = 960
const EXAMPLE_VARS = ['S', 'P']
/** What the panels show of an example of `times` as it opens. */
function exampleDrawn(times: ArrayLike<number>): string {
  const t = Array.from(times).indexOf(EXAMPLE_TIME)
  if (t < 0) throw new Error(`the example has no output time ${String(EXAMPLE_TIME)} s`)
  return EXAMPLE_VARS.map((id) => `field:${id}@${String(t)}`).join(' ')
}
const OTHER_TIMES = [0, 600]

/** The one colour of the synthetic slide. */
const SLIDE_RGB: Rgb = [200, 60, 40]
/** The slide's level 0, px square, and the square of it (px) the store's mesh covers. */
const SLIDE_PX = 1024
const MESH_PX: [number, number] = [448, 576]

let dir: string
/** The folder GitHub Pages serves: the site under `voxstrata/`. */
let site: string
let server: Served
/** The site served as GitHub Pages serves it (`serve`'s `gzip`). */
let pages: Served

test.beforeAll(async () => {
  test.setTimeout(3 * BUNDLE_MS + 60_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-site-'))
  site = join(dir, 'pages/voxstrata')
  const grid = fixtureGrid()
  const example = await writeFixtureResult(join(dir, 'example'), {
    ...grid,
    times: EXAMPLE_TIMES,
    written: EXAMPLE_TIMES.length,
  })
  await bundle(join(site, 'viewer'), 'app', example)
  const example3d =
    process.env[SITE3D_STORE_ENV] ??
    (await fixtureBox3d(join(dir, 'example3d'), {
      n: 8,
      times: EXAMPLE_TIMES,
      written: EXAMPLE_TIMES.length,
    }))
  await bundle(join(site, 'viewer'), 'app3d', example3d)
  const vessels =
    process.env[VESSELS_STORE_ENV] ??
    (await fixtureBox3d(join(dir, 'vessels'), {
      n: 8,
      // a cube of the block's height and more, so that the page's plane cuts it
      side: VESSELS_SIDE,
      times: VESSELS_TIMES,
      written: VESSELS_TIMES.length,
      walls: VESSELS_WALLS.map((name, k) => ({ name, i: 2 * k + 1 })),
    }))
  await bundle(join(site, 'viewer'), 'vessels', vessels)
  const voxel =
    process.env[VOXEL_STORE_ENV] ??
    (await (async () => {
      const store = join(dir, 'voxel', 'result.zarr')
      const grid: VoxelFixture['grid'] = { minUm: [0, 0, 0], voxelUm: 1000, dims: [100, 100, 20] }
      await fixtureVoxel(store, {
        grid,
        // the record of the run, as every run of the engine writes it
        provenance: exampleProvenance(grid),
        times: [0, 60, 120],
        fields: [{ name: 'ged', levels: 2, value: (_l, t, x) => 0.001 * x * (t + 1), units: 'mM' }],
        // the vessels and the totals, as every run of the engine writes them
        vessels: {
          start: [0, 0, 0],
          end: [50_000, 50_000, 10_000],
          radius: [500],
          tree: [0],
          trees: ['A', 'P', 'V'],
          values: { ged: (t) => t },
        },
        totals: { time: [0, 60, 120], series: { 'ged.residual': [0, 0, 0] } },
      })
      return store
    })())
  const runs = process.env[VOXEL_RUNS_ENV]
  await bundle(
    join(site, 'viewer'),
    'voxel',
    voxel,
    VOXEL_RUNS.map((name) => `${name}=${runs ? join(runs, name, 'result.zarr') : voxel}`),
  )
  await writeFixtureResult(join(site, 'stores/other'), {
    ...grid,
    times: OTHER_TIMES,
    written: OTHER_TIMES.length,
  })
  // a scene on the middle of the slide `small`, which shows around it (Zarr v3: no probe of a
  // missing zarr.json)
  const S = SLIDE_UM_PER_PX
  const [a, b] = MESH_PX.map((px) => px * S) as [number, number]
  await writeFixtureResult(join(site, 'stores/small'), {
    vertices: Float64Array.from([a, a, b, a, b, b, a, b]),
    triangles: Uint32Array.from([0, 1, 2, 0, 2, 3]),
    times: [0],
    written: 1,
    field: () => Float64Array.from([0, 1, 2, 3]),
    slide: { name: 'small', um_per_px: S },
  })
  await writeFixtureSlide(join(site, 'slides'), 'small.zarr', {
    format: '0.5',
    shape: [SLIDE_PX, SLIDE_PX],
    levels: 3,
    tile: 256,
    um_per_px: S,
    name: 'small',
    pixel: () => SLIDE_RGB,
  })
  server = await serve(join(dir, 'pages'))
  // the same site as GitHub Pages serves it to a browser: whole files gzipped (their HEAD's
  // length the gzipped one), ranges of the files' own bytes
  pages = await serve(join(dir, 'pages'), { gzip: true })
})

test.afterAll(async () => {
  await server.close()
  await pages.close()
  await rm(dir, { recursive: true, force: true })
})

/**
 * Runs scripts/viewer/bundle.sh: the page `page` of docs/viewer with `store` into the viewer's
 * folder `dir` of a site, and the further stores `runs` (`<name>=<result.zarr>`) beside it. At the time limit it gets TERM: it runs in a process group of its own
 * (scripts/lib/proc.sh), whose cleanup ends the build with it.
 */
async function bundle(
  dir: string,
  page: string,
  store: string,
  runs: string[] = [],
): Promise<void> {
  const child = spawn(join(REPO, 'scripts/viewer/bundle.sh'), [dir, page, store, ...runs], {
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

/**
 * Opens the viewer's page with `query` and waits for its first frames, `drawn` (the example's
 * view by default).
 */
async function openPage(
  page: Page,
  query = '',
  drawn = exampleDrawn(EXAMPLE_TIMES),
): Promise<void> {
  await page.goto(`${server.url}voxstrata/viewer/app/${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await expect(viewer).toHaveAttribute('data-drawn', drawn)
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
  await expect(page).toHaveTitle('Viewer - voxstrata')
  await expect(page.locator('body > header h1')).toHaveText('Viewer')
  await expect(page.getByRole('link', { name: 'about the viewer' })).toHaveAttribute('href', '../')
  await expect(page.locator('.head .status')).toHaveText(`${String(EXAMPLE_TIMES.length)} times`)
  await expect(page.getByRole('slider', { name: 'Time' })).toHaveValue(
    String(EXAMPLE_TIMES.indexOf(EXAMPLE_TIME)),
  )
  // the example stays out of the URL: a link to the page is a link to whatever it shows first
  expect(new URL(page.url()).search).toBe('')
  // the viewer fills the page below its header, without scroll
  const viewer = await page.locator('voxstrata-viewer').boundingBox()
  const header = await page.locator('body > header').boundingBox()
  expect(viewer && header && viewer.y).toBe(header && header.y + header.height)
  expect(viewer && viewer.y + viewer.height).toBe(page.viewportSize()?.height)
})

test('site_page_opens_the_store_and_slide_of_its_url', async ({ page }) => {
  // another store opens without the example's view: its first time, its first variable
  await openPage(
    page,
    `?result=${encodeURIComponent('../../stores/other/result.zarr')}`,
    'field:S@0',
  )
  await expect(page.locator('.head .status')).toHaveText(`${String(OTHER_TIMES.length)} times`)
  const result = `${server.url}voxstrata/stores/small/result.zarr`
  const slide = `${server.url}voxstrata/slides/small.zarr`
  await openPage(page, `?${new URLSearchParams({ result, slide }).toString()}`, 'field:S@0')
  await expect(page.getByRole('checkbox', { name: 'Slide' })).toBeChecked()
  await expect(page.locator('.slide-name')).toHaveText('small')
  await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false', { timeout: 30_000 })
  // the slide's tiles are drawn: beside the mesh (the fitted view makes it the canvas's height,
  // the canvas is wider), the slide's colour, in full at the slide's opacity of 100 %
  await expect
    .poll(async () => {
      const png = PNG.sync.read(await page.locator('.mesh-view canvas').screenshot())
      const y = Math.round(png.height / 2)
      return [Math.round(png.width / 8), Math.round((7 * png.width) / 8)].map((x) => {
        const k = 4 * (y * png.width + x)
        const pixel = [png.data[k] ?? 0, png.data[k + 1] ?? 0, png.data[k + 2] ?? 0]
        return Math.max(...pixel.map((v, c) => Math.abs(v - (SLIDE_RGB[c] ?? 0))))
      })
    })
    .toEqual([0, 0])
})

test('site_page_opens_a_store_of_its_form_as_a_reload_shows_it', async ({ page }) => {
  // the example cannot be opened: the form asks for another store
  await page.route('**/viewer/app/example/result.zarr/zarr.json', (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: '{' }),
  )
  await page.goto(`${server.url}voxstrata/viewer/app/`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'error')
  const other = `${server.url}voxstrata/stores/other/result.zarr`
  await page.getByLabel('Result URL').fill(other)
  await page.getByRole('button', { name: 'Open', exact: true }).click()
  // it opens without the view of the example, as `?result=` does: a reload shows the same
  const view = async () => {
    await expect(viewer).toHaveAttribute('data-state', 'ready')
    await expect(viewer).toHaveAttribute('data-busy', 'false')
    return {
      drawn: await viewer.getAttribute('data-drawn'),
      time: await page.getByRole('slider', { name: 'Time' }).inputValue(),
    }
  }
  const opened = await view()
  expect(new URL(page.url()).searchParams.get('result')).toBe(other)
  await page.reload()
  expect(await view()).toEqual(opened)
  expect(opened).toEqual({ drawn: 'field:S@0', time: '0' })
})

test('site_page_takes_the_palette_of_the_documentation', async ({ page }) => {
  // the documentation's toggle set to dark (its "slate") in a system scheme of light
  await page.emulateMedia({ colorScheme: 'light' })
  // another project site of the origin chose light: its key is not this site's
  await page.addInitScript(() => {
    localStorage.setItem(
      '/voxstrata/.__palette',
      JSON.stringify({ index: 2, color: { media: '', scheme: 'slate', primary: 'indigo' } }),
    )
    localStorage.setItem(
      '/zz-other/.__palette',
      JSON.stringify({ index: 1, color: { media: '', scheme: 'default', primary: 'indigo' } }),
    )
  })
  await openPage(page)
  const dark = 'rgb(20, 23, 28)'
  const surface = () =>
    page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor)
  expect(await surface()).toBe(dark)
  // inside the shadow root of the built element: its light-dark() tokens resolve to dark (a
  // build which rewrote them, `cssTarget`, would not)
  const inner = () =>
    page.evaluate(() => {
      const viewer = document
        .querySelector('voxstrata-viewer')
        ?.shadowRoot?.querySelector('.viewer')
      return viewer ? getComputedStyle(viewer).backgroundColor : ''
    })
  expect(await inner()).toBe(dark)
  // another site's choice alone sets nothing: the system's scheme, light
  await page.addInitScript(() => {
    localStorage.removeItem('/voxstrata/.__palette')
    localStorage.setItem(
      '/zz-other/.__palette',
      JSON.stringify({ index: 2, color: { media: '', scheme: 'slate', primary: 'indigo' } }),
    )
  })
  await openPage(page)
  expect(await surface()).toBe('rgb(255, 255, 255)')
  expect(await inner()).toBe('rgb(255, 255, 255)')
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
        EXAMPLE_VARS.map((id) => `field:${id}@${String(EXAMPLE_TIMES.length - 1)}`).join(' '),
      )
      expect(await noScroll(page)).toBe(true)
    })
  })
}

test('site_3d_example_opens', async ({ page }) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1280, height: 800 })
  const store = await openZarrResult(`${server.url}voxstrata/viewer/app3d/example/result.zarr`)
  const bounds = box3(store.mesh.vertices)
  const mid = Math.round(((bounds.min[2] + bounds.max[2]) / 2) * 10) / 10
  await page.goto(`${server.url}voxstrata/viewer/app3d/?view=2d`)
  await expect(page).toHaveTitle('3D example - Viewer - voxstrata')
  await expect(page.locator('body > header h1')).toHaveText('Viewer, 3D example')
  await expect(page.getByRole('link', { name: 'about the 3D example' })).toHaveAttribute(
    'href',
    '../#the-3d-example',
  )
  // its store on the slice across z at mid-height, S and P at the example's time
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await expect(viewer).toHaveAttribute('data-drawn', exampleDrawn(store.times), {
    timeout: 60_000,
  })
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    EXAMPLE_VARS.map(() => `z:${String(mid)}`).join(' '),
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  await expect(page.locator('.head .status')).toHaveText(`${String(store.times.length)} times`)
  await expect(page.getByRole('radio', { name: 'z' })).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByLabel('Slice position, µm')).toHaveValue(String(mid))
  // the slice is drawn in each panel: much of the stage is not its background (its top left)
  for (const panel of EXAMPLE_VARS.keys()) {
    const canvas = page.locator('.mesh-view canvas').nth(panel)
    const png = PNG.sync.read(await canvas.screenshot())
    const bg = png.data.subarray(0, 3).join()
    let drawn = 0
    for (let k = 0; k < png.data.length; k += 4) {
      if (png.data.subarray(k, k + 3).join() !== bg) drawn++
    }
    expect(drawn / (png.width * png.height)).toBeGreaterThan(0.3)
  }
  // the example and its slice stay out of the URL
  expect(new URL(page.url()).search).toBe('?view=2d')
  // the viewer fills the page below its header
  const element = await page.locator('voxstrata-viewer').boundingBox()
  expect(element && element.y + element.height).toBe(page.viewportSize()?.height)
})

test('the 3D example opens in the 3D view', async ({ page }) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1280, height: 800 })
  const store = await openZarrResult(`${server.url}voxstrata/viewer/app3d/example/result.zarr`)
  const bounds = box3(store.mesh.vertices)
  const mid = Math.round(((bounds.min[2] + bounds.max[2]) / 2) * 10) / 10
  await page.goto(`${server.url}voxstrata/viewer/app3d/`)
  // S and P at the example's time, in the 3D view cut at mid-height, the side below kept
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready')
  await expect(viewer).toHaveAttribute('data-drawn', exampleDrawn(store.times), {
    timeout: 60_000,
  })
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    EXAMPLE_VARS.map(() => `3d:z:${String(mid)}:below`).join(' '),
    { timeout: 60_000 },
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  const views = page.getByRole('radiogroup', { name: 'View' })
  const radio = (name: string) => views.getByRole('radio', { name, exact: true })
  await expect(radio('3D view')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByRole('checkbox', { name: 'Clip', exact: true })).toBeChecked()
  await expect(page.getByLabel('Slice position, µm')).toHaveValue(String(mid))
  // each panel draws the lobule: much of its canvas is not the background (its top left)
  const canvases = page.locator('.mesh-view3d canvas')
  await expect(canvases).toHaveCount(EXAMPLE_VARS.length)
  for (const panel of EXAMPLE_VARS.keys()) {
    const png = PNG.sync.read(await canvases.nth(panel).screenshot())
    const bg = png.data.subarray(0, 3).join()
    let drawn = 0
    for (let k = 0; k < png.data.length; k += 4) {
      if (png.data.subarray(k, k + 3).join() !== bg) drawn++
    }
    expect(drawn / (png.width * png.height)).toBeGreaterThan(0.25)
  }
  // the example's view stays out of the URL
  expect(new URL(page.url()).search).toBe('')
  // the 2D slice one click away, kept by a reload; the 3D view one click back
  await radio('2D slice').click()
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    EXAMPLE_VARS.map(() => `z:${String(mid)}`).join(' '),
  )
  expect(new URL(page.url()).searchParams.get('view')).toBe('2d')
  await page.reload()
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    EXAMPLE_VARS.map(() => `z:${String(mid)}`).join(' '),
    { timeout: 60_000 },
  )
  await expect(radio('2D slice')).toHaveAttribute('aria-checked', 'true')
  await radio('3D view').click()
  // as long as the first picture may take: the 3D view's first draw on SwiftShader took more
  // than the default 5 s on a machine at a load of 40
  await expect(viewer).toHaveAttribute(
    'data-drawn-slice',
    EXAMPLE_VARS.map(() => `3d:z:${String(mid)}:below`).join(' '),
    { timeout: 60_000 },
  )
  expect(new URL(page.url()).searchParams.get('view')).toBe('3d')
})

test('the vessel example opens in the 3D view', async ({ page }) => {
  test.setTimeout(180_000)
  await page.setViewportSize({ width: 1280, height: 800 })
  const store = await openZarrResult(`${server.url}voxstrata/viewer/vessels/example/result.zarr`)
  expect(Array.from(store.times)).toEqual(VESSELS_TIMES)
  await page.goto(`${server.url}voxstrata/viewer/vessels/`)
  await expect(page).toHaveTitle('Vessel tree example - Viewer - voxstrata')
  await expect(page.locator('body > header h1')).toHaveText('Viewer, vessel tree example')
  await expect(page.getByRole('link', { name: 'about the vessel tree example' })).toHaveAttribute(
    'href',
    '../#the-vessel-tree-example',
  )
  // the MRI signal SI of the cells at 300 s (the fixture, which has none, on its first
  // variable), in the 3D view cut by the plane of the page, the side below kept
  const real = process.env[VESSELS_STORE_ENV] !== undefined
  const shown = real ? 'cells:SI' : 'field:S'
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-state', 'ready', { timeout: 60_000 })
  await expect(viewer).toHaveAttribute(
    'data-drawn',
    `${shown}@${String(VESSELS_TIMES.indexOf(300))}`,
    { timeout: 60_000 },
  )
  await expect(viewer).toHaveAttribute('data-drawn-slice', `3d:z:${String(VESSELS_CUT)}:below`, {
    timeout: 60_000,
  })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  await expect(page.locator('.head .status')).toHaveText(`${String(VESSELS_TIMES.length)} times`)
  await expect(page.getByRole('slider', { name: 'Time' })).toHaveValue(
    String(VESSELS_TIMES.indexOf(300)),
  )
  const views = page.getByRole('radiogroup', { name: 'View' })
  await expect(views.getByRole('radio', { name: '3D view', exact: true })).toHaveAttribute(
    'aria-checked',
    'true',
  )
  await expect(page.getByRole('checkbox', { name: 'Clip', exact: true })).toBeChecked()
  // the walls of the block listed among the outlines: the terminal beads and the block's faces
  // with the colours of their outlines, no two the same: arterial, portal and venous apart
  const outlines = page.getByRole('list', { name: 'Outlines' }).getByRole('listitem')
  const swatches = new Map(
    await outlines.evaluateAll((items) =>
      items.map((item) => {
        const swatch = item.querySelector('.swatch')
        return [
          item.textContent.trim(),
          swatch ? getComputedStyle(swatch).backgroundColor : '',
        ] as const
      }),
    ),
  )
  const tags = tagNamesOf(store.mesh)
  if (real) expect(tags.sort()).toEqual([...VESSELS_WALLS, 'tissue'].sort())
  for (const wall of VESSELS_WALLS) {
    expect(swatches.get(wall.replaceAll('_', ' '))).toBe(`rgb(${tagColour(wall, tags).join(', ')})`)
  }
  expect(new Set(swatches.values()).size).toBe(swatches.size)
  // the block is drawn: much of the canvas is not the background (its top left)
  const png = PNG.sync.read(await page.locator('.mesh-view3d canvas').screenshot())
  const bg = png.data.subarray(0, 3).join()
  let drawn = 0
  for (let k = 0; k < png.data.length; k += 4) {
    if (png.data.subarray(k, k + 3).join() !== bg) drawn++
  }
  expect(drawn / (png.width * png.height)).toBeGreaterThan(0.2)
  // the example's view stays out of the URL (the fixture's first variable, not the page's, in
  // it)
  expect(new URL(page.url()).search).toBe(real ? '' : '?vars=S')
})

test('the voxel viewer opens its first run', async ({ page }) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1280, height: 800 })
  // on GitHub Pages: a shard's index is read by a suffix range, not by a HEAD's gzipped length
  await page.goto(`${pages.url}voxstrata/viewer/voxel/`)
  await shown(page)
  const runs = page.getByRole('navigation', { name: 'Runs' }).getByRole('link')
  await expect(runs.first()).toHaveAttribute('aria-current', 'page')
})

test('the voxel viewer opens each of its runs from its link, with its record', async ({ page }) => {
  test.setTimeout(60_000 + 120_000 * (VOXEL_RUNS.length + 1))
  await page.setViewportSize({ width: 1280, height: 800 })
  expect(VOXEL_RUNS.length).toBeGreaterThan(0)
  // the runs of the releases, and the run of the docs workflow
  for (const name of [...VOXEL_RUNS, 'example']) {
    await page.goto(`${pages.url}voxstrata/viewer/voxel/`)
    const nav = page.getByRole('navigation', { name: 'Runs' })
    await nav.locator(`a[href="?store=${name}/result.zarr"]`).click()
    await expect
      .poll(() => new URL(page.url()).searchParams.get('store'))
      .toBe(`${name}/result.zarr`)
    await shown(page)
    await expect(nav.locator('a[aria-current="page"]')).toHaveAttribute(
      'href',
      `?store=${name}/result.zarr`,
    )
    // the table below names it
    await expect(page.locator(`main.runs a[href="?store=${name}/result.zarr"]`)).not.toHaveCount(0)
    // the record of the run: its wall time and its phases
    const viewer = page.locator('voxstrata-voxel-viewer')
    await viewer.getByRole('button', { name: 'About this run' }).click()
    const about = viewer.getByRole('dialog', { name: 'About this run' })
    await expect(about.locator('[data-section="Run"] dt:text-is("Wall time") + dd')).toHaveText(
      /\d/,
    )
    await expect(about.locator('[data-phase="transport"]')).toHaveCount(1)
  }
})

test('the voxel viewer opens a store of another origin', async ({ page }) => {
  // the page from one server, the store from another (a local viewer and `scripts/serve.ts`, or a
  // host of the stores): the shard's index by an explicit range, which needs no CORS preflight
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1280, height: 800 })
  const store = `${server.url}voxstrata/viewer/voxel/example/result.zarr`
  await page.goto(`${pages.url}voxstrata/viewer/voxel/?store=${encodeURIComponent(store)}`)
  await shown(page)
})

/** The voxel page's title and its example drawn, every brick arrived. */
async function shown(page: Page): Promise<void> {
  await expect(page).toHaveTitle('Voxel viewer - Viewer - voxstrata')
  await expect(page.getByRole('link', { name: 'about the voxel viewer' })).toHaveAttribute(
    'href',
    '../#the-voxel-viewer',
  )
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 60_000 })
  await page.waitForFunction(
    () => {
      const s = window.voxelViewer?.stats()
      return s?.loading === 0 && s.resident > 0 && s.frames > 0
    },
    null,
    { timeout: 60_000 },
  )
  const stats = await page.evaluate(() => window.voxelViewer?.stats())
  expect(stats?.failed).toBe(0)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels[0]?.view).toBe('volume')
}
