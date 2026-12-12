// The slide layer in Chromium with WebGPU (SwiftShader): synthetic OME-Zarr pyramids
// (scripts/fixture-slide.ts) drawn under the mesh, checked against their source pixels and the
// micrometres of the mesh in screenshots of the canvas, and the requests they make.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { fixtureGrid, fixtureRun, writeFixtureResult } from '../scripts/fixture-result'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'
import {
  MARKED,
  markedSlide,
  SLIDE_UM_PER_PX,
  smallLevels,
  smallSlide,
  TISSUE,
  tissueSlide,
  writeFixtureSlide,
} from '../scripts/fixture-slide'
import { serve, type Served } from '../scripts/serve'
import { firstFrames } from './first-load'

const S = SLIDE_UM_PER_PX
/** The no-break space the viewer puts between a number and its unit. */
const NBSP = '\u00a0'
const SMALL_LEVELS = smallLevels()

/** A square of two triangles from `min` to `max` (um). */
function square(min: [number, number], max: [number, number]) {
  return {
    vertices: Float64Array.from([min[0], min[1], max[0], min[1], max[0], max[1], min[0], max[1]]),
    triangles: Uint32Array.from([0, 1, 2, 0, 2, 3]),
  }
}

/** The top left corner of each mark of `MARKED`, um: the edges of its level-0 pixels. */
const CORNERS = MARKED.marks.map(([r, c]) => [(c - 0.5) * S, (r - 0.5) * S] as [number, number])

/** A slide-sized scene: at each mark's corner a triangle up and to the left of it, 2 um long. */
function markedMesh() {
  const vertices: number[] = []
  const triangles: number[] = []
  for (const [x, y] of CORNERS) {
    const v = vertices.length / 2
    vertices.push(x, y, x - 2, y, x, y - 2)
    triangles.push(v, v + 2, v + 1)
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

let dir: string
let server: Served
/** The delay of each response by its path, in ms (0: none); a test sets it. */
let delay: (path: string) => number = () => 0
/** A status to answer with instead of the file, by its path; a test sets it. */
let failing: (path: string) => number | undefined = () => undefined

test.beforeAll(async () => {
  test.setTimeout(120_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-slide-'))
  await writeFixtureSlide(dir, 'small-v2.zarr', smallSlide('0.4'))
  await writeFixtureSlide(dir, 'small-v3.zarr', smallSlide('0.5'))
  await writeFixtureSlide(dir, 'marked.zarr', markedSlide('0.4'))
  await writeFixtureSlide(dir, 'tissue.zarr', tissueSlide('0.4'))
  // another slide of the same scanner: the pixel size of the tissue's, another name
  await writeFixtureSlide(dir, 'another.zarr', { ...tissueSlide('0.4'), name: 'another' })
  // a sibling stain resampled onto the tissue's frame, as a registered pyramid is: its own name,
  // the tissue's pixels, and what the non-rigid warp left over
  await writeFixtureSlide(dir, 'sibling.zarr', {
    ...tissueSlide('0.4'),
    name: 'sibling',
    registered: { registered_to: 'tissue', nonrigid_median_um: 23.3, nonrigid_p95_um: 50.4 },
  })
  // one named as long as a real stain is, to see the row hold at either width
  await writeFixtureSlide(dir, 'sibling_long.zarr', {
    ...tissueSlide('0.4'),
    name: 'mouse_apap_281mg_m1_cyp2e1',
    registered: { registered_to: 'tissue', nonrigid_median_um: 123.4, nonrigid_p95_um: 250.8 },
  })
  const once = { times: [0], written: 1, field: () => new Float64Array(4) }
  await writeFixtureResult(join(dir, 'small'), {
    ...square([0, 0], [1024 * S, 1024 * S]),
    ...once,
    slide: { name: 'small', um_per_px: S },
  })
  const marked = markedMesh()
  await writeFixtureResult(join(dir, 'marked'), {
    ...marked,
    times: [0],
    written: 1,
    field: () => new Float64Array(marked.vertices.length / 2),
    slide: { name: 'marked', um_per_px: S },
  })
  const grid = { ...fixtureGrid(), times: [0, 60, 120], written: 3 }
  await writeFixtureResult(join(dir, 'grid'), {
    ...grid,
    slide: { name: 'tissue', um_per_px: TISSUE.um_per_px },
  })
  await writeFixtureResult(join(dir, 'grid-other'), {
    ...grid,
    slide: { name: 'other', um_per_px: 0.25 },
  })
  await writeFixtureResult(join(dir, 'grid-none'), grid)
  // the tissue's frame with the run information: the About panel is drawn only for a run group
  await writeFixtureResult(join(dir, 'grid-run'), {
    ...grid,
    slide: { name: 'tissue', um_per_px: TISSUE.um_per_px },
    run: fixtureRun(2, true),
  })
  server = await serve(dir, {
    before: async (path) => {
      const ms = delay(path)
      if (ms > 0) await new Promise((done) => setTimeout(done, ms))
    },
    status: (path) => failing(path),
  })
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test (but those a test expects, each by its text and URL).
let errors: string[] = []
let expectedErrors: string[] = []
test.beforeEach(async ({ page }) => {
  delay = () => 0
  failing = () => undefined
  errors = []
  expectedErrors = []
  await page.addInitScript(() => {
    addEventListener('error', (event) => {
      console.error(`window error: ${event.message}`)
    })
  })
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(`${message.text()} [${message.location().url}]`)
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors.filter((error) => !expectedErrors.includes(error))).toEqual([])
})

/** The console error of a request answered 404, `url` (absolute). */
function notFound(url: string): string {
  return `Failed to load resource: the server responded with a status of 404 (Not Found) [${url}]`
}

/**
 * Expects the one 404 of opening a slide on Zarr v2 (`slide`, relative to the server): the source
 * looks for zarr.json first.
 */
function expectProbe(slide: string): void {
  if (!slide.includes('v3')) expectedErrors.push(notFound(`${server.url}${slide}/zarr.json`))
}

/** Opens the result `name` in the renderer's harness; draws `slide` under it when given. */
async function open(page: Page, name: string, slide?: string, levels?: number[]): Promise<void> {
  await page.goto('/e2e/harness/render.html')
  await page.waitForFunction(() => 'harness' in window)
  await page.evaluate((u) => window.harness.open(u), `${server.url}${name}/result.zarr`)
  if (slide) await showSlide(page, slide, levels)
}

/** Draws `slide` under the mesh (all its levels, or `levels`). */
async function showSlide(page: Page, slide: string, levels?: number[]): Promise<void> {
  expectProbe(slide)
  await page.evaluate(([u, l]) => window.harness.slide(u, l ?? undefined), [
    `${server.url}${slide}`,
    levels ?? null,
  ] as const)
}

async function lookAt(page: Page, um: [number, number], scale: number): Promise<void> {
  await page.evaluate(([p, s]) => window.harness.lookAt(p, s), [um, scale] as const)
}

/** The canvas as the page shows it, in device pixels. */
async function shot(page: Page): Promise<PNG> {
  return PNG.sync.read(await page.locator('canvas').screenshot({ animations: 'disabled' }))
}

function rgb(png: PNG, x: number, y: number): [number, number, number] {
  const k = 4 * (y * png.width + x)
  return [png.data[k] ?? 0, png.data[k + 1] ?? 0, png.data[k + 2] ?? 0]
}

/** The RGB of pixel (`i`, `j`) of level `level` of the small pyramid. */
function source(level: number, i: number, j: number): [number, number, number] {
  const { shape, rgb: data } = SMALL_LEVELS[level] ?? { shape: [0, 0], rgb: new Uint8Array() }
  const k = 3 * (i * shape[1] + j)
  return [data[k] ?? 0, data[k + 1] ?? 0, data[k + 2] ?? 0]
}

function diff(a: readonly number[], b: readonly number[]): number {
  return Math.max(...a.map((v, c) => Math.abs(v - (b[c] ?? 0))))
}

/** The largest of the differences seen, and where: one expectation for many pixels. */
class Worst {
  value = 0
  where = ''
  see(value: number, where: string): void {
    if (value > this.value) {
      this.value = value
      this.where = where
    }
  }
  /** Expects the largest to be at most `limit`, and starts again. */
  expectAtMost(limit: number): void {
    expect(this.value, this.where).toBeLessThanOrEqual(limit)
    this.value = 0
    this.where = ''
  }
}

/**
 * Where `values` (one per device pixel along a line, from pixel `from`) cross `threshold` first:
 * the device px coordinate of the crossing (pixel `i` spans `[i, i + 1)`), between pixel centres.
 */
function crossing(values: number[], from: number, threshold: number): number {
  for (let i = 0; i + 1 < values.length; i++) {
    const a = values[i] ?? 0
    const b = values[i + 1] ?? 0
    if ((a - threshold) * (b - threshold) <= 0 && a !== b) {
      return from + i + 0.5 + (threshold - a) / (b - a)
    }
  }
  return NaN
}

test.describe('the slide under the mesh, at device-pixel ratio 2', () => {
  test.use({ viewport: { width: 1000, height: 800 }, deviceScaleFactor: 2 })

  test('slide_under_mesh_aligned', async ({ page }) => {
    test.setTimeout(180_000)
    // the mesh at value 0 is viridis' first entry (68, 1, 84); the slide's background grey and
    // its marks red: their green channel tells the three apart
    const GREEN = { mesh: 1, background: MARKED.background[1], mark: MARKED.mark[1] }
    const half = (a: number, b: number) => (a + b) / 2
    const report: string[] = []
    for (const levels of [undefined, [0], [1], [2], [3]]) {
      // the slide shown once the view is at the first mark: a level forced at the fitted view
      // would load all its tiles
      await open(page, 'marked')
      await page.evaluate(() => window.harness.field('S', 0, 'viridis', [0, 1]))
      for (const [n, corner] of CORNERS.entries()) {
        // the furthest zoom in, near the corner of the mark (not on it: a vertex at the view's
        // centre would be exact in f32 whatever its distance from the origin of the vertices)
        await lookAt(page, [corner[0] + 0.25, corner[1] + 0.15], 500)
        if (n === 0) await showSlide(page, 'marked.zarr', levels)
        const [px, py] = (await page.evaluate((p) => window.harness.toPx(p), corner)).map(
          (v) => v * 2,
        ) as [number, number]
        const png = await shot(page)
        const row = (y: number) =>
          Array.from({ length: 160 }, (_, i) => rgb(png, Math.round(px) - 80 + i, y)[1])
        const col = (x: number) =>
          Array.from({ length: 160 }, (_, i) => rgb(png, x, Math.round(py) - 80 + i)[1])
        const from = [Math.round(px) - 80, Math.round(py) - 80] as const
        // the mesh's right edge above the corner, the mark's left edge below it
        const meshX = crossing(
          row(Math.round(py) - 40),
          from[0],
          half(GREEN.mesh, GREEN.background),
        )
        const markX = crossing(
          row(Math.round(py) + 40),
          from[0],
          half(GREEN.background, GREEN.mark),
        )
        // the mesh's bottom edge left of the corner, the mark's top edge right of it
        const meshY = crossing(
          col(Math.round(px) - 40),
          from[1],
          half(GREEN.mesh, GREEN.background),
        )
        const markY = crossing(
          col(Math.round(px) + 40),
          from[1],
          half(GREEN.background, GREEN.mark),
        )
        const off = [meshX - px, markX - px, meshY - py, markY - py]
        report.push(
          `levels ${levels ? levels.join(',') : 'all'} corner ${corner.map((v) => v.toFixed(3)).join(',')}: ` +
            off.map((v) => v.toFixed(3)).join(' '),
        )
        // within a fraction of a device pixel of where they are in f64, and of each other (one
        // screen pixel is what the slide and the mesh must agree to)
        for (const v of off) expect(Math.abs(v), report.at(-1)).toBeLessThan(0.15)
        expect(Math.abs(meshX - markX), report.at(-1)).toBeLessThan(0.25)
        expect(Math.abs(meshY - markY), report.at(-1)).toBeLessThan(0.25)
      }
    }
    // the offsets go with the test's results, not into the runner's output
    await test.info().attach('offsets', { body: report.join('\n'), contentType: 'text/plain' })
  })
})

test.describe('the slide at device-pixel ratio 1', () => {
  test.use({ viewport: { width: 1000, height: 800 }, deviceScaleFactor: 1 })

  for (const file of ['small-v2.zarr', 'small-v3.zarr']) {
    test(`no_seams_between_tiles ${file}`, async ({ page }) => {
      await open(page, 'small', file)
      const worst = new Worst()
      // one device px per level-0 pixel, the pixel centres on the texel centres, around the
      // tile borders at 256 (and 512): device px x shows pixel x - 143, y pixel y - 43
      await lookAt(page, [256.5 * S, 256.5 * S], 1 / S)
      let png = await shot(page)
      const lines: [number, number][] = []
      for (const border of [256, 512]) {
        for (const at of [border - 1, border]) {
          for (let x = 143; x < 800; x++) lines.push([x, at + 43])
          for (let y = 43; y < 600; y++) lines.push([at + 143, y])
        }
      }
      for (const [x, y] of lines) {
        const want = source(0, y - 43, x - 143)
        worst.see(diff(rgb(png, x, y), want), `device px ${String(x)}, ${String(y)}`)
      }
      worst.expectAtMost(1)

      // level 1, one device px per pixel: the level is centred on level-0 pixels 0.5 + 2 j
      const S1 = 2 * S
      await lookAt(page, [0.5 * S + 256.5 * S1, 0.5 * S + 256.5 * S1], 1 / S1)
      png = await shot(page)
      for (let x = 143; x < 800 && x - 143 < 512; x++) {
        for (const y of [298, 299, 300]) {
          const want = source(1, y - 43, x - 143)
          worst.see(diff(rgb(png, x, y), want), `level 1, device px ${String(x)}, ${String(y)}`)
        }
      }
      worst.expectAtMost(1)

      // larger than the pixels (2.37 device px each): sharp, each pixel its own colour but for a
      // band of one device px at its edges
      const m = 2.37
      await lookAt(page, [256.5 * S, 256.5 * S], m / S)
      png = await shot(page)
      for (let y = 280; y < 320; y++) {
        for (let x = 0; x < 800; x++) {
          const u = 256.5 + (x + 0.5 - 400) / m
          const v = 256.5 + (y + 0.5 - 300) / m
          const du = Math.abs(u - Math.round(u))
          const dv = Math.abs(v - Math.round(v))
          if (du > 0.5 - 0.6 / m || dv > 0.5 - 0.6 / m) continue
          const want = source(0, Math.round(v), Math.round(u))
          worst.see(diff(rgb(png, x, y), want), `magnified, device px ${String(x)}, ${String(y)}`)
        }
      }
      worst.expectAtMost(1)

      // smaller than the pixels, two per device px with level 0 alone: each device px is the mean
      // of the four pixels around its centre, an edge of theirs, also where they lie in two tiles
      // (each tile's apron holds its neighbours' edges); device px x shows the pixels
      // 2 x - 545 and 2 x - 544, y the rows 2 y - 345 and 2 y - 344
      await page.evaluate(() => window.harness.slide(null))
      await showSlide(page, file, [0])
      await lookAt(page, [254.5 * S, 254.5 * S], 1 / (2 * S))
      png = await shot(page)
      for (let y = 173; y < 600 && 2 * y - 344 < 1024; y++) {
        for (let x = 273; x < 800 && 2 * x - 544 < 1024; x++) {
          const [j, i] = [2 * x - 545, 2 * y - 345]
          const four = [
            source(0, i, j),
            source(0, i, j + 1),
            source(0, i + 1, j),
            source(0, i + 1, j + 1),
          ]
          const want = [0, 1, 2].map((c) => four.reduce((sum, p) => sum + (p[c] ?? 0), 0) / 4)
          worst.see(diff(rgb(png, x, y), want), `minified, device px ${String(x)}, ${String(y)}`)
        }
      }
      worst.expectAtMost(1)

      // A device px which straddles a tile border mixes the two tiles' fragments (4x MSAA); one
      // which lies in a tile but filters across its edge reads the neighbour's pixels from the
      // apron. Four device px per pixel: device px 399 lies 0.1 pixel left of the border at
      // 255.5, and shows 1/10 of pixel 256 (sharp filtering, shaders/slide.wgsl), not 255 alone
      // (device px x shows u = 255.525 + (x + 0.5 - 400) / 4: 255.4 at x = 399)
      await lookAt(page, [255.525 * S, 255.525 * S], 4 / S)
      png = await shot(page)
      let across = 0
      for (let y = 0; y < 600; y++) {
        const v = 255.525 + (y + 0.5 - 300) / 4
        const i = Math.round(v)
        if (Math.abs(v - Math.floor(v) - 0.5) < 0.2 || i < 0 || i > 1023) continue
        const [left, right] = [source(0, i, 255), source(0, i, 256)]
        for (let c = 0; c < 3; c++) {
          const l = left[c] ?? 0
          const r = right[c] ?? 0
          if (Math.abs(r - l) < 64) continue
          const shown = rgb(png, 399, y)[c] ?? 0
          // a tenth of the way, to the GPU's filter weights (1/16 of a pixel or finer)
          expect(
            Math.abs(shown - (0.9 * l + 0.1 * r)),
            `device px 399, ${String(y)}`,
          ).toBeLessThanOrEqual(1 + Math.abs(r - l) / 16)
          expect(Math.sign(shown - l)).toBe(Math.sign(r - l))
          across++
        }
      }
      expect(across).toBeGreaterThan(10)
    })
  }

  test('only_visible_tiles_load', async ({ page }) => {
    const chunks: string[] = []
    page.on('request', (request) => {
      const m = /\/small-v2\.zarr\/0\/(\d+)\/0\/(\d)\/0\/(\d+)\/(\d+)$/.exec(request.url())
      if (m) chunks.push(`${m[1] ?? ''}/${m[3] ?? ''}/${m[4] ?? ''}#${m[2] ?? ''}`)
    })
    await open(page, 'small')
    /** The tiles a canvas of 800 x 600 CSS px shows of `level` around `centre` at `scale`. */
    const visible = (level: number, centre: [number, number], scale: number) => {
      const size = S * 2 ** level
      const origin = ((2 ** level - 1) / 2) * S
      const n = 1024 / 2 ** level
      const range = (c: number, half: number) => {
        const first = Math.max(Math.floor((c - half - origin) / size + 0.5), 0)
        const last = Math.min(Math.ceil((c + half - origin) / size + 0.5) - 1, n - 1)
        return [Math.floor(first / 256), Math.floor(last / 256)]
      }
      const [c0, c1] = range(centre[0], 400 / scale)
      const [r0, r1] = range(centre[1], 300 / scale)
      const out: string[] = []
      for (let r = r0 ?? 0; r <= (r1 ?? -1); r++) {
        for (let c = c0 ?? 0; c <= (c1 ?? -1); c++) {
          for (const ch of [0, 1, 2])
            out.push(`${String(level)}/${String(r)}/${String(c)}#${String(ch)}`)
        }
      }
      return out.sort()
    }
    const step = async (
      centre: [number, number],
      scale: number,
      level: number,
      fresh: string[],
    ) => {
      chunks.length = 0
      await lookAt(page, centre, scale)
      expect(chunks.sort()).toEqual(fresh)
      expect(visible(level, centre, scale).length).toBeGreaterThan(0)
    }
    // level 0 at one device px per pixel: 12 of its 16 tiles
    const a: [number, number] = [100, 100]
    await lookAt(page, a, 1 / S)
    await showSlide(page, 'small-v2.zarr')
    expect(chunks.sort()).toEqual(visible(0, a, 1 / S))
    expect(visible(0, a, 1 / S)).toHaveLength(36)
    // zoomed in on another tile: that one only
    const b: [number, number] = [900 * S, 900 * S]
    await step(b, 4 / S, 0, visible(0, b, 4 / S))
    expect(visible(0, b, 4 / S)).toEqual(['0/3/3#0', '0/3/3#1', '0/3/3#2'])
    // back where it was: nothing new (cached)
    await step(a, 1 / S, 0, [])
    // zoomed out to 3 pixels per device px: level 1, all four of its tiles
    const c: [number, number] = [113, 113]
    await step(c, 1 / (3 * S), 1, visible(1, c, 1 / (3 * S)))
    expect(visible(1, c, 1 / (3 * S))).toHaveLength(12)
  })

  test('a_load_the_view_leaves_settles', async ({ page }) => {
    // tiles (0, 0) and (0, 1) of level 0 in view, (0, 1) slow to come
    await open(page, 'small')
    await lookAt(page, [256 * S, 100 * S], 2 / S)
    delay = (path) => (path.endsWith('/small-v3.zarr/0/c/0/0/1') ? 3000 : 0)
    const opening = page.evaluate((u) => window.harness.slide(u), `${server.url}small-v3.zarr`)
    await expect
      .poll(() => page.evaluate(() => window.harness.slideState().loading), { timeout: 10_000 })
      .toBe(1)
    // the view leaves tile (0, 1) while it loads: its load is cancelled, and nothing loads
    await lookAt(page, [100 * S, 100 * S], 4 / S)
    expect(await page.evaluate(() => window.harness.slideState())).toEqual({ loading: 0 })
    // and the slide, which waited for its tiles, is drawn
    await opening
  })

  test('a_failed_tile_loads_again_when_the_slide_is_shown_again', async ({ page }) => {
    // tile (0, 0) of level 0 alone in view (pixels 0 to 200 x 25 to 175); its chunk fails
    await open(page, 'small')
    await lookAt(page, [100 * S, 100 * S], 4 / S)
    const chunk = '/small-v3.zarr/0/c/0/0/0'
    failing = (path) => (path === chunk ? 500 : undefined)
    expectedErrors.push(
      'Failed to load resource: the server responded with a status of 500 (Internal Server Error) ' +
        `[${server.url}${chunk.slice(1)}]`,
    )
    await showSlide(page, 'small-v3.zarr')
    const state = await page.evaluate(() => window.harness.slideState())
    expect(state.loading).toBe(0)
    expect(state.error).toMatch(/500/)
    // the device px at the view's centre shows level-0 pixel (100, 100), 4 device px wide
    const centre = async () => rgb(await shot(page), 400, 300)
    const want = source(0, 100, 100)
    expect(diff(await centre(), want)).toBeGreaterThan(20)
    // the server is back; hidden and shown again, the slide asks for the tile again
    failing = () => undefined
    await page.evaluate(() => window.harness.slideShown(false))
    await page.evaluate(() => window.harness.slideShown(true))
    expect(await page.evaluate(() => window.harness.slideState())).toEqual({ loading: 0 })
    expect(diff(await centre(), want)).toBeLessThanOrEqual(1)
  })

  test('a_lost_device_draws_the_slide_again', async ({ page }) => {
    await open(page, 'small', 'small-v3.zarr')
    await page.evaluate(() => window.harness.field('S', 0, 'viridis', [0, 1]))
    await page.evaluate(() => window.harness.layers({ opacity: 0.5 }))
    await lookAt(page, [256.5 * S, 256.5 * S], 1 / S)
    const before = await shot(page)
    const restored = page.evaluate(() => window.harness.restored())
    await page.evaluate(() => {
      window.harness.loseDevice()
    })
    await restored
    // the tiles load again into the new device's cache
    await lookAt(page, [256.5 * S, 256.5 * S], 1 / S)
    const after = await shot(page)
    expect([after.width, after.height]).toEqual([before.width, before.height])
    let worst = 0
    for (let k = 0; k < before.data.length; k++) {
      worst = Math.max(worst, Math.abs((before.data[k] ?? 0) - (after.data[k] ?? 0)))
    }
    expect(worst).toBeLessThanOrEqual(1)
    // and the slide is in it (not the page's background)
    expect(diff(rgb(after, 450, 350), [240, 128, 0])).toBeGreaterThan(20)
  })

  test('brightness_contrast_opacity', async ({ page }) => {
    await open(page, 'small', 'small-v3.zarr')
    await lookAt(page, [256.5 * S, 256.5 * S], 1 / S)
    const at = async () => rgb(await shot(page), 450, 350)
    const plain = await at()
    const want = source(0, 350 - 43, 450 - 143)
    expect(diff(plain, want)).toBeLessThanOrEqual(1)
    const clamp = (v: number) => Math.min(Math.max(v, 0), 255)
    await page.evaluate(() =>
      window.harness.slideDisplay({ brightness: 0.1, contrast: 1, opacity: 1 }),
    )
    expect(
      diff(
        await at(),
        want.map((v) => clamp(v + 25.5)),
      ),
    ).toBeLessThanOrEqual(1)
    await page.evaluate(() =>
      window.harness.slideDisplay({ brightness: 0, contrast: 1.5, opacity: 1 }),
    )
    expect(
      diff(
        await at(),
        want.map((v) => clamp((v - 127.5) * 1.5 + 127.5)),
      ),
    ).toBeLessThanOrEqual(1)
    // half opaque over the page's sentinel background (240, 128, 0)
    await page.evaluate(() =>
      window.harness.slideDisplay({ brightness: 0, contrast: 1, opacity: 0.5 }),
    )
    const sentinel = [240, 128, 0]
    expect(
      diff(
        await at(),
        want.map((v, c) => 0.5 * v + 0.5 * (sentinel[c] ?? 0)),
      ),
    ).toBeLessThanOrEqual(1.5)
    // none: nothing of the slide
    await page.evaluate(() => window.harness.slide(null))
    expect(diff(await at(), sentinel)).toBeLessThanOrEqual(1)
  })
})

// The slide in the app: `?slide=` beside `?result=`, its controls, and what is refused.

const CANVAS = '.mesh-view canvas'

async function openApp(page: Page, result: string, slide?: string): Promise<void> {
  const params = new URLSearchParams({ result: `${server.url}${result}/result.zarr` })
  if (slide) params.set('slide', `${server.url}${slide}`)
  if (slide) expectProbe(slide)
  await page.goto(`/?${params.toString()}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await firstFrames(page, ['field:S'])
}

async function settled(page: Page): Promise<void> {
  // the tiles of a level 0 on SwiftShader, at device-pixel ratio 2, take a while
  await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false', { timeout: 30_000 })
  // the frame after the last change is on the screen
  await page.evaluate(
    () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
  )
}

/** A device pixel of the canvas above the mesh (the stage there shows the slide alone). */
async function aboveMesh(page: Page): Promise<[number, number, number]> {
  const png = PNG.sync.read(await page.locator(CANVAS).screenshot({ animations: 'disabled' }))
  return rgb(png, Math.round(png.width / 2), 6)
}

test.describe('the slide in the shell at 1280 px', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('slide_controls', async ({ page }) => {
    await openApp(page, 'grid', 'tissue.zarr')
    const show = page.getByRole('checkbox', { name: 'Slide' })
    await expect(show).toBeChecked()
    // the slide by its name, on its row
    await expect(page.locator('.slide-name')).toHaveText('tissue')
    // the mesh lets the slide through at first
    await expect(page.getByLabel('Tissue opacity')).toHaveValue('0.6')
    await settled(page)
    const stage = await page.locator('.stage').evaluate((e) => getComputedStyle(e).backgroundColor)
    const background = (stage.match(/\d+/g) ?? []).map(Number)
    const tissue = await aboveMesh(page)
    expect(diff(tissue, background)).toBeGreaterThan(20)
    await page.getByLabel('Brightness').fill('0.3')
    await settled(page)
    const brighter = await aboveMesh(page)
    expect(brighter[1]).toBeGreaterThan(tissue[1] + 40)
    await page.getByLabel('Brightness').fill('0')
    await page.getByLabel('Slide opacity').fill('0')
    await settled(page)
    expect(diff(await aboveMesh(page), background)).toBeLessThanOrEqual(1)
    await page.getByLabel('Slide opacity').fill('1')
    await show.uncheck()
    await expect(page.getByLabel('Contrast')).toBeDisabled()
    await settled(page)
    expect(diff(await aboveMesh(page), background)).toBeLessThanOrEqual(1)
    await show.check()
    await settled(page)
    expect(diff(await aboveMesh(page), tissue)).toBeLessThanOrEqual(1)
  })

  test('a_registered_slide_is_shown_and_says_so', async ({ page }) => {
    await openApp(page, 'grid', 'sibling.zarr')
    await expect(page.getByRole('alert')).toHaveCount(0)
    await expect(page.getByRole('checkbox', { name: 'Slide' })).toBeChecked()
    // its own name on the row, with what it is beside it, short, and the whole of it in the title
    await expect(page.locator('.slide-name')).toHaveText('sibling')
    const note = page.locator('.slide-note')
    await expect(note).toHaveText(`registered, median 23.3${NBSP}µm`)
    await expect(note).toHaveAttribute(
      'title',
      `registered to tissue, median 23.3${NBSP}µm, p95 50.4${NBSP}µm`,
    )
    // and in full in the About panel, where there is room for it
    await openApp(page, 'grid-run', 'sibling.zarr')
    const about = page.locator('.about')
    await about.getByText('About this run').click()
    await expect(about.locator('dd[data-fact="Slide"]')).toHaveText(
      `sibling (registered to tissue, median 23.3${NBSP}µm, p95 50.4${NBSP}µm)`,
    )
  })

  test('slide_mismatch_is_refused_in_the_shell', async ({ page }) => {
    await openApp(page, 'grid-other', 'tissue.zarr')
    await expect(page.getByRole('alert')).toHaveText(
      `The slide at ${server.url}tissue.zarr has level-0 pixels of 0.5 um, not the 0.25 um of ` +
        "the scene's slide other, so it is not shown.",
    )
    await expect(page.getByRole('checkbox', { name: 'Slide' })).toHaveCount(0)
    // a slide of the same pixel size but another name: the result is shown, the slide is not
    await openApp(page, 'grid', 'another.zarr')
    await expect(page.getByRole('alert')).toHaveText(
      `The slide at ${server.url}another.zarr is named another, the result's slide tissue, so ` +
        'it is not shown.',
    )
    await expect(page.getByRole('checkbox', { name: 'Slide' })).toHaveCount(0)
    // the message can be selected, to be copied
    await page.getByRole('alert').click({ clickCount: 3 })
    expect(await page.evaluate(() => getSelection()?.toString().trim())).toBe(
      await page.getByRole('alert').innerText(),
    )
    await openApp(page, 'grid-none', 'tissue.zarr')
    await expect(page.getByRole('alert')).toContainText('The result has no slide frame')
    // a slide which cannot be read says so; the result is shown all the same
    expectedErrors.push(notFound(`${server.url}none.zarr/.zattrs`))
    await openApp(page, 'grid', 'none.zarr')
    await expect(page.getByRole('alert')).toHaveText(
      `No OME-Zarr image at ${server.url}none.zarr (no zarr.json or .zattrs).`,
    )
  })
})

/** The screenshots of the review by eye: into `VIEWER_SHOTS` when it is set. */
async function review(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  const shots = process.env.VIEWER_SHOTS
  const path = shots ? join(shots, name) : testInfo.outputPath(name)
  if (shots) await mkdir(shots, { recursive: true })
  await page.screenshot({ path, fullPage: true, animations: 'disabled' })
}

const SIZES = [
  { width: 1280, height: 800, scale: 1 },
  { width: 390, height: 844, scale: 2 },
] as const

for (const size of SIZES) {
  for (const scheme of ['light', 'dark'] as const) {
    test.describe(`slide review ${String(size.width)} ${scheme}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_slide_${String(size.width)}_${scheme}`, async ({ page }, testInfo) => {
        await openApp(page, 'grid', 'tissue.zarr')
        await settled(page)
        await review(page, testInfo, `slide-fixture-${String(size.width)}-${scheme}.png`)
        // zoomed in on the bottom border of the mesh, over the slide: the tiles of a finer level,
        // no seams, the mesh's edge across the middle
        const box = await page.locator(CANVAS).boundingBox()
        if (!box) throw new Error('no canvas')
        const view = new View()
        view.setSize({ width: box.width, height: box.height, dpr: 1 })
        view.setBounds(bounds(fixtureGrid().vertices))
        const [x, y] = view.toPx([30_400, 20_400])
        await page.mouse.move(box.x + x, box.y + y)
        for (let k = 0; k < 6; k++) await page.mouse.wheel(0, -200)
        await settled(page)
        await review(page, testInfo, `slide-zoomed-${String(size.width)}-${scheme}.png`)
        // a registered sibling named as long as a real stain, with a three-digit median: the
        // note beside the name where the toolbar is one row, and inside the group at either width
        await openApp(page, 'grid', 'sibling_long.zarr')
        await settled(page)
        const name = await page.locator('.slide-name').boundingBox()
        const note = await page.locator('.slide-note').boundingBox()
        const checks = await page.locator('.control-slide .checks').boundingBox()
        if (!name || !note || !checks) throw new Error('no slide row')
        if (size.width >= 720) {
          expect(Math.abs(note.y - name.y), 'the note left the name line').toBeLessThanOrEqual(2)
        }
        // the whole of the short text is shown: the cap must not cut the unit off the number
        const clipped = await page
          .locator('.slide-note')
          .evaluate((e) => e.scrollWidth > e.clientWidth)
        expect(clipped, 'the note is cut by its cap').toBe(false)
        expect(note.x + note.width, 'the note runs past the group').toBeLessThanOrEqual(
          checks.x + checks.width + 1,
        )
        const over = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
        )
        expect(over, 'the page scrolls sideways').toBeLessThanOrEqual(0)
        await review(page, testInfo, `slide-registered-${String(size.width)}-${scheme}.png`)
      })
    })
  }
}
