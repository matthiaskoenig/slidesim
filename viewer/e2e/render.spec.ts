// The renderer in Chromium with WebGPU (SwiftShader): the pixels of a synthetic store against
// what the colormap says they are, read from screenshots of the canvas (what a user sees).
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  BOX3D_SIDE,
  BOX3D_TAGS,
  box3dCells,
  box3dField,
  box3dMesh,
  FIXTURE_CELL_VALUE,
  fixtureBox3d,
  fixtureCells,
  fixtureGrid,
  GRID,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { colormaps, sampleColormap, tableStep } from '../src/gpu/colormap'
import { EDGE_STYLE, SLICE_EDGE_STYLE, tagColour } from '../src/gpu/style'
import { toPicture, type Axis } from '../src/slice/plane'
import { sliceTets } from '../src/slice/slice'
import { serve, type Served } from '../scripts/serve'
import { LOBULE_RUN_ENV, LOBULE_TIMES } from './global-setup'
import type { Range } from './harness/render'

/** The page background of the harness (render.html), which no colormap entry has. */
const BACKGROUND = [240, 128, 0] as const

/** The fixture's scene (`fixtureGrid`): 800 x 400 um at slide-frame magnitudes. */
const { x0: X0, y0: Y0, cols: COLS } = GRID
const MESH = fixtureGrid()
const V = MESH.vertices.length / 2
/** The tags of the fixture's mesh (writeFixtureResult), whose colours they share. */
const TAGS = ['tissue', 'wall']
const N = MESH.triangles.length / 3

/** The 3D fixture: the cube [0, L]^3 um in 8^3 cubes of 6 tetrahedra. */
const BOX_N = 8
const L = BOX3D_SIDE

/** Field S: linear in x, 2 on the left edge, 5 on the right. P: linear in y. */
function linearField(id: string): Float64Array {
  return Float64Array.from({ length: V }, (_, v) => {
    const x = MESH.vertices[2 * v] ?? 0
    const y = MESH.vertices[2 * v + 1] ?? 0
    return id === 'S' ? 2 + (3 * (x - X0)) / 800 : 7 - (3 * (y - Y0)) / 400
  })
}

/** A second store: a smaller grid elsewhere, with the same tag names (`wall`, `tissue`). */
const OTHER = (() => {
  const vertices: number[] = []
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 5; j++) vertices.push(10_000 + 60 * j, 5_000 + 60 * i)
  const triangles: number[] = []
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 4; j++) {
      const a = i * 5 + j
      triangles.push(a, a + 1, a + 6, a, a + 6, a + 5)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
})()

let dir: string
let server: Served
let url: string
let otherUrl: string
let boxUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-e2e-'))
  await writeFixtureResult(join(dir, 'linear'), {
    ...MESH,
    times: [0, 60],
    written: 2,
    field: (id) => linearField(id),
  })
  await writeFixtureResult(join(dir, 'other'), { ...OTHER, times: [0], written: 1 })
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: [0], written: 1 })
  server = await serve(dir)
  url = `${server.url}linear/result.zarr`
  otherUrl = `${server.url}other/result.zarr`
  boxUrl = `${server.url}box/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test (but those a test expects, in `expectedErrors`): the renderer
// puts WebGPU's uncaptured errors there.
let errors: string[] = []
let expectedErrors: RegExp[] = []
test.beforeEach(({ page }) => {
  errors = []
  expectedErrors = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors.filter((error) => !expectedErrors.some((re) => re.test(error)))).toEqual([])
})

async function open(page: Page, store: string = url): Promise<void> {
  await page.goto('/e2e/harness/render.html')
  await page.waitForFunction(() => 'harness' in window)
  await page.evaluate((u) => window.harness.open(u), store)
}

/** The canvas as the page shows it, in device pixels. */
async function shot(page: Page): Promise<PNG> {
  return PNG.sync.read(await page.locator('canvas').screenshot({ animations: 'disabled' }))
}

/**
 * Keeps a screenshot with the test's results for the review by eye, on the neutral background of
 * a page (the sentinel one stays for the pixel checks).
 */
async function save(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  await page.evaluate(() => {
    window.harness.background('neutral')
  })
  await writeFile(testInfo.outputPath(name), PNG.sync.write(await shot(page)))
  await page.evaluate(() => {
    window.harness.background('sentinel')
  })
}

function rgb(png: PNG, x: number, y: number): [number, number, number] {
  const k = 4 * (Math.floor(y) * png.width + Math.floor(x))
  return [png.data[k] ?? 0, png.data[k + 1] ?? 0, png.data[k + 2] ?? 0]
}

/** The largest difference of a channel. */
function diff(a: readonly number[], b: readonly number[]): number {
  return Math.max(...a.map((x, c) => Math.abs(x - (b[c] ?? 0))))
}

async function toPx(page: Page, um: [number, number]): Promise<[number, number]> {
  return page.evaluate((p) => window.harness.toPx(p), um)
}

function field(page: Page, id: string, t: number, map: string, range: Range) {
  return page.evaluate(([i, tt, m, r]) => window.harness.field(i, tt, m as 'viridis', r), [
    id,
    t,
    map,
    range,
  ] as const)
}

type Grid = typeof MESH

/** The um of vertex `v` (of the fixture's mesh, or of `mesh`). */
function vertex(v: number, mesh: Grid = MESH): [number, number] {
  return [mesh.vertices[2 * v] ?? 0, mesh.vertices[2 * v + 1] ?? 0]
}

/** The centroid of triangle `k`, or the point `f` of the way from it to its corner `c`. */
function inside(k: number, c = 0, f = 0): [number, number] {
  const corners = [0, 1, 2].map((i) => vertex(MESH.triangles[3 * k + i] ?? 0))
  const cx = corners.reduce((s, p) => s + p[0], 0) / 3
  const cy = corners.reduce((s, p) => s + p[1], 0) / 3
  const [x, y] = corners[c] ?? [cx, cy]
  return [cx + f * (x - cx), cy + f * (y - cy)]
}

/** The device pixels of the centroids of all triangles. */
async function centroids(page: Page, dpr: number): Promise<[number, number][]> {
  const out: [number, number][] = []
  for (let k = 0; k < N; k++) {
    const [x, y] = await toPx(page, inside(k))
    out.push([x * dpr, y * dpr])
  }
  return out
}

/** Whether a pixel within `r` device px of (x, y) is `colour` to `tolerance`. */
function near(png: PNG, x: number, y: number, r: number, colour: readonly number[]): number {
  let best = Infinity
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) best = Math.min(best, diff(rgb(png, x + dx, y + dy), colour))
  }
  return best
}

/**
 * A row through the middle of the fixture with field S (2 + 3 (x - X0) / 800) in viridis over
 * `range`: the largest difference of a pixel inside the mesh from the colour of the field at its
 * centre (exact P1), of a pixel outside from the page background, and the first and last device
 * column inside.
 */
async function checkRow(
  page: Page,
  png: PNG,
  dpr: number,
  [lo, hi]: [number, number],
): Promise<{
  worst: { at: number; by: number }
  outside: number
  first: number
  last: number
  y: number
}> {
  const [x0] = await toPx(page, [X0, Y0 + 200])
  const [x1] = await toPx(page, [X0 + 800, Y0 + 200])
  const y = 300 * dpr
  let first = -1
  let last = -1
  let worst = { at: -1, by: 0 }
  let outside = 0
  for (let i = 0; i < png.width; i++) {
    const [left, right] = [i / dpr, (i + 1) / dpr]
    if (left >= x0 && right <= x1) {
      const s = 2 + (3 * ((i + 0.5) / dpr - x0)) / (x1 - x0)
      const by = diff(rgb(png, i, y), sampleColormap(colormaps.viridis, (s - lo) / (hi - lo)))
      if (by > worst.by) worst = { at: i, by }
      if (first < 0) first = i
      last = i
    } else if (right <= x0 || left >= x1) {
      outside = Math.max(outside, diff(rgb(png, i, y), BACKGROUND))
    }
  }
  expect(first).toBeGreaterThanOrEqual(0)
  return { worst, outside, first, last, y }
}

for (const dpr of [1, 2]) {
  test.describe(`at device-pixel ratio ${String(dpr)}`, () => {
    test.use({ deviceScaleFactor: dpr, viewport: { width: 800, height: 600 } })

    test('renders_a_nodal_field', async ({ page }, testInfo) => {
      await open(page)
      await field(page, 'S', 0, 'viridis', [2, 5])
      await save(page, testInfo, 'nodal.png')
      const png = await shot(page)
      expect([png.width, png.height]).toEqual([800 * dpr, 600 * dpr])
      const row = await checkRow(page, png, dpr, [2, 5])
      // to the rounding of the output (half a level, and a little for the filter's weights);
      // texel centres off by half a texel would make it about 1.5
      expect(row.worst.by, `pixel ${String(row.worst.at)}`).toBeLessThanOrEqual(1)
      expect(row.outside).toBe(0)
      // the edge pixels are the ends of the map, within one step of the table
      const table = colormaps.viridis
      const step = tableStep(table)
      expect(diff(rgb(png, row.first, row.y), [...table.subarray(0, 3)])).toBeLessThanOrEqual(step)
      expect(diff(rgb(png, row.last, row.y), [...table.subarray(1020, 1023)])).toBeLessThanOrEqual(
        step,
      )
    })
  })
}

test.describe('at device-pixel ratio 1', () => {
  test.use({ viewport: { width: 800, height: 600 } })

  test('renders_cell_values_flat', async ({ page }, testInfo) => {
    await open(page)
    const values = fixtureCells(FIXTURE_CELL_VALUE, 1, N)
    const [lo, hi] = await page.evaluate(
      (name) => window.harness.cells(name, 1, 'magma', 'auto'),
      FIXTURE_CELL_VALUE,
    )
    expect([lo, hi]).toEqual([Math.min(...values), Math.max(...values)])
    const png = await shot(page)
    await save(page, testInfo, 'cells.png')
    const table = colormaps.magma
    for (let k = 0; k < N; k++) {
      const [x, y] = await toPx(page, inside(k))
      const centre = rgb(png, x, y)
      const t = ((values[k] ?? 0) - lo) / (hi - lo)
      expect(diff(centre, sampleColormap(table, t)), `triangle ${String(k)}`).toBeLessThanOrEqual(1)
      // flat: the same colour towards each corner
      for (let c = 0; c < 3; c++) {
        const [cx, cy] = await toPx(page, inside(k, c, 0.6))
        expect(rgb(png, cx, cy), `triangle ${String(k)} corner ${String(c)}`).toEqual(centre)
      }
    }
  })

  test('edges_and_tags_draw', async ({ page }, testInfo) => {
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    const base = await shot(page)
    const centres = await centroids(page, 1)
    const unchanged = (png: PNG) => centres.map(([x, y]) => diff(rgb(png, x, y), rgb(base, x, y)))

    // edges: darker along an interior edge, the same inside the triangles
    await page.evaluate(() => window.harness.layers({ edges: true }))
    const edges = await shot(page)
    await save(page, testInfo, 'edges.png')
    const a = vertex(2 * COLS + 4)
    const b = vertex(2 * COLS + 5)
    const [mx, my] = await toPx(page, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    const brightness = (p: readonly number[]) => p.reduce((s, x) => s + x, 0)
    let darkest = Infinity
    for (let dy = -1; dy <= 1; dy++) {
      darkest = Math.min(
        darkest,
        brightness(rgb(edges, mx, my + dy)) - brightness(rgb(base, mx, my + dy)),
      )
    }
    expect(darkest).toBeLessThan(-30)
    expect(Math.max(...unchanged(edges))).toBe(0)

    // an edge tag: its colour on the edges of triangle 0
    await page.evaluate(() => window.harness.layers({ edges: false, tags: ['wall'] }))
    const wall = await shot(page)
    await save(page, testInfo, 'wall.png')
    const corners = [0, 1, 2].map((i) => vertex(MESH.triangles[i] ?? 0))
    for (let c = 0; c < 3; c++) {
      const p = corners[c] ?? [0, 0]
      const q = corners[(c + 1) % 3] ?? [0, 0]
      const [x, y] = await toPx(page, [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])
      expect(near(wall, x, y, 2, tagColour('wall', TAGS)), `edge ${String(c)}`).toBeLessThanOrEqual(
        3,
      )
    }
    const far = unchanged(wall).filter((_, k) => k !== 0)
    expect(Math.max(...far)).toBe(0)

    // an area tag: its outline, the border of the mesh
    await page.evaluate(() => window.harness.layers({ tags: ['tissue'] }))
    const tissue = await shot(page)
    await save(page, testInfo, 'tissue.png')
    const [tx, ty] = await toPx(page, [X0 + 450, Y0])
    expect(near(tissue, tx, ty, 2, tagColour('tissue', TAGS))).toBeLessThanOrEqual(3)
    const [lx, ly] = await toPx(page, [X0, Y0 + 250])
    expect(near(tissue, lx, ly, 2, tagColour('tissue', TAGS))).toBeLessThanOrEqual(3)
    expect(Math.max(...unchanged(tissue))).toBe(0)

    // all off: the field as before
    await page.evaluate(() => window.harness.layers({ tags: [] }))
    expect((await shot(page)).data.equals(base.data)).toBe(true)
  })

  test('a_range_narrower_than_the_data_saturates_where_the_field_does', async ({ page }) => {
    // S runs from 2 to 5 over 800 um: the range [2, 2.03] ends 8 um from the left edge, inside
    // the first column of triangles, whose other vertices lie 100 times the range beyond it
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 2.03])
    const png = await shot(page)
    const row = await checkRow(page, png, 1, [2, 2.03])
    expect(row.worst.by, `pixel ${String(row.worst.at)}`).toBeLessThanOrEqual(1)
    // the first pixel at the high end of the map is where the field reaches 2.03
    const high = [...colormaps.viridis.subarray(1020, 1023)]
    let saturated = row.first
    while (saturated < row.last && diff(rgb(png, saturated, row.y), high) > 1) saturated++
    const [boundary] = await toPx(page, [X0 + 8, Y0 + 200])
    expect(Math.abs(saturated - boundary)).toBeLessThanOrEqual(1.5)
  })

  test('switching_stores_keeps_edges_and_tags', async ({ page }) => {
    // edges and tags on, then another mesh with the same tag names, then the first one again:
    // each draws (no WebGPU validation error, which would be a console error), with its tag
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    await page.evaluate(() => window.harness.layers({ edges: true, tags: ['wall'] }))
    for (const [store, mesh] of [
      [otherUrl, OTHER],
      [url, MESH],
      [url, MESH],
    ] as const) {
      await page.evaluate((u) => window.harness.open(u), store)
      await field(page, 'S', 0, 'viridis', 'auto')
      const png = await shot(page)
      const corners = [0, 1, 2].map((i) => vertex(mesh.triangles[i] ?? 0, mesh))
      for (let c = 0; c < 3; c++) {
        const p = corners[c] ?? [0, 0]
        const q = corners[(c + 1) % 3] ?? [0, 0]
        const [x, y] = await toPx(page, [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])
        expect(
          near(png, x, y, 2, tagColour('wall', TAGS)),
          `${store} edge ${String(c)}`,
        ).toBeLessThanOrEqual(3)
      }
    }
  })

  test('destroy_releases_the_device', async ({ page }) => {
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    // destroyed twice (the second does nothing); a draw after it resolves without drawing
    expect(await page.evaluate(() => window.harness.destroy())).toEqual({
      draw: 'resolved',
      lost: 'destroyed',
      configured: false,
    })
    expect(await page.evaluate(() => window.harness.events)).toEqual([])
  })

  test('a_device_not_restored_rejects_the_draws', async ({ page }) => {
    // no adapter after the loss: the renderer tries 5 times over about 7 s, then gives up, says
    // so on the console and rejects the draws waiting and those after
    test.setTimeout(30_000)
    expectedErrors = [/WebGPU device lost and not restored/]
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    const settled = await page.evaluate(async () => {
      window.harness.failAdapters()
      window.harness.loseDevice()
      // a draw asked for once the loss is known (one before may race it and draw nothing)
      while (!window.harness.events.includes('lost')) {
        await new Promise((done) => setTimeout(done, 10))
      }
      const waiting = window.harness.draw()
      return [await waiting, await window.harness.draw()]
    })
    expect(settled).toEqual([
      expect.stringMatching(/^rejected: .*not restored/),
      expect.stringMatching(/^rejected: .*not restored/),
    ])
    expect(await page.evaluate(() => window.harness.events)).toEqual(['lost'])
  })

  test('a_new_device_pixel_ratio_resizes_the_backing_store', async ({ page }) => {
    // Chromium's emulated ratio leaves the device-pixel-content-box (and so the ResizeObserver)
    // as it was, and fires no change of the resolution media query either; the harness fires it,
    // as a browser does when the ratio changes, and that resizes
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    const cdp = await page.context().newCDPSession(page)
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 800,
      height: 600,
      deviceScaleFactor: 2,
      mobile: false,
    })
    await page.waitForFunction(() => devicePixelRatio === 2)
    await page.evaluate(() => {
      window.harness.resolutionChanged()
    })
    await page.waitForFunction(() => document.querySelector('canvas')?.width === 1600)
    await page.evaluate(() => window.harness.draw())
    // Playwright's screenshot keeps its own ratio of the context (1): the page's, from CDP
    const { data } = await cdp.send('Page.captureScreenshot', {
      format: 'png',
      clip: { x: 0, y: 0, width: 800, height: 600, scale: 1 },
    })
    const png = PNG.sync.read(Buffer.from(data, 'base64'))
    expect(png.width).toBe(1600)
    const row = await checkRow(page, png, 2, [2, 5])
    expect(row.worst.by, `pixel ${String(row.worst.at)}`).toBeLessThanOrEqual(1)
  })

  test('device_loss_recovers', async ({ page }) => {
    await open(page)
    await field(page, 'S', 0, 'viridis', [2, 5])
    await page.evaluate(() => window.harness.layers({ edges: true, tags: ['wall'] }))
    const before = await shot(page)
    await page.evaluate(async () => {
      const restored = window.harness.restored()
      window.harness.loseDevice()
      await restored
    })
    expect(await page.evaluate(() => window.harness.events)).toEqual(['lost', 'restored'])
    await page.evaluate(() => window.harness.layers({}))
    const after = await shot(page)
    expect(after.data.equals(before.data)).toBe(true)
    // and it goes on drawing what it is given
    await field(page, 'S', 0, 'magma', [2, 5])
    const magma = await shot(page)
    const [x, y] = await toPx(page, inside(N - 1))
    const t = (inside(N - 1)[0] - X0) / 800
    expect(diff(rgb(magma, x, y), sampleColormap(colormaps.magma, t))).toBeLessThanOrEqual(1)
  })
})

test.describe('a store of voxstrata run', () => {
  const run = process.env[LOBULE_RUN_ENV]
  test.skip(run === undefined, 'needs target/release/voxstrata (scripts/check.sh)')
  test.use({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 2 })

  test('renders_a_voxstrata_run', async ({ page }, testInfo) => {
    // the store of the global setup: the default lobule with the SPT model, 10 min
    if (run === undefined) return
    const lobule = await serve(run)
    const store = `${lobule.url}result.zarr`
    const last = LOBULE_TIMES.length - 1

    await page.goto('/e2e/harness/render.html')
    await page.waitForFunction(() => 'harness' in window)
    const meta = await page.evaluate((u) => window.harness.open(u), store)
    const id = meta.fields[0]?.id ?? ''
    const edgeTags = meta.tags.filter((tag) => tag.dim === 1).map((tag) => tag.name)
    await field(page, id, last, 'viridis', 'auto')
    await page.evaluate((tags) => window.harness.layers({ tags }), edgeTags)
    const fieldShot = await shot(page)
    // non-uniform, and the mesh covers most of a row through the middle (the central vein
    // is a hole in it)
    const colours = new Set<string>()
    let covered = 0
    for (let i = 0; i < fieldShot.width; i++) {
      const pixel = rgb(fieldShot, i, 600)
      colours.add(pixel.join())
      if (diff(pixel, BACKGROUND) > 0) covered++
    }
    expect(colours.size).toBeGreaterThan(40)
    expect(covered / fieldShot.width).toBeGreaterThan(0.5)
    await save(page, testInfo, 'lobule-field.png')

    const cellValue = meta.cell_values[0]
    if (cellValue) {
      await page.evaluate(([name, t]) => window.harness.cells(name, t, 'magma', 'auto'), [
        cellValue,
        last,
      ] as const)
      await save(page, testInfo, 'lobule-cells.png')
    }
    await field(page, id, last, 'viridis', 'auto')
    await page.evaluate(() => window.harness.layers({ edges: true }))
    await page.evaluate(() => window.harness.zoom([400, 300], 8))
    await save(page, testInfo, 'lobule-zoomed.png')
    await lobule.close()
  })
})

test.describe('a 3D store on its slice', () => {
  test.use({ viewport: { width: 800, height: 600 } })

  /**
   * The canvas px of the plane's point (u, w) um, its axes' coordinates (`planeAxes`), on a slice
   * across `axis` (z, whose picture has y downwards; on x and y z points up).
   */
  const px = (page: Page, u: number, w: number, axis: Axis = 2) =>
    toPx(page, toPicture([u, w], axis))

  test('renders_a_slice_of_tetrahedra', async ({ page }, testInfo) => {
    await open(page, boxUrl)
    // between the layers of vertices: z = 222 um cuts the tetrahedra in triangles and quads
    const z = 222
    const sliced = await page.evaluate((p) => window.harness.slice(2, p), z)
    expect(sliced?.slots).toBeGreaterThan(0)
    const range: [number, number] = [0.5, 2.5]
    await field(page, 'S', 0, 'viridis', range)
    const png = await shot(page)
    await save(page, testInfo, 'slice-field.png')
    // S at the pixel's centre on the plane: (x + 2 y + 3 z) / 1000, exact P1 within each cut
    const [x0, y0] = await px(page, 0, 0)
    const [x1, y1] = await px(page, L, L)
    let worst = 0
    let inside = 0
    let outside = 0
    for (let j = 0; j < png.height; j += 7) {
      for (let i = 0; i < png.width; i += 7) {
        const [l, r, t, b] = [i, i + 1, j, j + 1]
        if (l >= x0 && r <= x1 && t >= y0 && b <= y1) {
          const x = ((i + 0.5 - x0) / (x1 - x0)) * L
          const y = ((j + 0.5 - y0) / (y1 - y0)) * L
          const s = box3dField('S', x, y, z, 0)
          const expected = sampleColormap(colormaps.viridis, (s - range[0]) / (range[1] - range[0]))
          worst = Math.max(worst, diff(rgb(png, i, j), expected))
          inside++
        } else if (r <= x0 - 1 || l >= x1 + 1 || b <= y0 - 1 || t >= y1 + 1) {
          outside = Math.max(outside, diff(rgb(png, i, j), BACKGROUND))
        }
      }
    }
    expect(inside).toBeGreaterThan(1000)
    expect(worst).toBeLessThanOrEqual(1)
    expect(outside).toBe(0)
  })

  test('cell_values_flat_per_tetrahedron', async ({ page }, testInfo) => {
    await open(page, boxUrl)
    const z = 222
    await page.evaluate((p) => window.harness.slice(2, p), z)
    const [lo, hi] = await page.evaluate(
      (name) => window.harness.cells(name, 0, 'magma', 'auto'),
      FIXTURE_CELL_VALUE,
    )
    const png = await shot(page)
    await save(page, testInfo, 'slice-cells.png')
    // each triangle of the cut at its centroid, and towards its corners: its tetrahedron's value
    const { vertices, cells, centroids } = box3dMesh(BOX_N)
    const slice = sliceTets(vertices, cells, 2, z)
    let checked = 0
    for (let q = 0; q < slice.tet.length; q++) {
      const corners = [0, 1, 2].map((k) => {
        const p = slice.triangles[3 * q + k] ?? 0
        return [slice.points[2 * p] ?? 0, slice.points[2 * p + 1] ?? 0] as const
      })
      const at = await Promise.all(corners.map(([u, w]) => px(page, u, w)))
      const cx = at.reduce((s, p) => s + p[0], 0) / 3
      const cy = at.reduce((s, p) => s + p[1], 0) / 3
      // only triangles with room for a pixel 3 px inside each side
      const doubled = Math.abs(
        ((at[1]?.[0] ?? 0) - (at[0]?.[0] ?? 0)) * ((at[2]?.[1] ?? 0) - (at[0]?.[1] ?? 0)) -
          ((at[2]?.[0] ?? 0) - (at[0]?.[0] ?? 0)) * ((at[1]?.[1] ?? 0) - (at[0]?.[1] ?? 0)),
      )
      const sides = [0, 1, 2].map((k) => {
        const a = at[k] ?? [0, 0]
        const b = at[(k + 1) % 3] ?? [0, 0]
        return Math.hypot(b[0] - a[0], b[1] - a[1])
      })
      if (doubled / Math.max(...sides) < 8) continue
      const c = slice.tet[q] ?? 0
      const [x = 0, y = 0, zc = 0] = centroids.subarray(3 * c, 3 * c + 3)
      const value = box3dCells(x, y, zc, 0)
      const expected = sampleColormap(colormaps.magma, (value - lo) / (hi - lo))
      const centre = rgb(png, cx, cy)
      expect(diff(centre, expected), `triangle ${String(q)}`).toBeLessThanOrEqual(1)
      for (const [ax, ay] of at) {
        const tx = cx + 0.5 * (ax - cx)
        const ty = cy + 0.5 * (ay - cy)
        expect(rgb(png, tx, ty), `triangle ${String(q)} towards a corner`).toEqual(centre)
      }
      checked++
    }
    expect(checked).toBeGreaterThan(50)
  })

  test('a_slice_recovers_from_a_device_loss', async ({ page }) => {
    // the slicer of the lost device goes with it: the restored renderer slices on the new one
    await open(page, boxUrl)
    await page.evaluate(() => window.harness.slice(1, 222))
    await field(page, 'S', 0, 'viridis', [0.5, 2.5])
    await page.evaluate(() => window.harness.layers({ edges: true, tags: ['portal_wall'] }))
    const before = await shot(page)
    await page.evaluate(async () => {
      const restored = window.harness.restored()
      window.harness.loseDevice()
      await restored
    })
    expect(await page.evaluate(() => window.harness.events)).toEqual(['lost', 'restored'])
    await page.evaluate(() => window.harness.layers({}))
    // the same picture: the GPU appends the cut's segments in an order of its own, and where two
    // lines overlap the rounding of their blending can differ by a level
    const after = await shot(page)
    let changed = 0
    let most = 0
    for (let k = 0; k < after.data.length; k += 4) {
      const by = diff([...after.data.subarray(k, k + 3)], [...before.data.subarray(k, k + 3)])
      if (by > 0) changed++
      most = Math.max(most, by)
    }
    expect(most).toBeLessThanOrEqual(1)
    expect(changed).toBeLessThan(0.001 * after.width * after.height)
    // and slices on
    const sliced = await page.evaluate(() => window.harness.slice(2, 111))
    expect(sliced?.plane).toEqual({ axis: 2, position: 111 })
    expect((await shot(page)).data.equals(before.data)).toBe(false)
  })

  test('a_slice_which_fails_rejects_its_draws_and_says_so', async ({ page }) => {
    // not a lost device: the read-back of the slots fails once; the draw of that plane fails with
    // the error, which the console tells, and the next plane slices as before
    await open(page, boxUrl)
    await page.evaluate(() => window.harness.slice(2, 222))
    expectedErrors = [/The slice of the mesh failed: no read-back/]
    const failed = await page.evaluate(async () => {
      const map = Object.getOwnPropertyDescriptor(GPUBuffer.prototype, 'mapAsync')
        ?.value as GPUBuffer['mapAsync']
      GPUBuffer.prototype.mapAsync = function () {
        GPUBuffer.prototype.mapAsync = map
        return Promise.reject(new Error('no read-back'))
      }
      try {
        await window.harness.slice(2, 111)
        return 'resolved'
      } catch (error) {
        return String(error)
      }
    })
    expect(failed).toContain('no read-back')
    expect(errors.some((e) => e.includes('The slice of the mesh failed: no read-back'))).toBe(true)
    const sliced = await page.evaluate(() => window.harness.slice(2, 333))
    expect(sliced?.plane).toEqual({ axis: 2, position: 333 })
  })

  test('a_new_axis_shows_no_frame_of_the_old_one_while_it_is_sliced', async ({ page }) => {
    // the read-backs slowed: a slice along z is under way when the axis changes to x; the plane
    // of z which settles then is not drawn under the picture axes of x, so the one frame is x's
    await open(page, boxUrl)
    await page.evaluate(() => window.harness.slice(2, 222))
    const { frames, sliced } = await page.evaluate(async () => {
      const map = Object.getOwnPropertyDescriptor(GPUBuffer.prototype, 'mapAsync')
        ?.value as GPUBuffer['mapAsync']
      GPUBuffer.prototype.mapAsync = function (...args) {
        return new Promise((done) => setTimeout(done, 300)).then(() => map.apply(this, args))
      }
      const texture = Object.getOwnPropertyDescriptor(
        GPUCanvasContext.prototype,
        'getCurrentTexture',
      )?.value as GPUCanvasContext['getCurrentTexture']
      let frames = 0
      GPUCanvasContext.prototype.getCurrentTexture = function () {
        frames++
        return texture.call(this)
      }
      try {
        const along = window.harness.slice(2, 300)
        // its frame asked the slice of z = 300 (two animation frames: the render, then a margin)
        await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))
        frames = 0
        const across = window.harness.slice(0, 300)
        const [, sliced] = await Promise.all([along, across])
        return { frames, sliced }
      } finally {
        GPUBuffer.prototype.mapAsync = map
        GPUCanvasContext.prototype.getCurrentTexture = texture
      }
    })
    expect(sliced?.plane).toEqual({ axis: 0, position: 300 })
    expect(frames).toBe(1)
  })

  test('a_slice_which_fails_rejects_only_the_draws_asked_for_before', async ({ page }) => {
    // a plane asked for after the failure, while the renderer waits to tell a failure from a
    // lost device, is drawn; the draw of the plane which failed still fails
    await open(page, boxUrl)
    await page.evaluate(() => window.harness.slice(2, 222))
    expectedErrors = [/The slice of the mesh failed: no read-back/]
    const [first, later] = await page.evaluate(async () => {
      const map = Object.getOwnPropertyDescriptor(GPUBuffer.prototype, 'mapAsync')
        ?.value as GPUBuffer['mapAsync']
      let refused: () => void = () => undefined
      const refusal = new Promise<void>((done) => (refused = done))
      GPUBuffer.prototype.mapAsync = function () {
        GPUBuffer.prototype.mapAsync = map
        refused()
        return Promise.reject(new Error('no read-back'))
      }
      const outcome = (draw: Promise<unknown>) =>
        draw.then(
          (sliced) => JSON.stringify(sliced),
          (error: unknown) => String(error),
        )
      const first = outcome(window.harness.slice(2, 111))
      await refusal
      await new Promise((done) => setTimeout(done, 50))
      const later = outcome(window.harness.slice(2, 333))
      return Promise.all([first, later])
    })
    expect(first).toContain('no read-back')
    expect(JSON.parse(later)).toMatchObject({ plane: { axis: 2, position: 333 } })
  })

  test('thin_cuts_draw_their_edges_as_one', async ({ page }, testInfo) => {
    await open(page, boxUrl)
    // z = 301 um, just above a layer of faces: the tetrahedra on the faces give their triangles
    // (a little smaller), those on an edge of them thin strips along it, 1 um wide. The sides of
    // a strip are drawn at half each (a strip below 2 px on screen counts nothing, the triangle
    // beyond fully), so across the edge the darkening is that of one edge, as at z = 300, not
    // that of two lines side by side.
    await page.evaluate(() => window.harness.slice(2, 301))
    await field(page, 'S', 0, 'viridis', [0.5, 2.5])
    const base = await shot(page)
    await page.evaluate(() => window.harness.layers({ edges: true }))
    const edges = await shot(page)
    await save(page, testInfo, 'slice-thin-edges.png')
    const [ex, ey] = await px(page, 150, 262.5)
    const brightness = (p: readonly number[]) => p.reduce((s, x) => s + x, 0)
    let darkening = 0
    for (let dx = -3; dx <= 3; dx++) {
      darkening += 1 - brightness(rgb(edges, ex + dx, ey)) / brightness(rgb(base, ex + dx, ey))
    }
    const alpha = SLICE_EDGE_STYLE.colour[3]
    expect(darkening).toBeGreaterThan(0.75 * alpha)
    expect(darkening).toBeLessThan(1.3 * alpha)
  })

  test('edges_once_and_walls_on_a_slice', async ({ page }, testInfo) => {
    await open(page, boxUrl)
    // z = 300 um holds a layer of faces: the cut is their triangles, each edge between two
    await page.evaluate(() => window.harness.slice(2, 300))
    await field(page, 'S', 0, 'viridis', [0.5, 2.5])
    const base = await shot(page)
    await page.evaluate(() => window.harness.layers({ edges: true }))
    const edges = await shot(page)
    await save(page, testInfo, 'slice-edges.png')
    // an edge of the grid x = 150 um between two cut triangles, drawn once: across it the
    // darkening sums to the edges' opacity times their width of 1 px (twice drawn: 1.8 times it)
    const [ex, ey] = await px(page, 150, 262.5)
    const brightness = (p: readonly number[]) => p.reduce((s, x) => s + x, 0)
    let darkening = 0
    for (let dx = -3; dx <= 3; dx++) {
      darkening += 1 - brightness(rgb(edges, ex + dx, ey)) / brightness(rgb(base, ex + dx, ey))
    }
    const alpha = EDGE_STYLE.colour[3]
    expect(darkening).toBeGreaterThan(0.75 * alpha)
    expect(darkening).toBeLessThan(1.3 * alpha)
    // the walls: portal_wall crosses the plane along x = 0, central_wall along x = L
    await page.evaluate(() =>
      window.harness.layers({ edges: false, tags: ['portal_wall', 'central_wall'] }),
    )
    const walls = await shot(page)
    await save(page, testInfo, 'slice-walls.png')
    const [lx, ly] = await px(page, 0, 300)
    const [rx, ry] = await px(page, L, 300)
    expect(near(walls, lx, ly, 2, tagColour('portal_wall', BOX3D_TAGS))).toBeLessThanOrEqual(3)
    expect(near(walls, rx, ry, 2, tagColour('central_wall', BOX3D_TAGS))).toBeLessThanOrEqual(3)
    // central_wall in the plane x = L (the highest bound): its border outlined, its inside not
    await page.evaluate((side) => window.harness.slice(0, side), L)
    const inPlane = await shot(page)
    await save(page, testInfo, 'slice-wall-in-plane.png')
    for (const [u, w] of [
      [L / 2, 0],
      [0, L / 2],
      [L, L / 3],
      [L / 4, L],
    ] as const) {
      const [bx, by] = await px(page, u, w, 0)
      expect(
        near(inPlane, bx, by, 2, tagColour('central_wall', BOX3D_TAGS)),
        `${String(u)},${String(w)}`,
      ).toBeLessThanOrEqual(3)
    }
    const [mx, my] = await px(page, L / 2, L / 2, 0)
    expect(near(inPlane, mx, my, 4, tagColour('central_wall', BOX3D_TAGS))).toBeGreaterThan(40)
    // and portal_wall at x = 0, the lowest bound, alike
    await page.evaluate(() => window.harness.slice(0, 0))
    const low = await shot(page)
    const [px0, py0] = await px(page, L / 2, 0, 0)
    expect(near(low, px0, py0, 2, tagColour('portal_wall', BOX3D_TAGS))).toBeLessThanOrEqual(3)
    const [qx, qy] = await px(page, L / 2, L / 2, 0)
    expect(near(low, qx, qy, 4, tagColour('portal_wall', BOX3D_TAGS))).toBeGreaterThan(40)
  })
})
