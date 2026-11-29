// The renderer in Chromium with WebGPU (SwiftShader): the pixels of a synthetic store against
// what the colormap says they are, read from screenshots of the canvas (what a user sees).
import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { FIXTURE_CELL_VALUE, fixtureCells, writeFixtureResult } from '../scripts/fixture-result'
import { colormaps, sampleColormap, tableStep } from '../src/gpu/colormap'
import { tagColour } from '../src/gpu/style'
import { serve, type Served } from '../test/http'
import type { Range } from './harness/render'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const SLIDESIM = join(REPO, 'target/release/slidesim')

/** The page background of the harness (render.html), which no colormap entry has. */
const BACKGROUND = [240, 128, 0] as const

/** The fixture's scene: 800 x 400 um at slide-frame magnitudes. */
const X0 = 30_000
const Y0 = 20_000
const COLS = 9
const ROWS = 5
const SPACING = 100

/**
 * A grid of `COLS` x `ROWS` vertices `SPACING` um apart from (X0, Y0), the interior ones moved
 * off the grid, two triangles per square with alternating diagonals.
 */
function mesh(): { vertices: Float64Array; triangles: Uint32Array } {
  const vertices: number[] = []
  for (let i = 0; i < ROWS; i++) {
    for (let j = 0; j < COLS; j++) {
      const inside = i > 0 && i < ROWS - 1 && j > 0 && j < COLS - 1
      vertices.push(
        X0 + SPACING * j + (inside ? 23 * Math.sin(1.7 * i + 0.3 * j) : 0),
        Y0 + SPACING * i + (inside ? 19 * Math.cos(1.1 * i + 2.3 * j) : 0),
      )
    }
  }
  const triangles: number[] = []
  for (let i = 0; i + 1 < ROWS; i++) {
    for (let j = 0; j + 1 < COLS; j++) {
      const a = i * COLS + j
      if ((i + j) % 2 === 0) triangles.push(a, a + 1, a + COLS + 1, a, a + COLS + 1, a + COLS)
      else triangles.push(a, a + 1, a + COLS, a + 1, a + COLS + 1, a + COLS)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

const MESH = mesh()
const V = MESH.vertices.length / 2
const N = MESH.triangles.length / 3

/** Field S: linear in x, 2 on the left edge, 5 on the right. P: linear in y. */
function linearField(id: string): Float64Array {
  return Float64Array.from({ length: V }, (_, v) => {
    const x = MESH.vertices[2 * v] ?? 0
    const y = MESH.vertices[2 * v + 1] ?? 0
    return id === 'S' ? 2 + (3 * (x - X0)) / 800 : 7 - (3 * (y - Y0)) / 400
  })
}

let dir: string
let server: Served
let url: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-e2e-'))
  await writeFixtureResult(join(dir, 'linear'), {
    ...MESH,
    times: [0, 60],
    written: 2,
    field: (id) => linearField(id),
  })
  server = await serve(dir)
  url = `${server.url}linear/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test: the renderer puts WebGPU's uncaptured errors there.
let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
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

/** Keeps a screenshot with the test's results, for the review by eye. */
async function save(testInfo: TestInfo, name: string, png: PNG): Promise<void> {
  await writeFile(testInfo.outputPath(name), PNG.sync.write(png))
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

/** The um of vertex `v`. */
function vertex(v: number): [number, number] {
  return [MESH.vertices[2 * v] ?? 0, MESH.vertices[2 * v + 1] ?? 0]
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

for (const dpr of [1, 2]) {
  test.describe(`at device-pixel ratio ${String(dpr)}`, () => {
    test.use({ deviceScaleFactor: dpr, viewport: { width: 800, height: 600 } })

    test('renders_a_nodal_field', async ({ page }, testInfo) => {
      await open(page)
      await field(page, 'S', 0, 'viridis', [2, 5])
      const png = await shot(page)
      await save(testInfo, 'nodal.png', png)
      expect([png.width, png.height]).toEqual([800 * dpr, 600 * dpr])
      const [x0] = await toPx(page, [X0, Y0 + 200])
      const [x1] = await toPx(page, [X0 + 800, Y0 + 200])
      const table = colormaps.viridis
      const step = tableStep(table)
      // a row through the middle: every pixel inside the mesh is the colour of the linear field
      // at its centre, those outside the page background
      const y = 300 * dpr
      let first: number | undefined
      let last: number | undefined
      let worst = { at: -1, by: 0 }
      let outside = 0
      for (let i = 0; i < png.width; i++) {
        const [left, right] = [i / dpr, (i + 1) / dpr]
        if (left >= x0 && right <= x1) {
          const t = ((i + 0.5) / dpr - x0) / (x1 - x0)
          const by = diff(rgb(png, i, y), sampleColormap(table, t))
          if (by > worst.by) worst = { at: i, by }
          first ??= i
          last = i
        } else if (right <= x0 || left >= x1) {
          outside = Math.max(outside, diff(rgb(png, i, y), BACKGROUND))
        }
      }
      // to the rounding of the output (half a level, and a little for the filter's weights);
      // texel centres off by half a texel would make it about 1.5
      expect(worst.by, `pixel ${String(worst.at)}`).toBeLessThanOrEqual(1)
      expect(outside).toBe(0)
      expect(first).toBeDefined()
      expect(last).toBeDefined()
      // the edge pixels are the ends of the map, within one step of the table
      expect(diff(rgb(png, first ?? 0, y), [...table.subarray(0, 3)])).toBeLessThanOrEqual(step)
      expect(diff(rgb(png, last ?? 0, y), [...table.subarray(1020, 1023)])).toBeLessThanOrEqual(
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
    await save(testInfo, 'cells.png', png)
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
    await save(testInfo, 'edges.png', edges)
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
    await save(testInfo, 'wall.png', wall)
    const corners = [0, 1, 2].map((i) => vertex(MESH.triangles[i] ?? 0))
    for (let c = 0; c < 3; c++) {
      const p = corners[c] ?? [0, 0]
      const q = corners[(c + 1) % 3] ?? [0, 0]
      const [x, y] = await toPx(page, [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])
      expect(near(wall, x, y, 2, tagColour('wall')), `edge ${String(c)}`).toBeLessThanOrEqual(3)
    }
    const far = unchanged(wall).filter((_, k) => k !== 0)
    expect(Math.max(...far)).toBe(0)

    // an area tag: its outline, the border of the mesh
    await page.evaluate(() => window.harness.layers({ tags: ['tissue'] }))
    const tissue = await shot(page)
    await save(testInfo, 'tissue.png', tissue)
    const [tx, ty] = await toPx(page, [X0 + 450, Y0])
    expect(near(tissue, tx, ty, 2, tagColour('tissue'))).toBeLessThanOrEqual(3)
    const [lx, ly] = await toPx(page, [X0, Y0 + 250])
    expect(near(tissue, lx, ly, 2, tagColour('tissue'))).toBeLessThanOrEqual(3)
    expect(Math.max(...unchanged(tissue))).toBe(0)

    // all off: the field as before
    await page.evaluate(() => window.harness.layers({ tags: [] }))
    expect((await shot(page)).data.equals(base.data)).toBe(true)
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

test.describe('a store of slidesim run', () => {
  test.skip(!existsSync(SLIDESIM), 'needs target/release/slidesim (scripts/check.sh)')
  test.use({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 2 })

  test('renders_a_slidesim_run', async ({ page }, testInfo) => {
    // The default lobule with the SPT model, for 3 outputs over 10 min (as the source's test).
    const lobules = join(REPO, 'testdata/studies/lobules')
    const study = JSON.parse(await readFile(join(lobules, 'spt_quick.study.json'), 'utf8')) as {
      scene: string
      cells: { model: string }
      time: { end: number; outputs: number[] }
    }
    study.scene = join(lobules, study.scene)
    study.cells.model = join(lobules, study.cells.model)
    study.time.end = 600
    study.time.outputs = [0, 300, 600]
    const run = join(dir, 'run')
    const file = join(dir, 'run.study.json')
    await writeFile(file, JSON.stringify(study))
    const done = spawnSync(SLIDESIM, ['run', file, '--out', run], {
      encoding: 'utf8',
      timeout: 120_000,
      env: { ...process.env, HWLOC_COMPONENTS: '-gl' },
    })
    expect(done.status, `${done.stdout}\n${done.stderr}`).toBe(0)
    const store = `${server.url}${relative(dir, join(run, 'result.zarr'))}`

    await page.goto('/e2e/harness/render.html')
    await page.waitForFunction(() => 'harness' in window)
    const meta = await page.evaluate((u) => window.harness.open(u), store)
    const id = meta.fields[0]?.id ?? ''
    const edgeTags = meta.tags.filter((tag) => tag.dim === 1).map((tag) => tag.name)
    await field(page, id, 2, 'viridis', 'auto')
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
    await save(testInfo, 'lobule-field.png', fieldShot)

    const cellValue = meta.cell_values[0]
    if (cellValue) {
      await page.evaluate((name) => window.harness.cells(name, 2, 'magma', 'auto'), cellValue)
      await save(testInfo, 'lobule-cells.png', await shot(page))
    }
    await field(page, id, 2, 'viridis', 'auto')
    await page.evaluate(() => window.harness.layers({ edges: true }))
    await page.evaluate(() => window.harness.zoom([400, 300], 8))
    await save(testInfo, 'lobule-zoomed.png', await shot(page))
  })
})
