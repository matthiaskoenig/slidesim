// The pressure lines and the flow arrows of the 2D view (Chromium with WebGPU on SwiftShader): on
// the renderer's harness against the CPU's geometry (flow2d.ts), a linear pressure drawn as
// straight lines evenly spaced, a uniform velocity as parallel equal arrows along it, none for
// none, the arrows thinned as the view zooms out, on the slice of a 3D result too; in the app,
// the controls and the URL (`plines=1`, `arrows=1`, `aop=`) only with a perfusion, the legend,
// the slice of a 3D result, and the live 2D demo with them on (where the browser build exists: it
// needs the perfusion the demo's worker posts). With them off nothing moves.
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  fixtureBox3d,
  fixtureFlow,
  fixtureGrid,
  GRID,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import {
  arrowLength,
  arrowScale,
  LONGEST,
  SPEED_SPAN,
  speedPlace,
} from '../src/flow/reference-speed'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { ARROW_MIN_PX, ARROW_SPACING, arrowLevel } from '../src/gpu/flow2d'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'
import { formatQuantity } from '../src/ui/format'
import { contourLevels } from '../src/flow/pressure-levels'
import { ARROW_STYLE } from '../src/gpu/flow2d-style'
import type { Flow } from '../src/source/types'
import { BUNDLE_MS, bundleSite, HAS_BROWSER_BUILD, LIVE_PAGE, stopIfRunning } from './live-site'

/** `a[i]`, NaN past its end. */
const at = (a: ArrayLike<number>, i: number) => a[i] ?? NaN

const MESH = fixtureGrid()
const V = MESH.vertices.length / 2
const N = MESH.triangles.length / 3
const { x0: X0, y0: Y0 } = GRID
const TIMES = [0, 60]
const BOX_N = 6
/** The page background of the harness (flow2d.html), which no colormap entry has. */
const BACKGROUND = [240, 128, 0] as const
const CANVAS = '.mesh-view canvas'

/** A pressure linear in x (1000 Pa on the left, 200 on the right) and one velocity everywhere. */
function gridFlow(vx: number, vy: number): Flow {
  const pressure = Float64Array.from(
    { length: V },
    (_, v) => 1000 - (at(MESH.vertices, 2 * v) - X0),
  )
  const velocity = new Float64Array(2 * N)
  for (let c = 0; c < N; c++) velocity.set([vx, vy], 2 * c)
  return { pressure, velocity }
}

let dir: string
let server: Served
let linearUrl: string
let stillUrl: string
let fixtureUrl: string
let plainUrl: string
let boxUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-flow2d-'))
  const grid = { ...MESH, times: TIMES, written: TIMES.length }
  await writeFixtureResult(join(dir, 'linear'), { ...grid, flow: gridFlow(3, -4) })
  await writeFixtureResult(join(dir, 'still'), { ...grid, flow: gridFlow(0, 0) })
  await writeFixtureResult(join(dir, 'fixture'), {
    ...grid,
    flow: fixtureFlow(2, MESH.vertices, MESH.triangles),
  })
  await writeFixtureResult(join(dir, 'plain'), grid)
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: TIMES, written: 2, flow: true })
  server = await serve(dir)
  linearUrl = `${server.url}linear/result.zarr`
  stillUrl = `${server.url}still/result.zarr`
  fixtureUrl = `${server.url}fixture/result.zarr`
  plainUrl = `${server.url}plain/result.zarr`
  boxUrl = `${server.url}box/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

// No console errors in any test.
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

async function openHarness(page: Page, store: string): Promise<void> {
  await page.goto('/e2e/harness/flow2d.html')
  await page.waitForFunction(() => 'flowHarness' in window)
  await page.evaluate((u) => window.flowHarness.open(u), store)
}

function layers(page: Page, options: Parameters<Window['flowHarness']['layers']>[0]) {
  return page.evaluate((o) => window.flowHarness.layers(o), options)
}

async function canvasShot(page: Page, canvas = 'canvas', panel = 0): Promise<PNG> {
  return PNG.sync.read(await page.locator(canvas).nth(panel).screenshot({ animations: 'disabled' }))
}

function rgb(png: PNG, x: number, y: number): [number, number, number] {
  const k = 4 * (Math.round(y) * png.width + Math.round(x))
  return [png.data[k] ?? 0, png.data[k + 1] ?? 0, png.data[k + 2] ?? 0]
}

/** The largest difference of a channel. */
function diff(a: readonly number[], b: readonly number[]): number {
  return Math.max(...a.map((x, c) => Math.abs(x - (b[c] ?? 0))))
}

/** The least difference from `colour` of a pixel within one of `at`. */
function nearest(png: PNG, [x, y]: [number, number], colour: readonly number[]): number {
  let best = Infinity
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) best = Math.min(best, diff(rgb(png, x + dx, y + dy), colour))
  }
  return best
}

/** The pixels of `a` and `b` which differ. */
function differing(a: PNG, b: PNG): number {
  let count = 0
  for (let k = 0; k < a.data.length; k += 4) {
    if (diff([...a.data.subarray(k, k + 3)], [...b.data.subarray(k, k + 3)]) > 0) count++
  }
  return count
}

/**
 * The core of a pressure line over the sentinel or a dark slice: the white core is the only blue
 * there is (the sentinel has none, the halo darkens).
 */
const isLine = (c: readonly number[]) => (c[2] ?? 0) >= 100

/** The centres of the runs of line pixels along row `y` of `png`. */
function lineCentres(png: PNG, y: number): number[] {
  const centres: number[] = []
  let start = -1
  for (let x = 0; x <= png.width; x++) {
    const on = x < png.width && isLine(rgb(png, x, y))
    if (on && start < 0) start = x
    if (!on && start >= 0) {
      centres.push((start + x - 1) / 2)
      start = -1
    }
  }
  return centres
}

test.describe('the perfusion on the renderer', () => {
  test('a_linear_pressure_draws_straight_equally_spaced_lines', async ({ page }) => {
    await openHarness(page, linearUrl)
    const off = await canvasShot(page)
    await layers(page, { lines: true })
    const on = await canvasShot(page)
    const { levels, step } = await page.evaluate(() => window.flowHarness.geometry())
    // the round levels of 200 to 1000 Pa (flow/pressure-levels.ts): about ten, a step apart
    expect(levels.length).toBeGreaterThan(4)
    levels.forEach((level, k) => {
      if (k > 0) expect(level - at(levels, k - 1)).toBeCloseTo(step, 9)
    })
    // where the level is: x = X0 + 1000 - level, the step in um apart
    // left to right: the highest level first
    const expected: number[] = []
    for (const level of levels) {
      expected.unshift(
        (
          await page.evaluate((um) => window.flowHarness.toPx(um), [X0 + 1000 - level, Y0] as [
            number,
            number,
          ])
        )[0],
      )
    }
    for (const dy of [30, 200, 370]) {
      const [, y] = await page.evaluate((um) => window.flowHarness.toPx(um), [X0, Y0 + dy] as [
        number,
        number,
      ])
      const centres = lineCentres(on, y)
      expect(centres).toHaveLength(levels.length)
      centres.forEach((x, k) => {
        expect(Math.abs(x + 0.5 - at(expected, k))).toBeLessThanOrEqual(0.75)
      })
      // nothing of the kind without them
      expect(lineCentres(off, y)).toEqual([])
    }
  })

  test('a_uniform_velocity_draws_parallel_equal_arrows_along_it', async ({ page }) => {
    await openHarness(page, linearUrl)
    // 0.5 px per um: the grid of 10 um shown every 80 um (40 px), the centre on a foot
    const centre: [number, number] = [X0 + 400, Y0 + 240]
    await page.evaluate((c) => window.flowHarness.lookAt(c, 0.5), centre)
    const off = await canvasShot(page)
    await layers(page, { arrows: true })
    const on = await canvasShot(page)
    const key = await page.evaluate(() => window.flowHarness.key())
    expect(key?.spacing).toBe(80)
    expect(key?.vmax).toBe(5)
    expect(key?.scale?.v0).toBeCloseTo(5 / SPEED_SPAN, 12)
    // every arrow of the reference speed (uniform: the fastest too): 0.8 of the spacing, 32 px,
    // up and right on the screen (y down), centred on its foot
    const length = LONGEST * 80 * 0.5
    const dir = [0.6, -0.8]
    const core = sampleColormap(colormaps[ARROW_STYLE.colormap], ARROW_STYLE.span[1])
    const feet: [number, number][] = []
    for (let i = -4; i <= 4; i++) {
      for (let j = -2; j <= 2; j++) feet.push([400 + 40 * i, 300 + 40 * j])
    }
    // the arrows whose square of the patch lies inside the mesh (400 x 200 px, 180 to 380 down)
    const inside = feet.filter(([x, y]) => Math.abs(x - 400) <= 160 && Math.abs(y - 300) <= 60)
    expect(inside.length).toBeGreaterThan(20)
    const patch = ([fx, fy]: [number, number]) => {
      const out: number[] = []
      for (let dy = -20; dy < 20; dy++) {
        for (let dx = -20; dx < 20; dx++) out.push(...rgb(on, fx + dx, fy + dy))
      }
      return out
    }
    const first = patch(inside[0] ?? [0, 0])
    for (const foot of inside) {
      // parallel and equal: the same pixels about every foot
      expect(diff(patch(foot), first)).toBeLessThanOrEqual(3)
      const [fx, fy] = foot
      // along the velocity, centred: the core colour a quarter of the way on either side of the
      // foot (the shaft is 1.5 px wide: its core within a pixel of the line), the background past
      // the tail and past the tip
      const along = (t: number): [number, number] => [fx + t * at(dir, 0), fy + t * at(dir, 1)]
      expect(nearest(on, along(0.25 * length), core)).toBeLessThanOrEqual(4)
      expect(nearest(on, along(-0.25 * length), core)).toBeLessThanOrEqual(4)
      expect(diff(rgb(on, ...along(-0.5 * length - 5)), BACKGROUND)).toBe(0)
      expect(diff(rgb(on, ...along(0.5 * length + 5)), BACKGROUND)).toBe(0)
      // and nothing there without them
      expect(diff(rgb(off, ...along(0.25 * length)), BACKGROUND)).toBe(0)
    }
    // a foot on the mesh's border (its left edge, x 200 px) has no arrow: none leaves the mesh
    for (const y of [260, 300, 340]) {
      for (const t of [-8, -4, 4, 8]) {
        expect(diff(rgb(on, 200 + t * at(dir, 0), y + t * at(dir, 1)), BACKGROUND)).toBe(0)
      }
    }
  })

  test('zero_velocity_draws_no_arrow', async ({ page }) => {
    await openHarness(page, stillUrl)
    await page.evaluate(() => window.flowHarness.field('S', 0, [0, 10]))
    const off = await canvasShot(page)
    await layers(page, { arrows: true })
    expect(differing(await canvasShot(page), off)).toBe(0)
    expect((await page.evaluate(() => window.flowHarness.geometry())).feet).toEqual([])
  })

  test('the_arrows_thin_out_as_the_view_zooms_out', async ({ page }) => {
    await openHarness(page, linearUrl)
    await layers(page, { arrows: true })
    const centre: [number, number] = [X0 + 400, Y0 + 200]
    for (const [scale, spacing] of [
      [4, 10],
      [2, 20],
      [0.5, 80],
      [0.25, 160],
    ] as const) {
      await page.evaluate(([c, s]) => window.flowHarness.lookAt(c, s), [centre, scale] as const)
      const key = await page.evaluate(() => window.flowHarness.key())
      expect(key?.spacing).toBe(spacing)
      // never closer than the least distance; the next finer level would be
      expect(spacing * scale).toBeGreaterThanOrEqual(ARROW_MIN_PX)
      if (spacing > 10) expect((spacing / 2) * scale).toBeLessThan(ARROW_MIN_PX)
      // an arrow of the reference speed is 0.8 of the spacing shown: a, stated in the legend,
      // grows with it
      const shown = key?.scale
      if (!shown) throw new Error('no scale')
      expect(arrowLength(shown, 5)).toBeCloseTo(0.8 * spacing, 9)
    }
  })

  test('the_arrows_opacity_fades_them', async ({ page }) => {
    await openHarness(page, linearUrl)
    await page.evaluate((c) => window.flowHarness.lookAt(c, 0.5), [X0 + 400, Y0 + 240] as [
      number,
      number,
    ])
    const off = await canvasShot(page)
    await layers(page, { arrows: true, arrowOpacity: 0 })
    expect(differing(await canvasShot(page), off)).toBe(0)
    await layers(page, { arrowOpacity: 0.5 })
    const half = await canvasShot(page)
    await layers(page, { arrowOpacity: 1 })
    const full = await canvasShot(page)
    // on the shaft of the arrow of the foot at the centre
    const point: [number, number] = [400 + 0.25 * 32 * 0.6, 300 - 0.25 * 32 * 0.8]
    const [b, h, f] = [rgb(off, ...point), rgb(half, ...point), rgb(full, ...point)]
    expect(diff(f, b)).toBeGreaterThan(50)
    for (let c = 0; c < 3; c++) {
      expect(Math.abs(at(h, c) - (at(b, c) + at(f, c)) / 2)).toBeLessThanOrEqual(2)
    }
  })

  test('with_the_lines_and_arrows_off_nothing_moves', async ({ page }) => {
    await openHarness(page, fixtureUrl)
    await page.evaluate(() => window.flowHarness.field('S', 0, [0, 10]))
    await layers(page, { edges: true, tags: ['wall'] })
    const withFlow = await canvasShot(page)
    await layers(page, { flow: false })
    expect(differing(await canvasShot(page), withFlow)).toBe(0)
    // on and off again: the same pixels
    await layers(page, { flow: true, lines: true, arrows: true })
    expect(differing(await canvasShot(page), withFlow)).toBeGreaterThan(0)
    await layers(page, { lines: false, arrows: false })
    expect(differing(await canvasShot(page), withFlow)).toBe(0)
  })

  test('the_slice_of_a_3d_result_draws_the_lines_and_arrows_of_its_plane', async ({ page }) => {
    await openHarness(page, boxUrl)
    for (const plane of [
      { axis: 2, position: 230 },
      { axis: 0, position: 410 },
    ] as const) {
      await page.evaluate(([a, p]) => window.flowHarness.slice(a, p), [
        plane.axis,
        plane.position,
      ] as const)
      await layers(page, { lines: false, arrows: false })
      const off = await canvasShot(page)
      await layers(page, { lines: true })
      const on = await canvasShot(page)
      const geometry = await page.evaluate((p) => window.flowHarness.geometry(p), plane)
      expect(geometry.lines.length).toBeGreaterThan(0)
      // the middle of every segment of the CPU's lines is drawn, and nothing was there before
      for (let s = 0; s < geometry.lines.length; s += 4) {
        const um: [number, number] = [
          (at(geometry.lines, s) + at(geometry.lines, s + 2)) / 2,
          (at(geometry.lines, s + 1) + at(geometry.lines, s + 3)) / 2,
        ]
        const [x, y] = await page.evaluate((u) => window.flowHarness.toPx(u), um)
        let found = false
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) found ||= isLine(rgb(on, x + dx, y + dy))
        }
        expect(found).toBe(true)
        expect(isLine(rgb(off, x, y))).toBe(false)
      }
      // the arrows of the in-plane velocity at the feet of the level shown
      await layers(page, { lines: false, arrows: true })
      const arrows = await canvasShot(page)
      const key = await page.evaluate(() => window.flowHarness.key())
      const level = Math.round(Math.log2((key?.spacing ?? 0) / geometry.spacing))
      const count = geometry.counts[level] ?? 0
      expect(count).toBeGreaterThan(4)
      let drawn = 0
      for (let f = 0; f < count; f++) {
        const foot: [number, number] = [at(geometry.feet, 4 * f), at(geometry.feet, 4 * f + 1)]
        const [x, y] = await page.evaluate((u) => window.flowHarness.toPx(u), foot)
        const reach = at(geometry.extra, 2 * f + 1)
        // the halo at the foot at least, but on the border (no room: none)
        if (reach > 1) {
          expect(diff(rgb(arrows, x, y), rgb(off, x, y))).toBeGreaterThan(20)
          drawn++
        } else if (reach === 0) {
          expect(diff(rgb(arrows, x, y), rgb(off, x, y))).toBe(0)
        }
      }
      expect(drawn).toBeGreaterThan(4)
    }
  })

  test('an_arrow_of_a_slice_is_the_in_plane_velocity_its_colour_of_the_speed', async ({ page }) => {
    await openHarness(page, boxUrl)
    // across x: the picture is (y, -z), its second axis upwards on the screen as z goes up
    const plane = { axis: 0, position: 410 } as const
    await page.evaluate(([a, p]) => window.flowHarness.slice(a, p), [
      plane.axis,
      plane.position,
    ] as const)
    // 4 px per um: every foot of the 10 um grid shown
    const scale = 4
    const centre: [number, number] = [300, -300]
    await page.evaluate(([c, k]) => window.flowHarness.lookAt(c, k), [centre, scale] as const)
    await layers(page, { arrows: true })
    const on = await canvasShot(page)
    const key = await page.evaluate(() => window.flowHarness.key())
    expect(key?.spacing).toBe(10)
    const geometry = await page.evaluate((p) => window.flowHarness.geometry(p), plane)
    const vmax = geometry.vmax
    const shown = key?.scale
    if (!shown) throw new Error('no scale')
    const px = (u: number, v: number): [number, number] => [
      400 + (u - centre[0]) * scale,
      300 + (v - centre[1]) * scale,
    ]
    // feet on the screen with an intermediate speed, far enough from the border
    let checked = 0
    for (let f = 0; f < geometry.feet.length / 4 && checked < 6; f++) {
      const [x = 0, y = 0, vx = 0, vy = 0] = [0, 1, 2, 3].map((k) => at(geometry.feet, 4 * f + k))
      const [speed, reach] = [at(geometry.extra, 2 * f), at(geometry.extra, 2 * f + 1)]
      // the length of the speed in the plane (the projection), the colour of the whole speed:
      // the shader's arrow as long as the CPU's arrowLength says (flow/reference-speed.ts)
      const length = arrowLength(shown, Math.hypot(vx, vy), reach)
      const [fx, fy] = px(x, y)
      if (fx < 40 || fx > 760 || fy < 40 || fy > 560) continue
      if (speed < 0.3 * vmax || speed > 0.8 * vmax || 2 * reach < length + 1) continue
      if (length * scale < 16) continue
      // the data: the cell's velocity at the foot, the picture's second axis minus z
      const v = await page.evaluate(([p, q]) => window.flowHarness.velocityAt([410, p, -q]), [
        x,
        y,
      ] as const)
      if (!v) continue
      expect(vx).toBeCloseTo(at(v, 1), 9)
      expect(vy).toBeCloseTo(-at(v, 2), 9)
      expect(speed).toBeCloseTo(Math.hypot(...v), 9)
      // the screen: y down, as the picture's second axis
      const norm = Math.hypot(vx, vy)
      const dir: [number, number] = [vx / norm, vy / norm]
      const half = 0.5 * length * scale
      const along = (t: number): [number, number] => [fx + t * dir[0], fy + t * dir[1]]
      // the colour on the length's log scale (ruling R20)
      const place = speedPlace(speed, vmax)
      const t = ARROW_STYLE.span[0] + (ARROW_STYLE.span[1] - ARROW_STYLE.span[0]) * place
      const core = sampleColormap(colormaps[ARROW_STYLE.colormap], t)
      // the core colour of its speed near both ends, nothing past them
      expect(nearest(on, along(0.5 * half), core)).toBeLessThanOrEqual(6)
      expect(nearest(on, along(-0.7 * half), core)).toBeLessThanOrEqual(6)
      expect(diff(rgb(on, ...along(half + 4)), BACKGROUND)).toBe(0)
      expect(diff(rgb(on, ...along(-half - 4)), BACKGROUND)).toBe(0)
      // the head at the end the velocity points to: far more of the core there than at the tail
      const count = ([cx, cy]: [number, number]) => {
        let n = 0
        for (let dy = -5; dy <= 5; dy++) {
          for (let dx = -5; dx <= 5; dx++) if (diff(rgb(on, cx + dx, cy + dy), core) <= 12) n++
        }
        return n
      }
      expect(count(along(half - 5))).toBeGreaterThan(1.8 * count(along(-half + 5)))
      checked++
    }
    expect(checked).toBe(6)
  })

  test('review_flow2d_renderer', async ({ page }, testInfo) => {
    await openHarness(page, fixtureUrl)
    await page.evaluate(() => window.flowHarness.field('S', 0, [0, 10]))
    await layers(page, { lines: true, arrows: true, tags: ['wall'] })
    await page.evaluate(() => {
      window.flowHarness.background('neutral')
    })
    await writeFile(
      testInfo.outputPath('flow2d-renderer.png'),
      PNG.sync.write(await canvasShot(page)),
    )
  })
})

/**
 * Opens the app on `store` with the rest of its URL `query`, and waits until the panels show
 * `frames` and nothing loads.
 */
async function open(page: Page, store: string, query: string, frames: string[]): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(store)}${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page, frames)
}

async function drawn(page: Page, frames: string[]): Promise<void> {
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn', frames.join(' '), { timeout: 20_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 20_000 })
}

const param = (page: Page, name: string) => new URL(page.url()).searchParams.get(name)

test.describe('the perfusion in the 2D view', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the controls only with a perfusion, in the address', async ({ page }) => {
    await open(page, plainUrl, '&plines=1&arrows=1', ['field:S@0'])
    const lines = page.getByRole('checkbox', { name: 'Pressure lines' })
    const arrows = page.getByRole('checkbox', { name: 'Flow arrows' })
    const opacity = page.getByRole('slider', { name: 'Arrows opacity' })
    await expect(lines).toHaveCount(0)
    await expect(arrows).toHaveCount(0)
    await expect(opacity).toHaveCount(0)
    await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', '')
    await expect(page.locator('.flow-legend')).toHaveCount(0)

    await open(page, fixtureUrl, '', ['field:S@0'])
    await expect(lines).not.toBeChecked()
    await expect(arrows).not.toBeChecked()
    // the opacity of the arrows while they are off: there, not to be moved
    await expect(opacity).toBeDisabled()
    const plain = await canvasShot(page, CANVAS)
    await lines.check()
    await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', 'plines')
    expect(param(page, 'plines')).toBe('1')
    await arrows.check()
    await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', 'plines arrows')
    expect(param(page, 'arrows')).toBe('1')
    await expect(opacity).toBeEnabled()
    expect(differing(await canvasShot(page, CANVAS), plain)).toBeGreaterThan(0)
    await opacity.fill('0.6')
    await expect.poll(() => param(page, 'aop')).toBe('0.6')
    // the legend: the step of the levels, the colours of the speeds, the length's constants
    const legend = page.locator('.flow-legend')
    // the step of the round levels of the whole mesh's pressure
    const step = contourLevels(fixtureFlow(2, MESH.vertices, MESH.triangles).pressure)?.step
    await expect(legend).toContainText(`Pressure lines every ${String(step)}\u00a0Pa`)
    await expect(legend).toContainText('Flow speed (µm/s)')
    await expect(legend).toContainText(/a·ln\(1 \+ \|v\|\/v₀\)/)
    await expect(legend).not.toContainText('in its plane')
    await expect(legend).toContainText(/a\s=\s\S+\s+µm, v₀\s=\s\S+\s+µm\/s/)
    // a reload opens the same
    await page.reload()
    await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', 'plines arrows', {
      timeout: 20_000,
    })
    await expect(lines).toBeChecked()
    await expect(arrows).toBeChecked()
    await expect(opacity).toHaveValue('0.6')
    // off again: so in the address, the same pixels as before
    await lines.uncheck()
    await arrows.uncheck()
    await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', '')
    expect(param(page, 'plines')).toBe('0')
    expect(param(page, 'arrows')).toBe('0')
    await drawn(page, ['field:S@0'])
    expect(differing(await canvasShot(page, CANVAS), plain)).toBe(0)
  })

  test('the legend follows a resize of the canvas', async ({ page }) => {
    await page.setViewportSize({ width: 1100, height: 800 })
    await open(page, fixtureUrl, '&arrows=1', ['field:S@0'])
    const legend = page.locator('.flow-legend')
    // the a of the legend: that of the level the fitted view shows on this canvas
    const expected = async () => {
      const box = await page.locator(CANVAS).boundingBox()
      if (!box) throw new Error('no canvas')
      const view = new View()
      view.setSize({ width: box.width, height: box.height, dpr: 1 })
      view.setBounds(bounds(MESH.vertices))
      const spacing = ARROW_SPACING * 2 ** arrowLevel(ARROW_SPACING, view.scale)
      // (a depends on the spacing alone: v0 is a share of the reference speed)
      return { spacing, a: formatQuantity(arrowScale(1, spacing)?.a ?? NaN, 'um') }
    }
    const wide = await expected()
    await expect(legend).toContainText(`a = ${wide.a}`)
    await page.setViewportSize({ width: 760, height: 800 })
    const narrow = await expected()
    // another level: the legend's a with it
    expect(narrow.spacing).toBeGreaterThan(wide.spacing)
    await expect(legend).toContainText(`a = ${narrow.a}`)
  })

  test('the slice of a 3D result shows them', async ({ page }) => {
    await open(page, boxUrl, '&slice=z:250&plines=1&arrows=1', ['field:S@0'])
    const view = page.locator('.mesh-view')
    await expect(view).toHaveAttribute('data-flow', 'plines arrows', { timeout: 20_000 })
    // the arrows' length of the speed in the plane, their colour of the whole speed: the words of
    // the 3D cut's legend (flow-arrows.ts)
    await expect(page.locator('.flow-legend')).toContainText(
      'on the slice: the length of the speed in its plane, the colour of the speed',
    )
    const on = await canvasShot(page, CANVAS)
    await page.getByRole('checkbox', { name: 'Pressure lines' }).uncheck()
    await page.getByRole('checkbox', { name: 'Flow arrows' }).uncheck()
    await expect(view).toHaveAttribute('data-flow', '')
    await drawn(page, ['field:S@0'])
    expect(differing(await canvasShot(page, CANVAS), on)).toBeGreaterThan(0)
  })
})

test.describe('the live 2D demo', () => {
  test.skip(!HAS_BROWSER_BUILD, 'no browser build of voxstrata: scripts/wasm/build.sh')
  test.describe.configure({ timeout: 240_000 })
  let site: string | undefined
  let served: Served | undefined

  test.beforeAll(async () => {
    test.setTimeout(BUNDLE_MS + 30_000)
    site = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-flow2d-live-'))
    await bundleSite(site)
    served = await serve(site)
  })

  test.afterAll(async () => {
    await served?.close()
    if (site) await rm(site, { recursive: true, force: true })
  })

  test('the live 2D demo shows the pressure lines and flow arrows of its run', async ({
    browser,
  }) => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } })
    const page = await context.newPage()
    page.on('console', (message) => {
      if (message.type() === 'error') errors.push(message.text())
    })
    page.on('pageerror', (error) => errors.push(String(error)))
    try {
      // the page's viewer has them on
      await page.goto(`${served?.url ?? ''}${LIVE_PAGE}?workers=1`)
      await expect(page.locator('#run')).toBeEnabled({ timeout: 60_000 })
      await page.locator('#minutes').fill('1')
      await page.locator('#run').click()
      const view = page.locator('.mesh-view')
      await expect(view).toHaveAttribute('data-flow', 'plines arrows', { timeout: 120_000 })
      await expect(page.getByRole('checkbox', { name: 'Pressure lines' })).toBeChecked()
      await expect(page.getByRole('checkbox', { name: 'Flow arrows' })).toBeChecked()
      const legend = page.locator('.flow-legend')
      await expect(legend).toContainText(/Pressure lines every \S+\s+Pa/)
      await expect(legend).toContainText('Flow speed (µm/s)')
      // switched off by the user: none drawn, and so in the address
      await page.getByRole('checkbox', { name: 'Pressure lines' }).uncheck()
      await page.getByRole('checkbox', { name: 'Flow arrows' }).uncheck()
      await expect(view).toHaveAttribute('data-flow', '')
      expect(param(page, 'plines')).toBe('0')
      expect(param(page, 'arrows')).toBe('0')
    } finally {
      await stopIfRunning(page)
      await context.close()
    }
  })
})

/** The environment variable which names a store of the docs' 2D example (its `result.zarr`). */
const EXAMPLE_ENV = 'VOXSTRATA_VIEWER_EXAMPLE2D'

/** The screenshots of the review by eye, into `VIEWER_SHOTS` when it is set. */
async function review(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  const shots = process.env.VIEWER_SHOTS
  const path = shots ? join(shots, name) : testInfo.outputPath(name)
  if (shots) await mkdir(shots, { recursive: true })
  await page.screenshot({ path, fullPage: true, animations: 'disabled' })
}

for (const size of [
  { width: 1280, height: 800, scale: 1 },
  { width: 390, height: 844, scale: 2 },
] as const) {
  for (const scheme of ['light', 'dark'] as const) {
    const name = `${String(size.width)}-${scheme}`
    test.describe(`review flow2d ${name}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_flow2d_${name}`, async ({ page }, testInfo) => {
        await open(page, fixtureUrl, '&vars=pressure&plines=1&arrows=1', ['flow:pressure'])
        await expect(page.locator('.mesh-view')).toHaveAttribute('data-flow', 'plines arrows')
        await review(page, testInfo, `flow2d-page-${name}.png`)
      })

      // the docs' 2D example (a store of testdata/studies/lobules/viewer_example.study.json with
      // its perfusion) as its page opens it
      test(`review_flow2d_example_${name}`, async ({ page }, testInfo) => {
        const store = process.env[EXAMPLE_ENV]
        test.skip(!store, `${EXAMPLE_ENV} names no store of the 2D example`)
        const example = await serve(dirname(store ?? ''))
        try {
          const url = `${example.url}${basename(store ?? '')}`
          await open(page, url, '&vars=S,P&time=960&plines=1&arrows=1', [
            'field:S@16',
            'field:P@16',
          ])
          const views = page.locator('.mesh-view[data-flow="plines arrows"]')
          await expect(views).toHaveCount(2)
          await review(page, testInfo, `flow2d-example-${name}.png`)
        } finally {
          await example.close()
        }
      })
    })
  }
}
