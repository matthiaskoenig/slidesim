// The steady perfusion in the shell (Chromium with WebGPU on SwiftShader): the pressure as a
// variable of its own group (Perfusion), the same at every time, in the 2D view, on the slice of
// a 3D result and in the 3D view; the probe's pressure, speed and velocity at the pointer and at
// a pinned point; a store without the perfusion as before (no controls, the same pixels). The
// stores are the fixtures with `fixtureFlow` (a pressure linear in x, y and z; a velocity of each
// cell the test knows) and, in 3D, `fixtureVessels`.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  box3dMesh,
  fixtureBox3d,
  fixtureFlow,
  fixtureGrid,
  fixtureVessels,
  flowPressure,
  flowVelocity,
  GRID,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'
import { parseOrbit, project, type Vec3 } from '../src/gpu3d/orbit'
import { box3, planeBounds, toPicture } from '../src/slice/plane'

const MESH = fixtureGrid()
const BOX_N = 8
const BOX = box3dMesh(BOX_N)
const TIMES = [0, 60, 120]
const CANVAS = '.mesh-view canvas'
const CANVAS3D = '.mesh-view3d canvas'
const FROM_ABOVE = '300,300,300,-90,89.4,2400'

let dir: string
let server: Served
/** The grid with the perfusion, and the same grid without it. */
let flowUrl: string
let plainUrl: string
/** The box with the perfusion and the vessels, and the same box without them. */
let boxUrl: string
let plainBoxUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-flow-'))
  const grid = { ...MESH, times: TIMES, written: TIMES.length }
  const flow = fixtureFlow(2, MESH.vertices, MESH.triangles)
  await writeFixtureResult(join(dir, 'flow'), { ...grid, flow })
  await writeFixtureResult(join(dir, 'plain'), grid)
  const box = { n: BOX_N, times: TIMES, written: TIMES.length }
  await fixtureBox3d(join(dir, 'box'), { ...box, flow: true, vessels: fixtureVessels() })
  // the same box and trees without the perfusion: only the perfusion differs
  await fixtureBox3d(join(dir, 'plainbox'), { ...box, vessels: fixtureVessels() })
  server = await serve(dir)
  flowUrl = `${server.url}flow/result.zarr`
  plainUrl = `${server.url}plain/result.zarr`
  boxUrl = `${server.url}box/result.zarr`
  plainBoxUrl = `${server.url}plainbox/result.zarr`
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

/**
 * Opens the app on `store` with the rest of its URL `query`, and waits until the panels show
 * `frames` (`field:S@0`, `flow:pressure`) on `slice` (empty in 2D) and nothing loads.
 */
async function open(
  page: Page,
  store: string,
  query: string,
  frames: string[],
  slice = '',
): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(store)}${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page, frames, slice, 20_000)
}

/** Waits until the panels show `frames` on `slice` and nothing loads. */
async function drawn(page: Page, frames: string[], slice = '', timeout?: number): Promise<void> {
  const viewer = page.locator('.viewer')
  const options = timeout === undefined ? {} : { timeout }
  await expect(viewer).toHaveAttribute('data-drawn', frames.join(' '), options)
  if (slice) {
    const slices = frames.map(() => slice).join(' ')
    await expect(viewer).toHaveAttribute('data-drawn-slice', slices, options)
  }
  await expect(viewer).toHaveAttribute('data-busy', 'false', options)
}

async function shot(page: Page, canvas: string, panel = 0): Promise<PNG> {
  return PNG.sync.read(await page.locator(canvas).nth(panel).screenshot({ animations: 'disabled' }))
}

/** The page point of `um` of the grid in panel `panel`, from the fitted view. */
async function gridPoint(page: Page, um: [number, number], panel = 0): Promise<[number, number]> {
  const box = await page.locator(CANVAS).nth(panel).boundingBox()
  if (!box) throw new Error('no canvas')
  const view = new View()
  view.setSize({ width: box.width, height: box.height, dpr: 1 })
  view.setBounds(bounds(MESH.vertices))
  const [x, y] = view.toPx(um)
  return [box.x + x, box.y + y]
}

/** The centroid of triangle `k` of the grid, um. */
function centroid(k: number): [number, number] {
  const corners = [0, 1, 2].map((i) => {
    const v = MESH.triangles[3 * k + i] ?? 0
    return [MESH.vertices[2 * v] ?? 0, MESH.vertices[2 * v + 1] ?? 0]
  })
  const mean = (a: number) => corners.reduce((sum, c) => sum + (c[a] ?? 0), 0) / 3
  return [mean(0), mean(1)]
}

/** The pressure of the grid's perfusion at `um`. */
const gridPressure = ([x, y]: [number, number]) => flowPressure(x - GRID.x0, y - GRID.y0)

/** The value of the probe's row of the perfusion `row` (`pressure`, `velocity-x`). */
async function flowValue(page: Page, row: string): Promise<number> {
  const at = page.locator(`.probe-flow[data-flow="${row}"]`)
  await expect(at).toHaveAttribute('data-value', /./)
  return Number(await at.getAttribute('data-value'))
}

function near(actual: number, expected: number, tolerance: number): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance)
}

test.describe('the perfusion in the 2D view', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the pressure is a variable of its own group, the same at every time', async ({ page }) => {
    await open(page, flowUrl, '', ['field:S@0'])
    await page.getByRole('button', { name: 'Add variable' }).click()
    const group = page.getByRole('group', { name: 'Perfusion' })
    await expect(group).toBeVisible()
    await expect(group.getByRole('menuitem')).toHaveText(['pressure (Pa)'])
    await group.getByRole('menuitem', { name: 'pressure (Pa)' }).click()
    await drawn(page, ['field:S@0', 'flow:pressure'])
    expect(new URL(page.url()).searchParams.get('vars')).toBe('S,pressure')
    // its chip's list offers it under Perfusion
    const chip = page.locator('.chip[data-layer="flow:pressure"] select')
    await expect(chip.locator('optgroup[label="Perfusion"] option')).toHaveText(['pressure (Pa)'])
    // its legend: Pa, its own range (that of the pressure), auto or fixed
    const legend = page.locator('.legend').nth(1)
    await expect(legend).toContainText('Steady: the same at every time')
    await expect(legend.locator('select.mode option')).toHaveText(['Auto', 'Fixed'])
    const pressure = fixtureFlow(2, MESH.vertices, MESH.triangles).pressure
    const [lo, hi] = [Math.min(...pressure), Math.max(...pressure)]
    const viewer = page.locator('.viewer')
    const range = `${String(lo)},${String(hi)}`
    await expect(viewer).toHaveAttribute('data-drawn-range', new RegExp(` ${range}$`))
    const before = await shot(page, CANVAS, 1)
    // the time bar moves S, not the pressure
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    for (const t of [1, 2]) {
      await page.keyboard.press('ArrowRight')
      await drawn(page, [`field:S@${String(t)}`, 'flow:pressure'])
      await expect(viewer).toHaveAttribute('data-drawn-range', new RegExp(` ${range}$`))
      expect((await shot(page, CANVAS, 1)).data.equals(before.data)).toBe(true)
    }
    // the canvas says it is the same at every time
    await expect(page.locator(CANVAS).nth(1)).toHaveAttribute(
      'aria-label',
      /^pressure on the mesh, viridis from /,
    )
  })

  test('the probe shows the pressure and the velocity at the pointer', async ({ page }) => {
    await open(page, flowUrl, '&vars=pressure', ['flow:pressure'])
    const probe = page.locator('.probe')
    await expect(probe.getByRole('heading', { name: 'Perfusion' })).toBeVisible()
    // there without values while the pointer is away
    const rows = probe.locator('.probe-flow')
    await expect(rows).toHaveCount(4)
    await expect(rows.locator('.probe-name')).toHaveText([
      'pressure',
      'speed',
      'velocity x',
      'velocity y',
    ])
    await expect(rows.locator('.probe-value')).toHaveText(['', '', '', ''])
    for (const k of [3, 40, 57]) {
      const um = centroid(k)
      await page.mouse.move(...(await gridPoint(page, um)))
      const p = await flowValue(page, 'pressure')
      // the point of the pointer: within a thousandth of a um of the centroid
      near(p, gridPressure(um), 0.01)
      // the pressure once: in the perfusion's rows, not as a variable's row too
      await expect(page.locator('.probe-cursor')).toHaveCount(0)
      await expect(page.locator('.probe-where')).toHaveText(/^x /)
      const [vx = 0, vy = 0] = flowVelocity(k, 2)
      expect(await flowValue(page, 'velocity-x')).toBe(vx)
      expect(await flowValue(page, 'velocity-y')).toBe(vy)
      expect(await flowValue(page, 'speed')).toBe(Math.hypot(vx, vy))
    }
    // the text: Pa and µm/s
    const k = 40
    await page.mouse.move(...(await gridPoint(page, centroid(k))))
    const [vx = 0] = flowVelocity(k, 2)
    await expect(probe.locator('.probe-flow[data-flow="velocity-x"] .probe-value')).toHaveText(
      `${vx.toFixed(2)}\u00a0µm/s`,
    )
    await expect(probe.locator('.probe-flow[data-flow="pressure"] .probe-value')).toHaveText(
      /^[\d\s\u202f]+\u00a0Pa$/,
    )
    // off the mesh: no values
    const box = await page.locator(CANVAS).boundingBox()
    if (!box) throw new Error('no canvas')
    await page.mouse.move(box.x + 2, box.y + 2)
    await expect(rows.locator('.probe-value')).toHaveText(['', '', '', ''])
  })

  test('the probe shows the perfusion at the pinned point highlighted', async ({ page }) => {
    const k = 21
    const um = centroid(k)
    await open(page, flowUrl, `&pins=${um.map((v) => v.toFixed(3)).join(',')}`, ['field:S@0'])
    await page.mouse.move(0, 0)
    const head = page.locator('.probe-flow-head')
    await expect(head).toHaveText('Perfusion')
    await page.locator('.pin-entry[data-pin="1"]').hover()
    await expect(head).toHaveText(/Perfusion\s*at point 1/)
    near(await flowValue(page, 'pressure'), gridPressure(um), 0.01)
    expect(await flowValue(page, 'velocity-x')).toBe(flowVelocity(k, 2)[0])
    await page.mouse.move(0, 0)
    await expect(head).toHaveText('Perfusion')
    await expect(page.locator('.probe-flow .probe-value').first()).toHaveText('')
  })

  test('the pressure has no time course', async ({ page }) => {
    const pin = centroid(21)
      .map((v) => v.toFixed(3))
      .join(',')
    await open(page, flowUrl, `&vars=S,pressure&pins=${pin}`, ['field:S@0', 'flow:pressure'])
    const lanes = page.locator('.course .lane')
    await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
    await expect(lanes).toHaveCount(1)
    await expect(lanes.first()).toHaveAttribute('data-layer', 'field:S')
    // the pressure alone: no plot, a note why
    await page.getByRole('button', { name: 'Remove S' }).click()
    await drawn(page, ['flow:pressure'])
    await expect(lanes).toHaveCount(0)
    await expect(page.locator('.course .plot-note')).toHaveText(
      'The variables shown are the same at every time: they have no time course.',
    )
  })

  test('a store without the perfusion has no controls of it', async ({ page }) => {
    await open(page, plainUrl, '&vars=pressure', ['field:S@0'])
    // the name it does not have leaves the address
    await expect.poll(() => new URL(page.url()).searchParams.get('vars')).toBe('S')
    await expect(page.locator('.probe-flow')).toHaveCount(0)
    await expect(page.getByRole('heading', { name: 'Perfusion' })).toHaveCount(0)
    await page.getByRole('button', { name: 'Add variable' }).click()
    await expect(page.getByRole('menu')).toBeVisible()
    await expect(page.getByRole('group', { name: 'Perfusion' })).toHaveCount(0)
    await expect(page.locator('[role="menuitem"][data-layer="flow:pressure"]')).toHaveCount(0)
  })

  test('the perfusion leaves the picture of a field as it was', async ({ page }) => {
    await open(page, plainUrl, '&vars=S,P', ['field:S@0', 'field:P@0'])
    const plain = [await shot(page, CANVAS, 0), await shot(page, CANVAS, 1)]
    await open(page, flowUrl, '&vars=S,P', ['field:S@0', 'field:P@0'])
    const flow = [await shot(page, CANVAS, 0), await shot(page, CANVAS, 1)]
    for (const k of [0, 1])
      expect(flow[k]?.data.equals(plain[k]?.data ?? Buffer.alloc(0))).toBe(true)
  })
})

test.describe('the perfusion of a 3D result', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the pressure on the slice', async ({ page }) => {
    await open(page, boxUrl, '&vars=pressure&slice=z:300', ['flow:pressure'], 'z:300')
    const rect = await page.locator(CANVAS).boundingBox()
    if (!rect) throw new Error('no canvas')
    const view = new View()
    view.setSize({ width: rect.width, height: rect.height, dpr: 1 })
    view.setBounds(planeBounds(box3(BOX.vertices), 2))
    for (const uw of [
      [110.5, 220.25],
      [480, 333.3],
    ] as [number, number][]) {
      const [x, y] = view.toPx(toPicture(uw, 2))
      await page.mouse.move(rect.x + x, rect.y + y)
      const p = await flowValue(page, 'pressure')
      // the point of the pixel: a pixel is under 2 um here, the pressure 1.5 Pa/um at most
      near(p, flowPressure(uw[0], uw[1], 300), 4)
      // three components: those of the tetrahedron at the point the probe read
      const v = [
        await flowValue(page, 'velocity-x'),
        await flowValue(page, 'velocity-y'),
        await flowValue(page, 'velocity-z'),
      ]
      const c = Math.round((v[0] ?? 0) * 100 - 150)
      expect(v).toEqual(flowVelocity(c, 3))
      // a tetrahedron at the point: its centroid within a cube's diagonal of it
      const [cx = 0, cy = 0, cz = 0] = BOX.centroids.subarray(3 * c, 3 * c + 3)
      const cube = 600 / BOX_N
      expect(Math.hypot(cx - uw[0], cy - uw[1], cz - 300)).toBeLessThan(cube * Math.sqrt(3))
    }
  })

  test('the pressure in the 3D view, the same at every time', async ({ page }) => {
    const scene = '3d:z:300:below'
    await open(
      page,
      boxUrl,
      `&view=3d&vars=S,pressure&cam=${FROM_ABOVE}`,
      ['field:S@0', 'flow:pressure'],
      scene,
    )
    const before = await shot(page, CANVAS3D, 1)
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S@1', 'flow:pressure'], scene)
    expect((await shot(page, CANVAS3D, 1)).data.equals(before.data)).toBe(true)
    // the probe on the cut face, seen from above
    const orbit = parseOrbit(FROM_ABOVE, box3(BOX.vertices))
    if (!orbit) throw new Error('no orbit')
    const target: Vec3 = [210.3, 333.3, 300]
    const rect = await page.locator(CANVAS3D).nth(1).boundingBox()
    if (!rect) throw new Error('no canvas')
    const q = project(orbit, rect.width / rect.height, target)
    if (!q) throw new Error('behind the eye')
    await page.mouse.move(
      rect.x + ((q[0] + 1) / 2) * rect.width,
      rect.y + ((1 - q[1]) / 2) * rect.height,
    )
    const p = await flowValue(page, 'pressure')
    near(p, flowPressure(...target), 15)
    // the pressure once, S as a variable's row
    await expect(page.locator('.probe-cursor')).toHaveCount(1)
    await expect(page.locator('.probe-cursor[data-layer="field:S"]')).toHaveAttribute(
      'data-value',
      /./,
    )
    const vz = await flowValue(page, 'velocity-z')
    const vx = await flowValue(page, 'velocity-x')
    expect(vz).toBe(flowVelocity(Math.round(vx * 100 - 150), 3)[2])
  })

  for (const mode of ['iso', 'volume'] as const) {
    test(`the pressure in the ${mode} mode, the same at every time`, async ({ page }) => {
      const scene = '3d:z:300:below'
      const cutaway = `&view=3d&vars=pressure&cam=${FROM_ABOVE}`
      await open(page, boxUrl, cutaway, ['flow:pressure'], scene)
      const cut = await shot(page, CANVAS3D)
      await open(page, boxUrl, `${cutaway}&mode=${mode}`, ['flow:pressure'], scene)
      const view = page.locator('.mesh-view3d')
      // the first frame of the mode makes its pipelines: the time of a first frame
      await expect(view).toHaveAttribute('data-mode', mode, { timeout: 20_000 })
      await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
      const pressure = fixtureFlow(3, BOX.vertices, BOX.cells).pressure
      const [lo, hi] = [Math.min(...pressure), Math.max(...pressure)]
      if (mode === 'iso') {
        // three levels by default, within the pressure's range, in the legend too
        await expect(view).toHaveAttribute('data-iso', /^[\d.]+,[\d.]+,[\d.]+$/)
        const levels = ((await view.getAttribute('data-iso')) ?? '').split(',').map(Number)
        for (const level of levels) {
          expect(level).toBeGreaterThan(lo)
          expect(level).toBeLessThan(hi)
        }
        await expect(page.getByLabel(/^Iso level 1 of pressure/)).toBeVisible()
      }
      const drawnMode = await shot(page, CANVAS3D)
      expect(drawnMode.data.equals(cut.data)).toBe(false)
      // the time bar does not change it
      await page.getByRole('slider', { name: 'Time' }).focus()
      await page.keyboard.press('ArrowRight')
      await expect(page.locator('.time-now')).toContainText('60')
      await drawn(page, ['flow:pressure'], scene)
      expect((await shot(page, CANVAS3D)).data.equals(drawnMode.data)).toBe(true)
    })
  }

  test('the perfusion leaves the 3D picture as it was', async ({ page }) => {
    // wide enough for the tool bar of either store on one row: at 1280 px the perfusion's controls
    // push the Vessels group to a second row, and a shorter canvas is another picture
    await page.setViewportSize({ width: 1920, height: 800 })
    const scene = '3d:z:300:below'
    // the vessel trees of both boxes (vessels.spec.ts) not drawn: the perfusion alone
    const query = `&view=3d&cam=${FROM_ABOVE}&trees=none`
    await open(page, plainBoxUrl, query, ['field:S@0'], scene)
    const plain = await shot(page, CANVAS3D)
    await open(page, boxUrl, query, ['field:S@0'], scene)
    expect((await shot(page, CANVAS3D)).data.equals(plain.data)).toBe(true)
  })
})

/**
 * The screenshots of the review by eye: the probe with the perfusion and the variable menu with
 * the pressure, at 1280 and 390 px, light and dark. Into `VIEWER_SHOTS` when it is set, else
 * with the test's results.
 */
async function review(page: Page, testInfo: TestInfo, name: string, element?: string) {
  const shots = process.env.VIEWER_SHOTS
  const path = shots ? join(shots, name) : testInfo.outputPath(name)
  if (shots) await mkdir(shots, { recursive: true })
  if (element) await page.locator(element).screenshot({ path, animations: 'disabled' })
  else await page.screenshot({ path, fullPage: true, animations: 'disabled' })
}

for (const size of [
  { width: 1280, height: 800, scale: 1 },
  { width: 390, height: 844, scale: 2 },
] as const) {
  for (const scheme of ['light', 'dark'] as const) {
    const name = `${String(size.width)}-${scheme}`
    test.describe(`review flow ${name}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_flow_${name}`, async ({ page }, testInfo) => {
        const um = centroid(40)
        const pin = um.map((v) => v.toFixed(1)).join(',')
        await open(page, flowUrl, `&vars=S,pressure&pins=${pin}`, ['field:S@0', 'flow:pressure'])
        // the time course of S alone: the pressure is the same at every time
        await expect(page.locator('.course .point')).toHaveCount(TIMES.length)
        await page.mouse.move(...(await gridPoint(page, centroid(57), 1)))
        await expect(page.locator('.probe-flow').first()).toHaveAttribute('data-value', /./)
        await review(page, testInfo, `flow-page-${name}.png`)
        await review(page, testInfo, `flow-probe-${name}.png`, '.probe')
        // the menu with the pressure: the panel of S switched back to one variable
        await page.getByRole('button', { name: 'Remove pressure' }).click()
        await drawn(page, ['field:S@0'])
        await page.getByRole('button', { name: 'Add variable' }).click()
        await expect(page.getByRole('group', { name: 'Perfusion' })).toBeVisible()
        await review(page, testInfo, `flow-menu-${name}.png`)
      })
    })
  }
}
