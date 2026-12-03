// The flow arrows of the 3D view (Chromium with WebGPU on SwiftShader): their controls (the
// "Flow arrows" checkbox in the Lines group, the Arrows opacity slider, only in the 3D view of a
// result with a perfusion) and the URL (`arrows=1`, `aop=`); on the cut face, as many as the grid
// has, along the velocity in the plane, their lengths a ln(1 + |v| / v0) as the legend states;
// none where the speed is 0 (the picture as without them); sparse 3D arrows in the volume and the
// iso mode; found again when the clip moves, never for a turn. The arrows are the pixels which
// differ from the picture without them. The stores are the 3D fixture with a velocity each test
// knows (`fixtureBox3d`'s `velocity`).
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { BOX3D_SIDE, box3dMesh, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { arrowScale, arrowSpacing, CUT_ARROWS, maxSpeed, VOLUME_ARROWS } from '../src/gpu3d/arrows'
import { parseOrbit, project, type Vec3 } from '../src/gpu3d/orbit'
import { box3 } from '../src/slice/plane'

const L = BOX3D_SIDE
const N_CUBES = 8
const H = L / N_CUBES
const BOX = box3dMesh(N_CUBES)
const BOX_BOUNDS = box3(BOX.vertices)
const TIMES = [0, 60]
const CANVAS3D = '.mesh-view3d canvas'
const FROM_ABOVE = '300,300,300,-90,89.4,2400'
/** From above, nearer: the box fills the canvas. */
const NEAR_ABOVE = '300,300,300,-90,89.4,1300'
const SCENE = '3d:z:300:below'
/** The shear: v = (G y_j, 0, 0) um/s, y_j the middle of the layer of cubes j along y. */
const G = 0.02
const layer = (y: number) => (Math.floor(y / H) + 0.5) * H

/** The velocities of the stores, by name, of a cell of centroid (x, y, z). */
type Velocity = (x: number, y: number, z: number) => readonly number[]
const VELOCITIES: Record<'alongx' | 'alongy' | 'shear' | 'still', Velocity> = {
  alongx: () => [2, 0, 0.5],
  alongy: () => [0, 2, 0],
  shear: (_x, y) => [G * layer(y), 0, 0],
  still: () => [0, 0, 0],
}
type Store = keyof typeof VELOCITIES | 'plain'

let dir: string
let server: Served
const url = (store: Store) => `${server.url}${store}/result.zarr`

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-arrows-'))
  const box = { n: N_CUBES, times: TIMES, written: TIMES.length }
  for (const [name, fn] of Object.entries(VELOCITIES)) {
    await fixtureBox3d(join(dir, name), {
      ...box,
      flow: true,
      velocity: (_c, x, y, z) => fn(x, y, z),
    })
  }
  await fixtureBox3d(join(dir, 'plain'), box)
  server = await serve(dir)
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

/** Opens the app on `store` with `query`, until S at the first time is drawn on `scene`. */
async function open(page: Page, store: Store, query: string, scene = SCENE): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(url(store))}&view=3d${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page, scene)
}

/** Waits until S is drawn on `scene` and nothing loads. */
async function drawn(page: Page, scene = SCENE): Promise<void> {
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0', { timeout: 20_000 })
  await expect(viewer).toHaveAttribute('data-drawn-slice', scene, { timeout: 20_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

/** Waits until the panel's last frame drew `count` arrows (none: the arrows off). */
async function arrowsDrawn(page: Page, count: number | undefined): Promise<void> {
  const view = page.locator('.mesh-view3d')
  if (count === undefined) await expect(view).not.toHaveAttribute('data-arrows', /./)
  else await expect(view).toHaveAttribute('data-arrows', String(count), { timeout: 20_000 })
}

async function shot(page: Page): Promise<PNG> {
  return PNG.sync.read(await page.locator(CANVAS3D).screenshot({ animations: 'disabled' }))
}

/** The pixels of `a` which differ from `b` by more than 40 in a channel: 1, else 0. */
function differ(a: PNG, b: PNG): Uint8Array {
  const mask = new Uint8Array(a.width * a.height)
  for (let k = 0; k < mask.length; k++) {
    for (let c = 0; c < 3; c++) {
      if (Math.abs((a.data[4 * k + c] ?? 0) - (b.data[4 * k + c] ?? 0)) > 40) mask[k] = 1
    }
  }
  return mask
}

const count = (mask: Uint8Array) => mask.reduce((s, v) => s + v, 0)

/**
 * The share of the pixels of `mask` whose pixel `(dx, dy)` away is in it too: high along the
 * arrows, low across them.
 */
function along(mask: Uint8Array, width: number, dx: number, dy: number): number {
  const height = mask.length / width
  let inside = 0
  let both = 0
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!mask[x + width * y]) continue
      inside++
      const [u, v] = [Math.round(x + dx), Math.round(y + dy)]
      if (u >= 0 && u < width && v >= 0 && v < height && mask[u + width * v]) both++
    }
  }
  return inside > 0 ? both / inside : 0
}

/** The canvas's px of `um` in the view `cam`, from above, and its px per um. */
async function screen(
  page: Page,
  cam = FROM_ABOVE,
): Promise<{ px: (um: Vec3) => [number, number]; scale: number }> {
  const orbit = parseOrbit(cam, BOX_BOUNDS)
  const rect = await page.locator(CANVAS3D).boundingBox()
  if (!orbit || !rect) throw new Error('no view')
  const px = (um: Vec3): [number, number] => {
    const q = project(orbit, rect.width / rect.height, um)
    if (!q) throw new Error('behind the eye')
    return [((q[0] + 1) / 2) * rect.width, ((1 - q[1]) / 2) * rect.height]
  }
  const [a, b] = [px([200, 300, 300]), px([400, 300, 300])]
  return { px, scale: Math.hypot(b[0] - a[0], b[1] - a[1]) / 200 }
}

/** The scale of the arrows of `store` in `layout` (on the plane z). */
function scaleOf(store: keyof typeof VELOCITIES, layout: 'cut' | 'volume') {
  const fn = VELOCITIES[store]
  const velocity = new Float64Array(BOX.centroids.length)
  for (let c = 0; c < velocity.length / 3; c++) {
    const [x = 0, y = 0, z = 0] = BOX.centroids.subarray(3 * c, 3 * c + 3)
    velocity.set(fn(x, y, z), 3 * c)
  }
  return arrowScale(maxSpeed(velocity, 3), arrowSpacing(BOX_BOUNDS, layout, 2))
}

test.describe('the flow arrows', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('their controls are there only in the 3D view of a result with a perfusion', async ({
    page,
  }) => {
    const check = page.getByRole('checkbox', { name: 'Flow arrows' })
    const slider = page.getByRole('slider', { name: 'Arrows opacity' })
    await open(page, 'plain', '')
    await expect(check).toHaveCount(0)
    await expect(slider).toHaveCount(0)
    // the 2D slice of a result with a perfusion: none either
    await page.goto(`/?result=${encodeURIComponent(url('alongx'))}`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@0')
    await expect(check).toHaveCount(0)
    await open(page, 'alongx', '')
    await expect(check).not.toBeChecked()
    await expect(slider).toBeDisabled()
    await expect(page.locator('.arrow-legend')).toHaveCount(0)
    await check.check()
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    expect(new URL(page.url()).searchParams.get('arrows')).toBe('1')
    await expect(slider).toBeEnabled()
    await slider.fill('0.5')
    await expect(page.locator('.control-arrows .slider-value')).toHaveText('50 %')
    await expect.poll(() => new URL(page.url()).searchParams.get('aop')).toBe('0.5')
    // a reload shows the same
    await page.reload()
    await drawn(page)
    await expect(check).toBeChecked()
    await expect(slider).toHaveValue('0.5')
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    // off: out of the URL, no legend
    await check.uncheck()
    await arrowsDrawn(page, undefined)
    await expect.poll(() => new URL(page.url()).searchParams.get('arrows')).toBeNull()
    await expect(page.locator('.arrow-legend')).toHaveCount(0)
  })

  test('a value of the URL which is none is the default, said', async ({ page }) => {
    await open(page, 'alongx', '&arrows=yes&aop=2')
    await expect(page.locator('.stage-notices')).toContainText(
      'The arrows yes are neither 1 nor 0: the flow arrows are off.',
    )
    await expect(page.locator('.stage-notices')).toContainText(
      "The arrows' opacity 2 is no number from 0 to 1: the flow arrows are opaque.",
    )
    const params = new URL(page.url()).searchParams
    expect(params.get('arrows')).toBeNull()
    expect(params.get('aop')).toBeNull()
  })

  test('a uniform velocity: parallel equal arrows along it in the plane', async ({ page }) => {
    const cam = `&cam=${FROM_ABOVE}`
    for (const store of ['alongx', 'alongy'] as const) {
      await open(page, store, cam)
      const off = await shot(page)
      const { px } = await screen(page)
      /** The screen's direction of +x and +y, 8 px long. */
      const dirOf = (to: Vec3): [number, number] => {
        const [a, b] = [px([300, 300, 300]), px(to)]
        const d = Math.hypot(b[0] - a[0], b[1] - a[1])
        return [(8 * (b[0] - a[0])) / d, (8 * (b[1] - a[1])) / d]
      }
      const [xDir, yDir] = [dirOf([400, 300, 300]), dirOf([300, 400, 300])]
      await open(page, store, `${cam}&arrows=1`)
      await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
      const on = await shot(page)
      const mask = differ(on, off)
      expect(count(mask)).toBeGreaterThan(CUT_ARROWS * CUT_ARROWS * 20)
      const [inX, inY] = [along(mask, on.width, ...xDir), along(mask, on.width, ...yDir)]
      const [first, second] = store === 'alongx' ? [inX, inY] : [inY, inX]
      // along the velocity, the arrows go on; across it, they end
      expect(first).toBeGreaterThan(0.5)
      expect(first).toBeGreaterThan(2 * second)
      // the legend states the scale: on the cut, the speed in the plane
      const scale = scaleOf(store, 'cut')
      if (!scale) throw new Error('no scale')
      const legend = page.locator('.arrow-legend')
      await expect(legend).toHaveAttribute('data-a', String(scale.a))
      await expect(legend).toHaveAttribute('data-v0', String(scale.v0))
      await expect(legend).toHaveAttribute('data-layout', 'cut')
      await expect(legend).toContainText(
        /a\u00a0=\u00a0[\d.]+\u00a0µm, v\u2080\u00a0=\u00a0[\d.]+\u00a0µm\/s/,
      )
      await expect(legend).toContainText(
        `One every ${(L / CUT_ARROWS).toFixed(1)}\u00a0µm on the cut`,
      )
    }
  })

  test('a known shear: the lengths a ln(1 + |v| / v0)', async ({ page }) => {
    const cam = `&cam=${NEAR_ABOVE}`
    await open(page, 'shear', cam)
    const off = await shot(page)
    await open(page, 'shear', `${cam}&arrows=1`)
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    const on = await shot(page)
    const mask = differ(on, off)
    const { px, scale: pxPerUm } = await screen(page, NEAR_ABOVE)
    const scale = scaleOf('shear', 'cut')
    if (!scale) throw new Error('no scale')
    const spacing = scale.spacing
    // the arrows of a row of feet along x (x on the screen too): the longest run of the mask
    // along the row's middle, the length of its arrows (all alike), to the antialiased tip
    const [x0, x1] = [px([0, 0, 300])[0], px([L, 0, 300])[0]]
    expect(Math.abs(x1 - x0)).toBeGreaterThan(400)
    const step = x1 > x0 ? 1 : -1
    const last = CUT_ARROWS - 1
    for (const row of [
      0,
      Math.round(last / 4),
      Math.round(last / 2),
      Math.round((3 * last) / 4),
      last,
    ]) {
      const y = (row + 0.5) * spacing
      const py = Math.round(px([L / 2, y, 300])[1])
      let longest = 0
      let run = 0
      for (let x = Math.round(x0); x !== Math.round(x1); x += step) {
        if (mask[x + on.width * py]) longest = Math.max(longest, ++run)
        else run = 0
      }
      const expected = scale.a * Math.log1p((G * layer(y)) / scale.v0) * pxPerUm
      expect(Math.abs(longest - expected)).toBeLessThanOrEqual(2.5)
    }
  })

  test('zero velocity draws no arrow: the picture as without them', async ({ page }) => {
    await open(page, 'still', `&cam=${FROM_ABOVE}`)
    const off = await shot(page)
    await page.getByRole('checkbox', { name: 'Flow arrows' }).check()
    await arrowsDrawn(page, 0)
    expect((await shot(page)).data.equals(off.data)).toBe(true)
    await expect(page.locator('.arrow-legend')).toContainText(
      'The speed is 0 everywhere: no arrows.',
    )
  })

  test('opacity 0 draws none, a half lets the cut face through', async ({ page }) => {
    const cam = `&cam=${FROM_ABOVE}`
    await open(page, 'alongx', cam)
    const off = await shot(page)
    await open(page, 'alongx', `${cam}&arrows=1`)
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    const opaque = await shot(page)
    await open(page, 'alongx', `${cam}&arrows=1&aop=0.5`)
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    const half = await shot(page)
    expect(count(differ(half, off))).toBeGreaterThan(0)
    expect(count(differ(half, opaque))).toBeGreaterThan(0)
    await open(page, 'alongx', `${cam}&arrows=1&aop=0`)
    await arrowsDrawn(page, 0)
    expect((await shot(page)).data.equals(off.data)).toBe(true)
  })

  for (const mode of ['volume', 'iso'] as const) {
    test(`the ${mode} mode: sparse 3D arrows of the whole velocity`, async ({ page }) => {
      const query = `&cam=${FROM_ABOVE}&mode=${mode}`
      await open(page, 'alongx', query)
      const view = page.locator('.mesh-view3d')
      await expect(view).toHaveAttribute('data-mode', mode, { timeout: 20_000 })
      const off = await shot(page)
      await page.getByRole('checkbox', { name: 'Flow arrows' }).check()
      await arrowsDrawn(page, VOLUME_ARROWS ** 3)
      const on = await shot(page)
      expect(count(differ(on, off))).toBeGreaterThan(100)
      const scale = scaleOf('alongx', 'volume')
      await expect(page.locator('.arrow-legend')).toHaveAttribute('data-layout', 'volume')
      await expect(page.locator('.arrow-legend')).toHaveAttribute(
        'data-spacing',
        String(scale?.spacing),
      )
      await expect(page.locator('.arrow-legend')).toContainText(
        `One every ${(L / VOLUME_ARROWS).toFixed(1)}\u00a0µm in the volume`,
      )
    })
  }

  test('found again when the clip moves, not when the view turns', async ({ page }) => {
    await open(page, 'shear', `&cam=${FROM_ABOVE}&arrows=1`)
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    const requests = () =>
      page.evaluate(async () => {
        const path = '/src/gpu3d/arrow-field.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/arrow-field')
        return module.arrowRequests()
      })
    const before = await requests()
    const canvas = page.locator(CANVAS3D)
    await canvas.focus()
    const cam = page.locator('.mesh-view3d')
    for (let k = 0; k < 5; k++) {
      const was = await cam.getAttribute('data-cam')
      await page.keyboard.press('ArrowLeft')
      await expect(cam).not.toHaveAttribute('data-cam', was ?? '')
    }
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    expect(await requests()).toBe(before)
    // the clip moved: found again for the new plane
    await page.goto(
      `/?result=${encodeURIComponent(url('shear'))}&view=3d&cam=${FROM_ABOVE}&arrows=1&slice=z:150`,
    )
    await drawn(page, '3d:z:150:below')
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    const slider = page.getByRole('slider', { name: 'Slice position' })
    const at = await requests()
    await slider.fill('200')
    await drawn(page, '3d:z:200:below')
    await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
    expect(await requests()).toBe(at + 1)
  })
})

/**
 * The screenshots of the review by eye: the arrows on the cut face and in the volume mode with
 * their legend and controls, at 1280 and 390 px, light and dark. Into `VIEWER_SHOTS` when it is
 * set, else with the test's results.
 */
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
    test.describe(`review arrows ${name}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_arrows_${name}`, async ({ page }, testInfo) => {
        await open(page, 'shear', '&arrows=1')
        await arrowsDrawn(page, CUT_ARROWS * CUT_ARROWS)
        await review(page, testInfo, `arrows-cut-${name}.png`)
        await open(page, 'shear', '&arrows=1&mode=volume&aop=0.8')
        await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-mode', 'volume', {
          timeout: 20_000,
        })
        await arrowsDrawn(page, VOLUME_ARROWS ** 3)
        await review(page, testInfo, `arrows-volume-${name}.png`)
      })
    })
  }
}
