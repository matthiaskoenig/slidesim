// The vessel trees in the shell (Chromium with WebGPU on SwiftShader): the Vessel trees group of
// the tool bar in the 3D view of a result with vessel trees (a check box per tree with its
// swatch), the vessels' opacity beside the tissue's, the trees shown and their opacity in the
// address (`trees=`, `vop=`), the probe's tree and radius of the tube under the pointer; a result
// without vessel trees as before. The stores are the fixture's box with `fixtureVessels` and
// without.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { box3dMesh, fixtureBox3d, fixtureVessels } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { TAG_COLOURS } from '../src/gpu/style'
import { parseOrbit, project, type Vec3 } from '../src/gpu3d/orbit'
import { box3 } from '../src/slice/plane'

const BOX_N = 8
const BOX = box3dMesh(BOX_N)
const TIMES = [0, 60]
const CANVAS3D = '.mesh-view3d canvas'
const FROM_ABOVE = '300,300,300,-90,89.4,2400'
const SCENE = '3d:z:300:below'
/** The point of A's cap on the cut face at z = 300 (its second segment, radius 20). */
const A_CAP: Vec3 = [300, 450, 300]
/** A point of the cut face away from every tube. */
const TISSUE: Vec3 = [100, 500, 300]

let dir: string
let server: Served
let boxUrl: string
let plainUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-vessels-shell-'))
  const box = { n: BOX_N, times: TIMES, written: TIMES.length }
  await fixtureBox3d(join(dir, 'box'), { ...box, vessels: fixtureVessels() })
  await fixtureBox3d(join(dir, 'plain'), box)
  server = await serve(dir)
  boxUrl = `${server.url}box/result.zarr`
  plainUrl = `${server.url}plain/result.zarr`
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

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

/** Opens the app on `store` with `query`, in the 3D view from above, and waits for S drawn. */
async function open(page: Page, store: string, query = ''): Promise<void> {
  await page.goto(`/?result=${encodeURIComponent(store)}&view=3d&cam=${FROM_ABOVE}${query}`)
  await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
  await drawn(page)
}

async function drawn(page: Page): Promise<void> {
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn', 'field:S@0', { timeout: 20_000 })
  await expect(viewer).toHaveAttribute('data-drawn-slice', SCENE)
  await expect(viewer).toHaveAttribute('data-busy', 'false')
}

/** The page point of `um` in the 3D canvas, seen from above. */
async function pagePoint(page: Page, um: Vec3): Promise<[number, number]> {
  const rect = await page.locator(CANVAS3D).boundingBox()
  const orbit = parseOrbit(FROM_ABOVE, box3(BOX.vertices))
  if (!rect || !orbit) throw new Error('no canvas')
  const q = project(orbit, rect.width / rect.height, um)
  if (!q) throw new Error('behind the eye')
  return [rect.x + ((q[0] + 1) / 2) * rect.width, rect.y + ((1 - q[1]) / 2) * rect.height]
}

/** The colour of the 3D canvas at the page point `at`. */
async function colourAt(page: Page, at: [number, number]): Promise<[number, number, number]> {
  const rect = await page.locator(CANVAS3D).boundingBox()
  if (!rect) throw new Error('no canvas')
  const png = PNG.sync.read(await page.locator(CANVAS3D).screenshot({ animations: 'disabled' }))
  const scale = png.width / rect.width
  const x = Math.floor((at[0] - rect.x) * scale)
  const y = Math.floor((at[1] - rect.y) * scale)
  const k = 4 * (y * png.width + x)
  return [png.data[k] ?? -1, png.data[k + 1] ?? -1, png.data[k + 2] ?? -1]
}

const param = (page: Page, name: string) => new URL(page.url()).searchParams.get(name)
const group = (page: Page) => page.getByRole('group', { name: 'Vessel trees' })
const css = ([r, g, b]: readonly number[]) => `rgb(${String(r)}, ${String(g)}, ${String(b)})`

test.describe('the vessel trees in the shell', () => {
  test('the Vessel trees group: a check box per tree and its swatch, the opacities', async ({
    page,
  }) => {
    await open(page, boxUrl)
    const trees = [
      ['Arterial', TAG_COLOURS.A_terminal],
      ['Portal', TAG_COLOURS.P_terminal],
      ['Venous', TAG_COLOURS.V_terminal],
      ['Biliary', TAG_COLOURS.bile_wall],
    ] as const
    for (const [label, colour] of trees) {
      const box = group(page).getByRole('checkbox', { name: label })
      await expect(box).toBeChecked()
      const swatch = group(page).locator('.check', { hasText: label }).locator('.swatch')
      await expect(swatch).toHaveCSS('background-color', css(colour ?? []))
    }
    await expect(page.getByRole('slider', { name: 'Vessels opacity' })).toHaveValue('1')
    // the vessels' opacity: a slider with its label, as the tissue's and the arrows'
    const vop = page.locator('.control-vessel-opacity')
    await expect(vop.locator('.label')).toHaveText('Vessels')
    await expect(vop).toContainText('100 %')
    // the opacity of the mesh's colours is the tissue's
    await expect(page.getByRole('slider', { name: 'Tissue opacity' })).toHaveValue('1')
    await expect(page.locator('.control-opacity .label')).toHaveText('Tissue')
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:A,P,V,B vop:1 whole:off',
    )
    // on the 2D slice no tubes: no controls of them
    await page.getByRole('radio', { name: '2D slice' }).click()
    await expect(group(page)).toHaveCount(0)
  })

  test('a result without vessel trees: no controls, no tubes, no vessel in the probe', async ({
    page,
  }) => {
    await open(page, plainUrl, '&trees=A&vop=0.5')
    await expect(group(page)).toHaveCount(0)
    await expect(page.locator('.mesh-view3d')).not.toHaveAttribute('data-vessels', /./)
    await expect(page.locator('.probe-vessel')).toHaveCount(0)
    // the address is left as it was: nothing of it is said
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('the trees shown and their opacity: drawn, in the address, again after a reload', async ({
    page,
  }) => {
    await open(page, boxUrl)
    const cap = await pagePoint(page, A_CAP)
    const red = await colourAt(page, cap)
    expect(red[0] - red[2]).toBeGreaterThan(100)
    await group(page).getByRole('checkbox', { name: 'Arterial' }).uncheck()
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:P,V,B vop:1 whole:off',
    )
    expect(param(page, 'trees')).toBe('P,V,B')
    // the cut face where A's cap was
    const without = await colourAt(page, cap)
    expect(Math.abs(without[0] - without[2])).toBeLessThan(100)
    await page.getByRole('slider', { name: 'Vessels opacity' }).fill('0.4')
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:P,V,B vop:0.4 whole:off',
    )
    expect(param(page, 'vop')).toBe('0.4')
    await page.reload()
    await drawn(page)
    await expect(group(page).getByRole('checkbox', { name: 'Arterial' })).not.toBeChecked()
    await expect(group(page).getByRole('checkbox', { name: 'Venous' })).toBeChecked()
    await expect(page.getByRole('slider', { name: 'Vessels opacity' })).toHaveValue('0.4')
    for (const label of ['Portal', 'Venous', 'Biliary']) {
      await group(page).getByRole('checkbox', { name: label }).uncheck()
    }
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees: vop:0.4 whole:off',
    )
    expect(param(page, 'trees')).toBe('none')
    for (const label of ['Arterial', 'Portal', 'Venous', 'Biliary']) {
      await group(page).getByRole('checkbox', { name: label }).check()
    }
    await page.getByRole('slider', { name: 'Vessels opacity' }).fill('1')
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:A,P,V,B vop:1 whole:off',
    )
    expect(param(page, 'trees')).toBeNull()
    expect(param(page, 'vop')).toBeNull()
    expect(await colourAt(page, cap)).toEqual(red)
  })

  test('what the address gives which the view does not take: said, the default', async ({
    page,
  }) => {
    await open(page, boxUrl, '&trees=V,Q&vop=3')
    await expect(page.locator('.stage-notice')).toHaveText([
      'The result has no vessel tree Q (it has A, P, V, B).',
      "The vessels' opacity 3 is not a share from 0 to 1: they are opaque.",
    ])
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:V vop:1 whole:off',
    )
    expect(param(page, 'trees')).toBe('V')
    expect(param(page, 'vop')).toBeNull()
    // chosen again: nothing more to say
    await group(page).getByRole('checkbox', { name: 'Arterial' }).check()
    await page.getByRole('slider', { name: 'Vessels opacity' }).fill('0.5')
    await expect(page.locator('.stage-notice')).toHaveCount(0)
  })

  test('the whole trees: beyond the box, in the address, the view as fitted', async ({ page }) => {
    // no clip, the default view (from +x, -y, above): V's second segment ends at x = 1200
    await page.goto(`/?result=${encodeURIComponent(boxUrl)}&view=3d&clip=off`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-drawn', 'field:S@0', {
      timeout: 20_000,
    })
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false')
    const cam = await page.locator('.view-panels').getAttribute('data-cam')
    const orbit = parseOrbit(cam ?? '', box3(BOX.vertices))
    const rect = await page.locator(CANVAS3D).boundingBox()
    if (!orbit || !rect) throw new Error('no view')
    const q = project(orbit, rect.width / rect.height, [900, 200, 480 + 35])
    if (!q) throw new Error('behind the eye')
    const at: [number, number] = [
      rect.x + ((q[0] + 1) / 2) * rect.width,
      rect.y + ((1 - q[1]) / 2) * rect.height,
    ]
    const cut = await colourAt(page, at)
    const whole = group(page).getByRole('checkbox', { name: 'Whole trees' })
    await expect(whole).not.toBeChecked()
    await whole.check()
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-vessels',
      'trees:A,P,V,B vop:1 whole:on',
    )
    expect(param(page, 'wtrees')).toBe('1')
    // V beyond the box, in V's blue; the view as it was
    const blue = await colourAt(page, at)
    expect(blue[2] - blue[0]).toBeGreaterThan(100)
    expect(blue).not.toEqual(cut)
    await expect(page.locator('.view-panels')).toHaveAttribute('data-cam', cam ?? '')
    await page.reload()
    await expect(page.locator('.viewer')).toHaveAttribute('data-busy', 'false', { timeout: 20_000 })
    await expect(group(page).getByRole('checkbox', { name: 'Whole trees' })).toBeChecked()
    await group(page).getByRole('checkbox', { name: 'Whole trees' }).uncheck()
    expect(param(page, 'wtrees')).toBeNull()
  })

  test('the probe on a tube: its tree and radius; on the tissue, none', async ({ page }) => {
    await open(page, boxUrl)
    const vessel = page.locator('.probe-vessel')
    await expect(vessel).toHaveCount(2)
    await expect(vessel.nth(0)).not.toHaveAttribute('data-value', /./)
    await page.mouse.move(...(await pagePoint(page, A_CAP)))
    const tree = page.locator('.probe-vessel[data-vessel="tree"]')
    const radius = page.locator('.probe-vessel[data-vessel="radius"]')
    await expect(tree).toHaveAttribute('data-value', 'A')
    await expect(tree).toContainText('Arterial (A)')
    await expect(radius).toHaveAttribute('data-value', '20')
    await expect(radius).toContainText('20.0\u00a0µm')
    // the values of the point on the cut face too
    await expect(page.locator('.probe-cursor[data-layer="field:S"]')).toHaveAttribute(
      'data-value',
      /./,
    )
    await page.mouse.move(...(await pagePoint(page, TISSUE)))
    await expect(tree).not.toHaveAttribute('data-value', /./)
    await expect(radius).not.toHaveAttribute('data-value', /./)
    await expect(page.locator('.probe-cursor[data-layer="field:S"]')).toHaveAttribute(
      'data-value',
      /./,
    )
  })
})

/**
 * The screenshots of the review by eye: the 3D view of the box with its trees, the tissue
 * see-through, the probe on a tube, at 1280 and 390 px, light and dark. Into `VIEWER_SHOTS` when
 * it is set, else with the test's results.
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
    test.describe(`review vessels ${name}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_vessels_${name}`, async ({ page }, testInfo) => {
        await open(page, boxUrl)
        await page.getByRole('slider', { name: 'Tissue opacity' }).fill('0.35')
        await page.mouse.move(...(await pagePoint(page, A_CAP)))
        await expect(page.locator('.probe-vessel[data-vessel="tree"]')).toHaveAttribute(
          'data-value',
          'A',
        )
        // the opacities and the fit wrap as one: on one row, no slider left alone on another,
        // each slider with its label
        const look = page.locator('.control-look > .control')
        await expect(look.locator('.label')).toHaveText(['Tissue', 'Vessels', '\u00a0'])
        if (size.width === 1280) {
          const tops = await look.evaluateAll((controls) =>
            controls.map((c) => Math.round(c.getBoundingClientRect().top)),
          )
          expect(new Set(tops).size).toBe(1)
        }
        await review(page, testInfo, `vessels-page-${name}.png`)
        await review(page, testInfo, `vessels-tools-${name}.png`, '.tools')
        await review(page, testInfo, `vessels-probe-${name}.png`, '.probe')
      })
    })
  }
}
