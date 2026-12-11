// The fixed properties, the totals over time and the run information of a result in the shell
// (Chromium with WebGPU on SwiftShader): the properties as variables of their own group (the same
// at every time, their units, their description as the hint; per vertex or per cell), in the 2D
// view, on the slice of a 3D result and in the 3D view; the Totals plot (the amounts of the fields
// at first, more chosen by their groups, a lane per units, the time shown marked, a growing run's
// lines growing); the About panel (the facts, the phases, the study as JSON); a store without
// these groups as before. The stores are the fixtures with `fixtureProperties`, `fixtureTotals`
// and `fixtureRun`.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  fixtureBox3d,
  fixtureGrid,
  fixtureProperties,
  fixtureRun,
  fixtureTotal,
  fixtureTotals,
  fixtureZonation,
  GRID,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { bounds } from '../src/gpu/geometry'
import { View } from '../src/gpu/view'

const MESH = fixtureGrid()
const TIMES = [0, 60, 120, 180]
const CANVAS = '.mesh-view canvas'
const CANVAS3D = '.mesh-view3d canvas'
const FROM_ABOVE = '300,300,300,-90,89.4,2400'
const NBSP = ' '
const PROPERTIES = fixtureProperties(2, MESH.vertices, MESH.triangles)
/** The grid's extent along x, um. */
const WIDTH = (GRID.cols - 1) * GRID.spacing

let dir: string
let server: Served
/** The grid with the three groups; the grid without them; the box with them. */
let infoUrl: string
let plainUrl: string
let boxUrl: string

/** Writes the grid with the groups, `written` of its times, as `infoN`. */
function writeInfo(name: string, written: number): Promise<string> {
  return writeFixtureResult(join(dir, name), {
    ...MESH,
    times: TIMES,
    written,
    properties: PROPERTIES,
    totals: fixtureTotals(2, TIMES, written),
    run: fixtureRun(2, written === TIMES.length),
  })
}

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-info-'))
  await writeInfo('info', TIMES.length)
  await writeFixtureResult(join(dir, 'plain'), { ...MESH, times: TIMES, written: TIMES.length })
  await fixtureBox3d(join(dir, 'box'), {
    n: 6,
    times: TIMES,
    written: TIMES.length,
    properties: true,
    totals: true,
    run: true,
  })
  server = await serve(dir)
  infoUrl = `${server.url}info/result.zarr`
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

/** Opens the app on `store` with `query`, once the panels show `frames` and nothing loads. */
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

/** Waits until the panels show `frames` (on `slice`) and nothing loads. */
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

/** The value of the probe's row of `key` (`property:zonation`). */
async function probeValue(page: Page, key: string): Promise<number> {
  const row = page.locator(`.probe-cursor[data-layer="${key}"]`)
  await expect(row).toHaveAttribute('data-value', /./)
  return Number(await row.getAttribute('data-value'))
}

/**
 * The values of the points of the Totals plot's line of `name`, by time index, in the units of its
 * lane.
 */
async function totalPoints(page: Page, name: string): Promise<number[]> {
  const points = page.locator(`.totals-plot .line[data-total="${name}"] .point`)
  return (await points.evaluateAll((all) => all.map((p) => p.getAttribute('data-value')))).map(
    Number,
  )
}

test.describe('the properties in the 2D view', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the properties are variables of their own group, the same at every time', async ({
    page,
  }) => {
    await open(page, infoUrl, '', ['field:S@0'])
    await page.getByRole('button', { name: 'Add variable' }).click()
    const group = page.getByRole('group', { name: 'Properties' })
    await expect(group.getByRole('menuitem')).toHaveText([
      'element area (µm²)',
      'zonation',
      'S diffusion (µm²/s)',
    ])
    // the description, with the id, is the hint
    await expect(group.getByRole('menuitem', { name: 'element area' })).toHaveAttribute(
      'title',
      'the volume of each cell of the mesh (mesh.volume)',
    )
    await group.getByRole('menuitem', { name: 'zonation' }).click()
    await drawn(page, ['field:S@0', 'property:zonation'])
    expect(new URL(page.url()).searchParams.get('vars')).toBe('S,zonation')
    const chip = page.locator('.chip[data-layer="property:zonation"] select')
    await expect(chip.locator('optgroup[label="Properties"] option')).toHaveText([
      'element area (µm²)',
      'zonation',
      'S diffusion (µm²/s)',
    ])
    await expect(chip).toHaveAttribute(
      'title',
      'zonation: the position from the portal (0) to the central (1) wall',
    )
    const legend = page.locator('.legend').nth(1)
    // visible under its name too, without hovering
    await expect(legend.locator('.hint')).toHaveText(
      'the position from the portal (0) to the central (1) wall',
    )
    await expect(legend).toContainText('Steady: the same at every time')
    const viewer = page.locator('.viewer')
    await expect(viewer).toHaveAttribute('data-drawn-range', / 0,1$/)
    // the time bar moves S, not the property
    const before = await shot(page, CANVAS, 1)
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S@1', 'property:zonation'])
    expect((await shot(page, CANVAS, 1)).data.equals(before.data)).toBe(true)
    await expect(page.locator(CANVAS).nth(1)).toHaveAttribute(
      'aria-label',
      /^zonation on the mesh, viridis from 0\.00 to 1\.00$/,
    )
  })

  test('the probe reads a property of the points and one of the cells', async ({ page }) => {
    await open(page, infoUrl, '&vars=zonation,mesh.volume', [
      'property:zonation',
      'property:mesh.volume',
    ])
    const volumes = PROPERTIES[0]?.values ?? new Float64Array()
    for (const k of [3, 40, 57]) {
      const um = centroid(k)
      await page.mouse.move(...(await gridPoint(page, um)))
      // linear in x: exact up to the pointer's place, a thousandth of a um
      const z = await probeValue(page, 'property:zonation')
      expect(Math.abs(z - fixtureZonation(um[0] - GRID.x0, WIDTH))).toBeLessThan(1e-5)
      // the cell's own value, as it is
      expect(await probeValue(page, 'property:mesh.volume')).toBe(volumes[k])
    }
    // its units: µm² (no units for the zonation)
    await expect(
      page.locator('.probe-cursor[data-layer="property:mesh.volume"] .probe-value'),
    ).toHaveText(/\u00a0µm²$/)
    // a property has no time course
    await page.mouse.click(...(await gridPoint(page, centroid(40))))
    await expect(page.locator('.course .plot-note')).toHaveText(
      'The variables shown are the same at every time: they have no time course.',
    )
  })

  test('a store without the groups shows nothing of them', async ({ page }) => {
    await open(page, plainUrl, '&vars=zonation', ['field:S@0'])
    await expect.poll(() => new URL(page.url()).searchParams.get('vars')).toBe('S')
    await expect(page.locator('.totals-plot')).toHaveCount(0)
    await expect(page.locator('.about')).toHaveCount(0)
    await page.getByRole('button', { name: 'Add variable' }).click()
    await expect(page.getByRole('menu')).toBeVisible()
    await expect(page.getByRole('group', { name: 'Properties' })).toHaveCount(0)
  })

  test('the groups leave the picture of a field as it was', async ({ page }) => {
    await open(page, plainUrl, '&vars=S,protein', ['field:S@0', 'cells:protein@0'])
    const plain = [await shot(page, CANVAS, 0), await shot(page, CANVAS, 1)]
    await open(page, infoUrl, '&vars=S,protein', ['field:S@0', 'cells:protein@0'])
    const info = [await shot(page, CANVAS, 0), await shot(page, CANVAS, 1)]
    for (const k of [0, 1])
      expect(info[k]?.data.equals(plain[k]?.data ?? Buffer.alloc(0))).toBe(true)
  })
})

test.describe('the properties of a 3D result', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('a property of the cells on the slice and in the 3D view', async ({ page }) => {
    // the volumes of the box's tetrahedra: a sixth of a cube of 100 um each
    await open(page, boxUrl, '&vars=mesh.volume&slice=z:300', ['property:mesh.volume'], 'z:300')
    const viewer = page.locator('.viewer')
    const sixth = String(100 ** 3 / 6)
    await expect(viewer).toHaveAttribute('data-drawn-range', new RegExp(`^${sixth},${sixth}$`))
    const box = await page.locator(CANVAS).boundingBox()
    if (!box) throw new Error('no canvas')
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    const at = page.locator('.probe-cursor[data-layer="property:mesh.volume"]')
    await expect(at).toHaveAttribute('data-value', /./)
    expect(Math.abs(Number(await at.getAttribute('data-value')) - 100 ** 3 / 6)).toBeLessThan(1e-6)
    await expect(at.locator('.probe-value')).toHaveText(/\u00a0µm³$/)
    // in the 3D view: the zonation, nodal, drawn
    await open(
      page,
      boxUrl,
      `&view=3d&vars=zonation&cam=${FROM_ABOVE}`,
      ['property:zonation'],
      '3d:z:300:below',
    )
    const colours = new Set<number>()
    const png = await shot(page, CANVAS3D)
    for (let i = 0; i < png.data.length; i += 4) {
      colours.add(
        ((png.data[i] ?? 0) << 16) | ((png.data[i + 1] ?? 0) << 8) | (png.data[i + 2] ?? 0),
      )
    }
    expect(colours.size).toBeGreaterThan(50)
  })
})

test.describe('the totals', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the amounts of the fields at first, more chosen by their groups', async ({ page }) => {
    await open(page, infoUrl, '', ['field:S@0'])
    const totals = page.locator('.totals-plot')
    await expect(totals.getByRole('heading', { name: 'Totals over time' })).toBeVisible()
    // the amounts of S and P in one lane, its units by its name
    const lanes = totals.locator('.lane')
    await expect(lanes).toHaveCount(1)
    // in mol, per µm of the 2D lobule: 1 mM·µm² is 1 amol/µm, the lane's largest 1.15 fmol/µm
    await expect(lanes.locator('.lane-name')).toHaveText('Amounts (fmol/µm)')
    expect(await totalPoints(page, 'S.amount')).toEqual(
      TIMES.map((_, t) => fixtureTotal('S.amount', t) / 1000),
    )
    expect(await totalPoints(page, 'P.amount')).toEqual(
      TIMES.map((_, t) => fixtureTotal('P.amount', t) / 1000),
    )
    const entries = totals.locator('.total-entry')
    await expect(entries.locator('.total-name')).toHaveText(['S', 'P'])
    // letters, not the numbers of the pinned points
    await expect(entries.locator('.badge')).toHaveText(['A', 'B'])
    await expect(totals.locator('.line[data-total="S.amount"] .end-label')).toHaveText('A')
    // each value in mol with its own prefix, as the live page's totals; a zero, which has none,
    // in its lane's
    await expect(entries.locator('.total-value')).toHaveText([
      `1.00${NBSP}fmol/µm`,
      `0.00${NBSP}fmol/µm`,
    ])
    // the colours of the totals, not those of the points
    const colour = await entries
      .first()
      .locator('.badge')
      .evaluate((badge) => getComputedStyle(badge).backgroundColor)
    expect(colour).toBe('rgb(136, 34, 85)')
    // a description shown in words, under the legend, for the entry hovered or focused
    const hint = totals.locator('.totals-legend + .totals-hint')
    // empty while no total is highlighted
    await expect(hint).toHaveText('')
    await entries.first().focus()
    await expect(hint).toHaveText("S: the fixture's S.amount")
    await expect(totals.locator('.line.highlighted')).toHaveAttribute('data-total', 'S.amount')
    await page.keyboard.press('Tab')
    await expect(hint).toHaveText("P: the fixture's P.amount")
    await expect(totals.locator('.line.highlighted')).toHaveAttribute('data-total', 'P.amount')
    // Choose: the totals in their groups
    const choose = totals.getByRole('button', { name: 'Choose' })
    await expect(choose).toHaveAttribute('aria-expanded', 'false')
    await choose.click()
    await expect(choose).toHaveAttribute('aria-expanded', 'true')
    const groups = totals.locator('.totals-group')
    await expect(groups.locator('legend')).toHaveText(['Amounts', 'Flows', 'Uptake', 'Balance'])
    await expect(groups.nth(1).locator('.check-name')).toHaveText([
      'S in through portal wall',
      'S in through central wall',
    ])
    await expect(groups.nth(0).getByRole('checkbox')).toHaveCount(3)
    await expect(groups.nth(0).getByRole('checkbox', { name: 'S', exact: true })).toBeChecked()
    // the flows: a second lane, of rates, none at time 0
    await groups.nth(1).getByRole('checkbox', { name: 'S in through portal wall' }).check()
    const exchange = groups.nth(2).getByRole('checkbox', { name: 'S exchange with the cells' })
    // the hint line under the boxes: empty while no box is pointed at, one line high, so that
    // nothing below it moves when it fills
    const choice = totals.locator('.totals-choice')
    const choiceHint = choice.locator('.totals-hint')
    await page.mouse.move(0, 0)
    await expect(choiceHint).toHaveText('')
    const plot = totals.locator('.plot-box')
    const [emptyLine, plotBefore] = await Promise.all([
      choiceHint.boundingBox(),
      plot.boundingBox(),
    ])
    const lineHeight = await choiceHint.evaluate((p) => parseFloat(getComputedStyle(p).fontSize))
    expect(emptyLine?.height ?? 0).toBeGreaterThan(lineHeight)
    expect(emptyLine?.height ?? 0).toBeLessThan(2 * lineHeight)
    // a box hovered: its description; it stays while the pointer crosses to the next box
    const flows = groups.nth(1).locator('label.check')
    await flows.first().hover()
    await expect(choiceHint).toHaveText(
      "S in through portal wall: the fixture's S.inflow.portal_wall",
    )
    expect(await choiceHint.boundingBox()).toEqual(emptyLine)
    expect(await plot.boundingBox()).toEqual(plotBefore)
    // whole in its box's tooltip, which a longer one is cut to the line
    await expect(flows.first()).toHaveAttribute(
      'title',
      "S in through portal wall: the fixture's S.inflow.portal_wall",
    )
    const [a, b] = await Promise.all([flows.nth(0).boundingBox(), flows.nth(1).boundingBox()])
    // between the two boxes, on neither
    await page.mouse.move((a?.x ?? 0) + 40, ((a?.y ?? 0) + (a?.height ?? 0) + (b?.y ?? 0)) / 2)
    await expect(choiceHint).toHaveText(
      "S in through portal wall: the fixture's S.inflow.portal_wall",
    )
    await flows.nth(1).hover()
    await expect(choiceHint).toHaveText(
      "S in through central wall: the fixture's S.inflow.central_wall",
    )
    // the pointer out of the choice: empty again
    await page.mouse.move(0, 0)
    await expect(choiceHint).toHaveText('')
    // the description of a box focused, in words
    await exchange.focus()
    await expect(totals.locator('.totals-choice .totals-hint')).toHaveText(
      "S exchange with the cells: the fixture's S.exchange",
    )
    await exchange.check()
    await expect(lanes).toHaveCount(2)
    await expect(lanes.locator('.lane-name')).toHaveText([
      'Amounts (fmol/µm)',
      'Rates (amol/(µm·s))',
    ])
    expect(await totalPoints(page, 'S.inflow.portal_wall')).toEqual(
      [1, 2, 3].map((t) => fixtureTotal('S.inflow.portal_wall', t)),
    )
    await expect(totals.locator('.line[data-total="S.exchange"] .end-label')).toHaveText('D')
    // the amount of S taken away: its number is free again
    await groups.nth(0).getByRole('checkbox', { name: 'S', exact: true }).uncheck()
    await expect(totals.locator('.line[data-total="S.amount"]')).toHaveCount(0)
    await groups.nth(3).getByRole('checkbox', { name: 'S balance residual' }).check()
    await expect(totals.locator('.line[data-total="S.residual"] .end-label')).toHaveText('A')
  })

  test('the time shown is marked, the legend says the values there', async ({ page }) => {
    await open(page, infoUrl, '&time=60', ['field:S@1'])
    const totals = page.locator('.totals-plot')
    await expect(totals.locator('.now')).toHaveAttribute('data-t', '1')
    await expect(totals.locator('.line[data-total="S.amount"] .point.current')).toHaveAttribute(
      'data-value',
      '1.05',
    )
    await expect(totals.locator('.total-value').first()).toHaveAttribute('data-value', '1050')
    const slider = page.getByRole('slider', { name: 'Time' })
    await slider.focus()
    await page.keyboard.press('ArrowRight')
    await drawn(page, ['field:S@2'])
    await expect(totals.locator('.now')).toHaveAttribute('data-t', '2')
    await expect(totals.locator('.total-value').first()).toHaveAttribute('data-value', '1100')
    // the line and its entry highlight together
    await totals.locator('.total-entry').nth(1).hover()
    await expect(totals.locator('.line.highlighted')).toHaveAttribute('data-total', 'P.amount')
    await expect(totals.locator('.line.dimmed')).toHaveAttribute('data-total', 'S.amount')
    // a name cut in the legend's row (beside its value): whole in the hint once its entry has
    // the focus, as by the keyboard or a touch
    await totals.getByRole('button', { name: 'Choose' }).click()
    await totals.getByRole('checkbox', { name: 'S exchange with the cells' }).check()
    await page.mouse.move(0, 0)
    await expect(totals.locator('.totals-choice .totals-hint')).toHaveText('')
    await expect(totals.locator('.totals-legend + .totals-hint')).toHaveText('')
    const cut = totals.locator('.total-entry[data-total="S.exchange"]')
    expect(
      await cut.locator('.total-name').evaluate((name) => name.scrollWidth > name.clientWidth),
    ).toBe(true)
    await cut.focus()
    await expect(totals.locator('.totals-legend + .totals-hint')).toHaveText(
      "S exchange with the cells: the fixture's S.exchange",
    )
  })

  test('the lines of a growing run grow with its times', async ({ page }) => {
    await writeInfo('growing', 2)
    const url = `${server.url}growing/result.zarr`
    await open(page, url, '', ['field:S@0'])
    expect(await totalPoints(page, 'S.amount')).toEqual([1, 1.05])
    const about = page.locator('.about')
    await about.locator('summary').first().click()
    await expect(about.locator('dd[data-fact="Finished"]')).toHaveText('not yet')
    await writeInfo('growing', 4)
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(page.locator('.totals-plot .line[data-total="S.amount"] .point')).toHaveCount(4)
    expect(await totalPoints(page, 'S.amount')).toEqual([1, 1.05, 1.1, 1.15])
    await expect(about.locator('dd[data-fact="Finished"]')).toHaveText('2026-12-03 08:00:48 UTC')
  })
})

test.describe('a read which fails', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('is told until the next read of the totals and the run succeeds', async ({ page }) => {
    await writeInfo('flaky', 2)
    const url = `${server.url}flaky/result.zarr`
    let failing = true
    for (const path of ['totals/S.amount/c/0', 'run/zarr.json']) {
      await page.route(`**/flaky/result.zarr/${path}`, (route) =>
        failing ? route.fulfill({ status: 500, body: '' }) : route.continue(),
      )
    }
    await open(page, url, '', ['field:S@0'])
    const told = page.locator('.stage-errors p')
    await expect(told).toHaveText([
      /^The totals could not be read: /,
      /^The run information could not be read: /,
    ])
    await expect(page.locator('.totals-plot .line')).toHaveCount(0)
    await expect(page.locator('.about')).toHaveCount(0)
    // the server is back and the run goes on: read again, nothing told any more
    failing = false
    await writeInfo('flaky', 3)
    await page.getByRole('button', { name: 'Refresh' }).click()
    await expect(page.locator('.totals-plot .line[data-total="S.amount"] .point')).toHaveCount(3)
    await expect(page.locator('.about')).toHaveCount(1)
    await expect(told).toHaveCount(0)
    // the browser logs each response of 500 as an error: those of this test only
    errors = errors.filter((text) => !text.includes('status of 500'))
  })
})

test.describe('about this run', () => {
  test.use({ viewport: { width: 1280, height: 800 } })

  test('the facts, the phases and the study as run', async ({ page }) => {
    await open(page, infoUrl, '', ['field:S@0'])
    const about = page.locator('.about')
    // closed at first
    await expect(about).not.toHaveAttribute('open')
    await about.getByText('About this run').click()
    await expect(about).toHaveAttribute('open')
    await expect(about.locator('dt')).toHaveText([
      'Study',
      'Scene',
      'slidesim',
      'sbmlsim-core',
      'Processes',
      'Threads',
      'Partition',
      'Linear solves',
      'PETSc options',
      'Started',
      'Finished',
      'Wall time',
    ])
    await expect(about.locator('dd[data-fact="Scene"]')).toHaveText(
      'fixture.scene.json (lobules, 2D)',
    )
    await expect(about.locator('dd[data-fact="slidesim"]')).toHaveText('0.1.0 (0123456789ab)')
    await expect(about.locator('dd[data-fact="Wall time"]')).toHaveText(`48.0${NBSP}s`)
    await expect(about.locator('.phases th')).toHaveText([
      'setup',
      'pressure',
      'transport',
      'cells',
      'exchange',
      'output',
    ])
    await expect(about.locator('tr[data-phase="cells"] .phase-time')).toHaveText(`30.5${NBSP}s`)
    // the study as JSON, in a disclosure of its own
    const study = about.locator('details[data-json="study"]')
    await expect(study.locator('pre')).toBeHidden()
    await study.locator('summary').click()
    // a region of its own name, which scrolls by the keyboard
    const json = study.getByRole('region', { name: 'The study as run, JSON' })
    await expect(json).toHaveAttribute('tabindex', '0')
    // the disclosure's summary is its name, no heading inside it
    await expect(about.locator('summary h2')).toHaveCount(0)
    const text = await json.textContent()
    expect(JSON.parse(text ?? '')).toEqual(fixtureRun(2, true).study)
  })
})

/**
 * The screenshots of the review by eye: the page with the totals and the About panel open, the
 * totals and the menu with the properties, at 1280 and 390 px, light and dark. Into
 * `VIEWER_SHOTS` when it is set, else with the test's results.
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
    test.describe(`review info ${name}`, () => {
      test.use({
        viewport: { width: size.width, height: size.height },
        deviceScaleFactor: size.scale,
        colorScheme: scheme,
      })

      test(`review_info_${name}`, async ({ page }, testInfo) => {
        await open(page, infoUrl, '&vars=S,zonation&time=120', ['field:S@2', 'property:zonation'])
        const totals = page.locator('.totals-plot')
        await totals.getByRole('button', { name: 'Choose' }).click()
        await totals.getByRole('checkbox', { name: 'S in through portal wall' }).check()
        await totals.getByRole('checkbox', { name: 'S exchange with the cells' }).check()
        await expect(totals.locator('.lane')).toHaveCount(2)
        const about = page.locator('.about')
        await about.getByText('About this run').click()
        await about.locator('details[data-json="study"] summary').click()
        // the pointer away: nothing highlighted
        await page.mouse.move(0, 0)
        await review(page, testInfo, `info-page-${name}.png`)
        await review(page, testInfo, `info-totals-${name}.png`, '.totals-plot')
        await review(page, testInfo, `info-about-${name}.png`, '.about')
        await page.getByRole('button', { name: 'Add variable' }).click()
        await expect(page.getByRole('group', { name: 'Properties' })).toBeVisible()
        await review(page, testInfo, `info-menu-${name}.png`)
      })
    })
  }
}
