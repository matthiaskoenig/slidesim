// The voxel viewer's page (voxel.html, voxel/ui/VoxelApp.vue) in Chromium with WebGPU
// (SwiftShader, as CI) on result/5 stores of scripts/fixture-voxel.ts served over HTTP: a store
// opens in a volume panel and its bricks arrive; panels share the time; panels on two grids say
// they cannot share their slices; the probe reads a stored value and its level; the vessels are
// drawn; the totals plot shows a time course; playback advances the time; the About panel shows
// the record of the run and a panel's information button its image's description. The page's
// test hook `window.voxelViewer` reads its state.
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { PNG } from 'pngjs'
import {
  exampleProvenance,
  fixtureVoxel,
  GED_INFO,
  MRI_INFO,
  type FieldFixture,
  type VoxelFixture,
} from '../scripts/fixture-voxel'
import type { Provenance } from '../voxel/store/meta'
import { serve, type Served } from '../scripts/serve'

const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

function fixture(dims: [number, number, number]): VoxelFixture {
  return {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims },
    times: [0, 60, 120],
    fields: [
      { name: 'ged', levels: 2, value, units: 'mM' },
      { name: 'mri', levels: 2, value: (_level, _t, x) => 0.2 + 0.001 * x },
    ],
    properties: [{ name: 'pressure', levels: 2, value: (_level, x) => 400 + x, units: 'Pa' }],
    vessels: {
      start: [0, 0, 0, 100, 100, 50],
      end: [100, 100, 50, 300, 200, 100],
      radius: [20, 10],
      tree: [0, 3],
      trees: ['A', 'P', 'V', 'B'],
      values: { ged: (t, i) => t + i, mri: () => 0.2 },
    },
    totals: {
      time: [0, 30, 60, 90, 120],
      // an amount as the engine writes it, in mM um^3 (amol): 20.3 umol at the end
      series: {
        'ged_bile.outflow.B_root': [0, 5e12, 1e13, 1.5e13, 2.03e13],
        'ged.residual': [0, 0, 0, 0, 0],
      },
      units: { 'ged_bile.outflow.B_root': 'mM um^3', 'ged.residual': '1' },
    },
  }
}

/** The inputs the recorded store holds: its cell model's copy is missing, as a damaged store's. */
const STORED_INPUTS = {
  'inputs/voxel.study.json': '{"version": "study/1", "scene": "voxel.scene.json"}\n',
  'inputs/voxel.scene.json': '{"version": "scene/1"}\n',
  'inputs/study.resolved.json': '{"version": "study/1", "time": {"end": 600}}\n',
}

let dir: string
let server: Served
/**
 * The same directory, `decades.zarr`'s coarsest brick of its first time held back 0.4 s: its
 * sample, and so its range, decided after the panel's finer bricks have arrived.
 */
let sampled: Served

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-app-'))
  await fixtureVoxel(join(dir, 'a.zarr'), fixture([80, 70, 30]))
  await fixtureVoxel(join(dir, 'b.zarr'), fixture([40, 40, 20]))
  // a store with the tissue's velocity: 3, 1 and 0.5 um/s everywhere
  const base = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'flow.zarr'), {
    ...base,
    // a field written at the first time only
    fields: [
      ...base.fields,
      { name: 'early', levels: 2, value, written: (_level, t) => t === 0, units: 'mM' },
    ],
    ...(base.vessels
      ? {
          vessels: {
            ...base.vessels,
            values: { ...base.vessels.values, early: (t: number, i: number) => t + i },
          },
        }
      : {}),
    properties: [
      ...(base.properties ?? []),
      { name: 'velocity_x', levels: 2, value: () => 3, units: 'um/s' },
      { name: 'velocity_y', levels: 2, value: () => 1, units: 'um/s' },
      { name: 'velocity_z', levels: 2, value: () => 0.5, units: 'um/s' },
    ],
  })
  await fixtureVoxel(join(dir, 'long.zarr'), {
    ...fixture([80, 70, 30]),
    times: Array.from({ length: 12 }, (_, t) => 10 * t),
  })
  // the velocity and the pressure over 12 times
  const flowing = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'flowlong.zarr'), {
    ...flowing,
    times: Array.from({ length: 12 }, (_, t) => 10 * t),
    properties: [
      ...(flowing.properties ?? []),
      { name: 'velocity_x', levels: 2, value: () => 3, units: 'um/s' },
      { name: 'velocity_y', levels: 2, value: () => 1, units: 'um/s' },
      { name: 'velocity_z', levels: 2, value: () => 0.5, units: 'um/s' },
    ],
  })
  // a dose: nothing at the first time, the most at the third, less after it
  const dose = fixture([80, 70, 30])
  const peak = [0, 2, 5, 1]
  await fixtureVoxel(join(dir, 'dose.zarr'), {
    ...dose,
    times: [0, 60, 120, 180],
    fields: dose.fields.map((f) =>
      f.name === 'ged' ? { ...f, value: (_level, t, x) => (peak[t] ?? 0) * (1 + 0.01 * x) } : f,
    ),
  })
  // a store with the record of its run, its images described, its inputs stored; as the engine
  // writes them, its arrays have no units of their own (the descriptions have them)
  const recorded = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'recorded.zarr'), {
    ...recorded,
    fields: recorded.fields.map((f) => {
      const described: FieldFixture = { ...f, info: f.name === 'ged' ? GED_INFO : MRI_INFO }
      delete described.units
      return described
    }),
    provenance: exampleProvenance(recorded.grid),
    inputs: STORED_INPUTS,
  })
  // a record with damaged sections: the composition lacks its pieces, the engine's cuda is text
  const damaged = exampleProvenance(recorded.grid) as unknown as Record<
    string,
    Record<string, unknown>
  >
  delete damaged.composition?.pieces
  if (damaged.engine) damaged.engine.cuda = 'yes'
  await fixtureVoxel(join(dir, 'damaged.zarr'), {
    ...recorded,
    provenance: damaged as unknown as Provenance,
  })
  // a store whose first chunk does not decode (a damaged file)
  await fixtureVoxel(join(dir, 'broken.zarr'), fixture([80, 70, 30]))
  // two straight vessels along x in the plane z = 150 um, of pieces in a line: of radius 20 um at
  // y = 250 um (tree A; x 150, 400, 650, 1000 and 1200 um, past the grid's 800, its last piece
  // wholly outside), their lumen far above any value of the field; and of 10 um at y = 450 um
  // (tree V; x 150, 300, 450 and 650 um), the lumen of its first piece below the field's values,
  // of its second none, of its third far above
  // the vessels of tubes.zarr over a field the store holds no chunk of: nothing but the tubes
  const empty = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'tubes-only.zarr'), {
    ...empty,
    fields: empty.fields.map((f) => (f.name === 'ged' ? { ...f, chunk: () => false } : f)),
    vessels: {
      start: [150, 400, 650, 1000, 150, 300, 450].flatMap((x, i) => [x, i < 4 ? 250 : 450, 150]),
      end: [400, 650, 1000, 1200, 300, 450, 650].flatMap((x, i) => [x, i < 4 ? 250 : 450, 150]),
      radius: [20, 20, 20, 20, 10, 10, 10],
      tree: [0, 0, 0, 0, 2, 2, 2],
      trees: ['A', 'P', 'V', 'B'],
      values: { ged: () => 1e9, mri: () => 0.2 },
    },
  })
  await fixtureVoxel(join(dir, 'tubes.zarr'), {
    ...fixture([80, 70, 30]),
    vessels: {
      start: [150, 400, 650, 1000, 150, 300, 450].flatMap((x, i) => [x, i < 4 ? 250 : 450, 150]),
      end: [400, 650, 1000, 1200, 300, 450, 650].flatMap((x, i) => [x, i < 4 ? 250 : 450, 150]),
      radius: [20, 20, 20, 20, 10, 10, 10],
      tree: [0, 0, 0, 0, 2, 2, 2],
      trees: ['A', 'P', 'V', 'B'],
      values: { ged: (_t, i) => (i === 4 ? 0 : i === 5 ? NaN : 1e9), mri: () => 0.2 },
    },
  })
  // the images of the bile run, by name (their widths in the panels' menus): two pressures and
  // two velocities
  const bile = fixture([40, 40, 20])
  const constant = (v: number) => () => v
  await fixtureVoxel(join(dir, 'bile.zarr'), {
    ...bile,
    fields: [
      ...bile.fields,
      { name: 'ged_bile', levels: 2, value, units: 'mM' },
      { name: 'cells.ged', levels: 2, value, units: 'mM' },
    ],
    properties: [
      ...(bile.properties ?? []),
      { name: 'pressure_bile', levels: 2, value: constant(1), units: 'Pa' },
      { name: 'tissue_fraction', levels: 2, value: constant(1) },
      ...['velocity', 'velocity_bile'].flatMap((v) =>
        ['x', 'y', 'z'].map((a) => ({
          name: `${v}_${a}`,
          levels: 2,
          value: constant(1),
          units: 'um/s',
        })),
      ),
    ],
  })
  // a field whose bulk lies from 0.1 to 0.5 but one voxel, far from the vessels, at 1e-40 at
  // every time (as set 100 at 100 um): its stored ranges span 40 decades at each time
  const remote = fixture([80, 70, 30])
  await fixtureVoxel(join(dir, 'remote.zarr'), {
    ...remote,
    fields: remote.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level, _t, x, y, z) =>
              level === 0 && x === 79 && y === 69 && z === 29 ? 1e-40 : 0.1 + 0.005 * x,
          }
        : f,
    ),
  })
  // a field over six decades along x: its default range log, once its sample is in
  const decades = fixture([80, 70, 30])
  const decadesStore: VoxelFixture = {
    ...decades,
    fields: decades.fields.map((f) =>
      f.name === 'ged'
        ? {
            ...f,
            value: (level, t, x) =>
              (t + 1) * 1e-6 * 10 ** ((6 * Math.min(x * 2 ** level, 79)) / 79),
          }
        : f,
    ),
  }
  await fixtureVoxel(join(dir, 'decades.zarr'), decadesStore)
  // a store without vessels
  const plain = fixture([80, 70, 30])
  delete plain.vessels
  await fixtureVoxel(join(dir, 'plain.zarr'), plain)
  await writeFile(join(dir, 'broken.zarr', 'fields', 'ged', '1', 'c', '0', '0', '0', '0'), 'nope')
  server = await serve(dir)
  sampled = await serve(dir, {
    before: (path) =>
      path.includes('/decades.zarr/fields/ged/1/c/0/')
        ? new Promise((done) => setTimeout(done, 400))
        : Promise.resolve(),
  })
})

test.afterAll(async () => {
  await server.close()
  await sampled.close()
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

async function open(page: Page, stores: string[], v?: object, budget = 64): Promise<void> {
  const params = new URLSearchParams({
    store: stores.map((s) => `${server.url}${s}`).join(','),
    budget: String(budget),
  })
  if (v) params.set('v', JSON.stringify(v))
  await page.goto(`/voxel.html?${params.toString()}`)
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
}

/** Waits until the viewer has loaded what it wants (nothing in flight, something resident). */
async function settled(page: Page): Promise<void> {
  await page.waitForFunction(
    () => {
      const s = window.voxelViewer?.stats()
      return s?.loading === 0 && s.resident > 0 && s.frames > 0
    },
    null,
    { timeout: 30_000 },
  )
}

test('the_viewer_shows_a_store_in_a_volume_panel', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels.map((p) => [p.image, p.view])).toEqual([['ged', 'volume']])
  await expect(page.locator('voxstrata-voxel-viewer').locator('canvas')).toHaveCount(1)
})

test('panels_share_the_time', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' },
      { store: 0, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' },
      { store: 0, image: 'pressure', view: 'slice', axis: 0, colormap: 'magma' },
      { store: 0, image: 'ged', view: 'slice', axis: 1, colormap: 'viridis' },
    ],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('canvas')).toHaveCount(4)
  await viewer.locator('input[name="time"]').fill('2')
  await page.waitForFunction(() => window.voxelViewer?.state().time === 2)
  // every panel draws the new time, the property's too (its bricks are those of time 0)
  await page.waitForFunction(() => window.voxelViewer?.shownAt(2) === true, null, {
    timeout: 30_000,
  })
  await expect(viewer.locator('.time-label')).toHaveText('120 s')
})

test('panels_of_two_grids_are_not_synchronized', async ({ page }) => {
  await open(page, ['a.zarr', 'b.zarr'], {
    stores: [],
    time: 0,
    slice: [200, 200, 100],
    panels: [
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
      { store: 1, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
    ],
  })
  await settled(page)
  await expect(page.locator('voxstrata-voxel-viewer').locator('.panel-note').nth(1)).toContainText(
    'another grid',
  )
})

test('the_probe_reads_the_stored_value_and_its_level', async ({ page }) => {
  // the plane z = 155 um (voxel centres of z index 15), the whole x-y extent of 800 x 700 um
  await open(page, ['a.zarr'], {
    stores: [],
    time: 1,
    slice: [0, 0, 155],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
    zooms: { '2': { centre: [400, 350], umPerPixel: 1 } },
  })
  await settled(page)
  // the voxel (12, 34, 15) at its centre: (125, 345, 155) um
  const got = await page.evaluate(() => window.voxelViewer?.probeAt(0, [125, 345, 155]))
  expect(got?.level).toBe(0)
  expect(got?.value).toBe(value(0, 1, 12, 34, 15))
})

test('the_probe_reads_where_the_pointer_rests_after_a_slow_read', async ({ page }) => {
  // the plane z = 155 um at 2 um a pixel: x of 300 um left of the centre in the first brick (x
  // below 640 um), 250 um right of it in the second
  await open(page, ['a.zarr'], {
    stores: [],
    time: 1,
    slice: [0, 0, 155],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
    zooms: { '2': { centre: [400, 350], umPerPixel: 2 } },
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  const canvas = viewer.locator('canvas').first()
  const probe = viewer.locator('.probe').first()
  const box = await canvas.boundingBox()
  if (!box) throw new Error('no canvas')
  const scale = await page.evaluate(() => window.devicePixelRatio || 1)
  const cx = box.x + box.width / 2
  const cy = box.y + box.height / 2
  const rest = { x: cx - 150 / scale, y: cy }
  // where the pointer rests read first: its brick is on the host from then on
  await page.mouse.move(rest.x, rest.y)
  await expect(probe).toContainText('at (')
  const resting = (await probe.textContent()) ?? ''
  await page.mouse.move(cx, cy - 40)
  await expect(probe).not.toHaveText(resting)
  // every brick read from now on held 1.5 s: the second brick's read is in flight while the
  // pointer moves back to rest, whose value is on the host
  await page.route(/a\.zarr\/fields\/.*\/c\//, async (route) => {
    await new Promise((done) => setTimeout(done, 1500))
    await route.continue()
  })
  await page.mouse.move(cx + 125 / scale, cy)
  await page.mouse.move(rest.x, rest.y)
  await expect(probe).toHaveText(resting)
  // the slow read ends and leaves the value where the pointer rests
  await page.waitForTimeout(2500)
  await expect(probe).toHaveText(resting)
})

test('the_vessels_are_drawn_coloured_by_the_lumen_concentration', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  // the tubes join the picture after its first frame
  await page.waitForFunction(() => window.voxelViewer?.stats()?.vessels === 2, null, {
    timeout: 30_000,
  })
})

/** The straight vessels of tubes.zarr: their axis's y (um), their radius (um). */
const TUBES = [
  { y: 250, radius: 20 },
  { y: 450, radius: 10 },
] as const

/**
 * A panel of tubes.zarr seen from straight above: the field's colours pinned far above its values,
 * so that its volume is clear and its iso-surfaces none; the vessels as tubes coloured by their
 * lumen (the top of the range: viridis's yellow).
 */
function tubesView(view: 'volume' | 'iso', panel: object = {}): object {
  return {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    orbit: {
      target: [400, 350, 150],
      yaw: -Math.PI / 2,
      pitch: Math.PI / 2 - 0.01,
      distance: 1000,
    },
    panels: [
      {
        store: 0,
        image: 'ged',
        view,
        axis: 2,
        colormap: 'viridis',
        range: { range: [1e6, 2e6], log: false },
        iso: [1.5e6],
        ...panel,
      },
    ],
  }
}

/** The canvas of the first panel, as on the screen. */
async function canvasShot(page: Page): Promise<PNG> {
  return PNG.sync.read(
    await page.locator('voxstrata-voxel-viewer').locator('canvas').first().screenshot(),
  )
}

/** The colour of the pixel at `p` (CSS px of the canvas). */
function pixel(png: PNG, p: [number, number]): [number, number, number] {
  const x = Math.min(png.width - 1, Math.max(0, Math.floor(p[0])))
  const y = Math.min(png.height - 1, Math.max(0, Math.floor(p[1])))
  const i = (y * png.width + x) * 4
  return [png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0]
}

const distance = (a: number[], b: number[]) =>
  Math.hypot((a[0] ?? 0) - (b[0] ?? 0), (a[1] ?? 0) - (b[1] ?? 0), (a[2] ?? 0) - (b[2] ?? 0))

/** Where the point `p` (um) lies in the first panel's canvas, CSS px. */
async function screenOf(page: Page, p: [number, number, number]): Promise<[number, number]> {
  const at = await page.evaluate((q) => window.voxelViewer?.screenOf(0, q), p)
  if (!at) throw new Error(`${JSON.stringify(p)} is not on the screen`)
  return at
}

/**
 * The width (px) of the tube across the line on the screen from `a` to `b` (um, both beside it),
 * and that line's px per um: the pixels whose colour lies nearer the tube's middle than the
 * background's, sampled at a quarter of a px.
 */
async function widthAcross(
  page: Page,
  png: PNG,
  a: [number, number, number],
  b: [number, number, number],
): Promise<{ px: number; pxPerUm: number; middle: [number, number, number] }> {
  const [p, q] = [await screenOf(page, a), await screenOf(page, b)]
  const length = Math.hypot(q[0] - p[0], q[1] - p[1])
  const at = (t: number): [number, number] => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
  const background = pixel(png, at(0))
  const middle = pixel(png, at(0.5))
  const contrast = distance(middle, background)
  expect(contrast).toBeGreaterThan(60)
  const n = Math.ceil(length * 4)
  let inside = 0
  for (let k = 0; k <= n; k++) {
    if (distance(pixel(png, at(k / n)), background) > contrast / 2) inside++
  }
  return {
    px: (inside / (n + 1)) * length,
    pxPerUm: length / distance(a, b),
    middle,
  }
}

/** Waits until the first panel draws `tubes` tubes and has drawn them. */
async function tubesDrawn(page: Page, tubes: number): Promise<void> {
  await page.waitForFunction((n) => window.voxelViewer?.stats()?.tubes === n, tubes, {
    timeout: 30_000,
  })
  const frames = await page.evaluate(() => window.voxelViewer?.stats()?.frames ?? 0)
  await page.waitForFunction(
    (n) => {
      const s = window.voxelViewer?.stats()
      return (s?.frames ?? 0) > n && s?.loading === 0
    },
    frames,
    { timeout: 30_000 },
  )
}

for (const view of ['volume', 'iso'] as const) {
  test(`the_vessels_are_tubes_of_their_radius in the ${view} view`, async ({ page }) => {
    await open(page, ['tubes.zarr'], tubesView(view))
    await settled(page)
    await tubesDrawn(page, 2)
    const png = await canvasShot(page)
    // across the middle of each vessel's second piece
    for (const { y, radius } of TUBES) {
      const beside = 3 * radius
      const { px, pxPerUm, middle } = await widthAcross(
        page,
        png,
        [525, y - beside, 150],
        [525, y + beside, 150],
      )
      expect(pxPerUm).toBeGreaterThan(0.2)
      expect(Math.abs(px - 2 * radius * pxPerUm)).toBeLessThanOrEqual(2)
      // lit, by its lumen: the top of viridis, yellow
      expect(middle[0]).toBeGreaterThan(150)
      expect(middle[2]).toBeLessThan(100)
    }
    // tree V piece by piece, up to the joints: the bottom of viridis (purple), the tree's blue
    // where the piece has no lumen value, the top of viridis (yellow); no piece's colour runs into
    // its neighbour's
    for (const x of [160, 225, 290]) {
      const purple = pixel(png, await screenOf(page, [x, 450, 150]))
      expect(purple[0]).toBeLessThan(110)
      expect(purple[1]).toBeLessThan(40)
      expect(purple[2]).toBeLessThan(120)
    }
    for (const x of [310, 375, 440]) {
      const blue = pixel(png, await screenOf(page, [x, 450, 150]))
      expect(blue[0]).toBeLessThan(100)
      expect(blue[2]).toBeGreaterThan(150)
    }
    for (const x of [460, 550, 640]) {
      const yellow = pixel(png, await screenOf(page, [x, 450, 150]))
      expect(yellow[0]).toBeGreaterThan(150)
      expect(yellow[2]).toBeLessThan(100)
    }
    // the pieces drawn: those which reach into the grid
    expect(await page.evaluate(() => window.voxelViewer?.stats()?.vessels)).toBe(6)
  })
}

test('the_tube_and_volume_pipelines_compile_ahead_and_only_those_drawn', async ({ page }) => {
  // every render pipeline the page makes, by label, made at once or ahead
  await page.addInitScript(() => {
    const made: { label: string; ahead: boolean }[] = []
    ;(window as unknown as { pipelines: typeof made }).pipelines = made
    const proto = GPUDevice.prototype
    const now = Object.getOwnPropertyDescriptor(proto, 'createRenderPipeline')?.value as (
      this: GPUDevice,
      d: GPURenderPipelineDescriptor,
    ) => GPURenderPipeline
    const ahead = Object.getOwnPropertyDescriptor(proto, 'createRenderPipelineAsync')?.value as (
      this: GPUDevice,
      d: GPURenderPipelineDescriptor,
    ) => Promise<GPURenderPipeline>
    proto.createRenderPipeline = function (this: GPUDevice, d) {
      made.push({ label: d.label ?? '', ahead: false })
      return now.call(this, d)
    }
    proto.createRenderPipelineAsync = function (this: GPUDevice, d) {
      made.push({ label: d.label ?? '', ahead: true })
      return ahead.call(this, d)
    }
  })
  // a small page: the test is of the pipelines, and SwiftShader takes seconds a frame for two
  // volumes of 1280 x 720 on a busy machine (2.4 to 9.2 s a frame measured), past the wait for
  // the tubes
  await page.setViewportSize({ width: 480, height: 320 })
  const view = tubesView('volume') as { panels: object[] }
  await open(page, ['tubes.zarr'], { ...view, panels: [view.panels[0], view.panels[0]] })
  await tubesDrawn(page, 2)
  const made = await page.evaluate(
    () => (window as unknown as { pipelines: { label: string; ahead: boolean }[] }).pipelines,
  )
  const labels = (ahead: boolean) => made.filter((m) => m.ahead === ahead).map((m) => m.label)
  // the tubes and the volume over them compiled ahead, not in a frame
  expect(labels(true).sort()).toEqual(['tubes', 'voxel volume fs 4', 'voxel volume fs_others 4'])
  expect(labels(false)).not.toContain('tubes')
  expect(labels(false).filter((l) => l.startsWith('voxel volume fs'))).toEqual([
    'voxel volume fs 1',
  ])
  // nor any pipeline of the tubes the voxel viewer does not draw with
  for (const unused of ['tubes pick', 'tubes solids', 'tube layer', 'tube caps', 'tubes depth'])
    expect(labels(false)).not.toContain(unused)
})

test('the_tubes_are_drawn_where_the_time_shown_has_no_brick', async ({ page }) => {
  // every brick of the field absent: no first picture of bricks, the tubes drawn all the same
  await open(page, ['tubes-only.zarr'], tubesView('volume'))
  await page.waitForFunction(() => window.voxelViewer?.stats()?.tubes === 2, null, {
    timeout: 30_000,
  })
  expect(await page.evaluate(() => window.voxelViewer?.stats()?.resident)).toBe(0)
})

test('the_tubes_are_coloured_by_tree_or_drawn_as_lines_or_not_at_all', async ({ page }) => {
  await open(page, ['tubes.zarr'], tubesView('volume', { vesselColour: 'tree' }))
  await settled(page)
  await tubesDrawn(page, 2)
  const png = await canvasShot(page)
  // tree A red, tree V blue
  const a = pixel(png, await screenOf(page, [400, 250, 150]))
  const v = pixel(png, await screenOf(page, [400, 450, 150]))
  expect(a[0]).toBeGreaterThan(150)
  expect(a[2]).toBeLessThan(120)
  expect(v[2]).toBeGreaterThan(150)
  expect(v[0]).toBeLessThan(120)
  // the menu: lines, then none; kept in the view's state
  const viewer = page.locator('voxstrata-voxel-viewer')
  const menu = viewer.locator('select[aria-label="vessels"]')
  await expect(menu).toHaveValue('tubes')
  await menu.selectOption('lines')
  await page.waitForFunction(() => {
    const s = window.voxelViewer?.stats()
    return s?.tubes === 0 && s.vessels === 6
  })
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.vessels).toBe('lines')
  await menu.selectOption('none')
  await page.waitForFunction(() => window.voxelViewer?.stats()?.vessels === 0)
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.vessels).toBe('none')
  await viewer.locator('select[aria-label="vessel colour"]').waitFor({ state: 'detached' })
})

/** The largest difference from `background` of the pixels within `r` px of `p`. */
function mostDifferent(png: PNG, p: [number, number], background: number[], r: number): number {
  let most = 0
  for (let dy = -r; dy <= r; dy++)
    for (let dx = -r; dx <= r; dx++) {
      most = Math.max(most, distance(pixel(png, [p[0] + dx, p[1] + dy]), background))
    }
  return most
}

test('the_cutaway_cuts_the_tubes', async ({ page }) => {
  // the cut at x = 400 um: what lies at x < 400 is cut away, the tubes too, and the lines
  await open(page, ['tubes.zarr'], {
    ...tubesView('volume', { axis: 0, cut: true }),
    slice: [400, 350, 150],
  })
  await settled(page)
  await tubesDrawn(page, 2)
  let png = await canvasShot(page)
  const background = pixel(png, await screenOf(page, [400, 350, 150]))
  for (const { y } of TUBES) {
    const kept = pixel(png, await screenOf(page, [500, y, 150]))
    const cut = pixel(png, await screenOf(page, [300, y, 150]))
    expect(distance(kept, background)).toBeGreaterThan(60)
    expect(distance(cut, background)).toBeLessThan(8)
  }
  await page.evaluate(() => window.voxelViewer?.setPanel(0, { vessels: 'lines' }))
  await page.waitForFunction(() => window.voxelViewer?.stats()?.vessels === 6)
  await tubesDrawn(page, 0)
  png = await canvasShot(page)
  for (const { y } of TUBES) {
    expect(mostDifferent(png, await screenOf(page, [500, y, 150]), background, 2)).toBeGreaterThan(
      60,
    )
    expect(mostDifferent(png, await screenOf(page, [300, y, 150]), background, 2)).toBeLessThan(8)
  }
})

test('a_volume_view_without_tubes_keeps_no_multisampled_targets', async ({ page }) => {
  // an iso view (multisampled) of a store without vessels, turned into a volume view: nothing
  // multisampled is drawn there, nothing is kept
  await open(page, ['plain.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis', iso: [300] }],
  })
  await page.waitForFunction(() => window.voxelViewer?.stats()?.iso?.level === 0, null, {
    timeout: 30_000,
  })
  await expect(
    page.locator('voxstrata-voxel-viewer').locator('select[aria-label="vessels"]'),
  ).toBeDisabled()
  await page.evaluate(() => window.voxelViewer?.setPanel(0, { view: 'volume' }))
  await page.waitForFunction(() => window.voxelViewer?.stats()?.panelBytes === 0, null, {
    timeout: 10_000,
  }) // the store's missing vessels, asked for
  errors = errors.filter((e) => !/404|Failed to load resource/.test(e))
})

test('the_totals_plot_shows_a_time_course', async ({ page }) => {
  await open(page, ['a.zarr'])
  await settled(page)
  const plot = page.locator('voxstrata-voxel-viewer').locator('.totals')
  await expect(plot.locator('select option')).toHaveCount(2)
  await expect(plot.locator('path.course')).toHaveCount(1)
  // the amount in mol with an SI prefix, not 2.03e13 mM µm³
  await expect(plot.locator('.course-range')).toHaveText('0 to 20.3 µmol')
})

test('playback_advances_the_time', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' }],
  })
  await settled(page)
  await page.locator('voxstrata-voxel-viewer').locator('button[name="play"]').click()
  await page.waitForFunction(() => (window.voxelViewer?.state().time ?? 0) >= 1, null, {
    timeout: 20_000,
  })
})

test('a_fresh_view_opens_where_its_first_image_shows_the_most', async ({ page }) => {
  // no time in the URL: the dose's largest values, at 120 s, not its first time's zeros
  await open(page, ['dose.zarr'])
  await settled(page)
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.time).toBe(2)
  await expect(page.locator('voxstrata-voxel-viewer').locator('.time-label')).toHaveText('120 s')
  // a time the URL names is kept, the first one too
  await open(page, ['dose.zarr'], { stores: [], time: 0, slice: [0, 0, 0], panels: [] })
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.time).toBe(0)
})

/** A slice of `long.zarr` (12 times, 10 s apart): quick frames on SwiftShader. */
function playing(time: number, more: object = {}): object {
  return {
    stores: [],
    time,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
    ...more,
  }
}

test('playback_loops_to_the_first_time', async ({ page }) => {
  await open(page, ['long.zarr'], playing(9, { speed: 10 }))
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  const loop = viewer.locator('button[name="loop"]')
  await expect(loop).toHaveAttribute('aria-pressed', 'false')
  await loop.click()
  await expect(loop).toHaveAttribute('aria-pressed', 'true')
  await viewer.locator('button[name="play"]').click()
  // past the last time (11) to the first, and on
  await page.waitForFunction(
    () => {
      const times = (window.voxelViewer?.playback().steps ?? []).map((s) => s.time)
      return times.join(',').includes('10,11,0,1')
    },
    null,
    { timeout: 20_000 },
  )
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.loop).toBe(true)
  // without the loop it stops at the last time; Play there starts at the first again
  await loop.click()
  await page.waitForFunction(() => window.voxelViewer?.playback().playing === false, null, {
    timeout: 20_000,
  })
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.time).toBe(11)
  await expect(viewer.locator('button[name="play"]')).toHaveText('Play')
  await viewer.locator('button[name="play"]').click()
  await page.waitForFunction(() => window.voxelViewer?.playback().steps.at(-1)?.time === 0, null, {
    timeout: 20_000,
  })
})

test('playback_at_a_speed_steps_at_its_interval', async ({ page }) => {
  await open(page, ['long.zarr'], playing(0))
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('select[name="speed"]')).toHaveValue('1')
  await viewer.locator('select[name="speed"]').selectOption('2')
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.speed).toBe(2)
  await viewer.locator('button[name="play"]').click()
  await page.waitForFunction(() => (window.voxelViewer?.playback().steps.length ?? 0) >= 7, null, {
    timeout: 20_000,
  })
  const steps = (await page.evaluate(() => window.voxelViewer?.playback().steps)) ?? []
  expect(steps.slice(0, 7).map((s) => s.time)).toEqual([1, 2, 3, 4, 5, 6, 7])
  // on the beat: the six intervals' mean within 5 % of 500 ms, each within 30 % (a slow frame
  // of SwiftShader shifts a step, not the beat)
  const intervals = steps.slice(1, 7).map((s, k) => s.at - (steps[k]?.at ?? 0))
  const mean = intervals.reduce((a, b) => a + b, 0) / intervals.length
  expect(Math.abs(mean - 500), `${intervals.join(', ')} ms`).toBeLessThan(25)
  for (const ms of intervals)
    expect(Math.abs(ms - 500), `${intervals.join(', ')} ms`).toBeLessThan(150)
  // each step's time had arrived when it was drawn, and no note: the store keeps 2/s
  expect(
    await page.evaluate(() => window.voxelViewer?.readyAt(window.voxelViewer.state().time)),
  ).toBe(true)
  await expect(viewer.locator('.play-note')).toHaveText('')
})

test('a_store_too_slow_for_the_speed_slows_playback_and_says_so', async ({ page }) => {
  // every chunk 3 s on its way: a few bricks a second, too few for 10 times a second of two
  // images even at their coarsest
  await page.route(/long\.zarr\/fields\/.*\/c\//, async (route) => {
    await new Promise((done) => setTimeout(done, 3000))
    await route.continue()
  })
  await open(
    page,
    ['long.zarr'],
    playing(0, {
      speed: 10,
      panels: [
        { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
        { store: 0, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' },
      ],
    }),
  )
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.locator('button[name="play"]').click()
  // waiting first, then the rate of the last steps
  await expect(viewer.locator('.play-note')).toContainText('the store cannot keep 10/s', {
    timeout: 20_000,
  })
  await page.waitForFunction(() => (window.voxelViewer?.playback().steps.length ?? 0) >= 5, null, {
    timeout: 60_000,
  })
  await expect(viewer.locator('.play-note')).toContainText('the store cannot keep 10/s: playing at')
  const steps = (await page.evaluate(() => window.voxelViewer?.playback().steps)) ?? []
  const gaps = steps.slice(1).map((s, k) => s.at - (steps[k]?.at ?? 0))
  // slower than the speed's 100 ms, yet every step's time there when it was drawn
  expect(gaps.reduce((a, b) => a + b, 0) / gaps.length).toBeGreaterThan(110)
  expect(
    await page.evaluate(() => window.voxelViewer?.readyAt(window.voxelViewer.state().time)),
  ).toBe(true)
  await viewer.locator('button[name="play"]').click()
  await expect(viewer.locator('.play-note')).toHaveText('')
})

/** Watches the playback note in the page each frame: every text it shows, until `stop()`. */
async function watchNote(page: Page): Promise<void> {
  await page.evaluate(() => {
    const seen: string[] = []
    const w = window as unknown as { notesSeen: string[]; stopNotes: boolean }
    w.notesSeen = seen
    w.stopNotes = false
    const look = () => {
      const note = window.voxelViewer?.playback().note ?? ''
      if (note && !seen.includes(note)) seen.push(note)
      if (!w.stopNotes) requestAnimationFrame(look)
    }
    requestAnimationFrame(look)
  })
}

async function notesSeen(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const w = window as unknown as { notesSeen: string[]; stopNotes: boolean }
    w.stopNotes = true
    return w.notesSeen
  })
}

const stepCount = (page: Page) =>
  page.evaluate(() => window.voxelViewer?.playback().steps.length ?? 0)

/**
 * Plays in a loop once through every time of the store, until the note is gone: the bricks of the
 * times ahead are asked for at Play, and on a loaded machine the first steps may wait for them,
 * which the note rightly says of the store. After the first round every time is held: no step
 * waits for its time.
 */
async function playEveryTimeOnce(page: Page): Promise<void> {
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.locator('button[name="loop"]').click()
  await expect(viewer.locator('button[name="loop"]')).toHaveAttribute('aria-pressed', 'true')
  await viewer.locator('button[name="play"]').click()
  await page.waitForFunction(
    () => (window.voxelViewer?.playback().steps ?? []).some((s) => s.time === 0),
    null,
    { timeout: 30_000 },
  )
  await expect(viewer.locator('.play-note')).toHaveText('', { timeout: 20_000 })
}

/**
 * Every frame of the page made `ms` slower, as on SwiftShader with one CPU (CI): a step comes on
 * the first frame past its beat, late by up to a frame, its time there all along.
 */
async function slowFrames(page: Page, ms: number): Promise<void> {
  await page.evaluate((ms) => {
    const slow = () => {
      const until = performance.now() + ms
      while (performance.now() < until) {
        // the frame's work
      }
      requestAnimationFrame(slow)
    }
    requestAnimationFrame(slow)
  }, ms)
}

test('playback_after_a_hidden_page_says_nothing_of_the_store', async ({ page }) => {
  await open(page, ['long.zarr'], playing(0, { speed: 2 }))
  await settled(page)
  await playEveryTimeOnce(page)
  await watchNote(page)
  // slow frames: no step is late for want of its time, and no word of a slow store
  await slowFrames(page, 120)
  const played = await stepCount(page)
  await page.waitForFunction(
    (n) => (window.voxelViewer?.playback().steps.length ?? 0) >= n,
    played + 2,
  )
  // the page hidden for 3 s (a headless page keeps its frames: hidden as a browser tells it)
  const hide = (hidden: boolean) =>
    page.evaluate((hidden) => {
      Object.defineProperty(document, 'hidden', { value: hidden, configurable: true })
      Object.defineProperty(document, 'visibilityState', {
        value: hidden ? 'hidden' : 'visible',
        configurable: true,
      })
      document.dispatchEvent(new Event('visibilitychange'))
    }, hidden)
  await hide(true)
  const before = await stepCount(page)
  await page.waitForTimeout(3000)
  expect(await stepCount(page)).toBe(before)
  await hide(false)
  // on the beat again from the return, with no word of a slow store
  await page.waitForFunction(
    (n) => (window.voxelViewer?.playback().steps.length ?? 0) >= n + 5,
    before,
    {
      timeout: 20_000,
    },
  )
  expect(await notesSeen(page)).toEqual([])
})

test('playback_holds_while_the_time_is_dragged', async ({ page }) => {
  await open(page, ['long.zarr'], playing(0, { speed: 2 }))
  await settled(page)
  await playEveryTimeOnce(page)
  await watchNote(page)
  // slow frames: no step is late for want of its time, and no word of a slow store
  await slowFrames(page, 120)
  const viewer = page.locator('voxstrata-voxel-viewer')
  const box = await viewer.locator('input[name="time"]').boundingBox()
  if (!box) throw new Error('no time slider')
  // held for 2 s on the middle of the times
  await page.mouse.move(box.x + 4, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 5 })
  const held = await page.evaluate(() => window.voxelViewer?.state().time ?? -1)
  const before = await stepCount(page)
  await page.waitForTimeout(2000)
  expect(await stepCount(page)).toBe(before)
  expect(await page.evaluate(() => window.voxelViewer?.state().time)).toBe(held)
  await page.mouse.up()
  // played on from where it was let go, with no word of a slow store
  await page.waitForFunction(
    (n) => (window.voxelViewer?.playback().steps.length ?? 0) >= n + 3,
    before,
    {
      timeout: 20_000,
    },
  )
  const steps = (await page.evaluate(() => window.voxelViewer?.playback().steps)) ?? []
  expect(steps.at(before)?.time).toBe(held + 1)
  expect(await notesSeen(page)).toEqual([])
})

test('the_playback_note_moves_nothing', async ({ page }) => {
  // a bar of one row at 1024 px; the note over the panels, of no room of its own
  await page.setViewportSize({ width: 1024, height: 700 })
  await page.route(/long\.zarr\/fields\/.*\/c\//, async (route) => {
    await new Promise((done) => setTimeout(done, 3000))
    await route.continue()
  })
  await open(page, ['long.zarr'], playing(0, { speed: 10 }))
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  const note = viewer.locator('.play-note[role="status"]')
  await expect(note).toHaveCount(1)
  await expect(note).toHaveText('')
  const layout = () =>
    page.evaluate(() => {
      const root = document.querySelector('voxstrata-voxel-viewer')?.shadowRoot
      const bar = root?.querySelector('nav.bar')?.getBoundingClientRect()
      const canvases = [...(root?.querySelectorAll('canvas') ?? [])].map((c) => {
        const r = c.getBoundingClientRect()
        return [r.width, r.height]
      })
      return { bar: [bar?.width, bar?.height], canvases }
    })
  const still = await layout()
  await viewer.locator('button[name="play"]').click()
  await expect(note).toContainText('the store cannot keep 10/s', { timeout: 20_000 })
  expect(await layout()).toEqual(still)
})

test('playback_never_stalls_where_flow_and_lines_fill_a_small_atlas', async ({ page }) => {
  // a slice with the pressure lines and the flow lines on: the time shown and the properties
  // take most of 32 bricks of atlas, the next time at its finest no longer fits beside them
  for (const [budget, partial] of [
    ['32', false],
    ['16', true],
  ] as const) {
    const params = new URLSearchParams({
      store: `${server.url}flowlong.zarr`,
      budget,
      v: JSON.stringify(
        playing(0, {
          speed: 2,
          panels: [
            {
              store: 0,
              image: 'ged',
              view: 'slice',
              axis: 2,
              colormap: 'viridis',
              lines: 'pressure',
              flow: { lines: true },
            },
          ],
        }),
      ),
    })
    await page.goto(`/voxel.html?${params.toString()}`)
    await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
    await page.waitForFunction(() => (window.voxelViewer?.stats()?.loading ?? 1) === 0, null, {
      timeout: 30_000,
    })
    await page.locator('voxstrata-voxel-viewer').locator('button[name="play"]').click()
    await page.waitForFunction(
      () => (window.voxelViewer?.playback().steps.length ?? 0) >= 4,
      null,
      {
        timeout: 20_000,
      },
    )
    const note = await page.evaluate(() => window.voxelViewer?.playback().note ?? '')
    // (a loaded machine may slow it, and that note is a true one: not the atlas's)
    if (partial) expect(note).toContain('the GPU budget holds the next times only in part')
    else expect(note).not.toContain('GPU budget')
  }
})

test('a_store_opened_later_opens_where_its_image_shows_the_most', async ({ page }) => {
  await page.goto('/voxel.html?budget=64')
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.locator('input[type="url"]').fill(`${server.url}dose.zarr`)
  await viewer.getByRole('button', { name: 'Open', exact: true }).click()
  await page.waitForFunction(() => (window.voxelViewer?.state().stores.length ?? 0) === 1)
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.time).toBe(2)
})

test('play_keeps_the_picture_until_the_first_step', async ({ page }) => {
  await open(page, ['long.zarr'], playing(0, { speed: 0.5 }))
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  const drawnAt = await page.evaluate(() => window.voxelViewer?.playback().coarser)
  expect(drawnAt).toBe(0)
  await viewer.locator('button[name="play"]').click()
  // the first step 2 s away: the time shown drawn as at rest meanwhile
  for (let k = 0; k < 5; k++) {
    expect(await page.evaluate(() => window.voxelViewer?.playback().coarser)).toBe(0)
    expect(await page.evaluate(() => window.voxelViewer?.playback().steps.length)).toBe(0)
    await page.waitForTimeout(200)
  }
})

test('a_panel_added_while_playing_is_waited_for', async ({ page }) => {
  await open(page, ['long.zarr'], playing(0, { speed: 2 }))
  await settled(page)
  await page.locator('voxstrata-voxel-viewer').locator('button[name="play"]').click()
  // the next time is there for the panel drawn; a panel just added has nothing drawn yet
  await page.waitForFunction(() => window.voxelViewer?.readyAt(1) === true)
  const ready = await page.evaluate(() => {
    const root = document.querySelector('voxstrata-voxel-viewer')?.shadowRoot
    const add = [...(root?.querySelectorAll('button') ?? [])].find(
      (b) => b.textContent.trim() === 'Add panel',
    )
    add?.click()
    return window.voxelViewer?.readyAt(1)
  })
  expect(ready).toBe(false)
})

test('the_time_bar_reads_as_it_shows', async ({ page }) => {
  await open(page, ['long.zarr'], playing(3))
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  // Play's state is its name alone (no pressed state beside it); the slider reads in seconds
  const play = viewer.getByRole('button', { name: 'Play' })
  await expect(play).not.toHaveAttribute('aria-pressed')
  await expect(viewer.locator('input[name="time"]')).toHaveAttribute('aria-valuetext', '30 s')
  await play.click()
  await expect(viewer.getByRole('button', { name: 'Pause' })).not.toHaveAttribute('aria-pressed')
})

test('stepping_through_many_times_keeps_the_tables_bounded', async ({ page }) => {
  // a slice: the test is of the tables, which go 120 frames after they are last wanted; a volume's
  // frames on SwiftShader take seconds on a busy machine, which made those frames minutes
  await open(page, ['long.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
  })
  await settled(page)
  for (let t = 1; t < 12; t++) {
    await page.evaluate((t) => window.voxelViewer?.setTime(t), t)
    await page.waitForFunction((t) => window.voxelViewer?.shownAt(t) === true, t, {
      timeout: 30_000,
    })
  }
  // the tables of the times no longer shown are dropped after about 2 s of frames
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.tables ?? 99) <= 3, null, {
    timeout: 30_000,
  })
})

test('a_failed_brick_is_shown_to_the_user', async ({ page }) => {
  // at the first time, whose chunk is damaged
  await open(page, ['broken.zarr'], { stores: [], time: 0, slice: [0, 0, 0], panels: [] })
  await expect(page.locator('voxstrata-voxel-viewer').locator('.trouble')).toContainText(
    'failed to load',
    { timeout: 30_000 },
  )
})

test('a_store_that_fails_does_not_shift_the_others', async ({ page }) => {
  await open(page, ['missing.zarr', 'a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 1, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' }],
  })
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels.map((p) => [p.store, p.image])).toEqual([[0, 'mri']])
  await expect(
    page.locator('voxstrata-voxel-viewer').locator('.error[role="alert"]'),
  ).toContainText('missing.zarr')
  // the browser logs the 404s of the missing store itself
  errors = errors.filter((e) => !/404|Failed to load resource/.test(e))
})

test('the_view_restores_from_the_url_alone', async ({ page }) => {
  const v = {
    stores: [`${server.url}a.zarr`],
    time: 1,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'pressure', view: 'slice', axis: 0, colormap: 'magma' }],
  }
  await page.goto(`/voxel.html?budget=64&v=${encodeURIComponent(JSON.stringify(v))}`)
  await page.waitForFunction(() => window.voxelViewer?.ready === true, null, { timeout: 30_000 })
  await settled(page)
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.stores).toEqual([`${server.url}a.zarr`])
  expect(state?.panels.map((p) => p.image)).toEqual(['pressure'])
  expect(state?.time).toBe(1)
})

test('an_iso_panel_builds_its_surfaces_at_the_finest_whole_level', async ({ page }) => {
  // the field ged at levels 300 and 500 (1 + x + 3 y + 7 z at level 0 and time 0 spans 1 to 490
  // over 80 x 70 x 30 voxels, so only the plane of 300 exists): the grid's two bricks along x at
  // level 0 are few enough, so the surface is built there and the canvas shows it; new levels
  // build it again
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis', iso: [300, 500] },
    ],
  })
  await page.waitForFunction(() => window.voxelViewer?.stats()?.iso?.level === 0, null, {
    timeout: 30_000,
  })
  const vertices = await page.evaluate(() => window.voxelViewer?.isoVertices(0))
  expect(vertices).toBeGreaterThan(300)
  // the canvas shows the surface: pixels far from the page's background
  const png = PNG.sync.read(
    await page.locator('voxstrata-voxel-viewer').locator('canvas').screenshot(),
  )
  let shown = 0
  for (let i = 0; i < png.data.length; i += 4) {
    const [r, g, b] = [png.data[i] ?? 0, png.data[i + 1] ?? 0, png.data[i + 2] ?? 0]
    if (r < 120 && g > 40 && b > 40) shown++
  }
  const lit = shown / (png.width * png.height)
  expect(lit).toBeGreaterThan(0.02)
  // the panel's field of values: typed in, the surfaces built again
  const values = page.locator('voxstrata-voxel-viewer').locator('input[aria-label="iso values"]')
  await expect(values).toHaveValue('300, 500')
  await values.fill('200')
  await values.press('Enter')
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.iso).toEqual([200])
  await page.waitForFunction(
    () => (window.voxelViewer?.stats()?.iso?.key ?? '').includes('[200]'),
    null,
    { timeout: 30_000 },
  )
})

test('pressure_lines_are_drawn_on_a_slice', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'grey', lines: 'pressure' },
    ],
  })
  await settled(page)
  // the menu shows the lines, and the pressure's bricks are resident
  await expect(
    page.locator('voxstrata-voxel-viewer').locator('select[aria-label="lines"]'),
  ).toHaveValue('pressure')
  await page.waitForFunction(() =>
    (window.voxelViewer?.residentImages() ?? []).includes('pressure'),
  )
})

test('flow_lines_and_arrows_are_drawn_from_the_store_s_velocity', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        flow: { lines: true, arrows: true },
      },
    ],
  })
  // 16 x 16 seeds on the plane, lines traced through the velocity's bricks once they arrived
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('input[aria-label="flow lines"]')).toBeChecked()
  await expect(viewer.locator('input[aria-label="arrows"]')).toBeChecked()
  await expect(viewer.locator('.panel-note')).not.toContainText('no velocity')
})

test('a_panel_s_header_wraps_by_its_groups_of_controls', async ({ page }) => {
  // the view (image, view, axis, plane), the colour (colormap, log) and the layers (lines, flow,
  // arrows, cut, vessels): a group wraps whole to the next row where it fits one; one wider than
  // its panel wraps within itself, never between flow and arrows, nor its vessels' two menus
  test.setTimeout(120_000)
  const views = [
    { image: 'ged', view: 'volume' },
    { image: 'ged', view: 'slice', lines: 'pressure_bile', flow: { lines: true, arrows: true } },
    { image: 'cells.ged', view: 'slice' },
    { image: 'mri', view: 'slice', colormap: 'grey' },
  ]
  // a page a count of panels, resized to each width (the layout follows the viewport)
  for (const n of [1, 2, 3, 4]) {
    await page.setViewportSize({ width: 1920, height: 800 })
    await open(page, ['bile.zarr'], {
      stores: [],
      time: 0,
      slice: [200, 200, 100],
      panels: views.slice(0, n).map((v) => ({ store: 0, axis: 2, colormap: 'viridis', ...v })),
    })
    for (const width of [1920, 1280, 1024]) {
      await page.setViewportSize({ width, height: 800 })
      // the layout of the new width, two frames on
      await page.evaluate(
        () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
      )
      const problems = await page.evaluate(() => {
        const found: string[] = []
        const root = document.querySelector('voxstrata-voxel-viewer')?.shadowRoot ?? document
        const rows = (els: Element[]): number =>
          new Set(
            els
              .map((e) => e.getBoundingClientRect())
              .filter((r) => r.width > 0)
              .map((r) => Math.round(r.top + r.height / 2)),
          ).size
        root.querySelectorAll('.panel > header').forEach((header, k) => {
          const box = header.getBoundingClientRect()
          header.querySelectorAll('[role="group"]').forEach((group) => {
            // the width the groups wrap in
            const inner = group.parentElement?.clientWidth ?? 0
            const name = group.getAttribute('aria-label') ?? '?'
            const items = [...group.children].filter((c) => c.getBoundingClientRect().width > 0)
            const gap = parseFloat(getComputedStyle(group).columnGap) || 0
            const natural =
              items.reduce((w, c) => w + c.getBoundingClientRect().width, 0) +
              gap * Math.max(0, items.length - 1)
            if (natural <= inner && rows(items) > 1) {
              found.push(
                `panel ${String(k)}: ${name} (${String(Math.round(natural))} px of ${String(Math.round(inner))}) split over ${String(rows(items))} rows`,
              )
            }
          })
          for (const pair of header.querySelectorAll('.together')) {
            if (rows([...pair.children]) > 1)
              found.push(`panel ${String(k)}: ${pair.textContent.trim()} split`)
          }
          for (const control of header.querySelectorAll('select, input, button, label')) {
            const r = control.getBoundingClientRect()
            if (r.width > 0 && (r.right > box.right + 0.5 || r.left < box.left - 0.5)) {
              found.push(
                `panel ${String(k)}: ${control.getAttribute('aria-label') ?? control.textContent.trim()} outside its header`,
              )
            }
          }
          const groups = header.querySelectorAll('[role="group"]').length
          if (groups < 3) found.push(`panel ${String(k)}: ${String(groups)} groups`)
        })
        // the panels of a row (their tops alike) have their canvases' tops alike: their
        // headers of one height, their pictures lined up
        const panels = [...root.querySelectorAll('.panel')].map((panel) => ({
          top: Math.round(panel.getBoundingClientRect().top),
          canvas: panel.querySelector('canvas')?.getBoundingClientRect().top ?? NaN,
        }))
        for (const a of panels)
          for (const b of panels)
            if (a.top === b.top && Math.abs(a.canvas - b.canvas) > 0.5)
              found.push(`canvases of a row at ${String(a.canvas)} and ${String(b.canvas)}`)
        return found
      })
      expect(problems, `${String(width)} px, ${String(n)} panels`).toEqual([])
    }
  }
})

test('a_field_whose_least_voxel_is_far_below_its_bulk_opens_on_a_linear_range', async ({
  page,
}) => {
  // the stored ranges' lows are each time's least voxel: the sample of the values decides, its
  // bulk within a decade: linear, not log from the least voxel up (every panel solid yellow)
  await open(page, ['remote.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
      { store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis' },
    ],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('.legend').first()).toHaveText('0 to 0.495 mM')
  // the iso values where the values are: the quartiles of the sample, not evenly from 1e-40
  const iso = await viewer.locator('input[aria-label="iso values"]').inputValue()
  const levels = iso.split(',').map(Number)
  expect(levels).toHaveLength(3)
  for (const v of levels) {
    expect(v).toBeGreaterThan(0.1)
    expect(v).toBeLessThan(0.5)
  }
})

test('the_flow_and_the_lines_keep_their_bricks_when_the_panels_fill_the_budget', async ({
  page,
}) => {
  // an atlas of 16 bricks, fewer than the panels' images and the flow's velocity want together
  // (as at 100 um with 256 MiB): the flow's bricks and the lines' before the images' finest, so
  // the flow is drawn (at the finest level whole) and the lines too; the panel says what is left
  // out of them
  await open(
    page,
    ['flow.zarr'],
    {
      stores: [],
      time: 0,
      slice: [400, 350, 150],
      panels: [
        {
          store: 0,
          image: 'ged',
          view: 'slice',
          axis: 2,
          colormap: 'grey',
          lines: 'pressure',
          flow: { lines: true, arrows: true },
        },
        { store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' },
        { store: 0, image: 'mri', view: 'slice', axis: 1, colormap: 'grey' },
        { store: 0, image: 'early', view: 'slice', axis: 0, colormap: 'grey' },
      ],
    },
    16,
  )
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  await expect(page.locator('voxstrata-voxel-viewer').locator('.panel-note').first()).toContainText(
    'budget',
  )
})

/** Opens `store` of `sampled` at time 0 in a slice of ged; the scales the panel drew in. */
async function scalesDrawn(page: Page, store: string): Promise<boolean[]> {
  const params = new URLSearchParams({
    store: `${sampled.url}${store}`,
    budget: '64',
    v: JSON.stringify({
      stores: [],
      time: 0,
      slice: [400, 350, 150],
      panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
    }),
  })
  await page.goto(`/voxel.html?${params.toString()}`)
  return page.evaluate(async () => {
    const seen: boolean[] = []
    const start = performance.now()
    for (;;) {
      await new Promise((done) => requestAnimationFrame(done))
      const log = window.voxelViewer?.drawnLog(0)
      if (log !== undefined && seen.at(-1) !== log) seen.push(log)
      const s = window.voxelViewer?.stats()
      const done = s?.loading === 0 && s.frames > 0 && log !== undefined
      if ((done && performance.now() - start > 4000) || performance.now() - start > 20_000) break
    }
    return seen
  })
}

test('a_range_that_turns_log_with_its_sample_is_log_from_the_first_picture', async ({ page }) => {
  // the sample's brick (the coarsest) arrives after the panel's finer ones: the panel waits for
  // it (at most 0.7 s), so its first picture is in the log range it keeps, not linear and log
  // after it
  expect(await scalesDrawn(page, 'decades.zarr')).toEqual([true])
  await expect(page.locator('voxstrata-voxel-viewer').locator('.legend').first()).toContainText(
    '(log)',
  )
})

test('log_ticked_on_a_range_from_0_starts_at_the_bulk_s_low', async ({ page }) => {
  // the linear default of remote.zarr from 0: log from 0 would draw every voxel at the top, the
  // panel solid; its low is the sample's 1st percentile instead
  await open(page, ['remote.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' }],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('.legend').first()).toHaveText('0 to 0.495 mM')
  await viewer.locator('label.log input').first().check()
  await expect(viewer.locator('.legend').first()).toContainText('(log)')
  const range = await page.evaluate(() => window.voxelViewer?.rangeOf(0))
  expect(range?.[0]).toBeGreaterThan(0.09)
  expect(range?.[0]).toBeLessThan(0.2)
})

test('one_panel_s_flow_leaves_another_panel_s_image_its_bricks', async ({ page }) => {
  // the flow's bricks first among its own panel's, not before another panel's image: the mri
  // volume of the first panel keeps every brick it wants, the flow of the second is drawn (at a
  // coarser level whole) and says it is held in part
  await open(
    page,
    ['flow.zarr'],
    {
      stores: [],
      time: 0,
      slice: [400, 350, 150],
      panels: [
        { store: 0, image: 'mri', view: 'volume', axis: 2, colormap: 'grey' },
        {
          store: 0,
          image: 'ged',
          view: 'slice',
          axis: 2,
          colormap: 'grey',
          flow: { lines: true, arrows: false },
        },
      ],
    },
    16,
  )
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  await settled(page)
  expect(await page.evaluate(() => window.voxelViewer?.cutOf(0))).toBe(0)
  await expect(page.locator('voxstrata-voxel-viewer').locator('.panel-note').nth(1)).toContainText(
    'the flow',
  )
})

test('the_lines_of_a_panel_s_own_image_are_not_said_to_be_held_in_part', async ({ page }) => {
  // a slice of pressure with the pressure's lines, in an atlas of 2 bricks: its own bricks left
  // out are its image's, said by its level; the lines are not said to be held in part
  await open(
    page,
    ['flow.zarr'],
    {
      stores: [],
      time: 0,
      slice: [400, 350, 150],
      panels: [
        {
          store: 0,
          image: 'pressure',
          view: 'slice',
          axis: 2,
          colormap: 'grey',
          lines: 'pressure',
        },
      ],
    },
    2,
  )
  await settled(page)
  expect(await page.evaluate(() => window.voxelViewer?.cutOf(0))).toBeGreaterThan(0)
  await expect(
    page.locator('voxstrata-voxel-viewer').locator('.panel-note').first(),
  ).not.toContainText('the lines')
})

test('a_store_without_velocities_turns_flow_off_with_a_note', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        flow: { lines: true, arrows: true },
      },
    ],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await expect(viewer.locator('input[aria-label="flow lines"]')).toBeDisabled()
  await expect(viewer.locator('input[aria-label="flow lines"]')).not.toBeChecked()
  await expect(viewer.locator('.panel-note')).toContainText('no velocity in this store')
  expect(await page.evaluate(() => window.voxelViewer?.stats()?.flow)).toBeUndefined()
})

test('the_cutaway_cuts_the_volume_before_the_slice_plane', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' }],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.locator('input[aria-label="cut"]').check()
  expect((await page.evaluate(() => window.voxelViewer?.state()))?.panels[0]?.cut).toBe(true)
  expect(await page.evaluate(() => window.voxelViewer?.clipOf(0))).toEqual({
    min: [0, 0, 150],
    max: [800, 700, 300],
  })
})

test('pressure_lines_and_flow_on_one_slice_draw_both', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      {
        store: 0,
        image: 'ged',
        view: 'slice',
        axis: 2,
        colormap: 'grey',
        lines: 'pressure',
        flow: { lines: true },
      },
    ],
  })
  await page.waitForFunction(() => (window.voxelViewer?.stats()?.flow?.vertices ?? 0) > 0, null, {
    timeout: 30_000,
  })
  await page.waitForFunction(() =>
    (window.voxelViewer?.residentImages() ?? []).includes('pressure'),
  )
})

test('an_iso_view_left_frees_its_buffers', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'iso', axis: 2, colormap: 'viridis', iso: [300] }],
  })
  await page.waitForFunction(() => window.voxelViewer?.stats()?.iso?.level === 0, null, {
    timeout: 30_000,
  })
  expect(await page.evaluate(() => window.voxelViewer?.stats()?.panelBytes)).toBeGreaterThan(0)
  // a slice: no iso-surfaces, and no multisampled targets (a volume view keeps them for its tubes)
  await page.evaluate(() => window.voxelViewer?.setPanel(0, { view: 'slice' }))
  await page.waitForFunction(() => window.voxelViewer?.stats()?.panelBytes === 0, null, {
    timeout: 10_000,
  })
})

test('an_iso_view_of_a_time_not_written_shows_no_old_surfaces', async ({ page }) => {
  await open(page, ['flow.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'early', view: 'iso', axis: 2, colormap: 'viridis', iso: [300] }],
  })
  await page.waitForFunction(() => window.voxelViewer?.isoShown(0) === true, null, {
    timeout: 30_000,
  })
  await page.evaluate(() => window.voxelViewer?.setTime(1))
  await page.waitForFunction(() => window.voxelViewer?.isoShown(0) === false, null, {
    timeout: 10_000,
  })
  await expect(page.locator('voxstrata-voxel-viewer').locator('.panel-note')).toContainText(
    'not written at this time',
  )
  // and it stays so
  await page.waitForTimeout(500)
  expect(await page.evaluate(() => window.voxelViewer?.isoShown(0))).toBe(false)
})

test('a_volume_panel_moves_its_cut_plane_along_its_axis', async ({ page }) => {
  await open(page, ['a.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [{ store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis', cut: true }],
  })
  await settled(page)
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.locator('select[aria-label="axis"]').selectOption('0')
  const plane = viewer.locator('input[aria-label="plane position"]')
  await plane.fill('600')
  await plane.dispatchEvent('input')
  const state = await page.evaluate(() => window.voxelViewer?.state())
  expect(state?.panels[0]?.axis).toBe(0)
  expect(state?.slice[0]).toBe(600)
  expect(await page.evaluate(() => window.voxelViewer?.clipOf(0))).toEqual({
    min: [600, 0, 0],
    max: [800, 700, 300],
  })
})

test('the_about_panel_shows_the_run_s_record', async ({ page }) => {
  await open(page, ['recorded.zarr'])
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about).toBeVisible()
  const sections = about.locator('section h3')
  await expect(sections).toHaveText([
    'Simulation',
    'Voxels',
    'Composition',
    'Run',
    'Runtimes',
    'Engine',
    'Infrastructure',
    'Settings',
  ])
  const fact = (section: string, label: string) =>
    about.locator(`[data-section="${section}"] dt:text-is("${label}") + dd`)
  // the numbers with their units
  await expect(fact('Voxels', 'Voxels')).toHaveText('168\u202f000 (80 \u00d7 70 \u00d7 30)')
  await expect(fact('Voxels', 'Voxel edge')).toHaveText('10\u00a0µm')
  await expect(fact('Composition', 'Tissue volume')).toHaveText('188\u00a0mL')
  await expect(fact('Composition', 'Blood volume')).toHaveText(
    '28.2\u00a0mL (15.0\u00a0% of the tissue)',
  )
  await expect(about.locator('[data-tree="B"] td').last()).toHaveText('12.9\u00a0µL')
  await expect(fact('Run', 'Wall time')).toHaveText('34.7\u00a0s')
  await expect(fact('Run', 'Precision')).toHaveText('double (asked for single)')
  await expect(about.locator('[data-phase="transport"] td').last()).toHaveText('27.9\u00a0s')
  await expect(fact('Runtimes', 'Host memory')).toHaveText('157\u00a0MiB at its peak')
  await expect(fact('Engine', 'Commit')).toHaveText('ede008a9dea0')
  await expect(fact('Infrastructure', 'CPU')).toHaveText(
    '12th Gen Intel(R) Core(TM) i7-12700, 20 logical CPUs',
  )
  await expect(fact('Infrastructure', 'Memory')).toHaveText('62.5\u00a0GiB')
  // the vessel set is not stored; the study is, and its link downloads its bytes
  await expect(about.locator('[data-input="Vessel set"]')).toContainText('not stored')
  const study = about.locator('[data-input="Study"]')
  await expect(study).toContainText('voxel.study.json')
  await expect(study).toContainText('1.89\u00a0KiB')
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    study.getByRole('link', { name: 'Download' }).click(),
  ])
  expect(download.suggestedFilename()).toBe('voxel.study.json')
  expect(await readFile(await download.path(), 'utf8')).toBe(
    STORED_INPUTS['inputs/voxel.study.json'],
  )
  // the settings: the study as the run loaded it
  const [resolved] = await Promise.all([
    page.waitForEvent('download'),
    about.getByRole('link', { name: 'Download study.resolved.json' }).click(),
  ])
  expect(resolved.suggestedFilename()).toBe('study.resolved.json')
  expect(await readFile(await resolved.path(), 'utf8')).toBe(
    STORED_INPUTS['inputs/study.resolved.json'],
  )
  // an input whose copy is missing says so beside its own link, nowhere else
  const model = about.locator('[data-input="Cell model"]')
  await model.getByRole('link', { name: 'Download' }).click()
  await expect(model.getByRole('alert')).toHaveText('inputs/gdeobdtpa_liver_bile.xml is missing')
  await expect(about.getByRole('alert')).toHaveCount(1)
  // the browser reports the 404 of the missing copy
  errors = errors.filter((e) => !e.includes('404'))
  await page.keyboard.press('Escape')
  await expect(about).toBeHidden()
})

test('the_mri_info_names_its_inputs_and_r1_with_sources', async ({ page }) => {
  await open(page, ['recorded.zarr'], {
    stores: [],
    time: 0,
    slice: [400, 350, 150],
    panels: [
      { store: 0, image: 'mri', view: 'slice', axis: 2, colormap: 'grey' },
      { store: 0, image: 'ged', view: 'slice', axis: 2, colormap: 'viridis' },
    ],
  })
  const viewer = page.locator('voxstrata-voxel-viewer')
  // the legend's units are the description's (the arrays have none): ged's mM, none for the MRI
  // signal (its range alone)
  await expect(viewer.locator('.legend').nth(1)).toHaveText(/ mM$/)
  await expect(viewer.locator('.legend').nth(0)).toHaveText(/^[\d.e-]+ to [\d.e-]+$/)
  await viewer.getByRole('button', { name: 'about mri' }).click()
  const info = viewer.getByRole('dialog', { name: 'about mri' })
  await expect(info).toBeVisible()
  await expect(info.locator('.long-name')).toHaveText(MRI_INFO.long_name)
  await expect(info.locator('.description')).toHaveText(MRI_INFO.description)
  await expect(info.locator('.level')).toHaveText('Made at level 1 of the pyramid.')
  await expect(info.locator('[data-input]')).toHaveText([
    'ged in blood: agent concentration',
    'cells.ged in cells: agent concentration',
    'ged_bile in bile: agent concentration',
  ])
  // every image's name alike, in the text's font: none in code font (`cells.ged` and `ged_bile`
  // read as code beside a `ged` that did not)
  await expect(info.locator('code')).toHaveCount(0)
  const fonts = await info.evaluate((dialog) => {
    const font = (e: Element): string => getComputedStyle(e).fontFamily
    return {
      text: font(dialog.querySelector('.description') ?? dialog),
      names: [...dialog.querySelectorAll('.image-name, [data-input] .name')].map(font),
    }
  })
  expect(fonts.names).toHaveLength(4)
  expect(new Set(fonts.names)).toEqual(new Set([fonts.text]))
  const r1 = info.locator('[data-parameter="r1 of ged in blood"]')
  await expect(r1.locator('td')).toHaveText(['6.4', '1/(mM s)', '[4]'])
  // the sources, each once: Ziemian 2021 the fourth, its DOI a link
  const sources = info.locator('[data-source]')
  await expect(sources).toHaveCount(5)
  await expect(sources.nth(3)).toContainText('Ziemian S, Green C, Sourbron S')
  await expect(sources.nth(3).getByRole('link')).toHaveAttribute(
    'href',
    'https://doi.org/10.1002/nbm.4401',
  )
  await expect(info.locator('[data-parameter="r2* of ged in blood"] td').last()).toHaveText('model')
  await page.keyboard.press('Escape')
  await expect(info).toBeHidden()
})

test('an_old_store_says_not_recorded', async ({ page }) => {
  await open(page, ['a.zarr'])
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about).toContainText('Not recorded')
  await expect(about.locator('section')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await viewer.getByRole('button', { name: 'about ged' }).click()
  await expect(viewer.getByRole('dialog', { name: 'about ged' })).toContainText('Not recorded')
  // the legend keeps the units of the store's arrays
  await expect(viewer.locator('.legend')).toContainText('mM')
})

test('a_damaged_section_of_the_record_says_not_recorded_and_the_others_show', async ({ page }) => {
  await open(page, ['damaged.zarr'])
  const viewer = page.locator('voxstrata-voxel-viewer')
  await viewer.getByRole('button', { name: 'About this run' }).click()
  const about = viewer.getByRole('dialog', { name: 'About this run' })
  await expect(about.locator('[data-section="Composition"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Engine"]')).toContainText('Not recorded.')
  await expect(about.locator('[data-section="Voxels"] dd').first()).toHaveText(
    '168\u202f000 (80 \u00d7 70 \u00d7 30)',
  )
  await expect(about.locator('[data-section="Run"] dt')).not.toHaveCount(0)
  await expect(about.locator('.section-missing')).toHaveCount(2)
})

test('the_info_opens_and_closes_from_the_keyboard', async ({ page }) => {
  await open(page, ['recorded.zarr'])
  const viewer = page.locator('voxstrata-voxel-viewer')
  const button = viewer.getByRole('button', { name: 'about ged' })
  const info = viewer.getByRole('dialog', { name: 'about ged' })
  for (const key of ['Enter', ' ']) {
    await button.focus()
    await page.keyboard.press(key)
    await expect(info).toBeVisible()
    await expect(button).toHaveAttribute('aria-expanded', 'true')
    // the popover takes the focus, so that it scrolls by the keyboard
    await expect(info).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(info).toBeHidden()
    await expect(button).toBeFocused()
    await expect(button).toHaveAttribute('aria-expanded', 'false')
  }
})
