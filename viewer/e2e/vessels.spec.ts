// The vessel trees in the 3D renderer (Chromium with WebGPU on SwiftShader): the tubes of the
// fixture's four trees (`fixtureVessels`, about the box of `fixtureBox3d`) drawn where their
// segments are in the colours of their trees, the trees shown filtered, cut by the clip plane
// (their caps on the cut face) and by the mesh's box, under the tissue at any of its opacities,
// see-through over it, in the iso and the volume mode, picked; read from screenshots of the
// canvas (what a user sees). The shell's controls, address and probe are in vessels-shell.spec.ts.
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { BOX3D_SIDE, box3dMesh, fixtureBox3d, fixtureVessels } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { HEADLIGHT, TAG_COLOURS } from '../src/gpu/style'
import { VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import type { Orbit, Vec3 } from '../src/gpu3d/orbit'
import type { Clip } from '../src/gpu3d/renderer3d'
import type { SlicePlane } from '../src/slice/plane'
import type { PlainVessels } from './harness/vessels'

const BACKGROUND = [240, 128, 0] as const
const BOX_N = 8
const L = BOX3D_SIDE
const H = L / 2
const MESH = box3dMesh(BOX_N)
const V = MESH.vertices.length / 3
const TREES = fixtureVessels()

/** The colours of the trees: those of the walls. */
const A = TAG_COLOURS.A_terminal ?? [0, 0, 0]
const P = TAG_COLOURS.P_terminal ?? [0, 0, 0]
const VEN = TAG_COLOURS.V_terminal ?? [0, 0, 0]
const B = TAG_COLOURS.bile_wall ?? [0, 0, 0]

const CENTRE: Vec3 = [H, H, H]
/** Looking straight down -z (x to the right, y up on the screen). */
const DOWN: Orbit = { target: CENTRE, yaw: -Math.PI / 2, pitch: Math.PI / 2, distance: 1700 }
/** Looking along -x, from the side x > L (y to the right... as the orbit turns it). */
const FROM_X: Orbit = { target: CENTRE, yaw: 0, pitch: 0, distance: 1700 }

const ON: Clip = { on: true, flip: false }
const OFF: Clip = { on: false, flip: false }
const MID_Z: SlicePlane = { axis: 2, position: H }

/** The tissue in one grey: the middle of the grey colormap. */
const GREY = sampleColormap(colormaps.grey, 0.5)

/** P's first segment runs up y and z: the cosine and sine of its slope. */
const P_COS = 300 / Math.hypot(300, 120)
const P_SIN = 120 / Math.hypot(300, 120)
/** P's radius in the middle of its first segment, from 25 at its start to 15 at its end. */
const P_R = 20

/**
 * A point on top of a segment of each tree as seen from above (`DOWN`), with nothing over it, and
 * its colour there (its tree's, lit by the light at the camera: full where the tube faces it);
 * a point beside it, 8 um past its radius across its axis, where nothing is; its radius there.
 */
const TOPS = [
  { tree: 'A', top: [H, 450, H + 20], beside: [H + 28, 450, H], r: 20, colour: A },
  {
    tree: 'P',
    top: [H, 150 - P_R * P_SIN, 0.1 * L + P_R * P_COS],
    beside: [H + P_R + 8, 150, 0.1 * L],
    r: P_R,
    colour: P.map((c) => c * (HEADLIGHT.ambient + HEADLIGHT.diffuse * P_COS)),
  },
  {
    tree: 'V',
    top: [150, H, 0.8 * L + 36.25],
    beside: [150, H + 36.25 + 8, 0.8 * L],
    r: 40 - (5 * 450) / 600,
    colour: VEN,
  },
  { tree: 'B', top: [480, 420, H + 6], beside: [480 + 14, 420, H], r: 6, colour: B },
] as { tree: string; top: Vec3; beside: Vec3; r: number; colour: readonly number[] }[]

let dir: string
let server: Served
let url: string
let flowUrl: string

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-vessels-'))
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: [0], written: 1, vessels: TREES })
  // with a perfusion: the pressure 100 + y Pa (its lines along x, 50 Pa apart), the flow along x
  await fixtureBox3d(join(dir, 'flow'), {
    n: BOX_N,
    times: [0],
    written: 1,
    vessels: TREES,
    flow: true,
    pressure: (_x, y) => 100 + y,
    velocity: () => [1, 0, 0],
  })
  server = await serve(dir)
  url = `${server.url}box/result.zarr`
  flowUrl = `${server.url}flow/result.zarr`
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

test.use({ viewport: { width: 800, height: 700 } })

/**
 * The store opened, the tissue in grey at `opacity`, seen from above, the clip off; `boxes`:
 * every tube drawn in its box (no quads).
 */
async function open(page: Page, opacity = 0, boxes = false, store = url): Promise<void> {
  await page.goto(`/e2e/harness/vessels.html${boxes ? '?boxes=1' : ''}`)
  await page.waitForFunction(() => 'vessels' in window)
  await page.evaluate((u) => window.vessels.open(u), store)
  await page.evaluate(
    ([v]) => window.vessels.values('nodal', new Array<number>(v).fill(0.5), 'grey', [0, 1]),
    [V] as const,
  )
  await clip(page, MID_Z, OFF)
  await look(page, DOWN)
  await tissue(page, opacity)
}

const look = (page: Page, orbit: Orbit) => page.evaluate((o) => window.vessels.look(o), orbit)
const clip = (page: Page, plane: SlicePlane, state: Clip) =>
  page.evaluate(([p, c]) => window.vessels.clip(p, c), [plane, state] as const)
const tissue = (page: Page, opacity: number) =>
  page.evaluate((a) => window.vessels.opacity(a), opacity)
const shown = (page: Page, trees: string[], opacity = 1) =>
  page.evaluate(([t, a]) => window.vessels.vessels(t, a), [trees, opacity] as const)
/** The frames at rest which ray marched their cloud so far (renderer3d.ts `renderer3dStats`). */
const marched = (page: Page) =>
  page.evaluate(async () => {
    const path = '/src/gpu3d/renderer3d.ts'
    const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
    return module.renderer3dStats().marched
  })
const toPx = (page: Page, points: Vec3[]) => page.evaluate((p) => window.vessels.toPx(p), points)
const pick = (page: Page, px: [number, number]) => page.evaluate((p) => window.vessels.pick(p), px)

async function shot(page: Page): Promise<PNG> {
  return PNG.sync.read(await page.locator('#view3d').screenshot({ animations: 'disabled' }))
}

/** The colour of the pixel at CSS px `at` (device px: the page's scale is 1). */
function rgb(png: PNG, at: readonly [number, number]): [number, number, number] {
  const k = 4 * (Math.floor(at[1]) * png.width + Math.floor(at[0]))
  return [png.data[k] ?? -1, png.data[k + 1] ?? -1, png.data[k + 2] ?? -1]
}

/** `a` over `b` at opacity `alpha`, premultiplied: as the passes blend. */
const over = (a: readonly number[], b: readonly number[], alpha: number) =>
  [0, 1, 2].map((c) => alpha * (a[c] ?? 0) + (1 - alpha) * (b[c] ?? 0))

/** Within `tolerance` of `expected` on every channel. */
function near(actual: readonly number[], expected: readonly number[], tolerance = 3): boolean {
  return [0, 1, 2].every((c) => Math.abs((actual[c] ?? 0) - (expected[c] ?? 0)) <= tolerance)
}

/** `actual` within `tolerance` of `expected` on every channel; `label` says where. */
function expectNear(
  actual: readonly number[],
  expected: readonly number[],
  tolerance = 3,
  label = '',
): void {
  expect(
    near(actual, expected, tolerance),
    `${label} ${String(actual)} near ${String(expected)}`,
  ).toBe(true)
}

/**
 * The pixels of `a` which show something but the page and whose 8 neighbours do too (inside
 * what is drawn, not on its outline), which `b` shows as the page.
 */
function interiorLost(a: PNG, b: PNG): number {
  const page = (png: PNG, x: number, y: number) => {
    const k = 4 * (y * png.width + x)
    return [0, 1, 2].every((c) => png.data[k + c] === BACKGROUND[c])
  }
  let lost = 0
  for (let y = 1; y + 1 < a.height; y++) {
    for (let x = 1; x + 1 < a.width; x++) {
      if (!page(b, x, y)) continue
      let inside = true
      for (let dy = -1; dy <= 1 && inside; dy++) {
        for (let dx = -1; dx <= 1; dx++) inside &&= !page(a, x + dx, y + dy)
      }
      if (inside) lost++
    }
  }
  return lost
}

/** Keeps a screenshot of the canvas on the neutral background, for the review by eye. */
async function save(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  await page.evaluate(() => {
    window.vessels.background('neutral')
  })
  await writeFile(testInfo.outputPath(name), PNG.sync.write(await shot(page)))
  await page.evaluate(() => {
    window.vessels.background('sentinel')
  })
}

/** The pixels of the tops of `TOPS`, and of the points beside them. */
async function tops(page: Page) {
  const centres = await toPx(
    page,
    TOPS.map(({ top }) => top),
  )
  const beside = await toPx(
    page,
    TOPS.map(({ beside }) => beside),
  )
  return { centres, beside }
}

test.describe('the tubes of the vessel trees', () => {
  test('each tree is drawn where its segments are, in the colour of its walls', async ({
    page,
  }, testInfo) => {
    await open(page)
    const { centres, beside } = await tops(page)
    const png = await shot(page)
    TOPS.forEach(({ tree, colour }, k) => {
      const at = centres[k] ?? [0, 0]
      // the top of the tube faces the light at the camera: its colour, unshaded
      expectNear(rgb(png, at), colour, 5, `${tree} at ${String(at)}`)
      expect(rgb(png, beside[k] ?? [0, 0]), `beside ${tree}`).toEqual([...BACKGROUND])
    })
    // a tube is round: its sides darker than its top by the headlight's law
    const side = (await toPx(page, [[H + 0.9 * 20, 450, H + 0.1 * 20]]))[0] ?? [0, 0]
    const lit = rgb(png, side)
    expect(lit[0]).toBeLessThan(A[0] - 20)
    expect(lit[0]).toBeGreaterThan(A[0] * HEADLIGHT.ambient - 3)
    await save(page, testInfo, 'vessels-from-above.png')
  })

  test('the outline of a tube is smooth: its pixels blend the tube and what is behind it', async ({
    page,
  }) => {
    await open(page)
    // across A's two sides (x = H -+ 20 at y = 450), from above: the pixels of the row
    const [left = [0, 0], right = [0, 0]] = await toPx(page, [
      [H - 30, 450, H],
      [H + 30, 450, H],
    ])
    const png = await shot(page)
    const y = Math.round(left[1])
    /** Whether a colour is the page's or a shade of A's (A times a light from 0 to 1). */
    const pure = (c: readonly number[]) => {
      if (near(c, BACKGROUND, 6)) return true
      const light = (c[0] ?? 0) / (A[0] || 1)
      return near(
        c,
        A.map((a) => a * light),
        6,
      )
    }
    let mixed = 0
    for (let x = Math.floor(left[0]); x <= Math.ceil(right[0]); x++) {
      if (!pure(rgb(png, [x, y]))) mixed++
    }
    // a pixel or two on each side where the outline crosses it, covered in part
    expect(mixed).toBeGreaterThanOrEqual(2)
    expect(mixed).toBeLessThanOrEqual(6)
  })

  test('a tree not shown is not drawn, the others as before', async ({ page }) => {
    await open(page)
    const { centres } = await tops(page)
    const before = await shot(page)
    await shown(page, ['P', 'V', 'B'])
    const after = await shot(page)
    expect(rgb(after, centres[0] ?? [0, 0])).toEqual([...BACKGROUND])
    for (const k of [1, 2, 3]) {
      expect(rgb(after, centres[k] ?? [0, 0])).toEqual(rgb(before, centres[k] ?? [0, 0]))
    }
    await shown(page, [])
    const none = await shot(page)
    for (const at of centres) expect(rgb(none, at)).toEqual([...BACKGROUND])
    await shown(page, ['A', 'P', 'V', 'B'])
    expect((await shot(page)).data.equals(before.data)).toBe(true)
  })

  test('the box cuts the trees which reach beyond it', async ({ page }) => {
    await open(page)
    // V's first segment starts at x = -300, its second ends at x = 1200: drawn within the box
    const [inside, outsideLow, outsideHigh] = await toPx(page, [
      [40, H, 0.8 * L + 39],
      [-40, H, 0.8 * L + 39],
      [700, 250, 0.8 * L + 35],
    ])
    const png = await shot(page)
    expectNear(rgb(png, inside ?? [0, 0]), VEN, 40)
    expect(rgb(png, outsideLow ?? [0, 0])).toEqual([...BACKGROUND])
    expect(rgb(png, outsideHigh ?? [0, 0])).toEqual([...BACKGROUND])
  })

  test('a cap on a face of the box wins over the face of the tissue at a grazing view', async ({
    page,
  }) => {
    // V crosses the face x = 0 (radius about 39 there): its cap on that face, seen at 10 degrees
    // from it, the tissue's face in the same plane opaque around and under it
    await open(page, 0)
    const graze = (10 * Math.PI) / 180
    await look(page, {
      target: [0, H, 0.8 * L],
      yaw: Math.PI / 2 + graze,
      pitch: 0,
      distance: 1700,
    })
    const points: Vec3[] = []
    for (let dy = -25; dy <= 25; dy += 5) {
      for (let dz = -25; dz <= 25; dz += 5) {
        if (Math.hypot(dy, dz) <= 25) points.push([0, H + dy, 0.8 * L + dz])
      }
    }
    const at = await toPx(page, points)
    const cap = await shot(page)
    // the cap alone: V's colour, not the page's
    for (const p of at) expect(near(rgb(cap, p), BACKGROUND, 10)).toBe(false)
    await tissue(page, 1)
    const over = await shot(page)
    // the same over the opaque tissue: none of its samples lost to the face
    const lost = at.filter((p) => !near(rgb(over, p), rgb(cap, p), 2))
    expect(lost).toEqual([])
  })

  test('the clip cuts a tube: the side it removes is gone, its cap is on the cut face', async ({
    page,
  }, testInfo) => {
    await open(page)
    // removed: x above 150
    await clip(page, { axis: 0, position: 150 }, ON)
    const [kept, removed] = await toPx(page, [
      [75, H, 0.8 * L + 38],
      [225, H, 0.8 * L + 38],
    ])
    let png = await shot(page)
    expectNear(rgb(png, kept ?? [0, 0]), VEN, 40)
    expect(rgb(png, removed ?? [0, 0])).toEqual([...BACKGROUND])
    // from the removed side, the tissue opaque: V's cap on the cut face, in its colour (the plane
    // faces the light), over the cut face
    await tissue(page, 1)
    await look(page, FROM_X)
    const [cap, face] = await toPx(page, [
      [150, H, 0.8 * L],
      [150, H, 0.8 * L - 80],
    ])
    png = await shot(page)
    expectNear(rgb(png, cap ?? [0, 0]), VEN)
    expectNear(rgb(png, face ?? [0, 0]), GREY)
    await save(page, testInfo, 'vessels-caps-on-the-cut.png')
  })

  test('under the tissue: hidden by it opaque, through it see-through', async ({ page }) => {
    await open(page, 1)
    const at = (await tops(page)).centres[0] ?? [0, 0]
    // A lies inside the box: the top face of the tissue over it
    expectNear(rgb(await shot(page), at), GREY)
    await tissue(page, 0.4)
    expectNear(rgb(await shot(page), at), over(GREY, A, 0.4))
    await tissue(page, 0)
    expectNear(rgb(await shot(page), at), A)
  })

  test('see-through vessels are blended over the tissue, once', async ({ page }, testInfo) => {
    await open(page, 1)
    // the cut at A's axis: its cap on the cut face (A and B lie in the plane z = 300)
    await clip(page, MID_Z, ON)
    const [cap] = await toPx(page, [[H, 450, H]])
    expectNear(rgb(await shot(page), cap ?? [0, 0]), A)
    await shown(page, ['A', 'P', 'V', 'B'], 0.5)
    expectNear(rgb(await shot(page), cap ?? [0, 0]), over(A, GREY, 0.5))
    // the tissue gone: only the nearest layer of the tubes over the page (not their far sides)
    await clip(page, MID_Z, OFF)
    await tissue(page, 0)
    const top = (await tops(page)).centres[2] ?? [0, 0]
    expectNear(rgb(await shot(page), top), over(VEN, BACKGROUND, 0.5))
    await save(page, testInfo, 'vessels-see-through.png')
  })

  test('a pick of a tube reads its tree and radius, and its point', async ({ page }) => {
    await open(page, 1)
    await clip(page, MID_Z, ON)
    const [cap, tissueAt] = await toPx(page, [
      [H, 450, H],
      [100, 500, H],
    ])
    const onCap = await pick(page, cap ?? [0, 0])
    expect(onCap?.vessel).toEqual({ segment: 1, tree: 'A', radius: 20 })
    // on the cut face: z the plane's
    expect(onCap?.point?.[2]).toBeCloseTo(H, 0)
    const onTissue = await pick(page, tissueAt ?? [0, 0])
    expect(onTissue?.vessel).toBeUndefined()
    expect(onTissue?.point?.[2]).toBeCloseTo(H, 0)
    // inside the tissue, seen through it: V's top
    await clip(page, MID_Z, OFF)
    await tissue(page, 0.5)
    const top = (await tops(page)).centres[2] ?? [0, 0]
    const onV = await pick(page, top)
    expect(onV?.vessel).toMatchObject({ segment: 4, tree: 'V', radius: 40 })
    const p = onV?.point ?? [0, 0, 0]
    // on the tube's surface: as far from the axis as its radius there
    expect(Math.hypot(p[1] - H, p[2] - 0.8 * L)).toBeCloseTo(TOPS[2]?.r ?? 0, 0)
    // the tissue opaque: the top face of the box, no vessel
    await tissue(page, 1)
    const onTop = await pick(page, top)
    expect(onTop?.vessel).toBeUndefined()
    expect(onTop?.point?.[2]).toBeCloseTo(L, 0)
  })

  test('in the iso mode under the see-through shell, in the volume mode in the cloud', async ({
    page,
  }, testInfo) => {
    await open(page, 0.5)
    const at = (await tops(page)).centres[0] ?? [0, 0]
    await page.evaluate(() => window.vessels.mode('iso', [0.25]))
    // no iso-surface (the values are 0.5 everywhere): the shell's two layers over A
    let png = await shot(page)
    const iso = rgb(png, at)
    expect(iso[0] - iso[2]).toBeGreaterThan(40)
    await save(page, testInfo, 'vessels-iso.png')
    await page.evaluate(() => window.vessels.mode('volume', []))
    png = await shot(page)
    // the cloud before A, not behind it: its density (volume.wgsl, per the mean chord 4 V / S of
    // the mesh's box: volume-draw.ts `extinctionOf`) of the value 0.5 at the tissue's opacity
    // 0.5, from the top of the box down to A's top, over A
    const density = (VOLUME_EXTINCTION / ((4 * L ** 3) / (6 * L ** 2))) * 0.5 * 0.5 ** 2
    const before = 1 - Math.exp(-density * (L - (H + 20)))
    const whole = 1 - Math.exp(-density * L)
    const cloud = rgb(png, at)
    expectNear(cloud, over(GREY, A, before), 8)
    expect(near(cloud, over(GREY, A, whole), 8)).toBe(false)
    expect((await pick(page, at))?.vessel?.tree).toBe('A')
    await save(page, testInfo, 'vessels-volume.png')
    // A see-through: the cloud beyond it under it, the cloud before it over it
    await shown(page, ['A', 'P', 'V', 'B'], 0.5)
    const beyond = 1 - Math.exp(-density * (H + 20))
    const under = over(A, over(GREY, BACKGROUND, beyond), 0.5)
    expectNear(rgb(await shot(page), at), over(GREY, under, before), 8)
  })

  test('the cloud is marched again for the vessels, not for the edges over it', async ({
    page,
  }) => {
    await open(page, 0.5)
    const at = (await tops(page)).centres[0] ?? [0, 0]
    await page.evaluate(() => window.vessels.mode('volume', []))
    const first = await shot(page)
    let count = await marched(page)
    expect(count).toBeGreaterThan(0)
    // the edges are drawn over the cloud kept
    await page.evaluate(() => window.vessels.edges(true))
    expect((await shot(page)).data.equals(first.data)).toBe(false)
    expect(await marched(page)).toBe(count)
    await page.evaluate(() => window.vessels.edges(false))
    // A hidden: the rays over it no longer end at its top
    await shown(page, ['P', 'V', 'B'])
    expect(await marched(page)).toBeGreaterThan(count)
    count = await marched(page)
    const hidden = await shot(page)
    expect(near(rgb(hidden, at), rgb(first, at), 8)).toBe(false)
    // A see-through: the cloud beyond it as well
    await shown(page, ['A', 'P', 'V', 'B'], 0.5)
    expect(await marched(page)).toBeGreaterThan(count)
    count = await marched(page)
    expect(near(rgb(await shot(page), at), rgb(hidden, at), 8)).toBe(false)
    // opaque again: marched again, the picture of the start
    await shown(page, ['A', 'P', 'V', 'B'])
    expect(await marched(page)).toBeGreaterThan(count)
    expect((await shot(page)).data.equals(first.data)).toBe(true)
  })

  test('the quads cover every tube as its box does, from any side', async ({ browser }) => {
    const orbits: Orbit[] = [
      DOWN,
      FROM_X,
      { target: CENTRE, yaw: 0.7, pitch: 0.5, distance: 1700 },
      { target: CENTRE, yaw: -2.3, pitch: -0.4, distance: 1200 },
      // near the tubes: wide in the view, seen at a slant
      { target: [150, H, 0.8 * L], yaw: 0.3, pitch: 0.2, distance: 260 },
      { target: [H, 450, H], yaw: 1.5, pitch: 1.2, distance: 180 },
      // along A's second segment (up y) from beyond its end, a little aside: its far end seen
      // nearly end-on
      { target: [H, 450, H], yaw: Math.PI / 2 + 0.25, pitch: 0.2, distance: 420 },
      { target: [H + 40, 600, H], yaw: Math.PI / 2 - 0.5, pitch: 0.35, distance: 300 },
    ]
    const shots: PNG[][] = []
    for (const boxes of [false, true]) {
      const page = await browser.newPage({ viewport: { width: 800, height: 700 } })
      await open(page, 0, boxes)
      const taken: PNG[] = []
      for (const orbit of orbits) {
        for (const state of [OFF, ON]) {
          await clip(page, MID_Z, state)
          await look(page, orbit)
          taken.push(await shot(page))
        }
      }
      shots.push(taken)
      await page.close()
    }
    const [quads = [], boxes = []] = shots
    // the tubes are traced alike in both: they differ in the samples of their outlines only (the
    // order of the samples' rays' rounding); a pixel all of whose neighbours show a tube in one
    // shows one in the other
    const lost = quads.map((png, k) => {
      const other = boxes[k]
      if (!other) return -1
      return interiorLost(other, png) + interiorLost(png, other)
    })
    expect(lost).toEqual(quads.map(() => 0))
  })

  test('the caps on the cut face are drawn over its lines', async ({ page }) => {
    await open(page, 1)
    await clip(page, MID_Z, ON)
    // a line of the cut's grid runs along A's axis (x = 300): under A's cap, not over it
    // across the cap, over the line
    const across = await toPx(
      page,
      Array.from({ length: 21 }, (_, k): Vec3 => [H - 10 + k, 450, H]),
    )
    const without = await shot(page)
    await page.evaluate(() => window.vessels.edges(true))
    const lined = await shot(page)
    for (const at of across) {
      expectNear(rgb(lined, at), A, 3, `the cap at ${String(at)}`)
      expect(rgb(lined, at)).toEqual(rgb(without, at))
    }
    // the lines are drawn on the rest of the cut face
    expect(lined.data.equals(without.data)).toBe(false)
  })

  test('a pressure line and a flow arrow on the cut face stay over a cap', async ({ page }) => {
    await open(page, 1, false, flowUrl)
    await clip(page, MID_Z, ON)
    const flow = (lines: boolean, arrows: boolean) =>
      page.evaluate(([l, a]) => window.vessels.flow(l, a), [lines, arrows] as const)
    /** The pixels of A's cap (the strip |x - 300| < 16 of the cut z = 300) about y = `y` um. */
    const strip = (y: number) =>
      toPx(
        page,
        Array.from({ length: 13 * 21 }, (_, k): Vec3 => [
          H - 12 + 2 * (k % 13),
          (y - 10 + k / 13) | 0,
          H,
        ]),
      )
    /**
     * The most green of the pixels `at`: A's cap has little, a white line or a light arrow much.
     */
    const greenest = (png: PNG, at: [number, number][]) =>
      Math.max(...at.map((p) => rgb(png, p)[1]))
    const plain = await shot(page)
    // the level y = 450 (550 Pa) crosses the cap: its line over it
    const line = await strip(450)
    expect(greenest(plain, line)).toBeLessThan(A[1] + 20)
    await flow(true, false)
    expect(greenest(await shot(page), line)).toBeGreaterThan(150)
    // an arrow of the flow along x crosses the cap where its foot is (y = 480 at the zoom of the
    // view: 80 um apart) over it
    await flow(false, true)
    const arrow = await strip(480)
    expect(greenest(plain, arrow)).toBeLessThan(A[1] + 20)
    expect(greenest(await shot(page), arrow)).toBeGreaterThan(150)
  })

  test('the flow arrows in the volume are hidden by an opaque tube in front of them', async ({
    page,
  }) => {
    await open(page, 0.5, false, flowUrl)
    await page.evaluate(() => window.vessels.mode('volume', []))
    // along -y, from y > L: A's end cap on the box's face y = L, a disk of radius 20 about
    // x = z = H, in front of every foot of the flow along x behind it (inside A, or past it)
    await look(page, { target: CENTRE, yaw: Math.PI / 2, pitch: 0, distance: 1700 })
    const [centre = [0, 0], edge = [0, 0]] = await toPx(page, [
      [H, L, H],
      [H + 20, L, H],
    ])
    const radius = Math.hypot(edge[0] - centre[0], edge[1] - centre[1])
    /** The pixels of the disk within `share` of its radius. */
    const disk = (share: number) => {
      const out: [number, number][] = []
      const r = share * radius
      for (let dy = -Math.ceil(r); dy <= r; dy++) {
        for (let dx = -Math.ceil(r); dx <= r; dx++) {
          if (Math.hypot(dx, dy) <= r) out.push([centre[0] + dx, centre[1] + dy])
        }
      }
      return out
    }
    const plain = await shot(page)
    await page.evaluate(() => window.vessels.flow(false, true))
    const arrows = await shot(page)
    // the arrows are drawn: elsewhere they change the picture
    let changed = 0
    for (let k = 0; k < plain.data.length; k += 4) {
      if ([0, 1, 2].some((c) => plain.data[k + c] !== arrows.data[k + c])) changed++
    }
    expect(changed).toBeGreaterThan(500)
    // but none over the cap: A's colour there as without them
    const over = disk(0.8).filter((p) => !near(rgb(arrows, p), rgb(plain, p), 0))
    expect(over).toEqual([])
  })

  test('see-through caps over a see-through cut face are blended once', async ({ page }) => {
    await open(page, 0.5)
    await clip(page, MID_Z, ON)
    await shown(page, ['A', 'P', 'V', 'B'], 0.5)
    const [cap] = await toPx(page, [[H, 450, H]])
    // A's cap over the cut face over the page: A's tube is not under its cap again
    expectNear(rgb(await shot(page), cap ?? [0, 0]), over(A, over(GREY, BACKGROUND, 0.5), 0.5))
  })

  test('two see-through caps which overlap at a joint are blended once', async ({ page }) => {
    await open(page, 0.5)
    // the cut z = H through A's joint (H, H, H): the caps of its two segments (along x below it,
    // along y beyond it) overlap about it; A alone, nothing under them. The second cap where they
    // overlap has the depth of the first, whose redraw it then skips
    await clip(page, MID_Z, ON)
    await shown(page, ['A'], 0.5)
    // an oblique view, as a turn leaves it
    await look(page, { target: CENTRE, yaw: Math.PI / 6, pitch: Math.PI / 3, distance: 1700 })
    const points: Vec3[] = []
    for (let dx = -15; dx <= 15; dx += 3) {
      for (let dy = -15; dy <= 15; dy += 3) {
        if (Math.hypot(dx, dy) <= 17) points.push([H + dx, H + dy, H])
      }
    }
    const png = await shot(page)
    // as a cap alone, away from the joint: the caps and the cut face are flat, lit alike
    const [alone = [0, 0]] = await toPx(page, [[H, 450, H]])
    const once = rgb(png, alone)
    const twice = (await toPx(page, points)).filter((p) => !near(rgb(png, p), once, 2))
    expect(twice).toEqual([])
  })

  test('the whole trees reach beyond the box, the default depth too', async ({ page }) => {
    await open(page)
    const [outsideLow, outsideHigh] = await toPx(page, [
      [-40, H, 0.8 * L + 39],
      [700, 250, 0.8 * L + 35],
    ])
    await page.evaluate(() => window.vessels.whole(true))
    const png = await shot(page)
    expectNear(rgb(png, outsideLow ?? [0, 0]), VEN, 40, 'V before the box')
    expectNear(rgb(png, outsideHigh ?? [0, 0]), VEN, 40, 'V after the box')
    // picked there: on V, beyond the box
    const onV = await pick(page, outsideHigh ?? [0, 0])
    expect(onV?.vessel?.tree).toBe('V')
    expect(onV?.point?.[0]).toBeGreaterThan(L)
    await page.evaluate(() => window.vessels.whole(false))
    expect(rgb(await shot(page), outsideLow ?? [0, 0])).toEqual([...BACKGROUND])
  })

  test('the trees past 32 are not drawn, and said', async ({ page }) => {
    await open(page)
    const trees = Array.from({ length: 34 }, (_, k) => `T${String(k)}`)
    await page.evaluate(
      (t) =>
        window.vessels.trees({
          start: [100, 100, 100, 200, 200, 200],
          end: [500, 100, 100, 500, 200, 200],
          radius: [10, 10],
          tree: [0, 33],
          trees: t,
        }),
      trees,
    )
    expect(await page.evaluate(() => window.vessels.notices())).toBe(
      'The 3D view draws the first 32 vessel trees: T32, T33 are not drawn.',
    )
    await page.evaluate(() => window.vessels.trees(undefined))
    expect(await page.evaluate(() => window.vessels.notices())).toBe('')
  })

  test('ten thousand segments are drawn', async ({ page }) => {
    await open(page)
    const many = grid(10_000)
    await page.evaluate((v) => window.vessels.trees(v), many)
    const png = await shot(page)
    // the grid's first segment, A's, its top seen from above
    const [first] = await toPx(page, [[3, 3, 0.9 * L + 1.5]])
    const c = rgb(png, first ?? [0, 0])
    expect(c[0] - c[2]).toBeGreaterThan(60)
  })
})

/** `n` short vertical segments over the box in a grid, of the trees A, P, V and B in turn. */
export function grid(n: number): PlainVessels {
  const side = Math.ceil(Math.sqrt(n))
  const step = L / side
  const start: number[] = []
  const end: number[] = []
  const radius: number[] = []
  const tree: number[] = []
  for (let k = 0; k < n; k++) {
    const x = (k % side) * step + step / 2
    const y = Math.floor(k / side) * step + step / 2
    start.push(x, y, 0.1 * L)
    end.push(x, y, 0.9 * L)
    radius.push(step / 4)
    tree.push(k % 4)
  }
  return { start, end, radius, tree, trees: ['A', 'P', 'V', 'B'] }
}
