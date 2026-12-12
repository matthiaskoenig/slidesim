// The 3D renderer in Chromium with WebGPU (SwiftShader): the boundary surface of a box of
// tetrahedra, lit by the headlight, cut by an axis-aligned clip plane whose cut face is the 2D
// slice of the same plane, read from screenshots of the canvases (what a user sees). The cut face
// is compared with the 2D renderer's slice at the same um (the pixels of the two views are not
// the same points: the 3D one is a perspective).
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { BOX3D_SIDE, BOX3D_TAGS, box3dMesh, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import type { ValueKind } from '../src/gpu/renderer'
import { HEADLIGHT, tagColour, tagNamesOf } from '../src/gpu/style'
import { vertexAverage } from '../src/gpu3d/average'
import { defaultOrbit, eye, type Orbit, type Vec3 } from '../src/gpu3d/orbit'
import type { Clip, Mode3d } from '../src/gpu3d/renderer3d'
import { gridFor, TARGET_MARGIN, VOLUME_BUDGET, VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import { box3, type Axis, type SlicePlane } from '../src/slice/plane'
import { planeAxes, sliceTets } from '../src/slice/slice'
import { openZarrResult } from '../src/source/zarr'
import { LOBULE3D_RUN_ENV } from './global-setup'
import { REST_FRAME_TIMEOUT } from './rest-frame'

/** The page background of the harness (render3d.html), which no colormap entry has. */
const BACKGROUND = [240, 128, 0] as const

/** The fixture: the cube [0, L]^3 um in 8^3 cubes of 6 tetrahedra. */
const BOX_N = 8
const L = BOX3D_SIDE
const MESH = box3dMesh(BOX_N)
const V = MESH.vertices.length / 3
const N = MESH.cells.length / 4
const BOX = box3(MESH.vertices)

/** The colour range of the fields. */
const RANGE: [number, number] = [0, 1000]

const vertexAt = (v: number): Vec3 => [
  MESH.vertices[3 * v] ?? NaN,
  MESH.vertices[3 * v + 1] ?? NaN,
  MESH.vertices[3 * v + 2] ?? NaN,
]

/** The values of `f` at the vertices. */
const nodal = (f: (p: Vec3) => number): number[] =>
  Array.from({ length: V }, (_, v) => f(vertexAt(v)))

/** The values of `f` at the centroids of the tetrahedra. */
const element = (f: (p: Vec3) => number): number[] =>
  Array.from({ length: N }, (_, c) =>
    f([
      MESH.centroids[3 * c] ?? NaN,
      MESH.centroids[3 * c + 1] ?? NaN,
      MESH.centroids[3 * c + 2] ?? NaN,
    ]),
  )

/** The field of the brief: x. */
const fx = (p: Vec3) => p[0]
/** A field which varies in every direction: a cut drawn turned or mirrored shows. */
const fxyz = (p: Vec3) => (p[0] + 2 * p[1] + 3 * p[2]) / 3.6

/** The vertex of the grid `(i, j, k)`. */
const vertexIndex = (i: number, j: number, k: number) => i + (BOX_N + 1) * (j + (BOX_N + 1) * k)

const CENTRE: Vec3 = [L / 2, L / 2, L / 2]
const DISTANCE = 1700
/** Looking straight down -z (x to the right, y up on the screen). */
const DOWN: Orbit = { target: CENTRE, yaw: -Math.PI / 2, pitch: Math.PI / 2, distance: DISTANCE }
/** Looking straight up +z. */
const UP: Orbit = { ...DOWN, pitch: -Math.PI / 2 }

/** Looking down the axis towards its low end, from the side above the plane. */
function along(axis: Axis): Orbit {
  if (axis === 2) return DOWN
  return { target: CENTRE, yaw: axis === 0 ? 0 : Math.PI / 2, pitch: 0, distance: DISTANCE }
}

const ON: Clip = { on: true, flip: false }
const OFF: Clip = { on: false, flip: false }
const FLIPPED: Clip = { on: true, flip: true }

let dir: string
let server: Served
let url: string
/** The store of the cube with more walls (`INNER` inside it, and 33 more tags). */
let wallsUrl: string
/** The store of the cube with a cavity inside it: a boundary of more than one layer. */
let hollowUrl: string
/** The plane of the wall inside the cube of the store `walls`: x = INNER L / BOX_N. */
const INNER = 4
/** The walls of the store `walls` besides the box's: `inner_wall` and 33 more. */
const WALLS = [
  { name: 'inner_wall', i: INNER },
  ...Array.from({ length: 33 }, (_, k) => ({
    name: `wall_${String(k).padStart(2, '0')}`,
    i: k % (BOX_N + 1),
  })),
]
/** The tags of the store `walls`, whose colours they share. */
const WALLS_TAGS = [...BOX3D_TAGS, ...WALLS.map((wall) => wall.name)]

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-e2e-3d-'))
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: [0], written: 1 })
  // a wall inside the cube at x = 300, and more facet tags than a triangle knows
  await fixtureBox3d(join(dir, 'walls'), {
    n: BOX_N,
    times: [0],
    written: 1,
    walls: WALLS,
  })
  server = await serve(dir)
  url = `${server.url}box/result.zarr`
  wallsUrl = `${server.url}walls/result.zarr`
  // a cavity inside the cube: x and y from 150 to 450 um, z from 150 to 375 um
  await fixtureBox3d(join(dir, 'hollow'), {
    n: BOX_N,
    times: [0],
    written: 1,
    hollow: { from: [2, 2, 2], to: [6, 6, 5] },
  })
  hollowUrl = `${server.url}hollow/result.zarr`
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

test.use({ viewport: { width: 800, height: 1200 } })

async function open(page: Page, store = url, query = ''): Promise<void> {
  await page.goto(`/e2e/harness/render3d.html${query}`)
  await page.waitForFunction(() => 'harness3d' in window)
  const box = await page.evaluate((u) => window.harness3d.open(u), store)
  expect(box).toEqual(BOX)
}

function look(page: Page, orbit: Orbit): Promise<void> {
  return page.evaluate((o) => window.harness3d.look(o), orbit)
}

function values(page: Page, kind: ValueKind, data: number[]): Promise<void> {
  return page.evaluate(([k, d, r]) => window.harness3d.values(k, d, 'viridis', r), [
    kind,
    data,
    RANGE,
  ] as const)
}

/** The range of the log tests: three decades. */
const LOG_RANGE: [number, number] = [1, 1000]

/** The nodal `data` in a log scale of `LOG_RANGE`, drawn. */
function logValues(page: Page, data: number[]): Promise<void> {
  return page.evaluate(([d, r]) => window.harness3d.values('nodal', d, 'viridis', r, true), [
    data,
    LOG_RANGE,
  ] as const)
}

/** The place of `v` in the log scale of `LOG_RANGE`: its decade over three. */
const logPlace = (v: number) => Math.min(Math.max(Math.log10(v) / 3, 0), 1)

/** The clip plane and its state, drawn; the `sliced` events of the renderer so far. */
function clip(page: Page, plane: SlicePlane, state: Clip): Promise<number> {
  return page.evaluate(([p, c]) => window.harness3d.clip(p, c), [plane, state] as const)
}

/** The edges on or off and the tags drawn, then drawn. */
function lines(page: Page, edges: boolean, tags: string[]): Promise<void> {
  return page.evaluate(([e, t]) => window.harness3d.lines(e, t), [edges, tags] as const)
}

/** The point the renderer picks under the CSS px `px`. */
function pick(page: Page, px: [number, number]): Promise<Vec3 | undefined> {
  return page.evaluate((p) => window.harness3d.pick(p), px)
}

/** The canvas as the page shows it, in device pixels. */
async function shot(page: Page, canvas = '#view3d'): Promise<PNG> {
  return PNG.sync.read(await page.locator(canvas).screenshot({ animations: 'disabled' }))
}

/** Keeps a screenshot of a canvas, on the neutral background, for the review by eye. */
async function save(
  page: Page,
  testInfo: TestInfo,
  name: string,
  canvas = '#view3d',
): Promise<void> {
  await page.evaluate(() => {
    window.harness3d.background('neutral')
  })
  await writeFile(testInfo.outputPath(name), PNG.sync.write(await shot(page, canvas)))
  await page.evaluate(() => {
    window.harness3d.background('sentinel')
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

const isBackground = (c: readonly number[]) => diff(c, BACKGROUND) === 0

/** The colour of the field's value `f`, lit by `light` (1: unlit). */
function colour(f: number, light = 1): [number, number, number] {
  const [r, g, b] = sampleColormap(colormaps.viridis, (f - RANGE[0]) / (RANGE[1] - RANGE[0]))
  return [r * light, g * light, b * light]
}

/** The light on a face of outward normal `n` from the camera of `orbit` (a directional light). */
function light(orbit: Orbit, n: Vec3): number {
  const [cy, sy, cp, sp] = [
    Math.cos(orbit.yaw),
    Math.sin(orbit.yaw),
    Math.cos(orbit.pitch),
    Math.sin(orbit.pitch),
  ]
  // towards the eye: minus the direction the camera looks along
  const cos = n[0] * cp * cy + n[1] * cp * sy + n[2] * sp
  return HEADLIGHT.ambient + HEADLIGHT.diffuse * Math.max(cos, 0)
}

/** The centres of the pixels of a grid over the 3D canvas, CSS px. */
function grid(step: number): [number, number][] {
  const out: [number, number][] = []
  for (let y = step / 2; y < 600; y += step) {
    for (let x = step / 2; x < 800; x += step) out.push([Math.floor(x) + 0.5, Math.floor(y) + 0.5])
  }
  return out
}

/** The points of `plane` under the pixels `pxs` of the 3D canvas. */
function onPlane(page: Page, pxs: [number, number][], plane: SlicePlane): Promise<Vec3[]> {
  return page.evaluate(([p, q]) => window.harness3d.onPlane(p, q), [pxs, plane] as const)
}

/** Whether `p` lies on the box's face of `plane`'s axis, `margin` um inside its sides. */
function onFace(p: Vec3, axis: Axis, margin: number): boolean {
  const [u, w] = planeAxes(axis)
  const inside = (x: number) => x >= margin && x <= L - margin
  return inside(p[u] ?? NaN) && inside(p[w] ?? NaN)
}

/** A face of the box: its axis, position and outward normal. */
interface Face {
  plane: SlicePlane
  normal: Vec3
}

const TOP: Face = { plane: { axis: 2, position: L }, normal: [0, 0, 1] }
const BOTTOM: Face = { plane: { axis: 2, position: 0 }, normal: [0, 0, -1] }

/**
 * The pixels of the 3D canvas on a grid which show the faces `faces` (`margin` um inside their
 * sides), with the point of each.
 */
async function facePixels(
  page: Page,
  faces: Face[],
  margin: number,
  step = 5,
): Promise<{ px: [number, number]; p: Vec3; face: Face }[]> {
  const pxs = grid(step)
  const out: { px: [number, number]; p: Vec3; face: Face }[] = []
  for (const face of faces) {
    const points = await onPlane(page, pxs, face.plane)
    points.forEach((p, k) => {
      const px = pxs[k]
      if (px && onFace(p, face.plane.axis, margin)) out.push({ px, p, face })
    })
  }
  return out
}

/** The colour of `png` at the CSS px `(x, y)` between the pixel centres, bilinear. */
function bilinear(png: PNG, x: number, y: number): [number, number, number] {
  const [fx0, fy0] = [x - 0.5, y - 0.5]
  const [i, j] = [Math.floor(fx0), Math.floor(fy0)]
  const [tx, ty] = [fx0 - i, fy0 - j]
  const at = (a: number, b: number) => rgb(png, a, b)
  const [c00, c10, c01, c11] = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)]
  return [0, 1, 2].map(
    (c) =>
      (c00[c] ?? 0) * (1 - tx) * (1 - ty) +
      (c10[c] ?? 0) * tx * (1 - ty) +
      (c01[c] ?? 0) * (1 - tx) * ty +
      (c11[c] ?? 0) * tx * ty,
  ) as [number, number, number]
}

/** Whether the pixels within `r` of `(x, y)` are all background, none, or some. */
function background(png: PNG, x: number, y: number, r: number): 'all' | 'none' | 'some' {
  let count = 0
  let total = 0
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      total++
      if (isBackground(rgb(png, x + dx, y + dy))) count++
    }
  }
  return count === 0 ? 'none' : count === total ? 'all' : 'some'
}

/** The distance of `p` inside the triangle `a b c` (negative outside). */
function inside(
  p: readonly number[],
  a: readonly number[],
  b: readonly number[],
  c: readonly number[],
) {
  const corners = [a, b, c]
  const area =
    ((b[0] ?? 0) - (a[0] ?? 0)) * ((c[1] ?? 0) - (a[1] ?? 0)) -
    ((c[0] ?? 0) - (a[0] ?? 0)) * ((b[1] ?? 0) - (a[1] ?? 0))
  const sign = Math.sign(area)
  return Math.min(
    ...[0, 1, 2].map((k) => {
      const s = corners[k] ?? []
      const e = corners[(k + 1) % 3] ?? []
      const [ex, ey] = [(e[0] ?? 0) - (s[0] ?? 0), (e[1] ?? 0) - (s[1] ?? 0)]
      const cross = ex * ((p[1] ?? 0) - (s[1] ?? 0)) - ey * ((p[0] ?? 0) - (s[0] ?? 0))
      return (sign * cross) / Math.hypot(ex, ey)
    }),
  )
}

/**
 * The cut face of the clip at `plane`, seen along its axis, against the 2D renderer's slice of
 * the same plane with the same values: every pixel of a grid on the cut (4 um inside the box's
 * sides; for cell values 4 um inside a triangle of the cut) has the colour of the slice at its um
 * (bilinear between the 2D pixels), or both are the page (a missing value). The pixels checked
 * and those of the page among them.
 */
async function cutAgainstSlice(
  page: Page,
  testInfo: TestInfo,
  plane: SlicePlane,
  kind: ValueKind,
  data: number[],
): Promise<{ checked: number; missing: number; worst: number }> {
  await look(page, along(plane.axis))
  await values(page, kind, data)
  // the renderer tells when the slice of the plane settled
  expect(await clip(page, plane, ON)).toBeGreaterThan(0)
  await page.evaluate(([p, k, d, r]) => window.harness3d.slice2d(p, k, d, 'viridis', r), [
    plane,
    kind,
    data,
    RANGE,
  ] as const)
  const cut = await shot(page)
  const slice = await shot(page, '#view2d')
  const name = `cut-${'xyz'[plane.axis] ?? ''}-${kind}`
  await save(page, testInfo, `${name}.png`)
  await save(page, testInfo, `${name}-2d.png`, '#view2d')
  const triangles = sliceTets(MESH.vertices, MESH.cells, plane.axis, plane.position)
  const [u, w] = planeAxes(plane.axis)
  const pxs = grid(4)
  const points = await onPlane(page, pxs, plane)
  const samples = points.flatMap((p, k) => {
    const px = pxs[k]
    if (!px || !onFace(p, plane.axis, 4)) return []
    if (kind === 'element') {
      const uw = [p[u] ?? NaN, p[w] ?? NaN]
      const corner = (q: number, c: number) => {
        const i = triangles.triangles[3 * q + c] ?? 0
        return [triangles.points[2 * i] ?? NaN, triangles.points[2 * i + 1] ?? NaN]
      }
      let deep = false
      for (let q = 0; q < triangles.tet.length && !deep; q++) {
        deep = inside(uw, corner(q, 0), corner(q, 1), corner(q, 2)) >= 4
      }
      if (!deep) return []
    }
    return [{ px, p }]
  })
  const at2d = await page.evaluate(([ps, a]) => window.harness3d.toPx2d(ps, a), [
    samples.map((s) => s.p),
    plane.axis,
  ] as const)
  let worst = 0
  let missing = 0
  let checked = 0
  samples.forEach(({ px }, k) => {
    const [x, y] = at2d[k] ?? [NaN, NaN]
    const seen = rgb(cut, px[0], px[1])
    // a missing value: the page in both, near its border in neither
    const page2d = background(slice, x, y, 2)
    if (page2d === 'some' || background(cut, px[0], px[1], 2) === 'some') return
    checked++
    if (page2d === 'all') {
      missing++
      worst = Math.max(worst, diff(seen, BACKGROUND))
      return
    }
    const expected = bilinear(slice, x, y)
    const d = diff(seen, expected)
    expect(
      d,
      `${name} at ${String(px)}: ${String(seen)} vs ${String(expected)}`,
    ).toBeLessThanOrEqual(1)
    worst = Math.max(worst, d)
  })
  return { checked, missing, worst }
}

test.describe('the 3D renderer: surface, clip and cut face', () => {
  test('boundary colours match the colormap under the headlight', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    // a face facing the camera: the light of cos 1, the colour of the field at each point
    await look(page, DOWN)
    await save(page, testInfo, 'surface-down.png')
    let png = await shot(page)
    const top = await facePixels(page, [TOP], 3)
    expect(top.length).toBeGreaterThan(5000)
    for (const { px, p } of top) {
      const expected = colour(fx(p), HEADLIGHT.ambient + HEADLIGHT.diffuse)
      expect(diff(rgb(png, px[0], px[1]), expected), `top at ${String(p)}`).toBeLessThanOrEqual(2)
    }
    // around it the page: the side faces face away
    const corners = await page.evaluate((ps) => window.harness3d.toPx(ps), [
      [0, 0, L],
      [L, L, L],
    ] as Vec3[])
    const [[x0, y1] = [0, 0], [x1, y0] = [0, 0]] = corners
    for (const [x, y] of grid(9)) {
      if (x < x0 - 2 || x > x1 + 2 || y < y0 - 2 || y > y1 + 2) {
        expect(rgb(png, x, y), `page at ${String([x, y])}`).toEqual([...BACKGROUND])
      }
    }
    // from above and the side: each face its own light, by the angle of its normal to the view
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    await save(page, testInfo, 'surface-oblique.png')
    png = await shot(page)
    const faces: Face[] = [
      TOP,
      { plane: { axis: 0, position: L }, normal: [1, 0, 0] },
      { plane: { axis: 1, position: 0 }, normal: [0, -1, 0] },
    ]
    const lit = await facePixels(page, faces, 12)
    for (const face of faces) {
      expect(lit.filter((s) => s.face === face).length).toBeGreaterThan(1000)
    }
    for (const { px, p, face } of lit) {
      const expected = colour(fx(p), light(oblique, face.normal))
      expect(
        diff(rgb(png, px[0], px[1]), expected),
        `face ${String(face.normal)} at ${String(p)}`,
      ).toBeLessThanOrEqual(2)
    }
  })

  test('boundary colours in a log scale take the place of the value per pixel', async ({
    page,
  }) => {
    // from 1 to 1000 along x, linear: P1 on the faces, so the log place of the value at the pixel
    const f = (p: Vec3) => 1 + (999 * p[0]) / L
    await open(page)
    await logValues(page, nodal(f))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    const png = await shot(page)
    const top = await facePixels(page, [TOP], 3)
    expect(top.length).toBeGreaterThan(5000)
    const lit = HEADLIGHT.ambient + HEADLIGHT.diffuse
    for (const { px, p } of top) {
      const expected = sampleColormap(colormaps.viridis, logPlace(f(p))).map((c) => c * lit)
      expect(diff(rgb(png, px[0], px[1]), expected), `top at ${String(p)}`).toBeLessThanOrEqual(2)
    }
  })

  // P1 values interpolated on the plane, cell values flat per tetrahedron; across each axis, with
  // a field which varies along both axes of the plane
  const z: SlicePlane = { axis: 2, position: 500 }
  for (const [plane, kind, f, field] of [
    [z, 'nodal', fx, 'x'],
    [z, 'element', fx, 'x'],
    [z, 'nodal', fxyz, 'x + 2y + 3z'],
    [{ axis: 0, position: 222 }, 'nodal', fxyz, 'x + 2y + 3z'],
    [{ axis: 1, position: 333 }, 'nodal', fxyz, 'x + 2y + 3z'],
    [{ axis: 1, position: 333 }, 'element', fxyz, 'x + 2y + 3z'],
  ] as const) {
    const across = `${'xyz'[plane.axis] ?? ''} = ${String(plane.position)}`
    test(`cut face equals the slice: ${kind} ${field} across ${across}`, async ({
      page,
    }, testInfo) => {
      await open(page)
      const data = kind === 'nodal' ? nodal(f) : element(f)
      const { checked, missing, worst } = await cutAgainstSlice(page, testInfo, plane, kind, data)
      expect(checked).toBeGreaterThan(kind === 'nodal' ? 5000 : 2000)
      expect(missing).toBe(0)
      expect(worst).toBeLessThanOrEqual(1)
    })
  }

  test('clip at the box face draws the face once', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await look(page, DOWN)
    const face: SlicePlane = { axis: 2, position: L }
    // the boundary face in the plane is clipped: only the cut face draws there (the oblique view
    // below proves it: no pixel of the lit surface is left)
    const sliced = await clip(page, face, ON)
    expect(sliced).toBeGreaterThan(0)
    // the same plane again (another object of the same value) settles nothing new
    expect(await clip(page, { ...face }, ON)).toBe(sliced)
    const first = await shot(page)
    // it is the face the surface shows unclipped (a face facing the camera: cos 1)
    await clip(page, face, OFF)
    const unclipped = await shot(page)
    let worst = 0
    let drawn = 0
    for (let k = 0; k < first.data.length; k += 4) {
      for (let c = 0; c < 3; c++) {
        worst = Math.max(worst, Math.abs((first.data[k + c] ?? 0) - (unclipped.data[k + c] ?? 0)))
      }
      const pixel = [first.data[k] ?? 0, first.data[k + 1] ?? 0, first.data[k + 2] ?? 0]
      if (!isBackground(pixel)) drawn++
    }
    expect(drawn).toBeGreaterThan(100_000)
    expect(worst).toBeLessThanOrEqual(1)
    // seen at an angle the surface would be lit less than 1: every pixel of the face is the cut's
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    await clip(page, face, ON)
    await save(page, testInfo, 'clip-top-oblique.png')
    const png = await shot(page)
    const top = await facePixels(page, [TOP], 6)
    expect(top.length).toBeGreaterThan(3000)
    for (const { px, p } of top) {
      expect(
        diff(rgb(png, px[0], px[1]), colour(fx(p))),
        `cut at ${String(p)}`,
      ).toBeLessThanOrEqual(1)
    }
  })

  test('flip shows the other side', async ({ page }, testInfo) => {
    await open(page)
    // f = z: the cut at 500, the top face at 600 and the bottom one at 0 differ
    await values(
      page,
      'nodal',
      nodal((p) => p[2]),
    )
    const plane: SlicePlane = { axis: 2, position: 500 }
    const cut: Face = { plane, normal: [0, 0, 1] }
    const cases = [
      { orbit: DOWN, state: ON, face: cut, f: 500, lit: false },
      { orbit: DOWN, state: FLIPPED, face: TOP, f: L, lit: true },
      { orbit: UP, state: FLIPPED, face: { ...cut, normal: [0, 0, -1] }, f: 500, lit: false },
      { orbit: UP, state: ON, face: BOTTOM, f: 0, lit: true },
    ] as const
    for (const { orbit, state, face, f, lit } of cases) {
      await look(page, orbit)
      await clip(page, plane, state)
      const where = `${orbit.pitch > 0 ? 'down' : 'up'}${state.flip ? ', flipped' : ''}`
      await save(page, testInfo, `flip-${where.replace(', ', '-')}.png`)
      const png = await shot(page)
      const pixels = await facePixels(page, [face as Face], 6)
      expect(pixels.length, where).toBeGreaterThan(4000)
      const expected = colour(f, lit ? light(orbit, face.normal) : 1)
      for (const { px } of pixels) {
        expect(
          diff(rgb(png, px[0], px[1]), expected),
          `${where} at ${String(px)}`,
        ).toBeLessThanOrEqual(2)
      }
    }
  })

  test('clip off shows the whole surface', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    const plane: SlicePlane = { axis: 2, position: 300 }
    const count = (png: PNG) => {
      let drawn = 0
      for (let k = 0; k < png.data.length; k += 4) {
        if (!isBackground([png.data[k] ?? 0, png.data[k + 1] ?? 0, png.data[k + 2] ?? 0])) drawn++
      }
      return drawn
    }
    // clipped: the upper half is gone, the cut face caps the rest, unlit
    await clip(page, plane, ON)
    await save(page, testInfo, 'clip-on.png')
    const clipped = await shot(page)
    const caps = await facePixels(page, [{ plane, normal: [0, 0, 1] }], 6)
    expect(caps.length).toBeGreaterThan(2500)
    for (const { px, p } of caps) {
      expect(
        diff(rgb(clipped, px[0], px[1]), colour(fx(p))),
        `cut at ${String(p)}`,
      ).toBeLessThanOrEqual(1)
    }
    // off: the whole surface, the top face lit where the cut was
    await clip(page, plane, OFF)
    await save(page, testInfo, 'clip-off.png')
    const whole = await shot(page)
    const top = await facePixels(page, [TOP], 6)
    expect(top.length).toBeGreaterThan(3000)
    for (const { px, p } of top) {
      const expected = colour(fx(p), light(oblique, TOP.normal))
      expect(diff(rgb(whole, px[0], px[1]), expected), `top at ${String(p)}`).toBeLessThanOrEqual(2)
    }
    expect(count(whole)).toBeGreaterThan(count(clipped) * 1.2)
  })

  test('missing values on the surface', async ({ page }, testInfo) => {
    await open(page)
    // missing at the centre of the top face and at a vertex just above the cut at z = 500
    const data = nodal(fx)
    data[vertexIndex(4, 4, BOX_N)] = NaN
    data[vertexIndex(4, 4, 7)] = NaN
    await values(page, 'nodal', data)
    await look(page, DOWN)
    await clip(page, { axis: 2, position: 500 }, OFF)
    await save(page, testInfo, 'missing-surface.png')
    const png = await shot(page)
    // the triangles of the top face around the vertex are the page, as the slice draws them;
    // the others lit as before
    const top = await facePixels(page, [TOP], 3)
    let gone = 0
    for (const { px, p } of top) {
      const r = Math.hypot(p[0] - L / 2, p[1] - L / 2)
      const seen = rgb(png, px[0], px[1])
      if (r < 20) {
        expect(seen, `missing at ${String(p)}`).toEqual([...BACKGROUND])
        gone++
      } else if (r > 2 * (L / BOX_N)) {
        const expected = colour(fx(p), HEADLIGHT.ambient + HEADLIGHT.diffuse)
        expect(diff(seen, expected), `top at ${String(p)}`).toBeLessThanOrEqual(2)
      }
    }
    expect(gone).toBeGreaterThan(20)
    // the cut face leaves out the cuts of the tetrahedra with a missing value, as the slice does
    const { checked, missing, worst } = await cutAgainstSlice(
      page,
      testInfo,
      { axis: 2, position: 500 },
      'nodal',
      data,
    )
    expect(checked).toBeGreaterThan(5000)
    expect(missing).toBeGreaterThan(50)
    expect(worst).toBeLessThanOrEqual(1)
  })

  test('a lost device draws the same picture again', async ({ page }) => {
    // the slicer of the lost device goes with it: the restored renderer slices on the new one
    await open(page)
    await values(page, 'nodal', nodal(fxyz))
    await look(page, defaultOrbit(BOX, 800 / 600))
    await clip(page, { axis: 1, position: 333 }, ON)
    const before = await shot(page)
    await page.evaluate(async () => {
      const restored = window.harness3d.restored()
      window.harness3d.loseDevice()
      await restored
    })
    expect(await page.evaluate(() => window.harness3d.events)).toEqual(['lost', 'restored'])
    await page.evaluate(() => window.harness3d.draw())
    expect((await shot(page)).data.equals(before.data)).toBe(true)
    // and clips on
    await clip(page, { axis: 1, position: 111 }, ON)
    expect((await shot(page)).data.equals(before.data)).toBe(false)
  })
})

/** The opacity of a wall's tint over the field (the brief: 0.5). */
const TINT = 0.5

/** The colour of the field's value `f` under the tint of tag `name`, lit by `light`. */
function tinted(
  f: number,
  name: string,
  names: readonly string[],
  light = 1,
): [number, number, number] {
  const field = colour(f)
  const tag = tagColour(name, names)
  return [0, 1, 2].map((c) => ((1 - TINT) * (field[c] ?? 0) + TINT * (tag[c] ?? 0)) * light) as [
    number,
    number,
    number,
  ]
}

/** The distance of two points, um. */
const distance = (a: readonly number[], b: readonly number[]) =>
  Math.hypot(...[0, 1, 2].map((k) => (a[k] ?? 0) - (b[k] ?? 0)))

/** The um a pixel spans at `depth` um from the eye (a field of view of 30 degrees, 600 px high). */
const pixelUm = (depth: number) => (2 * depth * Math.tan(Math.PI / 12)) / 600

test.describe('the 3D renderer: edges, walls and picking', () => {
  test('edges fade with size', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    const h = L / BOX_N
    /**
     * The edges straight down from `d`: their ink across the grid line x = 3 h of the top face (or
     * the cut) at the middle of its cells, `1 - edged / plain` summed over the pixels across it
     * (a line of 1 px and alpha a: a); the most a pixel darkens; and the pixels darkened by more
     * than 0.05.
     */
    const darkening = async (d: number, state: Clip = OFF) => {
      const z = state.on ? 500 : L
      await look(page, { ...DOWN, distance: d })
      await clip(page, { axis: 2, position: 500 }, state)
      await lines(page, false, [])
      const plain = await shot(page)
      await lines(page, true, [])
      const edged = await shot(page)
      await save(page, testInfo, `edges-${String(d)}${state.on ? '-cut' : ''}.png`)
      const darker = (x: number, y: number) => {
        const k = 4 * (y * plain.width + x)
        const a = [0, 1, 2].reduce((s, c) => s + (plain.data[k + c] ?? 0), 0)
        const b = [0, 1, 2].reduce((s, c) => s + (edged.data[k + c] ?? 0), 0)
        return a > 60 ? 1 - b / a : 0
      }
      let most = 0
      let darkened = 0
      for (let y = 0; y < plain.height; y++) {
        for (let x = 0; x < plain.width; x++) {
          const alpha = darker(x, y)
          most = Math.max(most, alpha)
          if (alpha > 0.05) darkened++
        }
      }
      const rows = [1.5, 3.5, 4.5, 6.5].map((j): Vec3 => [3 * h, j * h, z])
      const at = await page.evaluate((ps) => window.harness3d.toPx(ps), rows)
      const ink = at.map(([x, y]) => {
        let sum = 0
        for (let dx = -2; dx <= 2; dx++) sum += darker(Math.floor(x) + dx, Math.floor(y))
        return sum
      })
      return { ink: ink.reduce((s, v) => s + v, 0) / ink.length, most, darkened }
    }
    // near: the triangles large on the screen, the edges at their full alpha 0.3
    const near = await darkening(DISTANCE)
    expect(near.ink).toBeGreaterThan(0.27)
    expect(near.ink).toBeLessThan(0.33)
    expect(near.darkened).toBeGreaterThan(2000)
    // far: the triangles a few px, the edges faded; farther, gone
    const far = await darkening(12_000)
    expect(far.ink).toBeGreaterThan(0.02)
    expect(far.ink).toBeLessThan(0.8 * near.ink)
    const farthest = await darkening(60_000)
    expect(farthest.most).toBeLessThan(0.02)
    // the cut face has the edges of the slice
    const cut = await darkening(DISTANCE, ON)
    expect(cut.ink).toBeGreaterThan(0.27)
    expect(cut.ink).toBeLessThan(0.33)
    expect(cut.darkened).toBeGreaterThan(2000)
  })

  test('a wall tints its faces and outlines the cut', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    // from above, on the side of x = 0 (the portal wall) and y = 0
    const orbit: Orbit = { ...defaultOrbit(BOX, 800 / 600), yaw: (-3 * Math.PI) / 4 }
    await look(page, orbit)
    const plane: SlicePlane = { axis: 2, position: 300 }
    await clip(page, plane, ON)
    await lines(page, false, [])
    const plain = await shot(page)
    await lines(page, false, ['portal_wall'])
    await save(page, testInfo, 'wall-portal.png')
    const walled = await shot(page)
    const wall: Face = { plane: { axis: 0, position: 0 }, normal: [-1, 0, 0] }
    const side: Face = { plane: { axis: 1, position: 0 }, normal: [0, -1, 0] }
    const cap: Face = { plane, normal: [0, 0, 1] }
    const below = (p: Vec3) => p[2] < plane.position - 12
    const pixels = await facePixels(page, [wall, side, cap], 12)
    // the wall's faces: the tint over the lit field
    const onWall = pixels.filter((s) => s.face === wall && below(s.p))
    expect(onWall.length).toBeGreaterThan(500)
    for (const { px, p } of onWall) {
      const expected = tinted(fx(p), 'portal_wall', BOX3D_TAGS, light(orbit, wall.normal))
      expect(diff(rgb(walled, px[0], px[1]), expected), `wall at ${String(p)}`).toBeLessThanOrEqual(
        2,
      )
    }
    // the other faces and the cut face as they were
    const others = pixels.filter((s) => s.face !== wall && (s.face === cap || below(s.p)))
    expect(others.length).toBeGreaterThan(2000)
    for (const { px, p } of others) {
      expect(rgb(walled, px[0], px[1]), `not a wall at ${String(p)}`).toEqual(
        rgb(plain, px[0], px[1]),
      )
    }
    // the cut of the wall on the cut face: x = 0 at z = 300, in the tag's colour
    const along = Array.from({ length: 41 }, (_, k): Vec3 => [0, 60 + 12 * k, plane.position])
    const at = await page.evaluate((ps) => window.harness3d.toPx(ps), along)
    const colourOf = tagColour('portal_wall', BOX3D_TAGS)
    const near = (png: PNG, [x, y]: [number, number]) => {
      let best = Infinity
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++)
          best = Math.min(best, diff(rgb(png, x + dx, y + dy), colourOf))
      }
      return best
    }
    const outlined = at.filter((px) => near(walled, px) <= 2).length
    expect(outlined).toBeGreaterThan(0.9 * at.length)
    expect(at.filter((px) => near(plain, px) <= 2).length).toBe(0)
  })

  test('a pin lands on the surface', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await look(page, DOWN)
    await clip(page, { axis: 2, position: 500 }, OFF)
    const centre: [number, number] = [400.5, 300.5]
    // the top face, straight on: the point under the pixel
    const top = (await onPlane(page, [centre], TOP.plane))[0] ?? [NaN, NaN, NaN]
    const onTop = await pick(page, centre)
    expect(onTop).toBeDefined()
    expect(distance(onTop ?? [], top)).toBeLessThanOrEqual(pixelUm(DISTANCE - L / 2))
    // the cut face: on the plane
    const plane: SlicePlane = { axis: 2, position: 500 }
    await clip(page, plane, ON)
    const cut = (await onPlane(page, [centre], plane))[0] ?? [NaN, NaN, NaN]
    const onCut = await pick(page, centre)
    expect(Math.abs((onCut?.[2] ?? NaN) - plane.position)).toBeLessThanOrEqual(1e-3)
    expect(distance(onCut ?? [], cut)).toBeLessThanOrEqual(pixelUm(DISTANCE - 0))
    // a face at an angle
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    await clip(page, plane, OFF)
    const right: Face = { plane: { axis: 0, position: L }, normal: [1, 0, 0] }
    const inside = await facePixels(page, [right], 100, 20)
    expect(inside.length).toBeGreaterThan(10)
    for (const { px, p } of inside.slice(0, 10)) {
      const picked = await pick(page, px)
      const at = eye(oblique)
      expect(distance(picked ?? [], p), `at ${String(px)}`).toBeLessThanOrEqual(
        pixelUm(distance(at, p)),
      )
    }
    // the page: nothing
    expect(await pick(page, [3.5, 3.5])).toBeUndefined()
    // more picks at once than a frame serves (16): the same points as one by one
    const many = Array.from({ length: 20 }, (_, k): [number, number] => [
      200.5 + 20 * k,
      150.5 + 15 * k,
    ])
    const together = await page.evaluate((ps) => window.harness3d.picks(ps), many)
    for (const [k, px] of many.entries()) {
      expect(together[k], `at ${String(px)}`).toEqual(await pick(page, px))
    }
    expect(together.filter((p) => p !== undefined).length).toBeGreaterThan(10)
  })

  test('a pick at opacity 0 lands as at any other', async ({ page }) => {
    // the surface and the cut face are not drawn, but a click still pins, as in the 2D view
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await look(page, DOWN)
    const plane: SlicePlane = { axis: 2, position: 500 }
    await clip(page, plane, ON)
    const pxs: [number, number][] = [
      [400.5, 300.5],
      [250.5, 200.5],
      [3.5, 3.5],
    ]
    const seen = await page.evaluate((ps) => window.harness3d.picks(ps), pxs)
    expect(seen[0]).toBeDefined()
    await page.evaluate(() => window.harness3d.opacity(0))
    const png = await shot(page)
    expect(png.data.every((v, k) => k % 4 === 3 || v === (BACKGROUND[k % 4] ?? -1))).toBe(true)
    expect(await page.evaluate((ps) => window.harness3d.picks(ps), pxs)).toEqual(seen)
  })

  test('a pick on a missing value is none', async ({ page }) => {
    await open(page)
    // missing at the centre of the top face and at a vertex just above the cut at z = 500
    const data = nodal(fx)
    data[vertexIndex(4, 4, BOX_N)] = NaN
    data[vertexIndex(4, 4, 7)] = NaN
    await values(page, 'nodal', data)
    await look(page, DOWN)
    await clip(page, { axis: 2, position: 500 }, OFF)
    const at = (points: Vec3[]) => page.evaluate((ps) => window.harness3d.toPx(ps), points)
    // the page shows there, and the pick says so; around it, the surface
    const [top = [0, 0], aside = [0, 0]] = await at([
      [L / 2, L / 2, L],
      [L / 2 + 150, L / 2, L],
    ])
    expect(await pick(page, top)).toBeUndefined()
    expect(await pick(page, aside)).toBeDefined()
    // on the cut face: the cuts of the tetrahedra with the missing vertex
    await clip(page, { axis: 2, position: 500 }, ON)
    const [cut = [0, 0], beside = [0, 0]] = await at([
      [L / 2, L / 2, 500],
      [L / 2 + 150, L / 2, 500],
    ])
    expect(await pick(page, cut)).toBeUndefined()
    expect((await pick(page, beside))?.[2]).toBe(500)
  })

  test('a wall inside the mesh is drawn only while its tag is', async ({ page }, testInfo) => {
    await open(page, wallsUrl)
    await values(page, 'nodal', nodal(fx))
    // looking down x at the cut x = 450, the wall at x = 300 behind it, all at half opacity:
    // nothing else lies behind the cut face (the faces of the box beyond face away)
    const plane: SlicePlane = { axis: 0, position: 450 }
    await look(page, along(0))
    await clip(page, plane, ON)
    await page.evaluate(() => window.harness3d.opacity(0.5))
    const cut = await facePixels(page, [{ plane, normal: [1, 0, 0] }], 8)
    expect(cut.length).toBeGreaterThan(5000)
    const over = (a: readonly number[], b: readonly number[]) =>
      [0, 1, 2].map((c) => 0.5 * (a[c] ?? 0) + 0.5 * (b[c] ?? 0))
    await lines(page, false, [])
    await save(page, testInfo, 'inner-off.png')
    let png = await shot(page)
    for (const { px, p } of cut) {
      expect(
        diff(rgb(png, px[0], px[1]), over(colour(fx(p)), BACKGROUND)),
        `off at ${String(p)}`,
      ).toBeLessThanOrEqual(2)
    }
    // its tag drawn: the wall, tinted and lit (it faces the camera), shows through the cut
    await lines(page, false, ['inner_wall'])
    await save(page, testInfo, 'inner-on.png')
    png = await shot(page)
    // (smaller than the cut, being farther: around it the cut face over the page as before)
    const behind = await facePixels(
      page,
      [{ plane: { axis: 0, position: (INNER * L) / BOX_N }, normal: [1, 0, 0] }],
      8,
    )
    const onWall = new Set(behind.map(({ px }) => px.join()))
    const wall = tinted((INNER * L) / BOX_N, 'inner_wall', WALLS_TAGS)
    let through = 0
    for (const { px, p } of cut) {
      const key = px.join()
      if (
        !onWall.has(key) &&
        behind.some((b) => Math.hypot(b.px[0] - px[0], b.px[1] - px[1]) < 20)
      ) {
        // near the wall's border
        continue
      }
      const under = onWall.has(key) ? over(wall, BACKGROUND) : BACKGROUND
      if (onWall.has(key)) through++
      const expected = over(colour(fx(p)), under)
      expect(diff(rgb(png, px[0], px[1]), expected), `on at ${String(p)}`).toBeLessThanOrEqual(2)
    }
    expect(through).toBeGreaterThan(4000)
  })

  test('an edge on a steep face ends where the clip cuts its face', async ({ page }) => {
    // the top face seen at a grazing angle from the kept side, cut by the plane x = 376: its edges
    // along y at x = 375 lie a hair before the clip line, and their lines reach across it on the
    // face, where the face is removed. On the screen the kept top face ends there (the far edge
    // of the body, the page beyond it): nothing of a line may show past it.
    await open(page)
    await values(page, 'nodal', nodal(fx))
    // the eye a little above the top face, from the side of x = 0
    const grazing: Orbit = {
      target: [L / 2, L / 2, L],
      yaw: Math.PI - 0.3,
      pitch: 0.03,
      distance: DISTANCE,
    }
    await look(page, grazing)
    await clip(page, { axis: 0, position: 376 }, ON)
    await lines(page, false, [])
    const bare = await shot(page)
    await lines(page, true, [])
    const edged = await shot(page)
    // the far edge of the kept top face on the screen, its middle 80 %
    const [a = [0, 0], b = [0, 0]] = await page.evaluate((ps) => window.harness3d.toPx(ps), [
      [376, 60, L],
      [376, 540, L],
    ] as Vec3[])
    let past = 0
    let checked = 0
    for (let x = Math.ceil(Math.min(a[0], b[0])); x <= Math.floor(Math.max(a[0], b[0])); x++) {
      // the edge's y at the pixel's centre (CSS px are device px here), the page above it
      const edgeY = a[1] + ((x + 0.5 - a[0]) / (b[0] - a[0])) * (b[1] - a[1])
      for (let y = Math.floor(edgeY - 6); y + 0.5 < edgeY; y++) {
        if (!isBackground(rgb(bare, x, y))) continue
        checked++
        if (!isBackground(rgb(edged, x, y))) past++
      }
    }
    expect(checked).toBeGreaterThan(1000)
    expect(past, 'pixels of lines past the far edge of the kept face').toBe(0)
  })

  test('the edges of a wall inside are drawn while its tag is', async ({ page }) => {
    await open(page, wallsUrl)
    await values(page, 'nodal', nodal(fx))
    await clip(page, { axis: 0, position: 450 }, OFF)
    // the midpoints of the wall's edges along y, inside the box (those on its faces are the
    // boundary's)
    const x = (INNER * L) / BOX_N
    const mids: Vec3[] = []
    for (let k = 1; k < BOX_N; k++) {
      for (let j = 0; j < BOX_N; j++) mids.push([x, ((j + 0.5) * L) / BOX_N, (k * L) / BOX_N])
    }
    // seen from either side with nothing drawn but the lines (opacity 0): the edges of the wall
    // come with its tag, and the tag alone draws nothing
    await page.evaluate(() => window.harness3d.opacity(0))
    for (const orbit of [along(0), { ...along(0), yaw: Math.PI }]) {
      await look(page, orbit)
      await lines(page, true, [])
      const without = await shot(page)
      await lines(page, true, ['inner_wall'])
      const tagged = await shot(page)
      const pxs = await page.evaluate((ps) => window.harness3d.toPx(ps), mids)
      const drawn = pxs.filter(([px, py]) => diff(rgb(tagged, px, py), rgb(without, px, py)) > 8)
      expect(drawn.length, `seen at yaw ${String(orbit.yaw)}`).toBe(mids.length)
      await lines(page, false, [])
      const bare = await shot(page)
      await lines(page, false, ['inner_wall'])
      expect((await shot(page)).data.equals(bare.data)).toBe(true)
    }
    // behind the cut face, at full opacity: hidden, as the wall is
    await page.evaluate(() => window.harness3d.opacity(1))
    await look(page, along(0))
    await clip(page, { axis: 0, position: 450 }, ON)
    await lines(page, true, [])
    const before = await shot(page)
    await lines(page, true, ['inner_wall'])
    expect((await shot(page)).data.equals(before.data)).toBe(true)
  })

  test('a tag past the 32nd is told', async ({ page }) => {
    await open(page, wallsUrl)
    const notice = () => page.evaluate(() => window.harness3d.notice())
    // central, inner, portal and wall_00 to wall_32: wall_29 is the 33rd facet tag
    await lines(page, false, ['wall_00', 'wall_28'])
    expect(await notice()).toEqual({ text: '', events: 0 })
    await lines(page, false, ['portal_wall', 'wall_29', 'wall_32'])
    const told = await notice()
    expect(told.events).toBe(1)
    expect(told.text).toContain('32')
    expect(told.text).toContain('wall_29, wall_32 are')
    expect(told.text).not.toContain('portal_wall')
    await lines(page, false, ['portal_wall'])
    expect(await notice()).toEqual({ text: '', events: 2 })
  })

  test('the lines are made once on a restore', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await clip(page, { axis: 2, position: 500 }, ON)
    await lines(page, true, ['portal_wall'])
    const before = await page.evaluate(() => window.harness3d.lineGroups())
    await page.evaluate(async () => {
      const restored = window.harness3d.restored()
      window.harness3d.loseDevice()
      await restored
      await window.harness3d.draw()
    })
    // the surface's edges, the cut's edges, the outline's halo and colour: one bind group each
    expect((await page.evaluate(() => window.harness3d.lineGroups())) - before).toBe(4)
  })

  test('a pick survives a lost device', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await look(page, DOWN)
    await clip(page, { axis: 2, position: 500 }, ON)
    const centre: [number, number] = [400.5, 300.5]
    const before = await pick(page, centre)
    expect(before).toBeDefined()
    // the read-back of the pick fails with the device: the pick is served after the restore
    const restored = page.evaluate(() => window.harness3d.restored())
    const { point, failed } = await page.evaluate(
      (px) => window.harness3d.pickThroughLoss(px),
      centre,
    )
    await restored
    expect(failed).toBeGreaterThan(0)
    expect(point).toEqual(before)
    expect(await page.evaluate(() => window.harness3d.events)).toEqual(['lost', 'restored'])
  })

  test('a superseded mesh ends its worker', async ({ page }) => {
    await open(page)
    // the first mesh's surface is superseded while its worker runs: that worker ends at once,
    // and both resolve
    expect(await page.evaluate((u) => window.harness3d.supersede(u), url)).toBe(1)
  })

  test.describe('on the tiny 3D lobule of voxstrata run', () => {
    const run = process.env[LOBULE3D_RUN_ENV]
    test.skip(run === undefined, 'needs target/release/voxstrata (scripts/check.sh)')
    let lobule: Served | undefined
    test.beforeAll(async () => {
      if (run !== undefined) lobule = await serve(run)
    })
    test.afterAll(async () => {
      await lobule?.close()
    })

    test('the portal walls of the lobule are tinted and outlined on the cut', async ({
      page,
    }, testInfo) => {
      const store = `${lobule?.url ?? ''}result.zarr`
      const { mesh } = await openZarrResult(store)
      const bounds = box3(mesh.vertices)
      await page.goto('/e2e/harness/render3d.html')
      await page.waitForFunction(() => 'harness3d' in window)
      await page.evaluate((u) => window.harness3d.open(u), store)
      // one value everywhere: the field's colour is known, its light is not (curved walls)
      const f = 500
      await values(page, 'nodal', new Array<number>(mesh.vertices.length / 3).fill(f))
      await look(page, defaultOrbit(bounds, 800 / 600))
      const plane: SlicePlane = {
        axis: 2,
        position: (bounds.min[2] + bounds.max[2]) / 2,
      }
      await clip(page, plane, ON)
      await lines(page, false, [])
      const plain = await shot(page)
      await lines(page, false, ['portal_wall'])
      await save(page, testInfo, 'lobule-portal.png')
      const walled = await shot(page)
      const field = colour(f)
      const wall = tagColour('portal_wall', tagNamesOf(mesh))
      let tint = 0
      let outline = 0
      for (let k = 0; k < plain.data.length; k += 4) {
        const a = [plain.data[k] ?? 0, plain.data[k + 1] ?? 0, plain.data[k + 2] ?? 0]
        const b = [walled.data[k] ?? 0, walled.data[k + 1] ?? 0, walled.data[k + 2] ?? 0]
        if (diff(b, wall) <= 2) outline++
        if (isBackground(a) || diff(a, b) === 0) continue
        // the light of the pixel, from the field's colour it had
        const l =
          a.reduce((s, x, c) => s + x * (field[c] ?? 0), 0) / field.reduce((s, x) => s + x * x, 0)
        if (diff(b, tinted(f, 'portal_wall', tagNamesOf(mesh), l)) <= 3) tint++
      }
      expect(tint).toBeGreaterThan(300)
      expect(outline).toBeGreaterThan(100)
    })
  })
})

test.describe('the 3D renderer: what it counts', () => {
  test('only the picks of points in the canvas are read', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fx))
    await look(page, DOWN)
    await clip(page, { axis: 2, position: 500 }, OFF)
    const stats = () =>
      page.evaluate(async () => {
        const path = '/src/gpu3d/renderer3d.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
        return module.renderer3dStats()
      })
    // one frame of picks only: one point in the canvas, two outside it
    const before = await stats()
    const points = await page.evaluate((ps) => window.harness3d.picks(ps), [
      [400.5, 300.5],
      [-20, 300],
      [400, 5000],
    ] as [number, number][])
    expect(points[0]).toBeDefined()
    const after = await stats()
    expect(after.picks - before.picks).toBe(1)
    expect(after.frames).toBe(before.frames)
  })
})

// The iso mode: the iso-surfaces of the values, opaque, each in its level's colour times the
// light, under the boundary surface drawn over them see-through by the opacity, both cut by the
// clip; picks on what a pixel shows.
test.describe('the 3D renderer: iso-surfaces', () => {
  /** The mode and the levels of the iso-surfaces, drawn. */
  function mode(page: Page, m: Mode3d, levels: number[]): Promise<void> {
    return page.evaluate(([a, b]) => window.harness3d.mode(a, b), [m, levels] as const)
  }

  function opacity(page: Page, value: number): Promise<void> {
    return page.evaluate((v) => window.harness3d.opacity(v), value)
  }

  /** The field of height: its iso-surfaces are planes z = level, facing up. */
  const fz = (p: Vec3) => p[2]

  /** The light of an iso-surface of normal `n`, lit on either side, from the camera of `orbit`. */
  const twoSided = (orbit: Orbit, n: Vec3) =>
    Math.max(light(orbit, n), light(orbit, [-n[0], -n[1], -n[2]]))

  /**
   * Points of the plane `x + 2y + 3z = c` within the box, `margin` um inside its sides, which
   * the pixels of the canvas show as the CSS px of each.
   */
  async function planePixels(
    page: Page,
    c: number,
    margin: number,
  ): Promise<{ px: [number, number]; p: Vec3 }[]> {
    const points: Vec3[] = []
    for (let x = margin; x <= L - margin; x += 15) {
      for (let y = margin; y <= L - margin; y += 15) {
        const z = (c - x - 2 * y) / 3
        if (z >= margin && z <= L - margin) points.push([x, y, z])
      }
    }
    const pxs = await page.evaluate((ps) => window.harness3d.toPx(ps), points)
    return points.flatMap((p, k) => {
      const px = pxs[k]
      return px && px[0] >= 0 && px[0] < 800 && px[1] >= 0 && px[1] < 600 ? [{ px, p }] : []
    })
  }

  test('iso colours are their levels', async ({ page }, testInfo) => {
    await open(page)
    await values(page, 'nodal', nodal(fxyz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await opacity(page, 0)
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    const normal = [1, 2, 3].map((v) => v / Math.sqrt(14)) as Vec3
    const lit = twoSided(oblique, normal)
    // the levels, off the values of the vertices (multiples of 75 / 3.6)
    const levels = [333.3, 555.5, 777.7]
    // the eye lies on the side of the larger values: the plane of the largest level is the
    // nearest, whole in view
    const e = eye(oblique)
    expect(fxyz(e)).toBeGreaterThan(Math.max(...levels))
    for (const [k, level] of levels.entries()) {
      // alone, then the nearest of the three at index k of the levels
      const others = levels.filter((l) => l !== level).map((l) => l - 1000)
      const three = [...others]
      three.splice(k, 0, level)
      for (const set of [[level], three]) {
        await mode(page, 'iso', set)
        const png = await shot(page)
        if (set.length === 1) await save(page, testInfo, `iso-${String(k)}.png`)
        const pixels = await planePixels(page, 3.6 * level, 20)
        expect(pixels.length).toBeGreaterThan(100)
        for (const { px, p } of pixels) {
          expect(
            diff(rgb(png, px[0], px[1]), colour(level, lit)),
            `${String(set)} at ${String(p)}`,
          ).toBeLessThanOrEqual(2)
        }
      }
    }
  })

  test('iso colours in a log scale are the log places of their levels', async ({ page }) => {
    // 1 + 0.0612 fxyz: the level of 31.6, half way in the log scale of [1, 1000], on the plane
    // fxyz = 500 through the middle of the box
    await open(page)
    await logValues(
      page,
      nodal((p) => 1 + 0.0612 * fxyz(p)),
    )
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await opacity(page, 0)
    const oblique = defaultOrbit(BOX, 800 / 600)
    await look(page, oblique)
    const lit = twoSided(oblique, [1, 2, 3].map((v) => v / Math.sqrt(14)) as Vec3)
    const level = 10 ** 1.5
    await mode(page, 'iso', [level])
    const png = await shot(page)
    const pixels = await planePixels(page, (3.6 * (level - 1)) / 0.0612, 20)
    expect(pixels.length).toBeGreaterThan(100)
    const expected = sampleColormap(colormaps.viridis, 0.5).map((c) => c * lit)
    for (const { px, p } of pixels) {
      expect(diff(rgb(png, px[0], px[1]), expected), `at ${String(p)}`).toBeLessThanOrEqual(2)
    }
  })

  test('the boundary is see-through by the opacity, over the iso-surfaces', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await mode(page, 'iso', [312.5])
    // the points of the top face whose pixels show the iso-surface behind them, inside the box
    const e = eye(DOWN)
    const top = (await facePixels(page, [TOP], 20, 9)).filter(({ p }) => {
      const s = (e[2] - 312.5) / (e[2] - L)
      return [0, 1].every((a) => {
        const q = (e[a] ?? 0) + s * ((p[a] ?? 0) - (e[a] ?? 0))
        return q >= 20 && q <= L - 20
      })
    })
    expect(top.length).toBeGreaterThan(1000)
    // looking straight down: the top face (z = 600) and the iso-surface z = 312.5 both lit by 1
    for (const alpha of [1, 0.5, 0.2, 0]) {
      await opacity(page, alpha)
      const png = await shot(page)
      const [a, b] = [colour(L), colour(312.5)]
      const expected = a.map((x, c) => alpha * x + (1 - alpha) * (b[c] ?? 0))
      for (const { px, p } of top) {
        expect(
          diff(rgb(png, px[0], px[1]), expected),
          `${String(alpha)} at ${String(p)}`,
        ).toBeLessThanOrEqual(2)
      }
    }
  })

  test('picks land on what a pixel shows, the clip cuts both', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fz))
    await look(page, DOWN)
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await mode(page, 'iso', [312.5])
    const centre: [number, number] = [400.5, 300.5]
    const height = async () => (await pick(page, centre))?.[2] ?? NaN
    const reach = pixelUm(DISTANCE - L / 2)
    // the surface opaque hides the iso-surface; seen through, the pick lands on the iso-surface
    await opacity(page, 1)
    expect(Math.abs((await height()) - L)).toBeLessThanOrEqual(reach)
    for (const alpha of [0.5, 0]) {
      await opacity(page, alpha)
      expect(Math.abs((await height()) - 312.5)).toBeLessThanOrEqual(reach)
    }
    // the clip at z = 450 opens the surface from above, without a cut face: the iso-surface under
    // it is seen, in its colour, and picked
    await opacity(page, 1)
    await clip(page, { axis: 2, position: 450 }, ON)
    expect(Math.abs((await height()) - 312.5)).toBeLessThanOrEqual(reach)
    const png = await shot(page)
    expect(diff(rgb(png, centre[0], centre[1]), colour(312.5))).toBeLessThanOrEqual(2)
    // the clip at x = 300 removes the iso-surface's part beyond it
    await opacity(page, 0)
    await clip(page, { axis: 0, position: 300 }, ON)
    const cut = await shot(page)
    const kept = await page.evaluate((ps) => window.harness3d.toPx(ps), [
      [250, 300, 312.5],
      [350, 300, 312.5],
    ] as Vec3[])
    const [left = [0, 0], right = [0, 0]] = kept
    expect(diff(rgb(cut, left[0], left[1]), colour(312.5))).toBeLessThanOrEqual(2)
    expect(rgb(cut, right[0], right[1])).toEqual([...BACKGROUND])
    expect(await pick(page, right)).toBeUndefined()
  })

  test('a level outside the field draws nothing', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, defaultOrbit(BOX, 800 / 600))
    await opacity(page, 0)
    await mode(page, 'iso', [312.5])
    const drawn = await shot(page)
    expect(grid(10).some(([x, y]) => !isBackground(rgb(drawn, x, y)))).toBe(true)
    for (const levels of [[-1], [5000], [-1, 5000]]) {
      await mode(page, 'iso', levels)
      const png = await shot(page)
      for (const [x, y] of grid(10)) {
        expect(rgb(png, x, y), `${String(levels)} at ${String([x, y])}`).toEqual([...BACKGROUND])
      }
    }
  })

  test('cell values are averaged to the vertices for the iso-surfaces', async ({ page }) => {
    await open(page)
    // the height at the centroids: averaged to the vertices inside the box, the height there
    await values(page, 'element', element(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 0)
    await mode(page, 'iso', [312.5])
    const at = await pick(page, [400.5, 300.5])
    expect(Math.abs((at?.[2] ?? NaN) - 312.5)).toBeLessThanOrEqual(pixelUm(DISTANCE))
    const png = await shot(page)
    expect(diff(rgb(png, 400.5, 300.5), colour(312.5))).toBeLessThanOrEqual(2)
  })

  test('the frames go on while the table of the average is made', async ({ page }) => {
    // the worker of the average's table held until the test lets it go
    let release: (() => void) | undefined
    const held = new Promise<void>((done) => {
      release = done
    })
    await page.route(/average\.worker/, async (route) => {
      await held
      await route.continue()
    })
    await open(page)
    await values(page, 'element', element(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 0)
    const frames = () =>
      page.evaluate(async () => {
        const path = '/src/gpu3d/renderer3d.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
        return module.renderer3dStats().frames
      })
    // the iso mode asked for: its draw waits for the table, the frames of a turn do not
    await page.evaluate(() => {
      Object.assign(window, { isoMode: window.harness3d.mode('iso', [312.5]) })
    })
    const before = await frames()
    await page.evaluate(
      (o) => {
        void window.harness3d.look(o)
      },
      defaultOrbit(BOX, 800 / 600),
    )
    await expect.poll(frames).toBeGreaterThan(before)
    // the table there: the iso-surfaces drawn
    release?.()
    await page.evaluate(() => (window as unknown as { isoMode: Promise<void> }).isoMode)
    await look(page, DOWN)
    await opacity(page, 0)
    const at = await pick(page, [400.5, 300.5])
    expect(Math.abs((at?.[2] ?? NaN) - 312.5)).toBeLessThanOrEqual(pixelUm(DISTANCE))
  })

  /** The pixels of `a` and `b` which differ, of those whose 3 x 3 neighbours are not the page. */
  function differInside(a: PNG, b: PNG): number {
    let n = 0
    for (let y = 1; y < b.height - 1; y++) {
      for (let x = 1; x < b.width - 1; x++) {
        let inside = true
        for (let dy = -1; dy <= 1 && inside; dy++) {
          for (let dx = -1; dx <= 1 && inside; dx++) inside = !isBackground(rgb(b, x + dx, y + dy))
        }
        if (inside && diff(rgb(a, x, y), rgb(b, x, y)) > 0) n++
      }
    }
    return n
  }

  test('an opaque boundary with a cavity is the picture of the cutaway', async ({ page }) => {
    await open(page, hollowUrl)
    await values(page, 'nodal', nodal(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    for (const orbit of [DOWN, defaultOrbit(BOX, 800 / 600)]) {
      await look(page, orbit)
      await mode(page, 'cutaway', [])
      const cutaway = await shot(page)
      // the iso-surface under the top and in the cavity's floor: hidden
      await mode(page, 'iso', [100, 312.5])
      expect(differInside(await shot(page), cutaway)).toBe(0)
    }
  })

  test('a see-through boundary with a cavity blends its nearest layers', async ({ page }) => {
    await open(page, hollowUrl)
    await values(page, 'nodal', nodal(fz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    // no iso-surface: the shell alone, each side's nearest face over the page. Straight down every
    // face is lit by 1: over the cavity the top (600) over its ceiling (375, the inner side); away
    // from it the top over the bottom (0)
    await mode(page, 'iso', [5000])
    const px = await page.evaluate((ps) => window.harness3d.toPx(ps), [
      [300, 300, L],
      [110, 110, L],
    ] as Vec3[])
    const [cavity = [0, 0], solid = [0, 0]] = px
    for (const alpha of [1, 0.5, 0.3]) {
      await opacity(page, alpha)
      const png = await shot(page)
      const over = (inner: number) =>
        colour(L).map(
          (c, k) =>
            alpha * c +
            (1 - alpha) * (alpha * (colour(inner)[k] ?? 0) + (1 - alpha) * (BACKGROUND[k] ?? 0)),
        )
      expect(
        diff(rgb(png, cavity[0], cavity[1]), over(375)),
        `${String(alpha)} cavity`,
      ).toBeLessThanOrEqual(3)
      expect(
        diff(rgb(png, solid[0], solid[1]), over(0)),
        `${String(alpha)} solid`,
      ).toBeLessThanOrEqual(3)
    }
  })

  test('an iso-surface past the device limit is told incomplete', async ({ page }) => {
    await open(page, url, '?isoLimit=100')
    await values(page, 'nodal', nodal(fxyz))
    await mode(page, 'iso', [555.5])
    expect((await page.evaluate(() => window.harness3d.notice())).text).toContain(
      'The iso-surface is incomplete',
    )
    // a level which draws nothing is whole; and the cutaway says nothing of it
    await mode(page, 'iso', [5000])
    expect((await page.evaluate(() => window.harness3d.notice())).text).toBe('')
    await mode(page, 'iso', [555.5])
    expect((await page.evaluate(() => window.harness3d.notice())).text).not.toBe('')
    await mode(page, 'cutaway', [555.5])
    expect((await page.evaluate(() => window.harness3d.notice())).text).toBe('')
  })
})

test.describe('the 3D renderer: the volume', () => {
  /** The mode, drawn. */
  function mode(page: Page, m: Mode3d): Promise<void> {
    return page.evaluate((a) => window.harness3d.mode(a, []), m)
  }

  function opacity(page: Page, value: number): Promise<void> {
    return page.evaluate((v) => window.harness3d.opacity(v), value)
  }

  /** The density per um of the highest value at full opacity: per mean chord of the box. */
  const DENSITY = VOLUME_EXTINCTION / ((4 * L ** 3) / (6 * L ** 2))

  /**
   * The colour of a cloud of the uniform `value` in the range `RANGE` at `alpha` (the opacity),
   * crossed over `length` um, over the page: the density `alpha t^2 DENSITY` (t the value's place
   * in the range) through the length, the colour the colormap's at t.
   */
  function cloud(value: number, alpha: number, length: number): [number, number, number] {
    return cloudAt(
      Math.min(Math.max((value - RANGE[0]) / (RANGE[1] - RANGE[0]), 0), 1),
      alpha,
      length,
    )
  }

  /** The colour of a cloud as `cloud`'s, of a value at the place `t` of its colour scale. */
  function cloudAt(t: number, alpha: number, length: number): [number, number, number] {
    const a = 1 - Math.exp(-alpha * t * t * DENSITY * length)
    return sampleColormap(colormaps.viridis, t).map(
      (c, k) => a * c + (1 - a) * (BACKGROUND[k] ?? 0),
    ) as [number, number, number]
  }

  /**
   * The pixels of a grid over the canvas whose rays cross the planes `z = from` and `z = to`
   * within the box's sides (`margin` um inside them), each with the length of its ray between
   * them.
   */
  async function crossings(
    page: Page,
    from: number,
    to: number,
    margin = 5,
  ): Promise<{ px: [number, number]; length: number }[]> {
    const pxs = grid(23)
    const a = await onPlane(page, pxs, { axis: 2, position: from })
    const b = await onPlane(page, pxs, { axis: 2, position: to })
    return pxs.flatMap((px, k) => {
      const [p, q] = [a[k], b[k]]
      if (!p || !q || !onFace(p, 2, margin) || !onFace(q, 2, margin)) return []
      return [{ px, length: Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) }]
    })
  }

  /** The worst difference between the pixels of `png` and the cloud of `value` they cross. */
  function worst(
    png: PNG,
    pixels: { px: [number, number]; length: number }[],
    value: number,
    alpha: number,
  ): number {
    return Math.max(
      ...pixels.map(({ px, length }) => diff(rgb(png, px[0], px[1]), cloud(value, alpha, length))),
    )
  }

  const uniform = (v: number) => nodal(() => v)

  test('a uniform cloud is its colour, as dense as the length it crosses', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', uniform(500))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    const through = await crossings(page, L, 0)
    expect(through.length).toBeGreaterThan(150)
    // 3 t^2 = 3/4 per mean chord (400 um): about 0.68 over the height
    expect(worst(await shot(page), through, 500, 1)).toBeLessThanOrEqual(2)
    // seen at a slant, through the top and the bottom still
    const slant: Orbit = { ...DOWN, pitch: 1.2 }
    await look(page, slant)
    const slanted = await crossings(page, L, 0)
    expect(slanted.length).toBeGreaterThan(100)
    expect(worst(await shot(page), slanted, 500, 1)).toBeLessThanOrEqual(2)
  })

  test('a cloud in a log scale is as dense and coloured as its log place', async ({ page }) => {
    // 31.6 of [1, 1000]: half way in log (in linear 3 %, nearly clear)
    await open(page)
    await logValues(page, uniform(10 ** 1.5))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    const through = await crossings(page, L, 0)
    expect(through.length).toBeGreaterThan(150)
    const png = await shot(page)
    const seen = through.map(({ px, length }) =>
      diff(rgb(png, px[0], px[1]), cloudAt(0.5, 1, length)),
    )
    expect(Math.max(...seen)).toBeLessThanOrEqual(2)
  })

  test('values at or below the low end of the range are clear', async ({ page }) => {
    await open(page)
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, defaultOrbit(BOX, 800 / 600))
    await mode(page, 'volume')
    for (const v of [RANGE[0], RANGE[0] - 100]) {
      await values(page, 'nodal', uniform(v))
      const png = await shot(page)
      for (const [x, y] of grid(10)) expect(rgb(png, x, y), String(v)).toEqual([...BACKGROUND])
    }
    // a little above it: a faint cloud
    await values(page, 'nodal', uniform(RANGE[0] + 200))
    const png = await shot(page)
    expect(grid(10).filter(([x, y]) => !isBackground(rgb(png, x, y))).length).toBeGreaterThan(100)
  })

  test('the clip cuts the cloud: only the kept side is crossed', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', uniform(1000))
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    // the side above removed: from the plane down; flipped, from the top to the plane
    await clip(page, { axis: 2, position: 300 }, ON)
    expect(worst(await shot(page), await crossings(page, 300, 0), 1000, 1)).toBeLessThanOrEqual(2)
    await clip(page, { axis: 2, position: 300 }, FLIPPED)
    expect(worst(await shot(page), await crossings(page, L, 300), 1000, 1)).toBeLessThanOrEqual(2)
    // across x: the rays of the side x > 300 cross nothing, those of the other the whole height
    await clip(page, { axis: 0, position: 300 }, ON)
    const png = await shot(page)
    const through = await crossings(page, L, 0)
    const pxs = through.map(({ px }) => px)
    const [tops, bottoms] = [
      await onPlane(page, pxs, { axis: 2, position: L }),
      await onPlane(page, pxs, { axis: 2, position: 0 }),
    ]
    const x = (k: number) => [tops[k]?.[0] ?? NaN, bottoms[k]?.[0] ?? NaN]
    const kept = through.filter((_, k) => x(k).every((v) => v < 290))
    const removed = through.filter((_, k) => x(k).every((v) => v > 310))
    expect(kept.length).toBeGreaterThan(50)
    expect(removed.length).toBeGreaterThan(50)
    expect(worst(png, kept, 1000, 1)).toBeLessThanOrEqual(2)
    for (const { px } of removed) expect(rgb(png, px[0], px[1])).toEqual([...BACKGROUND])
  })

  test('the opacity scales the cloud', async ({ page }) => {
    // five marches of the whole cloud at rest: the first frame of the volume, and one at each of
    // the four opacities (about 9.5 s each on SwiftShader on 2 CPUs)
    test.setTimeout(5 * REST_FRAME_TIMEOUT)
    await open(page)
    await values(page, 'nodal', uniform(750))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await mode(page, 'volume')
    const through = await crossings(page, L, 0)
    for (const alpha of [0.25, 0.5, 1]) {
      await opacity(page, alpha)
      expect(worst(await shot(page), through, 750, alpha), String(alpha)).toBeLessThanOrEqual(2)
    }
    await opacity(page, 0)
    const png = await shot(page)
    for (const [x, y] of grid(10)) expect(rgb(png, x, y)).toEqual([...BACKGROUND])
  })

  test('missing values are clear', async ({ page }) => {
    await open(page)
    // missing above z = 300: the tetrahedra of the layers above it are missing
    await values(
      page,
      'nodal',
      nodal((p) => (p[2] > 300 ? NaN : 1000)),
    )
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    expect(worst(await shot(page), await crossings(page, 300, 0), 1000, 1)).toBeLessThanOrEqual(2)
  })

  test('the cloud fades out over the voxel at the border of the missing', async ({ page }) => {
    // a grid of 8^3 voxels of 75 um: their centres at 37.5 + 75 k
    const budget = TARGET_MARGIN + 8 * 8 ** 3
    expect(gridFor(BOX, N, budget, 1)).toEqual([8, 8, 8])
    await open(page, url, `?volumeBudget=${String(budget)}`)
    // missing above z = 300: the voxels of centres at z >= 337.5 are missing, those up to 262.5
    // not; between them a sample takes the voxels below alone, its density scaled by their
    // weights, from 1 at 262.5 to 0 at 337.5: as much cloud as up to 300, the border
    await values(
      page,
      'nodal',
      nodal((p) => (p[2] > 300 ? NaN : 1000)),
    )
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    const through = await crossings(page, 300, 0)
    expect(through.length).toBeGreaterThan(150)
    // within half a step of 37.5 um of the sums of the samples
    const png = await shot(page)
    for (const { px, length } of through) {
      const [a, b] = [cloud(1000, 1, length - 18.75), cloud(1000, 1, length + 18.75)]
      rgb(png, px[0], px[1]).forEach((c, k) => {
        const [lo, hi] = [Math.min(a[k] ?? 0, b[k] ?? 0), Math.max(a[k] ?? 0, b[k] ?? 0)]
        expect(c, String(px)).toBeGreaterThanOrEqual(lo - 2)
        expect(c, String(px)).toBeLessThanOrEqual(hi + 2)
      })
    }
  })

  test('the cloud is as dense on the grid of two panels', async ({ page }) => {
    // a budget which holds the floor's grid for one panel but not for two
    const budget = TARGET_MARGIN + 12 * 6_000_000
    expect(gridFor(BOX, N, budget, 1)).toEqual([203, 203, 203])
    expect(gridFor(BOX, N, budget, 2)[0]).toBeLessThan(203)
    await open(page, url, `?volumeBudget=${String(budget)}`)
    await values(page, 'nodal', nodal(fxyz))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, defaultOrbit(BOX, 800 / 600))
    await opacity(page, 1)
    await mode(page, 'volume')
    const alone = await shot(page)
    // a second panel: a grid of fewer voxels for both, the first drawn again on it
    await page.evaluate(
      (v) => window.harness3d.second(v),
      nodal((p) => p[2]),
    )
    await page.evaluate(() => window.harness3d.draw())
    const shared = await shot(page)
    let [worstPixel, inkAlone, inkShared, drawn] = [0, 0, 0, 0]
    for (const [x, y] of grid(5)) {
      const [a, b] = [rgb(alone, x, y), rgb(shared, x, y)]
      worstPixel = Math.max(worstPixel, diff(a, b))
      inkAlone += diff(a, BACKGROUND)
      inkShared += diff(b, BACKGROUND)
      if (!isBackground(a)) drawn++
    }
    expect(drawn).toBeGreaterThan(5000)
    // a linear field is its trilinear interpolation on any grid: the steps alone differ
    expect(worstPixel).toBeLessThanOrEqual(2)
    expect(Math.abs(inkShared - inkAlone) / inkAlone).toBeLessThan(0.002)
    await page.evaluate(() => window.harness3d.second(undefined))
  })

  test('a pick lands where the cloud reaches half its opacity, else where it enters', async ({
    page,
  }) => {
    await open(page)
    await values(page, 'nodal', uniform(1000))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await mode(page, 'volume')
    const centre: [number, number] = [400.5, 300.5]
    const reach = pixelUm(DISTANCE - L / 2)
    // half way after ln 2 / DENSITY down from the top
    await opacity(page, 1)
    const half = L - Math.log(2) / DENSITY
    const at = await pick(page, centre)
    // within a step (half a voxel) and a pixel
    const voxel = L / gridFor(BOX, N, VOLUME_BUDGET, 1)[0]
    expect(Math.abs((at?.[2] ?? NaN) - half)).toBeLessThanOrEqual(voxel / 2 + reach)
    // too thin a cloud to reach it: on the top, where the ray enters the box
    await opacity(page, 0.1)
    expect(Math.abs(((await pick(page, centre))?.[2] ?? NaN) - L)).toBeLessThanOrEqual(reach)
    // the clip seen from the side it removes: exactly on the plane, on the cut face
    await clip(page, { axis: 2, position: 300 }, ON)
    expect((await pick(page, centre))?.[2]).toBeCloseTo(300, 6)
    // off the mesh: none
    expect(await pick(page, [5.5, 5.5])).toBeUndefined()
  })

  test('cell values are averaged to the vertices for the volume', async ({ page }) => {
    await open(page)
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, defaultOrbit(BOX, 800 / 600))
    await opacity(page, 1)
    await mode(page, 'volume')
    const cells = element(fxyz)
    await values(page, 'nodal', Array.from(vertexAverage(MESH, Float64Array.from(cells))))
    const averaged = await shot(page)
    await values(page, 'element', cells)
    const png = await shot(page)
    let worstPixel = 0
    let drawn = 0
    for (const [x, y] of grid(7)) {
      worstPixel = Math.max(worstPixel, diff(rgb(png, x, y), rgb(averaged, x, y)))
      if (!isBackground(rgb(png, x, y))) drawn++
    }
    expect(drawn).toBeGreaterThan(1000)
    // the GPU's average in f32, the CPU's in f64
    expect(worstPixel).toBeLessThanOrEqual(1)
  })

  /** The grids of the volume now and made so far (shared-volume.ts `volumeStats`). */
  function volumeStats(page: Page): Promise<{ made: number; grids: number }> {
    return page.evaluate(async () => {
      const path = '/src/gpu3d/shared-volume.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/shared-volume')
      const stats = module.volumeStats()
      return { made: stats.made, grids: stats.grids.length }
    })
  }

  test('a lost device: the cloud drawn again on one grid of the new device', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fxyz))
    await clip(page, { axis: 2, position: 300 }, ON)
    await look(page, defaultOrbit(BOX, 800 / 600))
    await opacity(page, 1)
    await mode(page, 'volume')
    const before = await shot(page)
    const { made } = await volumeStats(page)
    expect(await volumeStats(page)).toEqual({ made, grids: 1 })
    await page.evaluate(async () => {
      const restored = window.harness3d.restored()
      window.harness3d.loseDevice()
      await restored
      await window.harness3d.draw()
    })
    // a grid made on the new device, the old one gone with it: one grid in all, the same cloud
    expect(await volumeStats(page)).toEqual({ made: made + 1, grids: 1 })
    const after = await shot(page)
    let [worstPixel, drawn] = [0, 0]
    for (const [x, y] of grid(7)) {
      worstPixel = Math.max(worstPixel, diff(rgb(after, x, y), rgb(before, x, y)))
      if (!isBackground(rgb(after, x, y))) drawn++
    }
    expect(drawn).toBeGreaterThan(1000)
    expect(worstPixel).toBe(0)
  })

  test('the volume makes the lines it draws alone', async ({ page }) => {
    await open(page)
    await values(page, 'nodal', nodal(fxyz))
    await clip(page, { axis: 2, position: 300 }, ON)
    await lines(page, true, [])
    await mode(page, 'volume')
    const before = await page.evaluate(() => window.harness3d.lineGroups())
    await page.evaluate(async () => {
      const restored = window.harness3d.restored()
      window.harness3d.loseDevice()
      await restored
      await window.harness3d.draw()
    })
    // the boundary's features alone, one bind group: not the cut's edges, which it does not draw
    expect((await page.evaluate(() => window.harness3d.lineGroups())) - before).toBe(1)
  })

  test('a grid the GPU refuses draws no cloud and says why', async ({ page }) => {
    // a budget below the frames' margin: no grid to be had
    await open(page, url, `?volumeBudget=${String(TARGET_MARGIN / 2)}`)
    await values(page, 'nodal', uniform(1000))
    await clip(page, { axis: 2, position: L / 2 }, OFF)
    await look(page, DOWN)
    await opacity(page, 1)
    await mode(page, 'volume')
    const notice = () => page.evaluate(() => window.harness3d.notice().text)
    await expect.poll(notice).toMatch(/^The volume cannot be drawn: a budget of \d+ bytes /)
    // new values (another time) are drawn, without the cloud, and picked on the surface
    await values(page, 'nodal', uniform(500))
    const png = await shot(page)
    for (const [x, y] of grid(10)) expect(rgb(png, x, y)).toEqual([...BACKGROUND])
    expect(Math.abs(((await pick(page, [400.5, 300.5]))?.[2] ?? NaN) - L)).toBeLessThanOrEqual(
      pixelUm(DISTANCE - L / 2),
    )
    expect(await notice()).toMatch(/^The volume cannot be drawn/)
    // another mode says nothing of it
    await mode(page, 'cutaway')
    expect(await notice()).toBe('')
  })
})
