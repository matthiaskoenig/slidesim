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
import { BOX3D_SIDE, box3dMesh, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import type { ValueKind } from '../src/gpu/renderer'
import { HEADLIGHT } from '../src/gpu/style'
import { defaultOrbit, type Orbit, type Vec3 } from '../src/gpu3d/orbit'
import type { Clip } from '../src/gpu3d/renderer3d'
import { box3, type Axis, type SlicePlane } from '../src/slice/plane'
import { planeAxes, sliceTets } from '../src/slice/slice'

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

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-e2e-3d-'))
  await fixtureBox3d(join(dir, 'box'), { n: BOX_N, times: [0], written: 1 })
  server = await serve(dir)
  url = `${server.url}box/result.zarr`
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

async function open(page: Page): Promise<void> {
  await page.goto('/e2e/harness/render3d.html')
  await page.waitForFunction(() => 'harness3d' in window)
  const box = await page.evaluate((u) => window.harness3d.open(u), url)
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

/** The clip plane and its state, drawn; the `sliced` events of the renderer so far. */
function clip(page: Page, plane: SlicePlane, state: Clip): Promise<number> {
  return page.evaluate(([p, c]) => window.harness3d.clip(p, c), [plane, state] as const)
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
    // the boundary face in the plane is clipped: only the cut face draws there, the same in every
    // frame (no z-fighting)
    await clip(page, face, ON)
    const first = await shot(page)
    await page.evaluate(() => window.harness3d.draw())
    const second = await shot(page)
    expect(Buffer.compare(first.data, second.data)).toBe(0)
    // and it is the face the surface shows unclipped (a face facing the camera: cos 1)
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
