// The pressure lines on the GPU (src/gpu3d/contour-pass.ts, shaders/contour.wgsl) against the
// CPU reference (contours.ts `marchTriangles`, on the CPU slice of slice.ts and the boundary of
// boundary.ts, in f64) in Chromium with WebGPU (SwiftShader, as CI): on the Kuhn box of the 3D
// fixture, plain and turned, at planes through vertices and between them, on every axis. A linear
// pressure gives straight lines at the exact positions of their levels (every end of every segment
// on its level), each level's lines as long as the reference's, on the cut and on the surface; a
// pressure constant over a region (a wall's) gives no line in it, also with a level on its value
// (one line, along its border); the buffers hold every segment asked for; a frame on the same
// slice extracts nothing again, the surface's lines are extracted once.
//
// And in the viewer (the shell on the fixture stores of flow.spec.ts): the checkbox "Pressure
// lines" in the Lines group of the 3D view of a result with a perfusion, in the address as
// `plines=1`, the legend's spacing; on the cut face seen from above, the lines where the levels
// of the fixture's linear pressure lie and nowhere else, the picture as before once they are off;
// drawn in the iso and the volume mode; none over a region of a constant pressure; a turn of the
// view extracts nothing, a move of the clip the cut's lines; a store without a perfusion as
// before. The review screenshots at 1280 and 390 px, light and dark.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test, type Page, type TestInfo } from '@playwright/test'
import { PNG } from 'pngjs'
import { BOX3D_SIDE, box3dMesh, fixtureBox3d, flowPressure } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { surfaceOf } from '../src/gpu3d/boundary'
import { widestTetSpan } from '../src/gpu3d/contour-bounds'
import { parseOrbit, project, type Orbit } from '../src/gpu3d/orbit'
import { CONTOUR_TOL, contourLevels, marchTriangles } from '../src/flow/pressure-levels'
import { sliceTets, sliceValues, planeAxes } from '../src/slice/slice'
import type { LinesRead } from './harness/contours'

const L = BOX3D_SIDE

interface Box {
  vertices: Float64Array
  cells: Uint32Array
}

let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    // a warning too: the shaders compile without one (Chromium logs a WGSL warning as one)
    if (message.type() === 'error' || message.type() === 'warning') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

/** The values of `p` at the vertices of `box`. */
function field(box: Box, p: (x: number, y: number, z: number) => number): Float64Array {
  return Float64Array.from({ length: box.vertices.length / 3 }, (_, v) => {
    const [x = 0, y = 0, z = 0] = box.vertices.subarray(3 * v, 3 * v + 3)
    return p(x, y, z)
  })
}

async function load(page: Page, box: Box, pressure: Float64Array, levels: number[]) {
  await page.goto('/e2e/harness/contours.html')
  await page.waitForFunction(() => 'contours' in window)
  const plain = { vertices: [...box.vertices], cells: [...box.cells] }
  await page.evaluate(([m, p, l]) => window.contours.load(m, p, l), [
    plain,
    [...pressure],
    levels,
  ] as const)
}

function slice(page: Page, axis: 0 | 1 | 2, position: number): Promise<LinesRead> {
  return page.evaluate(([a, p]) => window.contours.slice(a, p), [axis, position] as const)
}

/** The point of the plane `x[axis] = position` at its in-plane coordinates `uw` (`planeAxes`). */
function onPlane(
  axis: 0 | 1 | 2,
  position: number,
  uw: readonly number[],
): [number, number, number] {
  const x: [number, number, number] = [0, 0, 0]
  const [u, w] = planeAxes(axis)
  x[axis] = position
  x[u] = uw[0] ?? NaN
  x[w] = uw[1] ?? NaN
  return x
}

/**
 * The segments `[k, 2 dim]` by level: for each, its length, and the largest distance of an end's
 * value from the level (`value` of an end's coordinates).
 */
function byLevel(
  segments: ArrayLike<number>,
  dim: number,
  levels: readonly number[],
  value: (end: number[]) => number,
): { length: number[]; off: number; count: number } {
  const length = levels.map(() => 0)
  let off = 0
  const k = segments.length / (2 * dim)
  for (let s = 0; s < k; s++) {
    const ends = [0, 1].map((e) =>
      Array.from({ length: dim }, (_, c) => segments[2 * dim * s + dim * e + c] ?? NaN),
    )
    const values = ends.map(value)
    const mid = ((values[0] ?? NaN) + (values[1] ?? NaN)) / 2
    const level = levels.reduce(
      (best, l, i) => (Math.abs(l - mid) < Math.abs((levels[best] ?? NaN) - mid) ? i : best),
      0,
    )
    for (const v of values) off = Math.max(off, Math.abs(v - (levels[level] ?? NaN)))
    const [a = [], b = []] = ends
    length[level] = (length[level] ?? 0) + Math.hypot(...a.map((x, c) => x - (b[c] ?? NaN)))
  }
  return { length, off, count: k }
}

/** The reference's lines of the cut of `box` by `x[axis] = position`, `[k, 4]` in-plane um. */
function cpuCut(
  box: Box,
  pressure: Float64Array,
  levels: number[],
  axis: 0 | 1 | 2,
  position: number,
): Float64Array {
  const s = sliceTets(box.vertices, box.cells, axis, position)
  const span = spanOf(pressure)
  return marchTriangles(
    s.points,
    2,
    s.triangles,
    sliceValues(s, pressure),
    levels,
    CONTOUR_TOL * span,
  ).segments
}

/** The reference's lines of the boundary of `box`, `[k, 6]` um. */
function cpuSurface(box: Box, pressure: Float64Array, levels: number[]): Float64Array {
  const surface = surfaceOf({ ...box, facets: [] })
  const triangles = surface.triangles.subarray(0, 3 * surface.boundary)
  const tol = CONTOUR_TOL * spanOf(pressure)
  return marchTriangles(box.vertices, 3, triangles, pressure, levels, tol).segments
}

function spanOf(values: Float64Array): number {
  return Math.max(...values) - Math.min(...values)
}

/** Each level's length alike (relative to the longest), within `tol`. */
function expectLengths(gpu: number[], cpu: number[], tol: number): void {
  const most = Math.max(...cpu, 1)
  expect(gpu.length).toBe(cpu.length)
  gpu.forEach((length, k) => {
    expect(Math.abs(length - (cpu[k] ?? NaN)) / most, `level ${String(k)}`).toBeLessThan(tol)
  })
}

/** f32 positions relative to the centre (300 um): a few 1e-5 um; the values about 1e-4 Pa. */
const OFF_PA = 0.01
const LENGTH_TOL = 1e-5

for (const [name, box] of [
  ['the box', box3dMesh(5)],
  ['the turned box', box3dMesh(5, 5, 0.3)],
] as const) {
  test(`a linear pressure: straight lines at their levels, as the reference's, on ${name}`, async ({
    page,
  }) => {
    const p = (x: number, y: number, z: number) => flowPressure(x, y, z)
    const pressure = field(box, p)
    const { levels, step } = contourLevels(pressure) ?? { levels: [], step: 0 }
    expect(levels.length).toBeGreaterThanOrEqual(5)
    expect(step).toBeGreaterThan(0)
    await load(page, box, pressure, levels)
    let first = true
    // through vertices (0, 120, 600 on z), between them, on every axis
    for (const [axis, position] of [
      [2, 0],
      [2, 120],
      [2, 301.7],
      [2, L],
      [0, 233.3],
      [1, 360],
    ] as const) {
      const read = await slice(page, axis, position)
      const at = `${'xyz'[axis] ?? ''} = ${String(position)}`
      expect(read.slots, at).toBeGreaterThan(0)
      // every segment asked for is drawn
      expect(read.asked.cut, at).toBe(read.cut.length / 4)
      const cut = byLevel(read.cut, 2, levels, (uw) => p(...onPlane(axis, position, uw)))
      expect(cut.off, at).toBeLessThan(OFF_PA)
      const ref = byLevel(cpuCut(box, pressure, levels, axis, position), 2, levels, (uw) =>
        p(...onPlane(axis, position, uw)),
      )
      expect(ref.off, at).toBeLessThan(1e-9)
      expect(cut.count, at).toBeGreaterThan(0)
      expectLengths(cut.length, ref.length, LENGTH_TOL)
      if (first) {
        first = false
        expect(read.asked.surface).toBe(read.surface.length / 6)
        const surface = byLevel(read.surface, 3, levels, ([x = 0, y = 0, z = 0]) => p(x, y, z))
        expect(surface.off).toBeLessThan(OFF_PA)
        const sref = byLevel(
          cpuSurface(box, pressure, levels),
          3,
          levels,
          ([x = 0, y = 0, z = 0]) => p(x, y, z),
        )
        expectLengths(surface.length, sref.length, LENGTH_TOL)
        // every level crosses the box: a closed loop round it on the surface
        for (const length of surface.length) expect(length).toBeGreaterThan(0)
      }
    }
  })
}

test('evenly spaced levels of a linear pressure: lines a step over the gradient apart', async ({
  page,
}) => {
  const box = box3dMesh(4)
  // along x only: the lines of a cut by z are the lines x = (level - 100) / 2
  const pressure = field(box, (x) => 100 + 2 * x)
  const { levels, step } = contourLevels(pressure) ?? { levels: [], step: 0 }
  expect(step).toBe(100)
  await load(page, box, pressure, levels)
  const read = await slice(page, 2, 187.5)
  const xs = new Set<number>()
  for (let s = 0; s < read.cut.length / 4; s++) {
    const [ax = 0, ay = 0, bx = 0, by = 0] = read.cut.slice(4 * s, 4 * s + 4)
    // straight: along y
    expect(Math.abs(ax - bx)).toBeLessThan(1e-3)
    expect(ay).not.toBe(by)
    xs.add(Math.round(ax * 100) / 100)
  }
  // a line every 50 um, at the exact positions
  expect([...xs].sort((a, b) => a - b)).toEqual(levels.map((level) => (level - 100) / 2))
  const cut = byLevel(read.cut, 2, levels, ([x = 0]) => 100 + 2 * x)
  for (const length of cut.length) expect(length).toBeCloseTo(L, 2)
})

test('a pressure constant over a region: no line in it, one along its border on a level', async ({
  page,
}) => {
  const box = box3dMesh(6)
  // a wall's region at 300 Pa for x <= 200 and one at 700 Pa for x >= 400, a slope between
  const p = (x: number) => Math.min(Math.max(300 + 2 * (x - 200), 300), 700)
  const pressure = field(box, (x) => p(x))
  const { levels } = contourLevels(pressure) ?? { levels: [] }
  expect(Math.min(...levels)).toBeGreaterThan(300)
  expect(Math.max(...levels)).toBeLessThan(700)
  await load(page, box, pressure, levels)
  for (const [axis, position] of [
    [2, 300],
    [1, 100],
  ] as const) {
    const read = await slice(page, axis, position)
    // no end of a segment inside the constant regions
    for (let s = 0; s < read.cut.length / 2; s++) {
      const x = onPlane(axis, position, read.cut.slice(2 * s, 2 * s + 2))[0]
      expect(x).toBeGreaterThan(200)
      expect(x).toBeLessThan(400)
    }
    for (let s = 0; s < read.surface.length / 3; s++) {
      const x = read.surface[3 * s] ?? NaN
      expect(x).toBeGreaterThan(200)
      expect(x).toBeLessThan(400)
    }
    // as many segments as the reference's: none of a degenerate triangle
    const ref = cpuCut(box, pressure, levels, axis, position)
    expect(read.cut.length / 4).toBe(ref.length / 4)
    expect(read.cut.length).toBeGreaterThan(0)
  }
  // a level on the constant regions' values: one line along each border of a region (an edge on
  // the level drawn once), not one per triangle, none inside it
  const onWalls = [300, 500, 700]
  await load(page, box, pressure, onWalls)
  const read = await slice(page, 2, 300)
  const cut = byLevel(read.cut, 2, onWalls, ([x = 0]) => p(x))
  // x = 200 (the border of the region at 300 Pa), x = 300 (500 Pa) and x = 400 (the border of
  // the region at 700 Pa, beside values below it) across the box
  expect(cut.off).toBeLessThan(OFF_PA)
  for (const length of cut.length) expect(length).toBeCloseTo(L, 2)
  const surface = byLevel(read.surface, 3, onWalls, ([x = 0]) => p(x))
  const sref = byLevel(cpuSurface(box, pressure, onWalls), 3, onWalls, ([x = 0]) => p(x))
  expectLengths(surface.length, sref.length, LENGTH_TOL)
  // round the box, on its four faces across x: 4 L, each edge once (the reference's count)
  for (const length of surface.length) expect(length).toBeCloseTo(4 * L, 1)
  expect(read.surface.length / 6).toBe(cpuSurface(box, pressure, onWalls).length / 6)
})

/** The P1 value of `pressure` at `x` in tetrahedron `c` of `box` (barycentric, f64). */
function p1At(box: Box, pressure: Float64Array, c: number, x: readonly number[]): number {
  const v = [0, 1, 2, 3].map((k) => box.cells[4 * c + k] ?? 0)
  const at = (i: number) => [0, 1, 2].map((a) => box.vertices[3 * (v[i] ?? 0) + a] ?? 0)
  const [a = [], b = [], d = [], e = []] = [0, 1, 2, 3].map(at)
  const sub = (p: number[], q: number[]) => p.map((u, k) => u - (q[k] ?? 0))
  const det = (p: number[], q: number[], r: number[]) =>
    (p[0] ?? 0) * ((q[1] ?? 0) * (r[2] ?? 0) - (q[2] ?? 0) * (r[1] ?? 0)) -
    (p[1] ?? 0) * ((q[0] ?? 0) * (r[2] ?? 0) - (q[2] ?? 0) * (r[0] ?? 0)) +
    (p[2] ?? 0) * ((q[0] ?? 0) * (r[1] ?? 0) - (q[1] ?? 0) * (r[0] ?? 0))
  const [ab, ad, ae, ax] = [sub(b, a), sub(d, a), sub(e, a), sub([...x], a)]
  const whole = det(ab, ad, ae)
  const l1 = det(ax, ad, ae) / whole
  const l2 = det(ab, ax, ae) / whole
  const l3 = det(ab, ad, ax) / whole
  const f = v.map((i) => pressure[i] ?? NaN)
  return (
    (1 - l1 - l2 - l3) * (f[0] ?? NaN) +
    l1 * (f[1] ?? NaN) +
    l2 * (f[2] ?? NaN) +
    l3 * (f[3] ?? NaN)
  )
}

test('a curved pressure: as many segments as the reference, level by level', async ({ page }) => {
  const box = box3dMesh(6, 6, 0.2)
  const p = (x: number, y: number, z: number) =>
    1000 + 300 * Math.sin(x / 97) + 200 * Math.cos(y / 71) + 0.3 * z * Math.sin(z / 150)
  const pressure = field(box, p)
  const { levels } = contourLevels(pressure) ?? { levels: [] }
  expect(levels.length).toBeGreaterThanOrEqual(5)
  const tol = CONTOUR_TOL * spanOf(pressure)
  const surface = surfaceOf({ ...box, facets: [] })
  const boundary = surface.triangles.subarray(0, 3 * surface.boundary)
  // the widest span over a tetrahedron, by the GPU, which sizes the cut's buffers
  await load(page, box, pressure, levels)
  const widest = await page.evaluate(() => window.contours.widest())
  expect(widest).toBeCloseTo(widestTetSpan(box.cells, pressure), 3)
  // a level at a time: the GPU's segments of each counted against the reference's
  for (const level of levels) {
    await load(page, box, pressure, [level])
    for (const [axis, position] of [
      [2, 233.3],
      [0, 301.7],
    ] as const) {
      const read = await slice(page, axis, position)
      const at = `level ${String(level)}, ${'xyz'[axis] ?? ''} = ${String(position)}`
      // the reference on the GPU's own slots (their triangles, the P1 values at their points)
      const values = Float64Array.from({ length: 4 * read.slots }, (_, k) => {
        const uw = read.points.slice(2 * k, 2 * k + 2)
        return p1At(box, pressure, read.tets[Math.floor(k / 4)] ?? 0, onPlane(axis, position, uw))
      })
      const triangles = Uint32Array.from({ length: 6 * read.slots }, (_, k) => {
        const s = Math.floor(k / 6)
        return 4 * s + ([0, 1, 2, 0, 2, 3][k % 6] ?? 0)
      })
      const ref = marchTriangles(Float64Array.from(read.points), 2, triangles, values, [level], tol)
      expect(read.cut.length / 4, at).toBe(ref.level.length)
      const gpu = byLevel(read.cut, 2, [level], (uw) => p(...onPlane(axis, position, uw)))
      const cpu = byLevel(ref.segments, 2, [level], (uw) => p(...onPlane(axis, position, uw)))
      expectLengths(gpu.length, cpu.length, LENGTH_TOL)
      if (axis === 2) {
        const sref = marchTriangles(box.vertices, 3, boundary, pressure, [level], tol)
        expect(read.surface.length / 6, `level ${String(level)} on the surface`).toBe(
          sref.level.length,
        )
      }
    }
  }
})

test('the lines are extracted again for a new slice only, the surface once', async ({ page }) => {
  const box = box3dMesh(4)
  const pressure = field(box, (x, y, z) => flowPressure(x, y, z))
  const { levels } = contourLevels(pressure) ?? { levels: [] }
  await load(page, box, pressure, levels)
  const before = await page.evaluate(() => window.contours.extractions())
  const first = await slice(page, 2, 222)
  const again = await slice(page, 2, 222)
  expect(again.cut).toEqual(first.cut)
  const after = await page.evaluate(() => window.contours.extractions())
  expect(after.cut - before.cut).toBe(1)
  expect(after.surface - before.surface).toBe(1)
  await slice(page, 2, 333)
  const moved = await page.evaluate(() => window.contours.extractions())
  expect(moved.cut - before.cut).toBe(2)
  expect(moved.surface - before.surface).toBe(1)
})

test('a read of a lost device bounds the cut by the whole span; a new device reads its own', async ({
  page,
}) => {
  const box = box3dMesh(4)
  const pressure = field(box, (x, y, z) => flowPressure(x, y, z))
  const { levels } = contourLevels(pressure) ?? { levels: [] }
  await page.goto('/e2e/harness/contours.html')
  await page.waitForFunction(() => 'contours' in window)
  const plain = { vertices: [...box.vertices], cells: [...box.cells] }
  const [lost, again] = await page.evaluate(([m, p, l]) => window.contours.widestOfTwo(m, p, l), [
    plain,
    [...pressure],
    levels,
  ] as const)
  // the worst case, every level in every slot: the whole span of the pressure
  expect(lost).toBe(Math.max(...pressure) - Math.min(...pressure))
  // the same mesh and field on another device: not the lost one's failed read
  expect(again).toBeCloseTo(widestTetSpan(box.cells, pressure), 3)
  expect(again).toBeLessThan(lost ?? 0)
})

test.describe('in the viewer', () => {
  const N = 8
  const TIMES = [0, 60]
  const FROM_ABOVE = '300,300,300,-90,89.4,2400'
  const CANVAS3D = '.mesh-view3d canvas'
  const SCENE = '3d:z:300:below'
  /** The fixture's pressure with a region of 300 Pa (x <= 200) and one of 700 Pa (x >= 400). */
  const walls = (x: number) => Math.min(Math.max(300 + 2 * (x - 200), 300), 700)
  let dir: string
  let server: Served
  let boxUrl: string
  let plainUrl: string
  let wallsUrl: string

  test.beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-contours-'))
    const box = { n: N, times: TIMES, written: TIMES.length }
    await fixtureBox3d(join(dir, 'box'), { ...box, flow: true })
    await fixtureBox3d(join(dir, 'plain'), box)
    await fixtureBox3d(join(dir, 'walls'), { ...box, flow: true, pressure: (x) => walls(x) })
    server = await serve(dir)
    boxUrl = `${server.url}box/result.zarr`
    plainUrl = `${server.url}plain/result.zarr`
    wallsUrl = `${server.url}walls/result.zarr`
  })

  test.afterAll(async () => {
    await server.close()
    await rm(dir, { recursive: true, force: true })
  })

  /** Opens the app on `store` with `query`, and waits for the panel of S on `scene`. */
  async function open(
    page: Page,
    store: string,
    query: string,
    scene = SCENE,
    frame = 'field:S@0',
  ): Promise<void> {
    await page.goto(`/?result=${encodeURIComponent(store)}${query}`)
    await expect(page.locator('.viewer')).toHaveAttribute('data-state', 'ready')
    await drawn(page, scene, 20_000, frame)
  }

  async function drawn(
    page: Page,
    scene = SCENE,
    timeout?: number,
    frame = 'field:S@0',
  ): Promise<void> {
    const viewer = page.locator('.viewer')
    const options = timeout === undefined ? {} : { timeout }
    await expect(viewer).toHaveAttribute('data-drawn', frame, options)
    await expect(viewer).toHaveAttribute('data-drawn-slice', scene, options)
    await expect(viewer).toHaveAttribute('data-busy', 'false', options)
  }

  /** Waits for a frame of the pressure lines `on`. */
  async function plines(page: Page, on: boolean): Promise<void> {
    await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-plines', on ? 'on' : 'off')
    await drawn(page)
  }

  async function shot(page: Page): Promise<PNG> {
    const canvas = page.locator(CANVAS3D).first()
    return PNG.sync.read(await canvas.screenshot({ animations: 'disabled' }))
  }

  /** The pixels (x, y of the canvas, CSS px) where `a` and `b` differ. */
  function differing(a: PNG, b: PNG): [number, number][] {
    expect([a.width, a.height]).toEqual([b.width, b.height])
    const out: [number, number][] = []
    for (let y = 0; y < a.height; y++) {
      for (let x = 0; x < a.width; x++) {
        const k = 4 * (x + a.width * y)
        if ([0, 1, 2].some((c) => a.data[k + c] !== b.data[k + c])) out.push([x, y])
      }
    }
    return out
  }

  const checkbox = (page: Page) => page.getByRole('checkbox', { name: 'Pressure lines' })

  /** The canvas px of `um` seen through `cam`. */
  async function canvasPx(page: Page, cam: string, um: [number, number, number]) {
    const rect = await page.locator(CANVAS3D).first().boundingBox()
    if (!rect) throw new Error('no canvas')
    const orbit: Orbit | undefined = parseOrbit(cam)
    if (!orbit) throw new Error('no camera')
    const q = project(orbit, rect.width / rect.height, um)
    if (!q) throw new Error('behind the eye')
    return [((q[0] + 1) / 2) * rect.width, ((1 - q[1]) / 2) * rect.height] as const
  }

  /** The distance of `p` from the segment `a` `b`. */
  function distance(p: readonly number[], a: readonly number[], b: readonly number[]): number {
    const [px = 0, py = 0] = p
    const [ax = 0, ay = 0] = a
    const [bx = 0, by = 0] = b
    const [dx, dy] = [bx - ax, by - ay]
    const t = Math.min(Math.max(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1), 0), 1)
    return Math.hypot(px - ax - t * dx, py - ay - t * dy)
  }

  /**
   * The lines of the levels of the fixture's pressure on the cut face z = `z`, um: where
   * 1.5 x - 0.75 y = 2000 - 0.5 z - level crosses the square `[0, L]^2`.
   */
  function cutLines(levels: readonly number[], z: number): [number, number, number][][] {
    return levels.flatMap((level) => {
      const c = 2000 - 0.5 * z - level
      const ends = [
        ...[0, L].map((y): [number, number] => [(c + 0.75 * y) / 1.5, y]),
        ...[0, L].map((x): [number, number] => [x, (1.5 * x - c) / 0.75]),
      ].filter(([x, y]) => x >= -1e-9 && x <= L + 1e-9 && y >= -1e-9 && y <= L + 1e-9)
      const [a, b] = ends
      return a && b
        ? [[[...a, z] as [number, number, number], [...b, z] as [number, number, number]]]
        : []
    })
  }

  test('the checkbox of a result with a perfusion, in the address; off, the picture as before', async ({
    page,
  }) => {
    await open(page, boxUrl, `&view=3d&cam=${FROM_ABOVE}`)
    await expect(checkbox(page)).not.toBeChecked()
    await plines(page, false)
    const off = await shot(page)
    await checkbox(page).check()
    await expect(page).toHaveURL(/[?&]plines=1(&|$)/)
    await plines(page, true)
    // the legend: the levels 1000 to 2400 Pa of the fixture's 800 to 2450 Pa, 200 Pa apart
    const legend = page.locator('.pressure-lines')
    await expect(legend).toHaveText('Pressure lines every 200 Pa')
    await expect(legend).toHaveAttribute('data-step', '200')
    const on = await shot(page)
    const changed = differing(off, on)
    expect(changed.length).toBeGreaterThan(500)
    // where the lines of the levels cross the cut face (z = 300), and nowhere else; the box's
    // sides, seen edge-on from above, hold the surface's lines (its outline)
    const levels = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400]
    const lines = await Promise.all(
      cutLines(levels, 300).map(async ([a, b]) =>
        Promise.all([
          canvasPx(page, FROM_ABOVE, a ?? [0, 0, 0]),
          canvasPx(page, FROM_ABOVE, b ?? [0, 0, 0]),
        ]),
      ),
    )
    expect(lines.length).toBe(7)
    const corners = await Promise.all(
      [
        [0, 0],
        [L, 0],
        [L, L],
        [0, L],
      ].map(([x = 0, y = 0]) => canvasPx(page, FROM_ABOVE, [x, y, 300])),
    )
    const outline = corners.map((c, k) => [c, corners[(k + 1) % 4] ?? c] as const)
    let far = 0
    for (const p of changed) {
      // the pixel's centre
      const c = [p[0] + 0.5, p[1] + 0.5]
      const near = Math.min(...[...lines, ...outline].map(([a, b]) => distance(c, a, b)))
      if (near > 3) far++
    }
    expect(far).toBe(0)
    // each line drawn: a pixel near its middle changed
    for (const [a, b] of lines) {
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
      expect(changed.some((p) => distance([p[0] + 0.5, p[1] + 0.5], mid, mid) < 2)).toBe(true)
    }
    await checkbox(page).uncheck()
    // off: `0` in the address (flow-view.ts)
    await expect(page).toHaveURL(/[?&]plines=0(&|$)/)
    await plines(page, false)
    await expect(legend).toHaveCount(0)
    expect(differing(off, await shot(page))).toEqual([])
    // the 2D slice has the same checkbox, still off (its lines: flow2d.spec.ts)
    await page.getByRole('radio', { name: '2D slice' }).click()
    await expect(checkbox(page)).not.toBeChecked()
  })

  for (const mode of ['cutaway', 'iso', 'volume'] as const) {
    test(`plines=1 draws them in the ${mode} mode, on the surface and the cut`, async ({
      page,
    }) => {
      test.setTimeout(120_000)
      const query = `&view=3d&mode=${mode}`
      await open(page, boxUrl, query)
      await plines(page, false)
      const off = await shot(page)
      await open(page, boxUrl, `${query}&plines=1`)
      await expect(checkbox(page)).toBeChecked()
      await plines(page, true)
      const on = await shot(page)
      expect(differing(off, on).length).toBeGreaterThan(300)
    })
  }

  test('a store without a perfusion: no checkbox, plines=1 changes nothing', async ({ page }) => {
    await open(page, plainUrl, `&view=3d&cam=${FROM_ABOVE}`)
    const before = await shot(page)
    await open(page, plainUrl, `&view=3d&cam=${FROM_ABOVE}&plines=1`)
    await expect(checkbox(page)).toHaveCount(0)
    await expect(page.locator('.pressure-lines')).toHaveCount(0)
    await plines(page, false)
    expect(differing(before, await shot(page))).toEqual([])
  })

  test('a pressure constant over a region: no line over it', async ({ page }) => {
    await open(page, wallsUrl, `&view=3d&cam=${FROM_ABOVE}`)
    const off = await shot(page)
    await open(page, wallsUrl, `&view=3d&cam=${FROM_ABOVE}&plines=1`)
    await plines(page, true)
    // 350 to 650 Pa, 50 apart: on the slope 225 <= x <= 375 only
    await expect(page.locator('.pressure-lines')).toHaveAttribute('data-step', '50')
    const changed = differing(off, await shot(page))
    expect(changed.length).toBeGreaterThan(300)
    const [x200] = await canvasPx(page, FROM_ABOVE, [200, 300, 300])
    const [x400] = await canvasPx(page, FROM_ABOVE, [400, 300, 300])
    const [x0] = await canvasPx(page, FROM_ABOVE, [0, 300, 300])
    const [xL] = await canvasPx(page, FROM_ABOVE, [L, 300, 300])
    // x grows to the right seen from above: nothing changed over the regions of 300 and 700 Pa
    // but the box's outline (its sides' lines, edge-on)
    const [lo, hi] = [Math.min(x200, x400), Math.max(x200, x400)]
    for (const [x] of changed) {
      const c = x + 0.5
      const inside = c > lo && c < hi
      const outline = Math.abs(c - x0) < 3 || Math.abs(c - xL) < 3
      expect(inside || outline, `x ${String(x)}`).toBe(true)
    }
  })

  test("a turn extracts no line again, a move of the clip the cut's", async ({ page }) => {
    await open(page, boxUrl, '&view=3d&plines=1')
    await plines(page, true)
    const extracted = () =>
      page.evaluate(async () => {
        const path = '/src/gpu3d/contour-pass.ts'
        const module = (await import(path)) as typeof import('../src/gpu3d/contour-pass')
        return module.contourExtractions()
      })
    const before = await extracted()
    expect(before.surface).toBeGreaterThan(0)
    expect(before.cut).toBeGreaterThan(0)
    const canvas = page.locator(CANVAS3D).first()
    await canvas.focus()
    for (let k = 0; k < 5; k++) {
      const cam = await page.locator('.mesh-view3d').getAttribute('data-cam')
      await page.keyboard.press('ArrowLeft')
      await expect(page.locator('.mesh-view3d')).not.toHaveAttribute('data-cam', cam ?? '')
    }
    await drawn(page)
    expect(await extracted()).toEqual(before)
    await page.getByLabel('Slice position, µm').fill('222')
    await page.getByLabel('Slice position, µm').press('Enter')
    await drawn(page, '3d:z:222:below')
    const moved = await extracted()
    expect(moved.surface).toBe(before.surface)
    expect(moved.cut).toBeGreaterThan(before.cut)
  })

  /** The screenshots of the review by eye: into `VIEWER_SHOTS` when set, else the results. */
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
      test.describe(`review pressure lines ${name}`, () => {
        test.use({
          viewport: { width: size.width, height: size.height },
          deviceScaleFactor: size.scale,
          colorScheme: scheme,
        })

        test(`review_plines_${name}`, async ({ page }, testInfo) => {
          test.setTimeout(120_000)
          // over the pressure's own colours: each line on the border of two of its bands
          const frame = 'flow:pressure'
          await open(page, boxUrl, '&view=3d&plines=1&vars=pressure', SCENE, frame)
          await review(page, testInfo, `plines-page-${name}.png`)
          for (const mode of ['iso', 'volume'] as const) {
            await page.getByLabel('3D mode').selectOption(mode)
            // the volume's first frame: its pipelines and grid made (seconds on SwiftShader)
            await expect(page.locator('.mesh-view3d').first()).toHaveAttribute('data-mode', mode, {
              timeout: 30_000,
            })
            await drawn(page, SCENE, 20_000, frame)
            await review(page, testInfo, `plines-${mode}-${name}.png`)
          }
        })
      })
    }
  }
})
