// The pressure lines on the GPU (src/gpu3d/contour-pass.ts, shaders/contour.wgsl) against the
// CPU reference (contours.ts `marchTriangles`, on the CPU slice of slice.ts and the boundary of
// boundary.ts, in f64) in Chromium with WebGPU (SwiftShader, as CI): on the Kuhn box of the 3D
// fixture, plain and turned, at planes through vertices and between them, on every axis. A linear
// pressure gives straight lines at the exact positions of their levels (every end of every segment
// on its level), each level's lines as long as the reference's, on the cut and on the surface; a
// pressure constant over a region (a wall's) gives no line in it, also with a level on its value
// (one line, along its border); the buffers hold every segment asked for; a frame on the same
// slice extracts nothing again, the surface's lines are extracted once.
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, box3dMesh, flowPressure } from '../scripts/fixture-result'
import { surfaceOf } from '../src/gpu3d/boundary'
import { CONTOUR_TOL, contourLevels, marchTriangles } from '../src/gpu3d/contours'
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
    if (message.type() === 'error') errors.push(message.text())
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
  // a level on the constant regions' values: one line along the border of a region below its
  // neighbours (on the level counts as below), not one per triangle; none on the highest value
  const onWalls = [300, 500, 700]
  await load(page, box, pressure, onWalls)
  const read = await slice(page, 2, 300)
  const cut = byLevel(read.cut, 2, onWalls, ([x = 0]) => p(x))
  // x = 200 (the border of the region at 300 Pa) and x = 300 (500 Pa) across the box
  expect(cut.off).toBeLessThan(OFF_PA)
  expect(cut.length[0]).toBeCloseTo(L, 2)
  expect(cut.length[1]).toBeCloseTo(L, 2)
  expect(cut.length[2]).toBe(0)
  const surface = byLevel(read.surface, 3, onWalls, ([x = 0]) => p(x))
  const sref = byLevel(cpuSurface(box, pressure, onWalls), 3, onWalls, ([x = 0]) => p(x))
  expectLengths(surface.length, sref.length, LENGTH_TOL)
  // round the box, on its four faces across x: 4 L
  expect(surface.length[0]).toBeCloseTo(4 * L, 1)
  expect(surface.length[1]).toBeCloseTo(4 * L, 1)
  expect(surface.length[2]).toBe(0)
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
