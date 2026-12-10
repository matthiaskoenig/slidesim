// The voxel viewer's atlas on the GPU (voxel/gpu/atlas.ts, shaders/atlas.wgsl) in Chromium with
// WebGPU (SwiftShader, as CI): a brick uploaded samples its stored values exactly at its voxel
// centres; where a finer brick is missing the sample comes from a coarser level and says which;
// an absent brick samples NaN; a full atlas gives the slot of the least recently drawn brick.
import { expect, test, type Page } from '@playwright/test'

type Vec3 = [number, number, number]
const field = (p: Vec3): number => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

/** The grid of the tests: 70 x 66 x 40 voxels of 50 um from (10, 20, 30) um; two levels. */
const MIN: Vec3 = [10, 20, 30]
const H = 50
const DIMS: Vec3[] = [
  [70, 66, 40],
  [35, 33, 20],
]
const centre = (level: number, g: Vec3): Vec3 =>
  g.map((v, a) => (MIN[a] ?? 0) + (v + 0.5) * H * 2 ** level) as Vec3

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

async function open(page: Page, budget = 64 * 1024 ** 2): Promise<number> {
  await page.goto('/e2e/harness/voxel-atlas.html')
  await page.waitForFunction(() => 'atlas' in window)
  await page.evaluate((b) => window.atlas.init(b), budget)
  return page.evaluate(([d, m, h]) => window.atlas.table(d, m, h), [DIMS, MIN, H] as const)
}

test('an_uploaded_brick_samples_its_values', async ({ page }) => {
  const t = await open(page)
  await page.evaluate((t) => window.atlas.upload(t, 0, [1, 0, 0]), t)
  // every voxel centre of the brick (1, 0, 0): x 64..69, y 0..63, z 0..39 of level 0
  const points: Vec3[] = []
  for (let z = 0; z < 40; z++)
    for (let y = 0; y < 64; y++) for (let x = 64; x < 70; x++) points.push(centre(0, [x, y, z]))
  const got = await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [t, points] as const)
  got.forEach(([value, level], i) => {
    expect(level).toBe(0)
    expect(value).toBe(Math.fround(field(points[i] ?? [NaN, NaN, NaN])))
  })
})

test('a_missing_fine_brick_samples_its_parent_and_states_the_level', async ({ page }) => {
  const t = await open(page)
  await page.evaluate((t) => window.atlas.upload(t, 1, [0, 0, 0]), t)
  // inside level 0's brick (0, 0, 0), away from level 1's borders: level 1 interpolates the
  // linear field exactly up to float32
  const points: Vec3[] = [centre(0, [10, 10, 10]), centre(0, [33, 21, 7]), centre(0, [50, 40, 30])]
  const got = await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [t, points] as const)
  got.forEach(([value, level], i) => {
    expect(level).toBe(1)
    const want = field(points[i] ?? [NaN, NaN, NaN])
    expect(Math.abs(value - want)).toBeLessThan(1e-5 * Math.abs(want))
  })
  // the fine brick uploaded: the same points come from level 0
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 0, 0]), t)
  const fine = await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [t, points] as const)
  expect(fine.map(([, level]) => level)).toEqual([0, 0, 0])
})

test('an_absent_brick_samples_nan', async ({ page }) => {
  const t = await open(page)
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 0, 0], true), t)
  await page.evaluate((t) => window.atlas.upload(t, 1, [0, 0, 0]), t)
  const [[value, level]] = (await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [
    t,
    [centre(0, [5, 5, 5])],
  ] as const)) as [[number, number]]
  // absent at level 0: the store holds no data there, so no coarser level stands in
  expect(level).toBe(0)
  expect(Number.isNaN(value)).toBe(true)
  // outside the grid: no level
  const [[, outside]] = (await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [
    t,
    [[-1000, 0, 0]],
  ] as const)) as [[number, number]]
  expect(outside).toBe(-1)
})

test('a_full_atlas_gives_the_slot_of_the_least_recently_drawn_to_the_parent_s_fallback', async ({
  page,
}) => {
  // two slots: level 0's bricks (0,0,0) and (1,0,0), then (0,1,0) evicts the older, which then
  // samples its parent where the parent is resident... none here: no level
  const t = await open(page, 2 * 1024 ** 2)
  expect(await page.evaluate(() => window.atlas.slots())).toBe(2)
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 0, 0], false, 1), t)
  await page.evaluate((t) => window.atlas.upload(t, 0, [1, 0, 0], false, 2), t)
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 1, 0], false, 3), t)
  const got = await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [
    t,
    [centre(0, [5, 5, 5]), centre(0, [70 - 3, 5, 5]), centre(0, [5, 65, 5])],
  ] as const)
  expect(got.map(([, level]) => level)).toEqual([-1, 0, 0])
})

test('a_sample_across_a_brick_border_interpolates_its_neighbours', async ({ page }) => {
  const t = await open(page)
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 0, 0]), t)
  await page.evaluate((t) => window.atlas.upload(t, 0, [1, 0, 0]), t)
  await page.evaluate((t) => window.atlas.upload(t, 0, [0, 1, 0]), t)
  await page.evaluate((t) => window.atlas.upload(t, 0, [1, 1, 0]), t)
  // between voxel 63 and 64 along x (two bricks), and across x and y at once: the linear field
  const points: Vec3[] = [
    [MIN[0] + 64 * H, MIN[1] + 10.5 * H, MIN[2] + 3.5 * H],
    [MIN[0] + 63.75 * H, MIN[1] + 64.25 * H, MIN[2] + 7.5 * H],
  ]
  const got = await page.evaluate(([t, p]) => window.atlas.sample(t, 0, p), [t, points] as const)
  got.forEach(([value, level], i) => {
    expect(level).toBe(0)
    const want = field(points[i] ?? [NaN, NaN, NaN])
    expect(Math.abs(value - want)).toBeLessThan(1e-5 * Math.abs(want))
  })
})

test('a_brick_given_back_to_the_workers_is_never_uploaded_again', async ({ page }) => {
  // the engine moves a brick's buffer back to the decoding workers once uploaded: a read of it
  // after is an error, not an upload of nothing
  const t = await open(page)
  const error = await page.evaluate((t) => window.atlas.uploadMoved(t, 0, [0, 0, 0]), t)
  expect(error).toMatch(/given back to the decoding workers/)
})
