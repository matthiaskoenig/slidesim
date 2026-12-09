// The voxel viewer's flow (voxel/gpu/flowlines.ts, voxel/gpu/arrows.ts) in Chromium with WebGPU
// (SwiftShader, as CI): a uniform velocity of (2, 1, 0.5) um/s in a channel of 128 x 64 x 8 voxels
// of 1 um (harness/voxel-flow.ts). Its flow lines are straight, along the velocity both ways from
// each seed, and stop at the channel's walls; its arrows sample the velocity itself.
import { expect, test, type Page } from '@playwright/test'

type Vec3 = [number, number, number]
const VELOCITY: Vec3 = [2, 1, 0.5]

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

async function open(page: Page, nanFromX?: number): Promise<void> {
  await page.goto('/e2e/harness/voxel-flow.html')
  await page.waitForFunction(() => 'voxelFlow' in window)
  await page.evaluate(({ v, nanFromX }) => window.voxelFlow.init(v, nanFromX), {
    v: VELOCITY,
    nanFromX,
  })
}

test('a_uniform_channel_s_flow_lines_are_straight', async ({ page }) => {
  await open(page)
  const seeds: Vec3[] = [
    [20, 20, 4],
    [64, 32, 4],
    [100, 40, 3],
  ]
  const steps = 64
  const { segments } = await page.evaluate(
    ({ seeds, steps }) => window.voxelFlow.trace(seeds.flat(), steps, 1),
    { seeds, steps },
  )
  const speed = Math.hypot(...VELOCITY)
  const dir = VELOCITY.map((c) => c / speed)
  const per = 2 * steps
  expect(segments.length).toBe(seeds.length * per * 4)
  for (const [s, seed] of seeds.entries()) {
    let drawn = 0
    const reach = [0, 0]
    for (let k = 0; k < steps; k++) {
      for (const end of [0, 1]) {
        const i = (s * per + 2 * k + end) * 4
        const w = segments[i + 3] ?? -1
        if (w < 0) continue
        const p = [0, 1, 2].map((a) => (segments[i + a] ?? NaN) - (seed[a] ?? 0))
        // on the line through the seed along the velocity: no part across it
        const along = p.reduce((m, c, a) => m + c * (dir[a] ?? 0), 0)
        const across = Math.hypot(...p.map((c, a) => c - along * (dir[a] ?? 0)))
        expect(across, `seed ${String(s)}, step ${String(k)}`).toBeLessThan(1e-3)
        expect(Math.abs(w - speed)).toBeLessThan(1e-4)
        const way = k < steps / 2 ? 0 : 1
        reach[way] = Math.max(reach[way] ?? 0, Math.abs(along))
        drawn++
      }
    }
    expect(drawn, `seed ${String(s)}`).toBeGreaterThan(0)
    // both ways from the seed, until the walls (8 um deep along z: z leaves within 16 um of path)
    expect(reach[0], `seed ${String(s)} downstream`).toBeGreaterThan(2)
    expect(reach[1], `seed ${String(s)} upstream`).toBeGreaterThan(2)
  }
})

test('arrows_equal_the_analytic_velocity', async ({ page }) => {
  await open(page)
  const samples = await page.evaluate(() => window.voxelFlow.arrows(3.5, 15, 7, 8))
  expect(samples.length).toBe(15 * 7 * 4)
  for (let i = 0; i < 15 * 7; i++) {
    for (const a of [0, 1, 2]) {
      expect(
        Math.abs((samples[4 * i + a] ?? NaN) - (VELOCITY[a] ?? 0)),
        `arrow ${String(i)}`,
      ).toBeLessThan(1e-5)
    }
    expect(samples[4 * i + 3]).toBe(1)
  }
})

test('flow_lines_stop_where_the_tissue_ends', async ({ page }) => {
  // no tissue from x = 96 um on: the lines downstream end before it (a voxel's trilinear reach)
  await open(page, 96)
  const { segments } = await page.evaluate(() =>
    window.voxelFlow.trace([80, 32, 4, 60, 20, 4], 128, 0.5),
  )
  let drawn = 0
  for (let i = 0; i < segments.length; i += 4) {
    if ((segments[i + 3] ?? -1) < 0) continue
    drawn++
    expect(segments[i] ?? NaN).toBeLessThan(96)
  }
  expect(drawn).toBeGreaterThan(10)
})

test('tracing_the_flow_leaves_the_tables_finest_level_alone', async ({ page }) => {
  // a panel draws x's table from level 0; a trace at level 1 must not change what it draws
  await open(page)
  await page.evaluate(() => {
    window.voxelFlow.syncFinest(0)
  })
  await page.evaluate(() => window.voxelFlow.trace([20, 20, 4], 8, 1, 1))
  expect(await page.evaluate(() => window.voxelFlow.finest())).toBe(0)
})
