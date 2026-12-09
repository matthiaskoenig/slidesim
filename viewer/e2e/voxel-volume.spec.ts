// The voxel viewer's volume (voxel/gpu/volume-pass.ts) in Chromium with WebGPU (SwiftShader, as
// CI): the grid of 128 x 64 x 8 voxels of 1 um seen from above, orthographically, one pixel per
// voxel column (harness/voxel-volume.ts): a constant field composites to the analytic opacity of 8
// voxels, maximum intensity shows the largest value of each column, NaN is transparent, and a clip
// box hides what lies outside it.
import { expect, test, type Page } from '@playwright/test'

type Vec3 = [number, number, number]
const linear = (p: Vec3): number => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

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

async function open(page: Page, field: 'linear' | 'constant'): Promise<void> {
  await page.goto('/e2e/harness/voxel-volume.html')
  await page.waitForFunction(() => 'voxelVolume' in window)
  await page.evaluate((f) => window.voxelVolume.init(f), field)
}

/** The alpha of `n` voxels of opacity `a` each, as a byte. */
const alphaOf = (a: number, n: number): number => Math.round(255 * (1 - (1 - a) ** n))

test('a_constant_field_composites_to_the_analytic_opacity', async ({ page }) => {
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const rgba = await page.evaluate(() =>
    window.voxelVolume.colours({ mode: 'composite', opacity: 0.1 }),
  )
  const want = alphaOf(0.1, 8)
  for (const [x, y] of [
    [3, 3],
    [64, 32],
    [127, 63],
  ] as const) {
    const a = rgba[(y * 128 + x) * 4 + 3] ?? -1
    expect(Math.abs(a - want)).toBeLessThanOrEqual(1)
  }
})

test('mip_shows_the_largest_value_on_each_ray', async ({ page }) => {
  await open(page, 'linear')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const values = await page.evaluate(() => window.voxelVolume.mip())
  for (let y = 0; y < 64; y += 7)
    for (let x = 0; x < 128; x += 5) {
      // the field grows with z: the top voxel's centre, z = 7.5 um
      expect(values[y * 128 + x]).toBe(Math.fround(linear([x + 0.5, y + 0.5, 7.5])))
    }
})

test('nan_regions_are_transparent', async ({ page }) => {
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0], true))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const rgba = await page.evaluate(() =>
    window.voxelVolume.colours({ mode: 'composite', opacity: 0.1 }),
  )
  expect(rgba[(10 * 128 + 10) * 4 + 3]).toBe(0)
  expect(rgba[(10 * 128 + 100) * 4 + 3]).toBeGreaterThan(0)
})

test('a_clip_box_hides_what_lies_outside', async ({ page }) => {
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  // the lower half of the grid along z (4 voxels)
  const rgba = await page.evaluate(() =>
    window.voxelVolume.colours({
      mode: 'composite',
      opacity: 0.1,
      clip: { min: [0, 0, 0], max: [128, 64, 4] },
    }),
  )
  const a = rgba[(20 * 128 + 20) * 4 + 3] ?? -1
  expect(Math.abs(a - alphaOf(0.1, 4))).toBeLessThanOrEqual(1)
})
