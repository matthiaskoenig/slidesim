// The voxel viewer's volume (voxel/gpu/volume-pass.ts) in Chromium with WebGPU (SwiftShader, as
// CI): the grid of 128 x 64 x 8 voxels of 1 um seen from above, orthographically, one pixel per
// voxel column (harness/voxel-volume.ts): a constant field composites to the analytic opacity of 8
// voxels, maximum intensity shows the largest value of each column, NaN is transparent, a ray ends
// at a vessel's tube, a clip box hides what lies outside it, and a tube halfway down a grid of
// 200 um shows through the volume at the default opacity.
import { expect, test, type Page } from '@playwright/test'
import { defaultExtinction } from '../voxel/ui/ranges'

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

test('the_volume_ends_at_a_tube', async ({ page }) => {
  // a short tube of radius 2 um on the top of the grid (its axis at z = 8 um, its upper half cut
  // by the grid's top, a cap there) seen from straight above at the middle of the picture, in an
  // opaque white volume: the cap's pixels show its colour alone, as if no volume lay behind it;
  // beside it the volume shows
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const alone = await page.evaluate(() => window.voxelVolume.overTube({ volume: false }))
  const over = await page.evaluate(() => window.voxelVolume.overTube({ volume: true }))
  const at = (rgba: number[], x: number, y: number) =>
    rgba.slice((y * 128 + x) * 4, (y * 128 + x) * 4 + 4)
  const tube = at(alone, 64, 32)
  expect(tube[3]).toBe(255)
  // red, the colour of tree A
  expect(tube[0]).toBeGreaterThan(200)
  for (const [x, y] of [
    [64, 32],
    [63, 31],
    [65, 33],
  ] as const) {
    const want = at(alone, x, y)
    const got = at(over, x, y)
    for (let c = 0; c < 4; c++)
      expect(Math.abs((got[c] ?? 0) - (want[c] ?? 0))).toBeLessThanOrEqual(2)
  }
  // beside the tube: the volume, white, nearly opaque
  for (const [x, y] of [
    [64, 4],
    [10, 32],
  ] as const) {
    expect(at(alone, x, y)[3]).toBe(0)
    expect(at(over, x, y)[3]).toBeGreaterThan(200)
    expect(at(over, x, y)[1]).toBeGreaterThan(200)
  }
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

test('a_ray_cut_short_adds_the_opacity_of_its_length', async ({ page }) => {
  // the clip at z = 4.5 um: 4.5 voxels of path, not 4 or 5 (no bands where a step is cut short)
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const rgba = await page.evaluate(() =>
    window.voxelVolume.colours({
      mode: 'composite',
      opacity: 0.1,
      clip: { min: [0, 0, 0], max: [128, 64, 4.5] },
    }),
  )
  const a = rgba[(20 * 128 + 20) * 4 + 3] ?? -1
  expect(Math.abs(a - alphaOf(0.1, 4.5))).toBeLessThanOrEqual(1)
})

test('the_volume_beside_a_tube_s_outline_has_no_halo', async ({ page }) => {
  // the outline's pixels, partly the tube's: between the tube's colour over the volume inside and
  // the volume's outside, not darker or lighter than both (as where the volume ends for a whole
  // pixel at a tube which covers some of it)
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const alone = await page.evaluate(() => window.voxelVolume.overTube({ volume: false }))
  const over = await page.evaluate(() => window.voxelVolume.overTube({ volume: true }))
  const alpha = (x: number, y: number) => alone[(y * 128 + x) * 4 + 3] ?? 0
  const green = (x: number, y: number) => over[(y * 128 + x) * 4 + 1] ?? 0
  let outline = 0
  for (let y = 1; y < 63; y++)
    for (let x = 1; x < 127; x++) {
      const a = alpha(x, y)
      if (a === 0 || a === 255) continue
      // its neighbours along the row: one inside the tube, one beside it
      const pair = [
        [x - 1, x + 1],
        [x + 1, x - 1],
      ].find(([i, o]) => alpha(i ?? 0, y) === 255 && alpha(o ?? 0, y) === 0)
      if (!pair) continue
      const [inside, outside] = [green(pair[0] ?? 0, y), green(pair[1] ?? 0, y)]
      const g = green(x, y)
      expect(g).toBeGreaterThanOrEqual(Math.min(inside, outside) - 6)
      expect(g).toBeLessThanOrEqual(Math.max(inside, outside) + 6)
      outline++
    }
  expect(outline).toBeGreaterThan(10)
})

test('the_volume_at_a_tube_s_outline_over_another_tube_has_no_halo', async ({ page }) => {
  // the outline of the near tube (tree A, its cap on the grid's top: no volume before it) over the
  // far one (tree V) beneath it: the pixel's share the far tube shows (that the near tube's own
  // picture leaves) has the white volume before the far tube, as the far tube's pixels beside it
  await open(page, 'constant')
  await page.evaluate(() => window.voxelVolume.upload(0, [0, 0, 0]))
  await page.evaluate(() => window.voxelVolume.upload(0, [1, 0, 0]))
  const own = await page.evaluate(() => window.voxelVolume.overTube({ volume: false }))
  const both = await page.evaluate(() =>
    window.voxelVolume.overTube({ volume: false, behind: true }),
  )
  const over = await page.evaluate(() =>
    window.voxelVolume.overTube({ volume: true, behind: true }),
  )
  const at = (rgba: number[], x: number, y: number, c: number) => rgba[(y * 128 + x) * 4 + c] ?? 0
  let outline = 0
  for (let y = 1; y < 63; y++)
    for (let x = 0; x < 128; x++) {
      // the near tube's share of the pixel, the rest the far tube's
      const near = at(own, x, y, 3) / 255
      if (near === 0 || near === 1 || at(both, x, y, 3) < 255) continue
      // a neighbour of the far tube's alone: the volume's opacity before it (white: 255 of it)
      const o = [y - 1, y + 1].find((v) => at(own, x, v, 3) === 0 && at(both, x, v, 3) === 255)
      if (o === undefined) continue
      const opacity = (at(over, x, o, 1) - at(both, x, o, 1)) / (255 - at(both, x, o, 1))
      for (const c of [0, 1, 2]) {
        const far = at(both, x, y, c) - at(own, x, y, c)
        const want = at(own, x, y, c) + (1 - near) * 255 * opacity + (1 - opacity) * far
        expect(Math.abs(at(over, x, y, c) - want)).toBeLessThanOrEqual(8)
      }
      outline++
    }
  expect(outline).toBeGreaterThan(4)
})

test('a_tube_shows_through_the_volume_of_a_grid_of_200_um_at_the_default_opacity', async ({
  page,
}) => {
  // the bile run's grid at 200 um (500 x 500 x 100 voxels): the default extinction per voxel of
  // it, over a tube halfway down 100 voxels (44 before it), where the opacity of 0.05 a voxel the
  // viewer had hid it (its picture almost the volume's alone)
  await open(page, 'constant')
  const perVoxel =
    200 * defaultExtinction({ minUm: [0, 0, 0], voxelUm: 200, dims: [500, 500, 100] })
  const alone = await page.evaluate(() => window.voxelVolume.throughVolume(0))
  const shown = await page.evaluate((e) => window.voxelVolume.throughVolume(e), perVoxel)
  const before = await page.evaluate(
    (e) => window.voxelVolume.throughVolume(e),
    -Math.log(1 - 0.05),
  )
  /** How far the tube's pixels are from the volume's beside them, the largest channel, 0 to 1. */
  const contrast = (rgba: number[]): number => {
    const at = (x: number, y: number, c: number) => rgba[(y * 128 + x) * 4 + c] ?? 0
    const tube = (x: number, y: number) => alone[(y * 128 + x) * 4 + 3] === 255
    let sum = 0
    let n = 0
    for (let y = 8; y < 56; y++)
      for (let x = 2; x < 126; x++) {
        if (!tube(x, y)) continue
        // the nearest pixel along the row without the tube, the volume's alone
        let o = x
        while (o < 127 && alone[(y * 128 + o) * 4 + 3] !== 0) o++
        if (o >= 127 || at(o, y, 3) === 0) continue
        sum += Math.max(...[0, 1, 2].map((c) => Math.abs(at(x, y, c) - at(o, y, c)))) / 255
        n++
      }
    expect(n).toBeGreaterThan(50)
    return sum / n
  }
  const now = contrast(shown)
  const then = contrast(before)
  console.log(
    `the tube's contrast: ${now.toFixed(3)} at the default, ${then.toFixed(3)} at 0.05 a voxel`,
  )
  expect(now).toBeGreaterThan(0.2)
  expect(then).toBeLessThan(0.12)
})
