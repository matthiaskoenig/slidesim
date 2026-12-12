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

// The 3D pick (voxel/gpu/pick-pass.ts): what the pixel under the pointer shows first, read back
// from one 1 x 1 pass of its depth and its identity, as the engine runs it on pointer moves.

const dist = (a: readonly number[], b: readonly number[]): number =>
  Math.hypot((a[0] ?? 0) - (b[0] ?? 0), (a[1] ?? 0) - (b[1] ?? 0), (a[2] ?? 0) - (b[2] ?? 0))

test('a_pick_on_an_iso_surface_lies_on_it', async ({ page }) => {
  // a sphere field (each voxel's distance from the centre of a grid of 64^3 voxels of 1 um), its
  // iso-surface at 20 um seen in perspective, the centre in the middle of the picture: a pick on
  // the sphere lies 20 um from the centre within a voxel, on its side towards the eye; beside the
  // sphere an iso view picks nothing (no volume, so no point where the ray enters the grid)
  await open(page, 'constant')
  const { picks, eye } = await page.evaluate(() =>
    window.voxelVolume.pickIso([
      [64, 32],
      [58, 28],
      [71, 37],
      [2, 2],
    ]),
  )
  for (const pick of picks.slice(0, 3)) {
    if (!pick) throw new Error('no pick on the sphere')
    expect(pick.surface).toBe('iso')
    expect(pick.vessel).toBeUndefined()
    expect(Math.abs(dist(pick.um, [32, 32, 32]) - 20)).toBeLessThanOrEqual(1)
    expect(dist(pick.um, eye)).toBeLessThan(dist([32, 32, 32], eye))
    // the ray, from the eye through the point
    const d = dist(pick.um, eye)
    for (let a = 0; a < 3; a++) {
      expect(pick.ray[a]).toBeCloseTo(((pick.um[a] ?? 0) - (eye[a] ?? 0)) / d, 3)
    }
    expect(pick.reach).toBeGreaterThan(0)
  }
  expect(picks[3]).toBeNull()
})

test('a_pick_on_a_tube_names_its_tree_and_radius', async ({ page }) => {
  // seen from above: two pieces of tree V (radius 4 um) along x through the middle of the grid of
  // 64^3 voxels, one tube of their run, and a piece of tree A (radius 2 um) beside them. A pick at
  // a piece's axis names its tree, its radius and that piece (not the run), its point on the
  // tube's upper half; between the tubes nothing (no volume)
  await open(page, 'constant')
  const picks = await page.evaluate(() =>
    window.voxelVolume.pickTubes([
      [20, 32, 32],
      [44, 32, 32],
      [32, 50, 32],
      [32, 10, 32],
    ]),
  )
  const want = [
    { segment: 0, tree: 'V', radius: 4, axis: [20, 32, 32] },
    { segment: 1, tree: 'V', radius: 4, axis: [44, 32, 32] },
    { segment: 2, tree: 'A', radius: 2, axis: [32, 50, 32] },
  ]
  for (const [k, w] of want.entries()) {
    const pick = picks[k]
    if (!pick) throw new Error(`no pick on the tube at ${String(w.axis)}`)
    expect(pick.surface).toBe('tube')
    expect(pick.vessel).toEqual({ segment: w.segment, tree: w.tree, radius: w.radius })
    // on the tube (its radius from its axis along x, within half a voxel), its upper half, seen
    // from above near the point asked
    const [x, y, z] = pick.um
    expect(Math.abs(Math.hypot(y - (w.axis[1] ?? 0), z - 32) - w.radius)).toBeLessThanOrEqual(0.5)
    expect(z).toBeGreaterThan(32)
    expect(Math.abs(x - (w.axis[0] ?? 0))).toBeLessThanOrEqual(1)
    expect(Math.abs(y - (w.axis[1] ?? 0))).toBeLessThanOrEqual(1)
  }
  expect(picks[3]).toBeNull()
})

test('a_pick_in_a_volume_without_a_surface_is_where_the_ray_enters_the_box', async ({ page }) => {
  // the grid of 128 x 64 x 8 voxels of 1 um seen from above and the side in perspective, the
  // volume view: the pixel of a point on a face of the box towards the eye, with no surface, picks
  // the point of that face its ray enters (on it within half a voxel, within two pixels of the
  // point), or of the box a cutaway keeps; a pixel beside the box picks nothing
  await open(page, 'constant')
  const { eye } = await page.evaluate(() => window.voxelVolume.pickEntry([]))
  for (const box of [
    { min: [0, 0, 0], max: [128, 64, 8] },
    { min: [0, 0, 0], max: [128, 64, 4] },
  ] as { min: Vec3; max: Vec3 }[]) {
    const top = box.max[2]
    // the side faces towards the eye: x and y
    const sx = eye[0] > box.max[0] ? box.max[0] : box.min[0]
    const sy = eye[1] > box.max[1] ? box.max[1] : box.min[1]
    const points: Vec3[] = [
      [64, 32, top],
      [20, 10, top],
      [110, 55, top],
      [sx, 30, top * 0.75],
      [70, sy, top * 0.75],
    ]
    const clip = box.max[2] < 8 ? box : undefined
    const { picks, corner } = await page.evaluate(
      ({ points, clip }) => window.voxelVolume.pickEntry(points, clip),
      { points, clip },
    )
    for (const [k, pick] of picks.entries()) {
      const want = points[k] ?? [0, 0, 0]
      if (!pick) throw new Error(`no pick at ${String(want)}`)
      expect(pick.surface).toBe('entry')
      // within the box, on one of its faces
      let face: { axis: number; side: number } | undefined
      for (let a = 0; a < 3; a++) {
        const v = pick.um[a] ?? NaN
        expect(v).toBeGreaterThanOrEqual(box.min[a] ?? 0)
        expect(v).toBeLessThanOrEqual(box.max[a] ?? 0)
        if (Math.abs(v - (box.min[a] ?? 0)) <= 0.5) face = { axis: a, side: -1 }
        if (Math.abs(v - (box.max[a] ?? 0)) <= 0.5) face = { axis: a, side: 1 }
      }
      if (!face) throw new Error(`${String(pick.um)} is on no face of the box`)
      // a face the ray enters: it comes from outside, against the face's outward normal
      expect((pick.ray[face.axis] ?? 0) * face.side).toBeLessThan(0)
      // where the point asked lies, within the two pixels a pick may be off
      expect(dist(pick.um, want)).toBeLessThanOrEqual(pick.reach)
    }
    // the top face's points lie on it exactly
    for (const pick of picks.slice(0, 3)) expect(pick?.um[2]).toBe(top)
    expect(corner).toBeNull()
  }
})

test('picks_run_one_at_a_time_and_the_last_wins', async ({ page }) => {
  // Review Focus 3: the pointer swept over the sphere, 10 moves in a frame, then 10 more while
  // that frame's pick is in flight: never more than one pick in flight, one for the first frame
  // and one for the last position asked meanwhile, and the readout (the last pick told) is that
  // of the last position, as a pick there alone reads it
  await open(page, 'constant')
  const swept = await page.evaluate(() => window.voxelVolume.sweep())
  expect(swept.most).toBe(1)
  expect(swept.runs).toBe(2)
  expect(swept.told.at(-1)?.at).toEqual(swept.last)
  const told = swept.told.at(-1)?.pick
  if (!told || !swept.alone) throw new Error('no pick at the last position')
  expect(told.surface).toBe('iso')
  expect(dist(told.um, swept.alone.um)).toBeLessThan(1e-6)
  // each pick told once, in their order: the first frame's last position, then the last one
  expect(swept.told.map((t) => t.at)).toEqual([swept.first, swept.last])
})
