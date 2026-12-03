// The flow arrows of the 3D view (src/gpu3d/arrows.ts) on the Kuhn box of the 3D fixture: the
// grid of their feet (a stated number across the cut, a coarse one in the volume), the velocity
// of the tetrahedron at each foot (its direction in the plane on the cut, its whole speed), the
// length a ln(1 + |v| / v0) with v0 = 0.01 vmax and the fastest 0.8 spacings, and the place of
// the speed in the colormap, linear (magma over 0.4 to 1), as the 2D view's (ruling R12); no
// arrow where the velocity in the picture is 0, none NaN, none longer than the longest stated.
import { describe, expect, test } from 'vitest'
import { BOX3D_SIDE, box3dMesh } from '../scripts/fixture-result'
import {
  ARROW_FLOATS,
  arrowLayout,
  arrowLength,
  arrowScale,
  arrowSpacing,
  CUT_ARROWS,
  cutArrows,
  LONGEST,
  maxSpeed,
  SPEED_COLORMAP,
  SPEED_SPAN,
  SPEED_SPAN_OF_MAP,
  speedPlace,
  volumeArrows,
  VOLUME_ARROWS,
  type Arrows,
} from '../src/gpu3d/arrows'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { box3 } from '../src/slice/plane'
import { TetLocator } from '../src/slice/locate3d'

const L = BOX3D_SIDE
const n = 6
const h = L / n
const mesh = box3dMesh(n)
const N = mesh.cells.length / 4
const box = box3(mesh.vertices)
const locator = new TetLocator(mesh)
const locate = (p: readonly [number, number, number]) => locator.find(p)?.tet

/** The velocity `fn` of each cell at its centroid, `[N, 3]`. */
function velocityOf(fn: (x: number, y: number, z: number) => readonly number[]): Float64Array {
  const out = new Float64Array(3 * N)
  for (let c = 0; c < N; c++) {
    const [x = 0, y = 0, z = 0] = mesh.centroids.subarray(3 * c, 3 * c + 3)
    out.set(fn(x, y, z), 3 * c)
  }
  return out
}

/** The arrows as records. */
function records(arrows: Arrows) {
  return Array.from({ length: arrows.count }, (_, k) => {
    const r = Array.from(arrows.data.subarray(ARROW_FLOATS * k, ARROW_FLOATS * (k + 1)))
    return { foot: r.slice(0, 3), dir: r.slice(3, 6), length: r[6] ?? NaN, place: r[7] ?? NaN }
  })
}

describe('the scale of the arrows', () => {
  test('the_spacing_is_a_stated_number_across_the_cut_and_the_volume', () => {
    // across the longer side of the cut's plane; across the longest side of the box
    expect(arrowSpacing(box, 'cut', 2)).toBe(L / CUT_ARROWS)
    expect(arrowSpacing(box, 'volume', 2)).toBe(L / VOLUME_ARROWS)
    const slab = box3(box3dMesh(4, 1).vertices)
    // the plane x of a slab: y is its longer side
    expect(arrowSpacing(slab, 'cut', 0)).toBe(L / CUT_ARROWS)
  })

  test('the_layout_is_the_cut_where_there_is_a_cut_face_else_the_volume', () => {
    expect(arrowLayout('cutaway', true)).toBe('cut')
    expect(arrowLayout('cutaway', false)).toBe('volume')
    expect(arrowLayout('iso', true)).toBe('volume')
    expect(arrowLayout('volume', true)).toBe('volume')
  })

  test('v0_is_a_stated_share_of_the_fastest_and_the_fastest_is_the_longest', () => {
    const scale = arrowScale(13, 25)
    expect(scale).toBeDefined()
    if (!scale) return
    expect(scale.vmax).toBe(13)
    expect(scale.v0).toBe(13 / SPEED_SPAN)
    expect(scale.a).toBeCloseTo((LONGEST * 25) / Math.log1p(SPEED_SPAN), 12)
    expect(arrowLength(scale, 13)).toBeCloseTo(LONGEST * 25, 12)
    expect(arrowLength(scale, 0)).toBe(0)
    expect(LONGEST).toBe(0.8)
    expect(SPEED_SPAN).toBe(100)
    // the colour: linear in the speed, as the 2D view's
    expect(speedPlace(scale, 13)).toBe(1)
    expect(speedPlace(scale, 0)).toBe(0)
    expect(speedPlace(scale, 6.5)).toBe(0.5)
  })

  test('no_flow_has_no_scale', () => {
    expect(arrowScale(0, 25)).toBeUndefined()
    expect(arrowScale(NaN, 25)).toBeUndefined()
    expect(arrowScale(Infinity, 25)).toBeUndefined()
    expect(arrowScale(1, 0)).toBeUndefined()
  })

  test('the_fastest_of_the_finite_speeds', () => {
    const v = Float64Array.of(3, 4, 0, NaN, 1, 1, 0, 5, 12, 1, Infinity, 0)
    expect(maxSpeed(v, 3)).toBe(13)
    expect(maxSpeed(new Float64Array(6), 3)).toBe(0)
    expect(maxSpeed(Float64Array.of(3, 4), 2)).toBe(5)
  })

  test('the_speed_colormap_is_magma_from_0_4_to_1', () => {
    expect(SPEED_SPAN_OF_MAP).toEqual([0.4, 1])
    expect(SPEED_COLORMAP.length).toBe(256 * 4)
    const at = (k: number) => [...SPEED_COLORMAP.subarray(4 * k, 4 * k + 3)]
    const magma = (t: number) => sampleColormap(colormaps.magma, t).map(Math.round)
    expect(at(0)).toEqual(magma(0.4))
    expect(at(255)).toEqual(magma(1))
    expect(at(128)).toEqual(magma(0.4 + (0.6 * 128) / 255))
  })
})

describe('the arrows on the cut face', () => {
  test('a_uniform_velocity_gives_parallel_equal_arrows_along_it_in_the_plane', () => {
    const velocity = velocityOf(() => [3, -4, 12])
    const spacing = arrowSpacing(box, 'cut', 2)
    const scale = arrowScale(maxSpeed(velocity, 3), spacing)
    if (!scale) throw new Error('no scale')
    const arrows = cutArrows(locate, velocity, box, { axis: 2, position: 0.5 * L + 7 }, scale)
    const all = records(arrows)
    // the whole square is mesh: every foot of the grid has its arrow
    expect(all.length).toBe(CUT_ARROWS * CUT_ARROWS)
    // the direction in the plane, the length and colour of the whole speed: the fastest
    for (const r of all) {
      expect(r.foot[2]).toBe(0.5 * L + 7)
      expect(r.dir[0]).toBeCloseTo(0.6, 12)
      expect(r.dir[1]).toBeCloseTo(-0.8, 12)
      expect(r.dir[2]).toBe(0)
      expect(r.length).toBeCloseTo(LONGEST * spacing, 12)
      expect(r.place).toBe(1)
    }
    // an even grid: the feet at the centres of its squares
    const xs = [...new Set(all.map((r) => r.foot[0]))].sort((p, q) => (p ?? 0) - (q ?? 0))
    expect(xs.length).toBe(CUT_ARROWS)
    xs.forEach((x, i) => {
      expect(x).toBeCloseTo((i + 0.5) * spacing, 9)
    })

    // the plane x: the components y and z
    const side = records(cutArrows(locate, velocity, box, { axis: 0, position: 133 }, scale))
    expect(side.length).toBe(CUT_ARROWS * CUT_ARROWS)
    const inPlane = Math.hypot(-4, 12)
    for (const r of side) {
      expect(r.dir[0]).toBe(0)
      expect(r.dir[1]).toBeCloseTo(-4 / inPlane, 12)
      expect(r.dir[2]).toBeCloseTo(12 / inPlane, 12)
      expect(r.length).toBeCloseTo(scale.a * Math.log1p(13 / scale.v0), 12)
    }
  })

  test('a_known_shear_gives_the_expected_lengths', () => {
    // v = (g y_j, 0, 0) with y_j the middle of the layer j of cubes along y
    const g = 0.02
    const layer = (y: number) => (Math.floor(y / h) + 0.5) * h
    const velocity = velocityOf((_x, y) => [g * layer(y), 0, 0])
    const spacing = arrowSpacing(box, 'cut', 2)
    const vmax = maxSpeed(velocity, 3)
    expect(vmax).toBeCloseTo(g * (L - h / 2), 12)
    const scale = arrowScale(vmax, spacing)
    if (!scale) throw new Error('no scale')
    const all = records(cutArrows(locate, velocity, box, { axis: 2, position: 250 }, scale))
    expect(all.length).toBe(CUT_ARROWS * CUT_ARROWS)
    for (const r of all) {
      const speed = g * layer(r.foot[1] ?? 0)
      expect(r.dir).toEqual([1, 0, 0])
      expect(r.length).toBeCloseTo(scale.a * Math.log1p(speed / scale.v0), 12)
      expect(r.place).toBeCloseTo(speed / vmax, 12)
    }
    // the fastest layer's arrows are the longest stated
    const longest = Math.max(...all.map((r) => r.length))
    expect(longest).toBeCloseTo(LONGEST * spacing, 12)
  })

  test('zero_speed_draws_nothing', () => {
    const none = velocityOf(() => [0, 0, 0])
    expect(arrowScale(maxSpeed(none, 3), arrowSpacing(box, 'cut', 2))).toBeUndefined()
    // stagnant half: x < L / 2 still; and a flow across the plane only has no arrow in it
    const half = velocityOf((x) => (x < L / 2 ? [0, 0, 0] : [1, 0, 0]))
    const scale = arrowScale(maxSpeed(half, 3), arrowSpacing(box, 'cut', 2))
    if (!scale) throw new Error('no scale')
    const all = records(cutArrows(locate, half, box, { axis: 2, position: 250 }, scale))
    expect(all.length).toBe((CUT_ARROWS * CUT_ARROWS) / 2)
    expect(all.every((r) => (r.foot[0] ?? 0) > L / 2)).toBe(true)
    const across = velocityOf(() => [0, 0, 5])
    const up = arrowScale(maxSpeed(across, 3), arrowSpacing(box, 'cut', 2))
    if (!up) throw new Error('no scale')
    expect(cutArrows(locate, across, box, { axis: 2, position: 250 }, up).count).toBe(0)
  })

  test('tiny_and_missing_speeds_give_no_nan_and_no_giant_arrow', () => {
    const spacing = arrowSpacing(box, 'cut', 2)
    for (const fn of [
      () => [1e-300, 0, 0],
      (x: number) => [x < 300 ? 1e3 : 1e-12, 0, 0],
      (x: number) => [x < 300 ? NaN : 2, 1, 0],
      () => [5e-324, 0, 0],
    ]) {
      const velocity = velocityOf(fn)
      const scale = arrowScale(maxSpeed(velocity, 3), spacing)
      if (!scale) throw new Error('no scale')
      const arrows = cutArrows(locate, velocity, box, { axis: 2, position: 250 }, scale)
      expect(arrows.data.every((v) => Number.isFinite(v))).toBe(true)
      for (const r of records(arrows)) {
        expect(r.length).toBeGreaterThan(0)
        expect(r.length).toBeLessThanOrEqual(LONGEST * spacing * (1 + 1e-12))
        expect(r.place).toBeGreaterThanOrEqual(0)
        expect(r.place).toBeLessThanOrEqual(1)
      }
    }
  })

  test('off_the_mesh_no_arrow', () => {
    const velocity = velocityOf(() => [1, 1, 0])
    const scale = arrowScale(maxSpeed(velocity, 3), arrowSpacing(box, 'cut', 2))
    if (!scale) throw new Error('no scale')
    // a locator which finds nothing left of x = 300
    const some = (p: readonly [number, number, number]) => (p[0] < 300 ? undefined : locate(p))
    const all = records(cutArrows(some, velocity, box, { axis: 2, position: 250 }, scale))
    expect(all.length).toBe((CUT_ARROWS * CUT_ARROWS) / 2)
  })
})

describe('the arrows in the volume', () => {
  test('a_coarse_grid_with_the_full_velocity', () => {
    const velocity = velocityOf(() => [3, -4, 12])
    const spacing = arrowSpacing(box, 'volume', 2)
    const scale = arrowScale(maxSpeed(velocity, 3), spacing)
    if (!scale) throw new Error('no scale')
    const all = records(volumeArrows(locate, velocity, box, scale))
    expect(all.length).toBe(VOLUME_ARROWS ** 3)
    for (const r of all) {
      expect(r.dir[0]).toBeCloseTo(3 / 13, 12)
      expect(r.dir[1]).toBeCloseTo(-4 / 13, 12)
      expect(r.dir[2]).toBeCloseTo(12 / 13, 12)
      // all at the fastest: the longest
      expect(r.length).toBeCloseTo(LONGEST * spacing, 12)
    }
    const zs = [...new Set(all.map((r) => r.foot[2]))]
    expect(zs.length).toBe(VOLUME_ARROWS)
  })

  test('a_shear_in_3d_and_zero_speed', () => {
    const velocity = velocityOf((x, _y, z) => (z < 300 ? [0, 0, 0] : [0, 0.01 * x, 0]))
    const spacing = arrowSpacing(box, 'volume', 2)
    const scale = arrowScale(maxSpeed(velocity, 3), spacing)
    if (!scale) throw new Error('no scale')
    const all = records(volumeArrows(locate, velocity, box, scale))
    expect(all.length).toBeGreaterThan(0)
    for (const r of all) {
      expect(r.foot[2]).toBeGreaterThan(300)
      expect(r.dir).toEqual([0, 1, 0])
    }
  })
})
