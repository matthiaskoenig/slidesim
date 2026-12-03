// The flow arrows of the 3D view (src/gpu3d/arrows.ts, tet-walk.ts) on the Kuhn box of the 3D
// fixture, by the 2D view's convention (rulings R12, R14, R15): the feet on a grid of 10 um
// anchored at the origin, its levels (a prefix per level, coarsest first), the velocity of the
// tetrahedron at each foot (on the cut its projection on the plane: direction and length, its
// colour the whole speed), the length a ln(1 + |v| / v0) with v0 = 0.01 vmax and an arrow of vmax
// (the reference speed, ruling R20) or faster 0.8 of the spacing shown, at most twice the reach
// (the distance to the mesh's border along the arrow: the outline, a hole), and the place of the
// speed in the colormap (magma over 0.4 to 1, on the length's log scale); no arrow where the
// velocity in the picture is 0, none NaN, none longer than the longest stated.
import { describe, expect, test } from 'vitest'
import { BOX3D_SIDE, box3dMesh } from '../scripts/fixture-result'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import {
  arrowLength,
  arrowScale,
  LONGEST,
  referenceSpeed,
  speedPlace,
} from '../src/flow/reference-speed'
import {
  ARROW_FLOATS,
  ARROW_LEVELS,
  arrowLayout,
  arrowLevel,
  cutFeet,
  gridSpacing,
  meanShadow,
  SPEED_COLORMAP,
  SPEED_SPAN_OF_MAP,
  volumeFeet,
  volumeLevel,
  type ArrowFeet,
} from '../src/gpu3d/arrows'
import { neighbours, TetWalker } from '../src/gpu3d/tet-walk'
import { TetLocator } from '../src/slice/locate3d'
import { box3, type Box3 } from '../src/slice/plane'

const L = BOX3D_SIDE
const n = 6
const h = L / n
const mesh = box3dMesh(n)
const N = mesh.cells.length / 4
const box = box3(mesh.vertices)
const walker = new TetWalker(mesh)

/** The box without the cubes `(i, j)` of `cut`, through all of z: a hole. */
function holed(cut: (i: number, j: number) => boolean, side = L) {
  const whole = side === L ? mesh : box3dMesh(n, n, 0, side)
  const keep: number[] = []
  const centroids: number[] = []
  for (let c = 0; c < N; c++) {
    const q = Math.floor(c / 6)
    if (cut(q % n, Math.floor(q / n) % n)) continue
    keep.push(...whole.cells.subarray(4 * c, 4 * c + 4))
    centroids.push(...whole.centroids.subarray(3 * c, 3 * c + 3))
  }
  return {
    vertices: whole.vertices,
    cells: Uint32Array.from(keep),
    centroids: Float64Array.from(centroids),
  }
}

/** The velocity `fn` of each cell of `m` at its centroid, `[N, 3]`. */
function velocityOf(
  fn: (x: number, y: number, z: number) => readonly number[],
  m: { centroids: Float64Array } = mesh,
): Float64Array {
  const count = m.centroids.length / 3
  const out = new Float64Array(3 * count)
  for (let c = 0; c < count; c++) {
    const [x = 0, y = 0, z = 0] = m.centroids.subarray(3 * c, 3 * c + 3)
    out.set(fn(x, y, z), 3 * c)
  }
  return out
}

/** The feet as records, in their order. */
function records(feet: ArrowFeet) {
  const count = feet.data.length / ARROW_FLOATS
  return Array.from({ length: count }, (_, k) => {
    const r = Array.from(feet.data.subarray(ARROW_FLOATS * k, ARROW_FLOATS * (k + 1)))
    return {
      foot: r.slice(0, 3),
      dir: r.slice(3, 6),
      speed: r[6] ?? NaN,
      colour: r[7] ?? NaN,
      reach: r[8] ?? NaN,
    }
  })
}

/** The level of a foot of grid indices `ids`: the trailing zero bits they all have. */
function levelOfFoot(ids: number[]): number {
  return Math.min(
    ...ids.map((i) => {
      if (i === 0) return ARROW_LEVELS
      let k = 0
      while (Math.abs(i) % 2 ** (k + 1) === 0) k++
      return k
    }),
  )
}

describe('the scale and the grid', () => {
  test('the_grid_is_10_um_anchored_at_the_origin_doubled_while_too_many', () => {
    expect(gridSpacing(box, [0, 1])).toBe(10)
    expect(gridSpacing(box, [0, 1, 2])).toBe(10)
    // 2^18 points at most: a box of 6000 um a side takes 20 um in 2D, 160 um in 3D
    const big: Box3 = { min: [0, 0, 0], max: [6000, 6000, 6000] }
    expect(gridSpacing(big, [0, 1])).toBe(20)
    expect(gridSpacing(big, [0, 1, 2])).toBe(160)
  })

  test('the_level_keeps_the_arrows_24_px_apart', () => {
    expect(arrowLevel(10, 1)).toBe(2)
    expect(arrowLevel(10, 2.4)).toBe(0)
    expect(arrowLevel(10, 0.1)).toBe(5)
  })

  test('the_volume_level_keeps_one_arrow_per_24_px_square_of_the_picture', () => {
    // a grid of 10 um, 8 layers deep: n^2 per layer at level k, (n / 2^k)^2 * 8 / 2^k in all
    const counts = Uint32Array.from({ length: ARROW_LEVELS + 1 }, (_, k) =>
      Math.max(1, Math.round((100 / 2 ** k) ** 2 * (8 / 2 ** k))),
    )
    const feet: ArrowFeet = { spacing: 10, data: new Float64Array(), counts }
    // 2.4 px per um: the plane's rule takes level 0 (24 px apart)
    expect(arrowLevel(10, 2.4)).toBe(0)
    // over the picture of a single layer's area (1000 um square at 2.4 px per um) the eight
    // layers ask for a coarser level: at most area / 24^2 arrows
    const area = (1000 * 2.4) ** 2
    const k = volumeLevel(feet, 2.4, area)
    expect(k).toBeGreaterThan(0)
    expect((counts[k] ?? 0) * 24 ** 2).toBeLessThanOrEqual(area)
    expect((counts[k - 1] ?? 0) * 24 ** 2).toBeGreaterThan(area)
    // one layer keeps the plane's level; an unknown picture too
    const thin: ArrowFeet = { ...feet, counts: counts.map((c, j) => Math.round(c / (8 / 2 ** j))) }
    expect(volumeLevel(thin, 2.4, area)).toBe(0)
    expect(volumeLevel(feet, 2.4, Infinity)).toBe(0)
    // never finer than the plane's rule
    expect(volumeLevel(feet, 0.1, Infinity)).toBe(arrowLevel(10, 0.1))
  })

  test('the_mean_shadow_of_a_box_is_a_quarter_of_its_surface', () => {
    // a cube of side 2: 6 faces of 4, a mean shadow of 6 (its shadows from 4 to 4 sqrt 3)
    expect(meanShadow([0, 0, 0], [2, 2, 2])).toBe(6)
    expect(meanShadow([0, 0, 0], [10, 10, 1])).toBe((2 * 100 + 4 * 10) / 4)
    // flat: its two faces, the shadow at most of one of them
    expect(meanShadow([0, 0, 0], [4, 3, 0])).toBe(6)
  })

  test('the_layout_is_the_cut_where_it_is_drawn_none_in_the_cutaway_without_clip', () => {
    expect(arrowLayout('cutaway', true)).toBe('cut')
    expect(arrowLayout('cutaway', false)).toBeUndefined()
    expect(arrowLayout('iso', true)).toBe('volume')
    expect(arrowLayout('volume', false)).toBe('volume')
  })

  test('the_speed_colormap_is_magma_from_0_4_to_1', () => {
    expect(SPEED_SPAN_OF_MAP).toEqual([0.4, 1])
    const at = (k: number) => [...SPEED_COLORMAP.subarray(4 * k, 4 * k + 3)]
    const magma = (t: number) => sampleColormap(colormaps.magma, t).map(Math.round)
    expect(at(0)).toEqual(magma(0.4))
    expect(at(255)).toEqual(magma(1))
    expect(at(128)).toEqual(magma(0.4 + (0.6 * 128) / 255))
  })
})

describe('the walks through the tetrahedra', () => {
  test('the_faces_without_a_neighbour_are_the_boundary', () => {
    const across = neighbours(mesh.cells, mesh.vertices.length / 3)
    // two triangles a square of each of the six faces of the box
    expect(across.filter((t) => t < 0).length).toBe(6 * 2 * n * n)
    for (let f = 0; f < across.length; f++) {
      const t = across[f] ?? -1
      if (t >= 0) expect([...across.subarray(4 * t, 4 * t + 4)]).toContain(f >> 2)
    }
  })

  test('a_walk_finds_the_tetrahedron_of_the_locator', () => {
    const locator = new TetLocator(mesh)
    let from = 0
    for (let k = 0; k < 200; k++) {
      const p = [(k * 37) % 600, (k * 53) % 600, (k * 71) % 600].map((v) => v + 0.37) as [
        number,
        number,
        number,
      ]
      const tet = walker.locate(p, from)
      // a point on a face lies in both of its tetrahedra: the locator finds the walk's too
      expect(tet).toBeDefined()
      expect(locator.find(p, (t) => t === tet)?.tet).toBe(tet)
      from = tet ?? 0
    }
    expect(walker.locate([700, 10, 10], 0)).toBeUndefined()
  })

  test('the_distance_to_the_border_along_a_ray', () => {
    const p = [123.4, 250.1, 300.7] as const
    const tet = walker.locate(p)
    if (tet === undefined) throw new Error('no tetrahedron')
    expect(walker.toBorder(tet, p, [1, 0, 0], 1000)).toBeCloseTo(600 - 123.4, 9)
    expect(walker.toBorder(tet, p, [0, -1, 0], 1000)).toBeCloseTo(250.1, 9)
    // leaves by z = 600 first
    expect(walker.toBorder(tet, p, [0.6, 0, 0.8], 1000)).toBeCloseTo((600 - 300.7) / 0.8, 9)
    expect(walker.toBorder(tet, p, [0.6, 0, 0.8], 100)).toBe(Infinity)
  })
})

describe('the arrows on the cut face', () => {
  test('a_uniform_velocity_gives_parallel_equal_arrows_along_it_in_the_plane', () => {
    const velocity = velocityOf(() => [3, -4, 12])
    const feet = cutFeet(walker, velocity, box, { axis: 2, position: 307 })
    const all = records(feet)
    // the grid of 10 um inside the square: its points on the outline have no reach, no arrow
    expect(feet.spacing).toBe(10)
    expect(all.length).toBe(59 * 59)
    for (const r of all) {
      expect(r.foot[2]).toBe(307)
      expect((r.foot[0] ?? 0) % 10).toBe(0)
      expect((r.foot[1] ?? 0) % 10).toBe(0)
      expect(r.dir[0]).toBeCloseTo(0.6, 12)
      expect(r.dir[1]).toBeCloseTo(-0.8, 12)
      expect(r.dir[2]).toBe(0)
      // the length of the speed in the plane, the colour of the whole speed
      expect(r.speed).toBeCloseTo(5, 12)
      expect(r.colour).toBeCloseTo(13, 12)
    }
    // the levels: a prefix each, the coarsest first
    const level = (r: { foot: number[] }) =>
      levelOfFoot([(r.foot[0] ?? 0) / 10, (r.foot[1] ?? 0) / 10])
    for (let k = 0; k <= 6; k++) {
      const count = feet.counts[k] ?? 0
      expect(all.slice(0, count).every((r) => level(r) >= k)).toBe(true)
      expect(all.slice(count).every((r) => level(r) < k)).toBe(true)
    }
    expect(feet.counts[0]).toBe(all.length)
  })

  test('the_reach_is_the_distance_to_the_outline_and_a_hole', () => {
    // a hole through z: the cubes 2 and 3 of x and of y, [200, 400]^2
    const m = holed((i, j) => i >= 2 && i <= 3 && j >= 2 && j <= 3)
    const w = new TetWalker(m)
    const velocity = velocityOf(() => [2, 0, 0.5], m)
    const all = records(cutFeet(w, velocity, box3(m.vertices), { axis: 2, position: 250 }))
    // none in the hole or on its walls, also where the arrow would run along a wall
    const inHole = (x: number, y: number) => x >= 200 && x <= 400 && y >= 200 && y <= 400
    let checked = 0
    for (const r of all) {
      const [x = 0, y = 0] = r.foot
      expect(inHole(x, y), `${String(x)},${String(y)} reach ${String(r.reach)}`).toBe(false)
      if (y === 200 || y === 400) continue
      const cap = 0.5 * LONGEST * 10 * 2 ** levelOfFoot([x / 10, y / 10])
      const across = y > 200 && y < 400
      const forward = across && x < 200 ? 200 - x : 600 - x
      const back = across && x > 400 ? x - 400 : x
      const reach = Math.min(forward, back)
      if (reach >= cap) expect(r.reach).toBe(Infinity)
      else expect(r.reach).toBeCloseTo(reach, 9)
      checked++
    }
    expect(checked).toBeGreaterThan(2500)
    // none on the outline, also where the arrow would run along it (y = 0, y = 600)
    expect(all.some((r) => [0, 600].includes(r.foot[0] ?? 0))).toBe(false)
    expect(all.some((r) => [0, 600].includes(r.foot[1] ?? 0))).toBe(false)
    // an arrow of a coarse level beside the hole: no longer than twice its distance to it
    const beside = all.find((r) => r.foot[0] === 160 && r.foot[1] === 320)
    if (!beside) throw new Error('no foot at (160, 320)')
    expect(beside.reach).toBeCloseTo(40, 9)
    const scale = arrowScale(referenceSpeed(velocity, 3), 160)
    if (!scale) throw new Error('no scale')
    expect(arrowLength(scale, beside.speed, beside.reach)).toBeCloseTo(80, 9)
  })

  test('a_known_shear_gives_the_expected_lengths', () => {
    const g = 0.02
    const layer = (y: number) => (Math.floor(y / h) + 0.5) * h
    const velocity = velocityOf((_x, y) => [g * layer(y), 0, 0])
    const scale = arrowScale(referenceSpeed(velocity, 3), 40)
    if (!scale) throw new Error('no scale')
    let checked = 0
    for (const r of records(cutFeet(walker, velocity, box, { axis: 2, position: 250 }))) {
      const y = r.foot[1] ?? 0
      // the feet on the layers' borders take either layer's velocity
      if (y % h === 0) continue
      expect(r.dir).toEqual([1, 0, 0])
      expect(r.speed).toBeCloseTo(g * layer(y), 12)
      expect(r.colour).toBeCloseTo(g * layer(y), 12)
      // the speeds above the reference speed (the 99th percentile) as long as it
      const shown = Math.min(g * layer(y), scale.vmax)
      const expected = Math.min(scale.a * Math.log1p(shown / scale.v0), 2 * r.reach)
      expect(arrowLength(scale, r.speed, r.reach)).toBeCloseTo(expected, 9)
      checked++
    }
    expect(checked).toBeGreaterThan(3000)
  })

  test('zero_and_across_the_plane_draw_nothing_tiny_and_nan_are_finite', () => {
    const still = velocityOf(() => [0, 0, 0])
    expect(referenceSpeed(still, 3)).toBe(0)
    expect(cutFeet(walker, still, box, { axis: 2, position: 250 }).data.length).toBe(0)
    const across = velocityOf(() => [0, 0, 5])
    expect(cutFeet(walker, across, box, { axis: 2, position: 250 }).data.length).toBe(0)
    // nearly across: a short arrow of the speed in the plane, the colour of the whole speed
    const steep = velocityOf(() => [0.05, 0, 5])
    const scale = arrowScale(referenceSpeed(steep, 3), 40)
    if (!scale) throw new Error('no scale')
    for (const r of records(cutFeet(walker, steep, box, { axis: 2, position: 250 }))) {
      expect(r.speed).toBeCloseTo(0.05, 12)
      expect(arrowLength(scale, r.speed, r.reach)).toBeCloseTo(
        Math.min(scale.a * Math.log1p(0.05 / scale.v0), 2 * r.reach),
        12,
      )
      expect(speedPlace(r.colour, scale.vmax)).toBe(1)
    }
    for (const fn of [
      () => [1e-300, 0, 0],
      (x: number) => [x < 300 ? 1e3 : 1e-12, 0, 0],
      (x: number) => [x < 300 ? NaN : 2, 1, 0],
      () => [5e-324, 0, 0],
    ]) {
      const velocity = velocityOf(fn)
      const scale = arrowScale(referenceSpeed(velocity, 3), 40)
      if (!scale) throw new Error('no scale')
      for (const r of records(cutFeet(walker, velocity, box, { axis: 2, position: 250 }))) {
        expect([...r.foot, ...r.dir, r.speed, r.colour].every(Number.isFinite)).toBe(true)
        const length = arrowLength(scale, r.speed, r.reach)
        expect(length).toBeGreaterThanOrEqual(0)
        expect(length).toBeLessThanOrEqual(LONGEST * 40 * (1 + 1e-12))
        expect(speedPlace(r.speed, scale.vmax)).toBeLessThanOrEqual(1)
      }
    }
  })
})

describe('the arrows in the volume', () => {
  test('the_3d_grid_with_the_whole_velocity_and_a_hole', () => {
    // a box of 120 um a side, its hole [40, 80]^2 through z
    const m = holed((i, j) => i >= 2 && i <= 3 && j >= 2 && j <= 3, 120)
    const velocity = velocityOf(() => [3, -4, 12], m)
    const feet = volumeFeet(new TetWalker(m), velocity, box3(m.vertices))
    const all = records(feet)
    expect(feet.spacing).toBe(10)
    // the inner points of the grid, but those in the hole or on its walls and edges
    const square = (x: number, y: number) => x >= 40 && x <= 80 && y >= 40 && y <= 80
    expect(all.some((r) => square(r.foot[0] ?? 0, r.foot[1] ?? 0))).toBe(false)
    expect(all.length).toBe(11 ** 3 - 5 * 5 * 11)
    for (const r of all) {
      expect(r.dir[0]).toBeCloseTo(3 / 13, 12)
      expect(r.dir[1]).toBeCloseTo(-4 / 13, 12)
      expect(r.dir[2]).toBeCloseTo(12 / 13, 12)
      // in the volume both of the whole speed
      expect(r.speed).toBeCloseTo(13, 12)
      expect(r.colour).toBeCloseTo(13, 12)
    }
    expect(feet.counts[0]).toBe(all.length)
  })
})
