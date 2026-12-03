import { describe, expect, test } from 'vitest'
import { box3dMesh, fixtureGrid, GRID } from '../scripts/fixture-result'
import {
  ARROW_LENGTH,
  ARROW_LEVELS,
  ARROW_MAX_FEET,
  ARROW_MIN_PX,
  ARROW_SPACING,
  arrowFeet,
  arrowLength,
  arrowLevel,
  arrowScale,
  arrowSpacing,
  flowGeometry,
  maxSpeed,
  neighbours,
  sliceFlow,
  toBorder,
} from '../src/gpu/flow2d'
import { contourLevels, marchTriangles } from '../src/flow/pressure-levels'

/** `a[i]`, NaN past its end. */
const at = (a: ArrayLike<number>, i: number) => a[i] ?? NaN

const MESH = fixtureGrid()
const V = MESH.vertices.length / 2
const N = MESH.triangles.length / 3
const { x0: X0 } = GRID
const HEIGHT = 400

/** A pressure linear in x over the fixture's grid: 1000 Pa on the left, 200 on the right. */
const linearX = Float64Array.from({ length: V }, (_, v) => 1000 - (at(MESH.vertices, 2 * v) - X0))

/** `[q, 2]` the same velocity in every triangle. */
function uniform(vx: number, vy: number, cells = N): Float64Array {
  const out = new Float64Array(2 * cells)
  for (let c = 0; c < cells; c++) out.set([vx, vy], 2 * c)
  return out
}

describe('the pressure lines (flow/pressure-levels.ts)', () => {
  /** The segments of `marchTriangles` in 2D, `[s, 4]`. */
  const march = (
    points: Float64Array,
    triangles: Uint32Array,
    values: Float64Array,
    levels: number[],
    tol = 0,
  ) => marchTriangles(points, 2, triangles, values, levels, tol).segments

  test('the_round_levels_of_the_whole_mesh_and_their_step', () => {
    const mesh = { vertices: MESH.vertices, cells: MESH.triangles }
    const geometry = flowGeometry(mesh, { pressure: linearX, velocity: uniform(1, 0) })
    const shared = contourLevels(linearX)
    expect(geometry.levels).toEqual(shared?.levels)
    expect(geometry.step).toBe(shared?.step)
    // strictly inside 200 to 1000, a round step apart
    for (const level of geometry.levels) {
      expect(level).toBeGreaterThan(200)
      expect(level).toBeLessThan(1000)
      expect(level / geometry.step).toBeCloseTo(Math.round(level / geometry.step), 9)
    }
    // a pressure the same everywhere: none
    const flat = flowGeometry(mesh, { pressure: linearX.map(() => 7), velocity: uniform(1, 0) })
    expect(flat.levels).toEqual([])
    expect(flat.lines).toHaveLength(0)
  })

  test('a_linear_pressure_gives_straight_equally_spaced_lines', () => {
    const mesh = { vertices: MESH.vertices, cells: MESH.triangles }
    const {
      levels,
      step,
      lines: segments,
    } = flowGeometry(mesh, {
      pressure: linearX,
      velocity: uniform(1, 0),
    })
    expect(levels.length).toBeGreaterThan(4)
    expect(segments.length % 4).toBe(0)
    // each level: straight (x the level's own), across the whole height, nothing else
    const spans = levels.map(() => 0)
    for (let s = 0; s < segments.length; s += 4) {
      const [ax = 0, ay = 0, bx = 0, by = 0] = [0, 1, 2, 3].map((k) => at(segments, s + k))
      expect(Math.abs(ax - bx)).toBeLessThan(1e-9)
      const k = levels.findIndex((level) => Math.abs(1000 - (ax - X0) - level) < 1e-9)
      expect(k).toBeGreaterThanOrEqual(0)
      spans[k] = at(spans, k) + Math.abs(by - ay)
    }
    for (const span of spans) expect(span).toBeCloseTo(HEIGHT, 9)
    // equally spaced: the step, in um of x (1 Pa per um)
    const xs = levels.map((level) => X0 + 1000 - level)
    for (let k = 1; k < xs.length; k++) expect(at(xs, k) - at(xs, k - 1)).toBeCloseTo(-step, 9)
  })

  test('a_level_through_vertices_and_along_edges_has_no_duplicate_and_no_dot', () => {
    // the grid's left column (x = X0) has the pressure 1000 exactly: a level there runs along
    // the edges of the border, once; one at the middle column passes its two border vertices
    // (the inner ones are moved off it); a level at a single vertex gives no dot
    const segments = march(MESH.vertices, MESH.triangles, linearX, [1000, 600])
    const keys = new Set<string>()
    let along = 0
    for (let s = 0; s < segments.length; s += 4) {
      const p = [at(segments, s), at(segments, s + 1), at(segments, s + 2), at(segments, s + 3)]
      expect(Math.hypot(at(p, 2) - at(p, 0), at(p, 3) - at(p, 1))).toBeGreaterThan(0)
      const key = [Math.min(at(p, 1), at(p, 3)), Math.max(at(p, 1), at(p, 3)), p[0]].join(',')
      expect(keys.has(key)).toBe(false)
      keys.add(key)
      along += Math.abs(at(p, 3) - at(p, 1))
    }
    // the border column and the middle one, each once
    expect(along).toBeCloseTo(2 * HEIGHT, 9)
  })

  test('a_level_through_a_vertex_crosses_it_exactly', () => {
    // a fan about a vertex at the level, its neighbours on either side, at coordinates which do
    // not round evenly: each line through the centre ends at it bitwise, none of a rounding error
    const centre = [0.1 + 1 / 3, 0.7 - 1 / 7]
    const ring = 7
    const points = [...centre]
    const values = [5]
    for (let k = 0; k < ring; k++) {
      const angle = (2 * Math.PI * k) / ring + 0.3
      points.push(at(centre, 0) + 0.37 * Math.cos(angle), at(centre, 1) + 0.41 * Math.sin(angle))
      values.push(k % 3 === 0 ? 5 : k % 2 === 0 ? 3.3 + k / 10 : 6.1 + k / 9)
    }
    const triangles: number[] = []
    for (let k = 0; k < ring; k++) triangles.push(0, 1 + k, 1 + ((k + 1) % ring))
    const segments = march(
      Float64Array.from(points),
      Uint32Array.from(triangles),
      Float64Array.from(values),
      [5],
    )
    expect(segments.length).toBeGreaterThan(0)
    for (let s = 0; s < segments.length; s += 4) {
      const ends = [0, 2].map((k) => [at(segments, s + k), at(segments, s + k + 1)])
      const [a = [0, 0], b = [0, 0]] = ends
      expect(Math.hypot(at(b, 0) - at(a, 0), at(b, 1) - at(a, 1))).toBeGreaterThan(1e-6)
      for (const end of ends) {
        if (Math.hypot(at(end, 0) - at(centre, 0), at(end, 1) - at(centre, 1)) < 1e-6) {
          expect(end).toEqual(centre)
        }
      }
    }
  })

  test('a_level_at_a_vertex_with_both_neighbours_below_gives_no_dot', () => {
    // the crossing of the edge into the vertex (s = 1) and of the edge out of it (s = 0): the
    // vertex both times, bitwise (a + (b - a) is not b in f64 here)
    const [a, b] = [1 / 37, 24 / 41]
    expect(a + (b - a)).not.toBe(b)
    const points = Float64Array.of(b, b, a, 0.1, a, 0.7)
    const segments = march(points, Uint32Array.of(0, 1, 2), Float64Array.of(5, 1, 2), [5])
    expect(Array.from(segments)).toEqual([])
  })

  test('a_level_along_an_edge_is_drawn_once_whatever_is_beside_it', () => {
    // a and b on the level, c and d the third vertices of the two triangles beside their edge
    const points = Float64Array.of(0, 0, 1, 0, 0.5, 1, 0.5, -1)
    const triangles = Uint32Array.of(0, 1, 2, 1, 0, 3)
    for (const [c, d] of [
      [1, 2], // a ridge: both below
      [9, 8], // a valley: both above
      [1, 9], // a slope
    ] as const) {
      const segments = march(points, triangles, Float64Array.of(5, 5, c, d), [5])
      expect(Array.from(segments)).toHaveLength(4)
      expect([at(segments, 1), at(segments, 3)]).toEqual([0, 0])
      expect([
        Math.min(at(segments, 0), at(segments, 2)),
        Math.max(at(segments, 0), at(segments, 2)),
      ]).toEqual([0, 1])
    }
    // a triangle all on the level: an area, no line
    expect(march(points, triangles, Float64Array.of(5, 5, 5, 1), [5])).toHaveLength(4)
  })

  test('a_triangle_without_a_finite_value_has_no_line', () => {
    const values = linearX.slice()
    values.fill(NaN)
    expect(march(MESH.vertices, MESH.triangles, values, [500])).toHaveLength(0)
  })
})

describe('the feet of the flow arrows', () => {
  test('a_uniform_velocity_gives_parallel_equal_arrows_on_the_grid', () => {
    const s = 50
    const { feet, counts } = arrowFeet(MESH.vertices, MESH.triangles, uniform(3, -4), s)
    const n = feet.length / 4
    // every grid point inside the mesh: x multiples of 50 in (X0, X0 + 800), y in (Y0, Y0 + 400);
    // those on the outline have no reach, no arrow (as the 3D cut's)
    expect(n).toBe(15 * 7)
    expect(counts[0]).toBe(n)
    for (let f = 0; f < n; f++) {
      const [x, y, vx, vy] = [
        at(feet, 4 * f),
        at(feet, 4 * f + 1),
        at(feet, 4 * f + 2),
        at(feet, 4 * f + 3),
      ]
      expect(x / s).toBe(Math.round(x / s))
      expect(y / s).toBe(Math.round(y / s))
      expect([vx, vy]).toEqual([3, -4])
    }
  })

  test('the_coarser_levels_come_first_each_a_prefix', () => {
    const s = 10
    const { feet, counts } = arrowFeet(MESH.vertices, MESH.triangles, uniform(1, 0), s)
    expect(counts).toHaveLength(ARROW_LEVELS + 1)
    for (let k = 0; k <= ARROW_LEVELS; k++) {
      const step = s * 2 ** k
      const on = (x: number) => Number.isInteger(Math.round(x / s) / 2 ** k)
      for (let f = 0; f < feet.length / 4; f++) {
        const x = at(feet, 4 * f)
        const y = at(feet, 4 * f + 1)
        // the first counts[k] feet are those of the grid of spacing `step`, and only those
        expect(on(x) && on(y)).toBe(f < at(counts, k))
      }
      if (k > 0) expect(at(counts, k)).toBeLessThanOrEqual(at(counts, k - 1))
      expect(step).toBeGreaterThan(0)
    }
  })

  test('zero_velocity_gives_no_arrows', () => {
    const { feet, counts } = arrowFeet(MESH.vertices, MESH.triangles, uniform(0, -0), 10)
    expect(feet).toHaveLength(0)
    expect(Array.from(counts).every((c) => c === 0)).toBe(true)
  })

  test('a_foot_off_the_mesh_or_on_its_border_has_no_arrow', () => {
    // one triangle: the grid points inside it only, none on its edges
    const points = Float64Array.of(0, 0, 100, 0, 0, 100)
    const { feet } = arrowFeet(points, Uint32Array.of(0, 1, 2), Float64Array.of(1, 1), 25)
    const at = []
    for (let f = 0; f < feet.length / 4; f++) at.push([feet[4 * f], feet[4 * f + 1]])
    expect(at.sort()).toEqual([
      [25, 25],
      [25, 50],
      [50, 25],
    ])
  })

  test('the_spacing_is_the_stated_one_doubled_while_the_box_holds_too_many', () => {
    expect(arrowSpacing({ min: [0, 0], max: [800, 400] })).toBe(ARROW_SPACING)
    const big = { min: [0, 0], max: [1e5, 1e5] } as const
    const s = arrowSpacing({ min: [...big.min], max: [...big.max] })
    const count = (spacing: number) => (Math.floor(1e5 / spacing) + 1) ** 2
    expect(count(s)).toBeLessThanOrEqual(ARROW_MAX_FEET)
    expect(count(s / 2)).toBeGreaterThan(ARROW_MAX_FEET)
    expect(Math.log2(s / ARROW_SPACING) % 1).toBe(0)
  })

  test('the_level_shown_keeps_the_arrows_apart_on_the_screen', () => {
    // CSS px per um: 1 shows every 10 um as 10 px, too close: 40 um (40 px)
    expect(arrowLevel(10, 1)).toBe(2)
    expect(arrowLevel(10, 10)).toBe(0)
    for (const scale of [0.013, 0.1, 0.77, 1, 3.3, 24]) {
      const k = arrowLevel(10, scale)
      expect(10 * 2 ** k * scale).toBeGreaterThanOrEqual(ARROW_MIN_PX)
      if (k > 0) expect(10 * 2 ** (k - 1) * scale).toBeLessThan(ARROW_MIN_PX)
    }
    expect(arrowLevel(10, 1e-12)).toBe(ARROW_LEVELS)
  })
})

describe('the arrows kept inside the mesh', () => {
  const points = Float64Array.of(0, 0, 100, 0, 0, 100, 100, 100)
  const triangles = Uint32Array.of(0, 1, 2, 1, 3, 2)
  const across = neighbours(triangles, 4)

  test('the_neighbours_across_the_edges', () => {
    // the diagonal 1-2 is shared, the rest is border
    expect(Array.from(across)).toEqual([-1, 1, -1, -1, -1, 0])
  })

  test('the_distance_to_the_border_along_a_ray_across_triangles', () => {
    const far = Infinity
    // from (25, 25) in the first triangle, right through the diagonal into the second: 75
    expect(toBorder(points, triangles, across, 0, [25, 25], [1, 0], far)).toBeCloseTo(75, 12)
    expect(toBorder(points, triangles, across, 0, [25, 25], [-1, 0], far)).toBeCloseTo(25, 12)
    const d = Math.SQRT1_2
    expect(toBorder(points, triangles, across, 0, [25, 25], [d, d], far)).toBeCloseTo(
      75 * Math.SQRT2,
      9,
    )
    expect(toBorder(points, triangles, across, 0, [25, 25], [-d, -d], far)).toBeCloseTo(
      25 * Math.SQRT2,
      9,
    )
    // on the border, facing out: nothing
    expect(toBorder(points, triangles, across, 0, [0, 50], [-1, 0], far)).toBe(0)
    // beyond the cap: unbounded
    expect(toBorder(points, triangles, across, 0, [25, 25], [1, 0], 30)).toBe(Infinity)
  })

  test('a_foot_on_the_border_or_along_it_has_none_one_inside_its_nearer_distance', () => {
    // 50 um apart over the square: the feet of the left and right border reach 0, those of the
    // top and bottom one would run along it: none (as the 3D cut's, flow/arrow-border.ts); the
    // centre's (level 1 at least: its cap 0.4 * 50 * 2 = 40 um) is 50 um from the border both ways
    const velocity = Float64Array.of(1, 0, 1, 0)
    const { feet, extra } = arrowFeet(points, triangles, velocity, 50)
    expect(Array.from(feet)).toEqual([50, 50, 1, 0])
    expect(Array.from(extra)).toEqual([1, Infinity])
    // 20 um apart: a foot inside reaches the nearer border, along the arrow or back
    const fine = arrowFeet(points, triangles, velocity, 20)
    for (let f = 0; f < fine.feet.length / 4; f++) {
      const x = at(fine.feet, 4 * f)
      const reach = at(fine.extra, 2 * f + 1)
      expect([0, 100]).not.toContain(x)
      expect([0, 100]).not.toContain(at(fine.feet, 4 * f + 1))
      if (reach !== Infinity) expect(reach).toBeCloseTo(Math.min(x, 100 - x), 9)
    }
    expect(fine.feet.length / 4).toBe(16)
  })
})

describe('the length of an arrow', () => {
  test('a_log_of_the_speed_the_fastest_a_stated_share_of_the_spacing', () => {
    const scale = arrowScale(50, 40) ?? { a: NaN, v0: NaN }
    const { a, v0 } = scale
    expect(v0).toBeCloseTo(ARROW_LENGTH.v0Share * 50, 12)
    expect(arrowLength(50, scale)).toBeCloseTo(ARROW_LENGTH.longest * 40, 9)
    expect(arrowLength(0, scale)).toBe(0)
    expect(arrowLength(5, scale)).toBeCloseTo(a * Math.log(1 + 5 / v0), 12)
    // logarithmic: ten times faster is not ten times longer
    expect(arrowLength(50, scale) / arrowLength(5, scale)).toBeLessThan(2)
  })

  test('without_flow_there_is_no_scale', () => {
    expect(arrowScale(0, 40)).toBeUndefined()
    expect(arrowScale(NaN, 40)).toBeUndefined()
  })

  test('the_fastest_of_the_mesh', () => {
    expect(maxSpeed(Float64Array.of(3, 4, -6, 8, 0, 0), 2)).toBe(10)
    expect(maxSpeed(Float64Array.of(1, 2, 2), 3)).toBe(3)
    expect(maxSpeed(new Float64Array(), 2)).toBe(0)
  })
})

describe('the perfusion on the slice of a 3D result', () => {
  const BOX = box3dMesh(4)
  const VB = BOX.vertices.length / 3
  const NB = BOX.cells.length / 4
  // linear in x, y, z; the same velocity everywhere
  const pressure = Float64Array.from({ length: VB }, (_, v) => {
    const [x = 0, y = 0, z = 0] = [0, 1, 2].map((k) => at(BOX.vertices, 3 * v + k))
    return 900 - x + 0.5 * y - 0.25 * z
  })
  const velocity = new Float64Array(3 * NB)
  for (let c = 0; c < NB; c++) velocity.set([1, 2, 3], 3 * c)
  const flow = { pressure, velocity }

  test('the_in_plane_velocity_in_the_picture', () => {
    const z = sliceFlow(BOX, flow, { axis: 2, position: 210 })
    expect(z.velocity.length).toBe(2 * (z.triangles.length / 3))
    for (let q = 0; q < z.triangles.length / 3; q++) {
      expect([z.velocity[2 * q], z.velocity[2 * q + 1]]).toEqual([1, 2])
    }
    // across x: the picture is (y, -z)
    const x = sliceFlow(BOX, flow, { axis: 0, position: 300 })
    expect([x.velocity[0], x.velocity[1]]).toEqual([2, -3])
    // across y: (x, -z)
    const y = sliceFlow(BOX, flow, { axis: 1, position: 300 })
    expect([y.velocity[0], y.velocity[1]]).toEqual([1, -3])
    // the speed is the cell's whole speed: the arrows' colour and length
    for (const cut of [z, x, y]) for (const v of cut.speed) expect(v).toBe(Math.hypot(1, 2, 3))
    const feet = flowGeometry(BOX, flow, { axis: 0, position: 300 }).arrows
    expect(feet.extra.length).toBe((2 * feet.feet.length) / 4)
    for (let f = 0; f < feet.extra.length / 2; f++) {
      expect(at(feet.extra, 2 * f)).toBe(Math.hypot(1, 2, 3))
    }
  })

  test('the_pressure_of_the_cut_and_its_lines_where_the_plane_has_them', () => {
    // across y at 300: p = 1050 - x - 0.25 z, in the picture (x, -z): 1050 - px + 0.25 py
    const cut = sliceFlow(BOX, flow, { axis: 1, position: 300 })
    for (let p = 0; p < cut.pressure.length; p++) {
      const [px, py] = [at(cut.points, 2 * p), at(cut.points, 2 * p + 1)]
      expect(cut.pressure[p]).toBeCloseTo(1050 - px + 0.25 * py, 9)
    }
    const geometry = flowGeometry(BOX, flow, { axis: 1, position: 300 })
    expect(geometry.lines.length).toBeGreaterThan(0)
    for (let s = 0; s < geometry.lines.length; s += 2) {
      const [px, py] = [at(geometry.lines, s), at(geometry.lines, s + 1)]
      const p = 1050 - px + 0.25 * py
      expect(geometry.levels.some((level) => Math.abs(level - p) < 1e-9)).toBe(true)
    }
    // the levels are those of the whole mesh, whatever the plane
    expect(geometry.levels).toEqual(flowGeometry(BOX, flow, { axis: 2, position: 10 }).levels)
    expect(geometry.vmax).toBeCloseTo(Math.hypot(1, 2, 3), 12)
  })
})

describe('the geometry of a 2D result', () => {
  test('the_lines_the_arrows_and_the_fastest', () => {
    const mesh = { vertices: MESH.vertices, cells: MESH.triangles, dimension: 2 as const }
    const geometry = flowGeometry(mesh, { pressure: linearX, velocity: uniform(3, 4) })
    expect(geometry.levels).toEqual(contourLevels(linearX)?.levels)
    expect(geometry.lines.length).toBeGreaterThan(0)
    expect(geometry.vmax).toBe(5)
    expect(geometry.arrows.spacing).toBe(ARROW_SPACING)
    // the grid of 10 um inside the 800 x 400 um mesh: none on its outline
    expect(geometry.arrows.counts[0]).toBe(79 * 39)
  })
})
