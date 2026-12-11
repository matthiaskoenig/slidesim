import { describe, expect, test } from 'vitest'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { MAX_TREES, treeColour, tubeSet, tubesWithin } from '../src/gpu3d/tubes'
import type { Vessels } from '../src/source/types'
import { pieceColours, piecesWithin } from '../voxel/gpu/vessel-pass'
import { chainHit, vesselChains } from '../voxel/gpu/vessel-tubes'

const VESSELS: Vessels = {
  start: Float64Array.from([0, 0, 0, 1, 1, 1, 2, 2, 2]),
  end: Float64Array.from([1, 1, 1, 2, 2, 2, 3, 3, 3]),
  radius: Float64Array.from([5, 4, 3]),
  tree: Uint32Array.from([0, 3, 2]),
  trees: ['A', 'P', 'V', 'B'],
}

/** The bytes r, g, b, a of a packed colour (r the low byte). */
const bytes = (c: number | undefined) => [0, 8, 16, 24].map((s) => ((c ?? 0) >>> s) & 255)

describe('the colours of the vessel pieces', () => {
  test('by_their_lumen_concentration_through_the_colormap_else_by_tree', () => {
    const values = Float32Array.from([0, 10, NaN])
    const colours = pieceColours(VESSELS, values, [0, 10], false, 'viridis')
    const top = sampleColormap(colormaps.viridis, 1).map(Math.round)
    const bottom = sampleColormap(colormaps.viridis, 0).map(Math.round)
    expect(bytes(colours[0])).toEqual([...bottom, 255])
    expect(bytes(colours[1])).toEqual([...top, 255])
    // no value: the colour of its tree
    expect(bytes(colours[2])).toEqual([...treeColour('V', VESSELS.trees), 255])
  })

  test('by_tree_without_values', () => {
    const colours = pieceColours(VESSELS, undefined, [0, 10], false, 'viridis')
    expect(Array.from(colours, bytes)).toEqual(
      ['A', 'B', 'V'].map((name) => [...treeColour(name, VESSELS.trees), 255]),
    )
  })

  test('log_places_a_value_by_its_logarithm', () => {
    const colours = pieceColours(VESSELS, Float32Array.from([10, 1, 100]), [1, 100], true, 'grey')
    const mid = sampleColormap(colormaps.grey, 0.5).map(Math.round)
    expect(bytes(colours[0])).toEqual([...mid, 255])
  })
})

/** Vessels of `[start, end, radius, tree]` pieces. */
function pieces(list: [number[], number[], number, number][]): Vessels {
  return {
    start: Float64Array.from(list.flatMap(([a]) => a)),
    end: Float64Array.from(list.flatMap(([, b]) => b)),
    radius: Float64Array.from(list.map(([, , r]) => r)),
    tree: Uint32Array.from(list.map(([, , , t]) => t)),
    trees: ['A', 'P', 'V', 'B'],
  }
}

describe('the runs of pieces along straight vessels', () => {
  test('a_pick_on_a_run_names_the_piece_of_the_run_there', () => {
    // a run of three pieces of tree P (one given out of order), and one of tree V of its own
    const vessels = pieces([
      [[100, 0, 0], [300, 0, 0], 50, 1],
      [[0, 0, 0], [100, 0, 0], 50, 1],
      [[300, 0, 0], [400, 0, 0], 50, 1],
      [[0, 500, 0], [100, 500, 0], 20, 2],
    ])
    const chains = vesselChains(vessels)
    const piece = (run: number, um: [number, number, number]) =>
      chainHit(chains, vessels, run, um)?.segment
    // on the run's axis or on its wall (off the axis), the piece whose stretch it lies in
    expect(piece(0, [50, 0, 50])).toBe(1)
    expect(piece(0, [100, 0, 0])).toBe(0)
    expect(piece(0, [299, 40, 0])).toBe(0)
    expect(piece(0, [350, 0, -50])).toBe(2)
    // a cap a little beyond either end: the end piece
    expect(piece(0, [-2, 0, 0])).toBe(1)
    expect(piece(0, [402, 0, 0])).toBe(2)
    expect(chainHit(chains, vessels, 1, [50, 520, 0])).toEqual({
      segment: 3,
      tree: 'V',
      radius: 20,
    })
    expect(chainHit(chains, vessels, 0, [200, 50, 0])).toEqual({
      segment: 0,
      tree: 'P',
      radius: 50,
    })
    // no such run
    expect(chainHit(chains, vessels, 2, [0, 0, 0])).toBeUndefined()
    expect(chainHit(chains, vessels, -1, [0, 0, 0])).toBeUndefined()
  })

  test('pieces_in_a_line_of_one_radius_are_one_run_their_starts_along_it', () => {
    // given out of order: the run follows the pieces from its first
    const chains = vesselChains(
      pieces([
        [[100, 0, 0], [400, 0, 0], 50, 0],
        [[0, 0, 0], [100, 0, 0], 50, 0],
      ]),
    )
    expect(Array.from(chains.vessels.start)).toEqual([0, 0, 0])
    expect(Array.from(chains.vessels.end)).toEqual([400, 0, 0])
    expect(Array.from(chains.vessels.radius)).toEqual([50])
    expect(Array.from(chains.first)).toEqual([0, 2])
    expect(Array.from(chains.pieces)).toEqual([1, 0])
    expect(Array.from(chains.at)).toEqual([0, 0.25])
  })

  test('a_branch_a_bend_a_new_radius_or_another_tree_ends_a_run', () => {
    const chains = vesselChains(
      pieces([
        // 0 -> 1 straight, then a branch at (200, 0, 0): 2 and 3 start there
        [[0, 0, 0], [100, 0, 0], 50, 0],
        [[100, 0, 0], [200, 0, 0], 50, 0],
        [[200, 0, 0], [300, 0, 0], 50, 0],
        [[200, 0, 0], [200, 100, 0], 20, 0],
        // a bend: 4 then 5 at a right angle
        [[0, 500, 0], [100, 500, 0], 10, 1],
        [[100, 500, 0], [100, 600, 0], 10, 1],
        // a new radius: 6 then 7, in a line
        [[0, 900, 0], [100, 900, 0], 10, 2],
        [[100, 900, 0], [200, 900, 0], 8, 2],
        // another tree at the same point: 8 (tree 2) then 9 (tree 3)
        [[0, 990, 0], [100, 990, 0], 5, 2],
        [[100, 990, 0], [200, 990, 0], 5, 3],
      ]),
    )
    const runs = Array.from({ length: chains.first.length - 1 }, (_, r) =>
      Array.from(chains.pieces.subarray(chains.first[r], chains.first[r + 1])),
    )
    expect(runs).toEqual([[0, 1], [2], [3], [4], [5], [6], [7], [8], [9]])
  })

  test('the_runs_tubes_have_the_radii_of_the_pieces_tubes_everywhere', () => {
    // along x: ten pieces of 100 um then one of 50 um (a narrowing); along y: five of 80 um to a
    // branch of 60 and 40 um; along z: four of 30 um, the last at the end of its tree
    const list: [number[], number[], number, number][] = []
    for (let k = 0; k < 10; k++) list.push([[200 * k, 0, 0], [200 * (k + 1), 0, 0], 100, 0])
    list.push([[2000, 0, 0], [2200, 0, 0], 50, 0])
    for (let k = 0; k < 5; k++) list.push([[0, 5000 + 100 * k, 0], [0, 5100 + 100 * k, 0], 80, 1])
    list.push([[0, 5500, 0], [0, 5600, 0], 60, 1])
    list.push([[0, 5500, 0], [100, 5500, 0], 40, 1])
    for (let k = 0; k < 4; k++) list.push([[0, 0, 9000 + 50 * k], [0, 0, 9050 + 50 * k], 30, 2])
    const vessels = pieces(list)
    const each = tubeSet(vessels)
    const runs = tubeSet(vesselChains(vessels).vessels)
    /** The radius at `p` of the tube of `set` whose axis holds it (between its ends' radii). */
    const radiusAt = (set: ReturnType<typeof tubeSet>, p: number[]): number[] => {
      const found: number[] = []
      for (let k = 0; k < set.count; k++) {
        const g = Array.from(set.geometry.subarray(8 * k, 8 * k + 8))
        const a = g.slice(0, 3)
        const b = g.slice(4, 7)
        const ab = [0, 1, 2].map((i) => (b[i] ?? 0) - (a[i] ?? 0))
        const ap = [0, 1, 2].map((i) => (p[i] ?? 0) - (a[i] ?? 0))
        const length2 = ab.reduce((sum, v) => sum + v * v, 0)
        const t = ab.reduce((sum, v, i) => sum + v * (ap[i] ?? 0), 0) / length2
        const off = Math.hypot(...ap.map((v, i) => v - t * (ab[i] ?? 0)))
        if (t >= 0 && t <= 1 && off < 1e-6)
          found.push((g[3] ?? 0) + t * ((g[7] ?? 0) - (g[3] ?? 0)))
      }
      return found
    }
    for (const [a, b] of list) {
      for (const f of [0.1, 0.3, 0.5, 0.7, 0.9]) {
        const p = [0, 1, 2].map((i) => (a[i] ?? 0) + f * ((b[i] ?? 0) - (a[i] ?? 0)))
        const want = radiusAt(each, p)
        const got = radiusAt(runs, p)
        expect(want).toHaveLength(1)
        expect(got).toHaveLength(1)
        expect(got[0]).toBeCloseTo(want[0] ?? NaN, 9)
      }
    }
  })
})

describe('the vessel pieces counted', () => {
  // the grid's box from 0 to 1000 um; outside it below x = 0
  const grid = {
    min: [0, 0, 0] as [number, number, number],
    max: [1000, 1000, 1000] as [number, number, number],
  }

  test('the_tubes_counted_are_the_tubes_drawn_at_a_narrowing', () => {
    // a narrow piece (10 um) 50 um outside the grid, ending where a wide one (100 um) starts:
    // its tube is a cone to 100 um, which reaches into the grid; a piece of a tree past those
    // drawn, inside the grid, and a piece of no radius are not drawn
    const trees = Array.from({ length: MAX_TREES + 1 }, (_, i) => `T${String(i)}`)
    const vessels: Vessels = {
      ...pieces([
        [[-300, 500, 500], [-60, 500, 500], 10, 1],
        [[-60, 500, 500], [-200, 700, 500], 100, 1],
        [[100, 100, 100], [200, 100, 100], 20, MAX_TREES],
        [[300, 300, 300], [400, 300, 300], 0, 0],
        [[500, 500, 500], [600, 500, 500], 30, 0],
      ]),
      trees,
    }
    const drawn = tubeSet(vessels, grid)
    expect(Array.from(drawn.segment)).toEqual([0, 1, 4])
    expect(tubesWithin(vessels, grid)).toBe(drawn.count)
    // as lines: every piece of finite ends within the grid, of any tree and radius, none beside it
    expect(piecesWithin(vessels, grid)).toBe(3)
  })
})
