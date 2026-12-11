import { describe, expect, test } from 'vitest'
import { TAG_COLOURS } from '../src/gpu/style'
import type { Vec3 } from '../src/gpu3d/orbit'
import { PICKED } from '../src/gpu3d/surface-pass'
import {
  MAX_TREES,
  seenVessel,
  treeColour,
  treeLabel,
  tubeSet,
  VesselState,
} from '../src/gpu3d/tubes'
import type { Box3 } from '../src/slice/plane'
import type { Vessels } from '../src/source/types'

const BOX: Box3 = { min: [0, 0, 0], max: [100, 100, 100] }

/** Vessels of `[start, end, radius, tree]` segments. */
function vessels(
  segments: [number[], number[], number, number][],
  trees = ['A', 'P', 'V', 'B'],
): Vessels {
  return {
    start: Float64Array.from(segments.flatMap(([a]) => a)),
    end: Float64Array.from(segments.flatMap(([, b]) => b)),
    radius: Float64Array.from(segments.map(([, , r]) => r)),
    tree: Uint32Array.from(segments.map(([, , , t]) => t)),
    trees,
  }
}

/** The tube `k` of a set: its two ends and their radii, its tree and its segment. */
function tube(set: ReturnType<typeof tubeSet>, k: number) {
  const g = Array.from(set.geometry.subarray(8 * k, 8 * k + 8))
  return {
    a: g.slice(0, 3),
    ra: g[3],
    b: g.slice(4, 7),
    rb: g[7],
    tree: set.tree[k],
    segment: set.segment[k],
  }
}

describe('the tubes of the vessel trees', () => {
  test('a_segment_without_a_continuation_is_a_cylinder_of_its_radius', () => {
    const set = tubeSet(vessels([[[10, 50, 50], [90, 50, 50], 5, 2]]), BOX)
    expect(set.count).toBe(1)
    expect(tube(set, 0)).toEqual({
      a: [10, 50, 50],
      ra: 5,
      b: [90, 50, 50],
      rb: 5,
      tree: 2,
      segment: 0,
    })
  })

  test('a_segment_narrows_to_the_widest_segment_which_continues_from_its_end', () => {
    const set = tubeSet(
      vessels([
        [[10, 50, 50], [50, 50, 50], 8, 0],
        [[50, 50, 50], [90, 50, 50], 3, 0],
        [[50, 50, 50], [50, 90, 50], 6, 0],
      ]),
      BOX,
    )
    expect([tube(set, 0).ra, tube(set, 0).rb]).toEqual([8, 6])
    // the children keep their own radius: nothing continues from their ends
    expect([tube(set, 1).ra, tube(set, 1).rb]).toEqual([3, 3])
    expect([tube(set, 2).ra, tube(set, 2).rb]).toEqual([6, 6])
  })

  test('segments_of_another_tree_at_the_same_point_are_not_joined', () => {
    const set = tubeSet(
      vessels([
        [[10, 50, 50], [50, 50, 50], 8, 0],
        [[50, 50, 50], [90, 50, 50], 3, 1],
      ]),
      BOX,
    )
    expect(tube(set, 0).rb).toBe(8)
  })

  test('the_segments_outside_the_box_are_left_out_those_which_reach_in_kept', () => {
    const set = tubeSet(
      vessels([
        // far outside
        [[200, 200, 200], [300, 200, 200], 5, 0],
        // outside, but its radius reaches into the box
        [[-4, 50, 50], [-4, 60, 50], 5, 1],
        // crosses the box
        [[-50, 50, 50], [150, 50, 50], 2, 2],
        // just outside: the radius does not reach
        [[-6, 50, 50], [-6, 60, 50], 5, 3],
      ]),
      BOX,
    )
    expect(Array.from(set.segment)).toEqual([1, 2])
    expect(Array.from(set.tree)).toEqual([1, 2])
  })

  test('a_segment_whose_numbers_are_not_finite_or_whose_radius_is_none_is_left_out', () => {
    const set = tubeSet(
      vessels([
        [[10, 50, 50], [NaN, 50, 50], 5, 0],
        [[10, 50, 50], [20, 50, 50], 0, 0],
        [[10, 50, 50], [20, 50, 50], Infinity, 0],
        [[10, 50, 50], [20, 50, 50], 1, 0],
      ]),
      BOX,
    )
    expect(Array.from(set.segment)).toEqual([3])
  })

  test('the_trees_past_those_the_filter_has_bits_for_are_left_out_and_said', () => {
    const trees = Array.from({ length: MAX_TREES + 2 }, (_, k) => `T${String(k)}`)
    const v = vessels(
      [
        [[10, 10, 10], [20, 20, 20], 1, 0],
        [[10, 10, 10], [20, 20, 20], 1, MAX_TREES],
        [[10, 10, 10], [20, 20, 20], 1, MAX_TREES + 1],
      ],
      trees,
    )
    const set = tubeSet(v, BOX)
    expect(Array.from(set.segment)).toEqual([0])
    expect(set.omitted).toEqual(['T32', 'T33'])
    const state = new VesselState()
    state.setBox(BOX)
    state.setVessels(v)
    expect(state.notice()).toBe(
      'The 3D view draws the first 32 vessel trees: T32, T33 are not drawn.',
    )
    state.setVessels(vessels([[[10, 10, 10], [20, 20, 20], 1, 0]]))
    expect(state.notice()).toBe('')
  })

  test('the_whole_trees_reach_beyond_the_box_which_the_depth_then_spans', () => {
    const v = vessels([
      [[-50, 50, 50], [150, 50, 50], 2, 2],
      [[200, 200, 200], [300, 200, 200], 5, 0],
    ])
    const state = new VesselState()
    state.setBox(BOX)
    state.setVessels(v)
    expect(state.tubes?.count).toBe(1)
    expect(state.depthBox(BOX)).toEqual(BOX)
    state.setWhole(true)
    expect(Array.from(state.tubes?.segment ?? [])).toEqual([0, 1])
    expect(state.tubes?.bounds).toEqual({ min: [-52, 48, 48], max: [305, 205, 205] })
    expect(state.depthBox(BOX)).toEqual({ min: [-52, 0, 0], max: [305, 205, 205] })
    state.setWhole(false)
    expect(state.tubes?.count).toBe(1)
  })

  test('ten_thousand_segments_in_a_few_tens_of_ms', () => {
    const n = 10_000
    const segments: [number[], number[], number, number][] = []
    for (let k = 0; k < n; k++) {
      const x = (k % 100) + 0.5
      const y = Math.floor(k / 100) + 0.5
      segments.push([[x, y, 0], [x, y, 1], 0.4, k % 4])
    }
    const v = vessels(segments)
    // the work's own CPU time (this worker is a process of its own), not the wall clock, which a
    // machine shared with simulations stretches: under four busy loops a CPU it passed 200 ms
    const started = process.cpuUsage()
    const set = tubeSet(v, BOX)
    const used = process.cpuUsage(started)
    expect((used.user + used.system) / 1000).toBeLessThan(200)
    expect(set.count).toBe(n)
  })
})

describe('what a pick sees of the vessels', () => {
  const eye: Vec3 = [0, 0, 100]
  const tissue = { point: [0, 0, 10] as Vec3, id: PICKED.surface }
  const id = PICKED.vessel + 7

  test('a_tube_nearer_than_the_tissue', () => {
    const tube = { point: [0, 0, 20] as Vec3, id }
    expect(seenVessel(tube, tissue, eye, 1, false)).toEqual({ point: [0, 0, 20], segment: 7 })
  })

  test('a_tube_behind_the_opaque_tissue_by_less_than_the_lift_is_not_seen_a_cap_is', () => {
    const behind: Vec3 = [0, 0, 9.5]
    expect(seenVessel({ point: behind, id }, tissue, eye, 1, false)).toBeUndefined()
    // a cap: drawn by the lift nearer, the same plane as the cut face
    expect(seenVessel({ point: behind, id: -id }, tissue, eye, 1, false)).toEqual({
      point: behind,
      segment: 7,
    })
    expect(seenVessel({ point: [0, 0, 8], id: -id }, tissue, eye, 1, false)).toBeUndefined()
  })

  test('through_see_through_tissue_any_tube_none_through_an_iso_surface', () => {
    const tube = { point: [0, 0, -50] as Vec3, id }
    expect(seenVessel(tube, tissue, eye, 1, true)?.segment).toBe(7)
    const iso = { point: [0, 0, 10] as Vec3, id: PICKED.iso }
    expect(seenVessel(tube, iso, eye, 1, true)).toBeUndefined()
  })

  test('no_tube_there_or_the_page', () => {
    expect(seenVessel({ point: [0, 0, 0], id: PICKED.none }, tissue, eye, 1, true)).toBeUndefined()
    const page = { point: undefined, id: PICKED.none }
    expect(seenVessel({ point: [0, 0, 0], id }, page, eye, 1, false)?.segment).toBe(7)
  })
})

describe('the colours and names of the trees', () => {
  test('the_four_trees_take_the_colours_of_their_walls', () => {
    const trees = ['A', 'P', 'V', 'B']
    expect(treeColour('A', trees)).toEqual(TAG_COLOURS.A_terminal)
    expect(treeColour('P', trees)).toEqual(TAG_COLOURS.P_terminal)
    expect(treeColour('V', trees)).toEqual(TAG_COLOURS.V_terminal)
    expect(treeColour('B', trees)).toEqual(TAG_COLOURS.bile_wall)
  })

  test('another_tree_takes_a_colour_of_its_own', () => {
    const trees = ['A', 'X', 'Y']
    const x = treeColour('X', trees)
    const y = treeColour('Y', trees)
    expect(x).not.toEqual(y)
    expect(x).not.toEqual(treeColour('A', trees))
  })

  test('the_trees_by_their_names', () => {
    expect(['A', 'P', 'V', 'B', 'X'].map(treeLabel)).toEqual([
      'Arterial',
      'Portal',
      'Venous',
      'Biliary',
      'X',
    ])
  })
})

describe('the fixture of many segments', () => {
  test('ten_thousand_segments_of_four_trees_joined_mostly_in_the_box', async () => {
    const { fixtureTrees } = await import('../scripts/fixture-result')
    const v = fixtureTrees(10_000, 600)
    expect(v.radius.length).toBe(10_000)
    expect(Array.from(new Set(v.tree))).toEqual([0, 1, 2, 3])
    const set = tubeSet(v, { min: [0, 0, 0], max: [600, 600, 600] })
    expect(set.count).toBeGreaterThan(5_000)
    // the same every time
    expect(fixtureTrees(10_000, 600).end).toEqual(v.end)
  })
})
