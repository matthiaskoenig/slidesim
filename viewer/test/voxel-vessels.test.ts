import { describe, expect, test } from 'vitest'
import { colormaps, sampleColormap } from '../src/gpu/colormap'
import { treeColour } from '../src/gpu3d/tubes'
import type { Vessels } from '../src/source/types'
import { pieceColours } from '../voxel/gpu/vessel-pass'
import { vesselChains } from '../voxel/gpu/vessel-tubes'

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
  test('pieces_in_a_line_of_one_radius_are_one_run_their_middles_along_it', () => {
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
    expect(Array.from(chains.at)).toEqual([0.125, 0.625])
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
})
