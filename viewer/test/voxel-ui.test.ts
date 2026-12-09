// The voxel viewer's view state (voxel/ui/state.ts) and default colour ranges (voxel/ui/ranges.ts).
import { describe, expect, test } from 'vitest'
import type { VoxelImage, VoxelMeta } from '../voxel/store/meta'
import { defaultRange, formatRange, levelsIn } from '../voxel/ui/ranges'
import { decodeState, defaultState, encodeState, type ViewState } from '../voxel/ui/state'

function meta(levels: ([number, number] | null)[][]): VoxelMeta {
  const image: VoxelImage = {
    name: 'c',
    kind: 'field',
    levels: levels.map((ranges, level) => ({
      level,
      shape: [ranges.length, 8, 8, 8],
      scaleUm: 2 ** level,
      ranges,
    })),
  }
  return {
    href: 'x',
    grid: { minUm: [0, 0, 0], voxelUm: 1, dims: [8, 8, 8] },
    times: levels[0]?.map((_, t) => t) ?? [],
    fields: [image],
    properties: [],
    mriLevel: null,
  }
}

describe('ranges', () => {
  test('the_default_range_is_over_all_times_from_the_finest_full_level', () => {
    // level 0 at the first time only; levels 1 and 2 at every time: the finest of those, level 1,
    // whose means are closest to the data (level 2's are narrower), over all times
    const m = meta([
      [[0, 0.9], null, null],
      [
        [0, 0.6],
        [0.1, 0.8],
        [0.2, 0.7],
      ],
      [
        [0, 0.5],
        [0.1, 0.6],
        [0.2, 0.6],
      ],
    ])
    expect(defaultRange(m, 'c')).toEqual({ range: [0, 0.8], log: false, level: 1 })
  })

  test('log_is_the_default_past_three_decades', () => {
    const m = meta([
      [
        [0, 0],
        [1e-30, 0.5],
        [4e-6, 0.5],
      ],
    ])
    // the smallest positive low, but no more than six decades below the high
    expect(defaultRange(m, 'c')).toEqual({ range: [5e-7, 0.5], log: true, level: 0 })
    const linear = meta([[[0, 1], [0.5, 2], null]])
    expect(defaultRange(linear, 'c').log).toBe(false)
  })

  test('a_few_early_times_of_tiny_values_do_not_make_it_log', () => {
    // a bolus arriving: the first times span many decades, most span two
    const m = meta([
      [
        [0, 0],
        [1e-39, 0.5],
        [5e-3, 0.5],
        [4e-3, 0.5],
        [6e-3, 0.5],
      ],
    ])
    expect(defaultRange(m, 'c')).toEqual({ range: [0, 0.5], log: false, level: 0 })
  })

  test('the_levels_of_lines_and_iso_surfaces_lie_evenly_inside_the_range', () => {
    // n levels between the range's ends, the ends left out: evenly, or by decades on a log range
    expect(levelsIn({ range: [0, 100], log: false }, 4)).toEqual([20, 40, 60, 80])
    const log = levelsIn({ range: [1, 1e4], log: true }, 3)
    expect(log.map((l) => Math.round(Math.log10(l) * 1e9) / 1e9)).toEqual([1, 2, 3])
    expect(levelsIn({ range: [5, 5], log: false }, 3)).toEqual([])
  })

  test('a_range_is_written_with_its_scale', () => {
    expect(formatRange([5e-7, 0.5], true)).toBe('5e-7 to 0.5 (log)')
    expect(formatRange([0, 0.8], false)).toBe('0 to 0.8')
  })
})

describe('state', () => {
  test('the_url_state_round_trips', () => {
    const s: ViewState = {
      stores: ['http://a/result.zarr', 'http://b/result.zarr'],
      panels: [
        {
          store: 0,
          image: 'ged',
          view: 'volume',
          axis: 2,
          colormap: 'viridis',
          vessels: 'lines',
          vesselColour: 'tree',
        },
        {
          store: 1,
          image: 'mri',
          view: 'slice',
          axis: 0,
          colormap: 'grey',
          range: { range: [0, 1], log: false },
        },
      ],
      time: 12,
      slice: [100, 200, 300],
      orbit: { target: [1, 2, 3], yaw: 0.5, pitch: 0.25, distance: 1000 },
      zooms: { '2': { centre: [10, 20], umPerPixel: 2.5 } },
    }
    expect(decodeState(encodeState(s))).toEqual(s)
  })

  test('a_panel_of_the_url_with_a_bad_colormap_view_or_axis_is_dropped', () => {
    const text = JSON.stringify({
      stores: ['x'],
      time: 0,
      slice: [0, 0, 0],
      panels: [
        { store: 0, image: 'a', view: 'volume', axis: 2, colormap: 'viridis' },
        { store: 0, image: 'b', view: 'volume', axis: 2, colormap: 'nope' },
        { store: 0, image: 'c', view: 'sideways', axis: 2, colormap: 'grey' },
        { store: 0, image: 'd', view: 'slice', axis: 7, colormap: 'grey' },
        { store: '0', image: 'e', view: 'slice', axis: 0, colormap: 'grey' },
      ],
    })
    expect(decodeState(text).panels.map((p) => p.image)).toEqual(['a'])
  })

  test('a_panel_keeps_its_lines_iso_levels_and_flow_layers', () => {
    const text = JSON.stringify({
      stores: ['x'],
      time: 0,
      slice: [0, 0, 0],
      panels: [
        { store: 0, image: 'a', view: 'iso', axis: 2, colormap: 'viridis', iso: [1, 2] },
        {
          store: 0,
          image: 'b',
          view: 'slice',
          axis: 2,
          colormap: 'grey',
          lines: 'pressure',
          flow: { lines: true, arrows: true },
          cut: true,
        },
        { store: 0, image: 'c', view: 'iso', axis: 2, colormap: 'grey', iso: ['x'] },
        { store: 0, image: 'd', view: 'slice', axis: 2, colormap: 'grey', lines: 3 },
        { store: 0, image: 'e', view: 'volume', axis: 2, colormap: 'grey', cut: 'yes' },
        { store: 0, image: 'f', view: 'iso', axis: 2, colormap: 'grey', iso: [] },
        { store: 0, image: 'g', view: 'iso', axis: 2, colormap: 'grey', iso: [1, 2, 3, 4, 5] },
        { store: 0, image: 'h', view: 'slice', axis: 2, colormap: 'grey', flow: { lines: 1 } },
      ],
    })
    const panels = decodeState(text).panels
    expect(panels.map((p) => p.image)).toEqual(['a', 'b'])
    expect(panels[0]?.iso).toEqual([1, 2])
    expect(panels[1]?.lines).toBe('pressure')
    expect(panels[1]?.flow).toEqual({ lines: true, arrows: true })
    expect(panels[1]?.cut).toBe(true)
  })

  test('a_panel_keeps_how_it_draws_the_vessels_and_their_colour', () => {
    const text = JSON.stringify({
      stores: ['x'],
      time: 0,
      slice: [0, 0, 0],
      panels: [
        { store: 0, image: 'a', view: 'volume', axis: 2, colormap: 'viridis', vessels: 'lines' },
        {
          store: 0,
          image: 'b',
          view: 'iso',
          axis: 2,
          colormap: 'grey',
          vessels: 'none',
          vesselColour: 'tree',
        },
        { store: 0, image: 'c', view: 'volume', axis: 2, colormap: 'grey' },
        { store: 0, image: 'd', view: 'volume', axis: 2, colormap: 'grey', vessels: 'sticks' },
        { store: 0, image: 'e', view: 'iso', axis: 2, colormap: 'grey', vesselColour: 'red' },
      ],
    })
    const panels = decodeState(text).panels
    expect(panels.map((p) => p.image)).toEqual(['a', 'b', 'c'])
    expect(panels.map((p) => [p.vessels, p.vesselColour])).toEqual([
      ['lines', undefined],
      ['none', 'tree'],
      [undefined, undefined],
    ])
  })

  test('the_slice_zoom_is_kept_per_axis', () => {
    const s = decodeState(
      JSON.stringify({
        stores: [],
        time: 0,
        slice: [0, 0, 0],
        panels: [],
        zooms: { '0': { centre: [1, 2], umPerPixel: 3 }, '2': { centre: [4, 5], umPerPixel: 6 } },
      }),
    )
    expect(s.zooms?.['0']).toEqual({ centre: [1, 2], umPerPixel: 3 })
    expect(s.zooms?.['1']).toBeUndefined()
  })

  test('a_broken_url_state_falls_back_to_the_default', () => {
    expect(decodeState('not json')).toEqual(defaultState([]))
    expect(decodeState(undefined)).toEqual(defaultState([]))
  })
})
