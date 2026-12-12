// The voxel viewer's view state (voxel/ui/state.ts), default colour ranges and time
// (voxel/ui/ranges.ts), and playback's clock (voxel/ui/playback.ts); the panel of a voxel store
// in the shell (src/ui/voxel-panel.ts).
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import { describe, expect, test, vi } from 'vitest'
import { ref } from 'vue'
import { fixtureVoxel } from '../scripts/fixture-voxel'
import { openVoxelSource } from '../src/source/voxel'
import { createVoxelPanel } from '../src/ui/voxel-panel'
import { DEFAULT_BUDGET, HELD_IN_PART, panelSentences, parseBudget } from '../src/ui/voxel-shell'
import {
  provenanceOf,
  type DeviceRecord,
  type InfrastructureRecord,
  type VoxelGrid,
  type VoxelImage,
  type VoxelMeta,
} from '../voxel/store/meta'
import { infrastructureFacts } from '../voxel/ui/run-record'
import { aheadAt, nextTime, PlaybackClock, timesAhead } from '../voxel/ui/playback'
import {
  defaultExtinction,
  defaultIsoLevels,
  defaultRange,
  defaultTime,
  formatRange,
  formatTotalRange,
  levelsIn,
  bulkLow,
  logLow,
  valueSample,
  VOLUME_DEPTH,
} from '../voxel/ui/ranges'
import {
  decodeState,
  defaultState,
  encodeState,
  timeNamed,
  type ViewState,
} from '../voxel/ui/state'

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
    vessels: false,
  }
}

describe("the volume's default extinction", () => {
  // the grid of the docs' run: 100 x 100 x 20 mm in voxels of 1000 um, and the same box finer
  const box = (voxelUm: number): VoxelGrid => ({
    minUm: [0, 0, 0],
    voxelUm,
    dims: [100, 100, 20].map((mm) => (mm * 1000) / voxelUm) as [number, number, number],
  })
  /** The opacity of one voxel of path at the top of the range. */
  const perVoxel = (voxelUm: number): number =>
    1 - Math.exp(-defaultExtinction(box(voxelUm)) * voxelUm)

  test('a_voxel_of_1000_um_of_the_docs_grid_is_about_as_opaque_as_before', () => {
    // the look the voxel viewer had at 1000 um: 0.05 per voxel
    expect(perVoxel(1000)).toBeGreaterThan(0.045)
    expect(perVoxel(1000)).toBeLessThan(0.055)
  })

  test('a_finer_grid_of_the_same_box_is_as_opaque_per_um', () => {
    // the tubes show through the volume at 200 um as at 1000 um: the same opacity a mm of path
    const ext = defaultExtinction(box(1000))
    for (const um of [500, 200, 100, 20]) expect(defaultExtinction(box(um))).toBeCloseTo(ext, 12)
    expect(perVoxel(200)).toBeLessThan(0.011)
  })

  test('a_ray_across_the_grid_s_mean_edge_has_the_same_depth_whatever_the_grid', () => {
    const grids: VoxelGrid[] = [box(1000), { minUm: [5, 5, 5], voxelUm: 2, dims: [300, 200, 50] }]
    for (const grid of grids) {
      const mean = Math.cbrt(grid.dims.reduce((p, d) => p * d * grid.voxelUm, 1))
      expect(defaultExtinction(grid) * mean).toBeCloseTo(VOLUME_DEPTH, 12)
    }
  })
})

describe('the range of a time course of the totals', () => {
  test('an_amount_reads_in_mol_with_one_si_prefix', () => {
    // 1 mM um^3 is 1 amol: 2.03e13 amol is 20.3 umol, both ends in the larger one's unit
    expect(formatTotalRange(0, 2.03e13, 'mM um^3')).toBe('0 to 20.3 µmol')
    expect(formatTotalRange(0, 1.72e12, 'mM um^3')).toBe('0 to 1.72 µmol')
    expect(formatTotalRange(3e5, 2.5e6, 'mM um^3')).toBe('0.3 to 2.5 pmol')
    expect(formatTotalRange(-5e3, 2e6, 'mM um^3/s')).toBe('-0.005 to 2 pmol/s')
    expect(formatTotalRange(0, 4e3, 'mM*um^3')).toBe('0 to 4 fmol')
  })

  test('other_units_read_as_they_are', () => {
    expect(formatTotalRange(0.1, 0.5, 'mM')).toBe('0.1 to 0.5 mM')
    expect(formatTotalRange(1, 2, 'um^3')).toBe('1 to 2 µm³')
    // a share (units 1) has none
    expect(formatTotalRange(0, 0.001, '1')).toBe('0 to 0.001')
  })
})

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

  test('the_extremes_of_the_stored_ranges_do_not_make_it_log', () => {
    // set 100 at 100 um: a voxel far from every vessel at 1e-44 mM at most times, the bulk from
    // 0.08 to 0.5 mM: without a sample of the values the range is linear (it opened on 5e-7 to
    // 0.5 mM log, every panel solid yellow)
    const m = meta([
      [
        [0, 0],
        [1e-44, 0.5],
        [2e-30, 0.5],
        [4e-21, 0.5],
      ],
    ])
    expect(defaultRange(m, 'c')).toEqual({ range: [0, 0.5], log: false, level: 0 })
    // a sample of the bulk (the coarsest level at the opening time): linear too
    const bulk = Float32Array.from({ length: 1000 }, (_, k) => 0.08 + (0.42 * k) / 999)
    bulk[0] = 1e-44
    expect(defaultRange(m, 'c', valueSample(bulk))).toEqual({
      range: [0, 0.5],
      log: false,
      level: 0,
    })
    // a low of a few molecules at every time reads as 0
    const tiny = meta([
      [
        [1e-40, 0.5],
        [1e-38, 0.4],
      ],
    ])
    expect(defaultRange(tiny, 'c').range).toEqual([0, 0.5])
  })

  test('log_where_the_bulk_of_the_sample_spans_more_than_three_decades', () => {
    const m = meta([
      [
        [0, 0],
        [1e-30, 0.5],
        [4e-6, 0.5],
      ],
    ])
    // log-uniform from 1e-6 to 0.5: its 1st percentile the low end, no more than six decades
    // below the high
    const decades = Float32Array.from({ length: 1001 }, (_, k) => 0.5 * 10 ** (-6 + (6 * k) / 1000))
    const choice = defaultRange(m, 'c', valueSample(decades))
    expect(choice.log).toBe(true)
    expect(choice.range[1]).toBe(0.5)
    expect(choice.range[0]).toBeGreaterThan(0.5e-6)
    expect(choice.range[0]).toBeLessThan(0.5e-5)
  })

  test('the_defaults_read_the_sample_without_sorting_it_again', () => {
    // a frame asks for every view's iso values: a sample of 51 600 values sorted again each time
    // took 10 to 19 ms a call, 20 to 40 ms a frame of an idle iso panel
    const sample = valueSample(Float32Array.from({ length: 51_600 }, (_, k) => (k % 997) / 1994))
    const m = meta([
      [
        [0, 0.5],
        [0, 0.5],
      ],
    ])
    const sort = vi.spyOn(Float64Array.prototype, 'sort')
    try {
      for (let k = 0; k < 10; k++) {
        defaultIsoLevels({ range: [0, 0.5], log: false }, sample, 3)
        defaultRange(m, 'c', sample)
      }
      expect(sort).not.toHaveBeenCalled()
    } finally {
      sort.mockRestore()
    }
  })

  test('log_asked_for_on_a_range_from_0_starts_at_the_bulk_s_low', () => {
    // ticking log on 0 to 0.5: at 0 every value is the top of a log scale, the panel solid
    const sample = valueSample(Float32Array.from({ length: 1001 }, (_, k) => (0.5 * k) / 1000))
    expect(logLow([0, 0.5], sample)).toBeCloseTo(0.005495, 6)
    expect(logLow([0, 0.5], undefined)).toBe(0.0005)
    expect(logLow([0.01, 0.5], sample)).toBe(0.01)
  })

  test('the_bulk_s_low_is_none_without_a_positive_value_below_the_high_end', () => {
    const sample = valueSample(Float32Array.from({ length: 1001 }, (_, k) => (0.5 * k) / 1000))
    expect(bulkLow(sample, 0.5)).toBeCloseTo(0.005495, 6)
    expect(bulkLow(undefined, 0.5)).toBeUndefined()
    expect(bulkLow(valueSample(Float32Array.of(0, 0, 1)), 0.5)).toBeUndefined()
  })

  test('the_default_iso_values_are_the_quartiles_of_the_sample', () => {
    // set 10000 at 200 um: its bulk from 0.32 to 0.45 mM on a range of 0 to 0.5: surfaces where
    // the values are, not at 0.125 and 0.25 below nearly all of them
    const bulk = Float32Array.from({ length: 1001 }, (_, k) => 0.32 + (0.13 * k) / 1000)
    const levels = defaultIsoLevels({ range: [0, 0.5], log: false }, valueSample(bulk), 3)
    expect(levels.map((v) => Math.round(v * 1e4) / 1e4)).toEqual([0.3525, 0.385, 0.4175])
    // NaN (no data) left out; without a sample, evenly inside the range
    const withNan = Float32Array.from([NaN, ...bulk, NaN])
    expect(defaultIsoLevels({ range: [0, 0.5], log: false }, valueSample(withNan), 3)).toEqual(
      levels,
    )
    expect(defaultIsoLevels({ range: [0, 0.4], log: false }, undefined, 3)).toEqual(
      levelsIn({ range: [0, 0.4], log: false }, 3),
    )
  })

  test('the_levels_of_lines_and_iso_surfaces_lie_evenly_inside_the_range', () => {
    // n levels between the range's ends, the ends left out: evenly, or by decades on a log range
    expect(levelsIn({ range: [0, 100], log: false }, 4)).toEqual([20, 40, 60, 80])
    const log = levelsIn({ range: [1, 1e4], log: true }, 3)
    expect(log.map((l) => Math.round(Math.log10(l) * 1e9) / 1e9)).toEqual([1, 2, 3])
    expect(levelsIn({ range: [5, 5], log: false }, 3)).toEqual([])
  })

  test('a_fresh_view_opens_at_the_time_its_image_shows_the_most', () => {
    // zero everywhere at first (the dose not arrived), the largest value at the second time of
    // the finest level written at every time (level 1; level 0's lone time does not decide)
    const m = meta([
      [[0, 9], null, null, null],
      [
        [0, 0],
        [0, 0.4],
        [0.1, 0.8],
        [0.2, 0.8],
      ],
    ])
    expect(defaultTime(m, 'c')).toBe(2)
    expect(
      defaultTime(
        meta([
          [
            [0, 0],
            [0, 0],
          ],
        ]),
        'c',
      ),
    ).toBe(0)
    expect(defaultTime(m, 'missing')).toBe(0)
    // ranges of no finite value: the first time
    expect(defaultTime(meta([[null, null, null]]), 'c')).toBe(0)
    // a property has no time of its own
    const property = meta([[[0, 1]]])
    const image = property.fields[0]
    if (!image) throw new Error('no image')
    expect(
      defaultTime({ ...property, fields: [], properties: [{ ...image, kind: 'property' }] }, 'c'),
    ).toBe(0)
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

  test('the_speed_and_loop_round_trip_in_the_url', () => {
    const s: ViewState = { ...defaultState(['http://a/result.zarr']), speed: 5, loop: true }
    expect(decodeState(encodeState(s))).toEqual(s)
    expect(decodeState(encodeState({ ...s, speed: 0.5, loop: false }))).toMatchObject({
      speed: 0.5,
      loop: false,
    })
    // a speed the viewer does not offer, a loop neither on nor off: the defaults
    const odd = JSON.stringify({ ...defaultState([]), speed: 3, loop: 'yes' })
    expect(decodeState(odd)).toEqual(defaultState([]))
  })

  test('a_state_without_a_time_says_so', () => {
    const text = JSON.stringify({ stores: ['x'], slice: [0, 0, 0], panels: [] })
    expect(decodeState(text).time).toBe(0)
    expect(timeNamed(text)).toBe(false)
    expect(timeNamed(encodeState(defaultState(['x'])))).toBe(true)
    expect(timeNamed(undefined)).toBe(false)
  })

  test('a_broken_url_state_falls_back_to_the_default', () => {
    expect(decodeState('not json')).toEqual(defaultState([]))
    expect(decodeState(undefined)).toEqual(defaultState([]))
  })
})

describe('playback', () => {
  test('the_times_ahead_are_a_second_s_worth_around_where_looping', () => {
    expect([0.5, 1, 2, 5, 10, 20].map(aheadAt)).toEqual([1, 1, 2, 5, 8, 8])
    expect(nextTime(3, 5, false)).toBe(4)
    expect(nextTime(4, 5, false)).toBeUndefined()
    expect(nextTime(4, 5, true)).toBe(0)
    expect(timesAhead(3, 5, false, 3)).toEqual([4])
    expect(timesAhead(3, 5, true, 3)).toEqual([4, 0, 1])
    // never the time shown, however many are asked for
    expect(timesAhead(1, 3, true, 8)).toEqual([2, 0])
  })

  test('the_clock_steps_on_its_beat_and_slows_where_a_step_waits', () => {
    const clock = new PlaybackClock(2, 0)
    expect(clock.interval).toBe(500)
    expect(clock.due(400)).toBe(false)
    expect(clock.due(495)).toBe(true)
    // on the beat: a frame after it does not shift the next
    for (const at of [510, 1000, 1505, 2000]) clock.stepped(at, false)
    expect(clock.due(2490)).toBe(false)
    expect(clock.due(2495)).toBe(true)
    expect(clock.slower()).toBeUndefined()
    expect(clock.waiting(2495)).toBe(false)
    // a step waiting for its bricks: waiting past the margin, the beat from it on after
    expect(clock.waiting(2700)).toBe(true)
    clock.stepped(3300, true)
    expect(clock.due(3700)).toBe(false)
    expect(clock.due(3795)).toBe(true)
    for (const at of [4300, 5100, 5900]) clock.stepped(at, true)
    // the last four intervals: 1300, 1000, 800, 800 ms
    expect(clock.slower()).toBeCloseTo(1000 / 975)
  })

  test('the_clock_started_again_forgets_a_hold', () => {
    // steps on time, then a minute hidden (or held by the user): the hold is no slow store
    const clock = new PlaybackClock(2, 0)
    for (const at of [500, 1000, 1500, 2000]) clock.stepped(at, false)
    clock.restart(62_000)
    expect(clock.waiting(62_100)).toBe(false)
    expect(clock.due(62_400)).toBe(false)
    expect(clock.due(62_500)).toBe(true)
    for (const at of [62_500, 63_000, 63_500, 64_000]) clock.stepped(at, false)
    expect(clock.slower()).toBeUndefined()
  })

  test('a_step_a_slow_frame_made_late_keeps_the_beat', () => {
    // frames about 100 ms apart (SwiftShader on one CPU): each step on the first frame past its
    // beat, 80 ms late, its time there all along; no slower rate, the beat kept
    const clock = new PlaybackClock(2, 0)
    for (const at of [580, 1080, 1570, 2090, 2580]) {
      expect(clock.due(at)).toBe(true)
      clock.stepped(at, false)
    }
    expect(clock.due(2991)).toBe(false)
    expect(clock.due(2992)).toBe(true)
    expect(clock.slower()).toBeUndefined()
    // a frame later than a whole beat: the beat from it on, no burst to catch up
    clock.stepped(3600, false)
    expect(clock.due(3600)).toBe(false)
    expect(clock.due(4092)).toBe(true)
  })

  test('frames_slower_than_the_speed_slow_the_steps_but_blame_no_store', () => {
    // a loaded machine: a frame every 450 ms at 5/s, each step's time there all along; the steps
    // come with the frames, the store kept up: no slower rate of the store
    const clock = new PlaybackClock(5, 0)
    for (let k = 1; k <= 8; k++) {
      expect(clock.due(450 * k)).toBe(true)
      expect(clock.stepped(450 * k, false)).toBe(false)
    }
    expect(clock.slower()).toBeUndefined()
    // the store late as well: its rate, as before
    for (let k = 1; k <= 4; k++) clock.stepped(3600 + 450 * k, true)
    expect(clock.slower()).toBeCloseTo(1000 / 450)
  })
})

describe('the machine of a run', () => {
  const machine = (device: Partial<DeviceRecord> = {}): InfrastructureRecord => ({
    host: 'gpu1',
    os: 'Ubuntu 24.04.5 LTS',
    kernel: '6.8.0-139-generic',
    cpu: 'AMD EPYC 7763 64-Core Processor',
    cores: 256,
    memory_bytes: 2 ** 41,
    devices: [
      {
        index: 0,
        name: 'NVIDIA GeForce RTX 4090',
        compute_capability: [8, 9],
        memory_bytes: 24 * 2 ** 30,
        driver: '13.0',
        cuda_runtime: '13.0',
        nvrtc: '13.0',
        pci_bus_id: '0000:41:00.0',
        uuid: 'GPU-5f3c2a10-1b2c-3d4e-5f60-718293a4b5c6',
        ...device,
      },
    ],
  })

  test('a_gpu_names_its_physical_card_by_its_pci_bus_and_uuid', () => {
    // device 0 of the process, card 1 of the host (CUDA_VISIBLE_DEVICES=1): the card by its ids
    const facts = infrastructureFacts(machine())
    expect(facts.map((f) => f.label)).toEqual([
      'Host',
      'System',
      'Kernel',
      'CPU',
      'Memory',
      'GPU 0',
      'PCI bus',
      'UUID',
      'Driver',
    ])
    const of = (label: string) => facts.find((f) => f.label === label)?.value
    expect(of('PCI bus')).toBe('0000:41:00.0')
    expect(of('UUID')).toBe('GPU-5f3c2a10-1b2c-3d4e-5f60-718293a4b5c6')
  })

  test('a_gpu_without_them_shows_none', () => {
    const facts = infrastructureFacts(machine({ pci_bus_id: null, uuid: null }))
    expect(facts.map((f) => f.label)).not.toContain('PCI bus')
    expect(facts.map((f) => f.label)).not.toContain('UUID')
  })

  test('a_record_with_the_card_s_ids_reads_and_one_without_them_too', () => {
    // the contract does not require them (they are null where the driver cannot tell them);
    // a store written before they were recorded has neither
    const record = machine()
    expect(provenanceOf({ infrastructure: record })?.infrastructure).toEqual(record)
    const before = machine()
    const device = before.devices[0] as Partial<DeviceRecord>
    delete device.pci_bus_id
    delete device.uuid
    expect(provenanceOf({ infrastructure: before })?.infrastructure).toEqual(before)
    const wrong = machine({ uuid: 7 as unknown as string })
    expect(provenanceOf({ infrastructure: wrong })?.infrastructure).toBeUndefined()
  })
})

describe('the budget of the atlas', () => {
  test('a_panel_held_in_part_at_rest_says_so_and_what_its_layers_say', () => {
    expect(HELD_IN_PART).toBe(
      'The GPU budget holds the picture only in part: open with a larger budget (MiB).',
    )
    expect(panelSentences(0, [], false)).toEqual([])
    expect(panelSentences(46, [], false)).toEqual([HELD_IN_PART])
    // playing, playback's note says it of the times played
    expect(panelSentences(46, [], true)).toEqual([])
    // the layers' clauses as sentences, also while playing
    const iso = 'iso-surfaces cut at 100 triangles: fewer values, or a smaller grid'
    expect(panelSentences(3, [iso], true)).toEqual([
      'Iso-surfaces cut at 100 triangles: fewer values, or a smaller grid.',
    ])
    expect(panelSentences(3, [iso], false)).toEqual([
      HELD_IN_PART,
      'Iso-surfaces cut at 100 triangles: fewer values, or a smaller grid.',
    ])
  })

  test('a_budget_which_is_no_number_of_mib_above_0_is_said_and_the_default_used', () => {
    expect(DEFAULT_BUDGET).toBe(256)
    expect(parseBudget(undefined)).toEqual({ value: 256, note: '' })
    expect(parseBudget('')).toEqual({ value: 256, note: '' })
    expect(parseBudget('512')).toEqual({ value: 512, note: '' })
    expect(parseBudget('64.5')).toEqual({ value: 64.5, note: '' })
    for (const text of ['abc', '-5', '0', 'Infinity']) {
      expect(parseBudget(text)).toEqual({
        value: 256,
        note: `The budget ${text} is not a number of MiB above 0: 256 MiB are used.`,
      })
    }
  })
})

describe('the panel of a voxel store', () => {
  test('a_voxel_panel_s_default_range_is_all_times_of_the_finest_level_written_everywhere', async () => {
    // level 0 of ged written at the first time only: level 1 is the finest written at every time
    const value = (level: number, t: number, x: number, y: number, z: number): number =>
      1 + level * 1000 + t * 100 + x + 3 * y + 7 * z
    const dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-panel-'))
    try {
      await fixtureVoxel(join(dir, 'a.zarr'), {
        grid: { minUm: [0, 0, 0], voxelUm: 10, dims: [16, 16, 8] },
        times: [0, 60, 120],
        fields: [{ name: 'ged', levels: 2, value, written: (level, t) => level > 0 || t === 0 }],
      })
      const source = await openVoxelSource(new FileSystemStore(join(dir, 'a.zarr')))
      const t = ref(1)
      const panel = createVoxelPanel('field:ged', {
        source,
        t,
        scales: {},
        sample: () => undefined,
        slice: ref('z:40'),
        ready: () => false,
        probe: ref(),
      })
      expect(panel.rangeMode).toBe('all')
      expect(panel.log).toBe(false)
      // level 1 (8 x 8 x 4 voxels) over the three times: 1 + 1000 at t 0 to the most at t 2
      const all = source.extent('field:ged', 'all')
      expect(all).toEqual([1001, 1001 + 200 + 7 + 3 * 7 + 7 * 3])
      expect(panel.range).toEqual(all)
      expect(panel.rangeNote).toBe('Range of all 3 times')
      // this time: level 1's at t 1
      panel.rangeMode = 'time'
      expect(panel.range).toEqual(source.extent('field:ged', 1))
      expect(panel.range).toEqual([1101, 1101 + 49])
      panel.dispose()
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})
