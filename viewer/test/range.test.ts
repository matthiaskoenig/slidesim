import { describe, expect, test } from 'vitest'
import type { MeshSource } from '../src/source/types'
import {
  allTimesNote,
  LOG_DECADES,
  logApplies,
  logRange,
  logRatio,
  normaliser,
  rangeOfAllTimes,
  resolveRange,
  round3,
  scaleNote,
  scaleOf,
  unionOf,
} from '../src/ui/range'

describe('range modes', () => {
  const frame: [number, number] = [1, 2]
  const all: [number, number] = [0.5, 4]

  test('auto_per_time_is_the_frame', () => {
    expect(resolveRange({ mode: 'time', frame, all, fixed: [7, 8] })).toEqual(frame)
  })

  test('auto_over_all_times_once_known', () => {
    expect(resolveRange({ mode: 'all', frame, all, fixed: [7, 8] })).toEqual(all)
    // while it loads, the frame's
    expect(resolveRange({ mode: 'all', frame, all: undefined, fixed: [7, 8] })).toEqual(frame)
  })

  test('fixed_is_what_was_entered', () => {
    expect(resolveRange({ mode: 'fixed', frame, all, fixed: [7, 8] })).toEqual([7, 8])
    // a value which is no number is not taken
    expect(resolveRange({ mode: 'fixed', frame, all, fixed: [NaN, 8] })).toEqual(frame)
  })

  test('nothing_known_is_zero_to_one', () => {
    expect(resolveRange({ mode: 'time', frame: undefined, all, fixed: [7, 8] })).toEqual([0, 1])
  })

  test('union_skips_frames_without_values', () => {
    expect(unionOf([[1, 2], null, [-1, 0]])).toEqual([-1, 2])
    expect(unionOf([null])).toBeUndefined()
  })

  test('a_range_of_all_times_says_how_many', () => {
    expect(allTimesNote(3)).toBe('Range of all 3 times')
    expect(allTimesNote(1)).toBe('Range of the one time')
  })

  test('round3', () => {
    expect(round3(1.23456)).toBe(1.23)
    expect(round3(-0.0012345)).toBe(-0.00123)
  })
})

describe('range of all times from the stored extents', () => {
  const S = { kind: 'field', id: 'S' } as const
  /** A source whose frames cannot be read; its extents are `table`, a row per time. */
  function source(table: number[]): MeshSource {
    const fail = () => Promise.reject(new Error('a frame was loaded'))
    return {
      field: fail,
      cells: fail,
      extents: () => Promise.resolve(Float64Array.from(table)),
    } as unknown as MeshSource
  }

  test('range_of_all_times_reads_extents_only', async () => {
    const s = source([1, 2, -1, 0, NaN, NaN, 3, 5])
    // a time without a finite value joins nothing
    expect(await rangeOfAllTimes(s, S, 4)).toEqual([-1, 5])
    expect(await rangeOfAllTimes(s, S, 0)).toBeUndefined()
    expect(await rangeOfAllTimes(source([NaN, NaN]), S, 1)).toBeUndefined()
  })

  test('extents_of_a_growing_run', async () => {
    // rows of times not written yet are NaN in the store; the store may also hold rows beyond
    // the `written` the source has: they are not taken
    const s = source([1, 2, 0, 3, NaN, NaN, NaN, NaN])
    expect(await rangeOfAllTimes(s, S, 2)).toEqual([0, 3])
    expect(await rangeOfAllTimes(s, S, 4)).toEqual([0, 3])
    expect(await rangeOfAllTimes(source([1, 2, 0, 3, -4, 1, 8, 9]), S, 3)).toEqual([-4, 3])
    // the range widens when a time is written
    expect(await rangeOfAllTimes(source([1, 2, 0, 3, -4, 1, 8, 9]), S, 4)).toEqual([-4, 9])
  })
})

describe('a log colour scale', () => {
  test('log_on_a_range_from_0_starts_at_the_smallest_positive_value', () => {
    // an FEM field of 0 somewhere (at t = 0 everywhere): log from 0 would put every value at the
    // top; its low end is the smallest positive value, and the values below it the first colour
    const scale = logRange([0, 10], 1e-3)
    expect(scale).toEqual({ range: [1e-3, 10], low: 'least' })
    const normalise = normaliser(scale.range, true)
    expect(normalise(0)).toBe(0)
    expect(Math.abs(normalise(1) - 0.75)).toBeLessThanOrEqual(1e-12)
    expect(normalise(1e-3)).toBe(0)
    expect(normalise(10)).toBe(1)
    // below the low end, and beyond the high one: clamped, never NaN
    expect(normalise(-5)).toBe(0)
    expect(normalise(100)).toBe(1)
  })

  test('a_range_above_0_stays_as_it_is', () => {
    expect(logRange([2, 10], 0.5)).toEqual({ range: [2, 10], low: 'range' })
    expect(logRange([2, 10], undefined)).toEqual({ range: [2, 10], low: 'range' })
  })

  test('without_a_least_value_log_starts_six_decades_below_the_high_end', () => {
    // "Auto, all times" and a fixed range from 0: no value of the time shown sets the low end
    expect(logRange([0, 10], undefined)).toEqual({ range: [1e-5, 10], low: 'decades' })
    // the least positive value at the high end: no width, the same
    expect(logRange([0, 10], 10)).toEqual({ range: [1e-5, 10], low: 'decades' })
    expect(logRange([-4, 10], undefined)).toEqual({ range: [1e-5, 10], low: 'decades' })
  })

  test('every_log_range_spans_at_most_30_decades', () => {
    expect(LOG_DECADES).toBe(30)
    // a node at 1e-40 (a decay, a solver's underflow): as the low end of the range itself, or as
    // the least positive value of a range from 0, it is lifted to 30 decades below the top
    for (const scale of [logRange([1e-40, 1], undefined), logRange([0, 1], 1e-40)]) {
      expect(scale.low).toBe('floor')
      expect(Math.abs(scale.range[0] / 1e-30 - 1)).toBeLessThan(1e-12)
      expect(scale.range[1]).toBe(1)
      // the ratio the shaders take is finite in f32, the places never NaN
      const ratio = logRatio(scale.range, true)
      expect(Number.isFinite(Math.fround(ratio))).toBe(true)
      const normalise = normaliser(scale.range, true)
      for (const v of [0, 1e-40, 1e-30, 1e-15, 1, 2]) expect(Number.isNaN(normalise(v))).toBe(false)
      expect(normalise(1e-15)).toBeCloseTo(0.5, 12)
    }
    expect(logRange([2e-39, 1000], undefined)).toEqual({ range: [1e-27, 1000], low: 'floor' })
  })

  test('a_range_without_positive_values_is_never_log', () => {
    expect(logRange([-3, 0], undefined)).toEqual({ range: [-3, 0], low: 'range' })
    expect(logApplies([-3, 0])).toBe(false)
    expect(logApplies([0, 1])).toBe(false)
    expect(logApplies([1, 1])).toBe(false)
    expect(logApplies([1e-3, 10])).toBe(true)
    // a log asked for where it cannot be: the linear places
    expect(normaliser([-3, 0], true)(-1.5)).toBe(0.5)
  })

  test('the_shaders_take_the_ratio_of_the_ends_in_log_and_0_in_linear', () => {
    expect(logRatio([1e-3, 10], true)).toBe(10 / 1e-3)
    expect(logRatio([1e-3, 10], false)).toBe(0)
    expect(logRatio([0, 10], true)).toBe(0)
    expect(scaleOf([1e-3, 10], true)).toBe('log')
    expect(scaleOf([0, 10], true)).toBe('linear')
    expect(scaleOf([1e-3, 10], false)).toBe('linear')
  })

  test('a_nearly_flat_log_range_places_its_values_linearly', () => {
    // hi / lo within 1e-3 of 1: log and linear differ by less than (hi / lo - 1) / 8, and a log
    // of f32 so near 1 is noise (log-place.wgsl): the place is the linear one
    const range: [number, number] = [1, 1.0005]
    expect(normaliser(range, true)(1.00025)).toBe(normaliser(range, false)(1.00025))
    expect(Math.abs(normaliser([1, 1.01], true)(1.005) - 0.5)).toBeGreaterThan(1e-4)
    // one rule for the legend, the status and the shaders: such a range is drawn linear
    expect(logRatio(range, true)).toBe(0)
    expect(scaleOf(range, true)).toBe('linear')
    expect(scaleNote(logRange(range, undefined), true, 'the least value above 0')).toBe(
      'linear: the range is too narrow for log',
    )
    expect(logRatio([1, 1.01], true)).toBe(1.01)
    expect(scaleOf([1, 1.01], true)).toBe('log')
  })

  test('the_note_names_the_rule_which_set_the_low_end', () => {
    const least = 'the least value above 0'
    expect(scaleNote(logRange([0, 10], 1e-3), false, least)).toBe('')
    expect(scaleNote(logRange([2, 10], undefined), true, least)).toBe('log')
    expect(scaleNote(logRange([0, 10], 1e-3), true, least)).toBe('log from the least value above 0')
    expect(scaleNote(logRange([0, 10], undefined), true, least)).toBe('log over 6 decades')
    expect(scaleNote(logRange([0, 1], 1e-40), true, least)).toBe('log over 30 decades')
    // a voxel panel without the bulk's low end: three decades
    expect(logRange([0, 10], undefined, 3)).toEqual({ range: [0.01, 10], low: 'decades' })
    expect(scaleNote(logRange([0, 10], undefined, 3), true, least)).toBe('log over 3 decades')
    expect(scaleNote(logRange([-3, 0], undefined), true, least)).toBe(
      'linear: no value above 0 for log',
    )
  })

  test('linear_places_are_the_share_of_the_range', () => {
    const normalise = normaliser([2, 4], false)
    expect(normalise(3)).toBe(0.5)
    expect(normalise(1)).toBe(0)
    expect(normalise(5)).toBe(1)
    // a range of no width puts its value in the middle, as the shaders do
    expect(normaliser([2, 2], false)(2)).toBe(0.5)
  })
})
