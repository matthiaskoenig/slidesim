import { describe, expect, test } from 'vitest'
import type { MeshSource } from '../src/source/types'
import {
  allTimesNote,
  leastPositive,
  logApplies,
  logRange,
  normaliser,
  rangeOfAllTimes,
  resolveRange,
  round3,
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
    const values = Float64Array.from([0, 1e-3, 1, 10])
    const range = logRange([0, 10], leastPositive(values))
    expect(range).toEqual([1e-3, 10])
    const normalise = normaliser(range, true)
    expect(normalise(0)).toBe(0)
    expect(Math.abs(normalise(1) - 0.75)).toBeLessThanOrEqual(1e-12)
    expect(normalise(1e-3)).toBe(0)
    expect(normalise(10)).toBe(1)
    // below the low end, and beyond the high one: clamped, never NaN
    expect(normalise(-5)).toBe(0)
    expect(normalise(100)).toBe(1)
  })

  test('a_range_above_0_stays_as_it_is', () => {
    expect(logRange([2, 10], 0.5)).toEqual([2, 10])
    expect(logRange([2, 10], undefined)).toEqual([2, 10])
  })

  test('without_a_positive_value_log_starts_three_decades_below_the_high_end', () => {
    expect(logRange([0, 10], undefined)).toEqual([0.01, 10])
    // the smallest positive value at the high end: no width, the same
    expect(logRange([0, 10], 10)).toEqual([0.01, 10])
  })

  test('a_range_without_positive_values_is_never_log', () => {
    expect(logRange([-3, 0], undefined)).toEqual([-3, 0])
    expect(logApplies([-3, 0])).toBe(false)
    expect(logApplies([0, 1])).toBe(false)
    expect(logApplies([1, 1])).toBe(false)
    expect(logApplies([1e-3, 10])).toBe(true)
    // a log asked for where it cannot be: the linear places
    expect(normaliser([-3, 0], true)(-1.5)).toBe(0.5)
  })

  test('linear_places_are_the_share_of_the_range', () => {
    const normalise = normaliser([2, 4], false)
    expect(normalise(3)).toBe(0.5)
    expect(normalise(1)).toBe(0)
    expect(normalise(5)).toBe(1)
    // a range of no width puts its value in the middle, as the shaders do
    expect(normaliser([2, 2], false)(2)).toBe(0.5)
  })

  test('the_least_positive_value_skips_zeros_negatives_and_nan', () => {
    expect(leastPositive(Float64Array.from([0, -1, NaN, 3, 0.5, Infinity]))).toBe(0.5)
    expect(leastPositive(Float64Array.from([0, -1]))).toBeUndefined()
  })
})
