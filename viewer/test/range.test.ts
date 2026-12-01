import { describe, expect, test } from 'vitest'
import type { ResultSource } from '../src/source/types'
import { rangeOfAllTimes, resolveRange, round3, unionOf } from '../src/ui/range'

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

  test('round3', () => {
    expect(round3(1.23456)).toBe(1.23)
    expect(round3(-0.0012345)).toBe(-0.00123)
  })
})

describe('range of all times from the stored extents', () => {
  const S = { kind: 'field', id: 'S' } as const
  /** A source whose frames cannot be read; its extents are `table`, a row per time. */
  function source(table: number[]): ResultSource {
    const fail = () => Promise.reject(new Error('a frame was loaded'))
    return {
      field: fail,
      cells: fail,
      extents: () => Promise.resolve(Float64Array.from(table)),
    } as unknown as ResultSource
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
