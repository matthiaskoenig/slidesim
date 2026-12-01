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
  /** A source whose frames cannot be read; its extents are `table` (NaN rows: not written). */
  function source(table: ([number, number] | undefined)[]): ResultSource {
    const fail = () => Promise.reject(new Error('a frame was loaded'))
    return {
      field: fail,
      cells: fail,
      extent: (_layer: unknown, t: number) => Promise.resolve(table[t]),
    } as unknown as ResultSource
  }

  test('range_of_all_times_reads_extents_only', async () => {
    const s = source([[1, 2], [-1, 0], undefined, [3, 5]])
    expect(await rangeOfAllTimes(s, S, 4)).toEqual([-1, 5])
    // many times, in batches
    const many = Array.from({ length: 200 }, (_, k): [number, number] => [k, k + 1])
    expect(await rangeOfAllTimes(source(many), S, 200)).toEqual([0, 200])
    expect(await rangeOfAllTimes(s, S, 0)).toBeUndefined()
  })

  test('extents_of_a_growing_run', async () => {
    // times not written yet have no extent (NaN in the store)
    const table: ([number, number] | undefined)[] = [[1, 2], [0, 3], undefined, undefined]
    const s = source(table)
    expect(await rangeOfAllTimes(s, S, 2)).toEqual([0, 3])
    // asking beyond the written times ignores the unwritten ones
    expect(await rangeOfAllTimes(s, S, 4)).toEqual([0, 3])
    // a time written: the range widens; only the new times need reading (`from`)
    table[2] = [-4, 1]
    expect(await rangeOfAllTimes(s, S, 3, 2)).toEqual([-4, 1])
    expect(
      unionOf([
        [0, 3],
        [-4, 1],
      ]),
    ).toEqual([-4, 3])
    expect(await rangeOfAllTimes(s, S, 3)).toEqual([-4, 3])
  })
})
