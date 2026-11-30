import { describe, expect, test } from 'vitest'
import { resolveRange, round3, unionOf } from '../src/ui/range'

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
