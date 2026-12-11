import { describe, expect, test } from 'vitest'
import {
  DEFAULT_SPEED,
  formatTimeParam,
  nextTime,
  parseTime,
  snapTime,
  SPEEDS,
} from '../src/ui/playback'
import { createSession } from '../src/ui/session'

describe('the playback step', () => {
  test('steps_to_the_next_written_time', () => {
    expect(nextTime(0, 5, true)).toBe(1)
    expect(nextTime(3, 5, false)).toBe(4)
  })

  test('loop_wraps_from_the_last_to_the_first', () => {
    expect(nextTime(4, 5, true)).toBe(0)
    // a live run: over the times computed so far
    expect(nextTime(2, 3, true)).toBe(0)
  })

  test('without_loop_it_stops_at_the_last', () => {
    expect(nextTime(4, 5, false)).toBeUndefined()
    // beyond the written times (a store which shrank): stops too
    expect(nextTime(7, 5, false)).toBeUndefined()
    expect(nextTime(7, 5, true)).toBe(0)
  })

  test('nothing_to_play_with_fewer_than_two_times', () => {
    expect(nextTime(0, 1, true)).toBeUndefined()
    expect(nextTime(0, 0, true)).toBeUndefined()
  })
})

describe('the speed', () => {
  test('the_speeds_are_half_to_ten_times_a_second', () => {
    expect(SPEEDS).toEqual([0.5, 1, 2, 5, 10])
    expect(DEFAULT_SPEED).toBe(2)
    // the session's, for every store it opens: 2 a second, looping
    const session = createSession()
    expect(session.speed).toBe(2)
    expect(session.loop).toBe(true)
  })
})

describe('the time of ?time=', () => {
  const times = [0, 120, 240, 360, 1800]

  test('snaps_to_the_nearest_output_time', () => {
    expect(snapTime(times, 240)).toBe(2)
    expect(snapTime(times, 250)).toBe(2)
    expect(snapTime(times, 350)).toBe(3)
    expect(snapTime(times, 1000)).toBe(3)
    expect(snapTime(times, 1100)).toBe(4)
    // halfway between two: the earlier
    expect(snapTime(times, 60)).toBe(0)
    expect(snapTime(times, 180)).toBe(1)
  })

  test('a_time_outside_the_run_snaps_to_its_nearest_end', () => {
    expect(snapTime(times, -5)).toBe(0)
    expect(snapTime(times, 1e9)).toBe(4)
    expect(snapTime([600], 0)).toBe(0)
    expect(snapTime([], 10)).toBeUndefined()
  })

  test('parses_seconds_and_refuses_the_rest', () => {
    expect(parseTime('900')).toBe(900)
    expect(parseTime(' 90.5 ')).toBe(90.5)
    expect(parseTime('-3')).toBe(-3)
    for (const text of ['', ' ', 'abc', '12s', 'Infinity', 'NaN', null, undefined]) {
      expect(parseTime(text)).toBeUndefined()
    }
  })

  test('formats_seconds_without_float_noise', () => {
    expect(formatTimeParam(900)).toBe('900')
    expect(formatTimeParam(0.5)).toBe('0.5')
    expect(formatTimeParam(0.1 + 0.2)).toBe('0.3')
    expect(formatTimeParam(0)).toBe('0')
  })
})
