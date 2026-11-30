import { describe, expect, test } from 'vitest'
import { nextTime } from '../src/ui/playback'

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
