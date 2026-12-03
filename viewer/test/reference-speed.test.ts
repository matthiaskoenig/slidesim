// The reference speed of the flow arrows (src/flow/reference-speed.ts, ruling R20): the 99th
// percentile (nearest rank) of the cells' speeds, finite and above 0, by a selection; the same in
// the 2D and the 3D view.
import { describe, expect, test } from 'vitest'
import { referenceSpeed, select, speedPlace } from '../src/flow/reference-speed'

/** `[n, 3]` velocities along x of `speeds`. */
const alongX = (speeds: number[]) => Float64Array.from(speeds.flatMap((s) => [s, 0, 0]))

describe('the reference speed of the arrows', () => {
  test('the_99th_percentile_of_a_known_array', () => {
    // 1 to 200, shuffled: rank ceil(0.99 * 200) = 198
    const speeds = Array.from({ length: 200 }, (_, k) => ((k * 37) % 200) + 1)
    expect(referenceSpeed(alongX(speeds), 3)).toBe(198)
    // 1 to 100: rank 99
    expect(referenceSpeed(alongX(Array.from({ length: 100 }, (_, k) => 100 - k)), 3)).toBe(99)
    // the norm of each cell, in 2D and 3D
    expect(referenceSpeed(Float64Array.of(3, 4), 2)).toBe(5)
    expect(referenceSpeed(Float64Array.of(1, 2, 2), 3)).toBe(3)
    // one speed, and few: the 99th percentile is the fastest
    expect(referenceSpeed(alongX([7, 2, 5]), 3)).toBe(7)
  })

  test('none_still_or_empty_is_0', () => {
    expect(referenceSpeed(new Float64Array(), 3)).toBe(0)
    expect(referenceSpeed(new Float64Array(30), 3)).toBe(0)
  })

  test('zeros_nan_and_infinity_are_left_out', () => {
    const speeds = Array.from({ length: 100 }, (_, k) => k + 1)
    const v = Float64Array.of(
      ...alongX(speeds),
      ...[0, 0, 0],
      ...[NaN, 1, 0],
      ...[Infinity, 0, 0],
      ...[1, -Infinity, 0],
    )
    // as without them: rank 99 of 1 to 100
    expect(referenceSpeed(v, 3)).toBe(99)
    expect(referenceSpeed(Float64Array.of(NaN, 0, 0, Infinity, 0, 0), 3)).toBe(0)
    // a speed whose square leaves the doubles is found by its norm
    expect(referenceSpeed(Float64Array.of(5e-324, 0, 0), 3)).toBe(5e-324)
    expect(referenceSpeed(Float64Array.of(3e200, 4e200, 0), 3)).toBeCloseTo(5e200, -190)
    expect(referenceSpeed(Float64Array.of(1e308, 1e308, 0), 3)).toBe(Math.hypot(1e308, 1e308))
  })

  test('a_single_outlier_does_not_move_it', () => {
    const tissue = Array.from({ length: 1000 }, (_, k) => 1 + (k % 50))
    const without = referenceSpeed(alongX(tissue), 3)
    expect(without).toBe(50)
    expect(referenceSpeed(alongX([...tissue, 442367]), 3)).toBe(without)
    expect(referenceSpeed(alongX([442367, ...tissue]), 3)).toBe(without)
  })

  test('the_colour_place_is_on_the_log_scale_of_the_length', () => {
    // ln(1 + s / v0) / ln(1 + vmax / v0), v0 = vmax / 100, clamped to [0, 1]
    expect(speedPlace(0, 50, 100)).toBe(0)
    expect(speedPlace(50, 50, 100)).toBe(1)
    expect(speedPlace(5000, 50, 100)).toBe(1)
    expect(speedPlace(-1, 50, 100)).toBe(0)
    expect(speedPlace(NaN, 50, 100)).toBe(0)
    expect(speedPlace(5, 50, 100)).toBeCloseTo(Math.log(11) / Math.log(101), 12)
    // the median of a store far below vmax is not at the bottom: a hundredth of vmax at 0.15
    expect(speedPlace(0.5, 50, 100)).toBeCloseTo(Math.log(2) / Math.log(101), 12)
  })

  test('the_selection_finds_each_rank', () => {
    const values = Array.from({ length: 257 }, (_, k) => ((k * 101) % 257) % 40)
    const sorted = [...values].sort((x, y) => x - y)
    for (let k = 0; k < values.length; k++) {
      expect(select(Float64Array.from(values), k)).toBe(sorted[k])
    }
    expect(select(Float64Array.of(4), 0)).toBe(4)
  })
})
