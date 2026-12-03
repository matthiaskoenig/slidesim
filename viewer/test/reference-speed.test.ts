// The reference speed of the flow arrows and their length (src/flow/reference-speed.ts, ruling
// R20), the same in the 2D and the 3D view: the 99th percentile (nearest rank) of the cells'
// speeds, finite and above 0, by a selection; the length a ln(1 + |v| / v0) with v0 = vmax / 100
// and an arrow of vmax or faster 0.8 of the spacing shown, at most twice its reach; the colour's
// place on the length's log scale.
import { describe, expect, test } from 'vitest'
import {
  arrowLength,
  arrowScale,
  LONGEST,
  referenceSpeed,
  select,
  SPEED_SPAN,
  speedPlace,
} from '../src/flow/reference-speed'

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
    // ln(1 + s / v0) / ln(1 + vmax / v0), v0 = vmax / SPEED_SPAN, clamped to [0, 1]
    expect(speedPlace(0, 50)).toBe(0)
    expect(speedPlace(50, 50)).toBe(1)
    expect(speedPlace(5000, 50)).toBe(1)
    expect(speedPlace(-1, 50)).toBe(0)
    expect(speedPlace(NaN, 50)).toBe(0)
    expect(speedPlace(5, 50)).toBeCloseTo(Math.log(11) / Math.log(101), 12)
    // the median of a store far below vmax is not at the bottom: a hundredth of vmax at 0.15
    expect(speedPlace(0.5, 50)).toBeCloseTo(Math.log(2) / Math.log(101), 12)
  })

  test('the_selection_finds_each_rank', () => {
    const values = Array.from({ length: 257 }, (_, k) => ((k * 101) % 257) % 40)
    const sorted = [...values].sort((x, y) => x - y)
    for (let k = 0; k < values.length; k++) {
      expect(select(Float64Array.from(values), k)).toBe(sorted[k])
    }
    expect(select(Float64Array.of(4), 0)).toBe(4)
  })

  test('the_selection_finds_each_rank_of_sorted_reversed_and_equal_values', () => {
    // the median of three's worst orders and its ties: an ascending, a descending and a constant
    // array, of an even and an odd length
    for (const n of [256, 257]) {
      const ascending = Array.from({ length: n }, (_, k) => k + 1)
      const descending = [...ascending].reverse()
      for (let k = 0; k < n; k++) {
        expect(select(Float64Array.from(ascending), k)).toBe(k + 1)
        expect(select(Float64Array.from(descending), k)).toBe(k + 1)
        expect(select(new Float64Array(n).fill(7.5), k)).toBe(7.5)
      }
    }
    // and the reference speed of each: rank ceil(0.99 n)
    const speeds = Array.from({ length: 200 }, (_, k) => k + 1)
    expect(referenceSpeed(alongX(speeds), 3)).toBe(198)
    expect(referenceSpeed(alongX([...speeds].reverse()), 3)).toBe(198)
    expect(referenceSpeed(alongX(new Array<number>(200).fill(3)), 3)).toBe(3)
  })
})

describe('the length of an arrow', () => {
  test('v0_a_hundredth_of_vmax_vmax_and_faster_0_8_of_the_spacing', () => {
    const scale = arrowScale(13, 40)
    if (!scale) throw new Error('no scale')
    expect(LONGEST).toBe(0.8)
    expect(SPEED_SPAN).toBe(100)
    expect(scale.v0).toBe(13 / SPEED_SPAN)
    expect(scale.spacing).toBe(40)
    expect(scale.a).toBeCloseTo((0.8 * 40) / Math.log1p(100), 12)
    expect(arrowLength(scale, 13)).toBeCloseTo(0.8 * 40, 12)
    expect(arrowLength(scale, 0)).toBe(0)
    expect(arrowLength(scale, 1.3)).toBeCloseTo(scale.a * Math.log(1 + 1.3 / scale.v0), 12)
    // logarithmic: ten times faster is not ten times longer
    expect(arrowLength(scale, 13) / arrowLength(scale, 1.3)).toBeLessThan(2)
    // at most twice the reach
    expect(arrowLength(scale, 13, 5)).toBe(10)
    // faster than the reference speed: its length and the top colour (ruling R20)
    expect(arrowLength(scale, 1300)).toBe(arrowLength(scale, 13))
    expect(speedPlace(1300, scale.vmax)).toBe(1)
    // no speed: no length
    expect(arrowLength(scale, NaN)).toBe(0)
    expect(arrowLength(scale, -1)).toBe(0)
  })

  test('the_tiniest_reference_speed_gives_a_finite_length', () => {
    // v0 = vmax / 100 rounds to 0 in the doubles; the length is a ln(1 + 100 s / vmax) all the same
    const scale = arrowScale(5e-324, 40)
    if (!scale) throw new Error('no scale')
    expect(scale.v0).toBe(0)
    expect(arrowLength(scale, 5e-324)).toBeCloseTo(0.8 * 40, 12)
  })

  test('without_flow_there_is_no_scale', () => {
    expect(arrowScale(0, 10)).toBeUndefined()
    expect(arrowScale(NaN, 10)).toBeUndefined()
    expect(arrowScale(Infinity, 10)).toBeUndefined()
    expect(arrowScale(1, 0)).toBeUndefined()
  })
})
