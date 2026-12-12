import { describe, expect, test } from 'vitest'
import { formatTicks } from '../src/ui/format'
import {
  domainOf,
  laneAxis,
  logTicks,
  niceTicks,
  shownDecades,
  spreadLabels,
  tickStep,
} from '../src/ui/ticks'

describe('ticks', () => {
  test('round_steps_within_the_domain', () => {
    expect(niceTicks(0, 30)).toEqual([0, 10, 20, 30])
    expect(niceTicks(0.13, 0.91)).toEqual([0.2, 0.4, 0.6, 0.8])
    expect(niceTicks(-1.2, 1.2)).toEqual([-1, 0, 1])
    expect(niceTicks(-1.2, 1.2, 6)).toEqual([-1, -0.5, 0, 0.5, 1])
    expect(niceTicks(2, 2)).toEqual([2])
  })

  test('a_narrow_domain_has_distinct_labels', () => {
    const [lo, hi] = domainOf([4.99, 4.993, 4.998])
    const step = tickStep(lo, hi)
    const ticks = niceTicks(lo, hi)
    expect(ticks.length).toBeGreaterThan(1)
    const labels = formatTicks(ticks, step)
    expect(new Set(labels).size).toBe(ticks.length)
    for (const [i, label] of labels.entries())
      expect(Number(label)).toBeCloseTo(ticks[i] ?? NaN, 12)
  })

  test('domain_padded', () => {
    expect(domainOf([1, 3])).toEqual([0.9, 3.1])
    expect(domainOf([2, 2])).toEqual([1.98, 2.02])
    expect(domainOf([0])).toEqual([-1, 1])
    expect(domainOf([NaN])).toEqual([0, 1])
  })
})

describe('the value axis of a lane', () => {
  test('a_flat_lane_has_one_tick_its_value_in_the_middle', () => {
    for (const v of [1500, 2, 0, -0.25]) {
      const axis = laneAxis([v, v, v], 72, true)
      expect(axis.ticks).toEqual([{ value: v, label: formatTicks([v], 0)[0], y: 36 }])
    }
    expect(laneAxis([1500, 1500], 72, true).ticks[0]?.label).toBe('1\u202f500')
  })

  test('no_label_under_the_name_of_the_lane', () => {
    // ticks 0, 2, 4 over [-0.2, 4.2]: the tick 4 is 3.3 px under the top of a lane of 72 px
    const values = [0, 4]
    const named = laneAxis(values, 72, true)
    expect(named.ticks.map((t) => t.value)).toEqual([0, 2, 4])
    expect(named.ticks.at(-1)?.y).toBeLessThan(11)
    expect(named.ticks.map((t) => t.label)).toEqual(['0', '2', ''])
    // a lane alone has no name above it: every label
    expect(laneAxis(values, 72, false).ticks.map((t) => t.label)).toEqual(['0', '2', '4'])
    // no values, no ticks
    expect(laneAxis([], 72, true).ticks).toEqual([])
  })
})

describe('the labels at the ends of the lines', () => {
  test('apart_by_the_gap_in_their_order_within_the_room', () => {
    // apart already: as they are
    expect(spreadLabels([10, 40, 25], 10, 0, 50)).toEqual([10, 40, 25])
    // too close: pushed apart about their middle, in their order
    expect(spreadLabels([20, 22, 21], 10, 0, 50)).toEqual([11, 31, 21])
    // at the bottom of the room: pushed up
    expect(spreadLabels([50, 49], 10, 0, 50)).toEqual([50, 40])
    // at the top: pushed down
    expect(spreadLabels([0, 1], 10, 0, 50)).toEqual([0, 10])
  })

  test('none_when_they_do_not_fit', () => {
    expect(spreadLabels([1, 2, 3], 10, 0, 15)).toBeUndefined()
    expect(spreadLabels([], 10, 0, 15)).toEqual([])
  })
})

describe('log ticks', () => {
  test('log_ticks_are_the_decades_in_the_range', () => {
    expect(logTicks(1e-3, 10)).toEqual([1e-3, 1e-2, 1e-1, 1, 10])
    expect(logTicks(1, 1000)).toEqual([1, 10, 100, 1000])
    // the ends need not be decades
    expect(logTicks(0.0937, 0.495)).toEqual([0.1])
    expect(logTicks(0.12, 0.495)).toEqual([])
    expect(logTicks(0.05, 31.6)).toEqual([0.1, 1, 10])
    // a range not above 0 has none
    expect(logTicks(0, 10)).toEqual([])
  })
})

describe('the decades labelled on a log colour bar', () => {
  /** Decade `10^k` labelled `width` px wide, centred at `at` px. */
  const decade = (k: number, at: number, width = 20) => ({
    v: Number(`1e${String(k)}`),
    from: at - width / 2,
    to: at + width / 2,
  })

  test('every_decade_where_they_fit', () => {
    const decades = [decade(1, 100), decade(2, 200), decade(3, 300)]
    expect(shownDecades(decades, 0, 400, 12)).toEqual(decades)
  })

  test('only_those_between_the_labels_of_the_ends', () => {
    const decades = [decade(0, 5), decade(1, 100), decade(2, 395)]
    expect(shownDecades(decades, 30, 370, 12).map((d) => d.v)).toEqual([10])
  })

  test('crowded_decades_are_thinned_to_every_second_third_by_their_exponents', () => {
    // 30 px apart, labels 20 px wide: 10 px between, under the gap of 12
    const decades = Array.from({ length: 9 }, (_, k) => decade(k - 6, 50 + 30 * k))
    expect(shownDecades(decades, 0, 400, 12).map((d) => Math.round(Math.log10(d.v)))).toEqual([
      -6, -4, -2, 0, 2,
    ])
    // labels 50 px wide: every third, the exponents it divides
    const wide = Array.from({ length: 9 }, (_, k) => decade(k - 6, 50 + 30 * k, 50))
    expect(shownDecades(wide, 0, 400, 12).map((d) => Math.round(Math.log10(d.v)))).toEqual([
      -6, -3, 0,
    ])
  })

  test('none_where_none_lies_between_the_ends', () => {
    expect(shownDecades([decade(0, 5)], 30, 370, 12)).toEqual([])
    expect(shownDecades([], 30, 370, 12)).toEqual([])
  })
})
