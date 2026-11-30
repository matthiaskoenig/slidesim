import { describe, expect, test } from 'vitest'
import { formatTicks } from '../src/ui/format'
import { domainOf, niceTicks, spreadLabels, tickStep } from '../src/ui/ticks'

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
