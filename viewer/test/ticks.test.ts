import { describe, expect, test } from 'vitest'
import { domainOf, niceTicks } from '../src/ui/ticks'

describe('ticks', () => {
  test('round_steps_within_the_domain', () => {
    expect(niceTicks(0, 30)).toEqual([0, 10, 20, 30])
    expect(niceTicks(0.13, 0.91)).toEqual([0.2, 0.4, 0.6, 0.8])
    expect(niceTicks(-1.2, 1.2)).toEqual([-1, 0, 1])
    expect(niceTicks(-1.2, 1.2, 6)).toEqual([-1, -0.5, 0, 0.5, 1])
    expect(niceTicks(2, 2)).toEqual([2])
  })

  test('domain_padded', () => {
    expect(domainOf([1, 3])).toEqual([0.9, 3.1])
    expect(domainOf([2, 2])).toEqual([1.98, 2.02])
    expect(domainOf([0])).toEqual([-1, 1])
    expect(domainOf([NaN])).toEqual([0, 1])
  })
})
