import { describe, expect, test } from 'vitest'
import {
  formatNumber,
  formatPosition,
  formatQuantity,
  formatTime,
  timeUnit,
} from '../src/ui/format'

describe('format', () => {
  test('three_significant_digits', () => {
    const cases: [number, string][] = [
      [0, '0.00'],
      [-0, '0.00'],
      [2, '2.00'],
      [1.23456, '1.23'],
      [12.345, '12.3'],
      [99.96, '100'],
      [123.4, '123'],
      [999.6, '1000'],
      [1234, '1230'],
      [9996, '1.00e4'],
      [12345, '1.23e4'],
      [0.001, '0.00100'],
      [0.0012345, '0.00123'],
      [0.00099996, '0.00100'],
      [0.00012345, '1.23e−4'],
      [-1.5, '−1.50'],
      [-0.0004, '−4.00e−4'],
      [-1e-30, '−1.00e−30'],
      [Infinity, '∞'],
      [NaN, 'NaN'],
    ]
    for (const [v, text] of cases) expect(formatNumber(v), String(v)).toBe(text)
  })

  test('units_after_a_space_which_does_not_break', () => {
    expect(formatQuantity(1.5, 'mM')).toBe('1.50 mM')
    expect(formatQuantity(1.5, '')).toBe('1.50')
    expect(formatQuantity(3, 'um')).toBe('3.00 µm')
  })

  test('one_time_unit_per_store', () => {
    expect(timeUnit([0, 60, 119])).toEqual({ name: 's', seconds: 1 })
    expect(timeUnit([0, 600, 1800])).toEqual({ name: 'min', seconds: 60 })
    expect(timeUnit([0, 3600, 7200])).toEqual({ name: 'h', seconds: 3600 })
    expect(timeUnit([])).toEqual({ name: 's', seconds: 1 })
    const min = timeUnit([0, 1800])
    expect(formatTime(0, min)).toBe('0.00 min')
    expect(formatTime(90, min)).toBe('1.50 min')
    expect(formatTime(1800, min)).toBe('30.0 min')
  })

  test('positions_to_a_tenth_of_a_micrometre', () => {
    expect(formatPosition(30123.456)).toBe('30123.5')
    expect(formatPosition(-2.04)).toBe('−2.0')
    expect(formatPosition(-0.04)).toBe('0.0')
  })
})
