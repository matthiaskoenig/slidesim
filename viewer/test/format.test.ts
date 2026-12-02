import { describe, expect, test } from 'vitest'
import {
  distinctDigits,
  fileTitle,
  formatAmount,
  formatNumber,
  formatTicks,
  formatPosition,
  formatQuantity,
  formatTime,
  readable,
  timeUnit,
} from '../src/ui/format'

describe('format', () => {
  test('three_significant_digits', () => {
    const g = ' '
    const m = '−'
    const cases: [number, string][] = [
      [0, '0.00'],
      [-0, '0.00'],
      [2, '2.00'],
      [1.23456, '1.23'],
      [12.345, '12.3'],
      [99.96, '100'],
      [123.4, '123'],
      [999.4, '999'],
      [999.6, `1${g}000`],
      [1234, `1${g}230`],
      [9996, `10${g}000`],
      [12345, `12${g}300`],
      [852_049, `852${g}000`],
      [999_499_999, `999${g}000${g}000`],
      [999_500_000, '1.00e9'],
      [4.56e9, '4.56e9'],
      [0.001, '0.00100'],
      [0.0012345, '0.00123'],
      [0.00099996, '0.00100'],
      [0.00099949, `9.99e${m}4`],
      [0.00012345, `1.23e${m}4`],
      [-1.5, `${m}1.50`],
      [-1234, `${m}1${g}230`],
      [-0.0004, `${m}4.00e${m}4`],
      [-1e-30, `${m}1.00e${m}30`],
      [Infinity, '∞'],
      [NaN, 'NaN'],
    ]
    for (const [v, text] of cases) expect(formatNumber(v), String(v)).toBe(text)
  })

  test('labels_take_the_digits_which_tell_them_apart', () => {
    const g = '\u202f'
    // a narrow range far from zero: 3 digits would read 4.99, 4.99 and 5.00
    expect(distinctDigits([4.99, 4.995, 5])).toBe(4)
    expect([4.99, 4.995, 5].map((v) => formatNumber(v, 4))).toEqual(['4.990', '4.995', '5.000'])
    expect(distinctDigits([0, 0.5, 1])).toBe(3)
    // equal values cannot be told apart: no more digits for them
    expect(distinctDigits([2, 2, 2])).toBe(3)
    expect(distinctDigits([1, 1 + 1e-12, 1 + 2e-12])).toBe(8)
    expect(formatNumber(1234.5, 4)).toBe(`1${g}235`)
    expect(formatNumber(0, 4)).toBe('0.000')
    expect(formatNumber(1.23456e-5, 4)).toBe('1.235e−5')
    expect(formatNumber(-0.012345, 4)).toBe('−0.01235')
  })

  test('ticks_take_the_digits_of_their_step', () => {
    const m = '\u2212'
    expect(formatTicks([0, 2, 4], 2)).toEqual(['0', '2', '4'])
    expect(formatTicks([0, 5, 10], 5)).toEqual(['0', '5', '10'])
    expect(formatTicks([0.2, 0.4, 0.6], 0.2)).toEqual(['0.2', '0.4', '0.6'])
    // a narrow domain: every label differs
    const narrow = [4.99, 4.992, 4.994, 4.996, 4.998]
    const labels = formatTicks(narrow, 0.002)
    expect(labels).toEqual(['4.990', '4.992', '4.994', '4.996', '4.998'])
    expect(new Set(labels).size).toBe(narrow.length)
    expect(formatTicks([-1, 0, 1], 1)).toEqual([`${m}1`, '0', '1'])
    expect(formatTicks([0, 5000, 10000], 5000)).toEqual(['0', '5\u202f000', '10\u202f000'])
    // extreme magnitudes: an exponent with the step's digits
    expect(formatTicks([2e-4, 4e-4], 2e-4)).toEqual([`2e${m}4`, `4e${m}4`])
    expect(formatTicks([1.5e-4, 1.6e-4], 1e-5)).toEqual([`1.5e${m}4`, `1.6e${m}4`])
    expect(formatTicks([0, 2e9, 4e9], 2e9)).toEqual(['0', '2e9', '4e9'])
  })

  test('units_after_a_space_which_does_not_break', () => {
    expect(formatQuantity(1.5, 'mM')).toBe('1.50 mM')
    expect(formatQuantity(1.5, '')).toBe('1.50')
    expect(formatQuantity(3, 'um')).toBe('3.00 µm')
  })

  test('one_time_unit_per_store', () => {
    // by the last time: s below 10 min, min up to 10 h, h beyond
    expect(timeUnit([0, 60, 119])).toMatchObject({ name: 's', seconds: 1 })
    expect(timeUnit([0, 300, 599])).toMatchObject({ name: 's', seconds: 1 })
    expect(timeUnit([0, 300, 600])).toMatchObject({ name: 'min', seconds: 60 })
    expect(timeUnit([0, 600, 1800])).toMatchObject({ name: 'min', seconds: 60 })
    expect(timeUnit([0, 3600, 7200])).toMatchObject({ name: 'min', seconds: 60 })
    // a run of 600 min reads in minutes, also at 7 min
    const run = timeUnit([0, 420, 36000])
    expect(run).toMatchObject({ name: 'min', seconds: 60 })
    expect(formatTime(420, run)).toBe('7\u00a0min')
    expect(timeUnit([0, 36001])).toMatchObject({ name: 'h', seconds: 3600 })
    expect(timeUnit([0, 86400])).toMatchObject({ name: 'h', seconds: 3600 })
    expect(timeUnit([])).toEqual({ name: 's', seconds: 1, digits: 3 })
  })

  test('output_times_without_trailing_zeros', () => {
    const min = timeUnit([0, 90, 1800])
    expect(formatTime(0, min)).toBe('0\u00a0min')
    expect(formatTime(90, min)).toBe('1.5\u00a0min')
    expect(formatTime(1800, min)).toBe('30\u00a0min')
    const s = timeUnit([0, 60, 120])
    expect([0, 60, 120].map((t) => formatTime(t, s))).toEqual([
      '0\u00a0s',
      '60\u00a0s',
      '120\u00a0s',
    ])
    expect(formatTime(0.5, s)).toBe('0.5\u00a0s')
    // the digits which tell the times apart: every minute of 24 h, in hours
    const times = Array.from({ length: 1441 }, (_, k) => 60 * k)
    const day = timeUnit(times)
    expect(day).toEqual({ name: 'h', seconds: 3600, digits: 4 })
    const texts = times.map((t) => formatTime(t, day))
    expect(new Set(texts).size).toBe(times.length)
    expect([texts[1], texts[60], texts[601], texts[1440]]).toEqual([
      '0.01667\u00a0h',
      '1\u00a0h',
      '10.02\u00a0h',
      '24\u00a0h',
    ])
    // an exponent keeps its form
    expect(formatTime(1.5e-4, s)).toBe('1.5e\u22124\u00a0s')
  })

  test('positions_to_a_tenth_of_a_micrometre', () => {
    expect(formatPosition(30123.456)).toBe('30123.5')
    expect(formatPosition(-2.04)).toBe('−2.0')
    expect(formatPosition(-0.04)).toBe('0.0')
  })

  test('names_as_words', () => {
    expect(readable('central_wall')).toBe('central wall')
    expect(readable('S_ext__exchange')).toBe('S ext exchange')
    expect(fileTitle('spt_quick.study.json')).toBe('spt quick')
    expect(fileTitle('ring1.scene.json')).toBe('ring1')
    expect(fileTitle('/a/b/scene.json')).toBe('scene')
  })

  test('amounts_in_mol_with_a_prefix', () => {
    const n = '\u00a0'
    const g = '\u202f'
    const m = '\u2212'
    // amol in, 3 significant digits, the prefix which puts them in 1 to 999
    const cases: [number, string][] = [
      [-1.6e8, `${m}160${n}pmol`],
      [2.52e7, `25.2${n}pmol`],
      [1.5e7, `15.0${n}pmol`],
      [-2.5e5, `${m}250${n}fmol`],
      [999.4, `999${n}amol`],
      [999.6, `1.00${n}fmol`],
      [1, `1.00${n}amol`],
      [0.041234, `0.0412${n}amol`],
      [1.23e-5, `1.23e${m}5${n}amol`],
      [3.2e17, `320${n}mmol`],
      [1.234e21, `1${g}230${n}mol`],
      [0, `0.00${n}mol`],
      [Number.NaN, `NaN${n}mol`],
    ]
    for (const [v, text] of cases) expect(formatAmount(v), String(v)).toBe(text)
    // in 2D per µm of the lobule's thickness
    expect(formatAmount(852_049.7, '/µm')).toBe(`852${n}fmol/µm`)
  })
})
