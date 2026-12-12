// The levels of the iso-surfaces of a panel (src/ui/iso.ts): three, by default at 25, 50 and 75 %
// of the colour range (none of a range of no width), else values in the variable's units as
// entered, or off; drawn when values; in the page's URL per panel, in panel order; their fields in
// fixed point.
import { describe, expect, it } from 'vitest'
import {
  autoLevels,
  DEFAULT_ISO,
  formatFixed,
  formatIso,
  hasAuto,
  isoLevels,
  isoShown,
  levelText,
  parseIso,
  spreadLabels,
  uniformSpan,
} from '../src/ui/iso'

describe('the levels of the iso-surfaces', () => {
  it('default to 25, 50 and 75 % of the colour range, rounded', () => {
    expect(autoLevels(DEFAULT_ISO, [0, 6.6])).toEqual([1.65, 3.3, 4.95])
    expect(autoLevels(DEFAULT_ISO, [10, 30])).toEqual([15, 20, 25])
    // as many digits as tell them apart
    expect(autoLevels(DEFAULT_ISO, [4.98765, 5.00071])).toEqual([4.991, 4.994, 4.997])
    // only the default ones; an entered one stays
    expect(autoLevels([2.5, 'auto', 'off'], [0, 4])).toEqual([2.5, 2, 'off'])
    // a range entered from high to low
    expect(autoLevels(DEFAULT_ISO, [4, 0])).toEqual([3, 2, 1])
  })

  it('in a log colour scale, default to 25, 50 and 75 % of its decades', () => {
    // the colours a quarter, half and three quarters along the bar: 10^0.75, 10^1.5, 10^2.25
    expect(autoLevels(DEFAULT_ISO, [1, 1000], true)).toEqual([5.62, 31.6, 178])
    expect(autoLevels([2.5, 'auto', 'off'], [1e-3, 10], true)).toEqual([2.5, 0.1, 'off'])
  })

  it('none of a range of no width: a field uniform but for its last digits', () => {
    for (const extent of [
      [0.5, 0.5],
      [0.171305983981582, 0.171305983981582 * (1 + 2 ** -51)],
      // the GPU's f32 average of it
      [0.1713059, 0.1713061],
      [0, 0],
      [-2, -2.0000000001],
    ] as const) {
      expect(uniformSpan([Math.min(...extent), Math.max(...extent)]), String(extent)).toBe(true)
      expect(uniformSpan([Math.max(...extent), Math.min(...extent)]), String(extent)).toBe(true)
    }
    for (const extent of [
      [4.98765, 5.00071],
      [0, 1e-300],
      [0.1713, 0.1714],
    ] as const) {
      expect(uniformSpan(extent), String(extent)).toBe(false)
    }
    expect(autoLevels([1, 'auto', 'off'], [0.5, 0.5])).toEqual([1, 'auto', 'off'])
  })

  it('a default level in no range, or off, is not drawn', () => {
    expect(isoLevels(DEFAULT_ISO)).toEqual([])
    expect(isoLevels([2.5, 'auto', 'off'])).toEqual([2.5])
    expect(isoShown([2, 'auto', 'off'])).toEqual([2, undefined, undefined])
    expect(hasAuto([2, 'auto', 'off'])).toBe(true)
    expect(hasAuto([2, 3, 'off'])).toBe(false)
  })

  it('a level reads in fixed point, exactly, never with an exponent', () => {
    expect([2, 0.9, 4.991, 1250, 0.00312, 0, 123456.5, 1e-7].map(levelText)).toEqual([
      '2.00',
      '0.900',
      '4.991',
      '1250',
      '0.00312',
      '0.00',
      '123456.5',
      '0.000000100',
    ])
    expect(formatFixed(1250, 3)).toBe('1250')
    expect(formatFixed(0.0123456, 3)).toBe('0.0123')
    // rounded to its digits, as the range's fields compare (range.ts `round3`)
    expect(formatFixed(12345, 3)).toBe('12300')
    expect(formatFixed(-12345, 3)).toBe('-12300')
    expect(formatFixed(0.00012345, 3)).toBe('0.000123')
    expect(formatFixed(9.996, 3)).toBe('10.0')
    expect([12345, -12345, 0.00012345].map(levelText)).toEqual(['12345', '-12345', '0.00012345'])
  })
})

describe('the labels of the levels on the bar', () => {
  it('sit at their marks when apart', () => {
    expect(spreadLabels([10, 50, 90], 12, 6, 194)).toEqual([10, 50, 90])
  })

  it('are spread around the mean of marks which collide, apart by the gap', () => {
    expect(spreadLabels([100, 100.5, 101], 12, 6, 194)).toEqual([88.5, 100.5, 112.5])
    // two which touch, the third apart
    expect(spreadLabels([20, 22, 150], 12, 6, 194)).toEqual([15, 27, 150])
    // a run which pushes into the next mark takes it in, around the mean of the three (53.3)
    const run = spreadLabels([50, 50, 60], 12, 0, 200)
    for (const [k, x] of [41.33, 53.33, 65.33].entries()) expect(run[k]).toBeCloseTo(x, 2)
  })

  it('stay within the bounds, apart', () => {
    expect(spreadLabels([195, 196, 197], 12, 6, 194)).toEqual([170, 182, 194])
    expect(spreadLabels([0, 0.1, 0.2], 12, 6, 194)).toEqual([6, 18, 30])
  })
})

describe('the levels in the URL', () => {
  it('are written per panel, empty for a default level, nothing when all are', () => {
    expect(formatIso([DEFAULT_ISO, DEFAULT_ISO])).toBe('')
    expect(formatIso([[1.5, 'auto', 'off'], DEFAULT_ISO])).toBe('1.5,,off;,,')
    expect(formatIso([DEFAULT_ISO, [0.25, -3, 1e-7]])).toBe(',,;0.25,-3,1e-7')
  })

  it('are read back as written', () => {
    for (const panels of [
      [[1.5, 'auto', 'off'], DEFAULT_ISO],
      [DEFAULT_ISO, [0.25, -3, 1e-7]],
    ] as const) {
      expect(parseIso(formatIso(panels), panels.length)).toEqual({ value: panels, note: '' })
    }
  })

  it('none is the default of every panel, silently', () => {
    for (const none of [undefined, '']) {
      expect(parseIso(none, 2)).toEqual({ value: [DEFAULT_ISO, DEFAULT_ISO], note: '' })
    }
  })

  it('fewer panels or levels are the default; what is not a level is the default, said', () => {
    expect(parseIso('7', 2)).toEqual({ value: [[7, 'auto', 'auto'], DEFAULT_ISO], note: '' })
    expect(parseIso('x,2,;1,2,3,4;5', 2)).toEqual({
      value: [
        ['auto', 2, 'auto'],
        [1, 2, 3],
      ],
      note:
        'The iso level x is not a number: the default level is shown. ' +
        'A panel has 3 iso levels, not 4: the others are left out. ' +
        'The iso levels are of 3 panels, not 2: the others are left out.',
    })
  })
})
