// The levels of the iso-surfaces of a panel (src/ui/iso.ts): three, each at 25, 50 and 75 % of
// the span of the values they were taken at by default, a value in the variable's units once
// entered, or off; drawn when on; in the page's URL per panel, in panel order.
import { describe, expect, it } from 'vitest'
import { DEFAULT_ISO, formatIso, isoLevels, isoShown, parseIso, valuesExtent } from '../src/ui/iso'

describe('the levels of the iso-surfaces', () => {
  it('default to 25, 50 and 75 % of the span of the values they were taken at', () => {
    expect(isoLevels(DEFAULT_ISO, [0, 4])).toEqual([1, 2, 3])
    expect(isoLevels(DEFAULT_ISO, [10, 30])).toEqual([15, 20, 25])
    // before the values: none
    expect(isoLevels(DEFAULT_ISO, undefined)).toEqual([])
    expect(isoShown([2, 'auto', 'off'], undefined)).toEqual([2, undefined, undefined])
  })

  it('the span of the values: the finite ones, none without any', () => {
    expect(valuesExtent(Float64Array.of(3, NaN, -1, Infinity, 2))).toEqual([-1, 3])
    expect(valuesExtent(Float64Array.of(NaN, -Infinity))).toBeUndefined()
    expect(valuesExtent(new Float64Array(0))).toBeUndefined()
  })

  it('an entered level stays in units, one off is not drawn', () => {
    const slots = [2.5, 'auto', 'off'] as const
    expect(isoLevels(slots, [0, 4])).toEqual([2.5, 2])
    expect(isoLevels(slots, [0, 100])).toEqual([2.5, 50])
    expect(isoShown(slots, [0, 4])).toEqual([2.5, 2, undefined])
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
