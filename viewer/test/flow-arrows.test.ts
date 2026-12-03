// The flow arrows in the page's URL (`arrows=1`, `aop=0.5`) and their legend's ticks
// (src/ui/flow-arrows.ts): what is no value of theirs is shown as the default, with a note.
import { describe, expect, test } from 'vitest'
import { arrowScale } from '../src/gpu3d/arrows'
import {
  arrowLegend,
  formatArrowOpacity,
  formatArrows,
  parseArrowOpacity,
  parseArrows,
} from '../src/ui/flow-arrows'

describe('the flow arrows in the URL', () => {
  test('arrows_1_is_on_else_off', () => {
    expect(parseArrows('1')).toEqual({ value: true, note: '' })
    expect(parseArrows('0')).toEqual({ value: false, note: '' })
    expect(parseArrows(undefined)).toEqual({ value: false, note: '' })
    expect(parseArrows('')).toEqual({ value: false, note: '' })
    const odd = parseArrows('yes')
    expect(odd.value).toBe(false)
    expect(odd.note).toBe('The arrows yes are neither 1 nor 0: the flow arrows are off.')
    expect(formatArrows(true)).toBe('1')
    expect(formatArrows(false)).toBe('')
  })

  test('aop_is_the_opacity_0_to_1_else_opaque', () => {
    expect(parseArrowOpacity('0.35')).toEqual({ value: 0.35, note: '' })
    expect(parseArrowOpacity('0')).toEqual({ value: 0, note: '' })
    expect(parseArrowOpacity(undefined)).toEqual({ value: 1, note: '' })
    for (const text of ['2', '-0.1', 'half', 'NaN']) {
      const parsed = parseArrowOpacity(text)
      expect(parsed.value).toBe(1)
      expect(parsed.note).toBe(
        `The arrows' opacity ${text} is no number from 0 to 1: the flow arrows are opaque.`,
      )
    }
    expect(formatArrowOpacity(1)).toBe('')
    expect(formatArrowOpacity(0.35)).toBe('0.35')
    expect(formatArrowOpacity(0.3500000001)).toBe('0.35')
    expect(formatArrowOpacity(0)).toBe('0')
  })
})

describe('the legend of the flow arrows', () => {
  test('its_ticks_are_0_half_the_fastest_and_the_fastest', () => {
    const scale = arrowScale(13, 25)
    if (!scale) throw new Error('no scale')
    const legend = arrowLegend(scale, 'cut')
    // the colour is linear in the speed: 0, half the fastest, the fastest
    expect(legend.ticks).toEqual([
      { at: 0, text: '0' },
      { at: 0.5, text: '6.50' },
      { at: 1, text: '13.0' },
    ])
    expect(legend.scale).toBe('a = 4.33 µm, v₀ = 0.130 µm/s')
    expect(legend.grid).toBe(
      'One every 25.0 µm on the cut: the length of the speed in its plane, the colour of the speed',
    )
    expect(arrowLegend(scale, 'volume').grid).toBe('One every 25.0 µm in the volume')
  })
})
