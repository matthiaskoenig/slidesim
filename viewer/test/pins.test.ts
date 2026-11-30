import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import {
  addPin,
  formatPins,
  MAX_PINS,
  parsePins,
  pinStyle,
  removePin,
  type Pin,
} from '../src/ui/pins'

const pin = (n: number, x = 10 * n, y = 20 * n): Pin => ({ n, um: [x, y] })

/** The colours of `--_pin-<n>` in theme.css: its light and its dark one. */
function pinTokens(): [string, string][] {
  const css = readFileSync(new URL('../src/theme.css', import.meta.url), 'utf8')
  const host = css.slice(css.indexOf(':host {'), css.indexOf('}', css.indexOf(':host {')))
  return Array.from({ length: MAX_PINS }, (_, k) => {
    const re = new RegExp(`--_pin-${String(k + 1)}:\\s*light-dark\\(([^,]+),\\s*([^)]+\\))\\)`)
    const match = re.exec(host)
    if (!match) throw new Error(`no --_pin-${String(k + 1)}`)
    return [(match[1] ?? '').trim(), (match[2] ?? '').trim()]
  })
}

/** The relative luminance of `rgb(r g b)`. */
function luminance(colour: string): number {
  const [r, g, b] = (/rgb\((\d+) (\d+) (\d+)\)/.exec(colour) ?? [])
    .slice(1)
    .map((c) => Number(c) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
  return 0.2126 * (r ?? 0) + 0.7152 * (g ?? 0) + 0.0722 * (b ?? 0)
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return ((hi ?? 0) + 0.05) / ((lo ?? 0) + 0.05)
}

describe('the palette of the pinned points', () => {
  test('eight_colours_distinct_in_light_and_dark', () => {
    const tokens = pinTokens()
    expect(tokens).toHaveLength(MAX_PINS)
    expect(new Set(tokens.map(([light]) => light)).size).toBe(MAX_PINS)
    expect(new Set(tokens.map(([, dark]) => dark)).size).toBe(MAX_PINS)
    // on the dark background each line reads at 3:1 at least
    for (const [, dark] of tokens) {
      expect(contrast(dark, 'rgb(20 23 28)')).toBeGreaterThanOrEqual(3)
    }
  })

  test('a_point_wears_the_colour_of_its_number', () => {
    expect(pinStyle(3)).toEqual({ '--pin': 'var(--_pin-3)', '--pin-ink': 'var(--_pin-ink-3)' })
  })
})

describe('the pinned points and their limit', () => {
  test('a_new_point_takes_the_lowest_free_number', () => {
    let pins: Pin[] = []
    for (let k = 0; k < 3; k++) {
      const next = addPin(pins, [k, k])
      if (!next) throw new Error('refused')
      pins = next
    }
    expect(pins.map((p) => p.n)).toEqual([1, 2, 3])
    pins = removePin(pins, 2)
    // the others keep their numbers (and colours)
    expect(pins.map((p) => p.n)).toEqual([1, 3])
    const again = addPin(pins, [7, 7])
    expect(again?.map((p) => [p.n, p.um])).toEqual([
      [1, [0, 0]],
      [2, [7, 7]],
      [3, [2, 2]],
    ])
  })

  test('at_most_eight_points', () => {
    const full = Array.from({ length: MAX_PINS }, (_, k) => pin(k + 1))
    expect(MAX_PINS).toBe(8)
    expect(addPin(full.slice(0, 7), [1, 1])).toHaveLength(8)
    expect(addPin(full, [1, 1])).toBeUndefined()
    expect(removePin(full, 9)).toEqual(full)
  })
})

describe('the pinned points in the URL', () => {
  test('rounded_to_a_tenth_of_a_micrometre', () => {
    expect(formatPins([pin(1, 30412.3456, 20000), pin(2, -0.04, 5.25)])).toBe('30412.3,20000;0,5.3')
    expect(formatPins([])).toBe('')
  })

  test('parse_drops_what_is_not_a_point_and_keeps_eight', () => {
    expect(parsePins('1,2;3.5,-4')).toEqual([
      [1, 2],
      [3.5, -4],
    ])
    expect(parsePins(' 1 , 2 ;;x,3;4;5,6,7;1e400,1;7,8 ')).toEqual([
      [1, 2],
      [7, 8],
    ])
    expect(parsePins('')).toEqual([])
    expect(parsePins(undefined)).toEqual([])
    const many = Array.from({ length: 10 }, (_, k) => `${String(k)},0`).join(';')
    expect(parsePins(many)).toHaveLength(MAX_PINS)
  })

  test('round_trip', () => {
    for (const text of ['30412.3,20000', '1,2;3.5,-4;0.1,0.2', '']) {
      const pins = parsePins(text).map((um, k) => ({ n: k + 1, um }))
      expect(formatPins(pins)).toBe(text)
    }
    const pins = [pin(1, 30412.34, 20000.06), pin(4, 1.25, 2.95)]
    const back = parsePins(formatPins(pins))
    expect(back).toHaveLength(2)
    back.forEach(([x, y], k) => {
      expect(Math.abs(x - (pins[k]?.um[0] ?? NaN))).toBeLessThanOrEqual(0.05 + 1e-9)
      expect(Math.abs(y - (pins[k]?.um[1] ?? NaN))).toBeLessThanOrEqual(0.05 + 1e-9)
    })
  })
})
