import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import {
  addPin,
  formatPins,
  MAX_PINS,
  parsePins,
  pinsFromUrl,
  pinStyle,
  pointOnMesh,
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

type Vec = [number, number, number]

/** The linear sRGB of `rgb(r g b)`. */
function linear(colour: string): Vec {
  const [r, g, b] = (/rgb\((\d+) (\d+) (\d+)\)/.exec(colour) ?? [])
    .slice(1)
    .map((c) => Number(c) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
  return [r ?? 0, g ?? 0, b ?? 0]
}

function times(m: Vec[], v: Vec): Vec {
  return m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]) as Vec
}

/** Protanopia and deuteranopia (Machado, Oliveira and Fernandes 2009, severity 1), linear sRGB. */
const CVD: Record<string, Vec[]> = {
  protan: [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
  ],
  deutan: [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.01182, 0.04294, 0.968881],
  ],
}

/** OKLab of linear sRGB (Ottosson), its channels clamped to the gamut first. */
function oklab(rgb: Vec): Vec {
  const [r, g, b] = rgb.map((c) => Math.min(1, Math.max(0, c))) as Vec
  const lms = times(
    [
      [0.4122214708, 0.5363325363, 0.0514459929],
      [0.2119034982, 0.6806995451, 0.1073969566],
      [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    [r, g, b],
  ).map(Math.cbrt) as Vec
  return times(
    [
      [0.2104542553, 0.793617785, -0.0040720468],
      [1.9779984951, -2.428592205, 0.4505937099],
      [0.0259040371, 0.7827717662, -0.808675766],
    ],
    lms,
  )
}

/** The distance of two colours in OKLab x 100, as a reader with `kind` of vision sees them. */
function deltaE(a: string, b: string, kind?: string): number {
  const see = (c: string) => oklab(kind ? times(CVD[kind] ?? [], linear(c)) : linear(c))
  const [p, q] = [see(a), see(b)]
  return 100 * Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
}

/** The pairs of colours which must be told apart: neighbours in order, and all of the first 3. */
function pairsOf(colours: string[]): [string, string][] {
  const neighbours = colours.slice(1).map((c, k): [string, string] => [colours[k] ?? '', c])
  const first = colours.slice(0, 3)
  const all = first.flatMap((a, i) => first.slice(i + 1).map((b): [string, string] => [a, b]))
  return [...neighbours, ...all]
}

describe('the palette of the pinned points', () => {
  test('eight_colours_distinct_in_light_and_dark', () => {
    const tokens = pinTokens()
    expect(tokens).toHaveLength(MAX_PINS)
    expect(new Set(tokens.map(([light]) => light)).size).toBe(MAX_PINS)
    expect(new Set(tokens.map(([, dark]) => dark)).size).toBe(MAX_PINS)
  })

  test('each_line_reads_at_3_to_1_on_its_background', () => {
    for (const [light, dark] of pinTokens()) {
      expect(contrast(light, 'rgb(255 255 255)'), light).toBeGreaterThanOrEqual(3)
      expect(contrast(dark, 'rgb(20 23 28)'), dark).toBeGreaterThanOrEqual(3)
    }
  })

  test('told_apart_with_protanopia_and_deuteranopia', () => {
    const tokens = pinTokens()
    for (const colours of [tokens.map(([light]) => light), tokens.map(([, dark]) => dark)]) {
      for (const [a, b] of pairsOf(colours)) {
        expect(deltaE(a, b), `${a} ${b}`).toBeGreaterThanOrEqual(15)
        for (const kind of ['protan', 'deutan']) {
          expect(deltaE(a, b, kind), `${a} ${b} ${kind}`).toBeGreaterThanOrEqual(8)
        }
      }
    }
  })

  test('the_ink_of_a_number_reads_on_its_colour', () => {
    const css = readFileSync(new URL('../src/theme.css', import.meta.url), 'utf8')
    const host = css.slice(css.indexOf(':host {'), css.indexOf('}', css.indexOf(':host {')))
    pinTokens().forEach(([light, dark], k) => {
      const re = new RegExp(`--_pin-ink-${String(k + 1)}:\\s*([^;]+);`)
      const value = re.exec(host)?.[1] ?? ''
      const pair = /light-dark\(([^,]+),\s*([^)]+\))\)/.exec(value)
      const [inkLight, inkDark] = pair ? [pair[1] ?? '', pair[2] ?? ''] : [value, value]
      expect(contrast(inkLight.trim(), light), `ink ${String(k + 1)} light`).toBeGreaterThanOrEqual(
        4.5,
      )
      expect(contrast(inkDark.trim(), dark), `ink ${String(k + 1)} dark`).toBeGreaterThanOrEqual(
        4.5,
      )
    })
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

  test('parse_drops_what_is_not_a_point', () => {
    expect(parsePins('1,2;3.5,-4')).toEqual([
      [1, 2],
      [3.5, -4],
    ])
    expect(parsePins(' 1 , 2 ;;x,3;4;5,6,7;1e400,1;7,8;1,2,3,4;1,,2 ')).toEqual([
      [1, 2],
      [5, 6, 7],
      [7, 8],
    ])
    expect(parsePins('')).toEqual([])
    expect(parsePins(undefined)).toEqual([])
    const many = Array.from({ length: 10 }, (_, k) => `${String(k)},0`).join(';')
    expect(parsePins(many)).toHaveLength(10)
  })

  test('points_off_the_mesh_are_dropped_before_the_most_are_kept', () => {
    const onMesh = ([x]: readonly number[]) => (x ?? -1) >= 0
    // the first off the mesh: the eight after it are all kept
    const nine = [-1, ...Array.from({ length: 8 }, (_, k) => k)].map((x) => `${String(x)},0`)
    const a = pinsFromUrl(nine.join(';'), 2, onMesh)
    expect(a.pins.map((p) => [p.n, p.um[0]])).toEqual(
      Array.from({ length: 8 }, (_, k) => [k + 1, k]),
    )
    expect(a.note).toBe('The pinned point is off the mesh.')
    // ten on it, two off: eight kept, both said
    const twelve = [-1, -2, ...Array.from({ length: 10 }, (_, k) => k)].map((x) => `${String(x)},0`)
    const b = pinsFromUrl(twelve.join(';'), 2, onMesh)
    expect(b.pins).toHaveLength(MAX_PINS)
    expect(b.note).toBe('2 pinned points are off the mesh. At most 8 points: 2 dropped.')
    expect(pinsFromUrl('1,0;2,0', 2, onMesh)).toEqual({
      pins: [
        { n: 1, um: [1, 0] },
        { n: 2, um: [2, 0] },
      ],
      note: '',
    })
  })

  test('pins_of_the_other_dimension', () => {
    // Review Focus 4: 2D points on a 3D result and 3D points on a 2D one are dropped, named
    const onMesh = () => true
    const three = pinsFromUrl('1,2;3,4,5;6.25,7;8,9,10', 3, onMesh)
    expect(three.pins).toEqual([
      { n: 1, um: [3, 4, 5] },
      { n: 2, um: [8, 9, 10] },
    ])
    expect(three.note).toBe('2 2D points dropped, the result is 3D: 1,2; 6.3,7.')
    const two = pinsFromUrl('1,2;3,4,5', 2, onMesh)
    expect(two.pins).toEqual([{ n: 1, um: [1, 2] }])
    expect(two.note).toBe('A 3D point dropped, the result is 2D: 3,4,5.')
    // with the others: the dimension first, then off the mesh, then the most
    const off = pinsFromUrl('1,2,3;-1,0;-2,0', 2, ([x]) => x >= 0)
    expect(off.pins).toEqual([])
    expect(off.note).toBe(
      'A 3D point dropped, the result is 2D: 1,2,3. 2 pinned points are off the mesh.',
    )
  })

  test('round_trip', () => {
    for (const text of ['30412.3,20000', '1,2;3.5,-4;0.1,0.2', '', '1,2,3;4.5,0,-6.1']) {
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

describe('a point picked on the surface of a 3D mesh', () => {
  // the cube [0, 600]^3: inside when every coordinate is
  const onMesh = (um: readonly number[]) => um.every((x) => x >= 0 && x <= 600)

  test('rounded_to_a_tenth_and_on_the_mesh', () => {
    expect(pointOnMesh([123.456, 600, 7.04], [0, -1, 0], onMesh, 2)).toEqual([123.5, 600, 7])
  })

  test('stepped_into_the_mesh_along_the_view', () => {
    // off the top face by 0.3 um, the view looking down into it
    expect(pointOnMesh([300.02, 300, 600.3], [0, 0, -1], onMesh, 2)).toEqual([300, 300, 600])
    // obliquely: each step rounded
    const p = pointOnMesh([600.24, 10, 10], [-Math.SQRT1_2, Math.SQRT1_2, 0], onMesh, 2)
    expect(p).toBeDefined()
    expect(onMesh(p ?? [])).toBe(true)
    for (const x of p ?? []) expect(Math.abs(x * 10 - Math.round(x * 10))).toBeLessThan(1e-9)
  })

  test('none_beyond_its_reach', () => {
    expect(pointOnMesh([300, 300, 610], [0, 0, -1], onMesh, 2)).toBeUndefined()
    expect(pointOnMesh([300, 300, 610], [0, 0, -1], onMesh, 20)).toEqual([300, 300, 600])
  })
})
