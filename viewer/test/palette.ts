// The colours of the categorical palettes of theme.css (the pinned points, the totals) as the
// tests check them: contrast on the background, the distance of two colours in OKLab, also as a
// reader with protanopia or deuteranopia sees them.
import { readFileSync } from 'node:fs'

/** The colours of `--_<name>-<n>` (1 to `count`) in theme.css: its light and its dark one. */
export function paletteTokens(name: string, count: number): [string, string][] {
  const css = readFileSync(new URL('../src/theme.css', import.meta.url), 'utf8')
  const host = css.slice(css.indexOf(':host {'), css.indexOf('}', css.indexOf(':host {')))
  return Array.from({ length: count }, (_, k) => {
    const token = `--_${name}-${String(k + 1)}`
    const re = new RegExp(`${token}:\\s*light-dark\\(([^,]+),\\s*([^)]+\\))\\)`)
    const match = re.exec(host)
    if (!match) throw new Error(`no ${token}`)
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

export function contrast(a: string, b: string): number {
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
export function deltaE(a: string, b: string, kind?: string): number {
  const see = (c: string) => oklab(kind ? times(CVD[kind] ?? [], linear(c)) : linear(c))
  const [p, q] = [see(a), see(b)]
  return 100 * Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
}

/** The pairs of colours which must be told apart: neighbours in order, and all of the first 3. */
export function pairsOf(colours: string[]): [string, string][] {
  const neighbours = colours.slice(1).map((c, k): [string, string] => [colours[k] ?? '', c])
  const first = colours.slice(0, 3)
  const all = first.flatMap((a, i) => first.slice(i + 1).map((b): [string, string] => [a, b]))
  return [...neighbours, ...all]
}
