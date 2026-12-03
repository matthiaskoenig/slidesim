// The pinned points: at most MAX_PINS, each with a number of its own (1 to MAX_PINS), which it
// keeps while it is pinned and which gives it its colour (the categorical palette of theme.css,
// `--_pin-<n>`, a light and a dark one). A new point takes the lowest number free. In the page's
// URL they are `?pins=x1,y1;x2,y2` (a 2D result) or `?pins=x1,y1,z1;x2,y2,z2` (a 3D one), in um,
// rounded to 0.1 um; points of the other dimension are dropped with a note naming them.

/** The most points pinned at once: the size of the palette. */
export const MAX_PINS = 8

/** A point of a 2D or a 3D result, um. */
export type Point = [number, number] | [number, number, number]

/** A pinned point: its number and where it is, um. */
export interface Pin {
  n: number
  um: Point
}

/** `pins` with a point at `um`, under the lowest number free, by number; undefined when full. */
export function addPin(pins: readonly Pin[], um: Point): Pin[] | undefined {
  const taken = new Set(pins.map((p) => p.n))
  const n = Array.from({ length: MAX_PINS }, (_, k) => k + 1).find((k) => !taken.has(k))
  if (n === undefined) return undefined
  return [...pins, { n, um }].sort((a, b) => a.n - b.n)
}

/** `pins` without the point of number `n`; the others keep theirs. */
export function removePin(pins: readonly Pin[], n: number): Pin[] {
  return pins.filter((p) => p.n !== n)
}

/** The colour of point `n` and the ink of a number written on it, as CSS variables. */
export function pinStyle(n: number): Record<string, string> {
  return { '--pin': `var(--_pin-${String(n)})`, '--pin-ink': `var(--_pin-ink-${String(n)})` }
}

/** `v` rounded to 0.1, as the URL writes it (no `-0`). */
function tenth(v: number): string {
  const r = Math.round(v * 10) / 10
  return String(r === 0 ? 0 : r)
}

/** A point as the URL holds it: `x,y` or `x,y,z`, um, to 0.1 um. */
export function formatPoint(um: readonly number[]): string {
  return um.map(tenth).join(',')
}

/** The points as the URL holds them: `x1,y1;x2,y2` (or with z), um, to 0.1 um. */
export function formatPins(pins: readonly Pin[]): string {
  return pins.map(({ um }) => formatPoint(um)).join(';')
}

/**
 * The points of `text` (`x1,y1;x2,y2`, or `x1,y1,z1;...`), in its order, of two or three
 * coordinates; what is not a point is dropped.
 */
export function parsePins(text: string | null | undefined): Point[] {
  const out: Point[] = []
  for (const pair of (text ?? '').split(';')) {
    const parts = pair.split(',').map((s) => s.trim())
    if (parts.length < 2 || parts.length > 3 || parts.some((s) => s === '')) continue
    const xs = parts.map(Number)
    if (!xs.every(Number.isFinite)) continue
    out.push(xs as Point)
  }
  return out
}

/** The message of a point off the mesh. */
export const OFF_MESH = 'The pinned point is off the mesh.'

/** The message of a point beyond the most. */
export function tooMany(dropped?: number): string {
  const most = `At most ${String(MAX_PINS)} points`
  return dropped === undefined
    ? `${most}: remove one first.`
    : `${most}: ${String(dropped)} dropped.`
}

/**
 * The message of the points `dropped` which are not of a result of `dimension`, naming them; empty
 * for none.
 */
export function otherDimension(dropped: readonly (readonly number[])[], dimension: 2 | 3): string {
  if (dropped.length === 0) return ''
  const other = dimension === 2 ? '3D' : '2D'
  const named = dropped.map(formatPoint).join('; ')
  const result = `the result is ${String(dimension)}D: ${named}.`
  return dropped.length === 1
    ? `A ${other} point dropped, ${result}`
    : `${String(dropped.length)} ${other} points dropped, ${result}`
}

/**
 * The points of a URL's `text` of a result of `dimension` which lie on the mesh (`onMesh`), the
 * first MAX_PINS of them, numbered in their order; `note` says what was dropped, or is empty.
 */
export function pinsFromUrl(
  text: string | null | undefined,
  dimension: 2 | 3,
  onMesh: (um: Point) => boolean,
): { pins: Pin[]; note: string } {
  const parsed = parsePins(text)
  const points = parsed.filter((p) => p.length === dimension)
  const on = points.filter(onMesh)
  const off = points.length - on.length
  const notes = []
  const wrong = otherDimension(
    parsed.filter((p) => p.length !== dimension),
    dimension,
  )
  if (wrong) notes.push(wrong)
  if (off === 1) notes.push(OFF_MESH)
  if (off > 1) notes.push(`${String(off)} pinned points are off the mesh.`)
  if (on.length > MAX_PINS) notes.push(tooMany(on.length - MAX_PINS))
  return {
    pins: on.slice(0, MAX_PINS).map((um, k) => ({ n: k + 1, um })),
    note: notes.join(' '),
  }
}

/** The steps of 0.1 um `pointOnMesh` takes at most. */
const MOST_STEPS = 200

/**
 * The point of a 3D mesh's surface at `p` (um), seen along `ray` (a unit vector from the eye), as
 * a pin keeps it: rounded to 0.1 um as the URL holds it, and on the mesh (`onMesh`). A point read
 * from the GPU lies on the surface to within its depth's precision, a little outside as often as
 * inside, and so may its rounding: it is stepped into the mesh along the ray by 0.1 um, rounded
 * at each step, until `onMesh` takes it; undefined when none within `reach` um does.
 */
export function pointOnMesh(
  p: readonly [number, number, number],
  ray: readonly [number, number, number],
  onMesh: (um: Point) => boolean,
  reach: number,
): Point | undefined {
  const steps = Math.min(Math.ceil(reach / 0.1), MOST_STEPS)
  const round = (v: number) => {
    const r = Math.round(v * 10) / 10
    return r === 0 ? 0 : r
  }
  let last = ''
  for (let k = 0; k <= steps; k++) {
    const q: Point = [
      round(p[0] + 0.1 * k * ray[0]),
      round(p[1] + 0.1 * k * ray[1]),
      round(p[2] + 0.1 * k * ray[2]),
    ]
    // a step along an oblique ray may round to the point before it
    const key = q.join()
    if (key === last) continue
    last = key
    if (onMesh(q)) return q
  }
  return undefined
}

/** A point as the time courses know it: a point elsewhere under the same number is another. */
export function pinKey(pin: Pin): string {
  return `${String(pin.n)}@${pin.um.map(String).join(',')}`
}
