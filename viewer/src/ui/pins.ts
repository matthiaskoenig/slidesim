// The pinned points: at most MAX_PINS, each with a number of its own (1 to MAX_PINS), which it
// keeps while it is pinned and which gives it its colour (the categorical palette of theme.css,
// `--_pin-<n>`, a light and a dark one). A new point takes the lowest number free. In the page's
// URL they are `?pins=x1,y1;x2,y2`, in um, rounded to 0.1 um.

/** The most points pinned at once: the size of the palette. */
export const MAX_PINS = 8

/** A pinned point: its number and where it is, um. */
export interface Pin {
  n: number
  um: [number, number]
}

/** `pins` with a point at `um`, under the lowest number free, by number; undefined when full. */
export function addPin(pins: readonly Pin[], um: [number, number]): Pin[] | undefined {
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

/** The points as the URL holds them: `x1,y1;x2,y2`, um, to 0.1 um. */
export function formatPins(pins: readonly Pin[]): string {
  return pins.map(({ um: [x, y] }) => `${tenth(x)},${tenth(y)}`).join(';')
}

/** The points of `text` (`x1,y1;x2,y2`), in its order; what is not a point is dropped. */
export function parsePins(text: string | null | undefined): [number, number][] {
  const out: [number, number][] = []
  for (const pair of (text ?? '').split(';')) {
    const parts = pair.split(',').map((s) => s.trim())
    if (parts.length !== 2 || parts.some((s) => s === '')) continue
    const [x, y] = parts.map(Number)
    if (x === undefined || y === undefined || !Number.isFinite(x) || !Number.isFinite(y)) continue
    out.push([x, y])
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
 * The points of a URL's `text` which lie on the mesh (`onMesh`), the first MAX_PINS of them,
 * numbered in their order; `note` says what was dropped, or is empty.
 */
export function pinsFromUrl(
  text: string | null | undefined,
  onMesh: (um: [number, number]) => boolean,
): { pins: Pin[]; note: string } {
  const points = parsePins(text)
  const on = points.filter(onMesh)
  const off = points.length - on.length
  const notes = []
  if (off === 1) notes.push(OFF_MESH)
  if (off > 1) notes.push(`${String(off)} pinned points are off the mesh.`)
  if (on.length > MAX_PINS) notes.push(tooMany(on.length - MAX_PINS))
  return {
    pins: on.slice(0, MAX_PINS).map((um, k) => ({ n: k + 1, um })),
    note: notes.join(' '),
  }
}

/** A point as the time courses know it: a point elsewhere under the same number is another. */
export function pinKey(pin: Pin): string {
  return `${String(pin.n)}@${String(pin.um[0])},${String(pin.um[1])}`
}
