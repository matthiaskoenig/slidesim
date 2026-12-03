// The levels of the iso-surfaces of a panel in the 3D view's iso mode: three, each one of
// - `auto`: the default, not taken yet. When the mode opens, the variable is new or a link gives
//   an empty level, it is taken at 25, 50 or 75 % (its first, second or third) of the span of the
//   variable's values at the time shown (for cell values: of their average at the vertices, which
//   the iso-surfaces are of), rounded to the digits which tell the three apart (`takeLevels`), and
//   is from then on a value like any other. A span of no width (`uniformSpan`: a field uniform
//   then) gives none: the level waits for the values of a time where the field varies;
// - a value in the variable's units (taken, or entered by the user), which stays as the colour
//   range or the time changes;
// - `off`: not drawn (the user emptied its field).
// A level outside the field's values at a time draws nothing (the viewer says why).
// In the page's URL (`iso=`): the levels of each panel, `,` between them, `;` between the panels
// in their order; a value as a number, `off` as `off`, an `auto` level (not taken yet) empty
// (`1.5,,off;,,`). Nothing when every level is `auto`; once taken, the levels are in it as values,
// so that a link shows the same picture at any time.

/** A level of a panel's iso-surfaces. */
export type IsoSlot = number | 'auto' | 'off'

/** Where the `auto` levels are taken in the span of the values, by slot. */
export const ISO_FRACTIONS = [0.25, 0.5, 0.75] as const

/** The levels of a panel by default: all `auto`. */
export const DEFAULT_ISO: readonly IsoSlot[] = ['auto', 'auto', 'auto']

/** The value of each slot: undefined for one which is off or not taken yet. */
export function isoShown(slots: readonly IsoSlot[]): (number | undefined)[] {
  return slots.map((slot) => (typeof slot === 'number' ? slot : undefined))
}

/** The levels drawn of `slots`, in their order. */
export function isoLevels(slots: readonly IsoSlot[]): number[] {
  return slots.filter((slot): slot is number => typeof slot === 'number')
}

/** Whether `slots` has a level not taken yet. */
export function untaken(slots: readonly IsoSlot[]): boolean {
  return slots.includes('auto')
}

/**
 * The span of values whose ends differ by less than this share of their size is of no width: the
 * GPU holds the values in f32 (a share of about 1e-7), so no level between them would draw
 * anything but noise. A solver's uniform field differs in its last bits (the GED block's SI at
 * t = 0: 0.171305983981582 and the double after it).
 */
export const UNIFORM_SHARE = 1e-6

/** Whether the span `extent` of values is of no width: a field uniform within `UNIFORM_SHARE`. */
export function uniformSpan(extent: readonly [number, number]): boolean {
  const [lo, hi] = extent
  return hi - lo <= UNIFORM_SHARE * Math.max(Math.abs(lo), Math.abs(hi))
}

/**
 * `slots` with their `auto` levels taken in the span `extent` of the values: at 25, 50 or 75 % of
 * it, to 3 significant digits or as many more as tell them apart (0.9, 1.8, 2.7; 4.991, 4.994,
 * 4.997).
 */
export function takeLevels(
  slots: readonly IsoSlot[],
  extent: readonly [number, number],
): IsoSlot[] {
  const at = (k: number) => extent[0] + (ISO_FRACTIONS[k] ?? 0.5) * (extent[1] - extent[0])
  const raw = slots.flatMap((slot, k) => (slot === 'auto' ? [at(k)] : []))
  let digits = 3
  const apart = (d: number) => new Set(raw.map((v) => v.toPrecision(d))).size === new Set(raw).size
  while (digits < 15 && !apart(digits)) digits++
  return slots.map((slot, k) => (slot === 'auto' ? Number(at(k).toPrecision(digits)) : slot))
}

/**
 * `v` rounded to `digits` significant digits, in fixed point (never an exponent): 0.900, 4.991,
 * 1250, 12300, 0.00312, 0.00.
 */
export function formatFixed(v: number, digits: number): string {
  if (!Number.isFinite(v)) return ''
  const rounded = Number(v.toPrecision(digits))
  if (rounded === 0) return (0).toFixed(Math.max(digits - 1, 0))
  const exponent = Math.floor(Math.log10(Math.abs(rounded)))
  return rounded.toFixed(Math.min(Math.max(digits - 1 - exponent, 0), 100))
}

/**
 * The text of a level's field: `v` in fixed point with 3 significant digits, or as many more as
 * say it exactly (2.00, 0.900, 4.991, 1250, 0.123456).
 */
export function levelText(v: number): string {
  for (let digits = 3; digits <= 17; digits++) {
    const text = formatFixed(v, digits)
    if (Number(text) === v) return text
  }
  return String(v)
}

/**
 * The places of labels `gap` apart at least for marks at `xs` (in their order), within `lo` and
 * `hi`: each at its mark, or a run of labels which would touch centred on the mean of its marks.
 */
export function spreadLabels(xs: readonly number[], gap: number, lo: number, hi: number): number[] {
  /** Runs of labels: the first one's place, how many, the sum of their marks. */
  let runs = xs.map((x) => ({ start: x, n: 1, sum: x }))
  for (let merged = true; merged;) {
    merged = false
    const out: typeof runs = []
    for (const run of runs) {
      const last = out.at(-1)
      if (last && last.start + last.n * gap > run.start) {
        const n = last.n + run.n
        const sum = last.sum + run.sum
        out[out.length - 1] = { start: sum / n - ((n - 1) / 2) * gap, n, sum }
        merged = true
      } else {
        out.push(run)
      }
    }
    runs = out
  }
  const places = runs.flatMap((run) => Array.from({ length: run.n }, (_, k) => run.start + k * gap))
  // within the bounds, still apart
  for (let k = 0; k < places.length; k++) {
    places[k] = Math.max(places[k] ?? lo, lo, k > 0 ? (places[k - 1] ?? lo) + gap : lo)
  }
  for (let k = places.length - 1; k >= 0; k--) {
    const next = places[k + 1]
    places[k] = Math.min(places[k] ?? hi, hi, next === undefined ? hi : next - gap)
  }
  return places
}

/** The span of each array of values already seen. */
const extents = new WeakMap<Float64Array, [number, number] | undefined>()

/** The lowest and highest of the finite `values`; none without any. Once per array. */
export function valuesExtent(values: Float64Array): [number, number] | undefined {
  if (extents.has(values)) return extents.get(values)
  let [lo, hi] = [Infinity, -Infinity]
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const extent: [number, number] | undefined = lo <= hi ? [lo, hi] : undefined
  extents.set(values, extent)
  return extent
}

/** The levels of the panels as the URL holds them (`1.5,,off;,,`); empty when all are `auto`. */
export function formatIso(panels: readonly (readonly IsoSlot[])[]): string {
  if (panels.every((slots) => slots.every((slot) => slot === 'auto'))) return ''
  return panels
    .map((slots) => slots.map((slot) => (slot === 'auto' ? '' : String(slot))).join(','))
    .join(';')
}

/**
 * The levels of `count` panels of the URL's `text`: what is missing is `auto`, and so is what is
 * not a level, which the note says (as it says levels or panels beyond those there are).
 */
export function parseIso(
  text: string | undefined,
  count: number,
): { value: IsoSlot[][]; note: string } {
  const value = Array.from({ length: count }, () => [...DEFAULT_ISO])
  if (!text) return { value, note: '' }
  const notes: string[] = []
  const panels = text.split(';')
  panels.slice(0, count).forEach((part, p) => {
    const entries = part.split(',')
    entries.slice(0, DEFAULT_ISO.length).forEach((entry, k) => {
      const t = entry.trim()
      const slots = value[p]
      if (!slots || t === '') return
      if (t === 'off') slots[k] = 'off'
      else if (Number.isFinite(Number(t))) slots[k] = Number(t)
      else notes.push(`The iso level ${t} is not a number: the default level is shown.`)
    })
    if (entries.length > DEFAULT_ISO.length) {
      notes.push(
        `A panel has ${String(DEFAULT_ISO.length)} iso levels, not ` +
          `${String(entries.length)}: the others are left out.`,
      )
    }
  })
  if (panels.length > count) {
    notes.push(
      `The iso levels are of ${String(panels.length)} panels, not ${String(count)}: ` +
        'the others are left out.',
    )
  }
  return { value, note: notes.join(' ') }
}
