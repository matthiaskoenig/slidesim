// The levels of the iso-surfaces of a panel in the 3D view's iso mode: three, each one of
// - `auto`: the default, at 25, 50 or 75 % (its first, second or third) of the panel's colour
//   range now (of its decades in a log scale), rounded to the digits which tell the three apart
//   (`autoLevels`); it follows the range: fixed while the range is (of all times, the default, or
//   entered), with the time when the range is of the time shown. A range of no width
//   (`uniformSpan`) gives none;
// - a value in the variable's units, entered by the user, which stays as the range or the time
//   changes;
// - `off`: not drawn (the user emptied its field).
// A level outside the field's values at a time draws nothing (the viewer says why).
// In the page's URL (`iso=`): the levels of each panel, `,` between them, `;` between the panels
// in their order; a value as a number, `off` as `off`, an `auto` level empty (`1.5,,off;,,`).
// Nothing when every level is `auto`: a link shows the same picture through its time and the
// range's mode.

import { scaleOf } from './range'

/** A level of a panel's iso-surfaces. */
export type IsoSlot = number | 'auto' | 'off'

/** Where the `auto` levels lie in the colour range, by slot. */
export const ISO_FRACTIONS = [0.25, 0.5, 0.75] as const

/** The levels of a panel by default: all `auto`. */
export const DEFAULT_ISO: readonly IsoSlot[] = ['auto', 'auto', 'auto']

/** The value of each slot: undefined for one which is off or `auto` (none in its range). */
export function isoShown(slots: readonly IsoSlot[]): (number | undefined)[] {
  return slots.map((slot) => (typeof slot === 'number' ? slot : undefined))
}

/** The levels drawn of `slots`, in their order. */
export function isoLevels(slots: readonly IsoSlot[]): number[] {
  return slots.filter((slot): slot is number => typeof slot === 'number')
}

/** Whether `slots` has an `auto` level. */
export function hasAuto(slots: readonly IsoSlot[]): boolean {
  return slots.includes('auto')
}

/**
 * A span whose ends differ by less than this share of their size is of no width: the GPU holds
 * the values in f32 (a share of about 1e-7) and averages cell values in f32, a few of those
 * apart, so no level between them would draw anything but noise. A solver's uniform field
 * differs in its last bits (the GED block's SI at t = 0: 0.171305983981582 and the double after
 * it; averaged on the GPU, 0.1713059 to 0.1713061), and so does a range of it.
 */
export const UNIFORM_SHARE = 1e-5

/** Whether the span `extent` is of no width: uniform within `UNIFORM_SHARE`. */
export function uniformSpan(extent: readonly [number, number]): boolean {
  const [lo, hi] = extent
  return Math.abs(hi - lo) <= UNIFORM_SHARE * Math.max(Math.abs(lo), Math.abs(hi))
}

/**
 * `slots` with their `auto` levels at 25, 50 or 75 % of the colour range `range` (in a log scale,
 * `log`, of its decades: where the bar has those colours), to 3 significant digits or as many
 * more as tell them apart (1.65, 3.3, 4.95; 4.991, 4.994, 4.997); of a range of no width they stay
 * `auto` (not drawn).
 */
export function autoLevels(
  slots: readonly IsoSlot[],
  range: readonly [number, number],
  log = false,
): IsoSlot[] {
  if (uniformSpan(range)) return [...slots]
  const [lo, hi] = range
  const share = (k: number) => ISO_FRACTIONS[k] ?? 0.5
  const at =
    scaleOf(range, log) === 'log'
      ? (k: number) => lo * (hi / lo) ** share(k)
      : (k: number) => lo + share(k) * (hi - lo)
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
