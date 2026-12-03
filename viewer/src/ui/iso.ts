// The levels of the iso-surfaces of a panel in the 3D view's iso mode: three, each one of
// - `auto`: at 25, 50 or 75 % (its first, second or third) of the span of the variable's values at
//   the time shown when the levels were set (`valuesExtent`), then fixed in units: they do not
//   move with the colour range or the time. Every level is so when the mode opens or the variable
//   is new, taken at the time shown then;
// - a value in the variable's units, once the user entered one, which stays;
// - `off`: not drawn (the user emptied its field).
// A level outside the field's values at a time draws nothing (`noIsoNote` says why).
// In the page's URL (`iso=`): the levels of each panel, `,` between them, `;` between the panels
// in their order; an `auto` level empty (taken at the time shown when the page opens on it), a
// value as a number, `off` as `off` (`1.5,,off;,,`). Nothing when every level is `auto`.

/** A level of a panel's iso-surfaces. */
export type IsoSlot = number | 'auto' | 'off'

/** Where the `auto` levels are in the span of the values, by slot. */
export const ISO_FRACTIONS = [0.25, 0.5, 0.75] as const

/** The levels of a panel by default: all `auto`. */
export const DEFAULT_ISO: readonly IsoSlot[] = ['auto', 'auto', 'auto']

/**
 * The value of each slot, the `auto` ones in the span `at` of the values they were taken at:
 * undefined for one which is off, or `auto` before its values are there (`at` none).
 */
export function isoShown(
  slots: readonly IsoSlot[],
  at: readonly [number, number] | undefined,
): (number | undefined)[] {
  return slots.map((slot, k) => {
    if (slot === 'off') return undefined
    if (slot !== 'auto') return slot
    if (!at) return undefined
    const f = ISO_FRACTIONS[k] ?? 0.5
    return at[0] + f * (at[1] - at[0])
  })
}

/** The levels drawn of `slots` taken at `at`, in their order (those off or not yet left out). */
export function isoLevels(
  slots: readonly IsoSlot[],
  at: readonly [number, number] | undefined,
): number[] {
  return isoShown(slots, at).filter((v): v is number => v !== undefined)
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
