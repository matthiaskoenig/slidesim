// The levels of the iso-surfaces of a panel in the 3D view's iso mode: three, each one of
// - `auto`: at 25, 50 or 75 % of the panel's colour range (its first, second or third), which it
//   follows as the range changes; every level is so when the mode opens or the variable is new;
// - a value in the variable's units, once the user entered one: it stays as the range or the time
//   changes (a level outside the field's values at a time draws nothing);
// - `off`: not drawn (the user emptied its field).
// In the page's URL (`iso=`): the levels of each panel, `,` between them, `;` between the panels
// in their order; an `auto` level empty, a value as a number, `off` as `off` (`1.5,,off;,,`).
// Nothing when every level of every panel is `auto`.

/** A level of a panel's iso-surfaces. */
export type IsoSlot = number | 'auto' | 'off'

/** Where the `auto` levels are in the colour range, by slot. */
export const ISO_FRACTIONS = [0.25, 0.5, 0.75] as const

/** The levels of a panel by default: all `auto`. */
export const DEFAULT_ISO: readonly IsoSlot[] = ['auto', 'auto', 'auto']

/** The value of each slot in `range`: undefined for one which is off. */
export function isoShown(
  slots: readonly IsoSlot[],
  range: readonly [number, number],
): (number | undefined)[] {
  return slots.map((slot, k) => {
    if (slot === 'off') return undefined
    if (slot !== 'auto') return slot
    const f = ISO_FRACTIONS[k] ?? 0.5
    return range[0] + f * (range[1] - range[0])
  })
}

/** The levels drawn of `slots` in `range`, in their order (those off left out). */
export function isoLevels(slots: readonly IsoSlot[], range: readonly [number, number]): number[] {
  return isoShown(slots, range).filter((v): v is number => v !== undefined)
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
