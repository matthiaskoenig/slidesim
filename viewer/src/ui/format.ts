// The one number format of the shell: 3 significant digits, with units, for the times, the values
// of the probe, the legend and the plot. Trailing zeros stay (2.00, not 2), so that a number keeps
// its width while it changes; very small and large numbers take an exponent (1.23e−4).

/** The minus sign of the numbers shown (U+2212), not the hyphen. */
const MINUS = '−'

/** Between a number and its units: a space which does not break. */
const NBSP = ' '

/** `v` to 3 significant digits. */
export function formatNumber(v: number): string {
  if (Number.isNaN(v)) return 'NaN'
  if (!Number.isFinite(v)) return v > 0 ? '∞' : `${MINUS}∞`
  // rounded first, so that the choice of notation is that of the number shown (999.6 is 1.00e3)
  const r = Number(Math.abs(v).toPrecision(3))
  let digits: string
  if (r === 0) {
    digits = '0.00'
  } else if (r < 1e-3 || r >= 1e4) {
    const [mantissa = '', exponent = '0'] = r.toExponential(2).split('e')
    digits = `${mantissa}e${exponent.replace('+', '').replace('-', MINUS)}`
  } else if (r >= 100) {
    digits = r.toFixed(0)
  } else {
    digits = r.toPrecision(3)
  }
  return v < 0 && r !== 0 ? `${MINUS}${digits}` : digits
}

/** The units as shown: `um` is µm. */
export function displayUnits(units: string): string {
  return units === 'um' ? 'µm' : units
}

/** `v` to 3 significant digits with its units (none for `''`). */
export function formatQuantity(v: number, units: string): string {
  const shown = displayUnits(units)
  return shown ? `${formatNumber(v)}${NBSP}${shown}` : formatNumber(v)
}

/** The unit of the times of a store: one for all of them, so the text keeps its form in a run. */
export interface TimeUnit {
  name: 's' | 'min' | 'h'
  /** Seconds per unit. */
  seconds: number
}

/** The unit of `times` (s): by the last one, s below 2 min, min below 2 h, h from there. */
export function timeUnit(times: ArrayLike<number>): TimeUnit {
  const last = times.length > 0 ? Math.abs(times[times.length - 1] ?? 0) : 0
  if (last < 120) return { name: 's', seconds: 1 }
  if (last < 7200) return { name: 'min', seconds: 60 }
  return { name: 'h', seconds: 3600 }
}

/** The time `t` (s) in `unit`, as `formatQuantity`. */
export function formatTime(t: number, unit: TimeUnit): string {
  return formatQuantity(t / unit.seconds, unit.name)
}

/** A position in um, to 0.1 um: a coordinate, not a value of the model. */
export function formatPosition(um: number): string {
  const text = Math.abs(um).toFixed(1)
  return um < 0 && Number(text) !== 0 ? `${MINUS}${text}` : text
}
