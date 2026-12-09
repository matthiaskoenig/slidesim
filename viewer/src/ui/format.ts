// The one number format of the shell: 3 significant digits, with units, for the times, the values
// of the probe and the legend. The digits are grouped in threes by a narrow space which does not
// break (1 230, 852 000); an exponent only below 0.001 and from 10^9 on (1.23e−4, 4.56e9).
// Trailing zeros stay (2.00, not 2), so that a number keeps its width while it changes. Labels
// which 3 digits would not tell apart take more (`distinctDigits`: the legend of a narrow range).
// The ticks of a plot have a format of their own (`formatTicks`): their step says the digits.
// The output times have theirs too (`formatTime`): the digits which tell them apart, without
// trailing zeros (0 s, 60 s, 1.5 min), since they are read beside one another (0 s / 120 s).

/** The minus sign of the numbers shown (U+2212), not the hyphen. */
const MINUS = '−'

/** Between a number and its units: a space which does not break. */
const NBSP = ' '

/** Between groups of three digits: a narrow space which does not break. */
const GROUP = ' '

/** The digits before the decimal point of `text` grouped in threes. */
function group(text: string): string {
  const [whole = '', fraction] = text.split('.')
  const digits = whole.replace(/\B(?=(\d{3})+(?!\d))/g, GROUP)
  return fraction === undefined ? digits : `${digits}.${fraction}`
}

/** `1.23e-4` as shown: `1.23e−4`. */
function exponential(v: number, digits: number): string {
  const [mantissa = '', exponent = '0'] = v.toExponential(digits).split('e')
  return `${mantissa}e${exponent.replace('+', '').replace('-', MINUS)}`
}

/** `v` to `digits` significant digits (3 unless labels need more to differ). */
export function formatNumber(v: number, digits = 3): string {
  if (Number.isNaN(v)) return 'NaN'
  if (!Number.isFinite(v)) return v > 0 ? '∞' : `${MINUS}∞`
  // rounded first, so that the choice of notation is that of the number shown (999.6 is 1 000)
  const r = Number(Math.abs(v).toPrecision(digits))
  let text: string
  if (r === 0) {
    text = (0).toFixed(digits - 1)
  } else if (r < 1e-3 || r >= 1e9) {
    text = exponential(r, digits - 1)
  } else if (r >= 10 ** (digits - 1)) {
    text = group(r.toFixed(0))
  } else {
    text = r.toPrecision(digits)
  }
  return v < 0 && r !== 0 ? `${MINUS}${text}` : text
}

/**
 * The significant digits, from 3 up to 8, with which the labels of `values` differ where the
 * values do: the ends and middle of a narrow range far from zero (4.990, 4.995, 5.000).
 */
export function distinctDigits(values: readonly number[]): number {
  const distinct = new Set(values).size
  for (let digits = 3; digits < 8; digits++) {
    if (new Set(values.map((v) => formatNumber(v, digits))).size === distinct) return digits
  }
  return 8
}

/**
 * The labels of the ticks of an axis, `step` apart: as many decimals as the step has (0, 5, 10;
 * 4.990, 4.992), grouped as `formatNumber`; an exponent (by the step's digits) where the ticks are
 * below 0.001 or from 10^9 on.
 */
export function formatTicks(ticks: readonly number[], step: number): string[] {
  const largest = Math.max(...ticks.map(Math.abs))
  const stepPower = Math.floor(Math.log10(Math.abs(step)))
  if (!Number.isFinite(stepPower)) return ticks.map((v) => formatNumber(v))
  const sign = (v: number, text: string) => (v < 0 && Number(text) !== 0 ? `${MINUS}${text}` : text)
  if (largest >= 1e9 || largest < 1e-3) {
    const power = Math.floor(Math.log10(largest || Math.abs(step)))
    const digits = Math.max(0, power - stepPower)
    return ticks.map((v) => (v === 0 ? '0' : sign(v, exponential(Math.abs(v), digits))))
  }
  const decimals = Math.max(0, -stepPower)
  return ticks.map((v) => sign(v, group(Math.abs(v).toFixed(decimals))))
}

/** The superscripts of the powers of units. */
const SUPERSCRIPTS: Record<string, string> = { '2': '\u00b2', '3': '\u00b3', '-1': '\u207b\u00b9' }

/**
 * The units as shown: `um` is µm, a power a superscript and a product a middle dot (`um/s`
 * µm/s, `mM*um^3` mM·µm³; written with a space, `mM um^3`, mM µm³).
 */
export function displayUnits(units: string): string {
  return units
    .replace(/(^|[*/ (])um\b/g, '$1µm')
    .replace(/\^(-1|2|3)\b/g, (_, power: string) => SUPERSCRIPTS[power] ?? `^${power}`)
    .replace(/\*/g, '\u00b7')
}

/** The SI prefixes of the mole from atto up, a factor of 1000 apart. */
const MOLE_PREFIXES = ['a', 'f', 'p', 'n', 'µ', 'm', ''] as const

/**
 * An amount of substance of `attomoles` (amol; 1 mM·µm³ is exactly 1 amol) to 3 significant
 * digits in mol with the SI prefix from amol up to mol which puts them between 1 and 999
 * (−160 pmol, 25.2 pmol, 1.23 fmol), amol below that (0.0412 amol) and mol above (1 230 mol);
 * mol for 0 and what is not finite. `per` follows the unit: `/µm` for the amounts of a 2D
 * lobule, per µm of its thickness (1 mM·µm² is 1 amol/µm).
 */
export function formatAmount(attomoles: number, per = ''): string {
  const { prefix, scale } = molePrefix(attomoles)
  return `${formatNumber(attomoles / scale)}${NBSP}${prefix}mol${per}`
}

/**
 * The SI prefix of the mole which `formatAmount` takes for `attomoles` (rounded to 3 significant
 * digits first, so that it is that of the number shown: 999.6 amol is 1.00 fmol), and the
 * attomoles in one of its unit.
 */
export function molePrefix(attomoles: number): { prefix: string; scale: number } {
  const r = Number(Math.abs(attomoles).toPrecision(3))
  let k = 0
  if (!Number.isFinite(r) || r === 0) k = MOLE_PREFIXES.length - 1
  else while (k < MOLE_PREFIXES.length - 1 && r >= 1000 ** (k + 1)) k++
  return { prefix: MOLE_PREFIXES[k] ?? '', scale: 1000 ** k }
}

/** `v` to `digits` significant digits with its units (none for `''`). */
export function formatQuantity(v: number, units: string, digits = 3): string {
  const shown = displayUnits(units)
  return shown ? `${formatNumber(v, digits)}${NBSP}${shown}` : formatNumber(v, digits)
}

/** The unit of the times of a store: one for all of them, so the text keeps its form in a run. */
export interface TimeUnit {
  name: 's' | 'min' | 'h'
  /** Seconds per unit. */
  seconds: number
  /** The significant digits which tell the times apart in this unit (`distinctDigits`). */
  digits: number
}

/**
 * The unit of `times` (s), by the last one, also of a run not computed to its end (so that the
 * unit never changes during it): s below 10 min, min up to 10 h (a run of 600 min reads 7 min
 * at 7 min), h beyond. With it the digits which tell all of `times` apart.
 */
export function timeUnit(times: ArrayLike<number>): TimeUnit {
  const last = times.length > 0 ? Math.abs(times[times.length - 1] ?? 0) : 0
  const [name, seconds]: [TimeUnit['name'], number] =
    last < 600 ? ['s', 1] : last <= 36000 ? ['min', 60] : ['h', 3600]
  return { name, seconds, digits: distinctDigits(Array.from(times, (t) => t / seconds)) }
}

/** The time `t` (s) in `unit`, to its digits, without trailing zeros: `0 s`, `1.5 min`. */
export function formatTime(t: number, unit: TimeUnit): string {
  const text = formatNumber(t / unit.seconds, unit.digits)
    .replace(/(\.\d*?)0+(?=e|$)/, '$1')
    .replace(/\.(?=e|$)/, '')
  return `${text}${NBSP}${unit.name}`
}

/** A position in um, to 0.1 um: a coordinate, not a value of the model. */
export function formatPosition(um: number): string {
  const text = Math.abs(um).toFixed(1)
  return um < 0 && Number(text) !== 0 ? `${MINUS}${text}` : text
}

/** Where a point is, in words: `x 1.0, y 2.0 µm` (and `z` in 3D). */
export function formatWhere(um: readonly number[]): string {
  const names = ['x', 'y', 'z']
  return `${um.map((v, k) => `${names[k] ?? ''} ${formatPosition(v)}`).join(', ')} µm`
}

/** An id as words: `central_wall` is "central wall". */
export function readable(id: string): string {
  return id.replace(/_+/g, ' ').trim()
}

/** The name of a study or scene file without its directory and extensions, as words. */
export function fileTitle(file: string): string {
  const base = file.split(/[\\/]/).pop() ?? file
  return readable(base.replace(/(\.(study|scene))?\.json$/, ''))
}

/** An integer with its digits grouped in threes by a narrow space which does not break. */
export function grouped(n: number): string {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, '\u202f')
}
