// The totals of a run over the output times (`totals/<name>`, docs/contracts.md) as the Totals
// plot shows them: grouped by what they are (the amounts in the domain and in the cells, the
// flows through each boundary tag, the uptake into the cells, the terms of the mass balance),
// named in words, the ones shown each with a letter of its own (A to H, and its colour, the
// palette `--_total-<n>` of theme.css, apart from the pinned points' numbers and colours), which it
// keeps while it is shown, plotted in a lane per units. The amounts of substance (mM·µm³, which is
// amol; mM·µm² in 2D, amol per µm of the lobule's thickness) show in mol with an SI prefix, one per
// lane, as the live page's totals do (`formatAmount`); their rates per s.
import type { Total } from '../source/types'
import type { PlotLane } from './course-plot'
import { formatAmount, formatQuantity, molePrefix, readable } from './format'

/** The most totals shown at once: the size of the palette. */
export const MAX_TOTALS = 8

/** The letters of the totals shown, by their number. */
const LETTERS = 'ABCDEFGH'

/** The letter of the total shown under number `n` (1 to MAX_TOTALS). */
export function totalLetter(n: number): string {
  return LETTERS[n - 1] ?? '?'
}

/** The colour of the total shown under number `n` and the ink of its letter, as CSS variables. */
export function totalStyle(n: number): Record<string, string> {
  return { '--pin': `var(--_total-${String(n)})`, '--pin-ink': 'var(--_total-ink)' }
}

/**
 * What follows the mol of a total of `units`: `''` (an amount in 3D), `/µm` (in 2D), `/s` and
 * `/(µm·s)` (their rates); undefined for units which are no amount of substance. The factors as
 * the mesh engine writes them (`mM*um^3`) or as the voxel engine does (`mM um^3`).
 */
export function amountSuffix(units: string): string | undefined {
  const m = /^mM[* ]um\^([23])(\/s)?$/.exec(units)
  if (!m) return undefined
  const per = m[1] === '2'
  if (m[2]) return per ? '/(µm·s)' : '/s'
  return per ? '/µm' : ''
}

/** A value of a total of `units` in words: an amount in mol with its own SI prefix. */
export function formatTotal(value: number, units: string): string {
  const suffix = amountSuffix(units)
  return suffix === undefined ? formatQuantity(value, units) : formatAmount(value, suffix)
}

/** A total shown: its name and its number. */
export interface ShownTotal {
  name: string
  n: number
}

/** What a total is, by its name. */
export type TotalGroup = 'amounts' | 'flows' | 'uptake' | 'balance'

const GROUP_LABELS: Record<TotalGroup, string> = {
  amounts: 'Amounts',
  flows: 'Flows',
  uptake: 'Uptake',
  balance: 'Balance',
}

/**
 * The group of the total `name`: `<f>.amount` and `cells.<s>.amount` amounts, `<f>.inflow.<tag>`
 * a flow, `<f>.exchange` (the rate, negative into the cells) and `<f>.from_cells` (the amount
 * since the start) uptake, the other terms of the balance (`storage_rate`, `source`,
 * `positivity`, `advection_defect`, `residual`) balance.
 */
export function groupOf(name: string): TotalGroup {
  const parts = name.split('.')
  if (parts.at(-1) === 'amount') return 'amounts'
  if (parts[1] === 'inflow') return 'flows'
  if (parts[1] === 'exchange' || parts[1] === 'from_cells') return 'uptake'
  return 'balance'
}

/** The totals in their groups, each in the order of the run; groups without totals left out. */
export function totalGroups(
  totals: readonly Total[],
): { group: TotalGroup; label: string; totals: Total[] }[] {
  return (Object.keys(GROUP_LABELS) as TotalGroup[])
    .map((group) => ({
      group,
      label: GROUP_LABELS[group],
      totals: totals.filter((t) => groupOf(t.name) === group),
    }))
    .filter((g) => g.totals.length > 0)
}

/** The terms of a field's balance in words, after the field's name. */
const TERMS: Record<string, string> = {
  exchange: 'exchange with the cells',
  from_cells: 'from the cells since the start',
  storage_rate: 'rate of change',
  source: 'source',
  positivity: 'positivity correction',
  advection_defect: 'advection defect',
  residual: 'balance residual',
}

/**
 * The total `name` in words: `S`, `T in the cells`, `S in through portal wall`, `S in through
 * the untagged boundary`, `S exchange with the cells`, `S balance residual`.
 */
export function totalLabel(name: string): string {
  const [first = '', second = '', ...rest] = name.split('.')
  if (first === 'cells' && rest.join('.') === 'amount') return `${second} in the cells`
  if (second === 'amount' && rest.length === 0) return first
  if (second === 'inflow' && rest.length > 0) {
    const tag = rest.join('.')
    return `${first} in through ${tag === 'untagged' ? 'the untagged boundary' : readable(tag)}`
  }
  const term = rest.length === 0 ? TERMS[second] : undefined
  if (term) return `${first} ${term}`
  if (second === '') return readable(first)
  return `${first} ${readable([second, ...rest].join(' '))}`
}

/**
 * The total `name` in words for a hint line: its whole name (which a legend may cut) and its
 * description, the name alone when the store has none.
 */
export function totalHint(name: string, description: string): string {
  const what = description.trim()
  return what === '' ? totalLabel(name) : `${totalLabel(name)}: ${what}`
}

/** The totals shown at first: the amounts of the fields, else the first total. */
export function defaultTotals(totals: readonly Total[]): ShownTotal[] {
  const amounts = totals.filter(
    (t) => groupOf(t.name) === 'amounts' && !t.name.startsWith('cells.'),
  )
  const first = amounts.length > 0 ? amounts : totals.slice(0, 1)
  return first.slice(0, MAX_TOTALS).map((t, k) => ({ name: t.name, n: k + 1 }))
}

/**
 * `shown` with the total `name` taken away where it is shown, else added under the lowest number
 * free (by number); `shown` itself when it is full.
 */
export function toggleTotal(shown: readonly ShownTotal[], name: string): ShownTotal[] {
  if (shown.some((s) => s.name === name)) return shown.filter((s) => s.name !== name)
  const taken = new Set(shown.map((s) => s.n))
  const n = Array.from({ length: MAX_TOTALS }, (_, k) => k + 1).find((k) => !taken.has(k))
  if (n === undefined) return shown as ShownTotal[]
  return [...shown, { name, n }].sort((a, b) => a.n - b.n)
}

/**
 * The lanes of the totals `shown` among `totals` at the `written` of the output `times`: a lane
 * per units (amounts and rates), in the order of the run, a line per total. An amount's lane is
 * in mol with the SI prefix of its largest value written (`fmol/µm`, `pmol/s`).
 */
export function totalLanes(
  totals: readonly Total[],
  shown: readonly ShownTotal[],
  times: ArrayLike<number>,
  written: number,
): PlotLane[] {
  const lanes = new Map<string, { units: string; totals: [Total, ShownTotal][] }>()
  for (const total of totals) {
    const s = shown.find((x) => x.name === total.name)
    if (!s) continue
    let lane = lanes.get(total.units)
    if (!lane) lanes.set(total.units, (lane = { units: total.units, totals: [] }))
    lane.totals.push([total, s])
  }
  return [...lanes.values()].map(({ units, totals: members }) => {
    const n = (total: Total) => Math.min(written, total.values.length)
    const suffix = amountSuffix(units)
    let scale = 1
    let shownUnits = units
    if (suffix !== undefined) {
      const largest = Math.max(
        0,
        ...members.flatMap(([total]) =>
          Array.from(total.values.subarray(0, n(total)), Math.abs).filter(Number.isFinite),
        ),
      )
      const unit = molePrefix(largest)
      scale = unit.scale
      shownUnits = `${unit.prefix}mol${suffix}`
    }
    return {
      key: units,
      label: units.endsWith('/s') ? 'Rates' : 'Amounts',
      units: shownUnits,
      lines: members.map(([total, s]) => ({
        n: s.n,
        mark: totalLetter(s.n),
        style: totalStyle(s.n),
        name: totalLabel(total.name),
        data: { 'data-total': total.name },
        points: Array.from({ length: n(total) }, (_, t) => ({
          t,
          time: times[t] ?? 0,
          value: (total.values[t] ?? NaN) / scale,
        })),
      })),
    }
  })
}
