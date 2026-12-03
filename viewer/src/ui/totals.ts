// The totals of a run over the output times (`totals/<name>`, docs/contracts.md) as the Totals
// plot shows them: grouped by what they are (the amounts in the domain and in the cells, the
// flows through each boundary tag, the uptake into the cells, the terms of the mass balance),
// named in words, the ones shown each with a number of its own (its colour, the palette of the
// pinned points, which it keeps while it is shown), plotted in a lane per units.
import type { Total } from '../source/types'
import type { PlotLane } from './course-plot'
import { readable } from './format'
import { MAX_PINS } from './pins'

/** The most totals shown at once: the size of the palette. */
export const MAX_TOTALS = MAX_PINS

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

/** The total `name` in words: `S`, `T in the cells`, `S in through portal wall`, `S exchange`. */
export function totalLabel(name: string): string {
  const [first = '', second = '', ...rest] = name.split('.')
  if (first === 'cells' && rest.join('.') === 'amount') return `${second} in the cells`
  if (second === 'amount' && rest.length === 0) return first
  if (second === 'inflow' && rest.length > 0)
    return `${first} in through ${readable(rest.join('.'))}`
  if (second === 'from_cells' && rest.length === 0) return `${first} from the cells`
  if (second === '') return readable(first)
  return `${first} ${readable([second, ...rest].join(' '))}`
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
 * per units (amounts and rates), in the order of the run, a line per total.
 */
export function totalLanes(
  totals: readonly Total[],
  shown: readonly ShownTotal[],
  times: ArrayLike<number>,
  written: number,
): PlotLane[] {
  const lanes = new Map<string, PlotLane>()
  for (const total of totals) {
    const s = shown.find((x) => x.name === total.name)
    if (!s) continue
    let lane = lanes.get(total.units)
    if (!lane) {
      const label = total.units.endsWith('/s') ? 'Rates' : 'Amounts'
      lane = { key: total.units, label, units: total.units, lines: [] }
      lanes.set(total.units, lane)
    }
    const n = Math.min(written, total.values.length)
    lane.lines.push({
      n: s.n,
      name: totalLabel(total.name),
      data: { 'data-total': total.name },
      points: Array.from({ length: n }, (_, t) => ({
        t,
        time: times[t] ?? 0,
        value: total.values[t] ?? NaN,
      })),
    })
  }
  return [...lanes.values()]
}
