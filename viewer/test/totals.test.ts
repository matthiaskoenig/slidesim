// The totals of a run over time as the viewer plots them: grouped by what they are, named in
// words, the ones shown each with a number of its own (its colour), in lanes by their units.
import { describe, expect, test } from 'vitest'
import type { Total } from '../src/source/types'
import {
  defaultTotals,
  MAX_TOTALS,
  totalGroups,
  totalLabel,
  totalLanes,
  toggleTotal,
} from '../src/ui/totals'

const total = (name: string, units: string, values: number[]): Total => ({
  name,
  units,
  description: `the ${name}`,
  values: Float64Array.from(values),
})

const TOTALS: Total[] = [
  total('S.amount', 'mM*um^3', [10, 11, 12]),
  total('S.storage_rate', 'mM*um^3/s', [NaN, 1, 1]),
  total('S.source', 'mM*um^3/s', [NaN, 0, 0]),
  total('S.exchange', 'mM*um^3/s', [NaN, -2, -3]),
  total('S.positivity', 'mM*um^3/s', [NaN, 0, 0]),
  total('S.advection_defect', 'mM*um^3/s', [NaN, 0, 0]),
  total('S.inflow.portal_wall', 'mM*um^3/s', [NaN, 4, 5]),
  total('S.inflow.untagged', 'mM*um^3/s', [NaN, 0, 0]),
  total('S.residual', 'mM*um^3/s', [NaN, 1e-12, 2e-12]),
  total('S.from_cells', 'mM*um^3', [NaN, -1, -2]),
  total('P.amount', 'mM*um^3', [0, 1, 2]),
  total('cells.T.amount', 'mM*um^3', [5, 5, 5]),
]

describe('the totals of a run', () => {
  test('totals_are_grouped_by_what_they_are', () => {
    const groups = totalGroups(TOTALS)
    expect(groups.map((g) => [g.label, g.totals.map((t) => t.name)])).toEqual([
      ['Amounts', ['S.amount', 'P.amount', 'cells.T.amount']],
      ['Flows', ['S.inflow.portal_wall', 'S.inflow.untagged']],
      ['Uptake', ['S.exchange', 'S.from_cells']],
      [
        'Balance',
        ['S.storage_rate', 'S.source', 'S.positivity', 'S.advection_defect', 'S.residual'],
      ],
    ])
    // a group without totals is left out
    expect(totalGroups(TOTALS.slice(0, 1)).map((g) => g.label)).toEqual(['Amounts'])
  })

  test('totals_are_named_in_words', () => {
    expect(totalLabel('S.amount')).toBe('S')
    expect(totalLabel('cells.T.amount')).toBe('T in the cells')
    expect(totalLabel('S.inflow.portal_wall')).toBe('S in through portal wall')
    expect(totalLabel('S.inflow.untagged')).toBe('S in through untagged')
    expect(totalLabel('S.exchange')).toBe('S exchange')
    expect(totalLabel('S.from_cells')).toBe('S from the cells')
    expect(totalLabel('S.storage_rate')).toBe('S storage rate')
    expect(totalLabel('S.advection_defect')).toBe('S advection defect')
    expect(totalLabel('odd')).toBe('odd')
  })

  test('the_amounts_of_the_fields_are_shown_at_first', () => {
    expect(defaultTotals(TOTALS)).toEqual([
      { name: 'S.amount', n: 1 },
      { name: 'P.amount', n: 2 },
    ])
    // without the amount of a field, the first total
    expect(defaultTotals(TOTALS.slice(1, 3))).toEqual([{ name: 'S.storage_rate', n: 1 }])
    expect(defaultTotals([])).toEqual([])
  })

  test('a_total_shown_keeps_its_number_and_a_new_one_takes_the_lowest_free', () => {
    let shown = defaultTotals(TOTALS)
    shown = toggleTotal(shown, 'S.amount')
    expect(shown).toEqual([{ name: 'P.amount', n: 2 }])
    shown = toggleTotal(shown, 'S.exchange')
    expect(shown).toEqual([
      { name: 'S.exchange', n: 1 },
      { name: 'P.amount', n: 2 },
    ])
    // at most MAX_TOTALS: one more is not added
    const names = TOTALS.map((t) => t.name)
    let full = defaultTotals([])
    for (const name of names.slice(0, MAX_TOTALS)) full = toggleTotal(full, name)
    expect(full.length).toBe(MAX_TOTALS)
    expect(toggleTotal(full, names[MAX_TOTALS] ?? '')).toBe(full)
  })

  test('the_totals_shown_lie_in_a_lane_per_units', () => {
    const shown = [
      { name: 'S.exchange', n: 3 },
      { name: 'S.amount', n: 1 },
      { name: 'S.inflow.portal_wall', n: 2 },
    ]
    const lanes = totalLanes(TOTALS, shown, [0, 60, 120], 2)
    expect(lanes.map((l) => [l.key, l.label, l.units, l.lines.map((x) => x.n)])).toEqual([
      // in the order of the store
      ['mM*um^3', 'Amounts', 'mM*um^3', [1]],
      ['mM*um^3/s', 'Rates', 'mM*um^3/s', [3, 2]],
    ])
    const exchange = lanes[1]?.lines[0]
    expect(exchange?.name).toBe('S exchange')
    expect(exchange?.data).toEqual({ 'data-total': 'S.exchange' })
    // the written times only, NaN kept (no point drawn there)
    expect(exchange?.points.map((p) => [p.t, p.time, p.value])).toEqual([
      [0, 0, NaN],
      [1, 60, -2],
    ])
    // a total shown which the run does not have is left out
    expect(totalLanes(TOTALS, [{ name: 'X.amount', n: 1 }], [0], 1)).toEqual([])
  })
})
