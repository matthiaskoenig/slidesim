// The totals of a run over time as the viewer plots them: grouped by what they are, named in
// words, the ones shown each with a number of its own (its colour), in lanes by their units.
import { describe, expect, test } from 'vitest'
import type { Total, Totals } from '../src/source/types'
import { MAX_PINS } from '../src/ui/pins'
import {
  amountSuffix,
  defaultTotals,
  formatTotal,
  MAX_TOTALS,
  totalGroups,
  totalHint,
  totalLabel,
  totalAt,
  totalLanes,
  totalLetter,
  totalStyle,
  toggleTotal,
  totalsReached,
  totalsUpTo,
} from '../src/ui/totals'
import { contrast, deltaE, pairsOf, paletteTokens } from './palette'

const total = (name: string, units: string, values: number[]): Total => ({
  name,
  units,
  description: `the ${name}`,
  values: Float64Array.from(values),
})

/**
 * `totals` as a run of `length` output times which has written the first `n` has them: NaN after
 * those.
 */
const cut = (totals: Total[], n: number, length: number): Total[] =>
  totals.map((t) => ({
    ...t,
    values: Float64Array.from({ length }, (_, k) => (k < n ? (t.values[k] ?? NaN) : NaN)),
  }))

/** The totals `series` over the times `time`, s. */
const over = (time: number[], series: Total[]): Totals => ({
  time: Float64Array.from(time),
  series,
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
    expect(totalLabel('S.inflow.untagged')).toBe('S in through the untagged boundary')
    expect(totalLabel('S.exchange')).toBe('S exchange with the cells')
    expect(totalLabel('S.from_cells')).toBe('S from the cells since the start')
    expect(totalLabel('S.storage_rate')).toBe('S rate of change')
    expect(totalLabel('S.positivity')).toBe('S positivity correction')
    expect(totalLabel('S.advection_defect')).toBe('S advection defect')
    expect(totalLabel('S.residual')).toBe('S balance residual')
    expect(totalLabel('odd')).toBe('odd')
  })

  test('a_hint_names_the_total_and_says_its_description_if_any', () => {
    expect(totalHint('S.exchange', 'the exchange of S')).toBe(
      'S exchange with the cells: the exchange of S',
    )
    // no trailing colon without a description
    expect(totalHint('S.exchange', '')).toBe('S exchange with the cells')
    expect(totalHint('S.amount', '  ')).toBe('S')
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
    const lanes = totalLanes(over([0, 60, 120, 180], cut(TOTALS, 2, 4)), shown)
    expect(lanes.map((l) => [l.key, l.label, l.units, l.lines.map((x) => x.n)])).toEqual([
      // in the order of the store, in mol with the prefix of the lane's largest value (12 amol,
      // 4 amol/s)
      ['mM*um^3', 'Amounts', 'amol', [1]],
      ['mM*um^3/s', 'Rates', 'amol/s', [3, 2]],
    ])
    const exchange = lanes[1]?.lines[0]
    expect(exchange?.name).toBe('S exchange with the cells')
    expect([exchange?.mark, exchange?.style]).toEqual(['C', totalStyle(3)])
    expect(exchange?.data).toEqual({ 'data-total': 'S.exchange' })
    // the written times only, NaN kept (no point drawn there)
    expect(exchange?.points.map((p) => [p.t, p.time, p.value])).toEqual([
      [0, 0, NaN],
      [1, 60, -2],
    ])
    // a total shown which the run does not have is left out
    expect(totalLanes(over([0, 60, 120], TOTALS), [{ name: 'X.amount', n: 1 }])).toEqual([])
  })

  test('fem_totals_run_over_the_output_times', () => {
    // a run of 4 output times which has written 2: its totals NaN after them
    const totals = over([0, 60, 120, 180], cut(TOTALS, 2, 4))
    expect(totalsReached(totals)).toBe(2)
    const [lane] = totalLanes(totals, [{ name: 'S.amount', n: 1 }])
    expect(lane?.lines[0]?.points.map((p) => [p.t, p.time, p.value])).toEqual([
      [0, 0, 10],
      [1, 60, 11],
    ])
    // the value at a time shown: at the output time itself; none past the times reached
    expect(totalAt(totals, 60)).toBe(1)
    expect(totalAt(totals, 0)).toBe(0)
    expect(totalAt(totals, 120)).toBeUndefined()
    // a rate's first value is NaN (no step before it): the times reached are those of any total
    expect(totalsReached(over([0, 60], [total('S.exchange', 'mM*um^3/s', [NaN, NaN])]))).toBe(0)
    expect(totalsReached(over([], []))).toBe(0)
  })

  test('fem_totals_are_never_ahead_of_the_times_written', () => {
    // the run writes its totals before it says the time is written: at 2 times written, the
    // totals may reach a third
    const totals = totalsUpTo(over([0, 60, 120, 180], cut(TOTALS, 3, 4)), 2)
    expect(totalsReached(totals)).toBe(2)
    expect(Array.from(totals.time)).toEqual([0, 60])
    expect(totalAt(totals, 120)).toBeUndefined()
    expect(totals.series.map((s) => s.values.length)).toEqual(TOTALS.map(() => 2))
  })

  test('voxel_totals_run_over_their_own_times', () => {
    // the voxel engine's curve times, finer than the output times 0, 60 and 120 s
    const totals = over(
      [0, 30, 60, 90, 120],
      [total('ged_bile.outflow.B_root', 'mM um^3', [0, 5e12, 1e13, 1.5e13, 2.03e13])],
    )
    expect(totalsReached(totals)).toBe(5)
    const [lane] = totalLanes(totals, [{ name: 'ged_bile.outflow.B_root', n: 1 }])
    expect(lane?.units).toBe('µmol')
    expect(lane?.lines[0]?.points.map((p) => [p.t, p.time])).toEqual([
      [0, 0],
      [1, 30],
      [2, 60],
      [3, 90],
      [4, 120],
    ])
    // the output time 60 s is the curve's third time; a time between two takes the one before
    expect(totalAt(totals, 60)).toBe(2)
    expect(totalAt(totals, 60 * (1 + 1e-12))).toBe(2)
    expect(totalAt(totals, 75)).toBe(2)
    expect(totalAt(totals, 120)).toBe(4)
    expect(totalAt(totals, 121)).toBeUndefined()
    expect(totalAt(totals, -1)).toBeUndefined()
  })

  test('voxel_totals_are_grouped_and_named_in_words', () => {
    const names = [
      'ged.amount.blood',
      'ged.amount.lumen',
      'ged.amount.cells',
      'ged.inflow.P_root',
      'ged.outflow.V_root',
      'ged_bile.outflow.B_root',
      'ged.continuity',
      'ged.residual',
      'ged.exchanged.cells',
      'cells.ged.amount',
    ]
    const voxel = names.map((name) => total(name, 'mM um^3', [0]))
    expect(totalGroups(voxel).map((g) => [g.label, g.totals.map((t) => t.name)])).toEqual([
      ['Amounts', ['ged.amount.blood', 'ged.amount.lumen', 'ged.amount.cells', 'cells.ged.amount']],
      ['Flows', ['ged.inflow.P_root', 'ged.outflow.V_root', 'ged_bile.outflow.B_root']],
      ['Uptake', ['ged.exchanged.cells']],
      ['Balance', ['ged.continuity', 'ged.residual']],
    ])
    expect(names.map(totalLabel)).toEqual([
      'ged in the blood',
      'ged in the lumen',
      // the field's amount the cells hold, apart from the cell model's species of the same name
      'ged held by the cells',
      'ged in through P root',
      'ged out through V root',
      'ged_bile out through B root',
      'ged continuity compensation',
      'ged balance residual',
      'ged from the cells since the start',
      'ged in the cells',
    ])
    // the amounts of the fields at first: of each phase and the lumen, not the cells' species
    expect(defaultTotals(voxel).map((s) => s.name)).toEqual([
      'ged.amount.blood',
      'ged.amount.lumen',
      'ged.amount.cells',
    ])
  })

  test('the_totals_of_the_regions_are_a_group_of_their_own', () => {
    const regions = [
      total('region.periportal.ged.amount.blood', 'mM um^3', [0]),
      total('region.all.ged.mean.blood', 'mM', [0]),
      total('region.all.mri', '1', [0]),
    ]
    const voxel = [total('ged.amount.blood', 'mM um^3', [0]), ...regions]
    expect(totalGroups(voxel).map((g) => [g.label, g.totals.length])).toEqual([
      ['Amounts', 1],
      ['Regions', 3],
    ])
    expect(regions.map((t) => totalLabel(t.name))).toEqual([
      'ged in the blood (periportal)',
      'ged mean in the blood (all)',
      'mri (all)',
    ])
    // a region's amount is not among the totals shown at first
    expect(defaultTotals(voxel).map((s) => s.name)).toEqual(['ged.amount.blood'])
  })

  test('totals_of_other_units_lie_in_lanes_named_by_what_they_are', () => {
    const totals = over(
      [0, 60],
      [
        total('region.all.ged.mean.blood', 'mM', [0, 0.1]),
        total('ged.residual', '1', [0, 1e-9]),
        total('S.residual', 'mM*um^3/s', [NaN, 1e-12]),
      ],
    )
    const shown = totals.series.map((t, k) => ({ name: t.name, n: k + 1 }))
    expect(totalLanes(totals, shown).map((l) => [l.label, l.units])).toEqual([
      ['Concentrations', 'mM'],
      // a ratio has no units to show
      ['Dimensionless', ''],
      ['Rates', 'amol/s'],
    ])
    // the legend's value of a ratio, without its unit 1
    expect(formatTotal(0.25, '1')).toBe('0.250')
    expect(formatTotal(0.1, 'mM')).toBe('0.100\u00a0mM')
  })

  test('amounts_are_in_mol_with_a_prefix_per_lane', () => {
    expect(amountSuffix('mM*um^3')).toBe('')
    expect(amountSuffix('mM*um^2')).toBe('/µm')
    expect(amountSuffix('mM*um^3/s')).toBe('/s')
    expect(amountSuffix('mM*um^2/s')).toBe('/(µm·s)')
    expect(amountSuffix('Pa')).toBeUndefined()
    // the voxel engine's units, a space between the factors
    expect(amountSuffix('mM um^3')).toBe('')
    expect(amountSuffix('mM um^3/s')).toBe('/s')
    // 1 mM·µm³ is 1 amol: 2.5e6 amol is 2.50 pmol, its lane in pmol, the other line too
    const big = [
      total('S.amount', 'mM*um^2', [2.5e6, 2.6e6]),
      total('P.amount', 'mM*um^2', [1.2e4, 3.4e4]),
    ]
    const shown = [
      { name: 'S.amount', n: 1 },
      { name: 'P.amount', n: 2 },
    ]
    const [lane] = totalLanes(over([0, 60], big), shown)
    expect(lane?.units).toBe('pmol/µm')
    expect(lane?.lines.map((l) => l.points.map((p) => p.value))).toEqual([
      [2.5, 2.6],
      [0.012, 0.034],
    ])
    // a value in words: its own prefix, as the live page's totals
    expect(formatTotal(2.5e6, 'mM*um^2')).toBe('2.50\u00a0pmol/µm')
    expect(formatTotal(-7, 'mM*um^3/s')).toBe('\u22127.00\u00a0amol/s')
    expect(formatTotal(4, 'Pa')).toBe('4.00\u00a0Pa')
    // a zero has no prefix of its own: it takes its lane's, not the bare mol
    expect(formatTotal(0, 'mM*um^2', lane?.units)).toBe('0.00\u00a0pmol/µm')
    expect(formatTotal(0, 'mM*um^3')).toBe('0.00\u00a0mol')
  })

  test('a_total_shown_has_a_letter_and_a_colour_of_its_own', () => {
    expect([1, 2, 8].map(totalLetter)).toEqual(['A', 'B', 'H'])
    expect(totalStyle(3)).toEqual({ '--pin': 'var(--_total-3)', '--pin-ink': 'var(--_total-ink)' })
  })
})

describe('the palette of the totals', () => {
  const totals = paletteTokens('total', MAX_TOTALS)
  const pins = paletteTokens('pin', MAX_PINS)

  test('each_line_reads_at_3_to_1_and_its_letter_at_4_5_to_1', () => {
    for (const [light, dark] of totals) {
      expect(contrast(light, 'rgb(255 255 255)'), light).toBeGreaterThanOrEqual(3)
      expect(contrast(dark, 'rgb(20 23 28)'), dark).toBeGreaterThanOrEqual(3)
      expect(contrast('rgb(255 255 255)', light), `ink on ${light}`).toBeGreaterThanOrEqual(4.5)
      expect(contrast('rgb(11 11 11)', dark), `ink on ${dark}`).toBeGreaterThanOrEqual(4.5)
    }
  })

  test('told_apart_with_protanopia_and_deuteranopia', () => {
    for (const k of [0, 1]) {
      for (const [a, b] of pairsOf(totals.map((pair) => pair[k] ?? ''))) {
        expect(deltaE(a, b), `${a} ${b}`).toBeGreaterThanOrEqual(15)
        for (const kind of ['protan', 'deutan']) {
          expect(deltaE(a, b, kind), `${a} ${b} ${kind}`).toBeGreaterThanOrEqual(8)
        }
      }
    }
  })

  test('apart_from_every_colour_of_the_pinned_points', () => {
    for (const k of [0, 1]) {
      for (const total of totals.map((pair) => pair[k] ?? '')) {
        for (const pin of pins.map((pair) => pair[k] ?? '')) {
          expect(deltaE(total, pin), `${total} ${pin}`).toBeGreaterThanOrEqual(7)
        }
      }
    }
  })
})
