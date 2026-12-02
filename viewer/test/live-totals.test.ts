import { describe, expect, test } from 'vitest'
import { PENDING_TOTALS, totals } from '../src/live/run'

const NBSP = ' '
const GROUP = ' '

describe('live totals', () => {
  test('totals_of_the_summary_in_the_order_of_the_fields', () => {
    const summary = {
      phases: { cells: 1, transport: 2 },
      fields: {
        S: { total_mass: [0, 852_049.7], l2_norm: [0, 1] },
        P: { total_mass: [0, 0.041_234], l2_norm: [0, 1] },
      },
      cells: { count: 3484, exchanged: { S: [0, -1234.5], P: [0, 1.23e-5] } },
      perfusion: { tag_flows: { portal_wall: 5924.43, central_wall: -5924.43 } },
    }
    expect(totals(['S', 'P'], summary, 2)).toEqual([
      { term: 'Amount of S', value: `852${GROUP}000${NBSP}mM·µm²` },
      { term: 'Amount of P', value: `0.0412${NBSP}mM·µm²` },
      { term: 'S from the cells', value: `−1${GROUP}230${NBSP}mM·µm²` },
      { term: 'P from the cells', value: `1.23e−5${NBSP}mM·µm²` },
      { term: 'Cells', value: `3${GROUP}484` },
      { term: 'Portal inflow', value: `5${GROUP}920${NBSP}µm²/s` },
    ])
  })

  test('totals_without_cells_or_perfusion', () => {
    const summary = { phases: {}, fields: { S: { total_mass: [2], l2_norm: [1] } } }
    expect(totals(['S'], summary, 2)).toEqual([{ term: 'Amount of S', value: `2.00${NBSP}mM·µm²` }])
  })

  test('totals_of_the_slab_in_units_of_volume', () => {
    // the amounts over the slab's volume, the inflow through the walls of its portal tracts
    const summary = {
      phases: {},
      fields: { S: { total_mass: [0, 1.5e7], l2_norm: [0, 1] } },
      cells: { count: 32_035, exchanged: { S: [0, -2.5e5] } },
      perfusion: { tag_flows: { portal_wall: 4.2e5 } },
    }
    expect(totals(['S'], summary, 3)).toEqual([
      { term: 'Amount of S', value: `15${GROUP}000${GROUP}000${NBSP}mM·µm³` },
      { term: 'S from the cells', value: `−250${GROUP}000${NBSP}mM·µm³` },
      { term: 'Cells', value: `32${GROUP}035` },
      { term: 'Portal inflow', value: `420${GROUP}000${NBSP}µm³/s` },
    ])
  })

  test('pending_totals_are_the_terms_of_a_run_of_the_demo', () => {
    // the panel's place for the totals before the first frame: the same lines a frame fills
    const summary = {
      phases: {},
      fields: { S: { total_mass: [1], l2_norm: [1] }, P: { total_mass: [1], l2_norm: [1] } },
      cells: { count: 1, exchanged: { S: [1], P: [1] } },
      perfusion: { tag_flows: { portal_wall: 1 } },
    }
    expect(PENDING_TOTALS).toEqual(
      totals(['S', 'P'], summary, 2).map(({ term }) => ({ term, value: '-' })),
    )
  })
})
