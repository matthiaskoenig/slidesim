import { describe, expect, test } from 'vitest'
import { NARROW_PANELS, panelGrid } from '../src/ui/layout'

describe('the layout of the panels', () => {
  test('one_panel_fills_the_view', () => {
    expect(panelGrid(1, 1000)).toEqual({ cols: 1, rows: 1 })
    expect(panelGrid(1, 300)).toEqual({ cols: 1, rows: 1 })
  })

  test('two_panels_side_by_side_stacked_when_narrow', () => {
    expect(panelGrid(2, 1000)).toEqual({ cols: 2, rows: 1 })
    expect(panelGrid(2, NARROW_PANELS)).toEqual({ cols: 2, rows: 1 })
    expect(panelGrid(2, NARROW_PANELS - 1)).toEqual({ cols: 1, rows: 2 })
    expect(panelGrid(2, 390)).toEqual({ cols: 1, rows: 2 })
  })

  test('three_and_four_panels_form_a_two_by_two_grid', () => {
    for (const width of [1000, 390]) {
      expect(panelGrid(3, width)).toEqual({ cols: 2, rows: 2 })
      expect(panelGrid(4, width)).toEqual({ cols: 2, rows: 2 })
    }
  })

  test('more_panels_take_ceil_sqrt_columns', () => {
    expect(panelGrid(5, 1000)).toEqual({ cols: 3, rows: 2 })
    expect(panelGrid(6, 1000)).toEqual({ cols: 3, rows: 2 })
    expect(panelGrid(7, 1000)).toEqual({ cols: 3, rows: 3 })
    expect(panelGrid(9, 1000)).toEqual({ cols: 3, rows: 3 })
    expect(panelGrid(9, 390)).toEqual({ cols: 3, rows: 3 })
    expect(panelGrid(10, 1000)).toEqual({ cols: 4, rows: 3 })
  })

  test('no_panel_is_one_cell', () => {
    // before the first variable is known
    expect(panelGrid(0, 1000)).toEqual({ cols: 1, rows: 1 })
  })
})
