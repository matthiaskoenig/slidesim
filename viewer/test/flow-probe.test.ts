import { describe, expect, test } from 'vitest'
import { flowAt } from '../src/ui/flow'
import { displayUnits, formatQuantity } from '../src/ui/format'

const flow2d = {
  pressure: Float64Array.of(100, 200, 400, 800),
  // cell 0 (3, 4), cell 1 (-1, 0)
  velocity: Float64Array.of(3, 4, -1, 0),
}

describe('the perfusion at a point', () => {
  test('the_pressure_interpolated_the_velocity_of_the_cell', () => {
    const at = flowAt(flow2d, 2, { cell: 0, corners: [0, 1, 2], weights: [0.5, 0.25, 0.25] })
    expect(at).toEqual({
      pressure: 0.5 * 100 + 0.25 * 200 + 0.25 * 400,
      velocity: [3, 4],
      speed: 5,
    })
    const other = flowAt(flow2d, 2, { cell: 1, corners: [1, 2, 3], weights: [0, 0, 1] })
    expect(other).toEqual({ pressure: 800, velocity: [-1, 0], speed: 1 })
  })

  test('three_components_in_3d', () => {
    const flow = { pressure: Float64Array.of(1, 1, 1, 1), velocity: Float64Array.of(2, -3, 6) }
    const at = flowAt(flow, 3, {
      cell: 0,
      corners: [0, 1, 2, 3],
      weights: [0.25, 0.25, 0.25, 0.25],
    })
    expect(at).toEqual({ pressure: 1, velocity: [2, -3, 6], speed: 7 })
  })

  test('stagnant_tissue_has_speed_0', () => {
    const flow = { pressure: Float64Array.of(5, 5, 5), velocity: Float64Array.of(0, -0) }
    const at = flowAt(flow, 2, { cell: 0, corners: [0, 1, 2], weights: [1, 0, 0] })
    expect(at?.speed).toBe(0)
  })

  test('a_cell_the_flow_does_not_have_is_none', () => {
    expect(flowAt(flow2d, 2, { cell: 2, corners: [0, 1, 2], weights: [1, 0, 0] })).toBeUndefined()
  })

  test('the_units_as_people_read_them', () => {
    expect(displayUnits('um/s')).toBe('µm/s')
    expect(displayUnits('um')).toBe('µm')
    expect(displayUnits('umol')).toBe('umol')
    expect(displayUnits('Pa')).toBe('Pa')
    expect(displayUnits('mM um^3')).toBe('mM µm³')
    expect(displayUnits('um^3/(s Pa)')).toBe('µm³/(s Pa)')
    expect(displayUnits('1/(um s)')).toBe('1/(µm s)')
    expect(formatQuantity(3.4167, 'um/s')).toBe('3.42 µm/s')
  })
})
