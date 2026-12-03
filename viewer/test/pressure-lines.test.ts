// The pressure lines of a result (src/ui/pressure-lines.ts): the levels of its pressure and their
// spacing, nothing without a perfusion. Their state in the URL: flow-view.test.ts.
import { describe, expect, it } from 'vitest'
import { pressureLinesOf } from '../src/ui/pressure-lines'

describe('the pressure lines of a result', () => {
  it('the levels of its pressure and their spacing in Pa', () => {
    const pressure = Float64Array.of(800, 1200, 2450, 1700)
    const lines = pressureLinesOf({ pressure, velocity: new Float64Array(0) })
    expect(lines?.step).toBe(200)
    expect(lines?.field.levels).toEqual([1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400])
    expect(lines?.field.pressure).toBe(pressure)
  })

  it('none without a perfusion, or of a pressure the same everywhere', () => {
    expect(pressureLinesOf(undefined)).toBeUndefined()
    const flat = { pressure: Float64Array.of(5, 5), velocity: new Float64Array(0) }
    expect(pressureLinesOf(flat)).toBeUndefined()
  })
})
