// The pressure lines in the shell (src/ui/pressure-lines.ts): `plines=1` in the URL, the levels
// of a result's pressure and their spacing, nothing without a perfusion; the state as the host
// gives it and as the user chooses it.
import { describe, expect, it } from 'vitest'
import { nextTick, ref } from 'vue'
import {
  formatPressureLines,
  parsePressureLines,
  pressureLinesOf,
  usePressureLines,
} from '../src/ui/pressure-lines'

describe('the pressure lines in the URL', () => {
  it('plines=1 is on; absent, empty or 0 off; another value off, said', () => {
    expect(parsePressureLines('1')).toEqual({ value: true, note: '' })
    for (const text of [undefined, '', '0']) {
      expect(parsePressureLines(text)).toEqual({ value: false, note: '' })
    }
    expect(parsePressureLines('yes')).toEqual({
      value: false,
      note: 'The pressure lines yes are neither 1 nor 0: they are off.',
    })
    expect(formatPressureLines(true)).toBe('1')
    expect(formatPressureLines(false)).toBe('')
  })
})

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

  it('on as the host gives it, not reported back; as the user chooses it, reported', async () => {
    const given = ref<string | undefined>('maybe')
    const reported: string[] = []
    const state = usePressureLines(
      () => given.value,
      (text) => reported.push(text),
      undefined,
    )
    // a value which is none: off, said, and the address as shown
    expect(state.on.value).toBe(false)
    expect(state.note.value).toMatch(/neither 1 nor 0/)
    expect(reported).toEqual([''])
    given.value = '1'
    await nextTick()
    expect(state.on.value).toBe(true)
    expect(state.note.value).toBe('')
    expect(reported).toEqual([''])
    state.choose(false)
    expect(state.on.value).toBe(false)
    expect(reported).toEqual(['', ''])
    state.choose(true)
    expect(reported).toEqual(['', '', '1'])
    expect(state.lines).toBeUndefined()
  })
})
