// The information of a run (`run`) in words, as the About panel lists it.
import { describe, expect, test } from 'vitest'
import { fixtureRun } from '../scripts/fixture-result'
import { formatDuration, phaseRows, runFacts } from '../src/ui/run-info'

describe('the information of a run', () => {
  test('durations_are_in_seconds_minutes_and_hours', () => {
    expect(formatDuration(0.25)).toBe('0.250 s')
    expect(formatDuration(12.75)).toBe('12.8 s')
    expect(formatDuration(59.96)).toBe('60.0 s')
    expect(formatDuration(61)).toBe('1 min 01 s')
    expect(formatDuration(3725)).toBe('1 h 02 min')
    expect(formatDuration(NaN)).toBe('')
  })

  test('the_facts_of_a_finished_run', () => {
    const facts = runFacts(fixtureRun(3, true), 'lobule.scene.json')
    expect(facts.map((f) => [f.label, f.value])).toEqual([
      ['Study', 'fixture.study.json'],
      ['Scene', 'lobule.scene.json (lobules, 3D)'],
      ['voxstrata', '0.1.0 (0123456789ab)'],
      ['sbmlsim-core', '0.64.0'],
      ['Processes', '2'],
      ['Threads', '4 (command line)'],
      ['Partition', 'parmetis'],
      ['Linear solves', 'relative tolerance 1e-8'],
      ['PETSc options', '-ksp_atol 1e-50'],
      ['Started', '2026-12-03 08:00:00 UTC'],
      ['Finished', '2026-12-03 08:00:48 UTC'],
      ['Wall time', '48.0 s'],
    ])
  })

  test('the_facts_of_a_run_going_on', () => {
    const run = { ...fixtureRun(2, false), petsc_options: [] }
    run.threads = { count: 1, source: 'default' }
    run.voxstrata = { version: '0.2.0', commit: 'unknown' }
    const facts = Object.fromEntries(runFacts(run, 'scene.json').map((f) => [f.label, f.value]))
    expect(facts.Finished).toBe('not yet')
    expect(facts['Wall time']).toBeUndefined()
    expect(facts['PETSc options']).toBe('none')
    expect(facts.Threads).toBe('1 (default)')
    expect(facts.voxstrata).toBe('0.2.0')
    expect(facts.Scene).toBe('scene.json (lobules, 2D)')
  })

  test('the_phases_in_their_order_with_their_share', () => {
    const rows = phaseRows({ output: 0.25, cells: 30.5, setup: 1.5, transport: 12.75, extra: 3 })
    expect(rows.map((r) => [r.name, r.seconds])).toEqual([
      ['setup', 1.5],
      ['transport', 12.75],
      ['cells', 30.5],
      ['output', 0.25],
      ['extra', 3],
    ])
    expect(rows.find((r) => r.name === 'cells')?.share).toBe(1)
    expect(rows.find((r) => r.name === 'setup')?.share).toBeCloseTo(1.5 / 30.5, 12)
    expect(phaseRows({})).toEqual([])
  })
})
