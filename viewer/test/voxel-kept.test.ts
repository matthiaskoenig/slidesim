// The voxel engine's cache of the last few values (voxel/render/kept.ts).
import { describe, expect, test } from 'vitest'
import { Kept } from '../voxel/render/kept'

describe('kept values', () => {
  test('the_least_recently_used_are_dropped_past_the_limit', () => {
    const kept = new Kept<number>(2)
    kept.set('a', 1, 1)
    kept.set('b', 2, 2)
    expect(kept.get('a', 3)).toBe(1)
    expect(kept.set('c', 3, 4)).toEqual(['b'])
    expect([kept.has('a'), kept.has('b'), kept.has('c')]).toEqual([true, false, true])
  })

  test('the_values_a_frame_uses_outlive_the_limit_in_that_frame', () => {
    // five panels playing nine times ahead want 45 values of 40 kept: none of them is dropped in
    // the frame that wants them (else each would be read again and again)
    const kept = new Kept<number>(40)
    for (let k = 0; k < 45; k++) kept.set(`v${String(k)}`, k, 7)
    expect(kept.size).toBe(45)
    for (let k = 0; k < 45; k++) expect(kept.get(`v${String(k)}`, 7)).toBe(k)
    // the next frame wants another: the older ones make room
    expect(kept.set('w', 0, 8)).toHaveLength(6)
    expect(kept.size).toBe(40)
  })
})
