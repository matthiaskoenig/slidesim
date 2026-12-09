// The voxel viewer's atlas (voxel/gpu/atlas.ts): how many bricks a budget holds and in which
// layout, and which brick gives its slot when the atlas is full (the GPU side: e2e/voxel-atlas.spec.ts).
import { describe, expect, test } from 'vitest'
import { SlotAllocator, slotLayout } from '../voxel/gpu/slots'

describe('atlas slots', () => {
  test('slots_of_a_budget', () => {
    // a brick is 64^3 float32 = 1 MiB
    expect(slotLayout(1024 * 1024 ** 2)).toEqual({ slots: 1024, axes: [8, 8, 16] })
    expect(slotLayout(256 * 1024 ** 2)).toEqual({ slots: 256, axes: [4, 4, 16] })
    // never more than the 3D texture's 2048 texels (32 bricks) along an axis, never less than one
    expect(slotLayout(64 * 1024 ** 3).axes.every((a) => a <= 32)).toBe(true)
    expect(slotLayout(10).slots).toBe(1)
  })

  test('a_full_atlas_evicts_the_least_recently_drawn', () => {
    const a = new SlotAllocator(3)
    expect(a.acquire('a', 1).evicted).toBeUndefined()
    expect(a.acquire('b', 2).evicted).toBeUndefined()
    expect(a.acquire('c', 3).evicted).toBeUndefined()
    a.touch('a', 4) // a drawn again: b is now the least recently drawn
    const d = a.acquire('d', 5)
    expect(d.evicted).toBe('b')
    expect(a.slotOf('d')).toBe(a.slotOf('d'))
    expect(a.has('b')).toBe(false)
    expect(new Set(['a', 'c', 'd'].map((id) => a.slotOf(id))).size).toBe(3)
  })

  test('bricks_drawn_in_this_frame_are_not_evicted', () => {
    const a = new SlotAllocator(2)
    a.acquire('a', 7)
    a.acquire('b', 7)
    // every slot drawn in frame 7: a brick for frame 7 finds no slot
    expect(a.acquire('c', 7).slot).toBe(-1)
    expect(a.has('a') && a.has('b')).toBe(true)
  })
})
