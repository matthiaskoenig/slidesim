// How a panel goes through a frame (voxel/render/plan.ts): a volume that shows bricks holds what
// arrives while more arrive, drawing it every REFINE_MS and at once when the last has; its held
// refinement is its own, so the slice beside it draws for what arrives and not every frame.
import { describe, expect, test } from 'vitest'
import { planPanel, REFINE_MS, type PanelPlan } from '../voxel/render/plan'

const panel = (): PanelPlan => ({ drawnAt: 0, drewBricks: true, refine: false })

describe('a panel in a frame', () => {
  test('a_held_volume_draws_once_due_and_the_slice_beside_it_only_for_what_arrives', () => {
    const volume = panel()
    const slice = panel()
    const frame = (now: number, dirty: boolean, arriving = true) => [
      planPanel(volume, { unchanged: true, volume: true, dirty, arriving, now }),
      planPanel(slice, { unchanged: true, volume: false, dirty, arriving, now }),
    ]
    // a brick arrives 50 ms after both drew: the slice draws it, the volume holds it
    expect(frame(50, true)).toEqual(['hold', 'draw'])
    // the next frames, nothing arrived: the slice is left, the volume holds on
    expect(frame(66, false)).toEqual(['hold', 'skip'])
    expect(frame(83, false)).toEqual(['hold', 'skip'])
    // due: the volume draws what it held, the slice is still left
    expect(frame(REFINE_MS + 1, false)).toEqual(['draw', 'skip'])
    expect(frame(REFINE_MS + 17, false)).toEqual(['skip', 'skip'])
  })

  test('the_last_brick_is_drawn_at_once', () => {
    const volume = panel()
    expect(
      planPanel(volume, { unchanged: true, volume: true, dirty: true, arriving: true, now: 20 }),
    ).toBe('hold')
    // nothing more arriving: what it held drawn now, not REFINE_MS after it drew
    expect(
      planPanel(volume, { unchanged: true, volume: true, dirty: false, arriving: false, now: 36 }),
    ).toBe('draw')
  })

  test('a_view_s_first_bricks_and_a_changed_view_are_drawn_at_once', () => {
    const volume = { ...panel(), drewBricks: false }
    expect(
      planPanel(volume, { unchanged: true, volume: true, dirty: true, arriving: true, now: 10 }),
    ).toBe('draw')
    const shown = panel()
    expect(
      planPanel(shown, { unchanged: false, volume: true, dirty: false, arriving: true, now: 10 }),
    ).toBe('draw')
  })

  test('a_volume_s_refinement_waits_for_the_gpu_to_finish_the_frames_before', () => {
    // the GPU still on the frames before: what arrived is held (a refinement queued behind a
    // costly one would hold back the frames of a view that starts to move), drawn once it is done
    const volume = panel()
    const at = (now: number, busy: boolean, dirty = true) =>
      planPanel(volume, { unchanged: true, volume: true, dirty, arriving: false, now, busy })
    expect(at(200, true)).toBe('hold')
    expect(at(217, true, false)).toBe('hold')
    expect(at(233, false, false)).toBe('draw')
    // a changed view, a view's first bricks and a slice draw whatever the GPU is on
    const moved = panel()
    expect(
      planPanel(moved, {
        unchanged: false,
        volume: true,
        dirty: false,
        arriving: false,
        now: 200,
        busy: true,
      }),
    ).toBe('draw')
    const first = { ...panel(), drewBricks: false }
    expect(
      planPanel(first, {
        unchanged: true,
        volume: true,
        dirty: true,
        arriving: false,
        now: 200,
        busy: true,
      }),
    ).toBe('draw')
    const slice = panel()
    expect(
      planPanel(slice, {
        unchanged: true,
        volume: false,
        dirty: true,
        arriving: false,
        now: 200,
        busy: true,
      }),
    ).toBe('draw')
  })
})
