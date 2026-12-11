// The shell's playback (src/ui/shell-playback.ts), one for both kinds of store: a step on the
// clock's beat once every panel can show the next time, the driver's plan after each, the loop and
// the end, the holds and the beat started again after them, the note of a store too slow.
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { effectScope, nextTick, ref } from 'vue'
import { usePlayback, type PageShown } from '../src/ui/shell-playback'
import type { PlaybackDriver } from '../src/ui/types'

function setup(
  written = 5,
  { loop = true, speed = 2, run = false }: { loop?: boolean; speed?: number; run?: boolean } = {},
) {
  const t = ref(0)
  const playing = ref(false)
  const state: { ready: boolean; hidden: boolean; shown: () => void } = {
    ready: true,
    hidden: false,
    shown: () => undefined,
  }
  let tick: ((now: number) => void) | undefined
  const driver = {
    start: vi.fn(),
    plan: vi.fn(),
    show: vi.fn(),
    note: vi.fn(() => ''),
  } satisfies PlaybackDriver
  const page: PageShown = {
    hidden: () => state.hidden,
    onShown: (fn) => {
      state.shown = fn
      return () => undefined
    },
  }
  const scope = effectScope()
  const playback = scope.run(() =>
    usePlayback({
      t,
      written: ref(written),
      playing,
      loop: ref(loop),
      speed: ref(speed),
      ready: () => state.ready,
      driver,
      frames: (fn) => {
        tick = fn
        return () => (tick = undefined)
      },
      page,
      what: run ? 'run' : 'store',
    }),
  )
  if (!playback) throw new Error('no playback')
  /** `ms` later, a frame. */
  const frame = (ms: number) => {
    vi.advanceTimersByTime(ms)
    tick?.(performance.now())
  }
  return { t, playing, state, driver, playback, frame, scope, ticking: () => tick !== undefined }
}

describe('the shell s playback', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['performance'] })
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  test('playback_steps_on_its_beat_once_every_panel_can_show_the_next_time', async () => {
    const { t, playing, state, driver, playback, frame } = setup()
    playing.value = true
    await nextTick()
    // the driver plans a second's worth of times ahead at 2/s
    expect(driver.start).toHaveBeenCalledWith(true)
    expect(driver.plan).toHaveBeenLastCalledWith([1, 2], 2)
    frame(300)
    expect(t.value).toBe(0)
    // due, but the next time not there: it waits
    state.ready = false
    frame(200)
    expect(t.value).toBe(0)
    state.ready = true
    frame(16)
    expect(t.value).toBe(1)
    expect(driver.show).toHaveBeenLastCalledWith(1)
    expect(driver.plan).toHaveBeenLastCalledWith([2, 3], 2)
    expect(playback.steps().map((s) => s.time)).toEqual([1])
  })

  test('playback_loops_or_stops_at_the_last_time', async () => {
    const looping = setup(3)
    looping.t.value = 1
    await nextTick()
    looping.playing.value = true
    await nextTick()
    looping.frame(500)
    expect(looping.t.value).toBe(2)
    looping.frame(500)
    expect(looping.t.value).toBe(0)
    looping.scope.stop()

    const once = setup(3, { loop: false })
    once.t.value = 1
    await nextTick()
    once.playing.value = true
    await nextTick()
    once.frame(500)
    expect(once.t.value).toBe(2)
    once.frame(500)
    expect(once.playing.value).toBe(false)
    await nextTick()
    expect(once.ticking()).toBe(false)
  })

  test('play_at_the_last_time_shows_the_first_at_once_and_the_beat_starts_there', async () => {
    for (const loop of [true, false]) {
      const { t, playing, driver, playback, frame, scope } = setup(3, { loop })
      t.value = 2
      await nextTick()
      playing.value = true
      await nextTick()
      expect(t.value).toBe(0)
      expect(driver.plan).toHaveBeenLastCalledWith([1, 2], 2)
      // no step taken: the first time shown as the beat starts, its next an interval later
      expect(playback.steps()).toEqual([])
      expect(driver.show).not.toHaveBeenCalled()
      frame(400)
      expect(t.value).toBe(0)
      frame(100)
      expect(t.value).toBe(1)
      scope.stop()
    }
  })

  test('a_hold_left_on_ends_with_playback_and_clears_the_note', async () => {
    const { t, playing, state, playback, frame } = setup(10)
    playing.value = true
    await nextTick()
    state.ready = false
    frame(600)
    expect(playback.note.value).toBe('The store cannot keep 2/s: waiting for the next time.')
    // held: no word of a store waiting while the user has the time
    playback.hold(true)
    expect(playback.note.value).toBe('')
    frame(600)
    expect(playback.note.value).toBe('')
    // its release lost (the pointer let go elsewhere): pause and play end it
    playing.value = false
    await nextTick()
    playing.value = true
    await nextTick()
    state.ready = true
    frame(500)
    expect(t.value).toBe(1)
  })

  test('a_live_run_too_slow_for_the_speed_says_the_run_cannot_keep_it', async () => {
    const { playing, state, playback, frame } = setup(10, { run: true })
    playing.value = true
    await nextTick()
    state.ready = false
    frame(600)
    expect(playback.note.value).toBe('The run cannot keep 2/s: waiting for the next time.')
  })

  test('playback_holds_while_the_time_is_held_or_the_page_hidden_and_goes_on_on_a_new_beat', async () => {
    const { t, playing, state, playback, frame } = setup(10)
    playing.value = true
    await nextTick()
    frame(500)
    expect(t.value).toBe(1)
    playback.hold(true)
    frame(2000)
    expect(t.value).toBe(1)
    playback.hold(false)
    // the beat from the release: a step an interval later, not at once
    frame(100)
    expect(t.value).toBe(1)
    frame(400)
    expect(t.value).toBe(2)
    state.hidden = true
    frame(3000)
    expect(t.value).toBe(2)
    state.hidden = false
    state.shown()
    frame(100)
    expect(t.value).toBe(2)
    frame(400)
    expect(t.value).toBe(3)
    expect(playback.note.value).toBe('')
  })

  test('playback_on_slow_frames_keeps_its_beat_and_says_nothing', async () => {
    // a frame every 96 ms (SwiftShader on one CPU), every time there: each step on the first frame
    // past its beat, not a store too slow
    const { playing, playback, frame } = setup(40)
    playing.value = true
    await nextTick()
    const said = new Set<string>()
    for (let k = 0; k < 64; k++) {
      frame(96)
      said.add(playback.note.value)
    }
    expect([...said]).toEqual([''])
    const at = playback.steps().map((s) => s.at)
    const mean = ((at.at(-1) ?? 0) - (at[0] ?? 0)) / (at.length - 1)
    expect(Math.abs(mean - 500)).toBeLessThan(10)
  })

  test('each_step_says_its_beat_and_the_frame_before_it', async () => {
    // a frame every 96 ms: each step on the first frame at its beat (8 ms early at most), the
    // beats an interval apart whatever the frames, which the timing tests tell apart from the
    // machine's frames
    const { playing, playback, frame } = setup(40)
    playing.value = true
    await nextTick()
    const start = performance.now()
    for (let k = 0; k < 40; k++) frame(96)
    const steps = playback.steps()
    expect(steps.length).toBeGreaterThan(5)
    steps.forEach((s, k) => {
      expect(s.due).toBeCloseTo(start + 500 * (k + 1), 6)
      expect(s.after).toBeLessThan(s.due - 8)
      expect(s.at).toBeGreaterThanOrEqual(s.due - 8)
      expect(s.at - s.after).toBeCloseTo(96, 6)
    })
  })

  test('a_time_the_user_chose_while_playing_is_shown_and_the_beat_starts_from_it', async () => {
    const { t, playing, driver, frame } = setup(10)
    playing.value = true
    await nextTick()
    frame(400)
    t.value = 6
    await nextTick()
    expect(driver.show).toHaveBeenLastCalledWith(6)
    expect(driver.plan).toHaveBeenLastCalledWith([7, 8], 2)
    frame(200)
    expect(t.value).toBe(6)
    frame(300)
    expect(t.value).toBe(7)
  })

  test('a_store_too_slow_for_the_speed_slows_playback_and_says_so', async () => {
    const { t, playing, state, driver, playback, frame } = setup(20, { speed: 10 })
    playing.value = true
    await nextTick()
    state.ready = false
    frame(150)
    expect(playback.note.value).toBe('The store cannot keep 10/s: waiting for the next time.')
    // a late step, and one on its beat after it (a burst): the note stays
    state.ready = true
    frame(0)
    expect(t.value).toBe(1)
    frame(100)
    expect(t.value).toBe(2)
    expect(playback.note.value).toBe('The store cannot keep 10/s: waiting for the next time.')
    // each step 250 ms apart: 4/s
    for (let k = 0; k < 4; k++) {
      state.ready = false
      frame(250)
      state.ready = true
      frame(0)
    }
    expect(t.value).toBe(6)
    expect(playback.note.value).toBe('The store cannot keep 10/s: playing at 4/s.')
    // the driver's word first (the atlas holds the next times in part)
    driver.note.mockReturnValue('In part.')
    frame(16)
    expect(playback.note.value).toBe('In part.')
    // paused: nothing to say
    playing.value = false
    await nextTick()
    expect(playback.note.value).toBe('')
  })
})
