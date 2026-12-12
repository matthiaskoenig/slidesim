// Playback of the shell (ResultViewer.vue), one for both kinds of store: one output time after the
// other at the speed (output times per second) on the voxel viewer's clock (PlaybackClock,
// voxel/ui/playback.ts), a step only once every panel can show its time (`PanelModel.ready`); after
// the last, the first again while looping, else the end (Play there shows the first at once). Where
// the store cannot keep the speed the clock slows to what it delivers, and the note says so. It
// holds while the user drags the time and while the page is hidden; a time the user chose, a new
// speed and the return to the page start the beat again from there. What the kind loads ahead,
// and at which level, is its driver's (`PlaybackDriver`): a mesh's next frames, the voxel
// engine's plan.
import { onScopeDispose, ref, watch, type Ref } from 'vue'
import { aheadAt, PlaybackClock, timesAhead } from '../../voxel/ui/playback'
import { formatNumber } from '../../voxel/ui/ranges'
import { nextTime } from './playback'
import type { PlaybackDriver } from './types'

export interface PlaybackInputs {
  /** The time index shown. */
  t: Ref<number>
  /** The output times written. */
  written: Ref<number>
  playing: Ref<boolean>
  loop: Ref<boolean>
  /** Output times per second. */
  speed: Ref<number>
  /**
   * Whether playback can step to time index `t` now: every panel can (`PanelModel.ready`: a voxel
   * panel once the bricks of `t` have arrived at the level playing, a mesh panel once its frame of
   * the time shown is drawn).
   */
  ready(t: number): boolean
  driver: PlaybackDriver
  /** Calls `fn` before each frame is drawn (`now`, ms) until the returned removal. */
  frames(fn: (now: number) => void): () => void
  /** Whether the page is hidden, and its return (default: the document's). */
  page?: PageShown
  /** What delivers the times, as the note names it: a store (the default), or a live run. */
  what?: 'store' | 'run'
}

/** Whether the page is hidden, and its return. */
export interface PageShown {
  hidden(): boolean
  /** Calls `fn` when the page is shown again; returns its removal. */
  onShown(fn: () => void): () => void
}

/** The document's visibility. */
const documentShown: PageShown = {
  hidden: () => document.hidden,
  onShown(fn) {
    const listener = () => {
      if (!document.hidden) fn()
    }
    document.addEventListener('visibilitychange', listener)
    return () => {
      document.removeEventListener('visibilitychange', listener)
    }
  },
}

/**
 * A step of playback: the time index stepped to, and when (ms); when it was due on the beat, and
 * the frame before it (ms), which tell playback's beat apart from how far apart the machine's
 * frames came.
 */
export interface PlaybackStep {
  time: number
  at: number
  due: number
  after: number
}

export interface Playback {
  /** What playback has to say: slower than its speed, waiting, the next times in part. */
  note: Readonly<Ref<string>>
  /** The last steps, for the timing gates. */
  steps(): PlaybackStep[]
  /** The user holds the time slider (true) and lets it go. */
  hold(on: boolean): void
}

/** The steps on the beat after one that waited which end the note of a waiting store. */
const STEPS_TOLD = 4

/** The steps kept for the timing gates. */
const STEPS_LOGGED = 64

/** The animation frames while they are wanted: `fn` before each, until the returned removal. */
export function animationFrames(fn: (now: number) => void): () => void {
  let raf = requestAnimationFrame(function frame() {
    fn(performance.now())
    raf = requestAnimationFrame(frame)
  })
  return () => {
    cancelAnimationFrame(raf)
  }
}

export function usePlayback(inputs: PlaybackInputs): Playback {
  const { t, written, playing, loop, speed, driver, page = documentShown, what = 'store' } = inputs
  const note = ref('')
  /** The playing clock; none while paused. */
  let clock: PlaybackClock | undefined
  /** The time playback last stepped to (or started at): another time shown is the user's. */
  let steppedTo = -1
  /** The user drags the time: playback holds until they let go. */
  let holding = false
  /**
   * The steps since the last that waited for its time past the late margin: the note of a waiting
   * store stays until as many as tell the rate have come (a burst of steps after a wait does not
   * end it).
   */
  let onBeat = Infinity
  /** A frame found the next step due before its time had arrived. */
  let waited = false
  const steps: PlaybackStep[] = []
  /** The frame before the one at hand while playing, ms. */
  let lastFrame = -Infinity
  let offFrames: (() => void) | undefined

  /** The kind's plan for the times after the one shown, as many as a second at the speed. */
  function plan(): void {
    const next = timesAhead(t.value, written.value, loop.value, aheadAt(speed.value))
    driver.plan(next, speed.value)
  }

  /**
   * Playback at `now` (ms): a step to the next time where one is due and every panel can show it,
   * the plan made again after it; at the last time without the loop it stops.
   */
  function tick(now: number): void {
    const after = lastFrame
    lastFrame = now
    const c = clock
    if (!playing.value || !c || holding || page.hidden()) return
    const next = nextTime(t.value, written.value, loop.value)
    if (next === undefined) {
      playing.value = false
      return
    }
    const due = c.due(now)
    if (due && inputs.ready(next)) {
      const beat = c.beat
      driver.show(next)
      steppedTo = next
      t.value = next
      onBeat = c.stepped(now, waited) ? 0 : onBeat + 1
      waited = false
      steps.push({ time: next, at: now, due: beat, after })
      if (steps.length > STEPS_LOGGED) steps.shift()
      plan()
    } else if (due) {
      waited = true
    }
    const slower = c.slower()
    const cannot = `The ${what} cannot keep ${formatNumber(c.speed)}/s`
    const said =
      driver.note() ||
      (slower !== undefined
        ? `${cannot}: playing at ${formatNumber(Number(slower.toPrecision(2)))}/s.`
        : c.waiting(now) || onBeat < STEPS_TOLD
          ? `${cannot}: waiting for the next time.`
          : '')
    if (said !== note.value) note.value = said
  }

  /** The beat started again from now: after a hold, a time the user chose, a new speed. */
  function restartClock(): void {
    if (!playing.value || !clock) return
    clock.restart(performance.now())
    steppedTo = t.value
    onBeat = Infinity
    waited = false
    note.value = ''
    plan()
  }

  watch(playing, (on) => {
    note.value = ''
    onBeat = Infinity
    waited = false
    // a hold whose release was lost (the pointer let go elsewhere) ends with playback
    holding = false
    // Play at the last time: the first at once, the beat from there
    if (on && written.value > 1 && t.value + 1 >= written.value) t.value = 0
    steppedTo = t.value
    clock = on ? new PlaybackClock(speed.value, performance.now()) : undefined
    lastFrame = -Infinity
    driver.start(on)
    offFrames?.()
    offFrames = undefined
    if (!on) return
    plan()
    offFrames = inputs.frames(tick)
  })
  watch(speed, (s) => {
    if (!playing.value) return
    clock = new PlaybackClock(s, performance.now())
    restartClock()
  })
  // the loop on or off: other times ahead
  watch(loop, () => {
    if (playing.value) plan()
  })
  // a time the user chose while playing (the slider's keys, a link): the beat from it on
  watch(t, (time) => {
    if (!playing.value || time === steppedTo) return
    driver.show(time)
    restartClock()
  })

  // back from a hidden page: the time it was hidden is not the store's
  const offShown = page.onShown(restartClock)

  onScopeDispose(() => {
    offFrames?.()
    offShown()
  })

  return {
    note,
    steps: () => [...steps],
    hold(on) {
      if (holding === on) return
      holding = on
      // the user has the time: nothing to say of a store waiting meanwhile
      if (on) note.value = ''
      else restartClock()
    },
  }
}
