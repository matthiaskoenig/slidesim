// The voxel viewer's playback clock: steps at the speed's interval (output times per second) on a
// fixed beat, a step only taken once the next time has something to draw (the viewer asks before
// each step); a step that waited for its time starts the beat again from itself, so the clock
// slows to what the store delivers instead of catching up in a burst, and says by how much. A step
// only a slow frame made late (its time was there; the frames come too far apart to be on the
// beat) keeps the beat, unless it is a whole interval late; frames slower than the speed (a loaded
// machine) slow the steps but are not the store's: no slower rate is said of them.

/** The most output times loaded ahead of the playhead. */
export const MOST_AHEAD = 8

/** A step this much (of the interval) after its beat counts as late. */
const LATE = 0.1
/** The steps whose intervals tell whether the clock keeps the speed. */
const STEPS_KEPT = 4
/** A step this close before its beat is taken in the frame at hand (half a 60 Hz frame), ms. */
const EARLY_MS = 8

/** The output times loaded ahead at `speed`: a second's worth, 1 to `MOST_AHEAD`. */
export function aheadAt(speed: number): number {
  return Math.min(MOST_AHEAD, Math.max(1, Math.ceil(speed)))
}

/** The time after `t` of `count`: after the last the first where `loop`, else none. */
export function nextTime(t: number, count: number, loop: boolean): number | undefined {
  if (t + 1 < count) return t + 1
  return loop && count > 1 ? 0 : undefined
}

/** The `k` times after `t` of `count`, as playback reaches them (around where `loop`). */
export function timesAhead(t: number, count: number, loop: boolean, k: number): number[] {
  const out: number[] = []
  let at: number | undefined = t
  for (let j = 0; j < k; j++) {
    at = nextTime(at, count, loop)
    if (at === undefined || at === t) break
    out.push(at)
  }
  return out
}

export class PlaybackClock {
  /** Output times per second. */
  readonly speed: number
  /** When the next step is due, ms. */
  #due: number
  /** When the last step was taken (or the clock started), ms. */
  #last: number
  /** The intervals of the last steps, ms. */
  readonly #intervals: number[] = []
  /** Whether each of the last steps waited for its time past the late margin. */
  readonly #waited: boolean[] = []

  /** A clock at `speed` started at `now` (ms): its first step due an interval later. */
  constructor(speed: number, now: number) {
    this.speed = speed
    this.#last = now
    this.#due = now + this.interval
  }

  /** The interval between steps at the speed, ms. */
  get interval(): number {
    return 1000 / this.speed
  }

  /** When the next step is due on the beat, ms. */
  get beat(): number {
    return this.#due
  }

  /** Whether a step is due at `now` (ms). */
  due(now: number): boolean {
    return now >= this.#due - EARLY_MS
  }

  /**
   * A step taken at `now` (ms), `waited`: a frame found it due before its time had arrived. The
   * next one is due on the beat, or an interval after `now` where this one waited past the late
   * margin for its time's bricks, or came a whole interval late (no burst to catch up). Returns
   * whether it waited past the margin: the store was late, not the frame.
   */
  stepped(now: number, waited: boolean): boolean {
    this.#intervals.push(now - this.#last)
    if (this.#intervals.length > STEPS_KEPT) this.#intervals.shift()
    this.#last = now
    const behind = now - this.#due
    const store = waited && behind > LATE * this.interval
    this.#waited.push(store)
    if (this.#waited.length > STEPS_KEPT) this.#waited.shift()
    this.#due = store || behind > this.interval ? now + this.interval : this.#due + this.interval
    return store
  }

  /** The beat started again at `now` (ms), the steps before forgotten: after a hold or a jump. */
  restart(now: number): void {
    this.#intervals.length = 0
    this.#waited.length = 0
    this.#last = now
    this.#due = now + this.interval
  }

  /**
   * The rate the last steps kept (output times per second, the mean of their intervals) where it
   * falls short of the speed by more than the late margin and one of them waited for its time;
   * undefined while the clock keeps the speed, where only the frames came late (the store kept
   * up), or with too few steps to tell. It changes at steps only.
   */
  slower(): number | undefined {
    const steps = this.#intervals
    if (steps.length < STEPS_KEPT || !this.#waited.some(Boolean)) return undefined
    const mean = steps.reduce((a, b) => a + b, 0) / steps.length
    return mean > (1 + LATE) * this.interval ? 1000 / mean : undefined
  }

  /** Whether the next step has waited at `now` (ms) past its beat by more than the late margin. */
  waiting(now: number): boolean {
    return now - this.#last > (1 + LATE) * this.interval
  }
}
