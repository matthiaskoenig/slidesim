// Loads the bricks the views want: at most `maxInFlight` at a time, in the order wanted; a brick
// no longer wanted is aborted; a resident brick, one the store holds no data for (absent) and one
// that failed are not requested again (a failed one until `retryFailed`). The frame never waits:
// `want` returns at once, the bricks arrive through `onBrick`. While all `maxInFlight` requests run
// it measures how fast the bricks arrive (`rate`): what the store and the decoding deliver at
// most, which playback plans its levels by.
import { brickId, type BrickKey } from './key'

export interface SchedulerOptions {
  load: (k: BrickKey, signal: AbortSignal) => Promise<Float32Array | 'absent'>
  maxInFlight: number
  /** Whether the brick (`id`, its key `k`) is already on the GPU. */
  resident: (id: string, k: BrickKey) => boolean
  onBrick: (k: BrickKey, data: Float32Array | 'absent') => void
  onFailed: (k: BrickKey, error: Error) => void
  /** The data of a brick that arrived no longer wanted, for its buffer to be used again. */
  release: (data: Float32Array) => void
  /** The clock, ms (default `performance.now`). */
  now?: () => number
}

/** The arrivals the rate is measured over. */
const RATE_ARRIVALS = 128

export class BrickScheduler {
  readonly absent = new Set<string>()
  readonly failed = new Set<string>()
  readonly #options: SchedulerOptions
  readonly #inFlight = new Map<string, AbortController>()
  #wanted: BrickKey[] = []
  readonly #now: () => number
  /** Since when every request has run, from an arrival on; undefined while one is free. */
  #fullSince: number | undefined
  /** The times between arrivals with every request running in between, ms (the last ones). */
  readonly #gaps: number[] = []

  constructor(options: SchedulerOptions) {
    this.#options = options
    this.#now = options.now ?? (() => performance.now())
  }

  /**
   * The bricks a second that arrive while every request runs (the most the loading delivers),
   * over the last arrivals; undefined before such an arrival.
   */
  get rate(): number | undefined {
    if (this.#gaps.length === 0) return undefined
    const ms = this.#gaps.reduce((a, b) => a + b, 0)
    return ms > 0 ? (1000 * this.#gaps.length) / ms : undefined
  }

  /** The bricks in flight. */
  get loading(): number {
    return this.#inFlight.size
  }

  /** Replaces the wanted bricks (in order). */
  want(keys: BrickKey[]): void {
    this.#wanted = keys
    const ids = new Set(keys.map(brickId))
    for (const [id, controller] of this.#inFlight) {
      if (!ids.has(id)) {
        controller.abort()
        this.#inFlight.delete(id)
      }
    }
    this.#fill()
  }

  cancelAll(): void {
    this.want([])
  }

  retryFailed(): void {
    this.failed.clear()
    this.#fill()
  }

  #fill(): void {
    const { maxInFlight, resident } = this.#options
    for (const k of this.#wanted) {
      if (this.#inFlight.size >= maxInFlight) break
      const id = brickId(k)
      if (this.#inFlight.has(id) || this.absent.has(id) || this.failed.has(id) || resident(id, k)) {
        continue
      }
      this.#start(k, id)
    }
    if (this.#inFlight.size < maxInFlight) this.#fullSince = undefined
  }

  /**
   * A request ended (`id`'s), with a brick's data or not (absent, failed): the time since the last
   * brick counts where all ran meanwhile. A store's absent chunk answers at once, so only bricks
   * of data are counted; the time of the others counts towards the next one's.
   */
  #ended(id: string, data: boolean): void {
    const now = this.#now()
    const full = this.#inFlight.size >= this.#options.maxInFlight
    this.#inFlight.delete(id)
    if (!data) {
      if (!full) this.#fullSince = undefined
      return
    }
    if (this.#fullSince !== undefined) {
      this.#gaps.push(now - this.#fullSince)
      if (this.#gaps.length > RATE_ARRIVALS) this.#gaps.shift()
    }
    this.#fullSince = full ? now : undefined
  }

  #start(k: BrickKey, id: string): void {
    const controller = new AbortController()
    this.#inFlight.set(id, controller)
    this.#options.load(k, controller.signal).then(
      (data) => {
        if (this.#inFlight.get(id) !== controller) {
          if (data !== 'absent') this.#options.release(data)
          return
        }
        this.#ended(id, data !== 'absent')
        if (data === 'absent') this.absent.add(id)
        this.#options.onBrick(k, data)
        this.#fill()
      },
      (error: unknown) => {
        if (this.#inFlight.get(id) !== controller) return
        this.#ended(id, false)
        this.failed.add(id)
        this.#options.onFailed(k, error instanceof Error ? error : new Error(String(error)))
        this.#fill()
      },
    )
  }
}
