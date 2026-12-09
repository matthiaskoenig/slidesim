// Loads the bricks the views want: at most `maxInFlight` at a time, in the order wanted; a brick
// no longer wanted is aborted; a resident brick, one the store holds no data for (absent) and one
// that failed are not requested again (a failed one until `retryFailed`). The frame never waits:
// `want` returns at once, the bricks arrive through `onBrick`.
import { brickId, type BrickKey } from './key'

export interface SchedulerOptions {
  load: (k: BrickKey, signal: AbortSignal) => Promise<Float32Array | 'absent'>
  maxInFlight: number
  /** Whether the brick is already on the GPU. */
  resident: (id: string) => boolean
  onBrick: (k: BrickKey, data: Float32Array | 'absent') => void
  onFailed: (k: BrickKey, error: Error) => void
}

export class BrickScheduler {
  readonly absent = new Set<string>()
  readonly failed = new Set<string>()
  readonly #options: SchedulerOptions
  readonly #inFlight = new Map<string, AbortController>()
  #wanted: BrickKey[] = []

  constructor(options: SchedulerOptions) {
    this.#options = options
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
      if (this.#inFlight.size >= maxInFlight) return
      const id = brickId(k)
      if (this.#inFlight.has(id) || this.absent.has(id) || this.failed.has(id) || resident(id)) {
        continue
      }
      this.#start(k, id)
    }
  }

  #start(k: BrickKey, id: string): void {
    const controller = new AbortController()
    this.#inFlight.set(id, controller)
    this.#options.load(k, controller.signal).then(
      (data) => {
        if (this.#inFlight.get(id) !== controller) return
        this.#inFlight.delete(id)
        if (data === 'absent') this.absent.add(id)
        this.#options.onBrick(k, data)
        this.#fill()
      },
      (error: unknown) => {
        if (this.#inFlight.get(id) !== controller) return
        this.#inFlight.delete(id)
        this.failed.add(id)
        this.#options.onFailed(k, error instanceof Error ? error : new Error(String(error)))
        this.#fill()
      },
    )
  }
}
