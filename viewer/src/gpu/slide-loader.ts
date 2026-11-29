// The loads of a slide's tiles: those the view wants, at most `MAX_TILE_LOADS` at a time, in the
// order given (nearest the view's centre first). A load the view no longer wants is cancelled;
// a tile which did not load is not asked for again by this loader (a new one, for the slide set
// again, asks again). The renderer puts the tiles on the GPU (slide-pass.ts) as they arrive.
import type { SlideSource, SlideTile } from '../source/slide'
import { tileKey, type TileRef } from './slide-pass'

/** Tile loads at a time (each one request per chunk: three for the channels of bioformats2raw). */
export const MAX_TILE_LOADS = 6

/** The loading of the slide's tiles. */
export interface SlideState {
  /** Tile loads in flight or waiting. */
  loading: number
  /** Why a tile did not load (the last such), if one did not. */
  error?: string
}

export interface SlideLoaderOptions {
  /** A tile arrived. */
  onTile: (ref: TileRef, tile: SlideTile) => void
  /** `state()` changed. */
  onChange: () => void
  /** The largest tile side the GPU takes (default: any). */
  maxTile?: () => number
  /** Loads at a time (default `MAX_TILE_LOADS`). */
  concurrency?: number
}

export class SlideLoader {
  /** Loads in flight, by key. */
  private readonly loads = new Map<string, AbortController>()
  /** Tiles waiting to load, in the order wanted. */
  private queue: TileRef[] = []
  /** Tiles which did not load. */
  private readonly failed = new Set<string>()
  private error: string | undefined
  private stopped = false

  constructor(
    private readonly source: SlideSource,
    private readonly options: SlideLoaderOptions,
  ) {}

  /**
   * The tiles the view wants and does not have (in the order to load them): loads start for them,
   * up to the limit, and those in flight which are not among them are cancelled.
   */
  want(tiles: readonly TileRef[]): void {
    if (this.stopped) return
    const wanted = tiles.filter((t) => !this.failed.has(tileKey(t)))
    const keys = new Set(wanted.map(tileKey))
    const before = this.loading()
    for (const [key, controller] of this.loads) {
      if (!keys.has(key)) {
        controller.abort()
        this.loads.delete(key)
      }
    }
    this.queue = wanted.filter((t) => !this.loads.has(tileKey(t)))
    this.pump()
    if (this.loading() !== before) this.options.onChange()
  }

  state(): SlideState {
    const state: SlideState = { loading: this.loading() }
    if (this.error !== undefined) state.error = this.error
    return state
  }

  /** Cancels every load; the loader loads no more. */
  stop(): void {
    this.stopped = true
    for (const controller of this.loads.values()) controller.abort()
    this.loads.clear()
    this.queue = []
  }

  private loading(): number {
    return this.loads.size + this.queue.length
  }

  /** Starts the waiting loads, up to the limit in flight. */
  private pump(): void {
    const limit = this.options.concurrency ?? MAX_TILE_LOADS
    while (!this.stopped && this.loads.size < limit) {
      const ref = this.queue.shift()
      if (!ref) return
      const key = tileKey(ref)
      const level = this.source.levels[ref.level]
      const max = this.options.maxTile?.() ?? Infinity
      if (level && Math.max(...level.tile) > max) {
        this.fail(
          key,
          `the slide's tiles of ${level.tile.join(' x ')} px are larger than this GPU's ` +
            `textures (${String(max)} px)`,
        )
        continue
      }
      const controller = new AbortController()
      this.loads.set(key, controller)
      this.source.tile(ref.level, ref.row, ref.col, controller.signal).then(
        (tile) => {
          if (this.loads.get(key) !== controller) return
          this.loads.delete(key)
          this.options.onTile(ref, tile)
          this.pump()
          this.options.onChange()
        },
        (error: unknown) => {
          // cancelled: the view left it (and `want` counted it out)
          if (this.loads.get(key) !== controller) return
          this.loads.delete(key)
          if (!controller.signal.aborted) {
            console.warn(`slide tile ${key}:`, error)
            this.fail(key, error instanceof Error ? error.message : String(error))
          }
          this.pump()
          this.options.onChange()
        },
      )
    }
  }

  private fail(key: string, message: string): void {
    this.failed.add(key)
    this.error = message
  }
}
