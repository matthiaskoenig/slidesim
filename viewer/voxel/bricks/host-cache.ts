// The bricks of a store on the host, for the probe: a brick read once is kept (the least recently
// used dropped beyond the cache's bytes, src/gpu/lru.ts), read by a decode pool of the cache's own
// (pool.ts: two workers by default, apart from the engine's, so that a probe never waits behind
// the picture's bricks, nor they behind it). A brick asked for twice while it loads is read once;
// a read no caller waits for any more is aborted, in its worker too. The value at a point (um) is
// that of the finest level written at the time, which may be finer than the level drawn.
import { LruBytes } from '../../src/gpu/lru'
import { isFolder } from '../../src/source/location'
import type { StoreLocation } from '../../src/source/types'
import { BRICK, flatAxis, imageOf } from '../store/meta'
import type { VoxelStore } from '../store/open'
import { DecodePool, type PoolWorker } from './pool'

/** The bytes the bricks kept may hold together: 64 bricks of 1 MiB. */
export const HOST_CACHE_BYTES = 64 * 1024 ** 2
/** The workers which read the cache's bricks. */
export const HOST_CACHE_WORKERS = 2
/** What an absent brick is counted as. */
const ABSENT_BYTES = 64

export interface BrickCacheOptions {
  /** The bytes the bricks kept may hold together (default 64 MiB). */
  bytes?: number
  /** The workers which read them (default 2). */
  workers?: number
  /** Makes a worker (default one of decode.worker.ts; a test's in its own thread). */
  spawn?: () => PoolWorker
}

/** A brick being read, and how many callers wait for it. */
interface Loading {
  read: Promise<Float32Array | 'absent'>
  controller: AbortController
  waiting: number
}

/** The value at a point and the level it is of. */
export interface ProbeValue {
  value: number
  level: number
}

export class BrickCache {
  readonly #store: VoxelStore
  readonly #location: string | FileSystemDirectoryHandle
  readonly #workers: number
  readonly #spawn: (() => PoolWorker) | undefined
  readonly #kept: LruBytes<Float32Array | 'absent'>
  readonly #loading = new Map<string, Loading>()
  /** The workers, made with the first read. */
  #pool: DecodePool | undefined

  /**
   * The cache of `store`, opened from `location` (its workers open the same location with the
   * store's metadata): a URL or a local folder; throws for a store the page holds, which no
   * worker can open (as the engine's).
   */
  constructor(store: VoxelStore, location: StoreLocation, options: BrickCacheOptions = {}) {
    // a URL as the store resolved it: a relative one would resolve against the workers' module
    const at = typeof location === 'string' ? store.meta.href : location
    if (typeof at !== 'string' && !isFolder(at)) {
      throw new Error(
        `the store at ${store.meta.href} is held in the page: ` +
          'its bricks are read from a URL or a folder',
      )
    }
    this.#store = store
    this.#location = at
    this.#workers = options.workers ?? HOST_CACHE_WORKERS
    this.#spawn = options.spawn
    this.#kept = new LruBytes(options.bytes ?? HOST_CACHE_BYTES)
  }

  /** The decode pool, made with the first read (a store never probed makes no worker). */
  #poolOf(): DecodePool {
    if (!this.#pool) {
      this.#pool = new DecodePool(this.#workers, this.#spawn)
      this.#pool.register(0, this.#location, this.#store.meta)
    }
    return this.#pool
  }

  /**
   * The brick (`x`, `y`, `z`) of `level` of image `image` at output time index `t` (`null` for a
   * property): 64^3 float32, x fastest (the store's `chunk`), or `'absent'`; kept, and read once
   * however many ask for it at once. An abort rejects this call; the read goes on while another
   * caller waits for it.
   */
  get(
    image: string,
    level: number,
    t: number | null,
    brick: [number, number, number],
    signal?: AbortSignal,
  ): Promise<Float32Array | 'absent'> {
    if (signal?.aborted) return Promise.reject(signal.reason as Error)
    const id = `${image}/${String(level)}/${t === null ? '-' : String(t)}/${brick.join(',')}`
    const kept = this.#kept.get(id)
    if (kept !== undefined) return Promise.resolve(kept)
    let loading = this.#loading.get(id)
    if (!loading) {
      const controller = new AbortController()
      const read = this.#poolOf()
        .load(
          { store: 0, image, level, time: t ?? 0, x: brick[0], y: brick[1], z: brick[2] },
          controller.signal,
        )
        .then((data) => {
          this.#kept.set(id, data, data === 'absent' ? ABSENT_BYTES : data.byteLength)
          return data
        })
        .finally(() => {
          if (this.#loading.get(id)?.read === read) this.#loading.delete(id)
        })
      // a read every caller left is aborted: its failure is no one's to hear
      read.catch(() => undefined)
      loading = { read, controller, waiting: 0 }
      this.#loading.set(id, loading)
    }
    const shared = loading
    shared.waiting++
    if (!signal) return shared.read
    return new Promise((resolve, reject) => {
      const abort = (): void => {
        reject(signal.reason as Error)
        // the last caller gone: the read is no one's
        if (--shared.waiting === 0) {
          shared.controller.abort()
          if (this.#loading.get(id) === shared) this.#loading.delete(id)
        }
      }
      signal.addEventListener('abort', abort, { once: true })
      shared.read.then(
        (data) => {
          signal.removeEventListener('abort', abort)
          resolve(data)
        },
        (error: unknown) => {
          signal.removeEventListener('abort', abort)
          reject(error instanceof Error ? error : new Error(String(error)))
        },
      )
    })
  }

  /**
   * The value of image `image` at `um` at output time index `t`, of the finest level written at
   * that time (a property: its finest level), and that level; undefined off the grid (its edges
   * are on it) and where no level is written at `t`. A flat grid (one voxel thick along an axis,
   * `flatAxis`: a 2D lobule's z) reads its one layer whatever `um` along that axis. NaN where the
   * store holds no value there.
   */
  async valueAt(
    image: string,
    t: number,
    um: readonly [number, number, number],
    signal?: AbortSignal,
  ): Promise<ProbeValue | undefined> {
    const meta = this.#store.meta
    const img = imageOf(meta, image)
    if (!img) throw new Error(`the store at ${meta.href} has no image ${image}`)
    const field = img.kind === 'field'
    const level = img.levels.findIndex((l) => l.ranges[field ? t : 0] != null)
    const lv = img.levels[level]
    if (!lv) return undefined
    const { minUm, voxelUm, dims } = meta.grid
    const flat = flatAxis(meta.grid)
    const shape = lv.shape
    const at: [number, number, number] = [0, 0, 0]
    for (let a = 0; a < 3; a++) {
      if (a === flat) continue
      const from = (um[a] ?? NaN) - (minUm[a] ?? 0)
      if (!(from >= 0 && from <= (dims[a] ?? 0) * voxelUm)) return undefined
      const n = shape[shape.length - 1 - a] ?? 1
      at[a] = Math.min(n - 1, Math.floor(from / lv.scaleUm))
    }
    const brick = at.map((i) => Math.floor(i / BRICK)) as [number, number, number]
    const data = await this.get(image, level, field ? t : null, brick, signal)
    if (data === 'absent') return { value: NaN, level }
    const [x, y, z] = at.map((i) => i % BRICK)
    return { value: data[((z ?? 0) * BRICK + (y ?? 0)) * BRICK + (x ?? 0)] ?? NaN, level }
  }

  /** Ends the reads and the workers; the bricks kept go. */
  destroy(): void {
    for (const loading of this.#loading.values()) loading.controller.abort()
    this.#loading.clear()
    this.#pool?.destroy()
    this.#pool = undefined
    this.#kept.clear()
  }
}
