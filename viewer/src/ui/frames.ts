// The frames of a source as the shell loads them: one output time of one layer (a field or a
// cell value) is one request, at most `concurrency` of them in flight, the urgent ones (the time
// the slider shows) before the others (a time course, playback ahead).
// A frame asked for twice is loaded once; a load is cancelled when every caller has given it up.
// Loaded frames stay in a cache bounded by bytes. A steady layer (the pressure of the perfusion,
// a fixed property of the run) is one frame for all times, in the source's memory: no read.
import type { MeshSource } from '../source/types'

/**
 * What the mesh is coloured by: a field (nodal), a cell value (per cell), the steady pressure
 * of the perfusion (`flow`, `pressure`: nodal) or a fixed property of the run (`property`, per
 * vertex or per cell of the mesh), the last two the same at every time.
 */
export interface Layer {
  kind: 'field' | 'cells' | 'flow' | 'property'
  id: string
}

/** `field:S`, `cells:protein`, `flow:pressure`, `property:zonation`: a layer as a string. */
export function layerKey(layer: Layer): string {
  return `${layer.kind}:${layer.id}`
}

/** Whether `layer` is the same at every time: the steady perfusion, a fixed property. */
export function isSteady(layer: Layer): boolean {
  return layer.kind === 'flow' || layer.kind === 'property'
}

/** `field:S@3`: the frame of `layer` at time index `t`; `flow:pressure` for all times. */
export function frameKey(layer: Layer, t: number): string {
  return isSteady(layer) ? layerKey(layer) : `${layerKey(layer)}@${String(t)}`
}

/** The values of the steady layer `layer` of `source`. */
function steadyValues(source: MeshSource, layer: Layer): Promise<Float64Array> {
  if (layer.kind === 'property') {
    const property = source.properties?.find((p) => p.name === layer.id)
    return property
      ? Promise.resolve(property.values)
      : Promise.reject(new Error(`the result has no property ${layer.id}`))
  }
  const pressure = layer.id === 'pressure' ? source.flow?.pressure : undefined
  return pressure
    ? Promise.resolve(pressure)
    : Promise.reject(new Error(`the result has no steady ${layer.id}`))
}

export interface LoadOptions {
  signal?: AbortSignal | undefined
  /** Ahead of the loads which are not. */
  urgent?: boolean | undefined
  /**
   * Whether the values go into the cache (default true). A read which only passes by (a time
   * course) drops its values, so that it does not push the frames shown out of the cache. A
   * frame which another caller keeps is kept.
   */
  keep?: boolean | undefined
}

export interface FrameLoaderOptions {
  /** The loads in flight at most (default 4). */
  concurrency?: number
  /** The bytes of frames kept (default 256 MiB). */
  cacheBytes?: number
}

/**
 * The smallest and largest finite value of `values` (none: undefined), and the least of them above
 * 0 (none: undefined; where a log scale of their time starts), in one pass.
 */
export function spanOf(values: Float64Array): {
  extent: [number, number] | undefined
  leastPositive: number | undefined
} {
  let lo = Infinity
  let hi = -Infinity
  let least = Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
    if (v > 0 && v < least) least = v
  }
  return {
    extent: lo <= hi ? [lo, hi] : undefined,
    leastPositive: Number.isFinite(least) ? least : undefined,
  }
}

interface Entry {
  promise: Promise<Float64Array>
  controller: AbortController
  /** The callers waiting for it. */
  waiters: number
  started: boolean
  urgent: boolean
  /** Whether a caller keeps the values. */
  keep: boolean
  start: () => void
}

export class FrameLoader {
  private readonly concurrency: number
  private readonly cacheBytes: number
  private readonly cache = new Map<string, Float64Array>()
  private cached = 0
  private readonly entries = new Map<string, Entry>()
  private queue: Entry[] = []
  private active = 0
  private readonly listeners = new Set<() => void>()

  constructor(
    private readonly source: MeshSource,
    options: FrameLoaderOptions = {},
  ) {
    this.concurrency = options.concurrency ?? 4
    this.cacheBytes = options.cacheBytes ?? 256 * 1024 * 1024
  }

  /** The loads asked for and not settled: in flight or waiting for a slot. */
  get busy(): number {
    return this.entries.size
  }

  /** Calls `fn` whenever `busy` changes; returns its removal. */
  onBusy(fn: () => void): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  /** The frame of `layer` at time index `t`, if it is in the cache. */
  peek(layer: Layer, t: number): Float64Array | undefined {
    const key = frameKey(layer, t)
    const values = this.cache.get(key)
    if (values) {
      // the most recently used last
      this.cache.delete(key)
      this.cache.set(key, values)
    }
    return values
  }

  /**
   * The frame of `layer` at time index `t`. Rejects with the reason of `signal` when it aborts
   * first; the request itself is cancelled once no caller waits for it any more.
   */
  load(layer: Layer, t: number, options: LoadOptions = {}): Promise<Float64Array> {
    const { signal, urgent = false, keep = true } = options
    if (signal?.aborted) return Promise.reject(signal.reason as Error)
    const hit = this.peek(layer, t)
    if (hit) return Promise.resolve(hit)
    const key = frameKey(layer, t)
    let entry = this.entries.get(key)
    if (!entry) {
      entry = this.enqueue(key, layer, t, urgent, keep)
    } else if (urgent && !entry.urgent) {
      entry.urgent = true
      if (!entry.started) this.queue = [entry, ...this.queue.filter((e) => e !== entry)]
    }
    entry.keep ||= keep
    entry.waiters++
    const own = entry
    return new Promise<Float64Array>((resolve, reject) => {
      const onAbort = () => {
        reject(signal?.reason as Error)
        this.release(key, own)
      }
      signal?.addEventListener('abort', onAbort, { once: true })
      own.promise.then(
        (values) => {
          signal?.removeEventListener('abort', onAbort)
          resolve(values)
        },
        (error: unknown) => {
          signal?.removeEventListener('abort', onAbort)
          reject(error instanceof Error ? error : new Error(String(error)))
        },
      )
    })
  }

  private enqueue(key: string, layer: Layer, t: number, urgent: boolean, keep: boolean): Entry {
    const controller = new AbortController()
    let start: () => void = () => undefined
    const promise = new Promise<Float64Array>((resolve, reject) => {
      start = () => {
        entry.started = true
        this.active++
        const { signal } = controller
        const read =
          layer.kind === 'field'
            ? this.source.field(layer.id, t, signal)
            : layer.kind === 'cells'
              ? this.source.cells(layer.id, t, signal)
              : steadyValues(this.source, layer)
        read
          .then((values) => {
            this.store(key, values, entry.keep)
            resolve(values)
          }, reject)
          .finally(() => {
            this.active--
            this.settle(key, entry)
          })
      }
      // a caller who aborted before the start: its entry rejects without a read
      controller.signal.addEventListener('abort', () => {
        if (!entry.started) reject(controller.signal.reason as Error)
      })
    })
    // no caller left is no unhandled rejection
    promise.catch(() => undefined)
    const entry: Entry = { promise, controller, waiters: 0, started: false, urgent, keep, start }
    this.entries.set(key, entry)
    if (urgent) this.queue.unshift(entry)
    else this.queue.push(entry)
    this.changed()
    this.pump()
    return entry
  }

  /** One caller fewer; the last one gone cancels the load. */
  private release(key: string, entry: Entry): void {
    entry.waiters--
    if (entry.waiters > 0) return
    entry.controller.abort()
    // a caller who comes after starts a load of its own; this one still holds its slot until
    // the read has stopped
    if (!entry.started) this.queue = this.queue.filter((e) => e !== entry)
    this.settle(key, entry)
  }

  private settle(key: string, entry: Entry): void {
    if (this.entries.get(key) === entry) {
      this.entries.delete(key)
      this.changed()
    }
    this.pump()
  }

  /** The bytes of the frames in the cache. */
  get cachedBytes(): number {
    return this.cached
  }

  /** The reads in flight (cancelled ones included, until they have stopped). */
  get inFlight(): number {
    return this.active
  }

  private pump(): void {
    while (this.active < this.concurrency) {
      const next = this.queue.shift()
      if (!next) return
      next.start()
    }
  }

  private store(key: string, values: Float64Array, keep: boolean): void {
    if (!keep) return
    // a load given up whose read still arrived, and the new load of the same frame, both store
    // it: the old copy's bytes go before the new one's count
    const old = this.cache.get(key)
    if (old) {
      this.cache.delete(key)
      this.cached -= old.byteLength
    }
    if (values.byteLength > this.cacheBytes) return
    this.cache.set(key, values)
    this.cached += values.byteLength
    for (const [old, data] of this.cache) {
      if (this.cached <= this.cacheBytes) break
      this.cache.delete(old)
      this.cached -= data.byteLength
    }
  }

  private changed(): void {
    for (const fn of [...this.listeners]) fn()
  }
}

/** Whether `error` is the abort of a load (which callers ignore). */
export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}
