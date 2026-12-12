// The pool of decoding workers (decode.worker.ts): each brick to the worker with the fewest loads
// in flight; an aborted load is cancelled in its worker too. The workers are the page's, or of a
// test's own (`spawn`: the decoder in its thread).
import type { BrickKey } from './key'
import type { VoxelImage, VoxelMeta } from '../store/meta'
import type { WorkerReply, WorkerRequest } from './decoder'
import DecodeWorker from './decode.worker?worker'

/** A decoding worker, as the pool talks to it: a `Worker` of decode.worker.ts, or a test's. */
export interface PoolWorker {
  postMessage(message: WorkerRequest, transfer?: Transferable[]): void
  onmessage: ((event: MessageEvent<WorkerReply>) => void) | null
  onerror: ((event: ErrorEvent) => void) | null
  terminate(): void
}

/** A worker of decode.worker.ts. */
const decodeWorker = (): PoolWorker => new DecodeWorker()

interface Pending {
  resolve: (data: Float32Array | 'absent') => void
  reject: (error: Error) => void
  worker: number
}

export class DecodePool {
  readonly #workers: PoolWorker[]
  readonly #busy: number[]
  readonly #pending = new Map<number, Pending>()
  /** The stores the workers know, for a worker that replaces a crashed one. */
  readonly #sources = new Map<
    number,
    { source: string | FileSystemDirectoryHandle; meta: VoxelMeta }
  >()
  #next = 1
  /** The buffers given back so far: the next goes to the next worker. */
  #recycled = 0

  /** Makes a worker. */
  readonly #spawn: () => PoolWorker

  constructor(
    size = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1)),
    spawn: () => PoolWorker = decodeWorker,
  ) {
    this.#spawn = spawn
    this.#workers = Array.from({ length: size }, (_, w) => this.#make(w))
    this.#busy = this.#workers.map(() => 0)
  }

  /** Worker `w`: its replies settle its loads; if it crashes, they fail and a new one takes over. */
  #make(w: number): PoolWorker {
    const worker = this.#spawn()
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      this.#settle(w, event.data)
    }
    worker.onerror = (event: ErrorEvent) => {
      event.preventDefault()
      worker.terminate()
      for (const [id, p] of this.#pending) {
        if (p.worker !== w) continue
        this.#pending.delete(id)
        p.reject(new Error(`a decoding worker failed: ${event.message}`))
      }
      this.#busy[w] = 0
      const next = this.#make(w)
      for (const [index, { source, meta }] of this.#sources) {
        next.postMessage({ type: 'open', store: index, source, meta } satisfies WorkerRequest)
      }
      this.#workers[w] = next
    }
    return worker
  }

  get size(): number {
    return this.#workers.length
  }

  /**
   * Makes store `index` (a URL or a local folder) known to every worker, with the metadata the
   * page read of it (`meta`): no worker reads them again.
   */
  register(index: number, source: string | FileSystemDirectoryHandle, meta: VoxelMeta): void {
    const lean = workerMeta(meta)
    this.#sources.set(index, { source, meta: lean })
    const request: WorkerRequest = { type: 'open', store: index, source, meta: lean }
    for (const worker of this.#workers) worker.postMessage(request)
  }

  load(k: BrickKey, signal: AbortSignal): Promise<Float32Array | 'absent'> {
    const id = this.#next++
    let w = 0
    for (let i = 1; i < this.#busy.length; i++)
      if ((this.#busy[i] ?? 0) < (this.#busy[w] ?? 0)) w = i
    const worker = this.#workers[w]
    if (!worker) return Promise.reject(new Error('the decode pool has no worker'))
    this.#busy[w] = (this.#busy[w] ?? 0) + 1
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, worker: w })
      signal.addEventListener(
        'abort',
        () => {
          worker.postMessage({ type: 'abort', id } satisfies WorkerRequest)
        },
        { once: true },
      )
      const request: WorkerRequest = {
        type: 'load',
        id,
        store: k.store,
        image: k.image,
        level: k.level,
        time: k.time,
        brick: [k.x, k.y, k.z],
      }
      worker.postMessage(request)
    })
  }

  /**
   * Gives `brick`'s buffer back to a worker, to read a brick into again, once the page is done
   * with it (uploaded, or no longer wanted): moved, not copied; `brick` is empty after.
   */
  recycle(brick: Float32Array): void {
    if (brick.byteLength === 0) return
    const worker = this.#workers[this.#recycled++ % this.#workers.length]
    worker?.postMessage({ type: 'recycle', brick } satisfies WorkerRequest, [brick.buffer])
  }

  destroy(): void {
    for (const worker of this.#workers) worker.terminate()
    for (const p of this.#pending.values()) p.reject(new Error('the decode pool was closed'))
    this.#pending.clear()
  }

  #settle(w: number, reply: WorkerReply): void {
    const p = this.#pending.get(reply.id)
    if (!p) return
    this.#pending.delete(reply.id)
    this.#busy[w] = Math.max(0, (this.#busy[w] ?? 0) - 1)
    if ('data' in reply) p.resolve(reply.data)
    else if ('absent' in reply) p.resolve('absent')
    else p.reject(new Error(reply.error))
  }
}

/**
 * The metadata a worker reads bricks by: the grid, the times and the images' levels, without the
 * record of the run and the images' descriptions, which it never reads (each worker would hold a
 * copy).
 */
export function workerMeta(meta: VoxelMeta): VoxelMeta {
  const image = (i: VoxelImage): VoxelImage => ({
    name: i.name,
    kind: i.kind,
    levels: i.levels,
    ...(i.units !== undefined ? { units: i.units } : {}),
  })
  return {
    href: meta.href,
    grid: meta.grid,
    times: meta.times,
    fields: meta.fields.map(image),
    properties: meta.properties.map(image),
    mriLevel: meta.mriLevel,
    vessels: meta.vessels,
  }
}
