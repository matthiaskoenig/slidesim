// The pool of decoding workers (decode.worker.ts): each brick to the worker with the fewest loads
// in flight; an aborted load is cancelled in its worker too.
import type { BrickKey } from './key'
import type { WorkerReply, WorkerRequest } from './decode.worker'
import DecodeWorker from './decode.worker?worker'

interface Pending {
  resolve: (data: Float32Array | 'absent') => void
  reject: (error: Error) => void
  worker: number
}

export class DecodePool {
  readonly #workers: Worker[]
  readonly #busy: number[]
  readonly #pending = new Map<number, Pending>()
  /** The stores the workers know, for a worker that replaces a crashed one. */
  readonly #sources = new Map<number, string | FileSystemDirectoryHandle>()
  #next = 1

  constructor(size = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1))) {
    this.#workers = Array.from({ length: size }, (_, w) => this.#make(w))
    this.#busy = this.#workers.map(() => 0)
  }

  /** Worker `w`: its replies settle its loads; if it crashes, they fail and a new one takes over. */
  #make(w: number): Worker {
    const worker = new DecodeWorker()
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
      for (const [index, source] of this.#sources) {
        next.postMessage({ type: 'open', store: index, source } satisfies WorkerRequest)
      }
      this.#workers[w] = next
    }
    return worker
  }

  get size(): number {
    return this.#workers.length
  }

  /** Makes store `index` (a URL or a local folder) known to every worker. */
  register(index: number, source: string | FileSystemDirectoryHandle): void {
    this.#sources.set(index, source)
    const request: WorkerRequest = { type: 'open', store: index, source }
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
