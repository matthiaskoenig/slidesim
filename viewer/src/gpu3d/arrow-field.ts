// The arrows of a mesh's velocity, found on a worker (arrows.worker.ts) off the main thread: one
// worker per mesh and velocity, shared by the renderers which draw them (the panels of the 3D
// view), which holds the mesh, the velocity and the locator of its tetrahedra, so that a request
// sends only its plane. The arrows of the latest requests are kept: a panel asking for what
// another just did gets the same. The worker ends with the last renderer's release.
import type { Mesh } from '../source/types'
import type { Box3, SlicePlane } from '../slice/plane'
import type { Arrows, ArrowScale } from './arrows'
import type { ArrowReply, ArrowRequest } from './arrows.worker'

/** The arrows kept, of the latest requests. */
const KEPT = 8

/** The requests sent to the workers, for the tests (none for a turn of the view). */
let requests = 0

/** The requests of arrows sent to the workers so far. */
export function arrowRequests(): number {
  return requests
}

export class ArrowField {
  private worker: Worker | undefined
  private next = 0
  private readonly waiting = new Map<
    number,
    { resolve: (arrows: Arrows) => void; reject: (error: Error) => void }
  >()
  private readonly kept = new Map<string, Promise<Arrows>>()

  constructor(
    private readonly mesh: Pick<Mesh, 'vertices' | 'cells'>,
    private readonly velocity: Float64Array,
  ) {}

  /**
   * The arrows on the plane `plane` (none: on the coarse grid of the volume) of the mesh of box
   * `box`, on the scale `scale`.
   */
  arrows(box: Box3, scale: ArrowScale, plane?: SlicePlane): Promise<Arrows> {
    const key = JSON.stringify([box, scale, plane ?? null])
    const kept = this.kept.get(key)
    if (kept) {
      // the newest last
      this.kept.delete(key)
      this.kept.set(key, kept)
      return kept
    }
    const worker = this.start()
    const id = this.next++
    requests++
    const found = new Promise<Arrows>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject })
      const request: ArrowRequest = { kind: 'arrows', id, box, scale, plane }
      worker.postMessage(request)
    })
    this.kept.set(key, found)
    // a failure is not kept: the next request asks again
    found.catch(() => this.kept.delete(key))
    for (const old of this.kept.keys()) {
      if (this.kept.size <= KEPT) break
      this.kept.delete(old)
    }
    return found
  }

  /** Ends the worker; the requests under way reject. */
  destroy(): void {
    this.worker?.terminate()
    this.worker = undefined
    this.kept.clear()
    this.fail(new Error('the arrows were ended'))
  }

  private start(): Worker {
    if (this.worker) return this.worker
    const worker = new Worker(new URL('./arrows.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e: MessageEvent<ArrowReply>) => {
      const { id, arrows, error } = e.data
      const request = this.waiting.get(id)
      this.waiting.delete(id)
      if (arrows) request?.resolve(arrows)
      else request?.reject(new Error(error ?? 'the worker of the arrows answered nothing'))
    }
    worker.onerror = (e) => {
      // a worker which fails is made again for the next request
      worker.terminate()
      if (this.worker === worker) this.worker = undefined
      this.kept.clear()
      this.fail(new Error(e.message || 'the worker of the arrows failed'))
    }
    const vertices = this.mesh.vertices.slice()
    const cells = this.mesh.cells.slice()
    const velocity = this.velocity.slice()
    const request: ArrowRequest = { kind: 'mesh', vertices, cells, velocity }
    worker.postMessage(request, [vertices.buffer, cells.buffer, velocity.buffer])
    this.worker = worker
    return worker
  }

  private fail(error: Error): void {
    for (const { reject } of this.waiting.values()) reject(error)
    this.waiting.clear()
  }
}

/** The fields of the meshes drawn, by mesh and velocity, with the renderers which hold them. */
const shared = new Map<
  Pick<Mesh, 'vertices' | 'cells'>,
  Map<Float64Array, { field: ArrowField; holders: number }>
>()

/** A share of the arrows of `mesh` and `velocity` (`[N, 3]`, um/s); `releaseArrowField` ends it. */
export function shareArrowField(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  velocity: Float64Array,
): ArrowField {
  let of = shared.get(mesh)
  if (!of) {
    of = new Map()
    shared.set(mesh, of)
  }
  let entry = of.get(velocity)
  if (!entry) {
    entry = { field: new ArrowField(mesh, velocity), holders: 0 }
    of.set(velocity, entry)
  }
  entry.holders++
  return entry.field
}

/** Ends a share of `shareArrowField`: the last ends the worker. */
export function releaseArrowField(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  velocity: Float64Array,
): void {
  const of = shared.get(mesh)
  const entry = of?.get(velocity)
  if (!of || !entry) return
  if (--entry.holders > 0) return
  entry.field.destroy()
  of.delete(velocity)
  if (of.size === 0) shared.delete(mesh)
}

/** The fields alive (for the tests: none once their renderers are gone). */
export function liveArrowFields(): number {
  let count = 0
  for (const of of shared.values()) count += of.size
  return count
}
