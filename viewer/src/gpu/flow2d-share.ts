// The geometry of the perfusion in the 2D view (flow2d.ts), made off the main thread and shared by
// the renderers of the page: one worker per mesh and perfusion while a renderer holds them, which
// gets the mesh once and then makes the geometry of each picture asked for (the 2D mesh, or the
// slice of a 3D one by a plane). A 2D result's geometry is made once (the perfusion is steady), a
// slice's once per plane; the last few are kept. One picture is made at a time: of those asked
// for while it is made, only the newest is made next, the others resolve to undefined.
import type { SlicePlane } from '../slice/plane'
import type { Flow, Mesh } from '../source/types'
import type { FlowGeometry } from './flow2d'
import type { FlowRequest } from './flow2d.worker'

/** The pictures whose geometry is kept. */
const KEPT = 4

/** The geometry of a mesh's perfusion, shared. */
export interface FlowShare {
  /**
   * The geometry of the 2D mesh (no plane) or of the slice by `plane`; undefined when a newer
   * picture was asked for before this one was made.
   */
  geometry(plane: SlicePlane | undefined): Promise<FlowGeometry | undefined>
  /** The geometry of `plane` once made, without asking for it. */
  made(plane: SlicePlane | undefined): FlowGeometry | undefined
}

/** The key of a picture. */
export function pictureKey(plane: SlicePlane | undefined): string {
  return plane ? `${String(plane.axis)}:${String(plane.position)}` : '2d'
}

interface Waiting {
  key: string
  plane: SlicePlane | undefined
  resolve: (g: FlowGeometry | undefined) => void
  reject: (error: Error) => void
}

class Share implements FlowShare {
  holders = 0
  private worker: Worker | undefined
  private readonly kept = new Map<string, FlowGeometry>()
  /** The picture being made, and the newest asked for since. */
  private running: { id: number; waiting: Waiting[] } | undefined
  private next: Waiting[] = []
  private ids = 0

  constructor(
    private readonly mesh: Mesh,
    private readonly flow: Flow,
  ) {}

  made(plane: SlicePlane | undefined): FlowGeometry | undefined {
    return this.kept.get(pictureKey(plane))
  }

  geometry(plane: SlicePlane | undefined): Promise<FlowGeometry | undefined> {
    const key = pictureKey(plane)
    const kept = this.kept.get(key)
    if (kept) return Promise.resolve(kept)
    return new Promise((resolve, reject) => {
      const request = { key, plane, resolve, reject }
      if (this.running?.waiting[0]?.key === key) {
        this.running.waiting.push(request)
        return
      }
      // an older picture asked for is passed over
      const passed = this.next.filter((w) => w.key !== key)
      this.next = [...this.next.filter((w) => w.key === key), request]
      for (const w of passed) w.resolve(undefined)
      if (!this.running) this.start()
    })
  }

  destroy(): void {
    this.worker?.terminate()
    this.worker = undefined
    for (const w of [...(this.running?.waiting ?? []), ...this.next]) w.resolve(undefined)
    this.running = undefined
    this.next = []
  }

  private start(): void {
    const waiting = this.next
    this.next = []
    const first = waiting[0]
    if (!first) return
    const id = ++this.ids
    this.running = { id, waiting }
    const message: FlowRequest = { kind: 'geometry', id, plane: first.plane }
    this.open().postMessage(message)
  }

  private open(): Worker {
    if (this.worker) return this.worker
    const worker = new Worker(new URL('./flow2d.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (
      e: MessageEvent<{ id: number; geometry?: FlowGeometry; error?: string }>,
    ) => {
      const running = this.running
      if (running?.id !== e.data.id) return
      this.running = undefined
      const { geometry, error } = e.data
      const key = running.waiting[0]?.key ?? ''
      if (geometry) {
        this.kept.delete(key)
        this.kept.set(key, geometry)
        for (const old of this.kept.keys()) {
          if (this.kept.size <= KEPT) break
          this.kept.delete(old)
        }
        for (const w of running.waiting) w.resolve(geometry)
      } else {
        const failure = new Error(`the pressure lines and flow arrows: ${error ?? 'failed'}`)
        for (const w of running.waiting) w.reject(failure)
      }
      this.start()
    }
    worker.onerror = (e) => {
      e.preventDefault()
      this.fail(new Error(`the flow worker failed: ${e.message || 'no reason given'}`))
    }
    worker.onmessageerror = () => {
      this.fail(new Error('the flow worker: its reply cannot be read'))
    }
    const { vertices, cells } = this.mesh
    const mesh: FlowRequest = {
      kind: 'mesh',
      vertices: vertices.slice(),
      cells: cells.slice(),
      flow: { pressure: this.flow.pressure.slice(), velocity: this.flow.velocity.slice() },
    }
    worker.postMessage(mesh, [
      mesh.vertices.buffer,
      mesh.cells.buffer,
      mesh.flow.pressure.buffer,
      mesh.flow.velocity.buffer,
    ])
    this.worker = worker
    return worker
  }

  /** The worker failed: what waits rejects; the next ask starts a new one. */
  private fail(error: Error): void {
    const waiting = [...(this.running?.waiting ?? []), ...this.next]
    this.worker?.terminate()
    this.worker = undefined
    this.running = undefined
    this.next = []
    for (const w of waiting) w.reject(error)
  }
}

const shares = new Map<Flow, Share>()

/** The share of the geometry of `flow` on `mesh`; `releaseFlow` when done. */
export function shareFlow(mesh: Mesh, flow: Flow): FlowShare {
  let share = shares.get(flow)
  if (!share) {
    share = new Share(mesh, flow)
    shares.set(flow, share)
  }
  share.holders++
  return share
}

/** Lets go of the share of `flow`: the last holder ends its worker. */
export function releaseFlow(flow: Flow): void {
  const share = shares.get(flow)
  if (!share) return
  if (--share.holders > 0) return
  shares.delete(flow)
  share.destroy()
}
