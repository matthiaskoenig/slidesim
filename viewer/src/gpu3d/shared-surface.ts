// The surface of a mesh in the 3D view (boundary.ts `Surface`), shared as the slicer is
// (slice/gpu-slice.ts `shareSlicer`): found once per mesh on a worker, whichever panel or view
// asks first, and on the device once per mesh and device, for every renderer which draws it.
//
// `findSurface` keeps the surface of a mesh while the mesh lives (a return to the 3D view, or
// another panel, takes it at once). Its worker serves all who wait for it, and ends only when
// none of them waits any more. `shareSurface` uploads the triangles, their tetrahedra and tags,
// and the edges' segments when first asked for, for the users who `releaseSurface` once done: the
// last one frees them. What a renderer draws them with (its colours and styles) stays its own.
import { storage } from '../gpu/device'
import type { Mesh } from '../source/types'
import { surfaceInWorker, type Edges, type Surface } from './boundary'

/** The surface of a mesh being found, or found. */
interface Finding {
  /** Settles with the worker. */
  surface: Promise<Surface>
  /** The surface, once found. */
  found?: Surface | undefined
  /** The callers waiting for it now: the worker ends when the last of them gives up. */
  waiting: number
  /** Ends the worker. */
  stop: AbortController
}

const finding = new WeakMap<Mesh, Finding>()
/** The workers started for a surface: for the tests. */
let runs = 0

/**
 * The surface of `mesh`: found on a worker the first time it is asked for, then kept with the
 * mesh. An abort of `signal` rejects this call with its reason, and ends the worker when nobody
 * else waits for it; a worker which fails is asked again the next time.
 */
export function findSurface(mesh: Mesh, signal?: AbortSignal): Promise<Surface> {
  if (signal?.aborted) return Promise.reject(signal.reason as Error)
  let entry = finding.get(mesh)
  if (entry?.found) return Promise.resolve(entry.found)
  if (!entry) {
    const stop = new AbortController()
    runs++
    const made: Finding = { surface: surfaceInWorker(mesh, stop.signal), waiting: 0, stop }
    entry = made
    finding.set(mesh, made)
    made.surface.then(
      (surface) => {
        made.found = surface
      },
      () => {
        // failed, or ended unwanted: the next call starts again
        if (finding.get(mesh) === made) finding.delete(mesh)
      },
    )
  }
  const waiter = entry
  waiter.waiting++
  return new Promise<Surface>((resolve, reject) => {
    let settled = false
    /** Settles this call once: the caller waits no more. */
    const settle = (): boolean => {
      if (settled) return false
      settled = true
      waiter.waiting--
      signal?.removeEventListener('abort', giveUp)
      return true
    }
    function giveUp(): void {
      if (!settle()) return
      if (waiter.waiting === 0 && !waiter.found) {
        // nobody waits: the worker ends, and the next call starts another
        if (finding.get(mesh) === waiter) finding.delete(mesh)
        waiter.stop.abort(signal?.reason)
      }
      reject(signal?.reason as Error)
    }
    signal?.addEventListener('abort', giveUp, { once: true })
    waiter.surface.then(
      (surface) => {
        if (settle()) resolve(surface)
      },
      (error: unknown) => {
        if (settle()) reject(error instanceof Error ? error : new Error(String(error)))
      },
    )
  })
}

/** How many workers `findSurface` started so far, on the page: for the tests. */
export function surfaceRuns(): number {
  return runs
}

/** The edges of a surface on the device (`Edges`): `count` segments. */
export interface GpuEdges {
  segments: GPUBuffer
  faces: GPUBuffer
  sizes: GPUBuffer
  count: number
}

/** A surface on the device, which its users share. */
export interface GpuSurface {
  /** `[T, 3]` the vertices of the triangles, their tetrahedra and their facet tags. */
  triangles: GPUBuffer
  cells: GPUBuffer
  tags: GPUBuffer
  /** The triangles, and those of the boundary (the first ones). */
  count: number
  boundary: number
  /** The boundary's edges, uploaded when first asked for. */
  edges(): GpuEdges
  /** The edges of the walls inside the mesh, uploaded when first asked for; none without walls. */
  innerEdges(): GpuEdges | undefined
  /** The boundary's feature edges (boundary.ts `features`), uploaded when first asked for. */
  features(): GpuEdges
}

class SharedSurface implements GpuSurface {
  readonly triangles: GPUBuffer
  readonly cells: GPUBuffer
  readonly tags: GPUBuffer
  readonly count: number
  readonly boundary: number
  private boundaryEdges: GpuEdges | undefined
  private wallEdges: GpuEdges | undefined
  private featureEdges: GpuEdges | undefined

  constructor(
    private readonly device: GPUDevice,
    private readonly surface: Surface,
  ) {
    this.triangles = storage(device, 'surface triangles', surface.triangles)
    this.cells = storage(device, 'surface tetrahedra', surface.cell)
    this.tags = storage(device, 'surface tags', surface.tags)
    this.count = surface.cell.length
    this.boundary = surface.boundary
  }

  edges(): GpuEdges {
    this.boundaryEdges ??= upload(this.device, 'surface edges', this.surface.edges)
    return this.boundaryEdges
  }

  innerEdges(): GpuEdges | undefined {
    if (this.surface.innerEdges.segments.length === 0) return undefined
    this.wallEdges ??= upload(this.device, 'inner wall edges', this.surface.innerEdges)
    return this.wallEdges
  }

  features(): GpuEdges {
    this.featureEdges ??= upload(this.device, 'surface features', this.surface.features)
    return this.featureEdges
  }

  destroy(): void {
    for (const edges of [this.boundaryEdges, this.wallEdges, this.featureEdges]) {
      edges?.segments.destroy()
      edges?.faces.destroy()
      edges?.sizes.destroy()
    }
    this.triangles.destroy()
    this.cells.destroy()
    this.tags.destroy()
  }
}

function upload(device: GPUDevice, label: string, edges: Edges): GpuEdges {
  return {
    segments: storage(device, label, edges.segments),
    faces: storage(device, `${label} faces`, edges.faces),
    sizes: storage(device, `${label} sizes`, edges.sizes),
    count: edges.segments.length / 2,
  }
}

/** The surfaces of the meshes on each device, shared by the renderers which draw them. */
const shared = new WeakMap<GPUDevice, Map<Mesh, { gpu: SharedSurface; users: number }>>()
/** The surfaces on a device and not freed: for the tests. */
const live = new Set<SharedSurface>()

/**
 * The surface `surface` of `mesh` (`findSurface`) on `device`, for one more user, who calls
 * `releaseSurface` once done.
 */
export function shareSurface(device: GPUDevice, mesh: Mesh, surface: Surface): GpuSurface {
  let meshes = shared.get(device)
  if (!meshes) shared.set(device, (meshes = new Map<Mesh, { gpu: SharedSurface; users: number }>()))
  let entry = meshes.get(mesh)
  if (!entry) {
    entry = { gpu: new SharedSurface(device, surface), users: 0 }
    meshes.set(mesh, entry)
    live.add(entry.gpu)
  }
  entry.users++
  return entry.gpu
}

/** A user is done with the surface of `mesh` on `device`: the last one frees it. */
export function releaseSurface(device: GPUDevice, mesh: Mesh): void {
  const meshes = shared.get(device)
  const entry = meshes?.get(mesh)
  if (!meshes || !entry) return
  entry.users--
  if (entry.users > 0) return
  meshes.delete(mesh)
  live.delete(entry.gpu)
  entry.gpu.destroy()
}

/** How many surfaces are on a device now, on the page: for the tests. */
export function liveSurfaces(): number {
  return live.size
}
