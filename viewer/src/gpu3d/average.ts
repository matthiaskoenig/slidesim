// The cell values of a tetrahedral mesh averaged to its vertices: the continuous field which the
// iso-surfaces and the volume of the 3D view take of a cell-valued variable (one value per
// tetrahedron; the cutaway keeps those flat). Each vertex takes the mean of the tetrahedra around
// it weighted by their volumes; missing cells (NaN or infinite) are skipped, and a vertex of
// missing cells only is missing (NaN). A vertex whose cells all have no volume takes their plain
// mean.
//
// The GPU's average (average-pass.ts) gathers each vertex's tetrahedra from a table made once per
// mesh and device (`vertexTable`), on a worker (`vertexTableInWorker`): O(N) work which would
// block the page on a large mesh.
import type { Mesh } from '../source/types'

/** The cell values `cells` (`[N]`) of `mesh` averaged to its vertices: `[V]`. */
export function vertexAverage(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  cells: Float64Array,
  volumes: Float64Array = tetVolumes(mesh),
): Float64Array {
  const { vertices, cells: tets } = mesh
  const V = vertices.length / 3
  const N = tets.length / 4
  if (cells.length !== N) {
    throw new Error(`${String(cells.length)} cell values for ${String(N)} tetrahedra`)
  }
  const sum = new Float64Array(V)
  const weight = new Float64Array(V)
  // the plain sum and count of the cells around each vertex: its mean when they have no volume
  const plainSum = new Float64Array(V)
  const plainCount = new Uint32Array(V)
  for (let c = 0; c < N; c++) {
    const value = cells[c] ?? NaN
    if (!Number.isFinite(value)) continue
    const volume = volumes[c] ?? 0
    for (let k = 0; k < 4; k++) {
      const v = tets[4 * c + k] ?? 0
      sum[v] = (sum[v] ?? 0) + volume * value
      weight[v] = (weight[v] ?? 0) + volume
      plainSum[v] = (plainSum[v] ?? 0) + value
      plainCount[v] = (plainCount[v] ?? 0) + 1
    }
  }
  const out = new Float64Array(V)
  for (let v = 0; v < V; v++) {
    const w = weight[v] ?? 0
    const count = plainCount[v] ?? 0
    if (w > 0) out[v] = (sum[v] ?? 0) / w
    else out[v] = count > 0 ? (plainSum[v] ?? 0) / count : NaN
  }
  return out
}

/** The volume of each tetrahedron of `mesh`, um^3 (`[N]`, of either orientation). */
export function tetVolumes(mesh: Pick<Mesh, 'vertices' | 'cells'>): Float64Array {
  const { vertices, cells } = mesh
  const volumes = new Float64Array(cells.length / 4)
  for (let c = 0; c < volumes.length; c++) {
    const [a = 0, b = 0, d = 0, e = 0] = cells.subarray(4 * c, 4 * c + 4)
    volumes[c] = Math.abs(volume6(vertices, a, b, d, e)) / 6
  }
  return volumes
}

/** Six times the signed volume of the tetrahedron `(a, b, d, e)`. */
function volume6(vertices: Float64Array, a: number, b: number, d: number, e: number): number {
  const at = (v: number, x: number) => (vertices[3 * v + x] ?? 0) - (vertices[3 * a + x] ?? 0)
  const [ux, uy, uz] = [at(b, 0), at(b, 1), at(b, 2)]
  const [vx, vy, vz] = [at(d, 0), at(d, 1), at(d, 2)]
  const [wx, wy, wz] = [at(e, 0), at(e, 1), at(e, 2)]
  return ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
}

/**
 * The tetrahedra around each vertex of `mesh`: those of vertex `v` are
 * `tets[offsets[v]:offsets[v + 1]]`, in increasing order.
 */
export function vertexTets(mesh: Pick<Mesh, 'vertices' | 'cells'>): {
  offsets: Uint32Array
  tets: Uint32Array
} {
  const { vertices, cells } = mesh
  const V = vertices.length / 3
  const offsets = new Uint32Array(V + 1)
  for (const v of cells) offsets[v + 1] = (offsets[v + 1] ?? 0) + 1
  for (let v = 0; v < V; v++) offsets[v + 1] = (offsets[v + 1] ?? 0) + (offsets[v] ?? 0)
  const next = offsets.slice(0, V)
  const tets = new Uint32Array(cells.length)
  for (let e = 0; e < cells.length; e++) {
    const v = cells[e] ?? 0
    const at = next[v] ?? 0
    tets[at] = e >>> 2
    next[v] = at + 1
  }
  return { offsets, tets }
}

/** What the GPU's average of a mesh gathers by: each vertex's tetrahedra, and their volumes. */
export interface VertexTable {
  /** `[V + 1]`, `[4 N]`: `vertexTets`. */
  offsets: Uint32Array
  tets: Uint32Array
  /** `[N]` the volume of each tetrahedron, um^3, f32. */
  volumes: Float32Array
}

/** The table of `mesh` for the GPU's average. */
export function vertexTable(mesh: Pick<Mesh, 'vertices' | 'cells'>): VertexTable {
  return { ...vertexTets(mesh), volumes: Float32Array.from(tetVolumes(mesh)) }
}

/**
 * `vertexTable` of `mesh` on a worker (the mesh's arrays are copied, not moved); the caller keeps
 * it only as long as it needs it (average-pass.ts `shareVertexTable` uploads it and drops it).
 */
export function vertexTableInWorker(mesh: Pick<Mesh, 'vertices' | 'cells'>): Promise<VertexTable> {
  return new Promise<VertexTable>((resolve, reject) => {
    const worker = new Worker(new URL('./average.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e: MessageEvent<VertexTable>) => {
      worker.terminate()
      resolve(e.data)
    }
    worker.onerror = (e) => {
      // handled here: not an error of the page
      e.preventDefault()
      worker.terminate()
      reject(new Error(e.message || 'the worker of the vertex table failed'))
    }
    const vertices = mesh.vertices.slice()
    const cells = mesh.cells.slice()
    worker.postMessage({ kind: 'table', vertices, cells }, [vertices.buffer, cells.buffer])
  })
}

/**
 * The span of the average at the vertices of cell values of a mesh (the finite values' lowest and
 * highest; none without any): the field the iso-surfaces of cell values are of. One worker for the
 * mesh, which holds it and the volumes of its tetrahedra, made at the first request and ended by
 * `destroy()`; each request sends only its values.
 */
export class AverageExtents {
  private worker: Worker | undefined
  private next = 0
  private readonly waiting = new Map<
    number,
    { resolve: (extent: [number, number] | undefined) => void; reject: (error: Error) => void }
  >()

  constructor(private readonly mesh: Pick<Mesh, 'vertices' | 'cells'>) {}

  /** The span of the average of `cells` (`[N]`, NaN or infinite missing). */
  of(cells: Float64Array): Promise<[number, number] | undefined> {
    const worker = this.start()
    const id = this.next++
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject })
      const values = cells.slice()
      worker.postMessage({ kind: 'extent', id, values }, [values.buffer])
    })
  }

  /** Ends the worker; the requests under way reject. */
  destroy(): void {
    this.worker?.terminate()
    this.worker = undefined
    this.fail(new Error('the average of the cell values was ended'))
  }

  private start(): Worker {
    if (this.worker) return this.worker
    const worker = new Worker(new URL('./average.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (
      e: MessageEvent<{ id: number; extent?: [number, number] | undefined; error?: string }>,
    ) => {
      const request = this.waiting.get(e.data.id)
      this.waiting.delete(e.data.id)
      if (e.data.error === undefined) request?.resolve(e.data.extent)
      else request?.reject(new Error(e.data.error))
    }
    worker.onerror = (e) => {
      // a worker which fails is made again for the next request (handled: not an error of the
      // page)
      e.preventDefault()
      worker.terminate()
      if (this.worker === worker) this.worker = undefined
      this.fail(new Error(e.message || 'the worker of the vertex average failed'))
    }
    const vertices = this.mesh.vertices.slice()
    const cells = this.mesh.cells.slice()
    worker.postMessage({ kind: 'mesh', vertices, cells }, [vertices.buffer, cells.buffer])
    this.worker = worker
    return worker
  }

  private fail(error: Error): void {
    for (const { reject } of this.waiting.values()) reject(error)
    this.waiting.clear()
  }
}
