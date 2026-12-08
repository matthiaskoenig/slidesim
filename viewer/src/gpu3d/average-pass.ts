// The cell values of a tetrahedral mesh averaged to its vertices on the GPU (shaders/average.wgsl):
// the nodal values which the iso-surfaces (iso-pass.ts) and the volume take of a cell-valued
// variable, as average.ts `vertexAverage` (the CPU's reference) makes them. The tetrahedra of
// each vertex and their volumes (`GpuVertexTable`, of average.ts `vertexTable`) are on the GPU
// once per mesh and device, shared by the renderers of the mesh as the slicer is
// (`shareVertexTable`, made on a worker and uploaded, the CPU's copy then dropped); each renderer
// has its own `GpuVertexAverage` of it (its nodal values). Each new set of cell values is one
// dispatch over the vertices, which also finds the span of the averages (one atomic per
// workgroup), read back on demand (`readSpan`).
//
// For the renderer: `average(cells)` (or `encode` within a frame) takes the cell values as the
// slicer takes them (`[N]` f32, `GpuSliceColours.inputs`: missing values below its `MISSING`)
// and writes `nodal`, `[V]` f32 in the same encoding (`MISSING` where a vertex has only missing
// cells): the `values` of `IsoPass.extract`.
//
// `readSpan()`: the lowest and the highest of `nodal` not missing, of the last average.
import type { Mesh } from '../source/types'
import { vertexTableInWorker, type VertexTable } from './average'
import code from './shaders/average.wgsl?raw'
import { computePipeline, shaderModule } from '../gpu/compiled'

const WORKGROUP = 256

/** The table of a mesh's average on the GPU, and the pipeline which gathers by it. */
export class GpuVertexTable {
  readonly vertices: number
  readonly offsets: GPUBuffer
  readonly tets: GPUBuffer
  readonly volumes: GPUBuffer
  readonly pipeline: GPUComputePipeline

  constructor(device: GPUDevice, table: VertexTable) {
    this.vertices = table.offsets.length - 1
    const storage = (label: string, data: Uint32Array | Float32Array) => {
      const buffer = device.createBuffer({
        label,
        size: Math.max(data.byteLength, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(buffer, 0, data as Float32Array<ArrayBuffer>)
      return buffer
    }
    this.offsets = storage('average offsets', table.offsets)
    this.tets = storage('average tets', table.tets)
    this.volumes = storage('average volumes', table.volumes)
    this.pipeline = computePipeline(device, {
      label: 'average cells',
      layout: 'auto',
      compute: { module: shaderModule(device, { label: 'average', code }) },
    })
  }

  destroy(): void {
    for (const buffer of [this.offsets, this.tets, this.volumes]) buffer.destroy()
  }
}

/** The tables of the meshes on each device, shared by the renderers which average on them. */
interface Shared {
  table: Promise<GpuVertexTable>
  users: number
}
const shared = new WeakMap<GPUDevice, Map<Mesh, Shared>>()

/**
 * The table of `mesh` on `device`, for one more user, who calls `releaseVertexTable` once done:
 * made on a worker and uploaded the first time (rejects when the worker fails).
 */
export function shareVertexTable(device: GPUDevice, mesh: Mesh): Promise<GpuVertexTable> {
  let meshes = shared.get(device)
  if (!meshes) shared.set(device, (meshes = new Map<Mesh, Shared>()))
  let entry = meshes.get(mesh)
  if (!entry) {
    const made = vertexTableInWorker(mesh).then((table) => new GpuVertexTable(device, table))
    const done = { table: made, users: 0 }
    // a failed one is made again when asked for again
    made.catch(() => {
      if (meshes.get(mesh) === done) meshes.delete(mesh)
    })
    entry = done
    meshes.set(mesh, entry)
  }
  entry.users++
  return entry.table
}

/** A user is done with the table of `mesh` on `device`: the last one destroys it. */
export function releaseVertexTable(device: GPUDevice, mesh: Mesh): void {
  const meshes = shared.get(device)
  const entry = meshes?.get(mesh)
  if (!meshes || !entry) return
  entry.users--
  if (entry.users > 0) return
  meshes.delete(mesh)
  entry.table.then(
    (table) => {
      table.destroy()
    },
    () => undefined,
  )
}

export class GpuVertexAverage {
  /** `[V]` the nodal values of the last cell values averaged. */
  readonly nodal: GPUBuffer
  private readonly device: GPUDevice
  private readonly table: GpuVertexTable
  private readonly params: GPUBuffer
  /** The keys of the lowest and the highest of `nodal` (average.wgsl `order_key`). */
  private readonly span: GPUBuffer
  /** The bind group of the last cell values bound. */
  private group: { cells: GPUBuffer; group: GPUBindGroup } | undefined

  /** The average by `table` (shared, which this one does not destroy). */
  constructor(device: GPUDevice, table: GpuVertexTable) {
    this.device = device
    this.table = table
    this.params = device.createBuffer({
      label: 'average params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.params, 0, Uint32Array.of(table.vertices, 0, 0, 0))
    this.nodal = device.createBuffer({
      label: 'average nodal',
      size: Math.max(4 * table.vertices, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    this.span = device.createBuffer({
      label: 'average span',
      size: 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
  }

  /** Averages `cells` (`[N]` f32 as the slicer takes them) into `nodal` in `encoder`. */
  encode(encoder: GPUCommandEncoder, cells: GPUBuffer): void {
    if (this.group?.cells !== cells) {
      const { offsets, tets, volumes } = this.table
      const entries = [this.params, offsets, tets, volumes, cells, this.nodal, this.span].map(
        (buffer, binding) => ({ binding, resource: { buffer } }),
      )
      this.group = {
        cells,
        group: this.device.createBindGroup({
          label: 'average cells',
          layout: this.table.pipeline.getBindGroupLayout(0),
          entries,
        }),
      }
    }
    // no value yet: the lowest key the highest, the highest the lowest
    this.device.queue.writeBuffer(this.span, 0, Uint32Array.of(0xffffffff, 0))
    const groups = Math.ceil(this.table.vertices / WORKGROUP)
    if (groups === 0) return
    const x = Math.min(groups, 65535)
    const pass = encoder.beginComputePass({ label: 'average cells' })
    pass.setPipeline(this.table.pipeline)
    pass.setBindGroup(0, this.group.group)
    pass.dispatchWorkgroups(x, Math.ceil(groups / x))
    pass.end()
  }

  /** Averages `cells` now, in a submission of its own (`encode` does it within a frame). */
  average(cells: GPUBuffer): void {
    const encoder = this.device.createCommandEncoder({ label: 'average cells' })
    this.encode(encoder, cells)
    this.device.queue.submit([encoder.finish()])
  }

  /**
   * The lowest and the highest of the averages not missing, of the cell values averaged last, read
   * back; none when every vertex is missing.
   */
  async readSpan(): Promise<[number, number] | undefined> {
    const target = this.device.createBuffer({
      label: 'average span read',
      size: 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const encoder = this.device.createCommandEncoder({ label: 'average span read' })
    encoder.copyBufferToBuffer(this.span, 0, target, 0, 8)
    this.device.queue.submit([encoder.finish()])
    try {
      await target.mapAsync(GPUMapMode.READ)
      const [lo = 0xffffffff, hi = 0] = new Uint32Array(target.getMappedRange())
      return lo > hi ? undefined : [fromKey(lo), fromKey(hi)]
    } finally {
      target.destroy()
    }
  }

  destroy(): void {
    this.params.destroy()
    this.nodal.destroy()
    this.span.destroy()
  }
}

/** The f32 of an ordering key (average.wgsl `order_key`). */
function fromKey(key: number): number {
  const bits = key & 0x80000000 ? key & 0x7fffffff : ~key >>> 0
  return new Float32Array(Uint32Array.of(bits).buffer)[0] ?? NaN
}
