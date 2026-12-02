// The cell values of a tetrahedral mesh averaged to its vertices on the GPU (shaders/average.wgsl):
// the nodal values which the iso-surfaces (iso-pass.ts) and the volume take of a cell-valued
// variable, as average.ts `vertexAverage` (the CPU's reference) makes them. The tetrahedra of
// each vertex and their volumes are made once per mesh and kept on the GPU; each new set of cell
// values is one dispatch over the vertices, without atomics.
//
// For the renderer: `average(cells)` (or `encode` within a frame) takes the cell values as the
// slicer takes them (`[N]` f32, `GpuSliceColours.inputs`: missing values below its `MISSING`)
// and writes `nodal`, `[V]` f32 in the same encoding (`MISSING` where a vertex has only missing
// cells): the `values` of `IsoPass.extract`.
import type { Mesh } from '../source/types'
import { tetVolumes } from './average'
import code from './shaders/average.wgsl?raw'

const WORKGROUP = 256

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

export class GpuVertexAverage {
  /** `[V]` the nodal values of the last cell values averaged. */
  readonly nodal: GPUBuffer
  private readonly device: GPUDevice
  private readonly vertices: number
  private readonly buffers: GPUBuffer[]
  private readonly pipeline: GPUComputePipeline
  /** The bind group of the last cell values bound. */
  private group: { cells: GPUBuffer; group: GPUBindGroup } | undefined

  constructor(device: GPUDevice, mesh: Pick<Mesh, 'vertices' | 'cells'>) {
    this.device = device
    this.vertices = mesh.vertices.length / 3
    const { offsets, tets } = vertexTets(mesh)
    const storage = (label: string, data: Uint32Array | Float32Array) => {
      const buffer = device.createBuffer({
        label,
        size: Math.max(data.byteLength, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(buffer, 0, data as Float32Array<ArrayBuffer>)
      return buffer
    }
    const params = device.createBuffer({
      label: 'average params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(params, 0, Uint32Array.of(this.vertices, 0, 0, 0))
    this.nodal = device.createBuffer({
      label: 'average nodal',
      size: Math.max(4 * this.vertices, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    this.buffers = [
      params,
      storage('average offsets', offsets),
      storage('average tets', tets),
      storage('average volumes', Float32Array.from(tetVolumes(mesh))),
    ]
    this.pipeline = device.createComputePipeline({
      label: 'average cells',
      layout: 'auto',
      compute: { module: device.createShaderModule({ label: 'average', code }) },
    })
  }

  /** Averages `cells` (`[N]` f32 as the slicer takes them) into `nodal` in `encoder`. */
  encode(encoder: GPUCommandEncoder, cells: GPUBuffer): void {
    if (this.group?.cells !== cells) {
      const [params, offsets, tets, volumes] = this.buffers
      const entries = [params, offsets, tets, volumes, cells, this.nodal].map((buffer, binding) => {
        if (!buffer) throw new Error('average: a buffer missing')
        return { binding, resource: { buffer } }
      })
      this.group = {
        cells,
        group: this.device.createBindGroup({
          label: 'average cells',
          layout: this.pipeline.getBindGroupLayout(0),
          entries,
        }),
      }
    }
    const groups = Math.ceil(this.vertices / WORKGROUP)
    if (groups === 0) return
    const x = Math.min(groups, 65535)
    const pass = encoder.beginComputePass({ label: 'average cells' })
    pass.setPipeline(this.pipeline)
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

  destroy(): void {
    for (const buffer of [...this.buffers, this.nodal]) buffer.destroy()
  }
}
