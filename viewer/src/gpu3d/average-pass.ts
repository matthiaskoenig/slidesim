// The cell values of a tetrahedral mesh averaged to its vertices on the GPU (shaders/average.wgsl):
// the nodal values which the iso-surfaces (iso-pass.ts) and the volume take of a cell-valued
// variable, as average.ts `vertexAverage` (the CPU's reference) makes them. The tetrahedra of
// each vertex and their volumes (average.ts `vertexTable`, made once per mesh on a worker:
// `vertexTableInWorker`) are kept on the GPU; each new set of cell values is one dispatch over
// the vertices, without atomics.
//
// For the renderer: `average(cells)` (or `encode` within a frame) takes the cell values as the
// slicer takes them (`[N]` f32, `GpuSliceColours.inputs`: missing values below its `MISSING`)
// and writes `nodal`, `[V]` f32 in the same encoding (`MISSING` where a vertex has only missing
// cells): the `values` of `IsoPass.extract`.
import type { VertexTable } from './average'
import code from './shaders/average.wgsl?raw'

const WORKGROUP = 256

export class GpuVertexAverage {
  /** `[V]` the nodal values of the last cell values averaged. */
  readonly nodal: GPUBuffer
  private readonly device: GPUDevice
  private readonly vertices: number
  private readonly buffers: GPUBuffer[]
  private readonly pipeline: GPUComputePipeline
  /** The bind group of the last cell values bound. */
  private group: { cells: GPUBuffer; group: GPUBindGroup } | undefined

  /** The average by `table` (`vertexTable` of the mesh). */
  constructor(device: GPUDevice, table: VertexTable) {
    this.device = device
    this.vertices = table.offsets.length - 1
    const { offsets, tets, volumes } = table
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
      storage('average volumes', volumes),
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
