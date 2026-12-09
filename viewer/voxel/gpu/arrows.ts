// Arrows of a stored velocity on a slice (shaders/flowlines.wgsl `arrows`): on a grid of points of
// the plane, one glyph each of the velocity's part in the plane, its length by the speed over the
// range (log), coloured by the speed; the velocities sampled kept for the tests.
import type { Atlas } from './atlas'
import {
  FLOW_BYTES,
  flowModule,
  readBack,
  SegmentDrawer,
  velocityGroup,
  type FlowFrame,
  type VelocityTables,
} from './flowlines'

/** The arrows' plane: its normal and position, its first point and the points along u and v. */
export interface ArrowGrid {
  axis: 0 | 1 | 2
  positionUm: number
  /** The first point's u and v, um. */
  origin: [number, number]
  spacingUm: number
  /** Points along u and v. */
  counts: [number, number]
}

/** The most arrows of a slice. */
export const MAX_ARROWS = 128 * 128

export class Arrows {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  readonly #pipeline: GPUComputePipeline
  readonly #uniform: GPUBuffer
  readonly #drawer: SegmentDrawer
  #lines: GPUBuffer | undefined
  #samples: GPUBuffer | undefined
  #count = 0

  constructor(device: GPUDevice, atlas: Atlas, format: GPUTextureFormat) {
    this.#device = device
    this.#atlas = atlas
    this.#pipeline = device.createComputePipeline({
      label: 'voxel arrows',
      layout: 'auto',
      compute: { module: flowModule(device), entryPoint: 'arrows' },
    })
    this.#uniform = device.createBuffer({
      label: 'voxel arrows',
      size: FLOW_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.#drawer = new SegmentDrawer(device, format)
  }

  /** The arrows of the last build. */
  get count(): number {
    return this.#count
  }

  /**
   * Makes the arrows of `grid` from the velocity `tables` at `level` (or coarser where a brick has
   * not arrived), their lengths by the speed over `range` (`log`).
   */
  build(
    tables: VelocityTables,
    level: number,
    grid: ArrowGrid,
    range: [number, number],
    log: boolean,
  ): void {
    const device = this.#device
    const n = Math.min(MAX_ARROWS, grid.counts[0] * grid.counts[1])
    for (const t of tables) t.syncKeeping(device, this.#atlas.axes[0], this.#atlas.axes[1])
    const lineBytes = Math.max(16, n * 6 * 16)
    if (!this.#lines || this.#lines.size < lineBytes) {
      this.#lines?.destroy()
      this.#samples?.destroy()
      this.#lines = device.createBuffer({
        label: 'voxel arrows',
        size: lineBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
      this.#samples = device.createBuffer({
        label: 'voxel arrows samples',
        size: Math.max(16, n * 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
    }
    const data = new ArrayBuffer(FLOW_BYTES)
    const u = new Uint32Array(data)
    const f = new Float32Array(data)
    u[0] = level
    u[3] = log ? 1 : 0
    f[5] = grid.spacingUm
    f[6] = range[0]
    f[7] = range[1]
    u[8] = grid.axis
    f[9] = grid.positionUm
    f[10] = grid.origin[0]
    f[11] = grid.origin[1]
    u[12] = grid.counts[0]
    u[13] = n > 0 ? Math.floor(n / Math.max(1, grid.counts[0])) : 0
    device.queue.writeBuffer(this.#uniform, 0, data)
    const samples = this.#samples
    const lines = this.#lines
    if (n > 0 && samples) {
      const encoder = device.createCommandEncoder({ label: 'voxel arrows' })
      const pass = encoder.beginComputePass()
      pass.setPipeline(this.#pipeline)
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: this.#pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.#uniform } },
            { binding: 2, resource: { buffer: lines } },
            { binding: 3, resource: { buffer: samples } },
          ],
        }),
      )
      pass.setBindGroup(
        1,
        velocityGroup(device, this.#atlas, this.#pipeline.getBindGroupLayout(1), tables),
      )
      pass.dispatchWorkgroups(Math.ceil(n / 64))
      pass.end()
      device.queue.submit([encoder.finish()])
    }
    this.#count = n
  }

  /** The velocity sampled at each arrow (x, y, z and 1, or zeros where there is none). */
  async samples(): Promise<Float32Array> {
    if (!this.#samples || this.#count === 0) return new Float32Array(0)
    return readBack(this.#device, this.#samples, this.#count * 16)
  }

  draw(pass: GPURenderPassEncoder, frame: FlowFrame): void {
    if (this.#lines) this.#drawer.draw(pass, this.#lines, this.#count * 6, frame)
  }

  /** The GPU memory of its buffers, bytes. */
  get bytes(): number {
    return (this.#lines?.size ?? 0) + (this.#samples?.size ?? 0)
  }

  destroy(): void {
    this.#uniform.destroy()
    this.#lines?.destroy()
    this.#samples?.destroy()
    this.#drawer.destroy()
  }
}
