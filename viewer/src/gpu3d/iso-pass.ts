// The iso-surfaces of the 3D view on the GPU (shaders/iso.wgsl): marching tetrahedra over the
// slicer's tetrahedra and coordinates (slice/gpu-slice.ts: f32 relative to the mesh's centre, on
// the device once per mesh), for up to `MAX_LEVELS` levels of a panel's nodal values in one
// pass. The triangles of all levels are appended to one vertex buffer, drawn with one indirect
// draw; the level of each vertex says its colour.
//
// For the renderer, which draws them:
// - `vertices`: 2 vec4f per vertex, 3 vertices per triangle (a triangle list, no index buffer):
//   `(x, y, z, level)`, the position in um relative to `slicer.centre` and the index of its level
//   in the `levels` of `extract` (as f32: 0, 1, ...), then `(nx, ny, nz, 0)`, the unit normal of
//   the field's gradient in its tetrahedron (towards the larger values; the same for the
//   triangles of a tetrahedron and level). Stride 32 bytes: a vertex buffer of two `float32x4`
//   attributes at offsets 0 and 16, or a storage buffer read by `vertex_index`.
// - `args`: the indirect arguments of `drawIndirect(args, 0)`, `[3 triangles, 1, 0, 0]`.
// - Each triangle is counterclockwise seen from the side of the larger values: with culling off,
//   `front_facing` says which side the camera sees.
// - `version` grows whenever `vertices` is a new buffer (the extraction outgrew it): bind it again.
//
// `extract` dispatches and reads back how many triangles were asked for; when they did not fit,
// the buffer grows (by half again) and the extraction runs again, so that an extraction settled
// is never a truncated one (as the slicer's `sliceTo`). Until it settled, the buffers hold a
// partial one: draw after `extract` resolved.
import type { GpuSlicer } from '../slice/gpu-slice'
import code from './shaders/iso.wgsl?raw'

/** The levels one extraction takes at most (a vec4f of the shader's parameters). */
export const MAX_LEVELS = 4

const WORKGROUP = 256
/** Bytes per triangle: 3 vertices of 2 vec4f. */
const TRIANGLE_BYTES = 3 * 2 * 16

interface Wanted {
  values: GPUBuffer
  levels: number[]
}

/** The tetrahedra of the slicer on the GPU (`[N]` vec4u) and their count. */
function tetrahedraOf(slicer: GpuSlicer): { cells: GPUBuffer; count: number } {
  // The slicer keeps them to itself; they are read here rather than uploaded a second time (16
  // bytes per tetrahedron).
  /* eslint-disable @typescript-eslint/dot-notation */
  return { cells: slicer['cells'], count: slicer['count'] }
  /* eslint-enable @typescript-eslint/dot-notation */
}

export class IsoPass {
  /** The vertices of the triangles of the last extraction (see above). */
  vertices!: GPUBuffer
  /**
   * The indirect arguments of the draw: `[vertices, 1, 0, 0]`, and the triangles asked for in
   * the fifth word.
   */
  readonly args: GPUBuffer
  /** Grows by one whenever `vertices` is a new buffer: the passes bind it again. */
  version = 0
  /** The triangles `vertices` holds. */
  capacity: number
  /** The triangles of the extraction settled last (`extract`), over all its levels. */
  triangles = 0
  /** The levels of the extraction settled last. */
  levels: readonly number[] = []
  private readonly device: GPUDevice
  private readonly coords: GPUBuffer
  private readonly cells: GPUBuffer
  private readonly count: number
  private readonly params: GPUBuffer
  private readonly readback: GPUBuffer
  private readonly pipelines: { iso: GPUComputePipeline; finish: GPUComputePipeline }
  private readonly finishGroup: GPUBindGroup
  /** The bind group of the last values and buffers bound. */
  private group: { values: GPUBuffer; version: number; group: GPUBindGroup } | undefined
  private wanted: Wanted | undefined
  private running: Promise<number> | undefined
  private destroyed = false

  /**
   * The iso-surfaces on `slicer`'s mesh, of `capacity` triangles at first (default: as many as
   * the slicer's estimate of a plane's cut, twice).
   */
  constructor(device: GPUDevice, slicer: GpuSlicer, capacity?: number) {
    this.device = device
    this.coords = slicer.coords
    const { cells, count } = tetrahedraOf(slicer)
    this.cells = cells
    this.count = count
    this.capacity = capacity ?? Math.max(4096, Math.ceil(16 * count ** (2 / 3)))
    this.params = device.createBuffer({
      label: 'iso params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.args = device.createBuffer({
      label: 'iso draw args',
      size: 5 * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
    this.readback = device.createBuffer({
      label: 'iso triangles asked',
      size: 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const module = device.createShaderModule({ label: 'iso', code })
    const pipeline = (entryPoint: string) =>
      device.createComputePipeline({
        label: `iso ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    this.pipelines = { iso: pipeline('iso_tets'), finish: pipeline('finish_iso') }
    this.finishGroup = device.createBindGroup({
      label: 'iso finish',
      layout: this.pipelines.finish.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 4, resource: { buffer: this.args } },
      ],
    })
    this.allocate()
  }

  /**
   * Extracts the iso-surfaces of the nodal values `values` (`[V]` f32 as the slicer takes them,
   * `GpuSliceColours.inputs`: missing values below its `MISSING`) at `levels` (1 to
   * `MAX_LEVELS`; none: nothing) and resolves, once they fitted, to their triangles over all
   * levels. A call while one is under way takes its place: both resolve once the last one asked
   * for has settled.
   */
  extract(values: GPUBuffer, levels: readonly number[]): Promise<number> {
    if (levels.length > MAX_LEVELS) {
      throw new Error(`${String(levels.length)} iso levels, at most ${String(MAX_LEVELS)}`)
    }
    this.wanted = { values, levels: [...levels] }
    this.running ??= this.settle().finally(() => {
      this.running = undefined
    })
    return this.running
  }

  private async settle(): Promise<number> {
    for (;;) {
      const wanted = this.wanted
      if (this.gone() || !wanted) return 0
      this.dispatch(wanted)
      const asked = await this.asked()
      if (this.gone()) return 0
      if (asked > this.capacity) {
        this.grow(asked)
        continue
      }
      this.triangles = asked
      this.levels = wanted.levels
      if (this.wanted === wanted) return asked
    }
  }

  /** Whether `destroy()` was called (a method: read again after an await). */
  private gone(): boolean {
    return this.destroyed
  }

  private dispatch({ values, levels }: Wanted): void {
    const { queue } = this.device
    const p = new ArrayBuffer(32)
    new Uint32Array(p, 0, 3).set([this.count, this.capacity, levels.length])
    new Float32Array(p, 16, 4).set(levels)
    queue.writeBuffer(this.params, 0, p)
    queue.writeBuffer(this.args, 0, Uint32Array.of(0, 1, 0, 0, 0))
    const encoder = this.device.createCommandEncoder({ label: 'iso' })
    const pass = encoder.beginComputePass({ label: 'iso' })
    const groups = levels.length > 0 ? Math.ceil(this.count / WORKGROUP) : 0
    if (groups > 0) {
      const x = Math.min(groups, 65535)
      pass.setPipeline(this.pipelines.iso)
      pass.setBindGroup(0, this.bindGroup(values))
      pass.dispatchWorkgroups(x, Math.ceil(groups / x))
    }
    pass.setPipeline(this.pipelines.finish)
    pass.setBindGroup(0, this.finishGroup)
    pass.dispatchWorkgroups(1)
    pass.end()
    queue.submit([encoder.finish()])
  }

  private bindGroup(values: GPUBuffer): GPUBindGroup {
    if (this.group?.values === values && this.group.version === this.version) {
      return this.group.group
    }
    const group = this.device.createBindGroup({
      label: 'iso',
      layout: this.pipelines.iso.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 1, resource: { buffer: this.coords } },
        { binding: 2, resource: { buffer: this.cells } },
        { binding: 3, resource: { buffer: values } },
        { binding: 4, resource: { buffer: this.args } },
        { binding: 5, resource: { buffer: this.vertices } },
      ],
    })
    this.group = { values, version: this.version, group }
    return group
  }

  /** The triangles the last extraction asked for, read back. */
  private async asked(): Promise<number> {
    const encoder = this.device.createCommandEncoder({ label: 'iso triangles asked' })
    encoder.copyBufferToBuffer(this.args, 16, this.readback, 0, 4)
    this.device.queue.submit([encoder.finish()])
    await this.readback.mapAsync(GPUMapMode.READ)
    const asked = new Uint32Array(this.readback.getMappedRange())[0] ?? 0
    this.readback.unmap()
    return asked
  }

  private grow(asked: number): void {
    this.capacity = Math.ceil(1.5 * asked)
    this.vertices.destroy()
    this.allocate()
  }

  private allocate(): void {
    this.vertices = this.device.createBuffer({
      label: 'iso vertices',
      size: TRIANGLE_BYTES * this.capacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC,
    })
    this.version++
  }

  /**
   * The vertices of the last extraction read back (for checks, never for drawing): `[3k, 8]`
   * as `vertices` holds them, `k` the triangles which fitted.
   */
  async read(): Promise<Float32Array> {
    const drawn = new Uint32Array(await this.copyOut(this.args, 0, 4))[0] ?? 0
    const bytes = 32 * Math.min(drawn, 3 * this.capacity)
    return new Float32Array(await this.copyOut(this.vertices, 0, bytes), 0, bytes / 4)
  }

  /**
   * The triangles of level `level` (its index in the levels of the last extraction) read back:
   * `[3k, 3]` xyz, um relative to the slicer's centre, in the order they were appended.
   */
  async readTriangles(level: number): Promise<Float32Array> {
    const all = await this.read()
    const out: number[] = []
    for (let k = 0; k < all.length; k += 8) {
      if (all[k + 3] === level) out.push(all[k] ?? NaN, all[k + 1] ?? NaN, all[k + 2] ?? NaN)
    }
    return Float32Array.from(out)
  }

  destroy(): void {
    this.destroyed = true
    for (const buffer of [this.vertices, this.args, this.params, this.readback]) buffer.destroy()
  }

  private async copyOut(source: GPUBuffer, offset: number, bytes: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(bytes / 4) * 4)
    const target = this.device.createBuffer({
      label: 'iso read',
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const encoder = this.device.createCommandEncoder({ label: 'iso read' })
    encoder.copyBufferToBuffer(source, offset, target, 0, size)
    this.device.queue.submit([encoder.finish()])
    await target.mapAsync(GPUMapMode.READ)
    const out = target.getMappedRange().slice(0)
    target.destroy()
    return out
  }
}
