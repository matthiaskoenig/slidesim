// The volume of the 3D view on the GPU (shaders/resample.wgsl): a panel's nodal values resampled
// from the slicer's tetrahedra and coordinates (slice/gpu-slice.ts: f32 relative to the mesh's
// centre, on the device once per mesh) into a 3D texture over the mesh's box, one thread per
// tetrahedron writing the voxels in its box, by the rules of the CPU's reference (resample.ts).
//
// For the ray march (Task 9), which samples it:
// - `texture`: r32float, `grid` texels (`gridFor`), texel `(i, j, k)` the value at the centre of
//   voxel `(i, j, k)` of the box `slicer.lowest` to `slicer.highest`: `lowest + (i + 0.5, j +
//   0.5, k + 0.5) * (highest - lowest) / grid` um (texture coordinates 0 to 1 span the box).
//   Raw values in the variable's units, not normalised: a change of the colour range needs no
//   new resampling. r32float rather than r16float: a narrow colour range far from 0 (4.95 to 5.05
//   mM) would be 25 steps of f16, and a compute shader cannot write r16float in core WebGPU.
// - A voxel below `MISSING_BELOW` (resample.ts; -3e38 stored) is missing: outside the mesh, or of
//   a tetrahedron with a missing vertex. r32float is not filterable in core WebGPU: the ray march
//   reads texels with `textureLoad` and interpolates between them itself, leaving out the missing
//   ones, so the missing marker is never blended into a value.
// - Memory: `volumeBytes(grid)` (the texture and the u32 tetrahedron of each voxel); within
//   `VOLUME_BUDGET` with the ray march's `TARGET_MARGIN` when the grid is `gridFor`'s.
//
// The voxels' tetrahedra are found once (the constructor's `own` and `blank` passes); `resample`
// writes the values of a field (`fill`), each owned voxel every time, and resolves when the GPU
// finished. The values are nodal: a cell value is averaged to the vertices first (the panel's).
import type { GpuSlicer } from '../slice/gpu-slice'
import code from './shaders/resample.wgsl?raw'

const WORKGROUP = 256
/** The bytes of the shader's `Params`. */
const PARAMS_BYTES = 48

type Pipeline = 'own' | 'blank' | 'fill'

/** The tetrahedra of the slicer on the GPU (`[N]` vec4u) and their count. */
function tetrahedraOf(slicer: GpuSlicer): { cells: GPUBuffer; count: number } {
  // The slicer keeps them to itself; they are read here rather than uploaded a second time (16
  // bytes per tetrahedron), as iso-pass.ts does.
  /* eslint-disable @typescript-eslint/dot-notation */
  return { cells: slicer['cells'], count: slicer['count'] }
  /* eslint-enable @typescript-eslint/dot-notation */
}

export class VolumePass {
  /** The field at the voxel centres (see above). */
  readonly texture: GPUTexture
  readonly grid: readonly [number, number, number]
  private readonly device: GPUDevice
  private readonly coords: GPUBuffer
  private readonly cells: GPUBuffer
  private readonly count: number
  /** `[voxels]` u32: `~tet` of each voxel's tetrahedron, 0 for none. */
  private readonly owner: GPUBuffer
  private readonly params: GPUBuffer
  private readonly pipelines: Record<Pipeline, GPUComputePipeline>
  /** The bind group of the `fill` pass of the last values buffer. */
  private fillGroup: { values: GPUBuffer; group: GPUBindGroup } | undefined

  /** The volume of `grid` voxels over the box of `slicer`'s mesh; finds the voxels' tetrahedra. */
  constructor(device: GPUDevice, slicer: GpuSlicer, grid: [number, number, number]) {
    const [nx, ny, nz] = grid
    if (![nx, ny, nz].every((n) => Number.isInteger(n) && n >= 1)) {
      throw new Error(`a volume of ${String(grid)} voxels`)
    }
    this.device = device
    this.grid = [nx, ny, nz]
    const { cells, count } = tetrahedraOf(slicer)
    this.cells = cells
    this.count = count
    this.coords = slicer.coords
    const voxels = nx * ny * nz
    this.texture = device.createTexture({
      label: 'volume',
      dimension: '3d',
      size: [nx, ny, nz],
      format: 'r32float',
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    })
    // created zeros: no voxel has its tetrahedron yet
    this.owner = device.createBuffer({
      label: 'volume owner',
      size: 4 * voxels,
      usage: GPUBufferUsage.STORAGE,
    })
    this.params = device.createBuffer({
      label: 'volume params',
      size: PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const params = new ArrayBuffer(PARAMS_BYTES)
    const words = new Uint32Array(params)
    const floats = new Float32Array(params)
    words.set([nx, ny, nz, count])
    for (let a = 0; a < 3; a++) {
      const lo = slicer.lowest[a] ?? 0
      const hi = slicer.highest[a] ?? 0
      floats[4 + a] = lo - (slicer.centre[a] ?? 0)
      floats[8 + a] = (hi - lo) / (grid[a] ?? 1)
    }
    words[7] = voxels
    device.queue.writeBuffer(this.params, 0, params)
    const module = device.createShaderModule({ label: 'volume', code })
    const pipeline = (entryPoint: Pipeline) =>
      device.createComputePipeline({
        label: `volume ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    this.pipelines = { own: pipeline('own'), blank: pipeline('blank'), fill: pipeline('fill') }
    const encoder = device.createCommandEncoder({ label: 'volume owners' })
    const pass = encoder.beginComputePass({ label: 'volume owners' })
    this.dispatch(
      pass,
      'own',
      this.bind('own', [
        [0, this.params],
        [1, this.coords],
        [2, this.cells],
        [3, this.owner],
      ]),
      count,
    )
    this.dispatch(
      pass,
      'blank',
      this.bind('blank', [
        [0, this.params],
        [3, this.owner],
      ]),
      voxels,
    )
    pass.end()
    device.queue.submit([encoder.finish()])
  }

  /**
   * The field of `values` (`[V]` f32 nodal values, missing ones below `MISSING_BELOW`: a panel's
   * `GpuSliceColours.inputs`) into `texture`; resolves when the GPU finished.
   */
  async resample(values: GPUBuffer): Promise<void> {
    if (this.fillGroup?.values !== values) {
      this.fillGroup = {
        values,
        group: this.bind('fill', [
          [0, this.params],
          [1, this.coords],
          [2, this.cells],
          [3, this.owner],
          [4, values],
        ]),
      }
    }
    const encoder = this.device.createCommandEncoder({ label: 'volume fill' })
    const pass = encoder.beginComputePass({ label: 'volume fill' })
    this.dispatch(pass, 'fill', this.fillGroup.group, this.count)
    pass.end()
    this.device.queue.submit([encoder.finish()])
    await this.device.queue.onSubmittedWorkDone()
  }

  destroy(): void {
    this.texture.destroy()
    this.owner.destroy()
    this.params.destroy()
  }

  /** A bind group of `pipeline`'s layout: the buffers at their bindings, and the texture at 5. */
  private bind(pipeline: Pipeline, buffers: [number, GPUBuffer][]): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = buffers.map(([binding, buffer]) => ({
      binding,
      resource: { buffer },
    }))
    if (pipeline !== 'own') entries.push({ binding: 5, resource: this.texture.createView() })
    return this.device.createBindGroup({
      label: `volume ${pipeline}`,
      layout: this.pipelines[pipeline].getBindGroupLayout(0),
      entries,
    })
  }

  /** Dispatches `pipeline` over `count` invocations (2D beyond 65535 workgroups). */
  private dispatch(
    pass: GPUComputePassEncoder,
    pipeline: Pipeline,
    group: GPUBindGroup,
    count: number,
  ): void {
    const groups = Math.ceil(count / WORKGROUP)
    if (groups === 0) return
    const x = Math.min(groups, 65535)
    pass.setPipeline(this.pipelines[pipeline])
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(x, Math.ceil(groups / x))
  }
}
