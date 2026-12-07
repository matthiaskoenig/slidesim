// The volume of the 3D view on the GPU (shaders/resample.wgsl): a panel's nodal values resampled
// from the slicer's tetrahedra and coordinates (slice/gpu-slice.ts: f32 relative to the mesh's
// centre, on the device once per mesh) into a 3D texture over the mesh's box, by the rules of the
// CPU's reference (resample.ts). Two parts:
//
// - `VolumeGrid`, once per mesh and grid (all panels share it): the tetrahedron of each voxel, a
//   u32 per voxel (`OWNER_BYTES`), found by one thread per tetrahedron over the voxels in its box.
// - `VolumePass`, one per panel: its texture (`TEXEL_BYTES` per voxel), filled from a field by one
//   thread per voxel, which reads its tetrahedron and that one's coordinates and values (a gather:
//   no two threads write a voxel, the same bits every time).
//
// For the ray march (volume-draw.ts), which samples a pass's texture:
// - `texture`: r32float, `grid` texels (`gridFor`), texel `(i, j, k)` the value at the centre of
//   voxel `(i, j, k)` of the box `slicer.lowest` to `slicer.highest`:
//   `lowest + (i + 0.5, j + 0.5, k + 0.5) * (highest - lowest) / grid` um (texture coordinates 0
//   to 1 span the box). Raw values in the variable's units, not normalised: a change of the colour
//   range needs no new resampling. r32float rather than r16float: a narrow colour range far from
//   0 (4.95 to 5.05 mM) would be 25 steps of f16, and a compute shader cannot write r16float in
//   core WebGPU.
// - The values are nodal: a cell value is averaged to the vertices first (the spec settles it
//   for the volume, and the legend says so; average.ts `vertexAverage`).
// - A texel below `MISSING_BELOW` (resample.ts; -3e38 stored) is missing: outside the mesh, of a
//   tetrahedron with a missing vertex, or not filled yet (a pass's texture is missing everywhere
//   until its first `resample`). r32float is not filterable in core WebGPU: the ray march reads
//   texels with `textureLoad` and interpolates between them itself, leaving out the missing ones,
//   so the marker is never blended into a value.
// - Memory: `volumeBytes(grid, panels)`; within `VOLUME_BUDGET` with the ray march's
//   `TARGET_MARGIN` when the grid is `gridFor`'s for as many panels.
//
// Both are made by `create`, which resolves once their memory is there and rejects with the size
// asked for when the GPU has not enough (an out-of-memory error scope), what was made freed. A
// grid's `destroy` destroys its passes too; a destroyed pass refuses to resample.
import type { GpuSlicer } from '../slice/gpu-slice'
import code from './shaders/resample.wgsl?raw'
import { computePipeline, shaderModule } from '../gpu/compiled'

const WORKGROUP = 256
/** The bytes of the shader's `Params`. */
const PARAMS_BYTES = 48

type Pipeline = 'own' | 'clear' | 'fill'

/** A GPU resource `scoped` frees when what made it failed. */
interface Destroyable {
  destroy(): void
}

/**
 * The shader's pipelines on each device, compiled once for all its grids (a grid is made anew
 * whenever the panels in the volume mode change its size).
 */
const compiled = new WeakMap<GPUDevice, Record<Pipeline, GPUComputePipeline>>()

/** The pipelines of shaders/resample.wgsl on `device`. */
function pipelinesOf(device: GPUDevice): Record<Pipeline, GPUComputePipeline> {
  let pipelines = compiled.get(device)
  if (!pipelines) {
    const module = shaderModule(device, { label: 'volume', code })
    const pipeline = (entryPoint: Pipeline) =>
      computePipeline(device, {
        label: `volume ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    pipelines = { own: pipeline('own'), clear: pipeline('clear'), fill: pipeline('fill') }
    compiled.set(device, pipelines)
  }
  return pipelines
}

/**
 * Runs `make` in an out-of-memory and a validation error scope, both pushed and popped before
 * anything is awaited (so that the scopes of calls at the same time, and errors of other work,
 * never mix): its result; or, when it threw or the GPU raised an error, an error which says what
 * was asked for, after every resource `make` passed to `keep` was destroyed.
 */
async function scoped<T>(
  device: GPUDevice,
  what: string,
  make: (keep: <R extends Destroyable>(resource: R) => R) => T,
): Promise<T> {
  const kept: Destroyable[] = []
  const keep = <R extends Destroyable>(resource: R): R => {
    kept.push(resource)
    return resource
  }
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  let made: { value: T } | undefined
  let thrown: unknown
  try {
    made = { value: make(keep) }
  } catch (error) {
    thrown = error
  }
  // the inner scope first, both before the await
  const [invalid, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
  if (made && !invalid && !memory) return made.value
  for (const resource of kept) resource.destroy()
  if (memory) throw new Error(`not enough GPU memory for ${what}`)
  if (invalid) throw new Error(`${what}: ${invalid.message}`)
  throw thrown instanceof Error ? thrown : new Error(`${what}: ${String(thrown)}`)
}

const mib = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MiB`

/** The voxels of a grid over a mesh's box and the tetrahedron of each: what its panels share. */
export class VolumeGrid {
  readonly device: GPUDevice
  readonly grid: readonly [number, number, number]
  readonly voxels: number
  /** `[voxels]` u32: `~tet` of each voxel's tetrahedron, 0 for none. */
  readonly owner: GPUBuffer
  readonly params: GPUBuffer
  readonly coords: GPUBuffer
  readonly cells: GPUBuffer
  /** The tetrahedra. */
  readonly count: number
  /** The vertices: the values of a field. */
  readonly vertexCount: number
  /** The passes on the grid, destroyed with it. */
  readonly passes = new Set<VolumePass>()
  private readonly pipelines: Record<Pipeline, GPUComputePipeline>
  private destroyed = false

  private constructor(
    device: GPUDevice,
    slicer: GpuSlicer,
    grid: readonly [number, number, number],
    owner: GPUBuffer,
    params: GPUBuffer,
  ) {
    this.device = device
    this.grid = grid
    this.voxels = grid[0] * grid[1] * grid[2]
    this.owner = owner
    this.params = params
    // the slicer's tetrahedra (`[N]` vec4u) and coordinates, read rather than uploaded again
    this.cells = slicer.cells
    this.count = slicer.count
    this.coords = slicer.coords
    // the slicer's coordinates are `[V, 3]` f32 (16 bytes for none)
    this.vertexCount = Math.floor(slicer.coords.size / 12)
    this.pipelines = pipelinesOf(device)
  }

  /** The grid of `grid` voxels over the box of `slicer`'s mesh, its voxels' tetrahedra found. */
  static async create(
    device: GPUDevice,
    slicer: GpuSlicer,
    grid: [number, number, number],
  ): Promise<VolumeGrid> {
    const [nx, ny, nz] = grid
    if (![nx, ny, nz].every((n) => Number.isInteger(n) && n >= 1)) {
      throw new Error(`a volume of ${String(grid)} voxels`)
    }
    const voxels = nx * ny * nz
    return scoped(
      device,
      `the tetrahedra of ${grid.join(' x ')} voxels (${mib(4 * voxels)})`,
      (keep) => {
        const owner = keep(
          device.createBuffer({
            label: 'volume owner',
            size: 4 * voxels,
            // created zeros: no voxel has its tetrahedron yet
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          }),
        )
        const params = keep(
          device.createBuffer({
            label: 'volume params',
            size: PARAMS_BYTES,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          }),
        )
        const made = keep(new VolumeGrid(device, slicer, [nx, ny, nz], owner, params))
        made.own(slicer)
        return made
      },
    )
  }

  /** Whether `destroy()` was called. */
  get gone(): boolean {
    return this.destroyed
  }

  /** Writes the parameters and runs `own`. */
  private own(slicer: GpuSlicer): void {
    const [nx, ny, nz] = this.grid
    const params = new ArrayBuffer(PARAMS_BYTES)
    const words = new Uint32Array(params)
    const floats = new Float32Array(params)
    words.set([nx, ny, nz, this.count])
    for (let a = 0; a < 3; a++) {
      const lo = slicer.lowest[a] ?? 0
      const hi = slicer.highest[a] ?? 0
      floats[4 + a] = lo - (slicer.centre[a] ?? 0)
      floats[8 + a] = (hi - lo) / (this.grid[a] ?? 1)
    }
    words[7] = this.voxels
    this.device.queue.writeBuffer(this.params, 0, params)
    const encoder = this.device.createCommandEncoder({ label: 'volume owners' })
    const pass = encoder.beginComputePass({ label: 'volume owners' })
    const group = this.bind('own', [
      [0, this.params],
      [1, this.coords],
      [2, this.cells],
      [3, this.owner],
    ])
    this.dispatch(pass, 'own', group, this.count)
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /** The tetrahedron of each voxel read back (for checks): `[voxels]`, -1 for none. */
  async readOwners(): Promise<Int32Array> {
    if (this.destroyed) throw new Error('the volume grid was destroyed')
    const target = this.device.createBuffer({
      label: 'volume owners read',
      size: this.owner.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    const encoder = this.device.createCommandEncoder({ label: 'volume owners read' })
    encoder.copyBufferToBuffer(this.owner, 0, target, 0, this.owner.size)
    this.device.queue.submit([encoder.finish()])
    await target.mapAsync(GPUMapMode.READ)
    // `~tet`, back to `tet`; 0 (none) to -1
    const owners = Int32Array.from(new Uint32Array(target.getMappedRange()), (o) =>
      o === 0 ? -1 : ~o,
    )
    target.unmap()
    target.destroy()
    return owners
  }

  /** A bind group of `pipeline`'s layout: the buffers at their bindings, and `texture` at 5. */
  bind(pipeline: Pipeline, buffers: [number, GPUBuffer][], texture?: GPUTexture): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = buffers.map(([binding, buffer]) => ({
      binding,
      resource: { buffer },
    }))
    if (texture) entries.push({ binding: 5, resource: texture.createView() })
    return this.device.createBindGroup({
      label: `volume ${pipeline}`,
      layout: this.pipelines[pipeline].getBindGroupLayout(0),
      entries,
    })
  }

  /** Dispatches `pipeline` over `count` invocations (2D beyond 65535 workgroups). */
  dispatch(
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

  /** Frees the grid's buffers and destroys its passes. */
  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    for (const pass of [...this.passes]) pass.destroy()
    this.owner.destroy()
    this.params.destroy()
  }
}

/** The texture of a panel's values on a `VolumeGrid`. */
export class VolumePass {
  /** The field at the voxel centres (see above). */
  readonly texture: GPUTexture
  readonly volume: VolumeGrid
  /** The bind group of the fill of the last values buffer. */
  private fillGroup: { values: GPUBuffer; group: GPUBindGroup } | undefined
  private destroyed = false
  private filled = 0

  private constructor(volume: VolumeGrid, texture: GPUTexture) {
    this.volume = volume
    this.texture = texture
  }

  /** A texture of `volume`'s grid, missing everywhere until the first `resample`. */
  static async create(volume: VolumeGrid): Promise<VolumePass> {
    if (volume.gone) throw new Error('the volume grid was destroyed')
    const { device, grid, voxels } = volume
    return scoped(
      device,
      `a volume texture of ${grid.join(' x ')} voxels (${mib(4 * voxels)})`,
      (keep) => {
        const texture = keep(
          device.createTexture({
            label: 'volume',
            dimension: '3d',
            size: [...grid],
            format: 'r32float',
            usage:
              GPUTextureUsage.STORAGE_BINDING |
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.COPY_SRC,
          }),
        )
        const made = keep(new VolumePass(volume, texture))
        volume.passes.add(made)
        const encoder = device.createCommandEncoder({ label: 'volume clear' })
        const pass = encoder.beginComputePass({ label: 'volume clear' })
        volume.dispatch(pass, 'clear', volume.bind('clear', [[0, volume.params]], texture), voxels)
        pass.end()
        device.queue.submit([encoder.finish()])
        return made
      },
    )
  }

  /**
   * The field of `values` into `texture`; resolves when the GPU finished. `values`: `[V]` f32
   * nodal values, missing ones below `MISSING_BELOW` (a panel's `GpuSliceColours.inputs` of nodal
   * values, or of the cell values averaged to the vertices).
   */
  async resample(values: GPUBuffer): Promise<void> {
    if (this.destroyed) throw new Error('the volume pass was destroyed (or its grid)')
    const { volume } = this
    const needed = 4 * volume.vertexCount
    if (values.size < needed) {
      throw new Error(`${String(values.size)} bytes of nodal values, ${String(needed)} needed`)
    }
    if (this.fillGroup?.values !== values) {
      const buffers: [number, GPUBuffer][] = [
        [0, volume.params],
        [1, volume.coords],
        [2, volume.cells],
        [4, values],
        [6, volume.owner],
      ]
      this.fillGroup = { values, group: volume.bind('fill', buffers, this.texture) }
    }
    const { device } = volume
    const encoder = device.createCommandEncoder({ label: 'volume fill' })
    const pass = encoder.beginComputePass({ label: 'volume fill' })
    volume.dispatch(pass, 'fill', this.fillGroup.group, volume.voxels)
    pass.end()
    device.queue.submit([encoder.finish()])
    this.filled++
    await device.queue.onSubmittedWorkDone()
  }

  /**
   * The fills of `texture` submitted (`resample`): the same count, the same texels, for the work
   * submitted after it (the cloud at rest marched once for them: volume-draw.ts `march`).
   */
  get fills(): number {
    return this.filled
  }

  /** Whether `destroy()` was called (or its grid's). */
  get gone(): boolean {
    return this.destroyed
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    this.volume.passes.delete(this)
    this.texture.destroy()
  }
}
