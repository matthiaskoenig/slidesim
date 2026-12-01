// The slice of a tetrahedral mesh on the GPU (slice.wgsl): the tetrahedra and the facets of the
// tags stay on the device, a slice is a few dispatches, and the mesh and line passes draw its
// buffers with indirect draws (the counts never come back to the CPU). The coordinates are
// uploaded in f32 relative to the mesh's centre, so the points come out relative to the plane's
// centre, as the view (view.ts) wants them.
//
// The slots of the cut tetrahedra are allocated for `capacity` of them; a slice which needs more
// draws the first `capacity` and `fit()` tells, after the GPU is done, that the buffers grew and
// the slice ran again.
import type { FacetTag } from '../source/types'
import { planeAxes } from './slice'
import code from './slice.wgsl?raw'

/**
 * What a slice of a facet tag gives the line pass: segments `(2k, 2k + 1)` of `positions`, at
 * most `capacity` (one per facet).
 */
export interface GpuOutline {
  name: string
  positions: GPUBuffer
  capacity: number
  /** The indirect arguments of the line pass's draw: 6 vertices, one instance per segment. */
  args: GPUBuffer
}

/** The values the slice is coloured by: per point (P1) or per triangle (cell values). */
export type GpuSliceMode = 'nodal' | 'cells'

const WORKGROUP = 256
/** Bytes per slot: 4 points (vec2f), 4 samples (vec4u), 1 tetrahedron, 4 values, 6 indices. */
const SLOT_BYTES = 4 * 8 + 4 * 16 + 4 + 4 * 4 + 6 * 4
/** A value below which is missing (slice.wgsl `MISSING_BELOW`): what NaN is uploaded as. */
const MISSING = -3e38

interface Tag {
  name: string
  count: number
  params: GPUBuffer
  facets: GPUBuffer
  outline: GpuOutline
  group: GPUBindGroup
}

export class GpuSlicer {
  /** The mesh's centre, um: the coordinates on the GPU are relative to it. */
  readonly centre: [number, number, number]
  /** The in-plane points, vec2f, relative to the plane's centre. */
  positions!: GPUBuffer
  /** The triangles of the slots (fixed). */
  triangles!: GPUBuffer
  /** The normalised values, per point (`nodal`) or per triangle (`cells`). */
  values!: GPUBuffer
  /** The indirect arguments of the mesh pass's draw. */
  readonly args: GPUBuffer
  mode: GpuSliceMode = 'nodal'
  private capacity: number
  private readonly count: number
  private readonly coords: GPUBuffer
  private readonly cells: GPUBuffer
  private readonly inputs: GPUBuffer
  private readonly params: GPUBuffer
  private readonly gatherParams: GPUBuffer
  private readonly readback: GPUBuffer
  private samples!: GPUBuffer
  private tets!: GPUBuffer
  private readonly pipelines: Record<
    'slice' | 'finish' | 'nodal' | 'cells' | 'facets',
    GPUComputePipeline
  >
  private groups!: Record<'slice' | 'finish' | 'nodal' | 'cells', GPUBindGroup>
  private readonly tags: Tag[]
  private plane: { axis: 0 | 1 | 2; position: number } = { axis: 2, position: 0 }

  constructor(
    private readonly device: GPUDevice,
    vertices: Float64Array,
    cells: Uint32Array,
    facets: readonly FacetTag[],
    capacity?: number,
  ) {
    const V = vertices.length / 3
    this.count = cells.length / 4
    const lo = [Infinity, Infinity, Infinity]
    const hi = [-Infinity, -Infinity, -Infinity]
    for (let v = 0; v < V; v++) {
      for (let x = 0; x < 3; x++) {
        const c = vertices[3 * v + x] ?? 0
        lo[x] = Math.min(lo[x] ?? 0, c)
        hi[x] = Math.max(hi[x] ?? 0, c)
      }
    }
    this.centre = [0, 1, 2].map((x) => ((lo[x] ?? 0) + (hi[x] ?? 0)) / 2) as [
      number,
      number,
      number,
    ]
    const relative = new Float32Array(3 * V)
    for (let k = 0; k < relative.length; k++) {
      relative[k] = (vertices[k] ?? 0) - (this.centre[k % 3] ?? 0)
    }
    this.capacity = capacity ?? Math.max(4096, Math.ceil(8 * this.count ** (2 / 3)))
    this.coords = this.storage('slice coords', relative)
    this.cells = this.storage('slice cells', cells)
    this.inputs = this.device.createBuffer({
      label: 'slice inputs',
      size: 4 * Math.max(V, this.count, 1),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.params = this.uniform('slice params')
    this.gatherParams = this.uniform('slice gather params')
    this.args = device.createBuffer({
      label: 'slice draw args',
      size: 5 * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
    this.readback = device.createBuffer({
      label: 'slice slots',
      size: 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const module = device.createShaderModule({ label: 'slice', code })
    const pipeline = (entryPoint: string) =>
      device.createComputePipeline({
        label: `slice ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    this.pipelines = {
      slice: pipeline('slice_tets'),
      finish: pipeline('finish_slice'),
      nodal: pipeline('gather_nodal'),
      cells: pipeline('gather_cells'),
      facets: pipeline('cut_facets'),
    }
    this.allocate()
    this.tags = facets.map(({ name, vertices: triples }) => {
      const count = triples.length / 3
      const params = this.uniform(`slice ${name} params`)
      const buffer = this.storage(`slice ${name} facets`, triples)
      const outline: GpuOutline = {
        name,
        positions: device.createBuffer({
          label: `slice ${name} points`,
          size: Math.max(16 * count, 16),
          usage: GPUBufferUsage.STORAGE,
        }),
        capacity: count,
        args: device.createBuffer({
          label: `slice ${name} draw args`,
          size: 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        }),
      }
      const group = this.bind('facets', [
        [1, this.coords],
        [12, params],
        [13, buffer],
        [14, outline.args],
        [15, outline.positions],
      ])
      return { name, count, params, facets: buffer, outline, group }
    })
  }

  /** The cut of the facet tag `name`, or none. */
  outline(name: string): GpuOutline | undefined {
    return this.tags.find((tag) => tag.name === name)?.outline
  }

  /** The bytes this slicer holds on the device. */
  bytes(): number {
    let total =
      this.coords.size +
      this.cells.size +
      this.inputs.size +
      this.args.size +
      this.capacity * SLOT_BYTES
    for (const tag of this.tags) {
      total += tag.facets.size + tag.outline.positions.size + 16
    }
    return total
  }

  /** Slices at `x[axis] = position` um, with the values of the last `setNodal`/`setCells`. */
  slice(axis: 0 | 1 | 2, position: number): void {
    this.plane = { axis, position }
    const relative = position - this.centre[axis]
    const { queue } = this.device
    queue.writeBuffer(this.params, 0, params(axis, relative, this.count, this.capacity))
    queue.writeBuffer(this.args, 0, Uint32Array.of(0, 1, 0, 0, 0))
    for (const tag of this.tags) {
      queue.writeBuffer(tag.params, 0, params(axis, relative, tag.count, 0))
      queue.writeBuffer(tag.outline.args, 0, Uint32Array.of(6, 0, 0, 0))
    }
    const encoder = this.device.createCommandEncoder({ label: 'slice' })
    const pass = encoder.beginComputePass({ label: 'slice' })
    this.dispatch(pass, 'slice', this.groups.slice, this.count)
    pass.setPipeline(this.pipelines.finish)
    pass.setBindGroup(0, this.groups.finish)
    pass.dispatchWorkgroups(1)
    this.dispatch(pass, this.mode, this.groups[this.mode], this.capacity)
    for (const tag of this.tags) this.dispatch(pass, 'facets', tag.group, tag.count)
    pass.end()
    queue.submit([encoder.finish()])
  }

  /** Colours by the P1 values `nodal` (`[V]`) normalised to `range`. */
  setNodal(nodal: Float64Array, range: readonly [number, number]): void {
    this.gather('nodal', nodal, range)
  }

  /** Colours by the cell values `cells` (`[N]`, one per tetrahedron) normalised to `range`. */
  setCells(cells: Float64Array, range: readonly [number, number]): void {
    this.gather('cells', cells, range)
  }

  /**
   * Whether the last slice fitted; when it did not, the buffers grow, the slice runs again and
   * this resolves `false` (the mesh pass then needs the new buffers).
   */
  async fit(): Promise<boolean> {
    const encoder = this.device.createCommandEncoder({ label: 'slice slots' })
    encoder.copyBufferToBuffer(this.args, 16, this.readback, 0, 4)
    this.device.queue.submit([encoder.finish()])
    await this.readback.mapAsync(GPUMapMode.READ)
    const asked = new Uint32Array(this.readback.getMappedRange())[0] ?? 0
    this.readback.unmap()
    if (asked <= this.capacity) return true
    this.capacity = Math.ceil(1.5 * asked)
    this.release()
    this.allocate()
    this.slice(this.plane.axis, this.plane.position)
    return false
  }

  /**
   * The last slice read back (for checks, never for drawing): its slots, the points
   * (`[4 slots, 2]`, relative to the plane's centre), the values (per point, or per triangle in
   * the first `2 slots`) and the tetrahedron of each slot.
   */
  async read(): Promise<{
    slots: number
    points: Float32Array
    values: Float32Array
    tets: Uint32Array
  }> {
    const vertices = new Uint32Array(await this.copyOut(this.args, 0, 4))[0] ?? 0
    const count = Math.min(Math.floor(vertices / 6), this.capacity)
    const [points, values, tets] = await Promise.all([
      this.copyOut(this.positions, 0, 32 * count),
      this.copyOut(this.values, 0, 16 * count),
      this.copyOut(this.tets, 0, 4 * count),
    ])
    return {
      slots: count,
      points: new Float32Array(points),
      values: new Float32Array(values),
      tets: new Uint32Array(tets),
    }
  }

  private async copyOut(source: GPUBuffer, offset: number, bytes: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(bytes / 4) * 4)
    const target = this.device.createBuffer({
      label: 'slice read',
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const encoder = this.device.createCommandEncoder({ label: 'slice read' })
    encoder.copyBufferToBuffer(source, offset, target, 0, size)
    this.device.queue.submit([encoder.finish()])
    await target.mapAsync(GPUMapMode.READ)
    const out = target.getMappedRange().slice(0)
    target.destroy()
    return out
  }

  destroy(): void {
    this.release()
    for (const buffer of [
      this.coords,
      this.cells,
      this.inputs,
      this.params,
      this.gatherParams,
      this.args,
      this.readback,
    ]) {
      buffer.destroy()
    }
    for (const tag of this.tags) {
      for (const buffer of [tag.params, tag.facets, tag.outline.positions, tag.outline.args]) {
        buffer.destroy()
      }
    }
  }

  private gather(mode: GpuSliceMode, data: Float64Array, range: readonly [number, number]): void {
    const values = new Float32Array(data.length)
    for (let k = 0; k < data.length; k++) {
      const v = data[k] ?? NaN
      values[k] = Number.isFinite(v) ? v : MISSING
    }
    const { queue } = this.device
    queue.writeBuffer(this.inputs, 0, values)
    const gp = new ArrayBuffer(16)
    new Float32Array(gp, 0, 2).set([range[0], range[1] - range[0]])
    new Uint32Array(gp, 8, 1)[0] = this.capacity
    queue.writeBuffer(this.gatherParams, 0, gp)
    this.mode = mode
    const encoder = this.device.createCommandEncoder({ label: 'slice values' })
    const pass = encoder.beginComputePass({ label: 'slice values' })
    this.dispatch(pass, mode, this.groups[mode], this.capacity)
    pass.end()
    queue.submit([encoder.finish()])
  }

  /** The buffers of `capacity` slots and their bind groups. */
  private allocate(): void {
    const slots = this.capacity
    // copied out only by `read`
    const make = (label: string, size: number) =>
      this.device.createBuffer({
        label,
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
    this.positions = make('slice points', 4 * 8 * slots)
    this.samples = make('slice samples', 4 * 16 * slots)
    this.tets = make('slice tets', 4 * slots)
    this.values = make('slice values', 4 * 4 * slots)
    const triangles = new Uint32Array(6 * slots)
    for (let s = 0; s < slots; s++) {
      triangles.set([4 * s, 4 * s + 1, 4 * s + 2, 4 * s, 4 * s + 2, 4 * s + 3], 6 * s)
    }
    this.triangles = this.storage('slice triangles', triangles)
    // the gather's slots follow (its range stays)
    this.device.queue.writeBuffer(this.gatherParams, 8, Uint32Array.of(slots))
    this.groups = {
      slice: this.bind('slice', [
        [0, this.params],
        [1, this.coords],
        [2, this.cells],
        [3, this.args],
        [4, this.positions],
        [5, this.samples],
        [6, this.tets],
      ]),
      finish: this.bind('finish', [
        [0, this.params],
        [3, this.args],
      ]),
      nodal: this.bind('nodal', [
        [3, this.args],
        [5, this.samples],
        [8, this.gatherParams],
        [9, this.inputs],
        [10, this.values],
      ]),
      cells: this.bind('cells', [
        [3, this.args],
        [6, this.tets],
        [8, this.gatherParams],
        [9, this.inputs],
        [10, this.values],
      ]),
    }
  }

  private release(): void {
    for (const buffer of [this.positions, this.samples, this.tets, this.values, this.triangles]) {
      buffer.destroy()
    }
  }

  private bind(
    pipeline: keyof GpuSlicer['pipelines'],
    entries: [number, GPUBuffer][],
  ): GPUBindGroup {
    return this.device.createBindGroup({
      label: `slice ${pipeline}`,
      layout: this.pipelines[pipeline].getBindGroupLayout(0),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    })
  }

  private dispatch(
    pass: GPUComputePassEncoder,
    pipeline: keyof GpuSlicer['pipelines'],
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

  private storage(label: string, data: Float32Array | Uint32Array): GPUBuffer {
    const buffer = this.device.createBuffer({
      label,
      size: Math.max(data.byteLength, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.device.queue.writeBuffer(buffer, 0, data as Float32Array<ArrayBuffer>)
    return buffer
  }

  private uniform(label: string): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }
}

/** The bytes of `SliceParams`. */
function params(axis: number, position: number, count: number, capacity: number): ArrayBuffer {
  const out = new ArrayBuffer(16)
  new Uint32Array(out).set([axis, 0, count, capacity])
  new Float32Array(out, 4, 1)[0] = position
  return out
}

/** The in-plane axes of `axis` (slice.ts): the plane's centre is the centre at these. */
export function planeCentre(
  centre: readonly [number, number, number],
  axis: 0 | 1 | 2,
): [number, number] {
  const [u, w] = planeAxes(axis)
  return [centre[u] ?? 0, centre[w] ?? 0]
}
