// The slice of a tetrahedral mesh on the GPU (slice.wgsl): the tetrahedra and the facets of the
// tags stay on the device, a slice is a few dispatches, and the mesh and line passes draw its
// buffers with indirect draws (the counts never come back to the CPU but for the fit below). The
// coordinates are uploaded in f32 relative to the mesh's centre, so the points come out relative
// to the plane's centre, in the picture's coordinates (plane.ts: z upwards on x and y), as the
// view (view.ts) wants them.
//
// One slicer per mesh and device serves every panel (`shareSlicer`): the mesh, the slots of the
// cut tetrahedra, the edges of the cut and the cut of the facet tags are on the GPU once. Each
// panel colours the slots by its own values (`GpuSliceColours`: its inputs, range and values).
//
// The slots are allocated for `capacity` cut tetrahedra. `sliceTo` slices and reads back how many
// were asked for; when they did not fit, the buffers grow (`version` changes: the passes bind the
// new ones) and the slice runs again, so a slice settled is never a truncated one.
import type { FacetTag, Mesh } from '../source/types'
import { toPicture, type Axis, type SlicePlane } from './plane'
import { planeAxes, planeRule } from './slice'
import code from './slice.wgsl?raw'
import { computePipeline, shaderModule } from '../gpu/compiled'

/**
 * Segments `(2k, 2k + 1)` of `positions` which the line pass draws, at most `capacity`, as many
 * as the indirect arguments `args` (`[6, segments, 0, 0]`) say.
 */
export interface GpuSegments {
  positions: GPUBuffer
  capacity: number
  args: GPUBuffer
}

/**
 * The edges of a cut: segments with the smaller and the larger size of the cuts on their sides
 * (`[k, 2]` f32 um, 4 area / perimeter; one cut: its size twice), by which the line pass fades
 * those of cuts small on the screen.
 */
export interface GpuEdges extends GpuSegments {
  sizes: GPUBuffer
}

/** The cut of a facet tag. */
export interface GpuOutline extends GpuSegments {
  name: string
}

/** The values the slice is coloured by: per point (P1) or per triangle (cell values). */
export type GpuSliceMode = 'nodal' | 'cells'

const WORKGROUP = 256
/** Bytes per slot: 4 points (vec2f), 4 samples (vec4u), 1 tetrahedron, 6 indices. */
const SLOT_BYTES = 4 * 8 + 4 * 16 + 4 + 6 * 4
/**
 * The bytes of the edges per slot: 4 segments of 2 vec2f and their 2 sizes, their hash entries
 * and the segment of each.
 */
const EDGE_BYTES = 4 * 16 + 4 * 8 + 2 * 8 * 4
/** A value below which is missing (slice.wgsl `MISSING_BELOW`): what NaN is uploaded as. */
const MISSING = -3e38

/** The values as the GPU takes them: f32, NaN or infinite as `MISSING`. */
export function sliceInputs(data: Float64Array): Float32Array<ArrayBuffer> {
  const values = new Float32Array(data.length)
  for (let k = 0; k < data.length; k++) {
    const v = data[k] ?? NaN
    values[k] = Number.isFinite(v) ? v : MISSING
  }
  return values
}

type Pipeline =
  'slice' | 'finish' | 'edges' | 'edgeSizes' | 'nodal' | 'cells' | 'facetKeys' | 'facetEmit'

interface Tag {
  name: string
  count: number
  params: GPUBuffer
  facets: GPUBuffer
  table: GPUBuffer
  outline: GpuOutline
  keys: GPUBindGroup
  emit: GPUBindGroup
}

/** The smallest power of two at least `n` (and 2). */
function pow2(n: number): number {
  return 2 ** Math.ceil(Math.log2(Math.max(n, 2)))
}

export class GpuSlicer {
  /** The mesh's centre, um: the coordinates on the GPU are relative to it. */
  readonly centre: [number, number, number]
  /** The mesh's lowest and highest coordinate on each axis, um (the plane's rule, slice.ts). */
  readonly lowest: [number, number, number]
  readonly highest: [number, number, number]
  /** The in-plane points, vec2f, relative to the plane's centre. */
  positions!: GPUBuffer
  /** The triangles of the slots (fixed). */
  triangles!: GPUBuffer
  /** The indirect arguments of the mesh pass's draw. */
  readonly args: GPUBuffer
  /** The edges of the cut, each once, with their sizes. */
  edges!: GpuEdges
  /** `(2k, 2k + 1)` for every segment of a cut: the line pass's segments of the buffers above. */
  identity!: GPUBuffer
  /** Grows by one whenever the buffers above are new ones: the passes bind them again. */
  version = 0
  /** Grows by one on every slice dispatched: the values gathered before are stale. */
  generation = 0
  /** The slots of the plane settled last (`sliceTo`): 0 when it cuts nothing. */
  slots = 0
  /** The slots the buffers hold. */
  capacity: number
  readonly device: GPUDevice
  readonly pipelines: Record<Pipeline, GPUComputePipeline>
  samples!: GPUBuffer
  tets!: GPUBuffer
  /**
   * The vertices, `[V, 3]` f32 relative to `centre`: what the slice cuts, and what the 3D view's
   * surface is drawn from.
   */
  readonly coords: GPUBuffer
  /** The tetrahedra of the mesh. */
  readonly count: number
  /** `[N]` vec4u, the vertices of each tetrahedron: what the iso-surfaces and the volume read. */
  readonly cells: GPUBuffer
  private readonly params: GPUBuffer
  private readonly readback: GPUBuffer
  private readonly edgeArgs: GPUBuffer
  private edgeTable!: GPUBuffer
  /** Per entry of the edge table: the segment drawn for it. */
  private entryLines!: GPUBuffer
  private groups!: Record<'slice' | 'finish' | 'edges' | 'edgeSizes', GPUBindGroup>
  private readonly tags: Tag[]
  /** The plane of the last dispatch. */
  private plane: SlicePlane = { axis: 2, position: 0 }
  /** The plane `sliceTo` was asked for last, and the one it settled (of `generation` then). */
  private wanted: SlicePlane | undefined
  private settled: SlicePlane | undefined
  private settledGeneration = -1
  private running: Promise<number> | undefined
  /** Told when a plane settled while a newer one waits: it is drawable until the next frame. */
  private readonly settledListeners = new Set<() => void>()
  private destroyed = false

  constructor(
    device: GPUDevice,
    vertices: Float64Array,
    cells: Uint32Array,
    facets: readonly FacetTag[],
    capacity?: number,
  ) {
    this.device = device
    live.add(this)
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
    this.lowest = [lo[0] ?? 0, lo[1] ?? 0, lo[2] ?? 0]
    this.highest = [hi[0] ?? 0, hi[1] ?? 0, hi[2] ?? 0]
    const relative = new Float32Array(3 * V)
    for (let k = 0; k < relative.length; k++) {
      relative[k] = (vertices[k] ?? 0) - (this.centre[k % 3] ?? 0)
    }
    this.capacity = capacity ?? Math.max(4096, Math.ceil(8 * this.count ** (2 / 3)))
    this.coords = this.storage('slice coords', relative)
    this.cells = this.storage('slice cells', cells)
    this.params = this.uniform('slice params', 32)
    this.args = device.createBuffer({
      label: 'slice draw args',
      size: 5 * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
    this.edgeArgs = this.lineArgs('slice edges draw args')
    this.readback = device.createBuffer({
      label: 'slice slots',
      size: 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const module = shaderModule(device, { label: 'slice', code })
    const pipeline = (entryPoint: string) =>
      computePipeline(device, {
        label: `slice ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    this.pipelines = {
      slice: pipeline('slice_tets'),
      finish: pipeline('finish_slice'),
      edges: pipeline('slice_edges'),
      edgeSizes: pipeline('slice_edge_sizes'),
      nodal: pipeline('gather_nodal'),
      cells: pipeline('gather_cells'),
      facetKeys: pipeline('facet_keys'),
      facetEmit: pipeline('facet_emit'),
    }
    this.tags = facets.map(({ name, vertices: triples }) => {
      const count = triples.length / 3
      const params = this.uniform(`slice ${name} params`, 32)
      const buffer = this.storage(`slice ${name} facets`, triples)
      // a facet gives a crossing or, in the plane, its three edges: 3 entries of 3 u32 at most,
      // in a table twice as large
      const table = device.createBuffer({
        label: `slice ${name} table`,
        size: 12 * pow2(6 * count),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      const outline: GpuOutline = {
        name,
        positions: device.createBuffer({
          label: `slice ${name} points`,
          size: Math.max(16 * 3 * count, 16),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        }),
        capacity: 3 * count,
        args: this.lineArgs(`slice ${name} draw args`),
      }
      const keys: [number, GPUBuffer][] = [
        [1, this.coords],
        [12, params],
        [13, buffer],
        [16, table],
      ]
      return {
        name,
        count,
        params,
        facets: buffer,
        table,
        outline,
        keys: this.bind('facetKeys', keys),
        emit: this.bind('facetEmit', [...keys, [14, outline.args], [15, outline.positions]]),
      }
    })
    this.allocate()
  }

  /** The cut of the facet tag `name`, or none. */
  outline(name: string): GpuOutline | undefined {
    return this.tags.find((tag) => tag.name === name)?.outline
  }

  /** The bytes this slicer holds on the device (the panels' colours apart). */
  bytes(): number {
    let total =
      this.coords.size +
      this.cells.size +
      this.args.size +
      this.capacity * (SLOT_BYTES + EDGE_BYTES) +
      this.identity.size
    for (const tag of this.tags) {
      total += tag.facets.size + tag.table.size + tag.outline.positions.size + 16
    }
    return total
  }

  /** Whether the slice settled at `plane` and no other is under way. */
  isAt(plane: SlicePlane): boolean {
    return !this.running && samePlane(this.drawable(), plane)
  }

  /**
   * The plane whose fitted slice the buffers hold (none while a slice of another is dispatched
   * and not read back): what a frame may draw while a newer plane is under way.
   */
  drawable(): SlicePlane | undefined {
    return this.settledGeneration === this.generation ? this.settled : undefined
  }

  /** Calls `fn` when a plane settled while a newer one waits; returns its removal. */
  onSettled(fn: () => void): () => void {
    this.settledListeners.add(fn)
    return () => this.settledListeners.delete(fn)
  }

  /**
   * Slices at `plane` and resolves, once the slice fitted (the buffers grown and the slice made
   * again when it did not), to its slots. A call while one is under way takes its place: both
   * resolve once the last plane asked for has settled; the planes between that fitted are drawable
   * for a frame each (`onSettled`), so that a long drag on a slow device shows where it is.
   */
  sliceTo(plane: SlicePlane): Promise<number> {
    if (!samePlane(this.wanted, plane)) this.wanted = { axis: plane.axis, position: plane.position }
    this.running ??= this.settle().finally(() => {
      this.running = undefined
    })
    return this.running
  }

  private async settle(): Promise<number> {
    for (;;) {
      if (this.gone()) return 0
      const plane = this.wanted ?? this.plane
      this.slice(plane.axis, plane.position)
      const asked = await this.asked()
      if (this.gone()) return 0
      if (asked > this.capacity) {
        this.grow(asked)
        continue
      }
      this.settled = plane
      this.settledGeneration = this.generation
      this.slots = asked
      if (samePlane(this.wanted, plane)) return asked
      // a newer plane waits: the frames of the panels show this one before it is sliced (their
      // animation frames were asked for first, so they run before this one's)
      for (const fn of this.settledListeners) fn()
      await new Promise((done) => {
        requestAnimationFrame(() => {
          done(undefined)
        })
      })
    }
  }

  /** Whether `destroy()` was called (a method: read again after an await). */
  private gone(): boolean {
    return this.destroyed
  }

  /** Dispatches the slice at `x[axis] = position` um (`sliceTo` waits for it to fit). */
  slice(axis: Axis, position: number): void {
    this.plane = { axis, position }
    this.generation++
    const relative = position - this.centre[axis]
    const rule = planeRule(this.lowest[axis], this.highest[axis], position)
    const mirror = rule.mirror ? 1 : 0
    const { queue } = this.device
    queue.writeBuffer(
      this.params,
      0,
      params(axis, relative, this.count, this.capacity, mirror, this.edgeTable.size / 4, rule.tol),
    )
    queue.writeBuffer(this.args, 0, Uint32Array.of(0, 1, 0, 0, 0))
    queue.writeBuffer(this.edgeArgs, 0, Uint32Array.of(6, 0, 0, 0))
    for (const tag of this.tags) {
      queue.writeBuffer(
        tag.params,
        0,
        params(axis, relative, tag.count, 0, mirror, tag.table.size / 12, rule.tol),
      )
      queue.writeBuffer(tag.outline.args, 0, Uint32Array.of(6, 0, 0, 0))
    }
    const encoder = this.device.createCommandEncoder({ label: 'slice' })
    encoder.clearBuffer(this.edgeTable)
    for (const tag of this.tags) encoder.clearBuffer(tag.table)
    const pass = encoder.beginComputePass({ label: 'slice' })
    this.dispatch(pass, 'slice', this.groups.slice, this.count)
    pass.setPipeline(this.pipelines.finish)
    pass.setBindGroup(0, this.groups.finish)
    pass.dispatchWorkgroups(1)
    this.dispatch(pass, 'edges', this.groups.edges, this.capacity)
    this.dispatch(pass, 'edgeSizes', this.groups.edgeSizes, this.capacity)
    for (const tag of this.tags) {
      this.dispatch(pass, 'facetKeys', tag.keys, tag.count)
      this.dispatch(pass, 'facetEmit', tag.emit, tag.count)
    }
    pass.end()
    queue.submit([encoder.finish()])
  }

  /**
   * Whether the last slice fitted; when it did not, the buffers grow, the slice runs again and
   * this resolves `false` (the passes then bind the new buffers).
   */
  async fit(): Promise<boolean> {
    const asked = await this.asked()
    if (asked <= this.capacity) return true
    this.grow(asked)
    this.slice(this.plane.axis, this.plane.position)
    return false
  }

  /** Colours of a panel: its values gathered at the slots. */
  colours(): GpuSliceColours {
    return new GpuSliceColours(this)
  }

  /**
   * The last slice read back (for checks, never for drawing): its slots, the points
   * (`[4 slots, 2]`, relative to the plane's centre), the values of `colours` (per point, or per
   * triangle in the first `2 slots`) and the tetrahedron of each slot.
   */
  async read(colours?: GpuSliceColours): Promise<{
    slots: number
    points: Float32Array
    values: Float32Array
    tets: Uint32Array
  }> {
    const vertices = new Uint32Array(await this.copyOut(this.args, 0, 4))[0] ?? 0
    const count = Math.min(Math.floor(vertices / 6), this.capacity)
    const [points, values, tets] = await Promise.all([
      this.copyOut(this.positions, 0, 32 * count),
      colours ? this.copyOut(colours.values, 0, 16 * count) : Promise.resolve(new ArrayBuffer(0)),
      this.copyOut(this.tets, 0, 4 * count),
    ])
    // a read of nothing reads a word
    return {
      slots: count,
      points: new Float32Array(points, 0, 8 * count),
      values: new Float32Array(values, 0, colours ? 4 * count : 0),
      tets: new Uint32Array(tets, 0, count),
    }
  }

  /**
   * The sizes of the edges of the last slice read back: `[k, 2]` the smaller and the larger of
   * their cuts, um, in the order of `edges`.
   */
  async readEdgeSizes(): Promise<Float32Array> {
    const k = new Uint32Array(await this.copyOut(this.edges.args, 4, 4))[0] ?? 0
    return new Float32Array(await this.copyOut(this.edges.sizes, 0, 8 * k)).slice(0, 2 * k)
  }

  /** The segments of `segments` read back: `[k, 4]`, relative to the plane's centre. */
  async readSegments(segments: GpuSegments): Promise<Float32Array> {
    const k = new Uint32Array(await this.copyOut(segments.args, 4, 4))[0] ?? 0
    return new Float32Array(await this.copyOut(segments.positions, 0, 16 * k)).slice(0, 4 * k)
  }

  destroy(): void {
    this.destroyed = true
    live.delete(this)
    this.release()
    for (const buffer of [
      this.coords,
      this.cells,
      this.params,
      this.args,
      this.edgeArgs,
      this.readback,
    ]) {
      buffer.destroy()
    }
    for (const tag of this.tags) {
      for (const buffer of [
        tag.params,
        tag.facets,
        tag.table,
        tag.outline.positions,
        tag.outline.args,
      ]) {
        buffer.destroy()
      }
    }
  }

  /** A bind group of `pipeline`'s layout. */
  bind(pipeline: Pipeline, entries: [number, GPUBuffer][]): GPUBindGroup {
    return this.device.createBindGroup({
      label: `slice ${pipeline}`,
      layout: this.pipelines[pipeline].getBindGroupLayout(0),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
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

  /** A uniform buffer of `size` bytes. */
  uniform(label: string, size: number): GPUBuffer {
    return this.device.createBuffer({
      label,
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  /** The slots the last slice asked for, read back. */
  private async asked(): Promise<number> {
    const encoder = this.device.createCommandEncoder({ label: 'slice slots' })
    encoder.copyBufferToBuffer(this.args, 16, this.readback, 0, 4)
    this.device.queue.submit([encoder.finish()])
    await this.readback.mapAsync(GPUMapMode.READ)
    const asked = new Uint32Array(this.readback.getMappedRange())[0] ?? 0
    this.readback.unmap()
    return asked
  }

  private grow(asked: number): void {
    this.capacity = Math.ceil(1.5 * asked)
    this.release()
    this.allocate()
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
    const triangles = new Uint32Array(6 * slots)
    for (let s = 0; s < slots; s++) {
      triangles.set([4 * s, 4 * s + 1, 4 * s + 2, 4 * s, 4 * s + 2, 4 * s + 3], 6 * s)
    }
    this.triangles = this.storage('slice triangles', triangles)
    // a slot's cut has 4 edges at most; each in a table twice as large as there are
    this.edges = {
      positions: make('slice edges', 4 * 16 * slots),
      capacity: 4 * slots,
      args: this.edgeArgs,
      sizes: make('slice edge sizes', 4 * 8 * slots),
    }
    this.edgeTable = this.device.createBuffer({
      label: 'slice edge table',
      size: 4 * pow2(8 * slots),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.entryLines = make('slice edge table segments', this.edgeTable.size)
    // the most segments of a cut: the edges, or the cut of the largest tag
    const most = Math.max(4 * slots, ...this.tags.map((tag) => tag.outline.capacity))
    const identity = new Uint32Array(2 * most)
    for (let k = 0; k < identity.length; k++) identity[k] = k
    this.identity = this.storage('slice segments', identity)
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
      edges: this.bind('edges', [
        [0, this.params],
        [3, this.args],
        [4, this.positions],
        [5, this.samples],
        [14, this.edgeArgs],
        [15, this.edges.positions],
        [16, this.edgeTable],
        [17, this.edges.sizes],
        [18, this.entryLines],
      ]),
      edgeSizes: this.bind('edgeSizes', [
        [0, this.params],
        [3, this.args],
        [4, this.positions],
        [5, this.samples],
        [16, this.edgeTable],
        [17, this.edges.sizes],
        [18, this.entryLines],
      ]),
    }
    this.version++
  }

  private release(): void {
    for (const buffer of [
      this.positions,
      this.samples,
      this.tets,
      this.triangles,
      this.edges.positions,
      this.edges.sizes,
      this.edgeTable,
      this.entryLines,
      this.identity,
    ]) {
      buffer.destroy()
    }
  }

  private lineArgs(label: string): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: 16,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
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
}

/**
 * The colours of a panel on a slicer's slots: its values (per vertex, or per tetrahedron) on the
 * GPU, gathered at the slots of each new slice and after each new set of values or range.
 */
export class GpuSliceColours {
  /** The normalised values, per point (`nodal`) or per triangle (`cells`), of the slots. */
  values: GPUBuffer
  mode: GpuSliceMode = 'nodal'
  private readonly params: GPUBuffer
  private input: GPUBuffer | undefined
  private groups: Partial<Record<GpuSliceMode, GPUBindGroup>> = {}
  /** The slicer's version and generation the values are of; dirty: values or range changed. */
  private version = -1
  private generation = -1
  private dirty = true
  private range: [number, number] = [0, 1]

  constructor(private readonly slicer: GpuSlicer) {
    this.params = slicer.uniform('slice gather params', 16)
    this.values = this.make()
    this.version = slicer.version
  }

  /** A buffer of the values of the slicer's slots. */
  private make(): GPUBuffer {
    return this.slicer.device.createBuffer({
      label: 'slice values',
      size: 4 * 4 * this.slicer.capacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
  }

  /** The values (`[V]` nodal, or `[N]` one per tetrahedron), normalised to `range`. */
  set(mode: GpuSliceMode, data: Float64Array, range: readonly [number, number]): void {
    this.setInputs(mode, sliceInputs(data), range)
  }

  /** The values as `sliceInputs` makes them, normalised to `range`. */
  setInputs(mode: GpuSliceMode, values: Float32Array, range: readonly [number, number]): void {
    const { device } = this.slicer
    const bytes = Math.max(values.byteLength, 16)
    if (!this.input || this.input.size < bytes) {
      this.input?.destroy()
      this.input = device.createBuffer({
        label: 'slice inputs',
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      this.groups = {}
    }
    device.queue.writeBuffer(this.input, 0, values as Float32Array<ArrayBuffer>)
    this.mode = mode
    this.setRange(range)
  }

  /**
   * The values as set, per vertex or per tetrahedron (f32, missing below `MISSING`): the 3D
   * view's surface reads them as they are. A new buffer after a set of more values.
   */
  get inputs(): GPUBuffer | undefined {
    return this.input
  }

  /** The range the values are normalised to. */
  setRange(range: readonly [number, number]): void {
    this.range = [range[0], range[1]]
    this.dirty = true
  }

  /** Whether the values on the GPU lag behind the slice, the values set or the range. */
  get stale(): boolean {
    return (
      this.dirty ||
      this.version !== this.slicer.version ||
      this.generation !== this.slicer.generation
    )
  }

  /**
   * Gathers the values at the slots into `values` in `encoder`, when they are stale; whether
   * `values` is a new buffer (the slicer grew: the mesh pass binds it again).
   */
  encode(encoder: GPUCommandEncoder): boolean {
    const grew = this.version !== this.slicer.version
    if (grew) this.allocate()
    if (!this.stale || !this.input) return grew
    const { slicer } = this
    const gp = new ArrayBuffer(16)
    new Float32Array(gp, 0, 2).set([this.range[0], this.range[1] - this.range[0]])
    new Uint32Array(gp, 8, 1)[0] = slicer.capacity
    slicer.device.queue.writeBuffer(this.params, 0, gp)
    const nodal = this.mode === 'nodal'
    const group = (this.groups[this.mode] ??= slicer.bind(this.mode, [
      [3, slicer.args],
      nodal ? [5, slicer.samples] : [6, slicer.tets],
      [8, this.params],
      [9, this.input],
      [10, this.values],
    ]))
    const pass = encoder.beginComputePass({ label: 'slice values' })
    slicer.dispatch(pass, this.mode, group, slicer.capacity)
    pass.end()
    this.dirty = false
    this.generation = slicer.generation
    return grew
  }

  /** Gathers now, in a submission of its own (`encode` does it within a frame). */
  gather(): void {
    const encoder = this.slicer.device.createCommandEncoder({ label: 'slice values' })
    this.encode(encoder)
    this.slicer.device.queue.submit([encoder.finish()])
  }

  destroy(): void {
    this.values.destroy()
    this.input?.destroy()
    this.params.destroy()
  }

  private allocate(): void {
    this.values.destroy()
    this.values = this.make()
    this.groups = {}
    this.version = this.slicer.version
    this.dirty = true
  }
}

/** The slicers made and not destroyed. */
const live = new Set<GpuSlicer>()

/**
 * The slicers alive on the page, and the slots each holds: for the tests (the panels of a mesh
 * share one, which grows when a slice does not fit).
 */
export function liveSlicers(): { capacity: number; version: number }[] {
  return [...live].map((s) => ({ capacity: s.capacity, version: s.version }))
}

/** Whether `a` and `b` are the same plane. */
export function samePlane(a: SlicePlane | undefined, b: SlicePlane | undefined): boolean {
  return !!a && !!b && a.axis === b.axis && a.position === b.position
}

/** The slicers of the meshes on each device, shared by the renderers which draw them. */
const shared = new WeakMap<GPUDevice, Map<Mesh, { slicer: GpuSlicer; users: number }>>()

/** The slicer of `mesh` on `device`, for one more user, who calls `releaseSlicer` once done. */
export function shareSlicer(device: GPUDevice, mesh: Mesh): GpuSlicer {
  let meshes = shared.get(device)
  if (!meshes) shared.set(device, (meshes = new Map<Mesh, { slicer: GpuSlicer; users: number }>()))
  let entry = meshes.get(mesh)
  if (!entry) {
    entry = { slicer: new GpuSlicer(device, mesh.vertices, mesh.cells, mesh.facets), users: 0 }
    meshes.set(mesh, entry)
  }
  entry.users++
  return entry.slicer
}

/** A user is done with the slicer of `mesh` on `device`: the last one destroys it. */
export function releaseSlicer(device: GPUDevice, mesh: Mesh): void {
  const meshes = shared.get(device)
  const entry = meshes?.get(mesh)
  if (!meshes || !entry) return
  entry.users--
  if (entry.users > 0) return
  meshes.delete(mesh)
  entry.slicer.destroy()
}

/** The bytes of `SliceParams`. */
function params(
  axis: number,
  position: number,
  count: number,
  capacity: number,
  mirror: number,
  table: number,
  tol: number,
): ArrayBuffer {
  const out = new ArrayBuffer(32)
  new Uint32Array(out).set([axis, 0, count, capacity, mirror, table, 0, 0])
  new Float32Array(out, 4, 1)[0] = position
  new Float32Array(out, 24, 1)[0] = tol
  return out
}

/**
 * The centre of the picture of the slices on `axis` (plane.ts `toPicture`): the points on the GPU
 * are relative to it.
 */
export function planeCentre(
  centre: readonly [number, number, number],
  axis: 0 | 1 | 2,
): [number, number] {
  const [u, w] = planeAxes(axis)
  return toPicture([centre[u] ?? 0, centre[w] ?? 0], axis)
}
