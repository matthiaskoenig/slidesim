// The iso-surfaces of the 3D view on the GPU (shaders/iso.wgsl): marching tetrahedra over the
// slicer's tetrahedra and coordinates (slice/gpu-slice.ts: f32 relative to the mesh's centre, on
// the device once per mesh), for up to `MAX_LEVELS` levels of a panel's nodal values in one
// pass. The triangles of all levels are appended to one vertex buffer, drawn with one indirect
// draw; the level of each vertex says its colour.
//
// For the renderer, which draws them:
// - `vertices`: a triangle list (no index buffer), 16 bytes per vertex (shaders/iso-vertex.wgsl,
//   exported as `ISO_VERTEX_WGSL` for the renderer's shader): the position, f32 x, y, z in um
//   relative to `slicer.centre`, then a u32 packing the index of its level in the `levels` of
//   `extract` (`iso_level`) and the unit normal of the field's gradient in its tetrahedron,
//   towards the larger values (`iso_normal`; the same for every triangle of a tetrahedron, at
//   any level). A vertex buffer of `float32x3` at 0 and `uint32` at 12, or a storage buffer of
//   `array<vec4u>` read by `vertex_index`.
// - `args`: the indirect arguments of `drawIndirect(args, 0)`, `[3 triangles, 1, 0, 0]`.
// - Each triangle is counterclockwise seen from the side of the larger values: with culling off,
//   `front_facing` says which side the camera sees.
// - `version` grows whenever `vertices` is a new buffer (the extraction outgrew it): bind it again.
// - `truncated`: the triangles asked for did not fit within the device's limits (`limit`); the
//   buffer holds those which did, drawable, and the panel should say that the surface is cut
//   short.
//
// `extract` dispatches and reads back how many triangles were asked for; when they did not fit,
// the buffer grows (by half again, up to the limit) and the extraction runs again, so that an
// extraction settled is complete unless `truncated`. Until it settled, the buffers hold a partial
// one: draw after `extract` resolved. A buffer grown far beyond what the extractions ask for (a
// crumpled field at one time) shrinks again: once `SHRINK_AFTER` extractions in a row asked for
// less than a quarter of it, to twice the last one's (never below the first capacity), and the
// last one runs again into it. A face lying on a level is drawn once (iso.ts): when an
// extraction meets such faces, a pass enters them in a table first and the extraction runs again;
// the next extractions do so at once as long as they meet some.
import type { GpuSlicer } from '../slice/gpu-slice'
import code from './shaders/iso.wgsl?raw'
import vertexCode from './shaders/iso-vertex.wgsl?raw'
import { computePipeline, shaderModule } from '../gpu/compiled'

/** The WGSL of a vertex of `IsoPass.vertices`: `iso_level` and `iso_normal` of its packed u32. */
export const ISO_VERTEX_WGSL = vertexCode

/** The levels one extraction takes at most (a vec4f of the shader's parameters). */
export const MAX_LEVELS = 4

const WORKGROUP = 256
/** Bytes per triangle: 3 vertices of 16 bytes. */
const TRIANGLE_BYTES = 3 * 16
/** The entries of the table of the faces on a level at first. */
const TABLE_ENTRIES = 4096
/** iso-vertex.wgsl `ISO_NORMAL_SCALE`. */
const NORMAL_SCALE = 8191
/** The extractions in a row which ask for less than a quarter of the buffer before it shrinks. */
const SHRINK_AFTER = 3

interface Wanted {
  values: GPUBuffer
  levels: number[]
}

/** The vertices of an extraction read back. */
export interface IsoVertices {
  /** `[3k, 3]` xyz um relative to the slicer's centre. */
  positions: Float32Array
  /** `[3k, 3]` the unit normals. */
  normals: Float32Array
  /** `[3k]` the index of each vertex's level. */
  levels: Uint8Array
}

/** The smallest power of two at least `n` (and 2). */
function pow2(n: number): number {
  return 2 ** Math.ceil(Math.log2(Math.max(n, 2)))
}

/** The largest power of two at most `n` (and 2). */
function floorPow2(n: number): number {
  return 2 ** Math.floor(Math.log2(Math.max(n, 2)))
}

/** The level index of a packed vertex (iso-vertex.wgsl `iso_level`). */
export function isoLevel(packed: number): number {
  return packed >>> 28
}

/** The unit normal of a packed vertex (iso-vertex.wgsl `iso_normal`). */
export function isoNormal(packed: number): [number, number, number] {
  const ex = (packed & 0x3fff) / NORMAL_SCALE - 1
  const ey = ((packed >>> 14) & 0x3fff) / NORMAL_SCALE - 1
  let [x, y] = [ex, ey]
  const z = 1 - Math.abs(ex) - Math.abs(ey)
  if (z < 0) {
    x = (1 - Math.abs(ey)) * (ex >= 0 ? 1 : -1)
    y = (1 - Math.abs(ex)) * (ey >= 0 ? 1 : -1)
  }
  const length = Math.hypot(x, y, z)
  return [x / length, y / length, z / length]
}

/** The most bytes the iso-surfaces' buffers grow to: the default device's, whatever it allows. */
export const ISO_BUFFER_BYTES = 128 * 1024 ** 2

/**
 * The bytes the iso-surfaces' buffers grow to on a device of `limits`: `ISO_BUFFER_BYTES` at
 * most, not the device's largest buffer (4 GiB on an integrated GPU that shares its memory with
 * the voxel viewer's atlas, since the device asks for the adapter's largest buffers).
 */
export function isoBufferBytes(
  limits: Pick<GPUSupportedLimits, 'maxBufferSize' | 'maxStorageBufferBindingSize'>,
): number {
  return Math.min(ISO_BUFFER_BYTES, limits.maxStorageBufferBindingSize, limits.maxBufferSize)
}

export class IsoPass {
  /** The vertices of the triangles of the last extraction (see above). */
  vertices!: GPUBuffer
  /**
   * The indirect arguments of the draw: `[vertices, 1, 0, 0]`, then the triangles asked for and
   * the tetrahedra of a face on a level met (`iso_tets`).
   */
  readonly args: GPUBuffer
  /** Grows by one whenever `vertices` is a new buffer: the passes bind it again. */
  version = 0
  /** The triangles `vertices` holds. */
  capacity: number
  /** The triangles `vertices` holds at first: it never shrinks below. */
  private readonly base: number
  /** The extractions settled in a row which asked for less than a quarter of `capacity`. */
  private small = 0
  /** The most triangles `vertices` may hold: the device's limits on a buffer. */
  limit: number
  /**
   * The most entries the table of the faces on a level may have (a power of two): the device's
   * limits on a buffer. A table which cannot grow as far as an extraction's faces ask (half
   * full at most) stays at it: the faces it misses are drawn by each of their tetrahedra, twice
   * in the same place, which looks the same. It comes down to the table there is when the device
   * has not the memory for a larger one.
   */
  tableLimit: number
  /** The triangles of the extraction settled last (`extract`) which the buffer holds. */
  triangles = 0
  /** The triangles the extraction settled last asked for: more than `triangles` if truncated. */
  asked = 0
  /** The levels of the extraction settled last. */
  levels: readonly number[] = []
  private readonly device: GPUDevice
  private readonly coords: GPUBuffer
  private readonly cells: GPUBuffer
  private readonly count: number
  private readonly params: GPUBuffer
  private readonly readback: GPUBuffer
  private readonly pipelines: Record<'faces' | 'tets' | 'finish', GPUComputePipeline>
  private readonly finishGroup: GPUBindGroup
  private table!: GPUBuffer
  /** The bind groups of the last values and buffers bound. */
  private groups:
    | {
        values: GPUBuffer
        version: number
        table: GPUBuffer
        faces: GPUBindGroup
        tets: GPUBindGroup
      }
    | undefined
  /**
   * Whether the last extraction had faces on its levels: the next one enters them in the table
   * first (else it finds out and runs again).
   */
  private faces = false
  private wanted: Wanted | undefined
  private running: Promise<number> | undefined
  private destroyed = false

  /**
   * The iso-surfaces on `slicer`'s mesh, of `capacity` triangles at first (default: as many as
   * the slicer's estimate of a plane's cut, twice), at most `maxTriangles` (default and at most:
   * the device's limits); the table of the faces on a level of at most `maxTableEntries` entries
   * (default and at most: the device's limits; for the tests).
   */
  constructor(
    device: GPUDevice,
    slicer: GpuSlicer,
    options: { capacity?: number; maxTriangles?: number; maxTableEntries?: number } = {},
  ) {
    this.device = device
    this.coords = slicer.coords
    const { cells, count } = slicer
    this.cells = cells
    this.count = count
    const bytes = isoBufferBytes(device.limits)
    this.limit = Math.min(Math.floor(bytes / TRIANGLE_BYTES), options.maxTriangles ?? Infinity)
    this.tableLimit = floorPow2(Math.min(bytes / 4, options.maxTableEntries ?? Infinity))
    this.capacity = Math.min(
      options.capacity ?? Math.max(4096, Math.ceil(16 * count ** (2 / 3))),
      this.limit,
    )
    this.base = this.capacity
    this.params = device.createBuffer({
      label: 'iso params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.args = device.createBuffer({
      label: 'iso draw args',
      size: 6 * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
    this.readback = device.createBuffer({
      label: 'iso triangles asked',
      size: 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const module = shaderModule(device, { label: 'iso', code: `${vertexCode}\n${code}` })
    const pipeline = (entryPoint: string) =>
      computePipeline(device, {
        label: `iso ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    this.pipelines = {
      faces: pipeline('iso_faces'),
      tets: pipeline('iso_tets'),
      finish: pipeline('finish_iso'),
    }
    this.finishGroup = device.createBindGroup({
      label: 'iso finish',
      layout: this.pipelines.finish.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 4, resource: { buffer: this.args } },
      ],
    })
    this.table = this.makeTable(Math.min(TABLE_ENTRIES, this.tableLimit))
    this.vertices = this.makeVertices(this.capacity)
    this.version++
  }

  /** The entries of the table of the faces on a level now. */
  get tableEntries(): number {
    return this.table.size / 4
  }

  /** Whether the extraction settled last asked for more triangles than the limit. */
  get truncated(): boolean {
    return this.asked > this.triangles
  }

  /**
   * Extracts the iso-surfaces of the nodal values `values` (`[V]` f32 as the slicer takes them,
   * `GpuSliceColours.inputs`: missing values below its `MISSING`) at `levels` (0 to
   * `MAX_LEVELS`; none: nothing) and resolves, once they fitted (or reached the limit), to the
   * triangles drawn over all levels. A call while one is under way takes its place: both resolve
   * once the last one asked for has settled. After `destroy()`, resolves 0.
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
      const faces = this.faces
      this.dispatch(wanted, faces)
      const read = await this.readAsked()
      if (!read || this.gone()) return 0
      const [asked, onLevel] = read
      // faces on a level: drawn once only after the pass which enters them in the table, which
      // grows to stay half full at most, as far as the device lets it
      this.faces = onLevel > 0
      const entries = this.table.size / 4
      const grow =
        this.faces &&
        2 * onLevel > entries &&
        entries < this.tableLimit &&
        (await this.growTable(Math.min(pow2(4 * onLevel), this.tableLimit)))
      if (this.gone()) return 0
      if (this.faces && (!faces || grow)) continue
      if (asked > this.capacity && this.capacity < this.limit) {
        this.small = 0
        const grown = await this.grow(Math.min(Math.ceil(1.5 * asked), this.limit))
        if (this.gone()) return 0
        if (grown) continue
      }
      // a buffer far larger than the extractions ask for, for a while: smaller, and again
      this.small = 4 * asked < this.capacity && this.capacity > this.base ? this.small + 1 : 0
      if (this.small >= SHRINK_AFTER) {
        this.small = 0
        this.resize(Math.max(this.base, 2 * asked))
        continue
      }
      this.asked = asked
      this.triangles = Math.min(asked, this.capacity)
      this.levels = wanted.levels
      if (this.wanted === wanted) return this.triangles
    }
  }

  /** Whether `destroy()` was called (a method: read again after an await). */
  private gone(): boolean {
    return this.destroyed
  }

  /** Runs `iso_faces` before the pass when `faces` (the extraction has faces on its levels). */
  private dispatch({ values, levels }: Wanted, faces: boolean): void {
    const { queue } = this.device
    const p = new ArrayBuffer(32)
    new Uint32Array(p, 0, 4).set([this.count, this.capacity, levels.length, this.table.size / 4])
    new Float32Array(p, 16, 4).set(levels)
    queue.writeBuffer(this.params, 0, p)
    queue.writeBuffer(this.args, 0, Uint32Array.of(0, 1, 0, 0, 0, 0))
    const encoder = this.device.createCommandEncoder({ label: 'iso' })
    encoder.clearBuffer(this.table)
    const pass = encoder.beginComputePass({ label: 'iso' })
    const groups = levels.length > 0 ? Math.ceil(this.count / WORKGROUP) : 0
    if (groups > 0) {
      const x = Math.min(groups, 65535)
      const bound = this.bindGroups(values)
      for (const name of faces ? (['faces', 'tets'] as const) : (['tets'] as const)) {
        pass.setPipeline(this.pipelines[name])
        pass.setBindGroup(0, bound[name])
        pass.dispatchWorkgroups(x, Math.ceil(groups / x))
      }
    }
    pass.setPipeline(this.pipelines.finish)
    pass.setBindGroup(0, this.finishGroup)
    pass.dispatchWorkgroups(1)
    pass.end()
    queue.submit([encoder.finish()])
  }

  private bindGroups(values: GPUBuffer): { faces: GPUBindGroup; tets: GPUBindGroup } {
    const g = this.groups
    if (g?.values === values && g.version === this.version && g.table === this.table) return g
    const bind = (name: 'faces' | 'tets', buffers: [number, GPUBuffer][]) =>
      this.device.createBindGroup({
        label: `iso ${name}`,
        layout: this.pipelines[name].getBindGroupLayout(0),
        entries: buffers.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      })
    const shared: [number, GPUBuffer][] = [
      [0, this.params],
      [2, this.cells],
      [3, values],
      [6, this.table],
    ]
    const groups = {
      values,
      version: this.version,
      table: this.table,
      faces: bind('faces', shared),
      tets: bind('tets', [...shared, [1, this.coords], [4, this.args], [5, this.vertices]]),
    }
    this.groups = groups
    return groups
  }

  /**
   * The triangles the last extraction asked for and the faces on a level it tried, read back;
   * none when the pass was destroyed meanwhile.
   */
  private async readAsked(): Promise<[number, number] | undefined> {
    const encoder = this.device.createCommandEncoder({ label: 'iso triangles asked' })
    encoder.copyBufferToBuffer(this.args, 16, this.readback, 0, 8)
    this.device.queue.submit([encoder.finish()])
    try {
      await this.readback.mapAsync(GPUMapMode.READ)
    } catch (error) {
      // destroyed while mapping: the mapping is aborted
      if (this.gone()) return undefined
      throw error
    }
    const [asked = 0, faces = 0] = new Uint32Array(this.readback.getMappedRange())
    this.readback.unmap()
    return [asked, faces]
  }

  /**
   * Grows `vertices` to `capacity` triangles; whether it did. When the device has not the memory,
   * the buffer stays as it is and the limit comes down to it: the extraction is truncated there.
   */
  private async grow(capacity: number): Promise<boolean> {
    this.device.pushErrorScope('out-of-memory')
    const vertices = this.makeVertices(capacity)
    const error = await this.device.popErrorScope()
    if (error || this.gone()) {
      vertices.destroy()
      this.limit = this.capacity
      return false
    }
    this.replace(vertices, capacity)
    return true
  }

  /** `vertices` made anew at `capacity` triangles, fewer than it holds. */
  private resize(capacity: number): void {
    this.replace(this.makeVertices(capacity), capacity)
  }

  private replace(vertices: GPUBuffer, capacity: number): void {
    this.vertices.destroy()
    this.vertices = vertices
    this.capacity = capacity
    this.version++
  }

  /**
   * The table of the faces on a level grown to `entries`; whether it did. When the device has not
   * the memory, the table stays as it is and its limit comes down to it.
   */
  private async growTable(entries: number): Promise<boolean> {
    this.device.pushErrorScope('out-of-memory')
    const table = this.makeTable(entries)
    const error = await this.device.popErrorScope()
    if (error || this.gone()) {
      table.destroy()
      this.tableLimit = this.table.size / 4
      return false
    }
    this.table.destroy()
    this.table = table
    return true
  }

  private makeVertices(capacity: number): GPUBuffer {
    return this.device.createBuffer({
      label: 'iso vertices',
      size: Math.max(TRIANGLE_BYTES * capacity, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC,
    })
  }

  private makeTable(entries: number): GPUBuffer {
    return this.device.createBuffer({
      label: 'iso faces table',
      size: 4 * entries,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  }

  /**
   * The vertices of the last extraction read back as they are (for checks, never for drawing):
   * `[3k, 4]` u32, `k` the triangles which fitted. Not after `destroy()`.
   */
  async readRaw(): Promise<Uint32Array> {
    const drawn = new Uint32Array(await this.copyOut(this.args, 0, 4))[0] ?? 0
    const bytes = 16 * Math.min(drawn, 3 * this.capacity)
    return new Uint32Array(await this.copyOut(this.vertices, 0, bytes), 0, bytes / 4)
  }

  /** The vertices of the last extraction read back and unpacked (for checks). */
  async read(): Promise<IsoVertices> {
    const raw = await this.readRaw()
    const count = raw.length / 4
    const floats = new Float32Array(raw.buffer, raw.byteOffset, raw.length)
    const out: IsoVertices = {
      positions: new Float32Array(3 * count),
      normals: new Float32Array(3 * count),
      levels: new Uint8Array(count),
    }
    for (let k = 0; k < count; k++) {
      const packed = raw[4 * k + 3] ?? 0
      out.positions.set(floats.subarray(4 * k, 4 * k + 3), 3 * k)
      out.normals.set(isoNormal(packed), 3 * k)
      out.levels[k] = isoLevel(packed)
    }
    return out
  }

  /**
   * The triangles of level `level` (its index in the levels of the last extraction) read back:
   * `[3k, 3]` xyz, um relative to the slicer's centre, in the order they were appended.
   */
  async readTriangles(level: number): Promise<Float32Array> {
    const { positions, levels } = await this.read()
    const out: number[] = []
    for (let k = 0; k < levels.length; k++) {
      if (levels[k] === level) out.push(...positions.subarray(3 * k, 3 * k + 3))
    }
    return Float32Array.from(out)
  }

  /** Frees the buffers; an extraction under way resolves 0. */
  destroy(): void {
    this.destroyed = true
    for (const buffer of [this.vertices, this.table, this.args, this.params, this.readback]) {
      buffer.destroy()
    }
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
