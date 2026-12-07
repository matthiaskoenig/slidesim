// The pressure lines of a renderer of the 3D view on the GPU (shaders/contour.wgsl, the steps of
// flow/pressure-levels.ts `marchTriangles`): on the boundary surface, extracted once, and on the
// cut face, extracted again whenever the slicer's slice is a new one (a move of the clip, or the
// slicer's buffers grown), never for a frame which only turns the view. The extraction is a compute
// pass in the command encoder of the frame which draws the lines, before its render pass: no
// read-back, nothing on the main thread but a few uniforms.
//
// The lines are appended into buffers sized for the most segments there can be, so that they
// never fall short: on the surface, the levels which may cross each of its triangles (counted
// once, on the CPU, by the values at their corners: contour-bounds.ts); on the
// cut, twice (a slot's two triangles) the most levels within the widest span of the values over
// one tetrahedron, per slot of the slice. That span is found on the GPU (`tet_spans`, an atomic max
// over the tetrahedra, one read), once per mesh and field: until it is back the cut's lines are
// not drawn (`cutPending`; the renderer's frames then serve no request) and `onBound` says when
// they can be. The line pass draws them indirectly, as many as the GPU appended (lines3d.ts): the
// surface's on the faces they lie on (`edges`, two-sided as a border edge), the cut's lifted onto
// the plane (`lifted`). Over the volume's cloud they are faint, in the page's ink (`setInk`).
//
// An edge whose two vertices lie on a level is drawn once, as flow/pressure-levels.ts draws it: a
// first pass claims it in a hash table (the first triangle on it whose third vertex is above, and
// the first whose third is below), the second draws it from the triangle named.
//
// The values go to the GPU in f32 less the lowest, so that a level and the values about it keep
// the digits that tell them apart; a value within the tolerance of a level is on it
// (`CONTOUR_TOL` of the pressure's span, as flow/pressure-levels.ts takes it).
import { storage } from '../gpu/device'
import type { LineStyle } from '../gpu/line-pass'
import type { GpuSlicer } from '../slice/gpu-slice'
import type { Mesh } from '../source/types'
import type { Surface } from './boundary'
import { CONTOUR_TOL } from '../flow/pressure-levels'
import { fieldInputs, mostOnTriangles, mostWithin } from './contour-bounds'
import { DEFAULT_INK, faintPressureLineStyle, PRESSURE_LINE_STYLES } from './contours'
import type { Line3dFrame, Line3dLayer, Line3dPass, Line3dSegments } from './lines3d'
import code from './shaders/contour.wgsl?raw'
import type { GpuSurface } from './shared-surface'
import { computePipeline, shaderModule } from '../gpu/compiled'

/** The pressure (`[V]`, Pa) and the levels of its lines (ascending, flow/pressure-levels.ts). */
export interface PressureField {
  pressure: Float64Array
  levels: readonly number[]
}

const WORKGROUP = 256
/** The bytes of shaders/contour.wgsl's `Params`. */
const PARAMS_BYTES = 32
/** The fewest segments the cut's buffers are made for. */
const CUT_LEAST = 1024

/** The styles of a layer: the lines', then the faint one of the volume mode in the page's ink. */
const stylesOf = (ink: readonly [number, number, number]): LineStyle[] => [
  ...PRESSURE_LINE_STYLES,
  faintPressureLineStyle(ink),
]
const SHOWN = PRESSURE_LINE_STYLES.map((_, k) => k)
const FAINT = [PRESSURE_LINE_STYLES.length]

type Pipelines = Record<
  'cut' | 'cutClaims' | 'surface' | 'surfaceClaims' | 'finish' | 'spans',
  GPUComputePipeline
>

const compiled = new WeakMap<GPUDevice, Pipelines>()

/** The extractions dispatched on the page, of the surfaces' lines and the cuts': for the tests. */
const extractions = { surface: 0, cut: 0 }

/** How many extractions of lines were dispatched on the page so far (`extractions`). */
export function contourExtractions(): { surface: number; cut: number } {
  return { ...extractions }
}

/** The compute pipelines of the lines on `device`, made once. */
function pipelinesOf(device: GPUDevice): Pipelines {
  let made = compiled.get(device)
  if (!made) {
    const module = shaderModule(device, { label: 'contour', code })
    const pipeline = (entryPoint: string) =>
      computePipeline(device, {
        label: `contour ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    made = {
      cut: pipeline('cut_lines'),
      cutClaims: pipeline('cut_claims'),
      surface: pipeline('surface_lines'),
      surfaceClaims: pipeline('surface_claims'),
      finish: pipeline('finish'),
      spans: pipeline('tet_spans'),
    }
    compiled.set(device, made)
  }
  return made
}

/**
 * The widest span over a tetrahedron of each mesh and field, as the GPU found it: once per device
 * (a read of a lost device fails, and a new device reads again).
 */
const widestOf = new WeakMap<
  GPUDevice,
  WeakMap<Uint32Array, WeakMap<Float64Array, Promise<number>>>
>()

/**
 * The entries of the table of the edges on a level of `triangles` triangles: a power of two at
 * least twice their count (each has three edges, each but the border's shared by two).
 */
function tableOf(triangles: number): number {
  return pow2(Math.max(64, 2 * triangles))
}

/** The smallest power of two at least `n`. */
function pow2(n: number): number {
  return 2 ** Math.ceil(Math.log2(Math.max(n, 1)))
}

interface CutLines {
  capacity: number
  points: GPUBuffer
  identity: GPUBuffer
  args: GPUBuffer
  segments: Line3dSegments
  layer: Line3dLayer
  /** The bind groups (claims, lines), on the slicer's buffers of `version`. */
  group?: { version: number; claim: GPUBindGroup; bind: GPUBindGroup } | undefined
  finish: GPUBindGroup
  /** The slice the lines are of: the slicer's generation and version then. */
  of?: { generation: number; version: number } | undefined
  /** The table of the edges on a level, of `entries` entries, for the slots of its version. */
  claims?: { buffer: GPUBuffer; entries: number } | undefined
}

interface SurfaceLines {
  buffers: GPUBuffer[]
  args: GPUBuffer
  segments: Line3dSegments
  layer: Line3dLayer
  /** Extracted: the lines are there. */
  done: boolean
  extract: (encoder: GPUCommandEncoder) => void
}

/** The pressure lines of a renderer: on its slicer's cut, and on the surface once it is found. */
export class PressureLines {
  private readonly device: GPUDevice
  private readonly pipelines: Pipelines
  private readonly field: GPUBuffer
  private readonly levels: GPUBuffer
  private readonly levelCount: number
  /** The tolerance of a level, in the values' units. */
  private readonly tol: number
  /**
   * The most segments of one slot of the cut, once the widest span over a tetrahedron is back from
   * the GPU (until then the cut's lines are not drawn).
   */
  private perSlot: number | undefined
  /** The page's ink, which the faint lines take; their styles. */
  private styles: LineStyle[]
  private destroyed = false
  /** The widest span of the values over a tetrahedron, as the GPU found it. */
  private widestFound: number | undefined
  /** Settles once the cut's lines can be drawn (the span back from the GPU, or failed). */
  readonly bound: Promise<void>
  private readonly cutParams: GPUBuffer
  private readonly surfaceParams: GPUBuffer
  private cut: CutLines | undefined
  private surface: SurfaceLines | undefined

  constructor(
    private readonly lines: Line3dPass,
    private readonly slicer: GpuSlicer,
    mesh: Pick<Mesh, 'cells'>,
    field: PressureField,
    surface?: { cpu: Surface; gpu: GpuSurface },
    options: {
      /** The page's ink (0 to 1), of the faint lines. */
      ink?: readonly [number, number, number] | undefined
      /** Called once the cut's lines can be drawn: a frame then draws them. */
      onBound?: (() => void) | undefined
    } = {},
  ) {
    const { device } = lines
    this.device = device
    this.styles = stylesOf(options.ink ?? DEFAULT_INK)
    this.pipelines = pipelinesOf(device)
    const { lo, hi, inputs } = fieldInputs(field.pressure)
    const span = hi > lo ? hi - lo : 0
    this.tol = CONTOUR_TOL * span
    // a level and the values about it, less the lowest
    const levels = Float32Array.from(field.levels, (level) => level - lo)
    this.levelCount = span > 0 ? levels.length : 0
    const store = (label: string, data: Float32Array<ArrayBuffer>) => {
      const buffer = device.createBuffer({
        label,
        size: Math.max(data.byteLength, 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(buffer, 0, data)
      return buffer
    }
    this.field = store('contour field', inputs)
    this.levels = store('contour levels', levels)
    // the bounds, widened by twice the tolerance (the GPU's f32 within it)
    const widen = 2 * this.tol
    const uniform = (label: string) =>
      device.createBuffer({
        label,
        size: PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
    this.cutParams = uniform('contour cut params')
    this.surfaceParams = uniform('contour surface params')
    if (surface && this.levelCount > 0) {
      const { cpu, gpu } = surface
      const most = mostOnTriangles(cpu.triangles, cpu.boundary, field.pressure, field.levels, widen)
      this.surface = this.surfaceLines(gpu, cpu.boundary, most)
    }
    const bind = (widest: number) => {
      if (this.destroyed) return
      this.widestFound = widest
      this.perSlot = 2 * mostWithin(widest, field.levels, widen)
      options.onBound?.()
    }
    // a read which fails (a device lost meanwhile, whose restore makes the lines again) bounds
    // the cut by the worst case, the whole span within one tetrahedron: every level in every slot
    this.bound =
      this.levelCount > 0
        ? this.widest(mesh.cells, field.pressure).then(bind, () => {
            bind(span)
          })
        : Promise.resolve()
  }

  /** The widest span of the values over a tetrahedron, as the GPU found it (for checks). */
  async widestSpan(): Promise<number | undefined> {
    await this.bound
    return this.widestFound
  }

  /** Whether the cut's lines wait for their bound from the GPU: a frame then draws none. */
  cutPending(): boolean {
    return this.levelCount > 0 && this.perSlot === undefined
  }

  /** The page's ink (0 to 1), which the faint lines of the volume mode take. */
  setInk(ink: readonly [number, number, number]): void {
    const faint = faintPressureLineStyle(ink)
    if (faint.colour.every((v, k) => v === this.styles[FAINT[0] ?? 0]?.colour[k])) return
    this.styles = stylesOf(ink)
    if (this.surface) {
      this.surface.layer.destroy()
      this.surface.layer = this.lines.layer(this.surface.segments, this.styles)
    }
    if (this.cut) {
      this.cut.layer.destroy()
      this.cut.layer = this.lines.layer(this.cut.segments, this.styles)
    }
  }

  /**
   * Extracts into `encoder` the lines a frame draws which are not there yet: the surface's (once)
   * and, when the frame draws the cut (`cut`), the cut's of the slice the slicer's buffers hold
   * now (it is drawable), unless they are of it already.
   */
  extract(encoder: GPUCommandEncoder, cut: boolean): void {
    const surface = this.surface && !this.surface.done ? this.surface : undefined
    const slice = cut && this.levelCount > 0 ? this.cutToExtract() : undefined
    if (surface) {
      surface.extract(encoder)
      surface.done = true
      extractions.surface++
    }
    if (slice) {
      slice(encoder)
      extractions.cut++
    }
  }

  /** Draws the surface's lines (faint in the volume mode), each style in turn. */
  encodeSurface(render: GPURenderPassEncoder, frame: Line3dFrame, faint: boolean): void {
    const layer = this.surface?.done ? this.surface.layer : undefined
    if (layer) for (const k of faint ? FAINT : SHOWN) layer.encode(render, k, frame)
  }

  /** Draws the cut's lines (faint in the volume mode), each style in turn. */
  encodeCut(render: GPURenderPassEncoder, frame: Line3dFrame, faint: boolean): void {
    const cut = this.cut
    if (!cut?.of) return
    for (const k of faint ? FAINT : SHOWN) cut.layer.encode(render, k, frame)
  }

  /** The bytes this holds on the device. */
  bytes(): number {
    let total = this.field.size + this.levels.size + 2 * PARAMS_BYTES
    if (this.cut) total += this.cut.points.size + this.cut.identity.size + this.cut.args.size
    for (const buffer of this.surface?.buffers ?? []) total += buffer.size
    return total
  }

  /**
   * The lines of the cut and of the surface read back (for checks): `[k, 4]` the cut's segments
   * (points of the plane's picture, relative to its centre) and `[k, 6]` the surface's (relative
   * to the mesh's centre), and the segments each asked for (more than drawn: they did not fit).
   */
  async read(): Promise<{
    cut: Float32Array
    surface: Float32Array
    asked: { cut: number; surface: number }
  }> {
    const counts = async (args: GPUBuffer | undefined) => {
      if (!args) return [0, 0]
      const words = new Uint32Array(await this.copyOut(args, 0, 20))
      return [words[1] ?? 0, words[4] ?? 0]
    }
    const [cutDrawn = 0, cutAsked = 0] = await counts(this.cut?.args)
    const [surfaceDrawn = 0, surfaceAsked = 0] = await counts(this.surface?.args)
    const cut = this.cut
      ? new Float32Array(await this.copyOut(this.cut.points, 0, 16 * cutDrawn))
      : new Float32Array(0)
    const points = this.surface?.buffers[0]
    const five = points
      ? new Float32Array(await this.copyOut(points, 0, 60 * surfaceDrawn))
      : new Float32Array(0)
    // of the five points of each segment, its two ends
    const surface = new Float32Array(6 * surfaceDrawn)
    for (let s = 0; s < surfaceDrawn; s++) surface.set(five.subarray(15 * s, 15 * s + 6), 6 * s)
    return {
      cut: cut.slice(0, 4 * cutDrawn),
      surface,
      asked: { cut: cutAsked, surface: surfaceAsked },
    }
  }

  destroy(): void {
    this.destroyed = true
    this.dropCut()
    if (this.surface) {
      this.surface.layer.destroy()
      for (const buffer of [...this.surface.buffers, this.surface.args]) buffer.destroy()
      this.surface = undefined
    }
    for (const buffer of [this.field, this.levels, this.cutParams, this.surfaceParams]) {
      buffer.destroy()
    }
  }

  /** The lines of the surface's first `count` triangles, `most` segments at most. */
  private surfaceLines(gpu: GpuSurface, count: number, most: number): SurfaceLines {
    const { device } = this
    const capacity = Math.max(most, 1)
    const make = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
    const points = make('contour surface points', 60 * capacity)
    // segment s: the points 5 s and 5 s + 1, on its face, itself twice, of the corners 5 s + 2 to 5
    // s + 4
    const index = (label: string, per: number, of: (s: number, k: number) => number) => {
      const data = new Uint32Array(per * capacity)
      for (let s = 0; s < capacity; s++) {
        for (let k = 0; k < per; k++) data[per * s + k] = of(s, k)
      }
      return storage(device, label, data)
    }
    const segments = index('contour surface segments', 2, (s, k) => 5 * s + k)
    const faces = index('contour surface faces', 2, (s) => s)
    const corners = index('contour surface corners', 3, (s, k) => 5 * s + 2 + k)
    // read by a style which fades by the faces' sizes, which these have none of
    const sizes = make('contour surface sizes', 16)
    const args = this.argsBuffer('contour surface args')
    const drawn: Line3dSegments = {
      kind: 'edges',
      positions: points,
      edges: { segments, faces, sizes, count: capacity },
      triangles: corners,
      args,
    }
    const layer = this.lines.layer(drawn, this.styles)
    const pipelines = this.pipelines
    const entries = tableOf(count)
    const claims = device.createBuffer({
      label: 'contour surface claims',
      size: 12 * entries,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    const claim = this.bind(pipelines.surfaceClaims, [
      [0, this.surfaceParams],
      [1, this.field],
      [2, this.levels],
      [7, this.slicer.coords],
      [8, gpu.triangles],
      [15, claims],
    ])
    const bind = this.bind(pipelines.surface, [
      [0, this.surfaceParams],
      [1, this.field],
      [2, this.levels],
      [3, args],
      [7, this.slicer.coords],
      [8, gpu.triangles],
      [9, points],
      [15, claims],
    ])
    const finish = this.bind(pipelines.finish, [
      [0, this.surfaceParams],
      [3, args],
    ])
    const extract = (encoder: GPUCommandEncoder) => {
      this.device.queue.writeBuffer(this.surfaceParams, 0, this.params(count, capacity, entries))
      this.device.queue.writeBuffer(args, 0, Uint32Array.of(12, 0, 0, 0, 0))
      encoder.clearBuffer(claims)
      const pass = encoder.beginComputePass({ label: 'pressure lines of the surface' })
      this.dispatch(pass, pipelines.surfaceClaims, claim, count)
      this.dispatch(pass, pipelines.surface, bind, count)
      pass.setPipeline(pipelines.finish)
      pass.setBindGroup(0, finish)
      pass.dispatchWorkgroups(1)
      pass.end()
    }
    return {
      buffers: [points, segments, faces, corners, sizes, claims],
      args,
      segments: drawn,
      layer,
      done: false,
      extract,
    }
  }

  /** The extraction of the cut's lines, when the slice they are of is not the slicer's now. */
  private cutToExtract(): ((encoder: GPUCommandEncoder) => void) | undefined {
    const { slicer } = this
    const { generation, version, slots } = slicer
    if (this.cut?.of?.generation === generation && this.cut.of.version === version) return
    if (this.perSlot === undefined) return
    const need = Math.max(this.perSlot * slots, 1)
    if (!this.cut || this.cut.capacity < need) {
      this.dropCut()
      this.cut = this.cutLines(pow2(Math.max(need, CUT_LEAST)))
    }
    const cut = this.cut
    // the table for the slots the slicer can hold (its triangles: two per slot)
    const entries = tableOf(2 * slicer.capacity)
    if (!cut.claims || cut.claims.entries < entries) {
      cut.claims?.buffer.destroy()
      const buffer = this.device.createBuffer({
        label: 'contour cut claims',
        size: 12 * entries,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      cut.claims = { buffer, entries }
      cut.group = undefined
    }
    const claims = cut.claims
    if (cut.group?.version !== version) {
      cut.group = {
        version,
        claim: this.bind(this.pipelines.cutClaims, [
          [0, this.cutParams],
          [1, this.field],
          [2, this.levels],
          [4, slicer.positions],
          [5, slicer.samples],
          [15, claims.buffer],
        ]),
        bind: this.bind(this.pipelines.cut, [
          [0, this.cutParams],
          [1, this.field],
          [2, this.levels],
          [3, cut.args],
          [4, slicer.positions],
          [5, slicer.samples],
          [6, cut.points],
          [15, claims.buffer],
        ]),
      }
    }
    const { bind, claim } = cut.group
    cut.of = { generation, version }
    return (encoder) => {
      const params = this.params(slots, cut.capacity, claims.entries)
      this.device.queue.writeBuffer(this.cutParams, 0, params)
      this.device.queue.writeBuffer(cut.args, 0, Uint32Array.of(6, 0, 0, 0, 0))
      encoder.clearBuffer(claims.buffer)
      const pass = encoder.beginComputePass({ label: 'pressure lines of the cut' })
      // a triangle each, two per slot
      this.dispatch(pass, this.pipelines.cutClaims, claim, 2 * slots)
      this.dispatch(pass, this.pipelines.cut, bind, 2 * slots)
      pass.setPipeline(this.pipelines.finish)
      pass.setBindGroup(0, cut.finish)
      pass.dispatchWorkgroups(1)
      pass.end()
    }
  }

  /** The buffers and the layer of `capacity` segments of the cut. */
  private cutLines(capacity: number): CutLines {
    const { device } = this
    const points = device.createBuffer({
      label: 'contour cut points',
      size: 16 * capacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    const pairs = new Uint32Array(2 * capacity)
    for (let k = 0; k < pairs.length; k++) pairs[k] = k
    const identity = device.createBuffer({
      label: 'contour cut identity',
      size: pairs.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(identity, 0, pairs)
    const args = this.argsBuffer('contour cut args')
    const segments: Line3dSegments = { kind: 'lifted', positions: points, identity, args }
    const layer = this.lines.layer(segments, this.styles)
    const finish = this.bind(this.pipelines.finish, [
      [0, this.cutParams],
      [3, args],
    ])
    return { capacity, points, identity, args, segments, layer, finish }
  }

  private dropCut(): void {
    if (!this.cut) return
    this.cut.layer.destroy()
    for (const buffer of [this.cut.points, this.cut.identity, this.cut.args]) buffer.destroy()
    this.cut.claims?.buffer.destroy()
    this.cut = undefined
  }

  /** The indirect arguments of a layer, and the segments asked for: 5 words. */
  private argsBuffer(label: string): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: 20,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
  }

  private params(count: number, capacity: number, table = 0): ArrayBuffer {
    const data = new ArrayBuffer(PARAMS_BYTES)
    const u = new Uint32Array(data)
    u[0] = count
    u[1] = capacity
    u[2] = this.levelCount
    new Float32Array(data)[3] = this.tol
    u[4] = table
    return data
  }

  private bind(pipeline: GPUComputePipeline, entries: [number, GPUBuffer][]): GPUBindGroup {
    return this.device.createBindGroup({
      label: 'contour',
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    })
  }

  /** Dispatches `pipeline` over `count` invocations (2D beyond 65535 workgroups). */
  private dispatch(
    pass: GPUComputePassEncoder,
    pipeline: GPUComputePipeline,
    group: GPUBindGroup,
    count: number,
  ): void {
    const groups = Math.ceil(count / WORKGROUP)
    if (groups === 0) return
    const x = Math.min(groups, 65535)
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(x, Math.ceil(groups / x))
  }

  /**
   * The widest span of the field over a tetrahedron of `cells` (the slicer's), found on the GPU:
   * an atomic max over the tetrahedra and one read; once per device, mesh and field (`widestOf`;
   * a failed read is forgotten, so that the next lines read again).
   */
  private widest(cells: Uint32Array, pressure: Float64Array): Promise<number> {
    const { device, slicer } = this
    let byMesh = widestOf.get(device)
    if (!byMesh) widestOf.set(device, (byMesh = new WeakMap()))
    let byField = byMesh.get(cells)
    if (!byField) byMesh.set(cells, (byField = new WeakMap()))
    const known = byField.get(pressure)
    if (known) return known
    const params = device.createBuffer({
      label: 'contour spans params',
      size: PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const widest = device.createBuffer({
      label: 'contour widest span',
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(params, 0, this.params(slicer.count, 0))
    device.queue.writeBuffer(widest, 0, Uint32Array.of(0))
    const encoder = device.createCommandEncoder({ label: 'contour spans' })
    const pass = encoder.beginComputePass({ label: 'contour spans' })
    const bind = this.bind(this.pipelines.spans, [
      [0, params],
      [1, this.field],
      [13, slicer.cells],
      [14, widest],
    ])
    this.dispatch(pass, this.pipelines.spans, bind, slicer.count)
    pass.end()
    device.queue.submit([encoder.finish()])
    const found = this.copyOut(widest, 0, 4).then(
      (bits) => {
        params.destroy()
        widest.destroy()
        return new Float32Array(bits)[0] ?? 0
      },
      (error: unknown) => {
        params.destroy()
        widest.destroy()
        byField.delete(pressure)
        throw error
      },
    )
    byField.set(pressure, found)
    return found
  }

  private async copyOut(source: GPUBuffer, offset: number, bytes: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(bytes / 4) * 4)
    const target = this.device.createBuffer({
      label: 'contour read',
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    const encoder = this.device.createCommandEncoder({ label: 'contour read' })
    encoder.copyBufferToBuffer(source, offset, target, 0, size)
    this.device.queue.submit([encoder.finish()])
    await target.mapAsync(GPUMapMode.READ)
    const out = target.getMappedRange().slice(0)
    target.destroy()
    return out
  }
}
