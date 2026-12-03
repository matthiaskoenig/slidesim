// The pressure lines of a renderer of the 3D view on the GPU (shaders/contour.wgsl, the steps of
// contours.ts `marchTriangles`): on the boundary surface, extracted once, and on the cut face,
// extracted again whenever the slicer's slice is a new one (a move of the clip, or the slicer's
// buffers grown), never for a frame which only turns the view. The extraction is a compute pass
// in the command encoder of the frame which draws the lines, before its render pass: no read-back,
// nothing on the main thread but a few uniforms.
//
// The lines are appended into buffers sized for the most segments there can be, so that they
// never fall short: on the surface, the levels which may cross each of its triangles (counted
// once, on the CPU, by the values at their corners); on the cut, twice (a slot's two triangles)
// the most levels which may cross a tetrahedron, per slot of the slice. The line pass draws them
// indirectly, as many as the GPU appended (lines3d.ts): the surface's on the faces they lie on
// (`edges`, two-sided as a border edge), the cut's lifted onto the plane (`lifted`).
//
// The values go to the GPU in f32 less the lowest, so that a level and the values about it keep
// the digits that tell them apart; a value within the tolerance of a level is on it
// (`CONTOUR_TOL` of the pressure's span, as contours.ts takes it).
import { storage } from '../gpu/device'
import type { LineStyle } from '../gpu/line-pass'
import type { GpuSlicer } from '../slice/gpu-slice'
import type { Mesh } from '../source/types'
import type { Surface } from './boundary'
import {
  CONTOUR_TOL,
  FAINT_PRESSURE_LINE_STYLES,
  levelsCrossing,
  MAX_CONTOUR_LEVELS,
  PRESSURE_LINE_STYLES,
} from './contours'
import type { Line3dFrame, Line3dLayer, Line3dPass } from './lines3d'
import code from './shaders/contour.wgsl?raw'
import type { GpuSurface } from './shared-surface'

/** The pressure (`[V]`, Pa) and the levels of its lines (ascending, `contours.ts`). */
export interface PressureField {
  pressure: Float64Array
  levels: readonly number[]
}

const WORKGROUP = 256
/** What a missing value is uploaded as (slice.wgsl `MISSING_BELOW` and below). */
const MISSING = -3e38
/** The bytes of shaders/contour.wgsl's `Params`. */
const PARAMS_BYTES = 16
/** The fewest segments the cut's buffers are made for. */
const CUT_LEAST = 1024

/** The styles of a layer: the lines', then the faint ones of the volume mode. */
const STYLES: readonly LineStyle[] = [...PRESSURE_LINE_STYLES, ...FAINT_PRESSURE_LINE_STYLES]
const SHOWN = PRESSURE_LINE_STYLES.map((_, k) => k)
const FAINT = FAINT_PRESSURE_LINE_STYLES.map((_, k) => PRESSURE_LINE_STYLES.length + k)

type Pipelines = Record<'cut' | 'surface' | 'finish', GPUComputePipeline>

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
    const module = device.createShaderModule({ label: 'contour', code })
    const pipeline = (entryPoint: string) =>
      device.createComputePipeline({
        label: `contour ${entryPoint}`,
        layout: 'auto',
        compute: { module, entryPoint },
      })
    made = {
      cut: pipeline('cut_lines'),
      surface: pipeline('surface_lines'),
      finish: pipeline('finish'),
    }
    compiled.set(device, made)
  }
  return made
}

/**
 * The lowest and highest finite value of `values`, and the values less the lowest in f32 (a
 * missing one as `MISSING`).
 */
export function fieldInputs(values: Float64Array): {
  lo: number
  hi: number
  inputs: Float32Array<ArrayBuffer>
} {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const inputs = new Float32Array(values.length)
  for (let k = 0; k < values.length; k++) {
    const v = values[k] ?? NaN
    inputs[k] = Number.isFinite(v) ? v - lo : MISSING
  }
  return { lo, hi, inputs }
}

/**
 * The most of the ascending `levels` which may cross one tetrahedron of `cells` (`[N, 4]`) of
 * the values `values` (`[V]`): the most levels within any span as wide as the widest of a
 * tetrahedron (and `tol` either side).
 */
export function mostAcrossTet(
  cells: Uint32Array,
  values: Float64Array,
  levels: readonly number[],
  tol: number,
): number {
  let widest = 0
  for (let c = 0; c + 3 < cells.length; c += 4) {
    const a = values[cells[c] ?? 0] ?? NaN
    const b = values[cells[c + 1] ?? 0] ?? NaN
    const d = values[cells[c + 2] ?? 0] ?? NaN
    const e = values[cells[c + 3] ?? 0] ?? NaN
    const span = Math.max(a, b, d, e) - Math.min(a, b, d, e)
    // NaN (a missing value) draws nothing
    if (span > widest) widest = span
  }
  // constant tetrahedra (all on one side of every level) cross none
  if (levels.length === 0 || widest === 0) return 0
  // the most within a span of that width: one which starts at a level
  let most = 0
  for (const from of levels) most = Math.max(most, levelsCrossing(from, from + widest, levels, tol))
  return most
}

/** `mostAcrossTet` of a mesh and a field, as found before (a pass over the tetrahedra). */
const acrossTet = new WeakMap<
  Uint32Array,
  WeakMap<Float64Array, { levels: readonly number[]; tol: number; most: number }>
>()

function mostAcrossTetOf(cells: Uint32Array, field: PressureField, tol: number): number {
  let byField = acrossTet.get(cells)
  if (!byField) acrossTet.set(cells, (byField = new WeakMap()))
  const known = byField.get(field.pressure)
  if (known?.tol === tol && known.levels === field.levels) return known.most
  const most = mostAcrossTet(cells, field.pressure, field.levels, tol)
  byField.set(field.pressure, { levels: field.levels, tol, most })
  return most
}

/**
 * The most segments of the ascending `levels` on the first `count` of `triangles` (`[T, 3]`):
 * per triangle, the levels its values span (and `tol` either side).
 */
export function mostOnTriangles(
  triangles: Uint32Array,
  count: number,
  values: Float64Array,
  levels: readonly number[],
  tol: number,
): number {
  let total = 0
  for (let t = 0; t < count; t++) {
    const a = values[triangles[3 * t] ?? 0] ?? NaN
    const b = values[triangles[3 * t + 1] ?? 0] ?? NaN
    const c = values[triangles[3 * t + 2] ?? 0] ?? NaN
    const lo = Math.min(a, b, c)
    const hi = Math.max(a, b, c)
    if (hi > lo) total += levelsCrossing(lo, hi, levels, tol)
  }
  return total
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
  layer: Line3dLayer
  /** The bind group, on the slicer's buffers of `version`. */
  group?: { version: number; bind: GPUBindGroup } | undefined
  finish: GPUBindGroup
  /** The slice the lines are of: the slicer's generation and version then. */
  of?: { generation: number; version: number } | undefined
}

interface SurfaceLines {
  buffers: GPUBuffer[]
  args: GPUBuffer
  layer: Line3dLayer
  /** Extracted: the lines are there. */
  done: boolean
  extract: (pass: GPUComputePassEncoder) => void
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
  /** The most segments of one slot of the cut. */
  private readonly perSlot: number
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
  ) {
    const { device } = lines
    this.device = device
    if (field.levels.length > MAX_CONTOUR_LEVELS) {
      throw new Error(
        `${String(field.levels.length)} levels, at most ${String(MAX_CONTOUR_LEVELS)}`,
      )
    }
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
    // the bounds of the CPU on f64, widened by twice the tolerance (the GPU's f32 within it)
    const widen = 2 * this.tol
    this.perSlot = this.levelCount > 0 ? 2 * mostAcrossTetOf(mesh.cells, field, widen) : 0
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
  }

  /**
   * Extracts into `encoder` the lines a frame draws which are not there yet: the surface's (once)
   * and, when the frame draws the cut (`cut`), the cut's of the slice the slicer's buffers hold
   * now (it is drawable), unless they are of it already.
   */
  extract(encoder: GPUCommandEncoder, cut: boolean): void {
    const surface = this.surface && !this.surface.done ? this.surface : undefined
    const slice = cut && this.levelCount > 0 ? this.cutToExtract() : undefined
    if (!surface && !slice) return
    const pass = encoder.beginComputePass({ label: 'pressure lines' })
    if (surface) {
      surface.extract(pass)
      surface.done = true
      extractions.surface++
    }
    if (slice) {
      slice(pass)
      extractions.cut++
    }
    pass.end()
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
    const layer = this.lines.layer(
      {
        kind: 'edges',
        positions: points,
        edges: { segments, faces, sizes, count: capacity },
        triangles: corners,
        args,
      },
      STYLES,
    )
    const pipelines = this.pipelines
    const bind = this.bind(pipelines.surface, [
      [0, this.surfaceParams],
      [1, this.field],
      [2, this.levels],
      [3, args],
      [7, this.slicer.coords],
      [8, gpu.triangles],
      [9, points],
    ])
    const finish = this.bind(pipelines.finish, [
      [0, this.surfaceParams],
      [3, args],
    ])
    const extract = (pass: GPUComputePassEncoder) => {
      this.device.queue.writeBuffer(this.surfaceParams, 0, this.params(count, capacity))
      this.device.queue.writeBuffer(args, 0, Uint32Array.of(12, 0, 0, 0, 0))
      this.dispatch(pass, pipelines.surface, bind, count)
      pass.setPipeline(pipelines.finish)
      pass.setBindGroup(0, finish)
      pass.dispatchWorkgroups(1)
    }
    return {
      buffers: [points, segments, faces, corners, sizes],
      args,
      layer,
      done: false,
      extract,
    }
  }

  /** The extraction of the cut's lines, when the slice they are of is not the slicer's now. */
  private cutToExtract(): ((pass: GPUComputePassEncoder) => void) | undefined {
    const { slicer } = this
    const { generation, version, slots } = slicer
    if (this.cut?.of?.generation === generation && this.cut.of.version === version) return
    const need = Math.max(this.perSlot * slots, 1)
    if (!this.cut || this.cut.capacity < need) {
      this.dropCut()
      this.cut = this.cutLines(pow2(Math.max(need, CUT_LEAST)))
    }
    const cut = this.cut
    if (cut.group?.version !== version) {
      cut.group = {
        version,
        bind: this.bind(this.pipelines.cut, [
          [0, this.cutParams],
          [1, this.field],
          [2, this.levels],
          [3, cut.args],
          [4, slicer.positions],
          [5, slicer.samples],
          [6, cut.points],
        ]),
      }
    }
    const bind = cut.group.bind
    cut.of = { generation, version }
    return (pass) => {
      this.device.queue.writeBuffer(this.cutParams, 0, this.params(slots, cut.capacity))
      this.device.queue.writeBuffer(cut.args, 0, Uint32Array.of(6, 0, 0, 0, 0))
      this.dispatch(pass, this.pipelines.cut, bind, slots)
      pass.setPipeline(this.pipelines.finish)
      pass.setBindGroup(0, cut.finish)
      pass.dispatchWorkgroups(1)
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
    const layer = this.lines.layer({ kind: 'lifted', positions: points, identity, args }, STYLES)
    const finish = this.bind(this.pipelines.finish, [
      [0, this.cutParams],
      [3, args],
    ])
    return { capacity, points, identity, args, layer, finish }
  }

  private dropCut(): void {
    if (!this.cut) return
    this.cut.layer.destroy()
    for (const buffer of [this.cut.points, this.cut.identity, this.cut.args]) buffer.destroy()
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

  private params(count: number, capacity: number): ArrayBuffer {
    const data = new ArrayBuffer(PARAMS_BYTES)
    const u = new Uint32Array(data)
    u[0] = count
    u[1] = capacity
    u[2] = this.levelCount
    new Float32Array(data)[3] = this.tol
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
