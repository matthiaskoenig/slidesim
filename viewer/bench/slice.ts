// The page of the 3D renderer benchmark (bench/README.md), driven by bench/run.ts through
// `window.bench`: one candidate per page, fed a result/4 store of tetrahedra.
//   A: the CPU slice (src/slice/slice.ts) in a Web Worker, drawn by the viewer's mesh and line
//      passes;
//   B: the slice in a WebGPU compute shader (src/slice/gpu-slice.ts), drawn by the same passes
//      from its buffers with indirect draws, nothing read back;
//   C: vtk.js (bench/vtk.ts) drawing A's slice as poly data, in its WebGL2 view (C) or its
//      WebGPU view (C-webgpu).
// Every time is from the call to the frame done on the GPU, ms.
import { acquireDevice } from '../src/gpu/device'
import { normalise } from '../src/gpu/geometry'
import { tagNamesOf } from '../src/gpu/style'
import { GpuSlicer, planeCentre, type GpuSliceColours } from '../src/slice/gpu-slice'
import { planeAxes, sliceValues, type Slice } from '../src/slice/slice'
import type { Mesh } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'
import { SliceFrame } from './frame'
import { VtkSlice, type VtkApi } from './vtk'
import type { MeshMessage, SliceReply } from './worker'

export type CandidateName = 'A' | 'B' | 'C' | 'C-webgpu'

export interface BenchConfig {
  /** The store, a URL. */
  store: string
  candidate: CandidateName
  /** Opens of the store (each with the first slice). */
  loads: number
  /** Repetitions of the time steps and pans. */
  repeats: number
  /** Positions of the slider. */
  moves: number
}

export interface BenchResult {
  candidate: CandidateName
  adapter: { vendor: string; architecture: string; description: string; fallback: boolean }
  webgl: string
  tetrahedra: number
  vertices: number
  /** ms, one per open: the store's mesh and first field read, the candidate set up. */
  load: number[]
  /** ms, one per open: the slice at mid-height drawn. */
  first: number[]
  /** ms per slider position: the slice at it, with the field, drawn. */
  move: number[]
  /** ms per move: the slice alone (in the worker for A and C). */
  sliceOnly: number[]
  /** ms per time step: a new field on the same plane, drawn. */
  step: number[]
  /** ms per time step of the cell values. */
  cellStep: number[]
  /** ms per pan, drawn. */
  pan: number[]
  /** The triangles of the slice at mid-height (A, C; B draws its slots). */
  triangles: number
  /** Bytes of the JS heap of the page after a collection (the worker's not included). */
  heap: number
  /** Bytes of the worker's copy of the mesh (A, C). */
  workerBytes: number
  /** Bytes of the GPU buffers alive (WebGPU buffers; WebGL buffers for C). */
  gpu: number
  /** B: whether every slice fitted the slots. */
  fitted: boolean
  /** The check of the slice at mid-height: its area, um^2 (the box's side squared). */
  area: number
  /** The largest error of its normalised values against the linear field S at time 0. */
  valueError: number
}

declare global {
  interface Window {
    bench: { run(config: BenchConfig): Promise<BenchResult> }
  }
  interface Performance {
    memory?: { usedJSHeapSize: number }
  }
}

// ---- the bytes of the GPU buffers alive, WebGPU and WebGL ----
const live = new Map<object, number>()
{
  const create = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'createBuffer')?.value as (
    this: GPUDevice,
    descriptor: GPUBufferDescriptor,
  ) => GPUBuffer
  GPUDevice.prototype.createBuffer = function (descriptor) {
    const buffer = create.call(this, descriptor)
    live.set(buffer, descriptor.size)
    return buffer
  }
  const destroy = Object.getOwnPropertyDescriptor(GPUBuffer.prototype, 'destroy')?.value as (
    this: GPUBuffer,
  ) => undefined
  GPUBuffer.prototype.destroy = function () {
    live.delete(this)
    destroy.call(this)
  }
  const gl = WebGL2RenderingContext.prototype
  const bufferData = Object.getOwnPropertyDescriptor(gl, 'bufferData')?.value as (
    this: WebGL2RenderingContext,
    ...args: unknown[]
  ) => void
  gl.bufferData = function (this: WebGL2RenderingContext, ...args: unknown[]) {
    const [target, data] = args as [number, number | ArrayBufferView | null]
    const binding =
      target === this.ARRAY_BUFFER ? this.ARRAY_BUFFER_BINDING : this.ELEMENT_ARRAY_BUFFER_BINDING
    const bound = this.getParameter(binding) as WebGLBuffer | null
    if (bound) live.set(bound, typeof data === 'number' ? data : (data?.byteLength ?? 0))
    bufferData.apply(this, args)
  }
  const deleteBuffer = Object.getOwnPropertyDescriptor(gl, 'deleteBuffer')?.value as (
    this: WebGL2RenderingContext,
    buffer: WebGLBuffer | null,
  ) => void
  gl.deleteBuffer = function (this: WebGL2RenderingContext, buffer: WebGLBuffer | null) {
    if (buffer) live.delete(buffer)
    deleteBuffer.call(this, buffer)
  }
}
const gpuBytes = () => [...live.values()].reduce((sum, bytes) => sum + bytes, 0)

const SIZE = { width: 800, height: 600 }
const FIELD = 'S'
const CELLS = 'protein'

interface Values {
  kind: 'nodal' | 'cells'
  data: Float64Array
  range: readonly [number, number]
}

interface Candidate {
  setup(mesh: Mesh): Promise<void>
  /** Slices, colours by `values`, draws. */
  slice(axis: 0 | 1 | 2, position: number, values: Values): Promise<void>
  /** New values on the same plane, drawn. */
  values(values: Values): Promise<void>
  pan(dx: number, dy: number): Promise<void>
  /** ms of the last slice alone. */
  sliceMs(): number
  triangles(): number
  workerBytes(): number
  fitted(): Promise<boolean>
  /** The points (`[p, 2]` um), triangles and normalised values (per point) of the last slice. */
  read(): Promise<{ points: Float64Array; triangles: Uint32Array; values: Float32Array }>
  destroy(): void
}

/** The box of the mesh in the plane of `axis`. */
function planeBox(vertices: Float64Array, axis: 0 | 1 | 2): [[number, number], [number, number]] {
  const [u, w] = planeAxes(axis)
  const min: [number, number] = [Infinity, Infinity]
  const max: [number, number] = [-Infinity, -Infinity]
  for (let v = 0; v < vertices.length; v += 3) {
    const a = vertices[v + u] ?? 0
    const b = vertices[v + w] ?? 0
    min[0] = Math.min(min[0], a)
    min[1] = Math.min(min[1], b)
    max[0] = Math.max(max[0], a)
    max[1] = Math.max(max[1], b)
  }
  return [min, max]
}

/** A and C: the slice from the worker. */
class WorkerSlicer {
  private worker: Worker | undefined
  private next = 0
  private bytes = 0
  last: SliceReply | undefined

  async setup(mesh: Mesh): Promise<void> {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    const message: MeshMessage = {
      kind: 'mesh',
      vertices: mesh.vertices.slice(),
      cells: mesh.cells.slice(),
      facets: mesh.facets.map(({ name, vertices }) => ({ name, vertices: vertices.slice() })),
    }
    this.bytes =
      message.vertices.byteLength +
      message.cells.byteLength +
      message.facets.reduce((sum, f) => sum + f.vertices.byteLength, 0)
    const worker = this.worker
    await new Promise<void>((resolve) => {
      worker.onmessage = () => {
        resolve()
      }
      worker.postMessage(message, [
        message.vertices.buffer,
        message.cells.buffer,
        ...message.facets.map((f) => f.vertices.buffer),
      ])
    })
  }

  slice(axis: 0 | 1 | 2, position: number): Promise<SliceReply> {
    const worker = this.worker
    if (!worker) throw new Error('no worker')
    const id = this.next++
    return new Promise((resolve) => {
      worker.onmessage = (event: MessageEvent<SliceReply>) => {
        if (event.data.id !== id) return
        this.last = event.data
        resolve(event.data)
      }
      worker.postMessage({ kind: 'slice', id, axis, position })
    })
  }

  workerBytes(): number {
    return this.bytes
  }

  destroy(): void {
    this.worker?.terminate()
  }
}

/** The values of `values` at the slice: per point, or per triangle from its tetrahedron. */
function valuesOf(slice: Slice, values: Values): Float64Array {
  if (values.kind === 'nodal') return sliceValues(slice, values.data)
  const out = new Float64Array(slice.tet.length)
  for (let q = 0; q < out.length; q++) out[q] = values.data[slice.tet[q] ?? 0] ?? NaN
  return out
}

/** A and C: the last slice of the worker, its values normalised. */
function readCpu(
  slicer: WorkerSlicer,
  values: Values | undefined,
): Awaited<ReturnType<Candidate['read']>> {
  const slice = slicer.last?.slice
  if (!slice || !values) throw new Error('no slice')
  return {
    points: slice.points,
    triangles: slice.triangles,
    values: normalise(sliceValues(slice, values.data), values.range[0], values.range[1]),
  }
}

/**
 * The area of the triangles of a slice of z = `z`, and the largest error of its normalised
 * values against the field S of the fixture at time 0 (scripts/fixture-result.ts `box3dField`,
 * linear: `(x + 2 y + 3 z) / 1000`).
 */
function check(
  slice: Awaited<ReturnType<Candidate['read']>>,
  z: number,
  range: readonly [number, number],
): { area: number; valueError: number } {
  const { points: P, triangles: T, values } = slice
  let area = 0
  for (let q = 0; q < T.length; q += 3) {
    const i = T[q] ?? 0
    const j = T[q + 1] ?? 0
    const k = T[q + 2] ?? 0
    const ax = P[2 * i] ?? 0
    const ay = P[2 * i + 1] ?? 0
    area +=
      Math.abs(
        ((P[2 * j] ?? 0) - ax) * ((P[2 * k + 1] ?? 0) - ay) -
          ((P[2 * k] ?? 0) - ax) * ((P[2 * j + 1] ?? 0) - ay),
      ) / 2
  }
  let valueError = 0
  for (let p = 0; p < values.length; p++) {
    const S = ((P[2 * p] ?? 0) + 2 * (P[2 * p + 1] ?? 0) + 3 * z) / 1000
    const exact = (S - range[0]) / (range[1] - range[0])
    valueError = Math.max(valueError, Math.abs((values[p] ?? NaN) - exact))
  }
  return { area, valueError }
}

class CandidateA implements Candidate {
  private readonly slicer = new WorkerSlicer()
  private frame: SliceFrame | undefined
  private axis: 0 | 1 | 2 | undefined
  private mesh: Mesh | undefined

  constructor(private readonly device: GPUDevice) {}

  async setup(mesh: Mesh): Promise<void> {
    this.mesh = mesh
    const canvas = document.querySelector<HTMLCanvasElement>('#gpu')
    const context = canvas?.getContext('webgpu')
    if (!context) throw new Error('no webgpu canvas')
    this.frame = new SliceFrame(this.device, context, SIZE, tagNamesOf(mesh))
    await this.slicer.setup(mesh)
  }

  private values0: Values | undefined

  async slice(axis: 0 | 1 | 2, position: number, values: Values): Promise<void> {
    this.values0 = values
    const frame = this.frame
    if (!frame || !this.mesh) throw new Error('not set up')
    if (axis !== this.axis) {
      frame.setBounds(...planeBox(this.mesh.vertices, axis))
      this.axis = axis
    }
    const reply = await this.slicer.slice(axis, position)
    frame.setCpuSlice(reply.slice.points, reply.slice.triangles, reply.outlines)
    this.colour(reply.slice, values)
    await frame.draw()
  }

  async values(values: Values): Promise<void> {
    const slice = this.slicer.last?.slice
    if (!slice || !this.frame) throw new Error('no slice')
    this.colour(slice, values)
    await this.frame.draw()
  }

  private colour(slice: Slice, values: Values): void {
    const data = valuesOf(slice, values)
    this.frame?.setCpuValues(
      normalise(data, values.range[0], values.range[1]),
      values.kind === 'cells',
    )
  }

  async pan(dx: number, dy: number): Promise<void> {
    if (!this.frame) throw new Error('not set up')
    this.frame.view.panBy(dx, dy)
    await this.frame.draw()
  }

  sliceMs(): number {
    return this.slicer.last?.ms ?? NaN
  }

  triangles(): number {
    return (this.slicer.last?.slice.triangles.length ?? 0) / 3
  }

  workerBytes(): number {
    return this.slicer.workerBytes()
  }

  fitted(): Promise<boolean> {
    return Promise.resolve(true)
  }

  read(): ReturnType<Candidate['read']> {
    return Promise.resolve(readCpu(this.slicer, this.values0))
  }

  destroy(): void {
    this.slicer.destroy()
    this.frame?.destroy()
  }
}

class CandidateB implements Candidate {
  private frame: SliceFrame | undefined
  private slicer: GpuSlicer | undefined
  private colours: GpuSliceColours | undefined
  private axis: 0 | 1 | 2 | undefined
  private mesh: Mesh | undefined
  private shown = false
  private allFitted = true

  constructor(private readonly device: GPUDevice) {}

  async setup(mesh: Mesh): Promise<void> {
    this.mesh = mesh
    const canvas = document.querySelector<HTMLCanvasElement>('#gpu')
    const context = canvas?.getContext('webgpu')
    if (!context) throw new Error('no webgpu canvas')
    this.frame = new SliceFrame(this.device, context, SIZE, tagNamesOf(mesh))
    this.slicer = new GpuSlicer(this.device, mesh.vertices, mesh.cells, mesh.facets)
    this.colours = this.slicer.colours()
    await this.device.queue.onSubmittedWorkDone()
  }

  async slice(axis: 0 | 1 | 2, position: number, values: Values): Promise<void> {
    const { frame, slicer, colours, mesh } = this
    if (!frame || !slicer || !colours || !mesh) throw new Error('not set up')
    if (axis !== this.axis) {
      frame.setBounds(...planeBox(mesh.vertices, axis))
      this.axis = axis
    }
    if (!this.shown || colours.mode !== values.kind) this.set(values)
    slicer.slice(axis, position)
    colours.gather()
    if (!this.shown) {
      frame.setGpuSlice(
        slicer,
        colours,
        mesh.facets.map((f) => f.name),
      )
      this.shown = true
    }
    await frame.draw()
  }

  private set(values: Values): void {
    this.colours?.set(values.kind, values.data, values.range)
  }

  async values(values: Values): Promise<void> {
    const { frame, colours } = this
    if (!frame || !colours) throw new Error('not set up')
    const mode = colours.mode
    this.set(values)
    colours.gather()
    if (mode !== colours.mode) frame.setGpuMode(colours)
    await frame.draw()
  }

  async pan(dx: number, dy: number): Promise<void> {
    if (!this.frame) throw new Error('not set up')
    this.frame.view.panBy(dx, dy)
    await this.frame.draw()
  }

  /** The slice and the draw are one submission: not apart. */
  sliceMs(): number {
    return NaN
  }

  triangles(): number {
    return NaN
  }

  workerBytes(): number {
    return 0
  }

  async fitted(): Promise<boolean> {
    const { slicer, frame, mesh } = this
    if (!slicer || !frame || !mesh) return false
    const fits = await slicer.fit()
    if (!fits && this.colours) {
      this.colours.gather()
      frame.setGpuSlice(
        slicer,
        this.colours,
        mesh.facets.map((f) => f.name),
      )
      this.allFitted = false
    }
    return this.allFitted
  }

  async read(): ReturnType<Candidate['read']> {
    const { slicer, axis } = this
    if (!slicer || axis === undefined) throw new Error('no slice')
    const { slots, points: relative, values } = await slicer.read(this.colours)
    const [cu, cw] = planeCentre(slicer.centre, axis)
    const points = new Float64Array(relative.length)
    for (let k = 0; k < points.length; k += 2) {
      points[k] = (relative[k] ?? 0) + cu
      points[k + 1] = (relative[k + 1] ?? 0) + cw
    }
    const triangles = new Uint32Array(6 * slots)
    for (let q = 0; q < slots; q++) {
      triangles.set([4 * q, 4 * q + 1, 4 * q + 2, 4 * q, 4 * q + 2, 4 * q + 3], 6 * q)
    }
    return { points, triangles, values }
  }

  destroy(): void {
    this.colours?.destroy()
    this.slicer?.destroy()
    this.frame?.destroy()
  }
}

class CandidateC implements Candidate {
  private readonly slicer = new WorkerSlicer()
  private vtk: VtkSlice | undefined

  constructor(private readonly api: VtkApi) {}

  async setup(mesh: Mesh): Promise<void> {
    const container = document.querySelector<HTMLElement>('#vtk')
    if (!container) throw new Error('no vtk container')
    this.vtk = new VtkSlice(container, this.api, SIZE, tagNamesOf(mesh))
    await Promise.all([this.vtk.ready(), this.slicer.setup(mesh)])
  }

  private values0: Values | undefined

  async slice(axis: 0 | 1 | 2, position: number, values: Values): Promise<void> {
    this.values0 = values
    const vtk = this.vtk
    if (!vtk) throw new Error('not set up')
    const reply = await this.slicer.slice(axis, position)
    vtk.setSlice(reply.slice.points, reply.slice.triangles, reply.outlines)
    vtk.setValues(valuesOf(reply.slice, values), values.kind === 'cells', values.range)
    await vtk.render()
  }

  async values(values: Values): Promise<void> {
    const slice = this.slicer.last?.slice
    if (!slice || !this.vtk) throw new Error('no slice')
    this.vtk.setValues(valuesOf(slice, values), values.kind === 'cells', values.range)
    await this.vtk.render()
  }

  async pan(dx: number, dy: number): Promise<void> {
    if (!this.vtk) throw new Error('not set up')
    this.vtk.pan(dx, dy)
    await this.vtk.render()
  }

  sliceMs(): number {
    return this.slicer.last?.ms ?? NaN
  }

  triangles(): number {
    return (this.slicer.last?.slice.triangles.length ?? 0) / 3
  }

  workerBytes(): number {
    return this.slicer.workerBytes()
  }

  fitted(): Promise<boolean> {
    return Promise.resolve(true)
  }

  read(): ReturnType<Candidate['read']> {
    return Promise.resolve(readCpu(this.slicer, this.values0))
  }

  destroy(): void {
    this.slicer.destroy()
    this.vtk?.destroy()
  }
}

/** The smallest and the largest finite value. */
function rangeOf(values: Float64Array): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  return [lo, hi]
}

async function timed(fn: () => Promise<void>): Promise<number> {
  const start = performance.now()
  await fn()
  return performance.now() - start
}

async function run(config: BenchConfig): Promise<BenchResult> {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  const gl = document.createElement('canvas').getContext('webgl2')
  const debug = gl?.getExtension('WEBGL_debug_renderer_info')
  const webgl = gl && debug ? String(gl.getParameter(debug.UNMASKED_RENDERER_WEBGL)) : 'none'
  const ownDevice = config.candidate === 'A' || config.candidate === 'B'
  const device = ownDevice ? await acquireDevice() : undefined
  const make = (): Candidate => {
    if (ownDevice && !device) throw new Error('no device')
    switch (config.candidate) {
      case 'A':
        return new CandidateA(device ?? ({} as GPUDevice))
      case 'B':
        return new CandidateB(device ?? ({} as GPUDevice))
      case 'C':
        return new CandidateC('WebGL')
      case 'C-webgpu':
        return new CandidateC('WebGPU')
    }
  }
  const load: number[] = []
  const first: number[] = []
  let candidate: Candidate | undefined
  let mesh: Mesh | undefined
  let field: Values | undefined
  let triangles = 0
  const mid = (vertices: Float64Array) => {
    let lo = Infinity
    let hi = -Infinity
    for (let v = 2; v < vertices.length; v += 3) {
      lo = Math.min(lo, vertices[v] ?? 0)
      hi = Math.max(hi, vertices[v] ?? 0)
    }
    return [lo, hi] as const
  }
  let source: Awaited<ReturnType<typeof openZarrResult>> | undefined
  for (let i = 0; i < config.loads; i++) {
    candidate?.destroy()
    candidate = undefined
    source = undefined
    // Chromium with --js-flags=--expose-gc
    globalThis.gc?.()
    const next = make()
    let opened: Awaited<ReturnType<typeof openZarrResult>> | undefined
    let nodal: Float64Array | undefined
    load.push(
      await timed(async () => {
        opened = await openZarrResult(config.store)
        nodal = await opened.field(FIELD, 0)
        await next.setup(opened.mesh)
      }),
    )
    if (!opened || !nodal) throw new Error('not opened')
    source = opened
    mesh = opened.mesh
    candidate = next
    field = { kind: 'nodal', data: nodal, range: rangeOf(nodal) }
    const [lo, hi] = mid(mesh.vertices)
    const values = field
    first.push(await timed(() => next.slice(2, (lo + hi) / 2, values)))
    triangles = next.triangles()
  }
  if (!candidate || !mesh || !field || !source) throw new Error('no load')
  const fitted = await candidate.fitted()
  const mid0 = mid(mesh.vertices)
  const z0 = (mid0[0] + mid0[1]) / 2
  const { area, valueError } = check(await candidate.read(), z0, field.range)
  const [lo, hi] = mid(mesh.vertices)
  const T = source.written()
  const fields = await Promise.all(Array.from({ length: T }, (_, t) => source.field(FIELD, t)))
  const cells = await Promise.all(Array.from({ length: T }, (_, t) => source.cells(CELLS, t)))
  const fieldRange = rangeOf(Float64Array.from(fields.flatMap((f) => [...rangeOf(f)])))
  const cellRange = rangeOf(Float64Array.from(cells.flatMap((f) => [...rangeOf(f)])))
  const nodalAt = (t: number): Values => ({
    kind: 'nodal',
    data: fields[t % T] ?? new Float64Array(),
    range: fieldRange,
  })

  // the slider dragged from bottom to top, the field of time 0
  const move: number[] = []
  const sliceOnly: number[] = []
  for (let k = 0; k < config.moves; k++) {
    const z = lo + (hi - lo) * (0.01 + (0.98 * k) / Math.max(config.moves - 1, 1))
    move.push(await timed(() => candidate.slice(2, z, nodalAt(0))))
    sliceOnly.push(candidate.sliceMs())
  }
  // back to an inner plane for the time steps and pans
  await candidate.slice(2, lo + 0.37 * (hi - lo), nodalAt(0))
  const step: number[] = []
  for (let k = 0; k < config.repeats; k++) {
    step.push(await timed(() => candidate.values(nodalAt(k + 1))))
  }
  const cellStep: number[] = []
  for (let k = 0; k < config.repeats; k++) {
    const data = cells[(k + 1) % T] ?? new Float64Array()
    cellStep.push(await timed(() => candidate.values({ kind: 'cells', data, range: cellRange })))
  }
  await candidate.values(nodalAt(0))
  const pan: number[] = []
  for (let k = 0; k < config.repeats; k++) {
    const d = k % 2 === 0 ? 7 : -7
    pan.push(await timed(() => candidate.pan(d, d / 2)))
  }
  const allFitted = fitted && (await candidate.fitted())
  globalThis.gc?.()
  await new Promise((resolve) => setTimeout(resolve, 100))
  const info = adapter?.info
  return {
    candidate: config.candidate,
    adapter: {
      vendor: info?.vendor ?? '',
      architecture: info?.architecture ?? '',
      description: info?.description ?? '',
      fallback: info?.isFallbackAdapter ?? false,
    },
    webgl,
    tetrahedra: mesh.cells.length / 4,
    vertices: mesh.vertices.length / 3,
    load,
    first,
    move,
    sliceOnly,
    step,
    cellStep,
    pan,
    triangles,
    heap: performance.memory?.usedJSHeapSize ?? NaN,
    workerBytes: candidate.workerBytes(),
    gpu: gpuBytes(),
    fitted: allFitted,
    area,
    valueError,
  }
}

window.bench = { run }
