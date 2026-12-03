// The page of the iso-surfaces' end-to-end test (e2e/iso.spec.ts): the iso pass of
// src/gpu3d/iso-pass.ts on the slicer of a mesh the test gives, fed the nodal values as a panel
// feeds them (`GpuSliceColours.inputs`) or the cell values averaged to the vertices on the GPU
// (average-pass.ts), its triangles read back, driven through `window.iso`.
import { acquireDevice } from '../../src/gpu/device'
import { vertexTableInWorker } from '../../src/gpu3d/average'
import { GpuVertexAverage, GpuVertexTable } from '../../src/gpu3d/average-pass'
import { IsoPass, ISO_VERTEX_WGSL, isoLevel, isoNormal } from '../../src/gpu3d/iso-pass'
import { GpuSlicer, type GpuSliceColours } from '../../src/slice/gpu-slice'

/** An extraction read back. */
export interface IsoRead {
  /** What `extract` resolved to: the triangles drawn over all levels. */
  triangles: number
  /** The triangles asked for, and whether they were more than the limit. */
  asked: number
  truncated: boolean
  /** The triangles the buffer holds, its limit, and its version (grows with the buffer). */
  capacity: number
  limit: number
  version: number
  /** The entries of the table of the faces on a level now, and the most it may have. */
  table: number
  tableLimit: number
  /** The vertex count of the draw's indirect arguments. */
  drawn: number
  /** Per level: `[3k, 3]` the vertices of its triangles, um (the slicer's centre added). */
  points: number[][]
  /** Per level: `[3k, 3]` the normals of its vertices. */
  normals: number[][]
}

export interface IsoHarness {
  /** The slicer of the mesh, its vertex average and an iso pass of `options`. */
  load(
    mesh: { vertices: number[]; cells: number[] },
    options?: { capacity?: number; maxTriangles?: number; maxTableEntries?: number },
  ): Promise<void>
  /** The iso-surfaces of `nodal` (NaN: missing) at `levels`, read back. */
  extract(nodal: readonly number[], levels: readonly number[]): Promise<IsoRead>
  /** The cell values `cells` (NaN: missing) averaged to the vertices on the GPU, read back. */
  average(cells: readonly number[]): Promise<number[]>
  /** The iso-surfaces of `cells` averaged to the vertices on the GPU, read back. */
  extractCells(cells: readonly number[], levels: readonly number[]): Promise<IsoRead>
  /**
   * The vertices of the last extraction unpacked by `ISO_VERTEX_WGSL` on the GPU against
   * `isoNormal` and `isoLevel`: the largest difference of a normal's coordinate, and the levels
   * which differ.
   */
  unpackOnGpu(): Promise<{ vertices: number; normal: number; levels: number }>
  /**
   * `extract(first)` and at once `extract(second)`, as two changes of a level in a row: what each
   * resolved to, and the levels and triangles settled.
   */
  overtaken(
    nodal: readonly number[],
    first: readonly number[],
    second: readonly number[],
  ): Promise<{ resolved: number[]; levels: number[]; triangles: number }>
  /** An extraction, the pass destroyed at once: what it resolved to, or its error. */
  destroyedMidway(nodal: readonly number[], levels: readonly number[]): Promise<string>
  /** The median time of `runs` averages of `cells` to the vertices, until the GPU is done, ms. */
  timeAverage(cells: readonly number[], runs: number): Promise<number>
  /** The median time of `runs` extractions, from the call until it resolved, ms. */
  time(nodal: readonly number[], levels: readonly number[], runs: number): Promise<number>
  /**
   * From now on a table of the faces on a level made within an error scope fails as a device
   * without the memory for it fails it (the scope pops an out-of-memory error).
   */
  refuseTables(): void
}

declare global {
  interface Window {
    iso: IsoHarness
  }
}

let device: GPUDevice | undefined
let slicer: GpuSlicer | undefined
let nodalColours: GpuSliceColours | undefined
let cellColours: GpuSliceColours | undefined
let averager: GpuVertexAverage | undefined
let table: GpuVertexTable | undefined
let pass: IsoPass | undefined

// The tables of the faces refused (`refuseTables`): the error scopes open, and whether one of
// them is to pop an out-of-memory error, wrapped where the device has them.
let refusing = false
let scopes = 0
let refused = false
const pushErrorScope = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'pushErrorScope')
  ?.value as (this: GPUDevice, filter: GPUErrorFilter) => undefined
const popErrorScope = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'popErrorScope')
  ?.value as (this: GPUDevice) => Promise<GPUError | null>
const createBuffer = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'createBuffer')
  ?.value as (this: GPUDevice, descriptor: GPUBufferDescriptor) => GPUBuffer
GPUDevice.prototype.pushErrorScope = function (this: GPUDevice, filter) {
  scopes++
  pushErrorScope.call(this, filter)
}
GPUDevice.prototype.popErrorScope = async function (this: GPUDevice) {
  scopes--
  const error = await popErrorScope.call(this)
  if (!refused) return error
  refused = false
  return new GPUOutOfMemoryError('the device has not the memory for the table (refused)')
}
GPUDevice.prototype.createBuffer = function (this: GPUDevice, descriptor) {
  if (refusing && scopes > 0 && descriptor.label === 'iso faces table') refused = true
  return createBuffer.call(this, descriptor)
}

let options: { capacity?: number; maxTriangles?: number; maxTableEntries?: number } = {}
let vertexCount = 0

/** The values buffer of `data`, as a panel's colours hold it. */
function inputsOf(colours: GpuSliceColours | undefined, data: readonly number[]): GPUBuffer {
  if (!colours) throw new Error('load a mesh first')
  colours.set('nodal', Float64Array.from(data), [0, 1])
  const inputs = colours.inputs
  if (!inputs) throw new Error('no inputs')
  return inputs
}

async function readBuffer(source: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
  if (!device) throw new Error('load a mesh first')
  const size = Math.max(4, bytes)
  const target = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(source, 0, target, 0, size)
  device.queue.submit([encoder.finish()])
  await target.mapAsync(GPUMapMode.READ)
  const out = target.getMappedRange().slice(0)
  target.destroy()
  return out
}

async function extractFrom(values: GPUBuffer, levels: readonly number[]): Promise<IsoRead> {
  if (!pass || !slicer) throw new Error('load a mesh first')
  const triangles = await pass.extract(values, levels)
  const read = await pass.read()
  const points: number[][] = levels.map(() => [])
  const normals: number[][] = levels.map(() => [])
  const { centre } = slicer
  for (let k = 0; k < read.levels.length; k++) {
    const level = read.levels[k] ?? 0
    const p = points[level]
    const n = normals[level]
    if (!p || !n) throw new Error(`a vertex of level ${String(level)}`)
    for (let x = 0; x < 3; x++) {
      p.push((read.positions[3 * k + x] ?? NaN) + (centre[x] ?? NaN))
      n.push(read.normals[3 * k + x] ?? NaN)
    }
  }
  return {
    triangles,
    asked: pass.asked,
    truncated: pass.truncated,
    capacity: pass.capacity,
    limit: pass.limit,
    version: pass.version,
    table: pass.tableEntries,
    tableLimit: pass.tableLimit,
    drawn: read.levels.length,
    points,
    normals,
  }
}

/** Unpacks each vertex (`[k, 4]` u32) into (normal, level) by `ISO_VERTEX_WGSL`. */
const UNPACK = `${ISO_VERTEX_WGSL}
@group(0) @binding(0) var<storage, read> packed: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> unpacked: array<vec4f>;
@compute @workgroup_size(64)
fn unpack(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= arrayLength(&packed)) {
    return;
  }
  let w = packed[gid.x].w;
  unpacked[gid.x] = vec4f(iso_normal(w), f32(iso_level(w)));
}`

window.iso = {
  async load(mesh, given = {}) {
    pass?.destroy()
    averager?.destroy()
    nodalColours?.destroy()
    cellColours?.destroy()
    slicer?.destroy()
    device = await acquireDevice()
    options = given
    const vertices = Float64Array.from(mesh.vertices)
    vertexCount = vertices.length / 3
    const cells = Uint32Array.from(mesh.cells)
    slicer = new GpuSlicer(device, vertices, cells, [])
    nodalColours = slicer.colours()
    cellColours = slicer.colours()
    // the table made on its worker, as the renderer makes it
    table?.destroy()
    table = new GpuVertexTable(device, await vertexTableInWorker({ vertices, cells }))
    averager = new GpuVertexAverage(device, table)
    pass = new IsoPass(device, slicer, options)
  },
  extract(nodal, levels) {
    return extractFrom(inputsOf(nodalColours, nodal), levels)
  },
  async average(cells) {
    if (!averager) throw new Error('load a mesh first')
    averager.average(inputsOf(cellColours, cells))
    const nodal = new Float32Array(await readBuffer(averager.nodal, 4 * vertexCount))
    return Array.from(nodal.subarray(0, vertexCount))
  },
  extractCells(cells, levels) {
    if (!averager) throw new Error('load a mesh first')
    averager.average(inputsOf(cellColours, cells))
    return extractFrom(averager.nodal, levels)
  },
  async unpackOnGpu() {
    if (!pass || !device) throw new Error('load a mesh first')
    const raw = await pass.readRaw()
    const count = raw.length / 4
    const d = device
    const input = d.createBuffer({
      size: Math.max(raw.byteLength, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    d.queue.writeBuffer(input, 0, raw as Uint32Array<ArrayBuffer>)
    const output = d.createBuffer({
      size: Math.max(16 * count, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    const pipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: d.createShaderModule({ code: UNPACK }) },
    })
    const encoder = d.createCommandEncoder()
    const compute = encoder.beginComputePass()
    compute.setPipeline(pipeline)
    compute.setBindGroup(
      0,
      d.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: input, size: Math.max(raw.byteLength, 16) } },
          { binding: 1, resource: { buffer: output } },
        ],
      }),
    )
    compute.dispatchWorkgroups(Math.max(1, Math.ceil(count / 64)))
    compute.end()
    d.queue.submit([encoder.finish()])
    const out = new Float32Array(await readBuffer(output, 16 * count))
    input.destroy()
    output.destroy()
    let normal = 0
    let levels = 0
    for (let k = 0; k < count; k++) {
      const packed = raw[4 * k + 3] ?? 0
      const n = isoNormal(packed)
      for (let x = 0; x < 3; x++) {
        normal = Math.max(normal, Math.abs((out[4 * k + x] ?? NaN) - (n[x] ?? NaN)))
      }
      if (out[4 * k + 3] !== isoLevel(packed)) levels++
    }
    return { vertices: count, normal, levels }
  },
  async overtaken(nodal, first, second) {
    if (!pass) throw new Error('load a mesh first')
    const values = inputsOf(nodalColours, nodal)
    const resolved = await Promise.all([pass.extract(values, first), pass.extract(values, second)])
    return { resolved, levels: [...pass.levels], triangles: pass.triangles }
  },
  async destroyedMidway(nodal, levels) {
    if (!pass || !slicer || !device) throw new Error('load a mesh first')
    const doomed = pass
    const extraction = doomed.extract(inputsOf(nodalColours, nodal), levels)
    doomed.destroy()
    pass = new IsoPass(device, slicer, options)
    try {
      return `resolved ${String(await extraction)}`
    } catch (error) {
      return `rejected ${String(error)}`
    }
  },
  async timeAverage(cells, runs) {
    if (!averager || !device) throw new Error('load a mesh first')
    const values = inputsOf(cellColours, cells)
    const times: number[] = []
    for (let r = 0; r <= runs; r++) {
      const start = performance.now()
      averager.average(values)
      await device.queue.onSubmittedWorkDone()
      if (r > 0) times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
  async time(nodal, levels, runs) {
    if (!pass) throw new Error('load a mesh first')
    const values = inputsOf(nodalColours, nodal)
    await pass.extract(values, levels)
    const times: number[] = []
    for (let r = 0; r < runs; r++) {
      const start = performance.now()
      await pass.extract(values, levels)
      times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
  refuseTables() {
    refusing = true
  },
}
