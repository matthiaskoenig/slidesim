// Flow lines of a stored velocity (shaders/flowlines.wgsl): streamlines traced on the GPU by RK4
// through the atlas from seeds, both ways, each step a segment of a buffer drawn as lines coloured
// by the speed. `trace` runs again where the seeds, the level or the bricks change; `draw` only
// draws. The arrows (arrows.ts) share the shader and the drawing.
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../../src/gpu/colormap'
import { ATLAS_WGSL, type Atlas, type PageTable } from './atlas'
import { ISO_DEPTH, ISO_SAMPLES } from './iso-pass'
import flowCode from './shaders/flowlines.wgsl?raw'

/** The velocity's three page tables: x, y and z, of one store (one grid, the same levels). */
export type VelocityTables = [PageTable, PageTable, PageTable]

/** The flow's uniform (flowlines.wgsl `Flow`). */
export const FLOW_BYTES = 64

/** The flow lines' and arrows' frame: the camera and the speed's colours. */
export interface FlowFrame {
  viewProj: Float32Array
  /** The speed's range, um/s. */
  range: [number, number]
  log: boolean
  colormap: ColormapName
}

const DRAW_SHADER = /* wgsl */ `
struct Draw { viewProj: mat4x4f, range: vec2f, logMode: u32, pad: u32 }
@group(0) @binding(0) var<uniform> frame: Draw;
@group(0) @binding(1) var<storage, read> segments: array<vec4f>;
@group(0) @binding(2) var colormap: texture_2d<f32>;
struct Out { @builtin(position) clip: vec4f, @location(0) speed: f32 }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
  let v = segments[i];
  var out: Out;
  // a segment past a stop lies beyond the far plane: drawn as nothing
  out.clip = select(frame.viewProj * vec4f(v.xyz, 1.0), vec4f(0.0, 0.0, 2.0, 1.0), v.w < 0.0);
  out.speed = v.w;
  return out;
}
fn normalized(v: f32) -> f32 {
  let lo = frame.range.x;
  let hi = frame.range.y;
  if (frame.logMode == 1u) {
    if (v <= 0.0 || lo <= 0.0 || hi <= lo) { return 0.0; }
    return clamp((log2(v) - log2(lo)) / (log2(hi) - log2(lo)), 0.0, 1.0);
  }
  if (hi <= lo) { return 0.0; }
  return clamp((v - lo) / (hi - lo), 0.0, 1.0);
}
@fragment
fn fs(in: Out) -> @location(0) vec4f {
  let index = i32(floor(normalized(in.speed) * 255.0 + 0.5));
  return vec4f(textureLoad(colormap, vec2i(index, 0), 0).rgb, 1.0);
}
`

/**
 * The bind group of the velocity's tables for a pipeline of flowlines.wgsl: the atlas, x's pages
 * and table (atlas.wgsl's own bindings) and y's and z's pages.
 */
export function velocityGroup(
  device: GPUDevice,
  atlas: Atlas,
  layout: GPUBindGroupLayout,
  tables: VelocityTables,
): GPUBindGroup {
  const [x, y, z] = tables
  return device.createBindGroup({
    label: 'voxel velocity',
    layout,
    entries: [
      { binding: 0, resource: atlas.texture.createView() },
      { binding: 1, resource: { buffer: x.buffer } },
      { binding: 2, resource: { buffer: x.uniform } },
      { binding: 3, resource: { buffer: y.buffer } },
      { binding: 4, resource: { buffer: z.buffer } },
    ],
  })
}

/** The shader module of the flow's compute passes. */
export function flowModule(device: GPUDevice): GPUShaderModule {
  return device.createShaderModule({ label: 'voxel flow', code: ATLAS_WGSL + flowCode })
}

/**
 * Draws the segments of a buffer of flowlines.wgsl (two vertices per segment, the speed in w):
 * without depth, or with depth among the iso-surfaces (in the iso view's multisampled pass).
 */
export class SegmentDrawer {
  readonly #device: GPUDevice
  readonly #pipeline: GPURenderPipeline
  readonly #depthPipeline: GPURenderPipeline
  readonly #uniform: GPUBuffer
  readonly #colormaps = new Map<ColormapName, GPUTexture>()

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.#device = device
    const module = device.createShaderModule({ label: 'voxel flow draw', code: DRAW_SHADER })
    const layout = device.createBindGroupLayout({
      label: 'voxel flow draw',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    })
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
    const make = (depth: boolean) =>
      device.createRenderPipeline({
        label: depth ? 'voxel flow draw with depth' : 'voxel flow draw',
        layout: pipelineLayout,
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'line-list' },
        ...(depth
          ? {
              depthStencil: { format: ISO_DEPTH, depthWriteEnabled: true, depthCompare: 'less' },
              multisample: { count: ISO_SAMPLES },
            }
          : {}),
      })
    this.#pipeline = make(false)
    this.#depthPipeline = make(true)
    this.#uniform = device.createBuffer({
      label: 'voxel flow draw',
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  #colormap(name: ColormapName): GPUTexture {
    let texture = this.#colormaps.get(name)
    if (!texture) {
      texture = this.#device.createTexture({
        label: `voxel flow colormap ${name}`,
        size: [COLORMAP_SIZE, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      this.#device.queue.writeTexture(
        { texture },
        colormaps[name] as Uint8Array<ArrayBuffer>,
        { bytesPerRow: COLORMAP_SIZE * 4 },
        [COLORMAP_SIZE, 1],
      )
      this.#colormaps.set(name, texture)
    }
    return texture
  }

  /** Draws `count` vertices of `segments` (a line list) into `pass`. */
  draw(
    pass: GPURenderPassEncoder,
    segments: GPUBuffer,
    count: number,
    frame: FlowFrame,
    depth = false,
  ): void {
    if (count === 0) return
    const data = new ArrayBuffer(80)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.viewProj, 0)
    f[16] = frame.range[0]
    f[17] = frame.range[1]
    u[18] = frame.log ? 1 : 0
    this.#device.queue.writeBuffer(this.#uniform, 0, data)
    const pipeline = depth ? this.#depthPipeline : this.#pipeline
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      this.#device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#uniform } },
          { binding: 1, resource: { buffer: segments } },
          { binding: 2, resource: this.#colormap(frame.colormap).createView() },
        ],
      }),
    )
    pass.draw(count)
  }

  destroy(): void {
    this.#uniform.destroy()
    for (const t of this.#colormaps.values()) t.destroy()
  }
}

/** Reads `bytes` of `buffer` back (for the tests). */
export async function readBack(
  device: GPUDevice,
  buffer: GPUBuffer,
  bytes: number,
): Promise<Float32Array> {
  const read = device.createBuffer({
    size: Math.max(16, bytes),
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(buffer, 0, read, 0, bytes)
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const out = new Float32Array(read.getMappedRange().slice(0, bytes))
  read.unmap()
  read.destroy()
  return out
}

/** The steps of a flow line, both ways together. */
export const FLOW_STEPS = 256

export class FlowLines {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  readonly #pipeline: GPUComputePipeline
  readonly #uniform: GPUBuffer
  readonly #drawer: SegmentDrawer
  #seeds: GPUBuffer | undefined
  #lines: GPUBuffer | undefined
  #count = 0

  constructor(device: GPUDevice, atlas: Atlas, format: GPUTextureFormat) {
    this.#device = device
    this.#atlas = atlas
    this.#pipeline = device.createComputePipeline({
      label: 'voxel flow lines',
      layout: 'auto',
      compute: { module: flowModule(device), entryPoint: 'trace' },
    })
    this.#uniform = device.createBuffer({
      label: 'voxel flow lines',
      size: FLOW_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.#drawer = new SegmentDrawer(device, format)
  }

  /** The vertices of the last trace (two per step of every seed). */
  get count(): number {
    return this.#count
  }

  /**
   * Traces the lines through `seeds` (x, y, z per seed, um) of the velocity `tables` at `level`
   * (or coarser where a brick has not arrived): `steps` steps of `stepUm` each, half each way.
   */
  trace(
    tables: VelocityTables,
    level: number,
    seeds: Float32Array,
    steps: number,
    stepUm: number,
  ): void {
    const device = this.#device
    const n = Math.floor(seeds.length / 3)
    const half = Math.max(1, Math.floor(steps / 2))
    for (const t of tables) t.syncKeeping(device, this.#atlas.axes[0], this.#atlas.axes[1])
    const seedData = new Float32Array(Math.max(1, n) * 4)
    for (let i = 0; i < n; i++) seedData.set(seeds.subarray(3 * i, 3 * i + 3), 4 * i)
    const lineBytes = Math.max(16, n * 2 * half * 2 * 16)
    if (!this.#seeds || this.#seeds.size < seedData.byteLength) {
      this.#seeds?.destroy()
      this.#seeds = device.createBuffer({
        label: 'voxel flow seeds',
        size: seedData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
    }
    if (!this.#lines || this.#lines.size < lineBytes) {
      this.#lines?.destroy()
      this.#lines = device.createBuffer({
        label: 'voxel flow lines',
        size: lineBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
    }
    device.queue.writeBuffer(this.#seeds, 0, seedData)
    const data = new ArrayBuffer(FLOW_BYTES)
    const u = new Uint32Array(data)
    const f = new Float32Array(data)
    u[0] = level
    u[1] = 2 * half
    u[2] = n
    f[4] = stepUm
    device.queue.writeBuffer(this.#uniform, 0, data)
    const encoder = device.createCommandEncoder({ label: 'voxel flow lines' })
    const pass = encoder.beginComputePass()
    if (n > 0) {
      pass.setPipeline(this.#pipeline)
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: this.#pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.#uniform } },
            { binding: 1, resource: { buffer: this.#seeds } },
            { binding: 2, resource: { buffer: this.#lines } },
          ],
        }),
      )
      pass.setBindGroup(
        1,
        velocityGroup(device, this.#atlas, this.#pipeline.getBindGroupLayout(1), tables),
      )
      pass.dispatchWorkgroups(Math.ceil(n / 64))
    }
    pass.end()
    device.queue.submit([encoder.finish()])
    this.#count = n * 2 * half * 2
  }

  /** The segments of the last trace (x, y, z, speed per vertex; speed -1 past a stop). */
  async read(): Promise<Float32Array> {
    if (!this.#lines || this.#count === 0) return new Float32Array(0)
    return readBack(this.#device, this.#lines, this.#count * 16)
  }

  draw(pass: GPURenderPassEncoder, frame: FlowFrame, depth = false): void {
    if (this.#lines) this.#drawer.draw(pass, this.#lines, this.#count, frame, depth)
  }

  /** The GPU memory of its buffers, bytes. */
  get bytes(): number {
    return (this.#lines?.size ?? 0) + (this.#seeds?.size ?? 0)
  }

  destroy(): void {
    this.#uniform.destroy()
    this.#seeds?.destroy()
    this.#lines?.destroy()
    this.#drawer.destroy()
  }
}
