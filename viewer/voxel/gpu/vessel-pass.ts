// The vessel trees of a voxel store (`vessels/`) as lines in the 3D view: each piece from its
// start to its end, coloured by its lumen concentration of the panel's field through the colormap
// where the store has it, else by its tree.
import { sampleColormap, colormaps, type ColormapName } from '../../src/gpu/colormap'
import type { Vessels } from '../../src/source/types'
import { ISO_DEPTH } from './iso-pass'

const SHADER = /* wgsl */ `
struct Frame { viewProj: mat4x4f }
@group(0) @binding(0) var<uniform> frame: Frame;
struct Out { @builtin(position) clip: vec4f, @location(0) colour: vec4f }
@vertex
fn vs(@location(0) p: vec3f, @location(1) colour: vec4f) -> Out {
  var out: Out;
  out.clip = frame.viewProj * vec4f(p, 1.0);
  out.colour = colour;
  return out;
}
@fragment
fn fs(in: Out) -> @location(0) vec4f { return in.colour; }
`

/** The colours of the trees A, P, V, B (and others), RGBA 0..1. */
const TREE_COLOURS: [number, number, number, number][] = [
  [0.85, 0.2, 0.2, 1],
  [0.6, 0.3, 0.8, 1],
  [0.2, 0.35, 0.85, 1],
  [0.2, 0.7, 0.3, 1],
]

export class VesselPass {
  readonly #device: GPUDevice
  readonly #pipeline: GPURenderPipeline
  readonly #depthPipeline: GPURenderPipeline
  readonly #bindLayout: GPUBindGroupLayout
  readonly #layout: GPUPipelineLayout
  readonly #uniform: GPUBuffer
  readonly #group: GPUBindGroup
  #positions: GPUBuffer | undefined
  #colours: GPUBuffer | undefined
  #count = 0

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.#device = device
    const module = device.createShaderModule({ label: 'voxel vessels', code: SHADER })
    this.#bindLayout = device.createBindGroupLayout({
      label: 'voxel vessels',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
    })
    this.#layout = device.createPipelineLayout({ bindGroupLayouts: [this.#bindLayout] })
    const pipeline = (depth: GPUDepthStencilState | undefined) =>
      device.createRenderPipeline({
        label: depth ? 'voxel vessels with depth' : 'voxel vessels',
        layout: this.#layout,
        vertex: {
          module,
          entryPoint: 'vs',
          buffers: [
            {
              arrayStride: 12,
              attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
            },
            {
              arrayStride: 16,
              attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
            },
          ],
        },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'line-list' },
        ...(depth ? { depthStencil: depth } : {}),
      })
    this.#pipeline = pipeline(undefined)
    // the vessels among the iso-surfaces: depth tested against them
    this.#depthPipeline = pipeline({
      format: ISO_DEPTH,
      depthWriteEnabled: true,
      depthCompare: 'less',
    })
    this.#uniform = device.createBuffer({
      label: 'voxel vessels',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.#group = device.createBindGroup({
      layout: this.#bindLayout,
      entries: [{ binding: 0, resource: { buffer: this.#uniform } }],
    })
  }

  /** The pieces drawn. */
  get count(): number {
    return this.#count
  }

  /**
   * The vessels and their colours: by `values` (the lumen concentration of each piece) over
   * `range` through `colormap`, else by tree.
   */
  set(
    vessels: Vessels | undefined,
    values: Float32Array | undefined,
    range: [number, number],
    log: boolean,
    colormap: ColormapName,
  ): void {
    this.#positions?.destroy()
    this.#colours?.destroy()
    this.#positions = undefined
    this.#colours = undefined
    this.#count = 0
    if (!vessels) return
    const n = vessels.radius.length
    const positions = new Float32Array(n * 6)
    const colours = new Float32Array(n * 8)
    const table = colormaps[colormap]
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) {
        positions[6 * i + a] = vessels.start[3 * i + a] ?? 0
        positions[6 * i + 3 + a] = vessels.end[3 * i + a] ?? 0
      }
      let colour = TREE_COLOURS[(vessels.tree[i] ?? 0) % TREE_COLOURS.length] ?? [1, 1, 1, 1]
      const v = values?.[i]
      if (v !== undefined && Number.isFinite(v)) {
        const t = normalized(v, range, log)
        const [r, g, b] = sampleColormap(table, t)
        colour = [r / 255, g / 255, b / 255, 1]
      }
      colours.set(colour, 8 * i)
      colours.set(colour, 8 * i + 4)
    }
    this.#positions = this.#device.createBuffer({
      label: 'voxel vessels positions',
      size: positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.#colours = this.#device.createBuffer({
      label: 'voxel vessels colours',
      size: colours.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.#device.queue.writeBuffer(this.#positions, 0, positions)
    this.#device.queue.writeBuffer(this.#colours, 0, colours)
    this.#count = n
  }

  /** Draws the vessels; `depth`: into a pass with an [`ISO_DEPTH`] attachment, depth tested. */
  draw(pass: GPURenderPassEncoder, viewProj: Float32Array, depth = false): void {
    if (!this.#positions || !this.#colours || this.#count === 0) return
    this.#device.queue.writeBuffer(this.#uniform, 0, viewProj as Float32Array<ArrayBuffer>)
    pass.setPipeline(depth ? this.#depthPipeline : this.#pipeline)
    pass.setBindGroup(0, this.#group)
    pass.setVertexBuffer(0, this.#positions)
    pass.setVertexBuffer(1, this.#colours)
    pass.draw(2 * this.#count)
  }

  destroy(): void {
    this.#positions?.destroy()
    this.#colours?.destroy()
    this.#uniform.destroy()
  }
}

/** A value's place in `range`, 0..1, linear or log (as the shaders map it). */
export function normalized(v: number, range: [number, number], log: boolean): number {
  const [lo, hi] = range
  if (log) {
    if (v <= 0 || lo <= 0 || hi <= lo) return 0
    return Math.min(
      1,
      Math.max(0, (Math.log2(v) - Math.log2(lo)) / (Math.log2(hi) - Math.log2(lo))),
    )
  }
  if (hi <= lo) return 0
  return Math.min(1, Math.max(0, (v - lo) / (hi - lo)))
}
