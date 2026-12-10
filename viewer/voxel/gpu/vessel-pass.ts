// The vessel trees of a voxel store (`vessels/`) as lines in the 3D view: each piece from its
// start to its end, in its colour (`pieceColours`: by its lumen concentration of the panel's field
// through the colormap where the store has it, else by its tree; the tubes' colours too), cut by
// a box (the grid's, or the cutaway's), as the tubes are.
import { COLORMAP_SIZE, colormaps, sampleColormap, type ColormapName } from '../../src/gpu/colormap'
import { treeColour } from '../../src/gpu3d/tubes'
import type { Box3 } from '../../src/slice/plane'
import type { Vessels } from '../../src/source/types'
import { ISO_DEPTH, ISO_SAMPLES } from './iso-pass'

const SHADER = /* wgsl */ `
struct Frame { viewProj: mat4x4f, lo: vec4f, hi: vec4f }
@group(0) @binding(0) var<uniform> frame: Frame;
struct Out {
  @builtin(position) clip: vec4f,
  @location(0) colour: vec4f,
  @location(1) world: vec3f,
}
@vertex
fn vs(@location(0) p: vec3f, @location(1) colour: vec4f) -> Out {
  var out: Out;
  out.clip = frame.viewProj * vec4f(p, 1.0);
  out.colour = colour;
  out.world = p;
  return out;
}
@fragment
fn fs(in: Out) -> @location(0) vec4f {
  if (any(in.world < frame.lo.xyz) || any(in.world > frame.hi.xyz)) {
    discard;
  }
  return in.colour;
}
`

/**
 * The pieces of `vessels` drawn as lines within `box` (um): every piece of finite ends (the lines
 * have no radius, and are drawn of every tree) whose ends' box meets `box`.
 */
export function piecesWithin(vessels: Vessels, box: Box3): number {
  const { start, end } = vessels
  let n = 0
  for (let k = 0; k < vessels.radius.length; k++) {
    const a = [0, 1, 2].map((x) => start[3 * k + x] ?? NaN)
    const b = [0, 1, 2].map((x) => end[3 * k + x] ?? NaN)
    if (![...a, ...b].every(Number.isFinite)) continue
    const meets = [0, 1, 2].every(
      (x) =>
        Math.max(a[x] ?? 0, b[x] ?? 0) >= box.min[x as 0] &&
        Math.min(a[x] ?? 0, b[x] ?? 0) <= box.max[x as 0],
    )
    if (meets) n++
  }
  return n
}

/**
 * The colour of each piece of `vessels` (in `order` where given: the tubes' bands', `VesselTubes`
 * `order`), RGBA8 sRGB packed (red the low byte, alpha 255): by
 * `values` (the lumen concentration of each piece) over `range` through `colormap` where a value
 * is finite, else by its tree (tubes.ts `treeColour`, as the 3D viewer's).
 */
export function pieceColours(
  vessels: Vessels,
  values: Float32Array | undefined,
  range: [number, number],
  log: boolean,
  colormap: ColormapName,
  order?: Uint32Array,
): Uint32Array {
  const n = order?.length ?? vessels.radius.length
  const trees = Uint32Array.from(vessels.trees, (name) => {
    const [r, g, b] = treeColour(name, vessels.trees)
    return packed(r, g, b)
  })
  const white = packed(255, 255, 255)
  const out = new Uint32Array(n)
  // a piece a table lookup (576 000 pieces of set 10 000 at each time): the colormap sampled as
  // `sampleColormap` samples it, at sixteenths of its entries
  const lut = colourTable(colormap)
  const last = lut.length - 1
  const [lo, hi] = range
  const flat = log ? !(lo > 0 && hi > lo) : !(hi > lo)
  // the place of a value along the table: linear, or by its logarithm
  const from = log ? Math.log2(lo) : lo
  const scale = flat ? 0 : last / (log ? Math.log2(hi) - Math.log2(lo) : hi - lo)
  for (let j = 0; j < n; j++) {
    const i = order ? (order[j] ?? 0) : j
    const v = values ? (values[i] ?? NaN) : NaN
    // NaN and infinite (v - v is not 0): the tree's colour
    if (v - v !== 0) {
      out[j] = trees[vessels.tree[i] ?? 0] ?? white
      continue
    }
    const x = log ? (v > 0 ? (Math.log2(v) - from) * scale : 0) : (v - from) * scale
    const e = x <= 0 ? 0 : x >= last ? last : (x + 0.5) | 0
    out[j] = lut[e] ?? white
  }
  return out
}

/** RGBA8 sRGB packed, red the low byte, opaque. */
function packed(r: number, g: number, b: number): number {
  return (Math.round(r) | (Math.round(g) << 8) | (Math.round(b) << 16) | (255 << 24)) >>> 0
}

/** The sub-steps of a colormap's entries `colourTable` holds. */
const SUBSTEPS = 16
const tables = new Map<ColormapName, Uint32Array>()

/** `colormap` sampled (`sampleColormap`) at sixteenths of its entries, packed. */
function colourTable(colormap: ColormapName): Uint32Array {
  let table = tables.get(colormap)
  if (!table) {
    const n = (COLORMAP_SIZE - 1) * SUBSTEPS + 1
    const map = colormaps[colormap]
    table = Uint32Array.from({ length: n }, (_, e) => {
      const [r, g, b] = sampleColormap(map, e / (n - 1))
      return packed(r, g, b)
    })
    tables.set(colormap, table)
  }
  return table
}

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
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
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
        ...(depth ? { depthStencil: depth, multisample: { count: ISO_SAMPLES } } : {}),
      })
    this.#pipeline = pipeline(undefined)
    // the vessels among the iso-surfaces: depth tested against them, in the iso view's pass
    this.#depthPipeline = pipeline({
      format: ISO_DEPTH,
      depthWriteEnabled: true,
      depthCompare: 'less',
    })
    this.#uniform = device.createBuffer({
      label: 'voxel vessels',
      size: 96,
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

  /** The vessels, each piece in its colour of `colours` (`pieceColours`). */
  set(vessels: Vessels | undefined, colours: Uint32Array | undefined): void {
    this.#positions?.destroy()
    this.#colours?.destroy()
    this.#positions = undefined
    this.#colours = undefined
    this.#count = 0
    if (!vessels) return
    const n = vessels.radius.length
    const positions = new Float32Array(n * 6)
    const rgba = new Float32Array(n * 8)
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) {
        positions[6 * i + a] = vessels.start[3 * i + a] ?? 0
        positions[6 * i + 3 + a] = vessels.end[3 * i + a] ?? 0
      }
      const c = colours?.[i] ?? 0xffffffff
      const colour = [0, 8, 16, 24].map((shift) => ((c >>> shift) & 255) / 255)
      rgba.set(colour, 8 * i)
      rgba.set(colour, 8 * i + 4)
    }
    this.#positions = this.#device.createBuffer({
      label: 'voxel vessels positions',
      size: positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.#colours = this.#device.createBuffer({
      label: 'voxel vessels colours',
      size: rgba.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.#device.queue.writeBuffer(this.#positions, 0, positions)
    this.#device.queue.writeBuffer(this.#colours, 0, rgba)
    this.#count = n
  }

  /**
   * Draws the vessels within `box` (um); `depth`: into the iso view's pass (an [`ISO_DEPTH`]
   * attachment of [`ISO_SAMPLES`] samples), depth tested.
   */
  draw(
    pass: GPURenderPassEncoder,
    viewProj: Float32Array,
    box: { min: readonly number[]; max: readonly number[] },
    depth = false,
  ): void {
    if (!this.#positions || !this.#colours || this.#count === 0) return
    const frame = new Float32Array(24)
    frame.set(viewProj)
    frame.set(box.min.slice(0, 3), 16)
    frame.set(box.max.slice(0, 3), 20)
    this.#device.queue.writeBuffer(this.#uniform, 0, frame)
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
