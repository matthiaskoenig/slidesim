// Draws the volume of the voxel grid (shaders/volume.wgsl): a ray per pixel through the atlas,
// composited front to back or as maximum intensity, clipped to a box; premultiplied colour, so it
// blends over what lies behind (the tubes, the background). With the depth of what is drawn before
// it (the vessels' tubes, `VolumeFrame.depth`) it is drawn into their multisampled target, its rays
// ending at what each sample shows: twice, the samples of the nearest first, then the others (an
// outline's), each over its own samples, so that an outline has no halo. A moving view's frame
// draws it once into the canvas over the tubes resolved into it (`VolumeFrame.resolved`), each
// pixel's ray ending at its nearest solid: a ray a pixel, as without tubes.
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../../src/gpu/colormap'
import {
  bindGroupLayout,
  madeRenderPipeline,
  pipelineLayout,
  renderPipeline,
  renderPipelineAsync,
  shaderModule,
} from '../../src/gpu/compiled'
import { invertMatrix, type Vec3 } from '../../src/gpu3d/orbit'
import { ATLAS_WGSL, Atlas, type PageTable } from './atlas'
import { ISO_DEPTH, ISO_SAMPLES } from './iso-pass'
import volumeCode from './shaders/volume.wgsl?raw'

export interface VolumeFrame {
  table: PageTable
  viewProj: Float32Array
  /** The target's size, px. */
  viewport: [number, number]
  finest: number
  range: [number, number]
  log: boolean
  colormap: ColormapName
  /**
   * The extinction at the top of the range, per um of path: a sample of normalized value `t`
   * over a path of `l` um is `1 - exp(-extinction t l)` opaque, whatever the grid's voxels.
   */
  extinction: number
  mode: 'composite' | 'mip'
  clip?: { min: Vec3; max: Vec3 }
  /** While the view moves: half the samples. */
  moving: boolean
  /**
   * The depth of the solids drawn before the volume (the tubes' pass), of the same `viewProj`:
   * `ISO_DEPTH`, `ISO_SAMPLES` samples, of the target's size; the target then is of
   * `ISO_SAMPLES` samples too. A sample's ray ends at its solid; none: at the far plane (a
   * target of one sample).
   */
  depth?: GPUTexture
  /**
   * With `depth`: the volume is drawn into a target of one sample (the canvas) over the solids
   * resolved into it, each pixel's ray ending at its nearest solid (a moving view's frame: one
   * ray a pixel, not one over each of an outline's samples).
   */
  resolved?: boolean
}

const UNIFORM_BYTES = 64 + 16 * 4 + 16 + 16

export class VolumePass {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  /** One sample; `ISO_SAMPLES`, the nearest samples' rays and the others' (`VolumeFrame.depth`). */
  readonly #pipeline: GPURenderPipeline
  #multisampled: { nearest: GPURenderPipeline; others: GPURenderPipeline } | undefined
  readonly #layouts: [GPUBindGroupLayout, GPUBindGroupLayout]
  readonly #format: GPUTextureFormat
  readonly #uniform: GPUBuffer
  readonly #colormaps = new Map<ColormapName, GPUTexture>()
  readonly #groups = new WeakMap<PageTable, GPUBindGroup>()
  readonly #value: boolean
  /** The depth where there is none (`VolumeFrame.depth`): a texel, not read. */
  readonly #noDepth: GPUTexture

  constructor(device: GPUDevice, atlas: Atlas, format: GPUTextureFormat, mode: 'colour' | 'value') {
    this.#device = device
    this.#atlas = atlas
    this.#value = mode === 'value'
    this.#format = format
    this.#layouts = volumeLayouts(device)
    this.#pipeline = renderPipeline(device, volumeDescriptor(device, format, this.#value, 'fs', 1))
    this.#uniform = device.createBuffer({
      label: 'voxel volume',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.#noDepth = device.createTexture({
      label: 'voxel volume no depth',
      size: [1, 1],
      format: ISO_DEPTH,
      sampleCount: ISO_SAMPLES,
      // a multisampled texture is a target as well
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    })
  }

  /**
   * Compiles the pipelines of a volume drawn over the tubes (`VolumeFrame.depth`) into targets of
   * `format` ahead, off the frame's path: the passes take them once made.
   */
  static async warm(device: GPUDevice, format: GPUTextureFormat): Promise<void> {
    await Promise.all(
      MULTISAMPLED.map((entry) =>
        renderPipelineAsync(device, volumeDescriptor(device, format, false, entry, ISO_SAMPLES)),
      ),
    )
  }

  /** Whether the pipelines of a volume drawn over the tubes into `format` are made. */
  static warmed(device: GPUDevice, format: GPUTextureFormat): boolean {
    return MULTISAMPLED.every(
      (entry) =>
        madeRenderPipeline(device, volumeDescriptor(device, format, false, entry, ISO_SAMPLES)) !==
        undefined,
    )
  }

  #colormap(name: ColormapName): GPUTexture {
    let texture = this.#colormaps.get(name)
    if (!texture) {
      texture = this.#device.createTexture({
        label: `voxel colormap ${name}`,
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

  draw(pass: GPURenderPassEncoder, frame: VolumeFrame): void {
    const { table } = frame
    const dims = table.levels[0]?.dims ?? [1, 1, 1]
    table.sync(this.#device, frame.finest, this.#atlas.axes[0], this.#atlas.axes[1])
    const hi = table.minUm.map((m, a) => m + (dims[a] ?? 0) * table.voxelUm) as Vec3
    const step = table.voxelUm * 2 ** frame.finest * (frame.moving ? 2 : 1)
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(invertMatrix(frame.viewProj), 0)
    f.set(table.minUm, 16)
    f[19] = step
    f.set(hi, 20)
    f[23] = table.voxelUm
    f.set(frame.clip?.min ?? table.minUm, 24)
    f[27] = frame.extinction
    f.set(frame.clip?.max ?? hi, 28)
    u[31] = frame.log ? 1 : 0
    f[32] = frame.range[0]
    f[33] = frame.range[1]
    f[34] = frame.viewport[0]
    f[35] = frame.viewport[1]
    u[36] = frame.mode === 'mip' ? 1 : 0
    u[37] = this.#value ? 1 : 0
    u[38] = frame.depth ? (frame.resolved ? 2 : 1) : 0
    this.#device.queue.writeBuffer(this.#uniform, 0, data)
    const group0 = this.#device.createBindGroup({
      label: 'voxel volume',
      layout: this.#layouts[0],
      entries: [
        { binding: 0, resource: { buffer: this.#uniform } },
        { binding: 1, resource: this.#colormap(frame.colormap).createView() },
        { binding: 2, resource: (frame.depth ?? this.#noDepth).createView() },
      ],
    })
    let group1 = this.#groups.get(table)
    if (!group1) {
      group1 = this.#atlas.bindGroup(this.#layouts[1], table)
      this.#groups.set(table, group1)
    }
    pass.setBindGroup(0, group0)
    pass.setBindGroup(1, group1)
    if (!frame.depth || frame.resolved) {
      pass.setPipeline(this.#pipeline)
      pass.draw(3)
      return
    }
    // the rays of the samples of the nearest solid (or of none), then those of the others
    const made = (entry: string) =>
      renderPipeline(
        this.#device,
        volumeDescriptor(this.#device, this.#format, this.#value, entry, ISO_SAMPLES),
      )
    this.#multisampled ??= { nearest: made('fs'), others: made('fs_others') }
    pass.setPipeline(this.#multisampled.nearest)
    pass.draw(3)
    pass.setPipeline(this.#multisampled.others)
    pass.draw(3)
  }

  destroy(): void {
    this.#uniform.destroy()
    this.#noDepth.destroy()
    for (const t of this.#colormaps.values()) t.destroy()
  }
}

/** The fragment entries of a volume drawn over the tubes: the nearest samples', the others'. */
const MULTISAMPLED = ['fs', 'fs_others'] as const

/** The bind group layouts of the volume: its uniforms, colormap and depth; the atlas. */
function volumeLayouts(device: GPUDevice): [GPUBindGroupLayout, GPUBindGroupLayout] {
  const fragment = GPUShaderStage.FRAGMENT
  return [
    bindGroupLayout(device, {
      label: 'voxel volume',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform' } },
        { binding: 1, visibility: fragment, texture: { sampleType: 'float' } },
        {
          binding: 2,
          visibility: fragment,
          texture: { sampleType: 'depth', multisampled: true },
        },
      ],
    }),
    Atlas.layout(device, fragment),
  ]
}

/**
 * The volume's pipeline of fragment entry `entry` into targets of `format` of `samples` samples:
 * blended over what lies behind, or (`value`) the values written as they are.
 */
function volumeDescriptor(
  device: GPUDevice,
  format: GPUTextureFormat,
  value: boolean,
  entry: string,
  samples: number,
): GPURenderPipelineDescriptor {
  const module = shaderModule(device, { label: 'voxel volume', code: ATLAS_WGSL + volumeCode })
  return {
    label: `voxel volume ${entry} ${String(samples)}`,
    layout: pipelineLayout(device, { bindGroupLayouts: volumeLayouts(device) }),
    vertex: { module, entryPoint: 'vs' },
    fragment: {
      module,
      entryPoint: entry,
      targets: [
        value
          ? { format }
          : {
              format,
              blend: {
                color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
              },
            },
      ],
    },
    primitive: { topology: 'triangle-list' },
    multisample: { count: samples },
  }
}
