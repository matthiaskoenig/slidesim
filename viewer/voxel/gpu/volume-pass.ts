// Draws the volume of the voxel grid (shaders/volume.wgsl): a ray per pixel through the atlas,
// composited front to back or as maximum intensity, clipped to a box, ending at the depth of what
// is drawn before it (the vessels' tubes, `VolumeFrame.depth`); premultiplied colour, so it blends
// over what lies behind (the tubes, the background).
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../../src/gpu/colormap'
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
  /** The opacity per level-0 voxel of path at the top of the range. */
  opacity: number
  mode: 'composite' | 'mip'
  clip?: { min: Vec3; max: Vec3 }
  /** While the view moves: half the samples. */
  moving: boolean
  /**
   * The depth of the solids drawn before the volume (the tubes' pass): of the target's size,
   * `ISO_SAMPLES` samples, `ISO_DEPTH`, of the same `viewProj`. A ray ends where it meets them
   * (where they cover half of its pixel's samples); none: at the far plane.
   */
  depth?: GPUTexture
}

const UNIFORM_BYTES = 64 + 16 * 4 + 16 + 16

export class VolumePass {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  readonly #pipeline: GPURenderPipeline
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
    const module = device.createShaderModule({
      label: 'voxel volume',
      code: ATLAS_WGSL + volumeCode,
    })
    this.#pipeline = device.createRenderPipeline({
      label: 'voxel volume',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        targets: [
          this.#value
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
    })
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
    f[27] = frame.opacity
    f.set(frame.clip?.max ?? hi, 28)
    u[31] = frame.log ? 1 : 0
    f[32] = frame.range[0]
    f[33] = frame.range[1]
    f[34] = frame.viewport[0]
    f[35] = frame.viewport[1]
    u[36] = frame.mode === 'mip' ? 1 : 0
    u[37] = this.#value ? 1 : 0
    u[38] = frame.depth ? 1 : 0
    this.#device.queue.writeBuffer(this.#uniform, 0, data)
    const group0 = this.#device.createBindGroup({
      label: 'voxel volume',
      layout: this.#pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.#uniform } },
        { binding: 1, resource: this.#colormap(frame.colormap).createView() },
        { binding: 2, resource: (frame.depth ?? this.#noDepth).createView() },
      ],
    })
    let group1 = this.#groups.get(table)
    if (!group1) {
      group1 = this.#atlas.bindGroup(this.#pipeline.getBindGroupLayout(1), table)
      this.#groups.set(table, group1)
    }
    pass.setPipeline(this.#pipeline)
    pass.setBindGroup(0, group0)
    pass.setBindGroup(1, group1)
    pass.draw(3)
  }

  destroy(): void {
    this.#uniform.destroy()
    this.#noDepth.destroy()
    for (const t of this.#colormaps.values()) t.destroy()
  }
}
