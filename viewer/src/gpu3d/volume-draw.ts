// The pass which draws the volume mode's cloud (shaders/volume.wgsl): a panel's texture of the
// field (volume-pass.ts `VolumePass.texture`) ray marched per pixel, front to back, blended
// (premultiplied) over what the frame drew before it. It owns its colormap texture and uniforms.
// A pick marches the ray of the picked pixel into one texel of the picks' target per pick
// (`encodePicks`), in the row it is given, as the iso-surfaces' pass does.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import type { Axis } from '../slice/plane'
import type { Vec3 } from './orbit'
import shader from './shaders/volume.wgsl?raw'
import { DEPTH_FORMAT, PICK_FORMAT, PICKS_PER_FRAME } from './surface-pass'

/** The bytes of the uniforms of shaders/volume.wgsl. */
const UNIFORM_BYTES = 208
/** The bytes between the uniforms of two picks (the alignment of a dynamic offset). */
const PICK_STRIDE = 256

/** What a frame draws the cloud with. */
export interface VolumeFrame {
  /** World to clip and back, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  invViewProj: Float32Array
  /** The box of the texture, relative to the mesh's centre: its lowest corner and its size. */
  lo: Vec3
  size: Vec3
  /** The voxels on each axis. */
  grid: readonly [number, number, number]
  /** The scale of the cloud's opacity, 0 to 1. */
  opacity: number
  /** The colour range. */
  range: readonly [number, number]
  /** The clip (none: the whole box), as the surface's. */
  clip: { axis: Axis; position: number; side: 1 | -1 } | undefined
  /** The canvas, device px. */
  viewport: readonly [number, number]
}

/**
 * The smallest edge of a voxel of `grid` over a box of `size` (an axis without extent left out),
 * and the step of a ray: half of it.
 */
export function voxelStep(
  size: readonly number[],
  grid: readonly number[],
): { voxel: number; step: number } {
  let voxel = Infinity
  for (let a = 0; a < 3; a++) {
    const edge = (size[a] ?? 0) / (grid[a] ?? 1)
    if (edge > 0) voxel = Math.min(voxel, edge)
  }
  if (!Number.isFinite(voxel)) voxel = 1
  return { voxel, step: voxel / 2 }
}

export class VolumeDrawPass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  private readonly pipeline: GPURenderPipeline
  private readonly pickPipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly colormap: GPUTexture
  private readonly sampler: GPUSampler
  private readonly pickGroup: GPUBindGroup
  /** The bind group of the texture drawn last. */
  private group: { texture: GPUTexture; group: GPUBindGroup } | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const fragment = GPUShaderStage.FRAGMENT
    this.layout = device.createBindGroupLayout({
      label: 'volume draw',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: fragment,
          texture: { sampleType: 'unfilterable-float', viewDimension: '3d' },
        },
        { binding: 2, visibility: fragment, texture: {} },
        { binding: 3, visibility: fragment, sampler: {} },
      ],
    })
    this.pickLayout = device.createBindGroupLayout({
      label: 'volume pick',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    const module = device.createShaderModule({ label: 'volume draw', code: shader })
    const pipeline = (pick: boolean) =>
      device.createRenderPipeline({
        label: pick ? 'volume pick' : 'volume draw',
        layout: device.createPipelineLayout({
          bindGroupLayouts: pick ? [this.layout, this.pickLayout] : [this.layout],
        }),
        vertex: { module, entryPoint: 'vs' },
        fragment: {
          module,
          entryPoint: pick ? 'fs_pick' : 'fs',
          targets: [pick ? { format: PICK_FORMAT } : { format, blend: PREMULTIPLIED }],
        },
        primitive: { topology: 'triangle-list' },
        // the cloud is not in the depth buffer; a pick writes the depth it reached
        depthStencil: {
          format: DEPTH_FORMAT,
          depthWriteEnabled: pick,
          depthCompare: 'always',
        },
        multisample: { count: pick ? 1 : sampleCount },
      })
    this.pipeline = pipeline(false)
    this.pickPipeline = pipeline(true)
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('volume draw uniforms', UNIFORM_BYTES)
    this.pickUniforms = uniforms('volume pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.colormap = device.createTexture({
      label: 'volume colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    // as the surface's: linear between the entries, the sRGB bytes as they are
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.pickGroup = device.createBindGroup({
      label: 'volume pick',
      layout: this.pickLayout,
      entries: [{ binding: 0, resource: { buffer: this.pickUniforms, size: 16 } }],
    })
  }

  /** A table of `colormap.ts`: 256 RGBA entries. */
  setColormap(table: Uint8Array): void {
    this.device.queue.writeTexture(
      { texture: this.colormap },
      source(table),
      { bytesPerRow: COLORMAP_SIZE * 4 },
      [COLORMAP_SIZE, 1],
    )
  }

  /** Writes the uniforms of `frame`, which `encode` and `encodePicks` draw with. */
  prepare(frame: VolumeFrame): void {
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.invViewProj, 0)
    f.set(frame.viewProj, 16)
    const { voxel, step } = voxelStep(frame.size, frame.grid)
    f.set(frame.lo, 32)
    f[35] = step
    f.set(frame.size, 36)
    f[39] = voxel
    f.set(frame.grid, 40)
    f[43] = frame.opacity
    f.set(frame.viewport, 44)
    f[46] = frame.range[0]
    f[47] = frame.range[1] - frame.range[0]
    const clip = frame.clip
    u[48] = clip?.axis ?? 0
    f[49] = clip?.position ?? 0
    f[50] = clip?.side ?? 0
    // the box's diagonal in steps, and one more for the rounding
    u[51] = Math.ceil(Math.hypot(...frame.size) / step) + 1
    this.device.queue.writeBuffer(this.uniforms, 0, data)
  }

  /** Draws the cloud of `texture` (r32float, the frame's grid) into `pass`, after `prepare`. */
  encode(pass: GPURenderPassEncoder, texture: GPUTexture): void {
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bind(texture))
    pass.draw(3)
  }

  /**
   * Marches the rays of the picks of `pixels` (device px of the canvas of `size`): texel
   * `(k, row)` of a `PICK_FORMAT` target gets the depth where the cloud of pick k's pixel reaches
   * half its opacity and the id 4 (`PICKED.volume`), or nothing. Call it after `prepare` of the
   * same frame.
   */
  encodePicks(
    pass: GPURenderPassEncoder,
    texture: GPUTexture,
    pixels: readonly (readonly [number, number])[],
    size: readonly [number, number],
    row: number,
  ): void {
    if (pixels.length > PICKS_PER_FRAME) throw new Error('too many picks for one frame')
    const [width, height] = size
    const data = new Float32Array((PICK_STRIDE / 4) * Math.max(pixels.length, 1))
    pixels.forEach(([x, y], k) => {
      data.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2], (PICK_STRIDE / 4) * k)
    })
    this.device.queue.writeBuffer(this.pickUniforms, 0, data)
    pass.setPipeline(this.pickPipeline)
    pass.setBindGroup(0, this.bind(texture))
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.draw(3)
    })
  }

  destroy(): void {
    this.uniforms.destroy()
    this.pickUniforms.destroy()
    this.colormap.destroy()
  }

  private bind(texture: GPUTexture): GPUBindGroup {
    if (this.group?.texture !== texture) {
      this.group = {
        texture,
        group: this.device.createBindGroup({
          label: 'volume draw',
          layout: this.layout,
          entries: [
            { binding: 0, resource: { buffer: this.uniforms } },
            { binding: 1, resource: texture.createView() },
            { binding: 2, resource: this.colormap.createView() },
            { binding: 3, resource: this.sampler },
          ],
        }),
      }
    }
    return this.group.group
  }
}
