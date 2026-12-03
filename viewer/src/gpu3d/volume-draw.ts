// The pass which draws the volume mode's cloud (shaders/volume.wgsl): a panel's texture of the
// field (volume-pass.ts `VolumePass.texture`) ray marched per pixel, front to back, blended
// (premultiplied) over what the frame drew before it. It owns its colormap texture and uniforms.
//
// Two qualities: a frame at rest marches every pixel at steps of half a voxel (at most
// `MAX_STEPS` a ray: a longer ray takes longer steps); a frame of a view which moves (the camera
// turned, the opacity or the clip plane dragged: `coarse`) marches a target of half the canvas's
// size in each direction at steps of 2 voxels (at most `COARSE_STEPS`), which `encodeComposite`
// then draws over the frame, upsampled linearly: about a sixteenth of the work, so that a large
// volume turns smoothly; the picture at rest is drawn once the view stops.
//
// A pick marches the ray of the picked pixel into one texel of the picks' target per pick
// (`encodePicks`), in the row it is given, as the iso-surfaces' pass does.
//
// The rays end at the opaque things inside the cloud: the depth of each pixel's nearest of them
// (the vessels: tubes.ts `encodeSolids`) is a texture of the canvas's size (`solids`, the far
// plane where there is none), so that the cloud is drawn in front of them only; see-through
// solids are drawn between the cloud beyond them (`encode` with `beyond`) and the cloud before
// them.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import type { Axis } from '../slice/plane'
import type { Vec3 } from './orbit'
import { VOLUME_EXTINCTION } from './resample'
import shader from './shaders/volume.wgsl?raw'
import { DEPTH_FORMAT, PICK_FORMAT, PICKS_PER_FRAME } from './surface-pass'

/** The bytes of the uniforms of shaders/volume.wgsl. */
const UNIFORM_BYTES = 208
/** The bytes between the uniforms of two picks (the alignment of a dynamic offset). */
const PICK_STRIDE = 256
/** The bytes between the two parts of the rays (`parts`). */
const PART_STRIDE = 256
/** The most samples of a ray at rest, and in a frame of a moving view. */
export const MAX_STEPS = 512
export const COARSE_STEPS = 256
/** The format of the target of a moving view's cloud: premultiplied, without banding. */
const COARSE_FORMAT: GPUTextureFormat = 'rgba16float'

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
  /** A frame of a moving view: half the resolution, longer steps. */
  coarse: boolean
}

/**
 * The smallest edge of a voxel of `grid` over a box of `size` (an axis without extent left out),
 * and the step of a ray at rest: half of it.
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

/**
 * The density per um of the highest value at full opacity in a box of `size` um: per its mean
 * chord, `4 V / S` (an axis without extent left out: the chord of the rectangle or the segment).
 */
export function extinctionOf(size: readonly number[]): number {
  const sides = size.filter((s) => s > 0)
  if (sides.length === 0) return 0
  const [a = 0, b = 0, c = 0] = sides
  // in 3D 4 V / S; in 2D (pi A / P, Cauchy's of the plane) and 1D the length, as limits
  const chord =
    sides.length === 3
      ? (4 * a * b * c) / (2 * (a * b + b * c + c * a))
      : sides.length === 2
        ? (Math.PI * a * b) / (2 * (a + b))
        : a
  return VOLUME_EXTINCTION / chord
}

/** The size of the target of a moving view's cloud on a canvas of `width` x `height`. */
const coarseSize = (width: number, height: number): [number, number] => [
  Math.max(Math.ceil(width / 2), 1),
  Math.max(Math.ceil(height / 2), 1),
]

/** Upsamples a moving view's cloud over the frame (premultiplied, linear between its texels). */
const COMPOSITE = `
@group(0) @binding(0) var cloud: texture_2d<f32>;
@group(0) @binding(1) var cloud_sampler: sampler;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  // a texel of the target is 2 x 2 px of the canvas
  let uv = position.xy / (2.0 * vec2f(textureDimensions(cloud)));
  return textureSampleLevel(cloud, cloud_sampler, uv, 0.0);
}
`

export class VolumeDrawPass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  private readonly pipeline: GPURenderPipeline
  private readonly coarsePipeline: GPURenderPipeline
  private readonly compositePipeline: GPURenderPipeline
  private readonly pickPipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly colormap: GPUTexture
  private readonly sampler: GPUSampler
  private readonly pickGroup: GPUBindGroup
  /** The part of the rays marched: before the solids (at 0), beyond them (at `PART_STRIDE`). */
  private readonly parts: GPUBuffer
  /** The bind group of the texture and the solids drawn last. */
  private group: { texture: GPUTexture; solids: GPUTexture; group: GPUBindGroup } | undefined
  /** The target of a moving view's cloud, of the last size, and its composite's bind group. */
  private coarse: { target: GPUTexture; group: GPUBindGroup } | undefined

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
        { binding: 4, visibility: fragment, texture: { sampleType: 'depth' } },
        { binding: 5, visibility: fragment, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    this.pickLayout = device.createBindGroupLayout({
      label: 'volume pick',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    const module = device.createShaderModule({ label: 'volume draw', code: shader })
    const layout = (pick: boolean) =>
      device.createPipelineLayout({
        bindGroupLayouts: pick ? [this.layout, this.pickLayout] : [this.layout],
      })
    // the cloud is not in the depth buffer; a pick writes the depth it reached
    const depth = (write: boolean): GPUDepthStencilState => ({
      format: DEPTH_FORMAT,
      depthWriteEnabled: write,
      depthCompare: 'always',
    })
    this.pipeline = device.createRenderPipeline({
      label: 'volume draw',
      layout: layout(false),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      depthStencil: depth(false),
      multisample: { count: sampleCount },
    })
    this.coarsePipeline = device.createRenderPipeline({
      label: 'volume coarse',
      layout: layout(false),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: COARSE_FORMAT }] },
    })
    this.pickPipeline = device.createRenderPipeline({
      label: 'volume pick',
      layout: layout(true),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] },
      depthStencil: depth(true),
    })
    const composite = device.createShaderModule({ label: 'volume composite', code: COMPOSITE })
    this.compositePipeline = device.createRenderPipeline({
      label: 'volume composite',
      layout: 'auto',
      vertex: { module: composite, entryPoint: 'vs' },
      fragment: {
        module: composite,
        entryPoint: 'fs',
        targets: [{ format, blend: PREMULTIPLIED }],
      },
      depthStencil: depth(false),
      multisample: { count: sampleCount },
    })
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('volume draw uniforms', UNIFORM_BYTES)
    this.parts = uniforms('volume parts', 2 * PART_STRIDE)
    device.queue.writeBuffer(this.parts, PART_STRIDE, Uint32Array.of(1, 0, 0, 0))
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

  /** Writes the uniforms of `frame`, which the draws and picks of the frame use. */
  prepare(frame: VolumeFrame): void {
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.invViewProj, 0)
    f.set(frame.viewProj, 16)
    const { voxel, step } = voxelStep(frame.size, frame.grid)
    f.set(frame.lo, 32)
    f[35] = frame.coarse ? 2 * voxel : step
    f.set(frame.size, 36)
    f[39] = extinctionOf(frame.size)
    f.set(frame.grid, 40)
    f[43] = frame.opacity
    const [width, height] = frame.viewport
    // a texel of the coarse target is 2 x 2 px: its centres on the canvas's grid of 2 px. Half
    // the canvas, not the target's size (`coarseSize`, which rounds up): the composite samples
    // texel i at canvas px 2 i + 1, where the march must put it; on an odd canvas the target's
    // last texel lies half outside the canvas
    f.set(frame.coarse ? [width / 2, height / 2] : [width, height], 44)
    f[46] = frame.range[0]
    f[47] = frame.range[1] - frame.range[0]
    const clip = frame.clip
    u[48] = clip?.axis ?? 0
    f[49] = clip?.position ?? 0
    f[50] = clip?.side ?? 0
    u[51] = frame.coarse ? COARSE_STEPS : MAX_STEPS
    this.device.queue.writeBuffer(this.uniforms, 0, data)
  }

  /**
   * Draws the cloud of `texture` (r32float, the frame's grid) into `pass`, after `prepare`, its
   * rays ending at the depth of `solids` (`DEPTH_FORMAT`, one sample, the canvas's size);
   * `beyond`: the rays' parts beyond the solids instead (none where there is none).
   */
  encode(
    pass: GPURenderPassEncoder,
    texture: GPUTexture,
    solids: GPUTexture,
    beyond = false,
  ): void {
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bind(texture, solids), [beyond ? PART_STRIDE : 0])
    pass.draw(3)
  }

  /**
   * Marches the cloud of `texture` of a moving view into the target of half the canvas's size
   * (`width` x `height` device px), in a pass of its own in `encoder`, after `prepare` of a
   * `coarse` frame; `encodeComposite` draws it over the frame.
   */
  encodeCoarse(
    encoder: GPUCommandEncoder,
    texture: GPUTexture,
    solids: GPUTexture,
    width: number,
    height: number,
  ): void {
    const [w, h] = coarseSize(width, height)
    if (this.coarse?.target.width !== w || this.coarse.target.height !== h) {
      this.coarse?.target.destroy()
      const target = this.device.createTexture({
        label: 'volume coarse',
        size: [w, h],
        format: COARSE_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
      this.coarse = {
        target,
        group: this.device.createBindGroup({
          label: 'volume composite',
          layout: this.compositePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: target.createView() },
            { binding: 1, resource: this.sampler },
          ],
        }),
      }
    }
    const pass = encoder.beginRenderPass({
      label: 'volume coarse',
      colorAttachments: [
        {
          view: this.coarse.target.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
    pass.setPipeline(this.coarsePipeline)
    pass.setBindGroup(0, this.bind(texture, solids), [0])
    pass.draw(3)
    pass.end()
  }

  /** Draws the cloud `encodeCoarse` marched over `pass`, upsampled. */
  encodeComposite(pass: GPURenderPassEncoder): void {
    if (!this.coarse) return
    pass.setPipeline(this.compositePipeline)
    pass.setBindGroup(0, this.coarse.group)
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
    solids: GPUTexture,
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
    pass.setBindGroup(0, this.bind(texture, solids), [0])
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.draw(3)
    })
  }

  destroy(): void {
    this.uniforms.destroy()
    this.parts.destroy()
    this.pickUniforms.destroy()
    this.colormap.destroy()
    this.coarse?.target.destroy()
    this.coarse = undefined
  }

  private bind(texture: GPUTexture, solids: GPUTexture): GPUBindGroup {
    if (this.group?.texture !== texture || this.group.solids !== solids) {
      this.group = {
        texture,
        solids,
        group: this.device.createBindGroup({
          label: 'volume draw',
          layout: this.layout,
          entries: [
            { binding: 0, resource: { buffer: this.uniforms } },
            { binding: 1, resource: texture.createView() },
            { binding: 2, resource: this.colormap.createView() },
            { binding: 3, resource: this.sampler },
            { binding: 4, resource: solids.createView() },
            { binding: 5, resource: { buffer: this.parts, size: 16 } },
          ],
        }),
      }
    }
    return this.group.group
  }
}
