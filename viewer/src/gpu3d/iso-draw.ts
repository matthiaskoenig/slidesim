// The pass which draws the iso-surfaces of the 3D view (shaders/iso-draw.wgsl): the triangles of
// an extraction (iso-pass.ts `vertices` and `args`), opaque, each in its level's colour of the
// colormap times the light at the camera, clipped as the boundary surface is. It owns its colormap
// texture and uniforms; the renderer draws it before the boundary surface, which is see-through
// over it (surface-pass.ts `SurfaceFrame.shell`). A pick draws the same triangles into one texel
// of the picks' target per pick (`encodePicks`), as the surface pass does, in the row it is given.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { source } from '../gpu/mesh-pass'
import { HEADLIGHT } from '../gpu/style'
import { ISO_VERTEX_WGSL, MAX_LEVELS } from './iso-pass'
import shader from './shaders/iso-draw.wgsl?raw'
import { DEPTH_FORMAT, PICK_FORMAT, PICKS_PER_FRAME, type SurfaceFrame } from './surface-pass'
import { bindGroupLayout, pipelineLayout, renderPipeline, shaderModule } from '../gpu/compiled'

/** The bytes of the uniforms of shaders/iso-draw.wgsl. */
const UNIFORM_BYTES = 128
/** The bytes between the uniforms of two picks (the alignment of a dynamic offset). */
const PICK_STRIDE = 256

/** What a frame draws the iso-surfaces with. */
export interface IsoFrame {
  /** World to clip, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  /** The unit vector towards the camera. */
  toEye: readonly [number, number, number]
  /** The clip, as the surface's (none: the whole of them). */
  clip: SurfaceFrame['clip']
  /** Each level's place in the colour range, 0 to 1, by its index in the extraction. */
  levels: readonly number[]
}

/** The triangles of an extraction: iso-pass.ts `vertices` and `args`. */
export interface IsoGeometry {
  vertices: GPUBuffer
  args: GPUBuffer
}

export class IsoDrawPass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  private readonly pipeline: GPURenderPipeline
  private readonly pickPipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly colormap: GPUTexture
  private readonly group: GPUBindGroup
  private readonly pickGroup: GPUBindGroup

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const vertex = GPUShaderStage.VERTEX
    const fragment = GPUShaderStage.FRAGMENT
    this.layout = bindGroupLayout(device, {
      label: 'iso-surfaces',
      entries: [
        { binding: 0, visibility: vertex | fragment, buffer: { type: 'uniform' } },
        { binding: 1, visibility: fragment, texture: {} },
        { binding: 2, visibility: fragment, sampler: {} },
      ],
    })
    this.pickLayout = bindGroupLayout(device, {
      label: 'iso pick',
      entries: [
        { binding: 0, visibility: vertex, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    const module = shaderModule(device, {
      label: 'iso-surfaces',
      code: `${ISO_VERTEX_WGSL}\n${shader}`,
    })
    // 16 bytes a vertex: the position, f32 x 3, then its packed level and normal
    const buffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: 16,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'uint32' },
        ],
      },
    ]
    const pipeline = (pick: boolean) =>
      renderPipeline(device, {
        label: pick ? 'iso-surfaces pick' : 'iso-surfaces',
        layout: pipelineLayout(device, {
          bindGroupLayouts: pick ? [this.layout, this.pickLayout] : [this.layout],
        }),
        vertex: { module, entryPoint: pick ? 'vs_pick' : 'vs', buffers },
        fragment: {
          module,
          entryPoint: pick ? 'fs_pick' : 'fs',
          targets: [{ format: pick ? PICK_FORMAT : format }],
        },
        // seen from either side
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        // drawn a little farther than they are: where an iso-surface meets the boundary, the
        // boundary drawn over it wins (an opaque boundary hides it exactly as in the cutaway);
        // picked where they are
        depthStencil: {
          format: DEPTH_FORMAT,
          depthWriteEnabled: true,
          depthCompare: 'less',
          ...(pick ? {} : { depthBias: 16, depthBiasSlopeScale: 2 }),
        },
        multisample: { count: pick ? 1 : sampleCount },
      })
    this.pipeline = pipeline(false)
    this.pickPipeline = pipeline(true)
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('iso-surfaces uniforms', UNIFORM_BYTES)
    this.pickUniforms = uniforms('iso pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.colormap = device.createTexture({
      label: 'iso colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    // as the surface's: linear between the entries, the sRGB bytes as they are
    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.group = device.createBindGroup({
      label: 'iso-surfaces',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: this.colormap.createView() },
        { binding: 2, resource: sampler },
      ],
    })
    this.pickGroup = device.createBindGroup({
      label: 'iso pick',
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
  prepare(frame: IsoFrame): void {
    if (frame.levels.length > MAX_LEVELS) throw new Error('too many iso levels for a frame')
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.viewProj, 0)
    f.set(frame.toEye, 16)
    f[20] = HEADLIGHT.ambient
    f[21] = HEADLIGHT.diffuse
    const clip = frame.clip
    u[22] = clip?.axis ?? 0
    f[23] = clip?.position ?? 0
    f[24] = clip?.side ?? 0
    f[25] = clip?.tol ?? 0
    f.set(frame.levels, 28)
    this.device.queue.writeBuffer(this.uniforms, 0, data)
  }

  /** Draws the triangles of `geometry` into `pass`, with the uniforms `prepare` wrote. */
  encode(pass: GPURenderPassEncoder, geometry: IsoGeometry): void {
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.group)
    pass.setVertexBuffer(0, geometry.vertices)
    pass.drawIndirect(geometry.args, 0)
  }

  /**
   * Draws them for the picks of `pixels` (device px of the canvas of `size`) as `encode` does:
   * texel `(k, row)` of a `PICK_FORMAT` target gets the depth of the iso-surface the pick k's
   * pixel shows and the id 3 (`PICKED.iso`). Call it after `prepare` of the same frame.
   */
  encodePicks(
    pass: GPURenderPassEncoder,
    geometry: IsoGeometry,
    pixels: readonly (readonly [number, number])[],
    size: readonly [number, number],
    row: number,
  ): void {
    if (pixels.length > PICKS_PER_FRAME) throw new Error('too many picks for one frame')
    const [width, height] = size
    const data = new Float32Array((PICK_STRIDE / 4) * Math.max(pixels.length, 1))
    pixels.forEach(([x, y], k) => {
      const o = (PICK_STRIDE / 4) * k
      data.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2, width, height], o)
    })
    this.device.queue.writeBuffer(this.pickUniforms, 0, data)
    pass.setPipeline(this.pickPipeline)
    pass.setBindGroup(0, this.group)
    pass.setVertexBuffer(0, geometry.vertices)
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.drawIndirect(geometry.args, 0)
    })
  }

  destroy(): void {
    this.uniforms.destroy()
    this.pickUniforms.destroy()
    this.colormap.destroy()
  }
}
