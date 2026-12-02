// The passes of the 3D view's cutaway: the boundary surface of the mesh, lit and clipped
// (shaders/surface.wgsl), and the cut face of the clip, the shared slicer's slice lifted onto the
// plane (shaders/cut.wgsl). Both share the colormap texture, the depth buffer (depth-tested, the
// near face wins) and the premultiplied blending of the 2D mesh pass. The surface's buffers are
// the renderer's (its values those of the renderer's slice colours); the pass owns the colormap
// texture, the tints of the walls and the uniforms. A pick draws the same surface and cut face
// single-sampled, each pixel the depth of what it shows and its id (`encodePick`): a colour
// target, as a depth texture is only ever copied whole.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import { HEADLIGHT, WALL_TINT } from '../gpu/style'
import type { Axis } from '../slice/plane'
import { SURFACE_TAGS } from './boundary'
import cutCode from './shaders/cut.wgsl?raw'
import surfaceCode from './shaders/surface.wgsl?raw'

/** The format of the depth buffer. */
export const DEPTH_FORMAT: GPUTextureFormat = 'depth32float'

/** The format of a pick: the depth of what a pixel shows, and its id (`PICKED`). */
export const PICK_FORMAT: GPUTextureFormat = 'rg32float'

/** The ids a pick reads: the page, the surface, the cut face. */
export const PICKED = { none: 0, surface: 1, cut: 2 } as const

/** The bytes of the uniforms of shaders/surface.wgsl (124, rounded up to 16). */
const SURFACE_UNIFORM_BYTES = 128
/** The bytes of the uniforms of shaders/cut.wgsl (84, rounded up to 16). */
const CUT_UNIFORM_BYTES = 96

/** The boundary surface on the renderer's buffers: `count` triangles and the tetrahedron of each. */
export interface SurfaceGeometry {
  /** `[V, 3]` f32, relative to the mesh's centre. */
  positions: GPUBuffer
  triangles: GPUBuffer
  cells: GPUBuffer
  /** The facet tags of each triangle (boundary.ts `Surface.tags`). */
  tags: GPUBuffer
  count: number
}

/** The cut face on the slicer's buffers (gpu-slice.ts), coloured by a panel's colours. */
export interface CutGeometry {
  positions: GPUBuffer
  triangles: GPUBuffer
  /** The indirect arguments of the draw, `[vertices, 1, 0, 0]`. */
  args: GPUBuffer
  /** The normalised values, per point or per triangle (`perTriangle`). */
  values: GPUBuffer
  perTriangle: boolean
}

/** What a frame draws with: the camera, the colour range and the clip. */
export interface SurfaceFrame {
  /** World to clip, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  /** The unit vector towards the camera. */
  toEye: readonly [number, number, number]
  opacity: number
  range: readonly [number, number]
  /**
   * The clip plane (position relative to the mesh's centre) and the side it removes (1: above,
   * -1: below), within `tol` on the plane; none: the whole surface and no cut face.
   */
  clip?: { axis: Axis; position: number; side: 1 | -1; tol: number; sign: 1 | -1 } | undefined
}

export class SurfacePass {
  private readonly surfaceLayout: GPUBindGroupLayout
  private readonly cutLayout: GPUBindGroupLayout
  private readonly surfacePipeline: GPURenderPipeline
  private readonly cutPipeline: GPURenderPipeline
  private readonly surfacePick: GPURenderPipeline
  private readonly cutPick: GPURenderPipeline
  private readonly surfaceUniforms: GPUBuffer
  private readonly cutUniforms: GPUBuffer
  /** The colour of each facet tag (`SURFACE_TAGS` vec4f). */
  private readonly tints: GPUBuffer
  private readonly sampler: GPUSampler
  private readonly colormap: GPUTexture
  private surface: SurfaceGeometry | undefined
  private cut: CutGeometry | undefined
  /** The values of the surface, raw (missing below `MISSING`), per vertex or per tetrahedron. */
  private values: GPUBuffer | undefined
  private perCell = false
  /** The facet tags whose walls are tinted, bit k for tag k. */
  private walls = 0
  private surfaceGroup: GPUBindGroup | undefined
  private cutGroup: GPUBindGroup | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const vertex = GPUShaderStage.VERTEX
    const fragment = GPUShaderStage.FRAGMENT
    const read = { type: 'read-only-storage' } as const
    const uniform = { type: 'uniform' } as const
    const texture = { binding: 0, visibility: fragment, texture: {} }
    const sampler = { binding: 0, visibility: fragment, sampler: {} }
    this.surfaceLayout = device.createBindGroupLayout({
      label: 'surface',
      entries: [
        { binding: 0, visibility: vertex | fragment, buffer: uniform },
        ...[1, 2, 3, 4, 7].map((binding) => ({ binding, visibility: vertex, buffer: read })),
        { ...texture, binding: 5 },
        { ...sampler, binding: 6 },
        { binding: 8, visibility: fragment, buffer: uniform },
      ],
    })
    this.cutLayout = device.createBindGroupLayout({
      label: 'cut face',
      entries: [
        { binding: 0, visibility: vertex | fragment, buffer: uniform },
        ...[1, 2, 3].map((binding) => ({ binding, visibility: vertex, buffer: read })),
        { ...texture, binding: 4 },
        { ...sampler, binding: 5 },
      ],
    })
    const surfaceModule = device.createShaderModule({ label: 'surface', code: surfaceCode })
    const cutModule = device.createShaderModule({ label: 'cut face', code: cutCode })
    const pipeline = (
      label: string,
      module: GPUShaderModule,
      layout: GPUBindGroupLayout,
      cullMode: GPUCullMode,
      pick: boolean,
    ) =>
      device.createRenderPipeline({
        label,
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: 'vs' },
        fragment: pick
          ? { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] }
          : { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
        // the boundary is wound counterclockwise from outside: its back faces are inside
        primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
        multisample: { count: pick ? 1 : sampleCount },
      })
    const { surfaceLayout, cutLayout } = this
    this.surfacePipeline = pipeline('surface', surfaceModule, surfaceLayout, 'back', false)
    this.surfacePick = pipeline('surface pick', surfaceModule, surfaceLayout, 'back', true)
    // the cut face is seen from either side (the slicer's winding depends on the axis)
    this.cutPipeline = pipeline('cut face', cutModule, cutLayout, 'none', false)
    this.cutPick = pipeline('cut face pick', cutModule, cutLayout, 'none', true)
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.surfaceUniforms = uniforms('surface uniforms', SURFACE_UNIFORM_BYTES)
    this.cutUniforms = uniforms('cut face uniforms', CUT_UNIFORM_BYTES)
    this.tints = uniforms('wall tints', 16 * SURFACE_TAGS)
    // as the 2D mesh pass: linear between the entries, the sRGB bytes as they are
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.colormap = device.createTexture({
      label: '3d colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
  }

  /** The renderer's buffers of the boundary surface, or none. */
  setSurface(surface: SurfaceGeometry | undefined): void {
    this.surface = surface
    this.surfaceGroup = undefined
  }

  /** The cut face's buffers (again after the slicer's grew), or none. */
  setCut(cut: CutGeometry | undefined): void {
    this.cut = cut
    this.cutGroup = undefined
  }

  /**
   * The values of the surface (gpu-slice.ts `GpuSliceColours.inputs`: f32, missing below
   * `MISSING`), one per vertex or one per tetrahedron (`perCell`); none: the surface is not drawn.
   */
  setValues(values: GPUBuffer | undefined, perCell: boolean): void {
    if (values !== this.values) this.surfaceGroup = undefined
    this.values = values
    this.perCell = perCell
  }

  /**
   * The walls drawn: the facet tags (bit k for tag k of the mesh) and the colour of each (sRGB
   * bytes, by bit).
   */
  setWalls(mask: number, colours: readonly (readonly [number, number, number])[]): void {
    this.walls = mask
    const data = new Float32Array(4 * SURFACE_TAGS)
    colours.slice(0, SURFACE_TAGS).forEach(([r, g, b], k) => {
      data.set([r / 255, g / 255, b / 255, 1], 4 * k)
    })
    this.device.queue.writeBuffer(this.tints, 0, data)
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

  /** Draws the surface and, with a clip, the cut face into `pass`. */
  encode(pass: GPURenderPassEncoder, frame: SurfaceFrame): void {
    this.draw(pass, frame, false)
  }

  /**
   * Draws the surface and the cut face of `frame` as `encode` does, into a pass of a pick: the
   * depth of what is drawn and its id (`PICKED`), into a `PICK_FORMAT` target. Call it after
   * `encode` of the same frame (it draws with the uniforms that wrote).
   */
  encodePick(pass: GPURenderPassEncoder, frame: SurfaceFrame): void {
    this.draw(pass, frame, true)
  }

  destroy(): void {
    this.surfaceUniforms.destroy()
    this.cutUniforms.destroy()
    this.tints.destroy()
    this.colormap.destroy()
  }

  private draw(pass: GPURenderPassEncoder, frame: SurfaceFrame, pick: boolean): void {
    if (frame.opacity <= 0) return
    this.encodeSurface(pass, frame, pick)
    if (frame.clip) this.encodeCut(pass, frame, frame.clip, pick)
  }

  private encodeSurface(pass: GPURenderPassEncoder, frame: SurfaceFrame, pick: boolean): void {
    const { surface, values } = this
    if (!surface || !values || surface.count === 0) return
    if (!pick) {
      const data = new ArrayBuffer(SURFACE_UNIFORM_BYTES)
      const f = new Float32Array(data)
      const u = new Uint32Array(data)
      f.set(frame.viewProj, 0)
      f.set(frame.toEye, 16)
      f[19] = frame.opacity
      f[20] = HEADLIGHT.ambient
      f[21] = HEADLIGHT.diffuse
      f[22] = frame.range[0]
      f[23] = frame.range[1] - frame.range[0]
      const clip = frame.clip
      u[24] = clip?.axis ?? 0
      f[25] = clip?.position ?? 0
      f[26] = clip?.side ?? 0
      f[27] = clip?.tol ?? 0
      u[28] = this.perCell ? 1 : 0
      u[29] = this.walls
      f[30] = WALL_TINT
      this.device.queue.writeBuffer(this.surfaceUniforms, 0, data)
    }
    this.surfaceGroup ??= this.device.createBindGroup({
      label: 'surface',
      layout: this.surfaceLayout,
      entries: [
        { binding: 0, resource: { buffer: this.surfaceUniforms } },
        { binding: 1, resource: { buffer: surface.positions } },
        { binding: 2, resource: { buffer: surface.triangles } },
        { binding: 3, resource: { buffer: surface.cells } },
        { binding: 4, resource: { buffer: values } },
        { binding: 5, resource: this.colormap.createView() },
        { binding: 6, resource: this.sampler },
        { binding: 7, resource: { buffer: surface.tags } },
        { binding: 8, resource: { buffer: this.tints } },
      ],
    })
    pass.setPipeline(pick ? this.surfacePick : this.surfacePipeline)
    pass.setBindGroup(0, this.surfaceGroup)
    pass.draw(3 * surface.count)
  }

  private encodeCut(
    pass: GPURenderPassEncoder,
    frame: SurfaceFrame,
    clip: NonNullable<SurfaceFrame['clip']>,
    pick: boolean,
  ): void {
    const { cut } = this
    if (!cut) return
    if (!pick) {
      const data = new ArrayBuffer(CUT_UNIFORM_BYTES)
      const f = new Float32Array(data)
      const u = new Uint32Array(data)
      f.set(frame.viewProj, 0)
      u[16] = clip.axis
      f[17] = clip.position
      f[18] = clip.sign
      f[19] = frame.opacity
      u[20] = cut.perTriangle ? 1 : 0
      this.device.queue.writeBuffer(this.cutUniforms, 0, data)
    }
    this.cutGroup ??= this.device.createBindGroup({
      label: 'cut face',
      layout: this.cutLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cutUniforms } },
        { binding: 1, resource: { buffer: cut.positions } },
        { binding: 2, resource: { buffer: cut.triangles } },
        { binding: 3, resource: { buffer: cut.values } },
        { binding: 4, resource: this.colormap.createView() },
        { binding: 5, resource: this.sampler },
      ],
    })
    pass.setPipeline(pick ? this.cutPick : this.cutPipeline)
    pass.setBindGroup(0, this.cutGroup)
    pass.drawIndirect(cut.args, 0)
  }
}
