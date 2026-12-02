// The passes of the 3D view's cutaway: the boundary surface of the mesh, lit and clipped
// (shaders/surface.wgsl), and the cut face of the clip, the shared slicer's slice lifted onto the
// plane (shaders/cut.wgsl). Both share the colormap texture, the depth buffer (depth-tested, the
// near face wins) and the premultiplied blending of the 2D mesh pass. The surface's buffers are
// the renderer's; the pass owns its values, the colormap texture and the uniforms.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import { HEADLIGHT } from '../gpu/style'
import type { Axis } from '../slice/plane'
import cutCode from './shaders/cut.wgsl?raw'
import surfaceCode from './shaders/surface.wgsl?raw'

/** The format of the depth buffer. */
export const DEPTH_FORMAT: GPUTextureFormat = 'depth32float'

/** The bytes of the uniforms of shaders/surface.wgsl (116, rounded up to 16). */
const SURFACE_UNIFORM_BYTES = 128
/** The bytes of the uniforms of shaders/cut.wgsl (84, rounded up to 16). */
const CUT_UNIFORM_BYTES = 96

/** A value below which is missing (slice.wgsl `MISSING_BELOW`): what NaN is uploaded as. */
const MISSING = -3e38

/** The boundary surface on the renderer's buffers: `count` triangles and the tetrahedron of each. */
export interface SurfaceGeometry {
  /** `[V, 3]` f32, relative to the mesh's centre. */
  positions: GPUBuffer
  triangles: GPUBuffer
  cells: GPUBuffer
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
  private readonly surfacePipeline: GPURenderPipeline
  private readonly cutPipeline: GPURenderPipeline
  private readonly surfaceUniforms: GPUBuffer
  private readonly cutUniforms: GPUBuffer
  private readonly sampler: GPUSampler
  private readonly colormap: GPUTexture
  private surface: SurfaceGeometry | undefined
  private cut: CutGeometry | undefined
  /** The values of the surface, raw (missing below `MISSING`), per vertex or per tetrahedron. */
  private values: GPUBuffer | undefined
  private perCell = false
  private surfaceGroup: GPUBindGroup | undefined
  private cutGroup: GPUBindGroup | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const depthStencil: GPUDepthStencilState = {
      format: DEPTH_FORMAT,
      depthWriteEnabled: true,
      depthCompare: 'less',
    }
    const pipeline = (label: string, code: string, cullMode: GPUCullMode) => {
      const module = device.createShaderModule({ label, code })
      return device.createRenderPipeline({
        label,
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
        // the boundary is wound counterclockwise from outside: its back faces are inside
        primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
        depthStencil,
        multisample: { count: sampleCount },
      })
    }
    this.surfacePipeline = pipeline('surface', surfaceCode, 'back')
    // the cut face is seen from either side (the slicer's winding depends on the axis)
    this.cutPipeline = pipeline('cut face', cutCode, 'none')
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.surfaceUniforms = uniforms('surface uniforms', SURFACE_UNIFORM_BYTES)
    this.cutUniforms = uniforms('cut face uniforms', CUT_UNIFORM_BYTES)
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
   * The values of the surface (NaN or infinite: missing), one per vertex or one per tetrahedron
   * (`perCell`); none: the surface is not drawn.
   */
  setValues(data: Float64Array | undefined, perCell: boolean): void {
    if (!data) {
      this.values?.destroy()
      this.values = undefined
      this.surfaceGroup = undefined
      return
    }
    const values = new Float32Array(data.length)
    for (let k = 0; k < data.length; k++) {
      const v = data[k] ?? NaN
      values[k] = Number.isFinite(v) ? v : MISSING
    }
    const bytes = Math.max(values.byteLength, 4)
    if (this.values?.size !== bytes) {
      this.values?.destroy()
      this.values = this.device.createBuffer({
        label: 'surface values',
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      this.surfaceGroup = undefined
    }
    this.device.queue.writeBuffer(this.values, 0, values)
    this.perCell = perCell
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
    if (frame.opacity <= 0) return
    this.encodeSurface(pass, frame)
    if (frame.clip) this.encodeCut(pass, frame, frame.clip)
  }

  destroy(): void {
    this.surfaceUniforms.destroy()
    this.cutUniforms.destroy()
    this.colormap.destroy()
    this.values?.destroy()
  }

  private encodeSurface(pass: GPURenderPassEncoder, frame: SurfaceFrame): void {
    const { surface, values } = this
    if (!surface || !values || surface.count === 0) return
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
    this.device.queue.writeBuffer(this.surfaceUniforms, 0, data)
    this.surfaceGroup ??= this.device.createBindGroup({
      label: 'surface',
      layout: this.surfacePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.surfaceUniforms } },
        { binding: 1, resource: { buffer: surface.positions } },
        { binding: 2, resource: { buffer: surface.triangles } },
        { binding: 3, resource: { buffer: surface.cells } },
        { binding: 4, resource: { buffer: values } },
        { binding: 5, resource: this.colormap.createView() },
        { binding: 6, resource: this.sampler },
      ],
    })
    pass.setPipeline(this.surfacePipeline)
    pass.setBindGroup(0, this.surfaceGroup)
    pass.draw(3 * surface.count)
  }

  private encodeCut(
    pass: GPURenderPassEncoder,
    frame: SurfaceFrame,
    clip: NonNullable<SurfaceFrame['clip']>,
  ): void {
    const { cut } = this
    if (!cut) return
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
    this.cutGroup ??= this.device.createBindGroup({
      label: 'cut face',
      layout: this.cutPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cutUniforms } },
        { binding: 1, resource: { buffer: cut.positions } },
        { binding: 2, resource: { buffer: cut.triangles } },
        { binding: 3, resource: { buffer: cut.values } },
        { binding: 4, resource: this.colormap.createView() },
        { binding: 5, resource: this.sampler },
      ],
    })
    pass.setPipeline(this.cutPipeline)
    pass.setBindGroup(0, this.cutGroup)
    pass.drawIndirect(cut.args, 0)
  }
}
