// The passes of the 3D view's cutaway: the boundary surface of the mesh, lit and clipped
// (shaders/surface.wgsl), and the cut face of the clip, the shared slicer's slice lifted onto
// the plane (shaders/cut.wgsl). Both share the colormap texture, the depth buffer (the near
// face of the surface wins; the cut face, seen only from the side the clip removes, is the
// front of what is kept there and is drawn over it) and the premultiplied blending of the 2D
// mesh pass. The surface's buffers are shared (shared-surface.ts; its values those of the
// renderer's slice colours); the pass owns the colormap texture, the tints of the walls and the
// uniforms. A pick draws the same surface and cut face into one texel of a small target per
// pick (`encodePick`), the projection moved so that the picked pixel fills it: the depth of
// what it shows and its id, in a colour target, as a depth texture is only ever copied whole.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import { HEADLIGHT, WALL_TINT } from '../gpu/style'
import type { Axis } from '../slice/plane'
import { SURFACE_TAGS } from './boundary'
import cutShader from './shaders/cut.wgsl?raw'
import logPlace from '../gpu/shaders/log-place.wgsl?raw'
import { encodeShell, shellPipelines, type ShellPipelines } from './shell'
import surfaceShader from './shaders/surface.wgsl?raw'
import { bindGroupLayout, pipelineLayout, renderPipeline, shaderModule } from '../gpu/compiled'

/** shaders/surface.wgsl with its number of tags: `SURFACE_TAGS` is the one source of it. */
const surfaceCode = [
  `const SURFACE_TAGS: u32 = ${String(SURFACE_TAGS)}u;`,
  surfaceShader,
  logPlace,
].join('\n')
const cutCode = `${cutShader}\n${logPlace}`

/** The format of the depth buffer. */
export const DEPTH_FORMAT: GPUTextureFormat = 'depth32float'

/** The format of a pick: the depth of what a pixel shows, and its id (`PICKED`). */
export const PICK_FORMAT: GPUTextureFormat = 'rg32float'

/**
 * The ids a pick reads: the page (or a missing value), the surface, the cut face, an iso-surface
 * (iso-draw.ts), the cloud of the volume (volume-draw.ts), a vessel's tube (tubes.ts: `vessel`
 * plus the index of its segment).
 */
export const PICKED = { none: 0, surface: 1, cut: 2, iso: 3, volume: 4, vessel: 5 } as const

/** The picks one frame serves, each a texel of the picks' target. */
export const PICKS_PER_FRAME = 16

/** The bytes between the uniforms of two picks (the alignment of a dynamic offset). */
const PICK_STRIDE = 256

/** The bytes of the uniforms of shaders/surface.wgsl (136, rounded up to 16). */
const SURFACE_UNIFORM_BYTES = 144
/** The bytes of the uniforms of shaders/cut.wgsl (88, rounded up to 16). */
const CUT_UNIFORM_BYTES = 96

/**
 * The boundary surface on the renderer's buffers: `count` triangles and the tetrahedron of each.
 */
export interface SurfaceGeometry {
  /** `[V, 3]` f32, relative to the mesh's centre. */
  positions: GPUBuffer
  triangles: GPUBuffer
  cells: GPUBuffer
  /** The facet tags of each triangle (boundary.ts `Surface.tags`). */
  tags: GPUBuffer
  count: number
  /** The triangles of the boundary, the first; those after are walls inside the mesh. */
  boundary: number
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
  /** The scale of the colours: hi / lo of the range in log, 0 linear (range.ts `logRatio`). */
  logRatio: number
  /**
   * The clip plane (position relative to the mesh's centre) and the side it removes (1: above,
   * -1: below), within `tol` on the plane; none: the whole surface and no cut face. `seen`: the
   * eye is on the removed side, from which the cut face shows (from the kept side the body hides
   * it).
   */
  clip?:
    | { axis: Axis; position: number; side: 1 | -1; tol: number; sign: 1 | -1; seen: boolean }
    | undefined
  /**
   * The surface as a see-through shell over the iso-surfaces drawn before it (shell.ts): both its
   * sides, lit on either, as a box seen into where the clip opens it, without the cut face; the
   * nearest layer of each side blended over what lies behind it, the inner side's first. Its picks
   * see both sides.
   */
  shell?: boolean | undefined
  /**
   * The surface and the cut face drawn into the depth buffer alone, at opacity 0 (the volume
   * mode: its lines behind them are hidden).
   */
  depthOnly?: boolean | undefined
}

export class SurfacePass {
  private readonly surfaceLayout: GPUBindGroupLayout
  private readonly cutLayout: GPUBindGroupLayout
  private readonly surfacePipeline: GPURenderPipeline
  /** The pipelines of the shell (`SurfaceFrame.shell`). */
  private readonly shell: ShellPipelines
  private readonly cutPipeline: GPURenderPipeline
  private readonly surfacePick: GPURenderPipeline
  private readonly cutPick: GPURenderPipeline
  private readonly pickLayout: GPUBindGroupLayout
  /** Per pick of a frame: the picked pixel's centre in NDC and the canvas in px. */
  private readonly pickUniforms: GPUBuffer
  private readonly pickGroup: GPUBindGroup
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
    this.surfaceLayout = bindGroupLayout(device, {
      label: 'surface',
      entries: [
        { binding: 0, visibility: vertex | fragment, buffer: uniform },
        ...[1, 2, 3, 4, 7].map((binding) => ({ binding, visibility: vertex, buffer: read })),
        { ...texture, binding: 5 },
        { ...sampler, binding: 6 },
        { binding: 8, visibility: fragment, buffer: uniform },
      ],
    })
    this.cutLayout = bindGroupLayout(device, {
      label: 'cut face',
      entries: [
        { binding: 0, visibility: vertex | fragment, buffer: uniform },
        ...[1, 2, 3].map((binding) => ({ binding, visibility: vertex, buffer: read })),
        { ...texture, binding: 4 },
        { ...sampler, binding: 5 },
      ],
    })
    this.pickLayout = bindGroupLayout(device, {
      label: 'pick',
      entries: [{ binding: 0, visibility: vertex, buffer: { ...uniform, hasDynamicOffset: true } }],
    })
    const surfaceModule = shaderModule(device, { label: 'surface', code: surfaceCode })
    const cutModule = shaderModule(device, { label: 'cut face', code: cutCode })
    const pipeline = (
      label: string,
      module: GPUShaderModule,
      layout: GPUBindGroupLayout,
      cullMode: GPUCullMode,
      pick: boolean,
      depthCompare: GPUCompareFunction,
    ) =>
      renderPipeline(device, {
        label,
        layout: pipelineLayout(device, {
          bindGroupLayouts: pick ? [layout, this.pickLayout] : [layout],
        }),
        vertex: { module, entryPoint: pick ? 'vs_pick' : 'vs' },
        fragment: pick
          ? { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] }
          : { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
        // the boundary is wound counterclockwise from outside: its back faces are inside
        primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare },
        multisample: { count: pick ? 1 : sampleCount },
      })
    const { surfaceLayout, cutLayout } = this
    this.surfacePipeline = pipeline('surface', surfaceModule, surfaceLayout, 'back', false, 'less')
    this.surfacePick = pipeline('surface pick', surfaceModule, surfaceLayout, 'back', true, 'less')
    this.shell = shellPipelines(device, surfaceModule, [surfaceLayout, this.pickLayout], {
      format,
      sampleCount,
    })
    // the cut face, drawn only when seen from the removed side, where nothing of the kept body is
    // in front of it (it is the kept body's front there): over the surface and the lines on it
    // whatever their depth, so that a wall which meets the plane at a grazing angle does not show
    // through where its depth and the plane's round alike, nor do the lines on such a wall. Its
    // winding depends on the axis: no culling.
    this.cutPipeline = pipeline('cut face', cutModule, cutLayout, 'none', false, 'always')
    this.cutPick = pipeline('cut face pick', cutModule, cutLayout, 'none', true, 'always')
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.surfaceUniforms = uniforms('surface uniforms', SURFACE_UNIFORM_BYTES)
    this.cutUniforms = uniforms('cut face uniforms', CUT_UNIFORM_BYTES)
    this.tints = uniforms('wall tints', 16 * SURFACE_TAGS)
    this.pickUniforms = uniforms('pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.pickGroup = device.createBindGroup({
      label: 'pick',
      layout: this.pickLayout,
      entries: [{ binding: 0, resource: { buffer: this.pickUniforms, size: 16 } }],
    })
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

  /**
   * Draws the surface into `pass`; `encodeCutFace` then draws the cut face, over what was drawn
   * since (the lines of the faces behind it).
   */
  encode(pass: GPURenderPassEncoder, frame: SurfaceFrame): void {
    this.prepare(frame)
    if (frame.opacity > 0 || frame.depthOnly) {
      this.encodeSurface(pass, undefined, frame.shell === true)
    }
  }

  /**
   * Draws the cut face of `frame`'s clip into `pass`, when it is seen, after `encode` of the same
   * frame: over whatever was drawn before it, as nothing of the kept body is in front of it.
   */
  encodeCutFace(pass: GPURenderPassEncoder, frame: SurfaceFrame): void {
    if ((frame.opacity > 0 || frame.depthOnly) && frame.clip?.seen && !frame.shell) {
      this.encodeCut(pass)
    }
  }

  /**
   * Writes the uniforms of `frame`, which `encode` and `encodePicks` draw with: a frame of picks
   * only (nothing drawn to the canvas) calls it before `encodePicks`.
   */
  prepare(frame: SurfaceFrame): void {
    const { surface, values, cut } = this
    if (surface && values && surface.count > 0) {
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
      u[31] = surface.boundary
      u[32] = frame.shell ? 1 : 0
      f[33] = frame.logRatio
      this.device.queue.writeBuffer(this.surfaceUniforms, 0, data)
    }
    const clip = frame.clip
    if (clip && cut) {
      const data = new ArrayBuffer(CUT_UNIFORM_BYTES)
      const f = new Float32Array(data)
      const u = new Uint32Array(data)
      f.set(frame.viewProj, 0)
      u[16] = clip.axis
      f[17] = clip.position
      f[18] = clip.sign
      f[19] = frame.opacity
      u[20] = cut.perTriangle ? 1 : 0
      f[21] = frame.logRatio
      this.device.queue.writeBuffer(this.cutUniforms, 0, data)
    }
  }

  /**
   * Draws the surface and the cut face of `frame` as `encode` does into a pass of the picks: for
   * the pick k of `pixels` (device px of the canvas of `size`), texel `(k, 0)` of a
   * `PICK_FORMAT` target gets the depth of what its pixel shows and its id (`PICKED`). At most
   * `PICKS_PER_FRAME` pixels. Call it after `encode` or `prepare` of the same frame (it draws
   * with the uniforms they wrote).
   */
  encodePicks(
    pass: GPURenderPassEncoder,
    frame: SurfaceFrame,
    pixels: readonly (readonly [number, number])[],
    size: readonly [number, number],
  ): void {
    if (pixels.length > PICKS_PER_FRAME) throw new Error('too many picks for one frame')
    const [width, height] = size
    const data = new Float32Array((PICK_STRIDE / 4) * Math.max(pixels.length, 1))
    pixels.forEach(([x, y], k) => {
      const o = (PICK_STRIDE / 4) * k
      data.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2, width, height], o)
    })
    this.device.queue.writeBuffer(this.pickUniforms, 0, data)
    pixels.forEach((_, k) => {
      pass.setViewport(k, 0, 1, 1, 0, 1)
      pass.setScissorRect(k, 0, 1, 1)
      this.draw(pass, frame, PICK_STRIDE * k)
    })
  }

  destroy(): void {
    this.surfaceUniforms.destroy()
    this.cutUniforms.destroy()
    this.tints.destroy()
    this.pickUniforms.destroy()
    this.colormap.destroy()
  }

  /**
   * Draws for the pick of that offset of the uniforms: the surface (as the shell, both its sides,
   * in the iso mode) and the cut face. At opacity 0 nothing is drawn to the canvas, but a pick
   * still reads what lies under the pixel, as a click on the 2D slice at opacity 0 still pins.
   */
  private draw(pass: GPURenderPassEncoder, frame: SurfaceFrame, pick: number): void {
    this.encodeSurface(pass, pick, frame.shell === true)
    if (frame.clip?.seen && !frame.shell) this.encodeCut(pass, pick)
  }

  private encodeSurface(pass: GPURenderPassEncoder, pick?: number, shell = false): void {
    const { surface, values } = this
    if (!surface || !values || surface.count === 0) return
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
    pass.setBindGroup(0, this.surfaceGroup)
    const count = 3 * surface.count
    if (pick !== undefined) {
      pass.setPipeline(shell ? this.shell.pick : this.surfacePick)
      pass.setBindGroup(1, this.pickGroup, [pick])
      pass.draw(count)
    } else if (shell) {
      encodeShell(pass, this.shell, count)
    } else {
      pass.setPipeline(this.surfacePipeline)
      pass.draw(count)
    }
  }

  private encodeCut(pass: GPURenderPassEncoder, pick?: number): void {
    const { cut } = this
    if (!cut) return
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
    pass.setPipeline(pick === undefined ? this.cutPipeline : this.cutPick)
    pass.setBindGroup(0, this.cutGroup)
    if (pick !== undefined) pass.setBindGroup(1, this.pickGroup, [pick])
    pass.drawIndirect(cut.args, 0)
  }
}
