// The lines of the 3D view (shaders/line3d.wgsl): the edges of the boundary surface, of the walls
// inside the mesh (drawn while one of their tags is) and of the clip plane's cut, and the cut
// outlines of the tags, in the styles of the 2D lines (gpu/style.ts, gpu/line-pass.ts
// `LineStyle`). Depth tested against the surface and the cut face without
// writing depth, drawn a little towards the eye so that they sit on the faces they lie on. A
// `Line3dLayer` is one set of segments with its styles, each drawn in turn (a dark halo under a
// coloured core); the segments of a cut are drawn indirectly from the slicer's buffers, those of the
// surface from its buffers (shared-surface.ts), which the layer does not own.
import { isOpaque, type LineStyle } from '../gpu/line-pass'
import { PREMULTIPLIED } from '../gpu/mesh-pass'
import type { Axis } from '../slice/plane'
import code from './shaders/line3d.wgsl?raw'
import type { GpuEdges } from './shared-surface'
import { DEPTH_FORMAT } from './surface-pass'

/** The bytes of the uniforms of shaders/line3d.wgsl: 44 numbers, then a matrix at 176. */
const UNIFORM_BYTES = 240

/** What the lines of a frame are drawn with. */
export interface Line3dFrame {
  /** World to clip, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  /** Its inverse, column-major: the planes of the faces to clip space. */
  invViewProj: Float32Array
  /** The eye, relative to the mesh's centre. */
  eye: readonly [number, number, number]
  /** Device px per um at a view depth of 1 um. */
  pxPerUm: number
  /** The projection's `ndc z = a + depthB / w` (orbit.ts `projMatrix`, its element 14). */
  depthB: number
  /** The canvas in device px, and its device px per CSS px. */
  viewport: readonly [number, number]
  dpr: number
  /** The clip of the surface's edges (position relative to the mesh's centre), or none. */
  clip?: { axis: Axis; position: number; side: 1 | -1; tol: number } | undefined
  /**
   * The clip plane the lifted segments lie on (position relative to the mesh's centre, the sign
   * of its picture, the side the clip removes).
   */
  plane?: { axis: Axis; position: number; sign: 1 | -1; side: 1 | -1 } | undefined
  /** The facet tags drawn (bit k: the mesh's facet tag k): the walls inside whose edges show. */
  walls: number
}

/** The segments of a layer: the surface's edges, or a cut's segments lifted onto the plane. */
export type Line3dSegments =
  | {
      kind: 'edges'
      /** `[V, 3]` f32 points relative to the mesh's centre. */
      positions: GPUBuffer
      /**
       * The edges: `[E, 2]` vertex pairs, the two triangles on their sides and their sizes
       * (`[E, 2]` um).
       */
      edges: GpuEdges
      /** The surface's triangles (the faces' vertices). */
      triangles: GPUBuffer
      /**
       * Of the walls inside the mesh: the facet tags of the surface's triangles, of which an edge
       * is drawn while one of its triangles has a tag drawn (`Line3dFrame.walls`), seen from
       * either side as the walls are.
       */
      tags?: GPUBuffer | undefined
    }
  | {
      kind: 'lifted'
      /** The slicer's segments: `[2 k]` vec2f points of the plane's picture, `(2k, 2k + 1)`. */
      positions: GPUBuffer
      identity: GPUBuffer
      /** The indirect arguments `[6, segments, 0, 0]`. */
      args: GPUBuffer
      /** The sizes of the cuts on each side (`[k, 2]` um), for a style with `sizeFade`. */
      sizes?: GPUBuffer | undefined
    }

export class Line3dPass {
  readonly layout: GPUBindGroupLayout
  /** Translucent styles: blended with their coverage. */
  readonly pipeline: GPURenderPipeline
  /** Opaque styles: per sample, as they are. */
  readonly opaque: GPURenderPipeline
  /** The bindings a layer has no use for (never read). */
  readonly none: GPUBuffer

  constructor(
    readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
    const read = { type: 'read-only-storage' } as const
    this.layout = device.createBindGroupLayout({
      label: 'line 3d',
      entries: [
        { binding: 0, visibility: both, buffer: { type: 'uniform' } },
        ...[1, 2, 3, 4, 5, 6].map((binding) => ({
          binding,
          visibility: GPUShaderStage.VERTEX,
          buffer: read,
        })),
      ],
    })
    const module = device.createShaderModule({ label: 'line 3d', code })
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] })
    const make = (label: string, entryPoint: string, blend?: GPUBlendState) =>
      device.createRenderPipeline({
        label,
        layout,
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint, targets: [blend ? { format, blend } : { format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        // on the faces, not hiding each other
        depthStencil: {
          format: DEPTH_FORMAT,
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
        multisample: { count: sampleCount },
      })
    this.pipeline = make('line 3d', 'fs', PREMULTIPLIED)
    this.opaque = make('line 3d opaque', 'fs_opaque')
    this.none = device.createBuffer({
      label: 'line 3d none',
      size: 16,
      usage: GPUBufferUsage.STORAGE,
    })
  }

  /** A layer of `segments` drawn in `styles` in turn. */
  layer(segments: Line3dSegments, styles: readonly LineStyle[]): Line3dLayer {
    return new Line3dLayer(this, segments, styles)
  }

  destroy(): void {
    this.none.destroy()
  }
}

export class Line3dLayer {
  private readonly lifted: boolean
  /** Edges of the walls inside the mesh: two-sided, drawn while one of their tags is. */
  private readonly inner: boolean
  private readonly count: number
  private readonly indirect: GPUBuffer | undefined
  private readonly sized: boolean
  private readonly draws: {
    style: LineStyle
    pipeline: GPURenderPipeline
    uniforms: GPUBuffer
    bindGroup: GPUBindGroup
  }[]

  /** The number of styles. */
  get styles(): number {
    return this.draws.length
  }

  constructor(
    private readonly pass: Line3dPass,
    segments: Line3dSegments,
    styles: readonly LineStyle[],
  ) {
    const { device } = pass
    let bindings: GPUBuffer[]
    if (segments.kind === 'edges') {
      const { edges } = segments
      this.lifted = false
      this.inner = segments.tags !== undefined
      this.count = edges.count
      this.indirect = undefined
      this.sized = true
      bindings = [
        segments.positions,
        edges.segments,
        edges.sizes,
        edges.faces,
        segments.triangles,
        segments.tags ?? pass.none,
      ]
    } else {
      this.lifted = true
      this.inner = false
      this.count = 0
      this.indirect = segments.args
      this.sized = segments.sizes !== undefined
      bindings = [
        segments.positions,
        segments.identity,
        segments.sizes ?? pass.none,
        pass.none,
        pass.none,
        pass.none,
      ]
    }
    this.draws = styles.map((style) => {
      const uniforms = device.createBuffer({
        label: 'line 3d uniforms',
        size: UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
      const bindGroup = device.createBindGroup({
        label: 'line 3d',
        layout: pass.layout,
        entries: [
          { binding: 0, resource: { buffer: uniforms } },
          ...bindings.map((buffer, k) => ({ binding: k + 1, resource: { buffer } })),
        ],
      })
      return { style, pipeline: isOpaque(style) ? pass.opaque : pass.pipeline, uniforms, bindGroup }
    })
  }

  /**
   * Draws the layer's style `index` into `render`. The renderer draws style 0 of every layer
   * first, then style 1: the halos of all tags under all their colours.
   */
  encode(render: GPURenderPassEncoder, index: number, frame: Line3dFrame): void {
    const draw = this.draws[index]
    if (!draw || (!this.lifted && this.count === 0)) return
    if (this.inner && frame.walls === 0) return
    if (this.lifted && !frame.plane) return
    const { style, pipeline, uniforms, bindGroup } = draw
    const { dpr } = frame
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    const [r, g, b, a] = style.colour
    const [fadeStart, fadeSpan] = style.fade ?? [0, 0]
    const [sizeStart, sizeSpan] = (this.sized ? style.sizeFade : undefined) ?? [0, 0]
    f.set(frame.viewProj, 0)
    f.set(frame.eye, 16)
    f[19] = frame.pxPerUm
    f.set(frame.viewport, 20)
    f[22] = fadeStart * dpr
    f[23] = fadeSpan * dpr
    f.set([r * a, g * a, b * a, a], 24)
    f[28] = style.width * dpr
    f[29] = style.extend * dpr
    f[30] = sizeStart * dpr
    f[31] = sizeSpan * dpr
    f[32] = frame.depthB
    u[33] = this.lifted ? 1 : 0
    const plane = this.lifted ? frame.plane : undefined
    u[34] = plane?.axis ?? 0
    f[35] = plane?.position ?? 0
    f[36] = plane?.sign ?? 1
    // the lifted segments lie on the clip plane: never clipped
    const clip = this.lifted ? undefined : frame.clip
    u[37] = clip?.axis ?? 0
    f[38] = clip?.position ?? 0
    f[39] = clip?.side ?? 0
    f[40] = clip?.tol ?? 0
    f[41] = plane?.side ?? 1
    u[42] = this.inner ? 1 : 0
    u[43] = frame.walls >>> 0
    f.set(frame.invViewProj, 44)
    this.pass.device.queue.writeBuffer(uniforms, 0, data)
    render.setPipeline(pipeline)
    render.setBindGroup(0, bindGroup)
    if (this.indirect) render.drawIndirect(this.indirect, 0)
    // an edge: a quad on each of its sides
    else render.draw(12, this.count)
  }

  destroy(): void {
    for (const { uniforms } of this.draws) uniforms.destroy()
  }
}
