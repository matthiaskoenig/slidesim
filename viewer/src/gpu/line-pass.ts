// The line passes: segments between mesh vertices (the mesh edges, the tag outlines) drawn as
// antialiased quads of a width in CSS px (shaders/line.wgsl). A `LineLayer` is one set of
// segments with its styles, each drawn in turn (a dark halo under a coloured core). The segments
// of a slice computed on the GPU (slice/gpu-slice.ts) are drawn indirectly, their count on the
// GPU, from the slicer's buffer of segments (shared by every layer of its cuts).
import { PREMULTIPLIED, source } from './mesh-pass'
import code from './shaders/line.wgsl?raw'

/** How a layer's segments are drawn; lengths in CSS px. */
export interface LineStyle {
  /** RGBA, 0 to 1, not premultiplied. */
  colour: readonly [number, number, number, number]
  width: number
  /** Past each end: 0 butt caps, `width / 2` square caps. */
  extend: number
  /** Segments shorter than `fade[0]` on screen are not drawn; they fade in over `fade[1]` more. */
  fade?: readonly [number, number]
}

/** The bytes of the uniforms of shaders/line.wgsl. */
const UNIFORM_BYTES = 64

export class LinePass {
  readonly pipeline: GPURenderPipeline

  constructor(
    readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const module = device.createShaderModule({ label: 'line', code })
    this.pipeline = device.createRenderPipeline({
      label: 'line',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sampleCount },
    })
  }

  /**
   * A layer of `segments` (vertex pairs into `positions`, or a buffer of them which the caller
   * owns), drawn in `styles` in turn; with `indirect`, as many of them as its arguments
   * (`[6, segments, 0, 0]` u32) say.
   */
  layer(
    positions: GPUBuffer,
    segments: Uint32Array | GPUBuffer,
    styles: readonly LineStyle[],
    indirect?: GPUBuffer,
  ): LineLayer {
    return new LineLayer(this, positions, segments, styles, indirect)
  }
}

export class LineLayer {
  private readonly segments: GPUBuffer
  /** Whether the layer made `segments` (and frees it). */
  private readonly owned: boolean
  private readonly count: number
  private readonly draws: { style: LineStyle; uniforms: GPUBuffer; bindGroup: GPUBindGroup }[]

  /** The number of styles. */
  get styles(): number {
    return this.draws.length
  }

  constructor(
    private readonly pass: LinePass,
    positions: GPUBuffer,
    segments: Uint32Array | GPUBuffer,
    styles: readonly LineStyle[],
    private readonly indirect?: GPUBuffer,
  ) {
    const { device, pipeline } = pass
    if (segments instanceof Uint32Array) {
      this.count = segments.length / 2
      this.segments = device.createBuffer({
        label: 'line segments',
        size: Math.max(segments.byteLength, 8),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(this.segments, 0, source(segments))
      this.owned = true
    } else {
      // drawn indirectly: the count is the GPU's
      this.count = segments.size / 8
      this.segments = segments
      this.owned = false
    }
    this.draws = styles.map((style) => {
      const uniforms = device.createBuffer({
        label: 'line uniforms',
        size: UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
      const bindGroup = device.createBindGroup({
        label: 'line',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniforms } },
          { binding: 1, resource: { buffer: positions } },
          { binding: 2, resource: { buffer: this.segments } },
        ],
      })
      return { style, uniforms, bindGroup }
    })
  }

  /**
   * Draws the layer's style `index` into `render`, with the view's transform `[kx, ky, ox, oy]`
   * (view.ts), the canvas in device px and its device px per CSS px. The renderer draws style 0
   * of every layer first, then style 1: the halos of all tags under all their colours, so that no
   * halo covers the colour of another tag where they meet.
   */
  encode(
    render: GPURenderPassEncoder,
    index: number,
    view: Float32Array,
    viewport: readonly [number, number],
    dpr: number,
  ): void {
    const draw = this.draws[index]
    if (this.count === 0 || !draw) return
    const { device, pipeline } = this.pass
    render.setPipeline(pipeline)
    const { style, uniforms, bindGroup } = draw
    const [r, g, b, a] = style.colour
    const [fadeStart, fadeSpan] = style.fade ?? [0, 0]
    device.queue.writeBuffer(
      uniforms,
      0,
      Float32Array.from([
        ...view,
        viewport[0],
        viewport[1],
        fadeStart * dpr,
        fadeSpan * dpr,
        r * a,
        g * a,
        b * a,
        a,
        style.width * dpr,
        style.extend * dpr,
        0,
        0,
      ]),
    )
    render.setBindGroup(0, bindGroup)
    if (this.indirect) render.drawIndirect(this.indirect, 0)
    else render.draw(6, this.count)
  }

  destroy(): void {
    if (this.owned) this.segments.destroy()
    for (const { uniforms } of this.draws) uniforms.destroy()
  }
}
