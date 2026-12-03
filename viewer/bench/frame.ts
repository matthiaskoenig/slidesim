// The drawing of a slice by the viewer's own passes (candidates A and B): the mesh pass for the
// coloured triangles and the line pass for the cut of the facet tags, under the view's pan and
// zoom, 4x multisampled as the renderer (src/gpu/renderer.ts) draws. A slice from the CPU
// (A) is uploaded into buffers which only grow; one from the GPU (B) is drawn from the slicer's
// buffers with indirect draws.
import { colormaps } from '../src/gpu/colormap'
import { canvasFormat, configure } from '../src/gpu/device'
import { LinePass, type LineLayer } from '../src/gpu/line-pass'
import { MeshPass } from '../src/gpu/mesh-pass'
import { tagStyles } from '../src/gpu/style'
import { View } from '../src/gpu/view'
import type { GpuSliceColours, GpuSlicer } from '../src/slice/gpu-slice'

const SAMPLES = 4

/** A storage buffer which grows to what it is given, and the bytes of the device's buffers. */
class Growing {
  buffer: GPUBuffer | undefined
  constructor(
    private readonly device: GPUDevice,
    private readonly label: string,
    private readonly usage: number,
  ) {}

  /** Writes `data`; true when the buffer is a new one (its bind groups are stale). */
  write(data: Float32Array | Uint32Array): boolean {
    const bytes = Math.max(data.byteLength, 16)
    let grew = false
    if (!this.buffer || this.buffer.size < bytes) {
      this.buffer?.destroy()
      this.buffer = this.device.createBuffer({
        label: this.label,
        size: Math.ceil((1.25 * bytes) / 16) * 16,
        usage: this.usage | GPUBufferUsage.COPY_DST,
      })
      grew = true
    }
    this.device.queue.writeBuffer(this.buffer, 0, data as Float32Array<ArrayBuffer>)
    return grew
  }
}

interface Outline {
  name: string
  positions: Growing
  args: GPUBuffer
  layer?: LineLayer | undefined
  capacity: number
}

export class SliceFrame {
  readonly view = new View()
  private readonly mesh: MeshPass
  private readonly lines: LinePass
  private target: GPUTexture | undefined
  private readonly positions: Growing
  private readonly triangles: Growing
  private outlines: Outline[] = []
  private gpuOutlines: LineLayer[] = []
  private readonly meshArgs: GPUBuffer
  private cpuGeometry = false

  constructor(
    private readonly device: GPUDevice,
    private readonly context: GPUCanvasContext,
    size: { width: number; height: number },
    /** The names of the mesh's tags (style.ts `tagNamesOf`), which their colours depend on. */
    private readonly names: readonly string[],
  ) {
    configure(context, device)
    const format = canvasFormat()
    this.mesh = new MeshPass(device, format, SAMPLES)
    this.lines = new LinePass(device, format, SAMPLES)
    this.mesh.setColormap(colormaps.viridis)
    this.view.setSize({ ...size, dpr: 1 })
    this.positions = new Growing(device, 'slice positions', GPUBufferUsage.STORAGE)
    this.triangles = new Growing(device, 'slice triangles', GPUBufferUsage.STORAGE)
    this.meshArgs = device.createBuffer({
      label: 'slice draw args',
      size: 16,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    })
  }

  /** The box of the plane, um: the view fits it and its centre is the origin. */
  setBounds(min: [number, number], max: [number, number]): void {
    this.view.setBounds({ min, max })
  }

  /** A: the slice's points (`[p, 2]` um), triangles and the segments of each facet tag's cut. */
  setCpuSlice(
    points: Float64Array,
    triangles: Uint32Array,
    outlines: { name: string; segments: Float64Array }[],
  ): void {
    const [ox, oy] = this.view.origin
    const relative = new Float32Array(points.length)
    for (let k = 0; k < points.length; k += 2) {
      relative[k] = (points[k] ?? 0) - ox
      relative[k + 1] = (points[k + 1] ?? 0) - oy
    }
    // the count in indirect arguments too: the mesh pass's bind group stays while nothing grew
    const grew = this.positions.write(relative)
    const grewTriangles = this.triangles.write(triangles)
    this.device.queue.writeBuffer(this.meshArgs, 0, Uint32Array.of(triangles.length, 1, 0, 0))
    const { buffer: positions } = this.positions
    const { buffer: tris } = this.triangles
    if (positions && tris && (grew || grewTriangles || !this.cpuGeometry)) {
      this.mesh.setGeometry(positions, tris, this.meshArgs)
      this.cpuGeometry = true
    }
    for (const { name, segments } of outlines) {
      let outline = this.outlines.find((o) => o.name === name)
      if (!outline) {
        outline = {
          name,
          positions: new Growing(this.device, `${name} cut`, GPUBufferUsage.STORAGE),
          args: this.device.createBuffer({
            label: `${name} cut args`,
            size: 16,
            usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
          }),
          capacity: 0,
        }
        this.outlines.push(outline)
      }
      const relativeSegments = new Float32Array(segments.length)
      for (let k = 0; k < segments.length; k += 2) {
        relativeSegments[k] = (segments[k] ?? 0) - ox
        relativeSegments[k + 1] = (segments[k + 1] ?? 0) - oy
      }
      const count = segments.length / 4
      const grew = outline.positions.write(relativeSegments)
      const buffer = outline.positions.buffer
      if (buffer && (grew || count > outline.capacity || !outline.layer)) {
        outline.layer?.destroy()
        outline.capacity = Math.max(count, buffer.size / 16)
        outline.layer = this.lines.layer(
          buffer,
          identity(outline.capacity),
          tagStyles(name, this.names),
          outline.args,
        )
      }
      this.device.queue.writeBuffer(outline.args, 0, Uint32Array.of(6, count, 0, 0))
    }
  }

  /** A: normalised values per point or per triangle. */
  setCpuValues(values: Float32Array, perTriangle: boolean): void {
    this.mesh.setValues(values, perTriangle)
  }

  /** B: draws the slicer's buffers (again after it grew). */
  setGpuSlice(slicer: GpuSlicer, colours: GpuSliceColours, tags: readonly string[]): void {
    this.mesh.setGeometry(slicer.positions, slicer.triangles, slicer.args)
    this.mesh.setValueBuffer(colours.values, colours.mode === 'cells')
    for (const layer of this.gpuOutlines) layer.destroy()
    this.gpuOutlines = tags.flatMap((name) => {
      const outline = slicer.outline(name)
      if (!outline) return []
      return [
        this.lines.layer(
          outline.positions,
          slicer.identity,
          tagStyles(name, this.names),
          outline.args,
        ),
      ]
    })
  }

  /** B: the values changed between nodal and cells. */
  setGpuMode(colours: GpuSliceColours): void {
    this.mesh.setValueBuffer(colours.values, colours.mode === 'cells')
  }

  /** Draws a frame; resolves once the GPU has done it. */
  draw(): Promise<void> {
    const texture = this.context.getCurrentTexture()
    if (this.target?.width !== texture.width || this.target.height !== texture.height) {
      this.target?.destroy()
      this.target = this.device.createTexture({
        label: 'multisampled target',
        size: [texture.width, texture.height],
        format: texture.format,
        sampleCount: SAMPLES,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      })
    }
    const encoder = this.device.createCommandEncoder({ label: 'frame' })
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.target.createView(),
          resolveTarget: texture.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'discard',
        },
      ],
    })
    const view = this.view.uniforms()
    const viewport = [texture.width, texture.height] as const
    this.mesh.encode(pass, view, 1)
    const layers = [
      ...this.outlines.flatMap((o) => (o.layer ? [o.layer] : [])),
      ...this.gpuOutlines,
    ]
    const styles = Math.max(0, ...layers.map((layer) => layer.styles))
    for (let index = 0; index < styles; index++) {
      for (const layer of layers) layer.encode(pass, index, view, viewport, 1)
    }
    pass.end()
    this.device.queue.submit([encoder.finish()])
    return this.device.queue.onSubmittedWorkDone()
  }

  destroy(): void {
    this.mesh.destroy()
    this.meshArgs.destroy()
    this.target?.destroy()
    this.positions.buffer?.destroy()
    this.triangles.buffer?.destroy()
    for (const o of this.outlines) {
      o.layer?.destroy()
      o.positions.buffer?.destroy()
      o.args.destroy()
    }
    for (const layer of this.gpuOutlines) layer.destroy()
    this.context.unconfigure()
  }
}

/** The segments `(2k, 2k + 1)`, `count` of them. */
function identity(count: number): Uint32Array {
  return Uint32Array.from({ length: 2 * count }, (_, k) => k)
}
