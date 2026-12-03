// The perfusion over the picture of the 2D renderer (renderer.ts): the pressure lines (the line
// pass, `PRESSURE_LINE_STYLES`) and the flow arrows (arrow-pass.ts) of a 2D result, or of the
// slice of a 3D one by the renderer's plane, each when switched on. Their geometry is made on a
// worker (flow2d-share.ts) once per mesh, or once per plane of a slice; a frame asked for while
// the geometry of its picture is made draws without it and serves no draw (`waiting`), so that a
// draw resolves once the lines and arrows asked for are on the screen. A frame draws the geometry
// of the picture it shows (`setShown`: on a slice, the plane the slicer has drawable, which lags
// the plane asked for while that one is sliced), never that of another; while the slice is
// dragged, the lines of the plane shown stay while its geometry is kept (flow2d-share.ts). The
// points go to the GPU in f32 relative to the view's origin, again when it moves (view.ts
// `recentre`).
import { arrowScale, type ArrowScale } from '../flow/reference-speed'
import type { SlicePlane } from '../slice/plane'
import type { Flow, Mesh } from '../source/types'
import { ArrowPass } from './arrow-pass'
import { arrowLevel, type FlowGeometry } from './flow2d'
import { releaseFlow, shareFlow, type FlowShare } from './flow2d-share'
import { PRESSURE_LINE_STYLES } from './flow2d-style'
import type { LineLayer, LinePass } from './line-pass'
import type { View } from './view'

/** What the legend says of the lines and arrows drawn. */
export interface FlowKey {
  /** The pressure levels, Pa (none: a pressure without a range), and their step. */
  levels: number[]
  step: number
  /** The arrows' length a·ln(1 + |v|/v0) at the zoom of the view; none without a speed. */
  scale: ArrowScale | undefined
  /** The speed at the end of the arrows' colours and length: the reference speed, um/s. */
  vmax: number
  /** The spacing of the arrows shown at the zoom of the view, um. */
  spacing: number
  /**
   * On a slice: an arrow's length is of the speed in the plane (the velocity's projection), its
   * colour of the whole speed.
   */
  slice: boolean
}

/** What the overlay tells its renderer. */
export interface FlowHost {
  /** A frame, for the draws waiting: the geometry asked for is made. */
  schedule(): void
  /** Making the geometry failed. */
  failed(error: Error): void
}

interface OverlayGpu {
  device: GPUDevice
  lines: LinePass
  arrows: ArrowPass
  /** The geometry on the GPU, its points relative to `origin`. */
  built?: FlowGeometry | undefined
  origin: [number, number]
  linePoints?: GPUBuffer | undefined
  lineLayer?: LineLayer | undefined
  feet?: GPUBuffer | undefined
}

export class FlowOverlay {
  private mesh: Mesh | undefined
  private flow: Flow | undefined
  private share: FlowShare | undefined
  private plane: SlicePlane | undefined
  private lines = false
  private arrows = false
  private opacity = 1
  /** The picture whose geometry was asked for, while it is made, and one which failed. */
  private asked: SlicePlane | undefined | null = null
  private failedFor: SlicePlane | undefined | null = null
  private gpu: OverlayGpu | undefined
  /** The plane of the picture shown. */
  private shown: SlicePlane | undefined

  constructor(private readonly host: FlowHost) {}

  /** The mesh drawn (a 3D one by its slice, `setPlane`); its perfusion is set again. */
  setMesh(mesh: Mesh): void {
    this.release()
    this.mesh = mesh
    this.flow = undefined
    this.plane = undefined
  }

  /** The perfusion of the mesh, or none. */
  setFlow(flow: Flow | undefined): void {
    if (flow === this.flow) return
    this.release()
    this.flow = flow
    if (flow && this.mesh) this.share = shareFlow(this.mesh, flow)
  }

  /** The plane of the slice of a 3D mesh: that of the geometry asked for. */
  setPlane(plane: SlicePlane | undefined): void {
    this.plane = plane ? { axis: plane.axis, position: plane.position } : undefined
  }

  /** The plane of the picture the frame shows (none in 2D): that of the geometry drawn. */
  setShown(plane: SlicePlane | undefined): void {
    this.shown = plane ? { axis: plane.axis, position: plane.position } : undefined
  }

  setPressureLines(on: boolean): void {
    this.lines = on
  }

  setFlowArrows(on: boolean): void {
    this.arrows = on
  }

  setArrowOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  /**
   * Whether a frame now lacks the geometry of its picture (it is asked for, and the frame is
   * drawn again once it is made): the draws asked for are not served by it.
   */
  waiting(): boolean {
    const share = this.share
    if (!share || (!this.lines && !this.arrows) || this.current()) return false
    const plane = this.plane
    if (this.failedFor !== null && same(this.failedFor, plane)) return false
    if (this.asked === null || !same(this.asked, plane)) {
      this.asked = plane
      share.geometry(plane, this).then(
        () => {
          if (this.asked !== null && same(this.asked, plane)) this.asked = null
          // made, or passed over for another picture asked for meanwhile (by another renderer
          // of the mesh): a frame, which asks again for its picture if it still lacks it
          if (this.share === share) this.host.schedule()
        },
        (error: unknown) => {
          if (this.share !== share) return
          if (this.asked !== null && same(this.asked, plane)) this.asked = null
          this.failedFor = plane
          this.host.failed(error instanceof Error ? error : new Error(String(error)))
        },
      )
    }
    return true
  }

  /**
   * What the legend says of what is drawn at the zoom of `view` (the picture asked for); none
   * without the perfusion.
   */
  key(view: View): FlowKey | undefined {
    const geometry = this.current()
    return geometry ? keyOf(geometry, view, this.plane !== undefined) : undefined
  }

  /** What lives on `device` (after a loss, again; the old is gone with its device). */
  build(device: GPUDevice, lines: LinePass, format: GPUTextureFormat, samples: number): void {
    this.gpu = { device, lines, arrows: new ArrowPass(device, format, samples), origin: [0, 0] }
  }

  /** Draws the pressure lines, when on and made, into `render`. */
  encodeLines(
    render: GPURenderPassEncoder,
    view: View,
    viewport: readonly [number, number],
    dpr: number,
  ): void {
    if (!this.lines) return
    const layer = this.upload(view)?.lineLayer
    if (!layer) return
    const transform = view.uniforms()
    for (let index = 0; index < layer.styles; index++) {
      layer.encode(render, index, transform, viewport, dpr)
    }
  }

  /** Draws the flow arrows of the level of the view's zoom, when on and made, into `render`. */
  encodeArrows(
    render: GPURenderPassEncoder,
    view: View,
    viewport: readonly [number, number],
    dpr: number,
  ): void {
    if (!this.arrows) return
    const gpu = this.upload(view)
    const geometry = gpu?.built
    // the scale of the picture shown (on a slice dragged, maybe not yet the one asked for)
    const key = geometry ? keyOf(geometry, view, this.shown !== undefined) : undefined
    if (!gpu?.feet || !geometry || !key?.scale) return
    const level = arrowLevel(geometry.arrows.spacing, view.scale)
    const count = geometry.arrows.counts[level] ?? 0
    const { feet, arrows } = gpu
    arrows.encode(
      render,
      feet,
      count,
      view.uniforms(),
      viewport,
      dpr,
      key.scale,
      key.vmax,
      this.opacity,
    )
  }

  destroy(): void {
    this.release()
    this.dropGpu()
    this.gpu?.arrows.destroy()
    this.gpu = undefined
  }

  /** The geometry of the picture now, once made. */
  private current(): FlowGeometry | undefined {
    return this.share?.made(this.plane)
  }

  /** The GPU's geometry of the picture shown, its points relative to the view's origin. */
  private upload(view: View): OverlayGpu | undefined {
    const gpu = this.gpu
    const geometry = this.share?.made(this.shown)
    if (!gpu || !geometry) return undefined
    const [ox, oy] = view.origin
    const moved = gpu.origin[0] !== ox || gpu.origin[1] !== oy
    if (gpu.built === geometry && !moved) return gpu
    const { device } = gpu
    const lines = relative(geometry.lines, 2, ox, oy)
    const feet = feetOf(geometry.arrows, ox, oy)
    if (gpu.built === geometry) {
      // the same points, moved: written again in place
      if (gpu.linePoints) device.queue.writeBuffer(gpu.linePoints, 0, lines)
      if (gpu.feet) device.queue.writeBuffer(gpu.feet, 0, feet)
    } else {
      this.dropGpu()
      const segments = lines.length / 4
      if (segments > 0) {
        gpu.linePoints = buffer(device, 'pressure line points', lines)
        const pairs = Uint32Array.from({ length: 2 * segments }, (_, k) => k)
        gpu.lineLayer = gpu.lines.layer(gpu.linePoints, pairs, PRESSURE_LINE_STYLES)
      }
      if (feet.length > 0) gpu.feet = buffer(device, 'arrow feet', feet)
      gpu.built = geometry
    }
    gpu.origin = [ox, oy]
    return gpu
  }

  /** Frees the GPU's geometry (the passes stay). */
  private dropGpu(): void {
    const gpu = this.gpu
    if (!gpu) return
    gpu.lineLayer?.destroy()
    gpu.linePoints?.destroy()
    gpu.feet?.destroy()
    gpu.lineLayer = undefined
    gpu.linePoints = undefined
    gpu.feet = undefined
    gpu.built = undefined
  }

  /** Lets go of the shared geometry. */
  private release(): void {
    if (this.flow && this.share) releaseFlow(this.flow)
    this.share = undefined
    this.asked = null
    this.failedFor = null
    this.dropGpu()
  }
}

/** What the legend says of `geometry` drawn at the zoom of `view`, on a slice or not. */
function keyOf(geometry: FlowGeometry, view: View, slice: boolean): FlowKey {
  const spacing = geometry.arrows.spacing * 2 ** arrowLevel(geometry.arrows.spacing, view.scale)
  return {
    levels: geometry.levels,
    step: geometry.step,
    scale: arrowScale(geometry.vmax, spacing),
    vmax: geometry.vmax,
    spacing,
    slice,
  }
}

/** Whether two pictures are the same: both of no plane, or of the same plane. */
function same(a: SlicePlane | undefined, b: SlicePlane | undefined): boolean {
  return a === b || (!!a && !!b && a.axis === b.axis && a.position === b.position)
}

/**
 * `data` (`[n, stride]`, its first two of each row a point in um) in f32, the points relative to
 * (`ox`, `oy`).
 */
function relative(
  data: Float64Array,
  stride: number,
  ox: number,
  oy: number,
): Float32Array<ArrayBuffer> {
  const out = new Float32Array(data.length)
  for (let k = 0; k < data.length; k++) {
    const c = k % stride
    out[k] = (data[k] ?? 0) - (c === 0 ? ox : c === 1 ? oy : 0)
  }
  return out
}

/**
 * The feet of `arrows` as the GPU takes them: `[n, 8]` f32, x, y relative to (`ox`, `oy`), vx, vy,
 * the speed, the reach (one beyond any length for an unbounded one), two unused.
 */
function feetOf(arrows: FlowGeometry['arrows'], ox: number, oy: number): Float32Array<ArrayBuffer> {
  const n = arrows.feet.length / 4
  const out = new Float32Array(8 * n)
  for (let f = 0; f < n; f++) {
    out[8 * f] = (arrows.feet[4 * f] ?? 0) - ox
    out[8 * f + 1] = (arrows.feet[4 * f + 1] ?? 0) - oy
    out[8 * f + 2] = arrows.feet[4 * f + 2] ?? 0
    out[8 * f + 3] = arrows.feet[4 * f + 3] ?? 0
    out[8 * f + 4] = arrows.extra[2 * f] ?? 0
    out[8 * f + 5] = Math.min(arrows.extra[2 * f + 1] ?? 0, 1e30)
  }
  return out
}

function buffer(device: GPUDevice, label: string, data: Float32Array<ArrayBuffer>): GPUBuffer {
  const out = device.createBuffer({
    label,
    size: Math.max(data.byteLength, 16),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  device.queue.writeBuffer(out, 0, data)
  return out
}
