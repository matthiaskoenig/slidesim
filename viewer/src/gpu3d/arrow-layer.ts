// The flow arrows of a 3D renderer (renderer3d.ts): what it is given (the velocity per cell, on or
// off, the opacity), the arrows of the state asked for on the shared worker of the mesh
// (arrow-field.ts), and their pass on the device (arrow-pass.ts).
//
// A frame tells the layer its state (`settle`): the layer asks for the arrows of it, once, and
// says whether those are had. The renderer draws its frame either way, with the arrows had of
// the plane it draws (none while another plane's are found); a frame without the arrows of its
// state serves no request (renderer3d.ts: as an interim one), so that a draw resolves with them.
// The arrows are found again only when the clip's plane, the layout (renderer3d.ts: the mode and
// the clip) or the mesh change: never per frame, never for a turn of the view.
import type { SlicePlane, Box3 } from '../slice/plane'
import type { Mesh } from '../source/types'
import { releaseArrowField, shareArrowField, type ArrowField } from './arrow-field'
import { ArrowPass, type ArrowFrame } from './arrow-pass'
import {
  arrowLayout,
  arrowScale,
  arrowSpacing,
  maxSpeed,
  type ArrowLayout,
  type Arrows,
  type ArrowScale,
} from './arrows'
import type { SurfaceFrame } from './surface-pass'
import type { Mode3d } from './renderer3d'

/** What a frame shows of the arrows: their layout, scale and plane (the cut's). */
interface Want {
  key: string
  layout: ArrowLayout
  scale: ArrowScale
  plane?: SlicePlane | undefined
}

/** The key of the arrows of `layout` (on `plane` for the cut). */
const keyOf = (layout: ArrowLayout, plane: SlicePlane | undefined) =>
  layout === 'cut' && plane ? `cut:${String(plane.axis)}:${String(plane.position)}` : 'volume'

export class ArrowLayer {
  private mesh: Mesh | undefined
  private box: Box3 | undefined
  private velocity: Float64Array | undefined
  /** The fastest speed of the velocity, found once it is needed. */
  private fastest: number | undefined
  private on = false
  private opacity = 1
  private field: { mesh: Mesh; velocity: Float64Array; field: ArrowField } | undefined
  /** The arrows asked for last, by key. */
  private asked: string | undefined
  /** The arrows had last: their key, layout and scale. */
  private had: { want: Want; arrows: Arrows } | undefined
  private pass: ArrowPass | undefined
  /** The key of the arrows on the pass. */
  private uploaded: string | undefined
  /** The arrows of the last frame drawn (none: none drawn). */
  private drawn = 0

  /**
   * `found` is told when arrows asked for are had (a frame then draws them), `failed` when they
   * cannot be.
   */
  constructor(
    private readonly found: () => void,
    private readonly failed: (error: unknown) => void,
  ) {}

  /** The mesh: its velocity goes (`setVelocity` again). */
  setMesh(mesh: Mesh, box: Box3): void {
    this.mesh = mesh
    this.box = box
    this.setVelocity(undefined)
  }

  /** The velocity per cell, `[N, 3]` um/s; none: no arrows. */
  setVelocity(velocity: Float64Array | undefined): void {
    if (velocity === this.velocity) return
    const mesh = this.mesh
    if (velocity && mesh && velocity.length !== (3 * mesh.cells.length) / 4) {
      throw new Error(
        `the velocity is three numbers per tetrahedron: ${String((3 * mesh.cells.length) / 4)}, ` +
          `not ${String(velocity.length)}`,
      )
    }
    this.velocity = velocity
    this.fastest = undefined
    this.asked = undefined
    this.had = undefined
    this.uploaded = undefined
    this.pass?.setArrows(new Float64Array(), 0, [0, 0, 0])
    this.share()
  }

  setOn(on: boolean): void {
    this.on = on
    this.share()
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  /** The arrows of the last frame drawn. */
  arrows(): number {
    return this.drawn
  }

  /**
   * A frame of `mode`, the clip `clip` on `plane`: asks for its arrows when they are not had nor
   * asked for; whether they are had (or none are shown).
   */
  settle(mode: Mode3d, clip: boolean, plane: SlicePlane | undefined): boolean {
    const want = this.want(mode, clip, plane)
    if (!want) return true
    if (this.had?.want.key === want.key) return true
    const field = this.field?.field
    const box = this.box
    if (!field || !box) return true
    if (this.asked === want.key) return false
    this.asked = want.key
    const velocity = this.velocity
    field.arrows(box, want.scale, want.plane).then(
      (arrows) => {
        // of a velocity since replaced: not had
        if (this.velocity !== velocity || this.field?.field !== field) return
        this.had = { want, arrows }
        this.uploaded = undefined
        if (this.asked === want.key) this.asked = undefined
        this.found()
      },
      (error: unknown) => {
        if (this.velocity !== velocity || this.field?.field !== field) return
        // the frames go on without them, and do not ask again for the same
        this.had = { want, arrows: { count: 0, data: new Float64Array() } }
        this.uploaded = undefined
        if (this.asked === want.key) this.asked = undefined
        this.failed(error)
      },
    )
    return false
  }

  /** The pass on `device` (again after a loss). */
  build(device: GPUDevice, format: GPUTextureFormat, samples: number): void {
    this.pass?.destroy()
    this.pass = new ArrowPass(device, format, samples)
    this.uploaded = undefined
  }

  /** The device is gone with the pass. */
  lost(): void {
    this.pass = undefined
    this.uploaded = undefined
  }

  /**
   * Whether a frame of `mode`, the clip `clip` and the plane drawn `at` draws arrows now, and in
   * which layout (`volume` of the volume mode: in a pass of their own, over its cloud).
   */
  shown(mode: Mode3d, clip: boolean, at: SlicePlane | undefined): ArrowLayout | undefined {
    const want = this.want(mode, clip, at)
    const had = this.had
    if (!want || had?.want.key !== want.key || this.opacity === 0) return undefined
    return had.arrows.count > 0 ? want.layout : undefined
  }

  /**
   * Draws the arrows of the frame (`surface`: its camera and clip, relative to the mesh's centre
   * `centre`) into `pass`, as `shown` says; counts them as the frame's.
   */
  encode(
    pass: GPURenderPassEncoder,
    surface: SurfaceFrame,
    centre: readonly number[],
    layout: ArrowLayout,
  ): void {
    const had = this.had
    const gpu = this.pass
    if (!had || !gpu) return
    if (this.uploaded !== had.want.key) {
      gpu.setArrows(had.arrows.data, had.arrows.count, centre)
      this.uploaded = had.want.key
    }
    const clip = surface.clip
    const frame: ArrowFrame = {
      viewProj: surface.viewProj,
      toEye: surface.toEye,
      opacity: this.opacity,
      spacing: had.want.scale.spacing,
      lift: layout === 'cut' && clip ? { axis: clip.axis, side: clip.side } : undefined,
      clip:
        layout === 'volume' && clip
          ? { axis: clip.axis, position: clip.position, side: clip.side }
          : undefined,
    }
    gpu.prepare(frame)
    gpu.encode(pass)
    this.drawn = had.arrows.count
  }

  /** A frame drew no arrows. */
  none(): void {
    this.drawn = 0
  }

  destroy(): void {
    this.pass?.destroy()
    this.pass = undefined
    this.release()
  }

  /** What a frame of the state shows of the arrows; none: none. */
  private want(mode: Mode3d, clip: boolean, plane: SlicePlane | undefined): Want | undefined {
    const { box, velocity } = this
    if (!this.on || !box || !velocity) return undefined
    const layout = arrowLayout(mode, clip)
    if (layout === 'cut' && !plane) return undefined
    this.fastest ??= maxSpeed(velocity, 3)
    const scale = arrowScale(this.fastest, arrowSpacing(box, layout, plane?.axis ?? 2))
    if (!scale) return undefined
    return { key: keyOf(layout, plane), layout, scale, plane: layout === 'cut' ? plane : undefined }
  }

  /** A share of the mesh's field of the velocity while the arrows are on; else none. */
  private share(): void {
    const { mesh, velocity } = this
    const wanted = this.on && mesh && velocity ? { mesh, velocity } : undefined
    const now = this.field
    if (wanted && now?.mesh === wanted.mesh && now.velocity === wanted.velocity) return
    this.release()
    if (wanted) this.field = { ...wanted, field: shareArrowField(wanted.mesh, wanted.velocity) }
  }

  private release(): void {
    const now = this.field
    if (!now) return
    this.field = undefined
    this.asked = undefined
    releaseArrowField(now.mesh, now.velocity)
  }
}
