// The flow arrows of a 3D renderer (renderer3d.ts): what it is given (the velocity per cell, on or
// off, the opacity), the reference speed and the feet of the state asked for on the shared worker
// of the mesh (arrow-field.ts), and their pass on the device (arrow-pass.ts).
//
// A frame tells the layer its state (`settle`): the layer asks for the reference speed and the feet
// of it, once, and says whether those are had. The renderer draws its frame either way, with the
// feet had of the plane it draws: while a newer plane is sliced, the frames of the plane settled
// before keep its arrows; a frame without the feet of its state serves no request (renderer3d.ts:
// as an interim one), so that a draw resolves with them. The feet are found again only when the
// clip's plane, the layout (the mode and the clip) or the flow change: never for a turn or a
// zoom, which draws another prefix of them (the level of its zoom, arrows.ts `arrowLevel`, in the
// volume `volumeLevel`; a turn keeps the level) on the scale of that level. A request which
// failed is asked again by the next frame which wants it.
import { arrowScale, type ArrowScale } from '../flow/reference-speed'
import type { Box3, SlicePlane } from '../slice/plane'
import type { Mesh } from '../source/types'
import { releaseArrowField, shareArrowField, type ArrowField } from './arrow-field'
import { ArrowPass, type ArrowFrame } from './arrow-pass'
import { arrowLayout, arrowLevel, volumeLevel, type ArrowFeet, type ArrowLayout } from './arrows'
import type { Mode3d } from './renderer3d'
import type { SurfaceFrame } from './surface-pass'

/** The feet of the planes and the volume kept: the plane drawn and the one asked for. */
const KEPT = 3

/** What a frame shows of the arrows: their layout and the key of their feet. */
interface Want {
  key: string
  layout: ArrowLayout
  plane?: SlicePlane | undefined
}

/** What the last frame drew of the arrows (none: the arrows off, or no flow). */
export interface ArrowsShown {
  /** The arrows drawn. */
  count: number
  /** Their layout; none: none in the mode (the cutaway without its clip). */
  layout?: ArrowLayout | undefined
  /** The reference speed of the mesh, um/s, once found (0: no flow). */
  vmax?: number | undefined
  /** The scale of the arrows drawn (none: none drawn). */
  scale?: ArrowScale | undefined
}

/** What a frame draws of the arrows: the layout, the feet of the level of its zoom, their scale. */
export interface ArrowsDraw {
  layout: ArrowLayout
  count: number
  scale: ArrowScale
}

/** The key of the feet of `layout` (on `plane` for the cut). */
const keyOf = (layout: ArrowLayout, plane: SlicePlane | undefined) =>
  layout === 'cut' && plane ? `cut:${String(plane.axis)}:${String(plane.position)}` : 'volume'

export class ArrowLayer {
  private mesh: Mesh | undefined
  private box: Box3 | undefined
  private velocity: Float64Array | undefined
  private on = false
  private opacity = 1
  private field: { mesh: Mesh; velocity: Float64Array; field: ArrowField } | undefined
  /** The reference speed of the velocity, once found. */
  private vmax: number | undefined
  private askedReference = false
  /** The requests of the feet asked for and not had yet, by key. */
  private readonly asked = new Map<string, Promise<ArrowFeet>>()
  /** The feet had, by key, the newest last. */
  private readonly had = new Map<string, ArrowFeet>()
  private pass: ArrowPass | undefined
  /** The key of the feet on the pass. */
  private uploaded: string | undefined
  /** What the last frame drew. */
  private last: ArrowsShown | undefined

  /**
   * `found` is told when the reference speed or feet asked for are had (a frame then draws them),
   * `failed` when they cannot be.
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
    this.vmax = undefined
    this.askedReference = false
    this.asked.clear()
    this.had.clear()
    this.uploaded = undefined
    this.share()
  }

  setOn(on: boolean): void {
    this.on = on
    this.share()
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  /** Whether the arrows are on and of a flow: what they show then is said by `shown()`. */
  wanted(): boolean {
    return this.on && this.velocity !== undefined
  }

  /** What the last frame drew of the arrows; none: the arrows off or no flow. */
  shown(): ArrowsShown | undefined {
    return this.last
  }

  /**
   * A frame of `mode`, the clip `clip` on `plane`: asks for the reference speed and the feet of it
   * when they are not had nor asked for; whether they are had (or none are shown).
   */
  settle(mode: Mode3d, clip: boolean, plane: SlicePlane | undefined): boolean {
    const field = this.field?.field
    const box = this.box
    const want = this.want(mode, clip, plane)
    if (!field || !box || !want) return true
    const velocity = this.velocity
    const current = () => this.velocity === velocity && this.field?.field === field
    if (this.vmax === undefined) {
      if (!this.askedReference) {
        this.askedReference = true
        field.reference().then(
          (vmax) => {
            if (!current()) return
            this.vmax = vmax
            this.found()
          },
          (error: unknown) => {
            if (!current()) return
            this.askedReference = false
            this.failed(error)
          },
        )
      }
      return false
    }
    // no flow: nothing to find
    if (!(this.vmax > 0)) return true
    if (this.had.has(want.key)) return true
    if (this.asked.has(want.key)) return false
    const request = field.feet(box, want.plane)
    this.asked.set(want.key, request)
    // the answer of a request asked for anew since (another flow's): none of this one's
    const mine = () => this.asked.get(want.key) === request
    request.then(
      (feet) => {
        if (!mine()) return
        this.asked.delete(want.key)
        if (!current()) return
        this.had.delete(want.key)
        this.had.set(want.key, feet)
        for (const old of this.had.keys()) {
          if (this.had.size <= KEPT) break
          if (old === this.uploaded) continue
          this.had.delete(old)
        }
        this.found()
      },
      (error: unknown) => {
        if (!mine()) return
        // not kept: the next frame which wants them asks again
        this.asked.delete(want.key)
        if (current()) this.failed(error)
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
   * What a frame of `mode`, the clip `clip`, the plane drawn `at` draws of the arrows, at `scale`
   * CSS px per um at the camera's target: the cut face's when it is `seen`; none at opacity 0 or
   * without feet of the plane. In the volume, `area` (CSS px²) is that of the picture of the
   * mesh's box over the share of the feet kept by the clip (arrows.ts `volumeLevel`). Kept as what
   * the frame drew (`shown`).
   */
  frame(
    mode: Mode3d,
    clip: boolean,
    at: SlicePlane | undefined,
    seen: boolean,
    scale: number,
    area = Infinity,
  ): ArrowsDraw | undefined {
    if (!this.wanted()) {
      this.last = undefined
      return undefined
    }
    const want = this.want(mode, clip, at)
    const feet = want ? this.had.get(want.key) : undefined
    const vmax = this.vmax
    this.last = { count: 0, layout: want?.layout, vmax }
    if (!want || !feet || vmax === undefined || this.opacity === 0) return undefined
    if (want.layout === 'cut' && !seen) return undefined
    const level =
      want.layout === 'volume' ? volumeLevel(feet, scale, area) : arrowLevel(feet.spacing, scale)
    const count = feet.counts[level] ?? 0
    const shownScale = arrowScale(vmax, feet.spacing * 2 ** level)
    if (!shownScale || count === 0) return undefined
    this.last = { count, layout: want.layout, vmax, scale: shownScale }
    return { layout: want.layout, count, scale: shownScale }
  }

  /**
   * Draws the arrows `draw` of the frame (`surface`: its camera and clip, relative to the mesh's
   * centre `centre`) into `pass`.
   */
  encode(
    pass: GPURenderPassEncoder,
    surface: SurfaceFrame,
    centre: readonly number[],
    draw: ArrowsDraw,
    at: SlicePlane | undefined,
  ): void {
    const gpu = this.pass
    const key = keyOf(draw.layout, at)
    const feet = this.had.get(key)
    if (!gpu || !feet) return
    if (this.uploaded !== key) {
      gpu.setFeet(feet.data, centre, draw.scale.vmax)
      this.uploaded = key
    }
    const clip = surface.clip
    const frame: ArrowFrame = {
      viewProj: surface.viewProj,
      toEye: surface.toEye,
      opacity: this.opacity,
      scale: draw.scale,
      lift: draw.layout === 'cut' && clip ? { axis: clip.axis, side: clip.side } : undefined,
      clip:
        draw.layout === 'volume' && clip
          ? { axis: clip.axis, position: clip.position, side: clip.side }
          : undefined,
    }
    gpu.prepare(frame)
    gpu.encode(pass, draw.count)
  }

  destroy(): void {
    this.pass?.destroy()
    this.pass = undefined
    this.release()
  }

  /** What a frame of the state shows of the arrows; none: none. */
  private want(mode: Mode3d, clip: boolean, plane: SlicePlane | undefined): Want | undefined {
    if (!this.wanted()) return undefined
    const layout = arrowLayout(mode, clip)
    if (!layout || (layout === 'cut' && !plane)) return undefined
    return { key: keyOf(layout, plane), layout, plane: layout === 'cut' ? plane : undefined }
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
    this.asked.clear()
    this.askedReference = this.vmax !== undefined
    releaseArrowField(now.mesh, now.velocity)
  }
}
