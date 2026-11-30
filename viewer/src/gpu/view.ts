// The view of the renderer: which part of the scene the canvas shows. It takes micrometres to
// the canvas (CSS px, y down as in the slide frame: um = level-0 pixel index times the pixel
// size) and to clip space. The GPU gets the vertices relative to the scene's centre (`origin`) in
// f32, and the view's offset from it, so that a scene at slide-frame magnitudes (about 3e4 um)
// keeps its precision when zoomed in to single triangles. Zoomed in far from that centre, the
// offset itself grows to where f32 would misplace the vertices by a visible fraction of a device
// pixel: `recentre` then moves the origin to the view (the renderer uploads the vertices again).
import type { Bounds } from './geometry'

/** The canvas in CSS px, and its device pixels per CSS px. */
export interface Size {
  width: number
  height: number
  dpr: number
}

/**
 * What the view shows, apart from the canvas: the point at its centre and the scale, or the
 * fitted view (which each canvas makes for its own size). Views which share it show the scene
 * alike: the panels of the viewer.
 */
export interface Camera {
  /** The point at the canvas centre, um. */
  centre: [number, number]
  /** CSS px per um. */
  scale: number
  /** The whole scene fitted: centre and scale follow the canvas's size. */
  fitted: boolean
}

export class View {
  /** CSS px between the scene and the canvas border when fitted. */
  static readonly MARGIN = 16
  /** The furthest zoom out, relative to the fitted scale. */
  static readonly MIN_ZOOM = 0.25
  /** The furthest zoom in, CSS px per um (unless the fitted scale is larger). */
  static readonly MAX_SCALE = 500
  /**
   * Device px between the origin and the view's centre beyond which the origin moves: f32 keeps
   * points that far from it to 2^15 x 2^-24 = 2^-9 device px.
   */
  static readonly RECENTRE_PX = 2 ** 15

  /** The scene's centre in um: what the vertices are uploaded relative to. */
  origin: [number, number] = [0, 0]
  /** CSS px per um. */
  scale = 1
  private bounds: Bounds = { min: [0, 0], max: [0, 0] }
  private size: Size = { width: 0, height: 0, dpr: 1 }
  /** The point at the canvas centre, um. */
  private centre: [number, number] = [0, 0]
  /** Whether the view is the fitted one: a resize fits again. */
  private fitted = true

  /** The scene's box; its centre becomes the origin. The view is fitted to it. */
  setBounds(bounds: Bounds): void {
    this.bounds = { min: [...bounds.min], max: [...bounds.max] }
    this.origin = [(bounds.min[0] + bounds.max[0]) / 2, (bounds.min[1] + bounds.max[1]) / 2]
    this.fit()
  }

  /** The canvas size; a fitted view fits again, any other keeps its centre and scale. */
  setSize(size: Size): void {
    this.size = { ...size }
    if (this.fitted) this.fit()
  }

  getSize(): Size {
    return { ...this.size }
  }

  /** Frames the whole scene, centred, `MARGIN` from the border in the limiting direction. */
  fit(): void {
    // the box's centre (the origin may have moved since, `recentre`)
    const { min, max } = this.bounds
    this.centre = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2]
    this.scale = this.fitScale()
    this.fitted = true
  }

  /** The camera of the view, a copy. */
  getCamera(): Camera {
    return { centre: [...this.centre], scale: this.scale, fitted: this.fitted }
  }

  /** Shows what `camera` shows: fitted to this canvas, or its centre and scale. */
  setCamera(camera: Camera): void {
    if (camera.fitted) {
      this.fit()
      return
    }
    this.centre = [camera.centre[0], camera.centre[1]]
    this.scale = camera.scale
    this.fitted = false
  }

  /** Zooms by `factor` (above 1 in) about the canvas point `px` (CSS px), which stays put. */
  zoomAt(px: readonly [number, number], factor: number): void {
    const um = this.toUm(px)
    const fit = this.fitScale()
    const max = Math.max(View.MAX_SCALE, fit)
    this.scale = Math.min(Math.max(this.scale * factor, fit * View.MIN_ZOOM), max)
    this.centre = [
      um[0] - (px[0] - this.size.width / 2) / this.scale,
      um[1] - (px[1] - this.size.height / 2) / this.scale,
    ]
    this.clampCentre()
    this.fitted = false
  }

  /** Centres the view on `um` at `scale` CSS px per um (within the zoom's limits). */
  lookAt(um: readonly [number, number], scale: number): void {
    const fit = this.fitScale()
    this.scale = Math.min(Math.max(scale, fit * View.MIN_ZOOM), Math.max(View.MAX_SCALE, fit))
    this.centre = [um[0], um[1]]
    this.clampCentre()
    this.fitted = false
  }

  /**
   * Moves the origin to the view's centre when the centre is more than `RECENTRE_PX` device px
   * from it; whether it moved (the vertices relative to the origin are then to be uploaded again).
   */
  recentre(): boolean {
    const far =
      Math.hypot(this.centre[0] - this.origin[0], this.centre[1] - this.origin[1]) *
      this.scale *
      this.size.dpr
    if (!(far > View.RECENTRE_PX)) return false
    this.origin = [...this.centre]
    return true
  }

  /** The point at the canvas centre, um. */
  getCentre(): [number, number] {
    return [...this.centre]
  }

  /** The box of the slide frame the canvas shows, um. */
  visible(): Bounds {
    const [x0, y0] = this.toUm([0, 0])
    const [x1, y1] = this.toUm([this.size.width, this.size.height])
    return { min: [x0, y0], max: [x1, y1] }
  }

  /** Moves the scene by `dx`, `dy` CSS px, with the pointer; its box stays under the centre. */
  panBy(dx: number, dy: number): void {
    this.centre = [this.centre[0] - dx / this.scale, this.centre[1] - dy / this.scale]
    this.clampCentre()
    this.fitted = false
  }

  /** The um of the canvas point `px` (CSS px from the top left). */
  toUm(px: readonly [number, number]): [number, number] {
    return [
      this.centre[0] + (px[0] - this.size.width / 2) / this.scale,
      this.centre[1] + (px[1] - this.size.height / 2) / this.scale,
    ]
  }

  /** The canvas point (CSS px from the top left) of `um`. */
  toPx(um: readonly [number, number]): [number, number] {
    return [
      this.size.width / 2 + (um[0] - this.centre[0]) * this.scale,
      this.size.height / 2 + (um[1] - this.centre[1]) * this.scale,
    ]
  }

  /** The clip-space point of `um`, in f64: what the GPU computes from `uniforms()`. */
  toClip(um: readonly [number, number]): [number, number] {
    const [kx, ky] = this.clipScale()
    return [(um[0] - this.centre[0]) * kx, (um[1] - this.centre[1]) * ky]
  }

  /**
   * The transform of the GPU, `[kx, ky, ox, oy]`: clip = (vertex - origin - o) * k, where the
   * vertex relative to the origin is the uploaded f32 and o, the view's offset from the origin,
   * is taken in f64 before it becomes f32.
   */
  uniforms(): Float32Array {
    const [kx, ky] = this.clipScale()
    return Float32Array.from([
      kx,
      ky,
      this.centre[0] - this.origin[0],
      this.centre[1] - this.origin[1],
    ])
  }

  private clipScale(): [number, number] {
    const { width, height } = this.size
    return [width > 0 ? (2 * this.scale) / width : 0, height > 0 ? (-2 * this.scale) / height : 0]
  }

  private fitScale(): number {
    const w = this.bounds.max[0] - this.bounds.min[0]
    const h = this.bounds.max[1] - this.bounds.min[1]
    const room = (n: number) => Math.max(n - 2 * View.MARGIN, 1)
    const sx = w > 0 ? room(this.size.width) / w : Infinity
    const sy = h > 0 ? room(this.size.height) / h : Infinity
    const s = Math.min(sx, sy)
    return Number.isFinite(s) && s > 0 ? s : 1
  }

  private clampCentre(): void {
    const { min, max } = this.bounds
    this.centre = [
      Math.min(Math.max(this.centre[0], min[0]), max[0]),
      Math.min(Math.max(this.centre[1], min[1]), max[1]),
    ]
  }
}
