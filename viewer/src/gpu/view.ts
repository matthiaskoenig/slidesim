// The view of the renderer: which part of the scene the canvas shows. It takes micrometres to
// the canvas (CSS px, y down as in the slide frame: um = level-0 pixel index times the pixel
// size) and to clip space. The GPU gets the vertices relative to the scene's centre (`origin`) in
// f32, and the view's offset from it, so that a scene at slide-frame magnitudes (about 3e4 um)
// keeps its precision when zoomed in to single triangles.
import type { Bounds } from './geometry'

/** The canvas in CSS px, and its device pixels per CSS px. */
export interface Size {
  width: number
  height: number
  dpr: number
}

export class View {
  /** CSS px between the scene and the canvas border when fitted. */
  static readonly MARGIN = 16
  /** The furthest zoom out, relative to the fitted scale. */
  static readonly MIN_ZOOM = 0.25
  /** The furthest zoom in, CSS px per um (unless the fitted scale is larger). */
  static readonly MAX_SCALE = 500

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
    this.centre = [...this.origin]
    this.scale = this.fitScale()
    this.fitted = true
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
