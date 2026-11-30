// The camera the panels share: a pan or zoom in one panel moves all of them. Each panel's canvas
// tells the link when its user moved the view, and takes what the others did; a panel made later
// starts from the camera as it is.
import type { Camera } from '../gpu/view'

export type CameraListener = (camera: Camera, from: object | undefined) => void

export class CameraLink {
  private camera: Camera | undefined
  private readonly listeners = new Set<CameraListener>()

  /** The camera as the last move left it; undefined before any (each canvas fitted). */
  get current(): Camera | undefined {
    return this.camera
  }

  /** `from` moved the view to `camera`: the others follow. */
  set(camera: Camera, from?: object): void {
    this.camera = {
      centre: [camera.centre[0], camera.centre[1]],
      scale: camera.scale,
      fitted: camera.fitted,
    }
    for (const fn of this.listeners) fn(this.camera, from)
  }

  /** Every panel fits the whole scene again. */
  fit(): void {
    this.set({ centre: [0, 0], scale: 1, fitted: true })
  }

  /** Calls `fn` on every move; returns its removal. */
  on(fn: CameraListener): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }
}
