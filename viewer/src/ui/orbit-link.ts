// The orbit camera the panels of the 3D view share (orbit.ts): a turn, zoom or pan in one panel
// moves all of them, as `CameraLink` does in the 2D view. Each canvas tells the link when its user
// moved the view and takes what the others did; a canvas made later starts from the orbit as it is.
// Until the first move, and after a reset, the view is the default one (`fit`, of the part of
// the mesh the clip keeps) at the panels' aspect, which follows the canvases' size: a fitted view
// fits again, a moved one stays; so it does when the geometry it fits is found (`refit`). A clip
// moved later does not fit the view again; the next reset does.
import type { Orbit } from '../gpu3d/orbit'

export type OrbitListener = (orbit: Orbit, from: object | undefined) => void

const copy = (o: Orbit): Orbit => ({ ...o, target: [o.target[0], o.target[1], o.target[2]] })

export class OrbitLink {
  private orbit: Orbit | undefined
  /** The panels' aspect (width / height), once a canvas told it. */
  private aspect: number | undefined
  private isFitted: boolean
  private readonly listeners = new Set<OrbitListener>()

  /**
   * The default orbit `fit` gives at an aspect (fitted to what is shown at the time), or
   * `initial` (of the page's URL).
   */
  constructor(
    private readonly fit: (aspect: number) => Orbit,
    initial?: Orbit,
  ) {
    this.orbit = initial ? copy(initial) : undefined
    this.isFitted = !initial
  }

  /** The orbit now; undefined in the default view until a canvas told its aspect. */
  get current(): Orbit | undefined {
    return this.orbit
  }

  /** Whether the view is the default one: not moved since the start or the last reset. */
  get fitted(): boolean {
    return this.isFitted
  }

  /** `from` moved the view to `o`: the others follow. */
  set(o: Orbit, from?: object): void {
    this.isFitted = false
    this.tell(copy(o), from)
  }

  /**
   * The view stays as it is, as if moved there: what the default view fitted has changed (the
   * clip), and a link or a resize must not fit another picture.
   */
  unfit(): void {
    if (this.orbit) this.isFitted = false
  }

  /**
   * What the default view fits is known better now (the geometry of the part shown, which comes
   * after the panels): a view which is the default one fits again, a moved one stays.
   */
  refit(): void {
    if (this.isFitted && this.aspect !== undefined) this.tell(this.fit(this.aspect), undefined)
  }

  /** Every panel shows the default view again. */
  reset(): void {
    this.isFitted = true
    if (this.aspect === undefined) {
      this.orbit = undefined
      return
    }
    this.tell(this.fit(this.aspect), undefined)
  }

  /**
   * The canvas `from` is `aspect` wide (width / height): the default view fits it. The canvas
   * takes `current` itself; the others hear it.
   */
  resize(aspect: number, from?: object): void {
    if (!(aspect > 0) || aspect === this.aspect) return
    this.aspect = aspect
    if (this.isFitted) this.tell(this.fit(aspect), from)
  }

  /** Calls `fn` on every move; returns its removal. */
  on(fn: OrbitListener): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  private tell(o: Orbit, from: object | undefined): void {
    this.orbit = o
    for (const fn of this.listeners) fn(copy(o), from)
  }
}
