// The custom element of the viewer, `<slidesim-viewer result="<url>" slide="<url>" vars="S,P"
// pins="x1,y1;x2,y2" slice="z:150" time="900">`
// or, in live mode, `<slidesim-viewer live="<url>">`, with an open shadow root which holds the
// shell and its styles: a page embeds the viewer without its styles reaching the page or the
// page's reaching it (but for the theme tokens, `theme.css`).
import { defineCustomElement } from 'vue'
import App from './App.vue'
import type { LiveRun } from './live/run'

/** The tag of the viewer. */
export const VIEWER_TAG = 'slidesim-viewer'

/** `<slidesim-viewer>`: its attributes, as properties too. */
export interface SlidesimViewerHTMLElement extends HTMLElement {
  /** The URL of a result/2 store (`result.zarr`), relative to the page. */
  result?: string
  /** The URL of the slide pyramid (OME-Zarr) under a result of a slide scene. */
  slide?: string
  /** The variables shown, a panel each, by name (`S,protein`); else the first. */
  vars?: string
  /** The pinned points, um, rounded to 0.1 um (`x1,y1;x2,y2`; `x1,y1,z1;...` on a 3D result). */
  pins?: string
  /** The slice of a 3D result: the axis and the position, um, to 0.1 um (`z:150`). */
  slice?: string
  /** The time shown, s (`900`): the nearest output time, once written; else the first. */
  time?: string
  /** `light` or `dark`: the scheme by name; otherwise the page's. */
  theme?: string
  /** The URL of the live bundle of the lobule demo: live mode (`result` and `slide` unused). */
  live?: string
  /** Live mode: the kernel workers at first (a count), else the machine's cores but one. */
  workers?: string
  /** Live mode: the scene of the demo at first, `slab3d` (the 3D slab); else the 2D lobule. */
  scene?: string
  /** Live mode: the current run, as far as a test or a curious reader may see it. */
  readonly liveRun?: LiveRun
}

/**
 * The class of `<slidesim-viewer>`. Attributes: `result`, `slide`, `vars`, `pins`, `slice`,
 * `time` and `theme`; `live`, `workers` and `scene` for live mode. It dispatches `open`, with the
 * URL in `detail[0]`, when a store is opened from the viewer's own form, `vars`, with the
 * variables as `vars` takes them in `detail[0]`, when the user changes them, `pins`, with the
 * points as `pins` takes them, when the user pins or removes one, `slice`, with the slice as
 * `slice` takes it, when the user moves the slice of a 3D result, `time`, with the time as `time`
 * takes it, when the user moves the time or pauses, and in live mode `scene`, with the scene as
 * `scene` takes it, when the user chooses another.
 */
export const SlidesimViewerElement = build()

declare global {
  interface HTMLElementTagNameMap {
    'slidesim-viewer': SlidesimViewerHTMLElement
  }
}

/** A class of the element: one per tag, as a custom element's class belongs to one tag. */
function build(): new () => SlidesimViewerHTMLElement {
  return typed(defineCustomElement(App))
}

/** Its properties are optional: any element class is one of `<slidesim-viewer>` for the types. */
function typed(built: CustomElementConstructor): new () => SlidesimViewerHTMLElement {
  return built
}

/** Defines the element under `tag`, unless that tag is taken; whether this call defined it. */
export function register(tag: string = VIEWER_TAG): boolean {
  if (customElements.get(tag)) return false
  customElements.define(tag, tag === VIEWER_TAG ? SlidesimViewerElement : build())
  return true
}
