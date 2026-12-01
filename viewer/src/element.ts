// The custom element of the viewer, `<slidesim-viewer result="<url>" slide="<url>" vars="S,P"
// pins="x1,y1;x2,y2">`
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
  /** The pinned points, um, rounded to 0.1 um (`x1,y1;x2,y2`). */
  pins?: string
  /** `light` or `dark`: the scheme by name; otherwise the page's. */
  theme?: string
  /** The URL of the live bundle of the lobule demo: live mode (`result` and `slide` unused). */
  live?: string
  /** Live mode: the kernel workers at first (a count), else the machine's cores but one. */
  workers?: string
  /** Live mode: the current run, as far as a test or a curious reader may see it. */
  readonly liveRun?: LiveRun
}

/**
 * The class of `<slidesim-viewer>`. Attributes: `result`, `slide`, `vars`, `pins` and `theme`;
 * `live` and `workers` for live mode. It dispatches `open`, with the URL in `detail[0]`, when a
 * store is opened from the viewer's own form, `vars`, with the variables as `vars` takes them in
 * `detail[0]`, when the user changes them, and `pins`, with the points as `pins` takes them, when
 * the user pins or removes one.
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
