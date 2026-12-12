// The custom element of the viewer, `<voxstrata-viewer result="<url>" slide="<url>" vars="S,P"
// pins="x1,y1;x2,y2" slice="z:150" time="960" view="3d" cam="..." clip="on" side="below">`
// or, in live mode, `<voxstrata-viewer live="<url>">`, with an open shadow root which holds the
// shell and its styles: a page embeds the viewer without its styles reaching the page or the
// page's reaching it (but for the theme tokens, `theme.css`).
import { defineCustomElement } from 'vue'
import App from './App.vue'
import type { LiveRun } from './live/run'

/** The tag of the viewer. */
export const VIEWER_TAG = 'voxstrata-viewer'

/** `<voxstrata-viewer>`: its attributes, as properties too. */
export interface VoxstrataViewerHTMLElement extends HTMLElement {
  /** The URL of a store (`result.zarr`, result/4 or the voxel engine's result/5), from the page. */
  result?: string
  /** The GPU atlas's budget of a voxel store's panels, MiB (`512`); else 256. */
  budget?: string
  /** The URL of the slide pyramid (OME-Zarr) under a result of a slide scene. */
  slide?: string
  /** The variables shown, a panel each, by name (`S,protein`); else the first. */
  vars?: string
  /** The pinned points, um, rounded to 0.1 um (`x1,y1;x2,y2`; `x1,y1,z1;...` on a 3D result). */
  pins?: string
  /** The slice of a 3D result: the axis and the position, um, to 0.1 um (`z:150`). */
  slice?: string
  /** The time shown, s (`960`): the nearest output time, once written; else the first. */
  time?: string
  /** The view of a 3D result: `3d` (the 3D view), else the 2D slice. */
  view?: string
  /** The mode of the 3D view: `cutaway` or `iso` (another falls back to the cutaway, said). */
  mode?: string
  /**
   * The camera of the 3D view: `tx,ty,tz,yaw,pitch,distance` (the target, um; the angles,
   * degrees; the distance, um); else the default view, fitted to the mesh.
   */
  cam?: string
  /** The clip of the 3D view by the plane of `slice`: `on` (else) or `off`. */
  clip?: string
  /** The side of the plane the clip keeps: `below` (else) or `above`. */
  side?: string
  /**
   * The levels of the iso-surfaces of the iso mode, per panel in their order (`;` between them),
   * three each (`,` between them): a value, `off`, or empty for the default (25, 50 and 75 % of
   * the panel's colour range, following it): `1.5,,off;,,`.
   */
  iso?: string
  /** The vessel trees shown in the 3D view, by name (`A,V`; `none`: none); else all. */
  trees?: string
  /** The opacity of the vessel trees, 0 to 1; else 1. */
  vop?: string
  /** The whole vessel trees (`1`), else cut by the mesh's box. */
  wtrees?: string
  /** The pressure lines of the perfusion (`1`: on), where a result has one, in 2D and 3D. */
  plines?: string
  /** The flow arrows of the perfusion (`1`: on), likewise. */
  arrows?: string
  /** The opacity of the flow arrows, 0 to 1 (else 1). */
  aop?: string
  /** `light` or `dark`: the scheme by name; otherwise the page's. */
  theme?: string
  /** The URL of the live bundle of the lobule demo: live mode (`result` and `slide` unused). */
  live?: string
  /** Live mode: the kernel workers at first (a count), else the machine's cores but one. */
  workers?: string
  /** Live mode: the demo's scene at first, `slab3d` or `slab3d150` (a 3D slab); else 2D. */
  scene?: string
  /** Live mode: the current run, as far as a test or a curious reader may see it. */
  readonly liveRun?: LiveRun
}

/**
 * The class of `<voxstrata-viewer>`. Attributes: `result`, `budget`, `slide`, `vars`, `pins`,
 * `slice`, `time`, `view`, `mode`, `cam`, `clip`, `side`, `iso`, `trees`, `vop`, `wtrees`,
 * `plines`, `arrows`, `aop` and `theme`; `live`, `workers` and `scene` for live mode. It dispatches
 * `open`, with the URL in `detail[0]`, when a store is opened from the viewer's own form, `vars`,
 * with the variables as `vars` takes them in `detail[0]`, when the user changes them, `pins`, with
 * the points as `pins` takes them, when the user pins or removes one, `slice`, with the slice as
 * `slice` takes it, when the user moves the slice of a 3D result, `time`, with the time as `time`
 * takes it, when the user moves the time or pauses, `view`, `mode`, `cam`, `clip`, `side` and
 * `iso`, as those take them, when the user chooses the view, the mode, the clip or its side, moves
 * the camera of the 3D view (`cam` empty: the default view) or sets its iso levels (`iso` also when
 * the mode opening again sets them to the default, and empty when another store forgets them, as
 * `cam`), `trees`, `vop` and `wtrees`, as those take them, when the user chooses the vessel trees
 * shown, their opacity or the whole trees, `plines`, `arrows` and `aop`, as those take them, when
 * the user switches the pressure lines or the flow arrows or sets the arrows' opacity, and in live
 * mode `scene`, with the scene as `scene` takes it, when the user chooses another.
 */
export const VoxstrataViewerElement = build()

declare global {
  interface HTMLElementTagNameMap {
    'voxstrata-viewer': VoxstrataViewerHTMLElement
  }
}

/** A class of the element: one per tag, as a custom element's class belongs to one tag. */
function build(): new () => VoxstrataViewerHTMLElement {
  return typed(defineCustomElement(App))
}

/** Its properties are optional: any element class is one of `<voxstrata-viewer>` for the types. */
function typed(built: CustomElementConstructor): new () => VoxstrataViewerHTMLElement {
  return built
}

/** Defines the element under `tag`, unless that tag is taken; whether this call defined it. */
export function register(tag: string = VIEWER_TAG): boolean {
  if (customElements.get(tag)) return false
  customElements.define(tag, tag === VIEWER_TAG ? VoxstrataViewerElement : build())
  return true
}
