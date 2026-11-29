// The types the components of the shell share: in a module of their own, where every tool reads
// them (a type exported from a .vue file is one only vue-tsc resolves).
import type { ValueKind } from '../gpu/renderer'

/** The values for the canvas, with what they are. */
export interface MeshValues {
  /** What the values are (`field:S@3`): reported back when they are on the screen. */
  key: string
  kind: ValueKind
  data: Float64Array
}

/** A layer of the toolbar's choice. */
export interface LayerOption {
  /** `field:S`, `cells:protein`. */
  key: string
  kind: 'field' | 'cells'
  id: string
  units: string
}

/** A point of the time course of the pinned point. */
export interface CoursePoint {
  /** The time index. */
  t: number
  /** The time, s. */
  time: number
  value: number
}

/** What the viewer reports of its canvas (the `data-*` attributes of the element's root). */
export interface ViewerStatus {
  /** The frame on the screen, `field:S@3`; empty before the first. */
  drawn: string
  /** Its range, `lo,hi`. */
  drawnRange: string
  /** Something is loading, or the screen is behind what is asked for. */
  busy: boolean
}
