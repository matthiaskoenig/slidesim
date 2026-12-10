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

/** A variable of the toolbar's choice: a layer of the mesh. */
export interface LayerOption {
  /** `field:S`, `cells:protein`, `imaging:mri`, `flow:pressure`, `property:zonation`. */
  key: string
  /** `imaging`: an image of a voxel store's observation (`mri`, `ct`). */
  kind: 'field' | 'cells' | 'imaging' | 'flow' | 'property'
  id: string
  units: string
  /** Its name as shown, where it is not its id (`element volume` for `mesh.volume`). */
  label?: string
  /** What the variable is, in words (a property's description and id), shown as its hint. */
  hint?: string
}

/** A point of the time course of a pinned point. */
export interface CoursePoint {
  /** The time index. */
  t: number
  /** The time, s. */
  time: number
  value: number
}

/** A row of the probe: a panel's variable and its value under the pointer. */
export interface ProbeRow {
  /** The variable's key (`field:S`). */
  key: string
  label: string
  units: string
  /** The value under the pointer; undefined off the mesh or without a pointer. */
  value: number | undefined
}

/** A lane of the time course: a panel's variable at the pinned points over time. */
export interface CourseSeries {
  /** The variable's key (`field:S`). */
  key: string
  label: string
  units: string
  /** A line per pinned point, by its number. */
  lines: CourseLine[]
}

/** The time course of a variable at a pinned point. */
export interface CourseLine {
  /** The point's number. */
  n: number
  /** The points, by time; empty while they load. */
  points: CoursePoint[]
}

/** What the viewer reports of its canvases (the `data-*` attributes of the element's root). */
export interface ViewerStatus {
  /**
   * The frames on the screen, one per panel in their order, `field:S@3 field:P@3`; empty before
   * the first.
   */
  drawn: string
  /** Their ranges, `lo,hi lo,hi`. */
  drawnRange: string
  /** Their slices of a 3D result, `z:150 z:150`; empty in 2D. */
  drawnSlice: string
  /** Something is loading, or the screen is behind what is asked for. */
  busy: boolean
}

/** The marker of a pinned point over a panel's canvas, CSS px of the canvas. */
export interface Marker {
  n: number
  at: [number, number]
  /** A 3D point off the plane of the slice. */
  off?: boolean
  /** A 3D point hidden behind the surface of the 3D view. */
  behind?: boolean
}
