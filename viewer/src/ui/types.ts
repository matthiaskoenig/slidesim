// The types the components of the shell share: in a module of their own, where every tool reads
// them (a type exported from a .vue file is one only vue-tsc resolves).
import type { Ref } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import type { ValueKind } from '../gpu/renderer'
import type { Mode3d } from '../gpu3d/renderer3d'
import type { SlicePlane } from '../slice/plane'
import type { CameraLink } from './camera'
import type { OrbitLink } from './orbit-link'
import type { RangeMode } from './range'
import type { Side, View } from './view3d'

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
  /**
   * The value under the pointer; undefined off the mesh or without a pointer (and while a voxel
   * store's value is read); NaN where a voxel store holds none.
   */
  value: number | undefined
  /** The level of a voxel store the value is of (the finest written at the time). */
  level?: number
  /** A voxel store's value here is being read. */
  reading?: boolean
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
  /** Their colour scales, `log linear`. */
  drawnScale: string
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

/**
 * A view panel of the shell: one variable of one store, its colours and range, what its canvas
 * shows, the probe's value and the time courses of the pinned points. A mesh panel (panel.ts) and
 * a voxel panel (voxel-panel.ts) are each one; the shell lays them out, the legends and the probe
 * read them alike.
 */
export interface PanelModel {
  /** The variable's key (`field:S`, `cells:ged`). */
  key: string
  /** The store of the variable: its index among the shell's sources (0: the one store). */
  store: number
  colormap: ColormapName
  rangeMode: RangeMode
  /** The range entered: what `fixed` draws. */
  fixed: [number, number]
  /**
   * The colours in the logarithm of the values (the legend's log switch): as the session or the
   * user chose, else the source's default (linear for a mesh; a voxel image's by the sample of
   * its values). Its range starts above 0 then (`logRange`); one with no value above 0 is drawn
   * linear.
   */
  log: boolean
  /** The range drawn now. */
  range: [number, number]
  /** What the range is, in words (`Range of all 3 times`). */
  rangeNote: string
  /**
   * The value under the probe at the time shown; undefined off the result or without a pointer
   * (and while a voxel store's value is read); NaN on a voxel store's grid where it holds none.
   */
  probeValue: number | undefined
  /** The level of a voxel store the probe's value is of; undefined without a value. */
  probeLevel?: number | undefined
  /** A voxel store's value under the probe is being read. */
  probeReading?: boolean
  /** The time courses of the pinned points, by their key (`pinKey`). */
  courses: Record<string, CoursePoint[]>
  /** The times of the courses loaded and to load, while they load. */
  courseProgress: [number, number] | undefined
  /** The range over all times is still being read. */
  scanning: boolean
  /**
   * What the canvas shows once it is on the screen (ViewerStatus): its key, range, slice and
   * colour scale.
   */
  drawn: string
  drawnRange: string
  drawnSlice: string
  drawnScale: string
  /** The canvas shows the time shown, in the range and on the slice asked for. */
  current: boolean
  /**
   * Whether playback can step to time index `t` now: a voxel panel once the bricks of `t` it wants
   * at the level playing have arrived (`VoxelEngine.ready`); a mesh panel once its frame of the
   * time shown is drawn (its frame of `t` loads when stepped to, ahead of it the look-ahead's).
   */
  ready(t: number): boolean
  /** Loads the frames of `times` ahead of playback. */
  prefetch(times: number[]): void
  /** Playback stopped: its look-ahead is given up. */
  stopAhead(): void
  /** The panel went: its watchers stop, its loads are cancelled. */
  dispose(): void
}

/**
 * How the panels of a kind of store play (shell-playback.ts steps the time on its clock): what
 * they load ahead and at which level, and what they have to say of it. A mesh's panels load the
 * next frames; the voxel engine plans its levels and the times ahead (`VoxelEngine.playback`).
 */
export interface PlaybackDriver {
  /** Playback started (the time shown stays as drawn until the first step) or stopped. */
  start(on: boolean): void
  /** The times after the one shown, nearest first, to load ahead at `speed` (times a second). */
  plan(next: number[], speed: number): void
  /** The time shown is about to be `t` (a step, or a time the user chose while playing). */
  show(t: number): void
  /** What the plan has to say (the atlas holds the next times only in part); else empty. */
  note(): string
}

/**
 * What every panel of the shell shares, whatever draws it: the time, the slice, the view and its
 * mode, clip and side, the 2D camera and the 3D orbit, and whether it plays.
 */
export interface ShellState {
  /** The time index shown. */
  t: Ref<number>
  /** The slice of a 3D result; none in 2D. */
  plane: Ref<SlicePlane | undefined>
  view: Ref<View>
  mode: Ref<Mode3d>
  clip: Ref<boolean>
  side: Ref<Side>
  camera: CameraLink
  /** The orbit of the 3D view; none for a 2D result. */
  orbit: OrbitLink | undefined
  playing: Ref<boolean>
}
