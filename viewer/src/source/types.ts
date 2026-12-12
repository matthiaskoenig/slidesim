// The sources of the viewer: what it draws, read from a result/4 store (zarr.ts), collected from
// a live run under the names of result/4 (live.ts), or read from a result/5 store of the voxel
// engine (voxel.ts); docs/contracts.md.
import type { AsyncReadable } from 'zarrita'
import type { Provenance, VoxelMeta } from '../../voxel/store/meta'
import type { VoxelStore } from '../../voxel/store/open'
import type { Box3 } from '../slice/plane'
import type { LayerOption } from '../ui/types'

/** A stored field: `fields/<id>`. */
export interface ResultField {
  id: string
  /** Units of the values, `mM`. */
  units: string
}

/**
 * A stored tag: `dim == dimension` a tag of the cells (`mesh/tags/<name>`, cell indices),
 * `dim == dimension - 1` a tag of the facets (`mesh/facets/<name>`, the vertices of each facet).
 */
export interface ResultTag {
  name: string
  dim: 1 | 2 | 3
}

/** The raster pyramid under `raster/` (not read by the viewer). */
export interface RasterMeta {
  um_per_px: number
  origin_um: [number, number]
  levels: number
  shapes: [number, number][]
}

/** The slide whose um frame the scene uses: um = level-0 pixel index times `um_per_px`. */
export interface SlideMeta {
  name: string
  um_per_px: number
}

/** The root attributes of `result.zarr`: the JSON of the Rust `ResultMeta`. */
export interface ResultMeta {
  version: 'result/4'
  study: string
  scene: string
  /** The dimension of the mesh: 2 (triangles) or 3 (tetrahedra). */
  dimension: 2 | 3
  refinements: number
  /** Output times in s, strictly increasing (the `time` array). */
  times: number[]
  /** Time indices written so far: an index `t < written` is complete. */
  written: number
  /** The run finished; implies `written == times.length`. */
  complete: boolean
  fields: ResultField[]
  cell_values: string[]
  tags: ResultTag[]
  raster?: RasterMeta | null
  slide?: SlideMeta
  /** The store has the steady perfusion `flow/` (absent: false). */
  flow?: boolean
  /** The store has the vessel trees `vessels/` (absent: false). */
  vessels?: boolean
  /** The store has the fixed properties `properties/` (absent: false). */
  properties?: boolean
  /** The store has the totals over time `totals/` (absent: false). */
  totals?: boolean
  /** The store has the run information `run` (absent: false). */
  run?: boolean
}

/** A tag of the cells: `mesh/tags/<name>`. */
export interface CellTag {
  name: string
  /** `[k]` the indices of its cells, ascending. */
  cells: Uint32Array
}

/** A tag of the facets (edges in 2D, triangles in 3D): `mesh/facets/<name>`. */
export interface FacetTag {
  name: string
  /** `[k, dimension]` row-major: the vertex indices of each facet, ascending. */
  vertices: Uint32Array
}

/** The canonical finest mesh of a result. */
export interface Mesh {
  dimension: 2 | 3
  /** `[V, dimension]` row-major, um. */
  vertices: Float64Array
  /** `[N, dimension + 1]` row-major vertex indices: triangles counterclockwise, tetrahedra. */
  cells: Uint32Array
  /** `[N]` coarse element id of each cell. */
  element: BigUint64Array | Uint32Array
  /** The tags of the cells, in the order of `meta.tags`. */
  tags: CellTag[]
  /** The tags of the facets, in the order of `meta.tags`. */
  facets: FacetTag[]
}

/**
 * The steady perfusion of a run (`flow/`): written once, the same at every output time. The
 * velocity is the cell mean of the conservative Darcy velocity.
 */
export interface Flow {
  /** `[V]` the pressure at each vertex of the mesh, Pa. */
  pressure: Float64Array
  /** `[N, dimension]` row-major, the velocity in each cell of the mesh, um/s. */
  velocity: Float64Array
}

/**
 * The vessel trees of a vessels scene (`vessels/`): their segments, whole (also where they reach
 * beyond the mesh), and the trees' names.
 */
export interface Vessels {
  /** `[n, 3]` row-major, the start point of each segment, um. */
  start: Float64Array
  /** `[n, 3]` row-major, the end point of each segment, um. */
  end: Float64Array
  /** `[n]` the radius of each segment, um. */
  radius: Float64Array
  /** `[n]` the tree of each segment: its index in `trees`. */
  tree: Uint32Array
  /** The names of the trees (`A`, `P`, `V`, `B`). */
  trees: string[]
}

/** A fixed property of the run per cell or per vertex of the mesh (`properties/<name>`). */
export interface Property {
  name: string
  units: string
  description: string
  /** `cell`: `[N]`, one value per cell; `point`: `[V]`, one per vertex. */
  location: 'cell' | 'point'
  values: Float64Array
}

/** A total of the run over the output times (`totals/<name>`). */
export interface Total {
  name: string
  units: string
  description: string
  /** `[T]` one value per output time, NaN for those not reached. */
  values: Float64Array
}

/**
 * The information of the run, the attributes of the group `run`
 * (`schemas/result-4-run.schema.json`): no directory of the machine, no user and no host.
 */
export interface RunInfo {
  /** The file name of the study file. */
  study_file: string
  /** The study as run (`study/1`), every path cut to its file name. */
  study: Record<string, unknown>
  /** The scene of the study (`scene/1`), every path cut to its file name. */
  scene: Record<string, unknown>
  /** The build of voxstrata: its version and git commit (12 hex digits, or `unknown`). */
  voxstrata: { version: string; commit: string }
  /** The version of sbmlsim-core, whose engine or kernel runs the cell models. */
  sbmlsim_core: string
  /** The PETSc options of the command line, a part with a `/` cut to its file name. */
  petsc_options: string[]
  /** The solver settings in effect: the relative tolerance of the linear solves. */
  solver: { linear_rtol: number }
  /** The MPI processes (1 in the browser). */
  processes: number
  /** The threads of process 0 and where their number came from. */
  threads: { count: number; source: 'cli' | 'env' | 'default' }
  /** How the mesh is split over the processes. */
  partition: {
    partitioner: string
    imbalance: { owned_vertices: number | null; halo: number | null }
  }
  /** The wall time of process 0 in each phase so far, s; final once `finished` is there. */
  phases: Record<string, number>
  /** When the run started, UTC, `YYYY-MM-DDTHH:MM:SSZ`. */
  started: string
  /** When it finished, UTC; absent for a run which has not (or ended early). */
  finished?: string | null
}

/** The units of the pressure. */
export const PRESSURE_UNITS = 'Pa'

/** The units of the velocity. */
export const VELOCITY_UNITS = 'um/s'

/** A layer of values: a field (`fields/<id>`) or a cell value (`cells/<id>`). */
export interface LayerId {
  kind: 'field' | 'cells'
  id: string
}

/** Where a store is: its URL, a local folder, or a store the page holds (a run in the browser). */
export type StoreLocation = string | FileSystemDirectoryHandle | AsyncReadable

/** What a source can show, by which the interface shows or hides its controls. */
export interface SourceCaps {
  /** The lines of the mesh's edges, or of the voxel grid at the level drawn. */
  edges: boolean
  /** Tags to outline and filter by: the mesh's tags, or the voxel store's tag image. */
  tags: boolean
  /** The steady perfusion: its pressure lines and flow arrows. */
  flow: boolean
  /** The vessel trees. */
  vessels: boolean
  /** A slide under the result. */
  slide: boolean
  /** Levels of detail (a voxel store's pyramid). */
  levels: boolean
}

/** The totals of a run over their own times (a voxel store's include the curve times). */
export interface Totals {
  /** The times of the values, s. */
  time: Float64Array
  /** Each of `[time.length]` values, NaN for the times not reached. */
  series: Total[]
}

/** The record of a run: the run information of result/4, or the provenance of result/5. */
export type RunRecord =
  | {
      kind: 'fem'
      info: RunInfo
      /** The scene's file: the root attribute `scene`. */
      scene: string
    }
  | {
      kind: 'voxel'
      provenance: Partial<Provenance>
      /**
       * Where the stored input at `path` (`inputs/<name>`) is fetched from; undefined without a
       * URL.
       */
      inputUrl(path: string): string | undefined
      /** The bytes of the stored input at `path`; rejects naming it where the store has none. */
      input(path: string): Promise<Blob>
    }

/**
 * What every source has: its frame in um, its output times, its variables and what it can show.
 * `written()` grows while a run goes on; `refresh()` looks for new times and emits `change` when
 * there are.
 */
export interface SourceBase {
  /** Where it is: its URL, the name of its folder, or a label of a store without either. */
  readonly href: string
  /** The study's name in words (`fileTitle` of its file). */
  readonly title: string
  readonly dimension: 2 | 3
  /** The box of the result, um; z from 0 to 0 in 2D. */
  readonly box: Box3
  /** All output times in s, also those not written yet. */
  readonly times: Float64Array
  readonly caps: SourceCaps
  /** The variables, in the order the interface lists them. */
  layers(): LayerOption[]
  /** The number of output times written: the times `0 .. written() - 1` are readable. */
  written(): number
  /** Calls `fn` whenever what the source holds grows or changes; returns its removal. */
  on(event: 'change', fn: () => void): () => void
  /** Reads the store again; emits `change` when it changed. */
  refresh(): Promise<void>
  /** The totals of the run, if it has them. */
  totals?(signal?: AbortSignal): Promise<Totals>
  /** The record of the run, `null` where it has none (yet). */
  record(signal?: AbortSignal): Promise<RunRecord | null>
}

/**
 * A result on a mesh: the mesh, and per written time the fields and the cell values. A live
 * source (live.ts) grows by itself and has nothing to refresh.
 */
export interface MeshSource extends SourceBase {
  /** `store`: a result/4 store, whose new times a refresh finds; `live`: a run in the browser. */
  readonly kind: 'store' | 'live'
  /** The root attributes, as of the last refresh. */
  readonly meta: ResultMeta
  readonly mesh: Mesh
  /** `[C]` the coarse element ids which hold cells (`cells/element`), ascending. */
  readonly cellElement: BigUint64Array
  /** The steady perfusion, if the run has one. */
  readonly flow?: Flow
  /** The vessel trees, if the scene has them. */
  readonly vessels?: Vessels
  /** The fixed properties per cell or vertex, in the order of the run, if it has them. */
  readonly properties?: readonly Property[]
  /** `[V]` the P1 nodal values of field `id` at time index `t`; rejects `t >= written()`. */
  field(id: string, t: number, signal?: AbortSignal): Promise<Float64Array>
  /** `[C]` the cell value `name` per element of `cellElement` at time index `t`. */
  cells(name: string, t: number, signal?: AbortSignal): Promise<Float64Array>
  /**
   * `[written(), 2]` flat: the smallest and the largest finite value of `layer` at each written
   * time (`extents/fields/<id>`, `extents/cells/<id>`), NaN for a time without a finite value.
   * One request per call for a store, read past any HTTP cache.
   */
  extents(layer: LayerId, signal?: AbortSignal): Promise<Float64Array>
}

/** A result/5 store of the voxel engine: images over a voxel grid, each a pyramid of levels. */
export interface VoxelSource extends SourceBase {
  readonly kind: 'voxel'
  readonly location: StoreLocation
  /** The store's metadata, as of the last refresh. */
  readonly meta: VoxelMeta
  /** The opened store, whose bricks the engine reads; a refresh updates its metadata. */
  readonly store: VoxelStore
  /** The image of the variable `key` (`cells:ged` is `cells.ged`); throws for one it has not. */
  imageOf(key: string): string
  /**
   * Whether the store is written whole, so that no refresh can find more: the record of its run
   * has ended (a store without the record: every output time is written).
   */
  complete(): boolean
  /**
   * The range of the variable `key` at time index `t`, or over all times written: from the
   * finest level written at every written time at which the image is written (a property: its
   * finest level); undefined where there is none, as at a time the image is not written at.
   */
  extent(key: string, t: number | 'all'): [number, number] | undefined
  vessels(): Promise<Vessels | undefined>
  /**
   * The value of the variable `key` at `um` at time index `t`, of the finest level written at
   * that time, and that level (which may be finer than the level drawn); undefined off the grid
   * and where no level is written at `t`; NaN where the store holds no value there. A flat store
   * reads its one layer whatever `um[2]`. Read from the bricks on the host, each once.
   */
  valueAt(
    key: string,
    t: number,
    um: readonly [number, number, number],
    signal?: AbortSignal,
  ): Promise<{ value: number; level: number } | undefined>
  /** Ends the reads of `valueAt` and its workers; a later read resolves undefined. */
  close(): void
}

/** What the viewer draws: a result on a mesh or a voxel store. */
export type ResultSource = MeshSource | VoxelSource
