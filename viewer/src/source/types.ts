// The sources of the viewer: what it draws, read from a result/2 store (zarr.ts) or collected
// from a live run, under the names of result/2 (docs/contracts.md).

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
  version: 'result/2'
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
 * (`schemas/result-2-run.schema.json`): no directory of the machine, no user and no host.
 */
export interface RunInfo {
  /** The file name of the study file. */
  study_file: string
  /** The study as run (`study/1`), every path cut to its file name. */
  study: Record<string, unknown>
  /** The scene of the study (`scene/1`), every path cut to its file name. */
  scene: Record<string, unknown>
  /** The build of slidesim: its version and git commit (12 hex digits, or `unknown`). */
  slidesim: { version: string; commit: string }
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

/**
 * What the viewer draws: the mesh, the output times and, per written time, the fields and the
 * cell values. `written()` grows while a run goes on; `refresh()` looks for new times and emits
 * `change` when there are. A live source (live.ts) grows by itself and has nothing to refresh.
 */
export interface ResultSource {
  /** `store`: a result/2 store, whose new times a refresh finds; `live`: a run in the browser. */
  readonly kind: 'store' | 'live'
  /** The root attributes, as of the last refresh. */
  readonly meta: ResultMeta
  readonly mesh: Mesh
  /** All output times in s (the `time` array), also those not written yet. */
  readonly times: Float64Array
  /** `[C]` the coarse element ids which hold cells (`cells/element`), ascending. */
  readonly cellElement: BigUint64Array
  /** The steady perfusion, if the run has one. */
  readonly flow?: Flow
  /** The vessel trees, if the scene has them. */
  readonly vessels?: Vessels
  /** The fixed properties per cell or vertex, in the order of the run, if it has them. */
  readonly properties?: readonly Property[]
  /** The totals of the run over the output times so far, in a fixed order, if it has them. */
  totals?(signal?: AbortSignal): Promise<Total[]>
  /** The information of the run, `null` while a live run has not finished. */
  run?(signal?: AbortSignal): Promise<RunInfo | null>
  /** The number of output times written: the times `0 .. written() - 1` are readable. */
  written(): number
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
  /** Calls `fn` whenever `meta` and `written()` change; returns its removal. */
  on(event: 'change', fn: () => void): () => void
  /** Reads the root attributes again; emits `change` when they changed. */
  refresh(): Promise<void>
}
