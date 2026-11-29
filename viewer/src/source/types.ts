// The sources of the viewer: what it draws, read from a result/1 store (zarr.ts) or collected
// from a live run, under the names of result/1 (docs/contracts.md).

/** A stored field: `fields/<id>`. */
export interface ResultField {
  id: string
  /** Units of the values, `mM`. */
  units: string
}

/** A stored tag: `mesh/tags/<name>`, 2 an area (triangle indices), 1 an edge (vertex pairs). */
export interface ResultTag {
  name: string
  dim: 1 | 2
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
  version: 'result/1'
  study: string
  scene: string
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
}

/** The canonical finest mesh of a result. */
export interface Mesh {
  /** `[V, 2]` row-major, um. */
  vertices: Float64Array
  /** `[N, 3]` row-major vertex indices, counterclockwise. */
  triangles: Uint32Array
  /** `[N]` coarse element id of each triangle. */
  element: BigUint64Array | Uint32Array
  /** Area tags (`dim` 2): triangle indices `[k]`; edge tags (`dim` 1): vertex pairs `[k, 2]`. */
  tags: Record<string, { dim: 1 | 2; data: Uint32Array }>
}

/**
 * What the viewer draws: the mesh, the output times and, per written time, the fields and the
 * cell values. `written()` grows while a run goes on; `refresh()` looks for new times and emits
 * `change` when there are. A live source (live.ts) grows by itself and has nothing to refresh.
 */
export interface ResultSource {
  /** `store`: a result/1 store, whose new times a refresh finds; `live`: a run in the browser. */
  readonly kind: 'store' | 'live'
  /** The root attributes, as of the last refresh. */
  readonly meta: ResultMeta
  readonly mesh: Mesh
  /** All output times in s (the `time` array), also those not written yet. */
  readonly times: Float64Array
  /** `[C]` the coarse element ids which hold cells (`cells/element`), ascending. */
  readonly cellElement: BigUint64Array
  /** The number of output times written: the times `0 .. written() - 1` are readable. */
  written(): number
  /** `[V]` the P1 nodal values of field `id` at time index `t`; rejects `t >= written()`. */
  field(id: string, t: number, signal?: AbortSignal): Promise<Float64Array>
  /** `[C]` the cell value `name` per element of `cellElement` at time index `t`. */
  cells(name: string, t: number, signal?: AbortSignal): Promise<Float64Array>
  /** Calls `fn` whenever `meta` and `written()` change; returns its removal. */
  on(event: 'change', fn: () => void): () => void
  /** Reads the root attributes again; emits `change` when they changed. */
  refresh(): Promise<void>
}
