// Declarations of the live browser API of voxstrata (implemented by `voxstrata.mjs`).
// The arrays are those of the `result/4` store at the current time index, see docs/contracts.md.
// Units: length um, time s, concentration mM.
//
// Errors and traps: an error of voxstrata (a refused input, a failed step, an unknown array) is
// thrown, or rejected by `createSimulation`, as an `Error` with voxstrata's message; the
// simulation stays usable. A trap of `voxstrata.wasm` (a panic, an allocation past the memory
// cap, a failure of a host function) leaves the module in the middle of a call: its instance is
// discarded with the simulation in it, the call which trapped throws (or rejects) an `Error`
// naming the trap (and the memory, when an allocation failed), and every later call of that
// `Simulation`, its getters included, throws an `Error` saying that it is unusable (as after
// `free()`). Each simulation has its own
// instance, so other simulations and the next `createSimulation` are not affected.

/** Parameters of a lobule scene; the defaults are those of the Rust `LobuleSpec`. */
export interface LobuleParams {
  /** Circumradius of the hexagonal lobule in um, > 0 (default 300). */
  lobuleRadiusUm?: number;
  /** Rings of neighbouring lobules, an integer within 0 and 4 (default 0). */
  rings?: number;
  /** Vein displacement as a fraction of the radius, 0 <= jitter <= 0.25 (default 0). */
  jitter?: number;
  /** Seed of the displacements (default 0); above 2^53 it loses precision in JS. */
  seed?: number;
  /** Radius of the central veins in um (default 30). */
  centreRadiusUm?: number;
  /** Radius of the corner veins in um (default 25). */
  cornerRadiusUm?: number;
  /** Element size near the walls in um (default 5), at most `interiorSizeUm`. */
  wallSizeUm?: number;
  /** Element size in the interior in um (default 20). */
  interiorSizeUm?: number;
}

/** Tag and map names of a lobule scene; supplied by the caller, voxstrata fixes none. */
export interface LobuleTags {
  centre: string;
  corner: string;
  outer: string;
  area: string;
  zonation: string;
}

/** A `scene/1` document for a lobule mesh. */
export function lobuleScene(params: LobuleParams, tags: LobuleTags): object;

export interface ResultField {
  id: string;
  /** `mM`. */
  units: string;
}

export interface ResultTag {
  name: string;
  /**
   * `dimension` for a tag of the cells (`mesh/tags/<name>`, cell indices), `dimension - 1` for a
   * tag of the facets (`mesh/facets/<name>`, the vertex indices of each facet).
   */
  dim: number;
}

export interface RasterMeta {
  um_per_px: number;
  origin_um: [number, number];
  levels: number;
  /** `[rows, cols]` per level, level 0 first. */
  shapes: Array<[number, number]>;
}

/** The root attributes of `result.zarr`: the JSON of the Rust `ResultMeta`. */
export interface ResultMeta {
  version: "result/4";
  study: string;
  scene: string;
  /** The dimension of the mesh: 2 (triangles) or 3 (tetrahedra). */
  dimension: 2 | 3;
  refinements: number;
  times: number[];
  written: number;
  complete: boolean;
  fields: ResultField[];
  cell_values: string[];
  tags: ResultTag[];
  raster?: RasterMeta;
  /** The slide whose um frame the scene uses, copied from the scene. */
  slide?: { name: string; um_per_px: number };
  /** The run has a steady perfusion (`Simulation.flow`); absent: none. */
  flow?: boolean;
  /** The scene has vessel trees (`Simulation.vessels`); absent: none. */
  vessels?: boolean;
  /** The run has fixed properties (`Simulation.properties`). */
  properties?: boolean;
  /** The run has totals over time (`Simulation.totals()`). */
  totals?: boolean;
  /** The run has run information (`Simulation.runInfo()`). */
  run?: boolean;
}

/** The steady perfusion of a run, `flow/` of `result/4`. */
export interface SimulationFlow {
  /** `[V]` the pressure at each vertex, Pa. */
  pressure: Float64Array;
  /** `[N, dimension]` row-major, the mean of the conservative velocity over each cell, um/s. */
  velocity: Float64Array;
}

/** The vessel trees of a vessels scene, `vessels/` of `result/4`: every segment, whole. */
export interface SimulationVessels {
  /** `[n, 3]` row-major, the first node of each segment, um. */
  start: Float64Array;
  /** `[n, 3]` row-major, the second node of each segment, um. */
  end: Float64Array;
  /** `[n]` the radius of each segment, um. */
  radius: Float64Array;
  /** `[n]` the tree of each segment: its index in `trees`. */
  tree: Uint8Array;
  /** The letters of the trees with segments, in the order of their first (`A`, `P`, `V`, `B`). */
  trees: readonly string[];
}

/** A fixed property of a run per cell or per vertex, `properties/<name>` of `result/4`. */
export interface SimulationProperty {
  name: string;
  units: string;
  description: string;
  /** `cell`: `[N]`, one value per cell; `point`: `[V]`, one per vertex. */
  location: "cell" | "point";
  values: Float64Array;
}

/** A total of a run over the output times, `totals/<name>` of `result/4`. */
export interface SimulationTotal {
  name: string;
  units: string;
  description: string;
  /** `[T]` one value per output time, NaN for those not reached. */
  values: Float64Array;
}

/**
 * The mesh of a simulation: unlike the other arrays these are not copies but the simulation's
 * own, the same on every access of `Simulation.mesh` and never changed by it. Do not modify them,
 * and copy one before transferring its buffer to a worker (a transfer detaches it).
 */
export interface SimulationMesh {
  /** `meta.dimension`. */
  dimension: 2 | 3;
  /** `mesh/vertices`, `[V, dimension]` row-major, um. */
  vertices: Float64Array;
  /** `mesh/cells`, `[N, dimension + 1]` row-major vertex indices (triangles counterclockwise). */
  cells: Uint32Array;
  /** `mesh/element`, `[N]` coarse element id of each cell. */
  element: BigUint64Array;
  /** `mesh/tags/<name>`, the tags of the cells: their indices `[k]`. */
  tags: Record<string, Uint32Array>;
  /**
   * `mesh/facets/<name>`, the tags of the facets: their vertex indices `[k, dimension]`
   * flattened.
   */
  facets: Record<string, Uint32Array>;
}

/** The phases of a run, as the `phases` of `summary.json` name them. */
export type SimulationPhase =
  | "setup"
  | "pressure"
  | "transport"
  | "exchange"
  | "cells"
  | "output";

/**
 * A running simulation. After `createSimulation` resolves it is at output index 0, the state at
 * `times[0]` (the initial state when `times[0] == 0`; `study/1` requires at least one output
 * time, strictly increasing from >= 0, the last at `time.end`): `time === times[0]`, `field()`
 * and `cellValues()` return the values at index 0 and `meta.written === 1`. Each `step()`
 * advances to the next output index and returns it (the first call returns 1), or returns `null`
 * when there is none left, after which `meta.complete` is true and the simulation stays at the
 * last output time: `time` is the last of `times` and `field()` and `cellValues()` return the
 * values of the last index. `written` is the number of output times reached so far, as in the
 * `result/4` store where an index `t < written` is complete.
 */
export interface Simulation {
  readonly mesh: SimulationMesh;
  /** All output times in s. */
  readonly times: Float64Array;
  /** The current time in s. */
  readonly time: number;
  readonly meta: ResultMeta;
  /** Advance to the next output time and return its index, `null` when done. */
  step(): number | null;
  /** P1 nodal values `[V]` of a field at the current time, a copy the caller owns. */
  field(id: string): Float64Array;
  /** Coarse element ids `[C]` holding cells. */
  readonly cellIds: BigUint64Array;
  /** Per-element values `[C]` of a cell value at the current time, a copy the caller owns. */
  cellValues(name: string): Float64Array;
  /**
   * `summary.json` of `voxstrata run` (`schemas/summary.schema.json`). `phases` is the wall time
   * of the run in each phase (s): `setup`, `pressure`, `transport`, `exchange`, `cells` and
   * `output`. `threads` is the count of the threads of the run and where it came from (`default`
   * in the browser: one). `partition` is the partitioner of the mesh and the imbalance of its
   * processes (in the browser one process: `simple`, imbalances 1).
   */
  summary(): {
    phases: Record<SimulationPhase, number>;
    threads: { count: number; source: "cli" | "env" | "default" };
    partition: {
      partitioner: string;
      imbalance: { owned_vertices: number | null; halo: number | null };
    };
    [key: string]: unknown;
  };
  /**
   * The bytes of the simulation's wasm memory now (`memory.buffer.byteLength`): its peak so far,
   * since a wasm memory never shrinks; at most `CreateOptions.memory.maximumPages` pages.
   */
  readonly memoryBytes: number;
  /** The quality report of a generated mesh, `null` for a loaded mesh. */
  meshQuality(): object | null;
  /**
   * The steady perfusion, `null` without one. Like `mesh`, the simulation's own arrays, the same
   * on every access: transferring a buffer to another thread detaches it here.
   */
  readonly flow: SimulationFlow | null;
  /** The vessel trees of the scene, `null` without them; the simulation's own, as `flow`. */
  readonly vessels: SimulationVessels | null;
  /** The fixed properties per cell or vertex, in the order of the store; its own, as `flow`. */
  readonly properties: readonly SimulationProperty[];
  /**
   * The totals of the run so far, the same names in the same order at every call: a new copy in
   * one call, each total's `values` a view of one buffer (transfer that buffer once).
   */
  totals(): SimulationTotal[];
  /**
   * The information of the run (the attributes of the group `run` of `result/4`: the study and
   * the scene without directories, the build, the processes and threads, the phases, when it
   * started and finished), `finished` and final `phases` once `step()` returned `null`.
   */
  runInfo(): Record<string, unknown> | null;
  /**
   * What the simulation reported (the array `log`), one line each: the lines of the steps of
   * the mesher of 3D lobules and the quality line of a generated mesh, which `voxstrata run`
   * prints; empty for a loaded mesh.
   */
  log(): string;
  /** Release the wasm memory and the kernel pool; the simulation is unusable afterwards. */
  free(): void;
}

export interface CreateOptions {
  voxstrata: WebAssembly.Module | BufferSource;
  compiler: WebAssembly.Module | BufferSource;
  mathlib: WebAssembly.Module | BufferSource;
  /** The SBML model text. */
  sbml: string;
  /** A `scene/1` document. */
  scene: object;
  /** A `study/1` document. */
  study: object;
  /** A prebuilt mesh, when the scene's source is not generated in the browser. */
  mesh?: object;
  /**
   * Caps the wasm memory of the simulation, in 64 KiB wasm pages (an integer within 1 and 65536,
   * 4 GiB): the maximum of the memory the host creates for it (voxstrata.wasm imports its memory),
   * for a compiled module and bytes alike. Exceeding it is an `Error` naming the cap: an error of
   * voxstrata when the allocation which failed was PETSc's (the simulation stays usable), a trap
   * when it was Rust's or libCEED's (the simulation is unusable afterwards); it holds for Mmg, the
   * remesher of the mesher, too, which allows itself the whole address space in wasm. Without a
   * cap the engine's limit holds, at most 4 GiB (some browsers refuse to grow a memory that far).
   */
  memory?: { maximumPages: number };
  /**
   * A kernel pool which integrates the cells of each split step on its workers and this thread
   * together, bitwise as one thread. The simulation holds the pool from `createSimulation` until
   * `free()`: a pool which holds another simulation, is broken or was terminated is refused. The
   * thread must be one which may block (a worker, or Node's main thread). A study without cells
   * holds the pool without using it. `null` (or no `pool`) runs on this thread alone.
   */
  pool?: KernelPool | null;
}

/**
 * The surface of a Web Worker which a kernel pool uses: a module Web Worker of
 * `kernel-worker.mjs` in a browser, an adapter of a worker thread elsewhere.
 */
export interface WorkerLike {
  postMessage(message: unknown): void;
  terminate(): void;
  addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
  addEventListener(
    type: "error",
    listener: (event: { message?: string; error?: unknown }) => void,
  ): void;
}

export interface KernelPoolOptions {
  /** The kernel workers, an integer of at least 1; the thread of the simulation computes too. */
  workers: number;
  /**
   * Starts one worker running `kernel-worker.mjs`, in a browser
   * `() => new Worker(new URL("./kernel-worker.mjs", import.meta.url), { type: "module" })`.
   */
  spawn: () => WorkerLike;
  /**
   * The points of a chunk, the unit the participants take (default
   * `max(8, ceil(n / (4 * (workers + 1))))` of a call of `n` points). Any chunk gives the same
   * numbers.
   */
  chunk?: number;
  /** A call of fewer points runs on this thread alone (default 64). */
  minPoints?: number;
  /**
   * The longest wait without progress of the workers, in s (default 60): setting up, attaching
   * and the chunks of a call. Longer is an error, and the pool is broken.
   */
  stallSeconds?: number;
}

/**
 * The calls of `voxstrata_kernel.advance` of the simulations of a pool which returned, since its
 * creation (a call which broke the pool is not counted).
 */
export interface KernelPoolStats {
  /** All calls, `pooled + local`. */
  calls: number;
  /** The calls run on the pool. */
  pooled: number;
  /**
   * The calls run on the simulation's thread alone: those below `minPoints`, those the kernel
   * refuses, and every call after `terminate()` (a simulation whose pool was terminated under it
   * goes on, on its own thread).
   */
  local: number;
  /** The points of the pooled calls. */
  points: number;
  /** The wall time of the pooled calls in s. */
  seconds: number;
}

/**
 * Kernel workers, each with its own kernel instance on a private memory, which integrate the
 * cells of a simulation's split steps (the data in a `SharedArrayBuffer`, so the page must be
 * cross-origin isolated). It serves one simulation at a time and consecutive ones; the caller
 * owns its lifetime: `createSimulation` never creates or ends a pool. After an error in a worker
 * the pool is broken: the simulation which used it is unusable, and a new pool is needed.
 */
export interface KernelPool {
  stats(): KernelPoolStats;
  /** Ends the workers; the pool is unusable afterwards. */
  terminate(): void;
}

/**
 * Starts the workers of a kernel pool and waits until each is ready. Rejects without
 * `SharedArrayBuffer` and on a thread which may not block (the page's thread).
 */
export function createKernelPool(options: KernelPoolOptions): Promise<KernelPool>;

/**
 * Compiles the kernel of the cell model (with `compiler`, sbmlsim-core's `kernel/2` with the linked
 * species of `cells.species` driven; not for a study without `cells`),
 * instantiates `voxstrata.wasm`, the kernel and `mathlib` and creates the simulation: the checks,
 * the mesh, the maps, the flow and the setup, at output index 0. Errors of voxstrata and traps
 * reject with an `Error` (see the top of this file).
 */
export function createSimulation(options: CreateOptions): Promise<Simulation>;
