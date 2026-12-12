// The source of a live run: the frames the simulation worker of the lobule demo
// (docs/demo/lobule/worker.mjs) posts, kept in memory under the names of result/4. The worker
// posts the mesh of a run, then every output time with all fields and cell values, then the end
// (or an error); `written()` is the number of frames received, and there is nothing to refresh.
// The steady perfusion, the vessel trees and the fixed properties come with the mesh where the
// run posts them, the totals of all output times so far with each frame, the run information
// with the end.
import { fileTitle } from '../ui/format'
import { meshBox, meshCaps, meshLayers } from './mesh'
import type {
  CellTag,
  FacetTag,
  Flow,
  Mesh,
  MeshSource,
  Property,
  ResultMeta,
  RunInfo,
  Total,
  Vessels,
} from './types'

/** The `href` of a live run: it has no store. */
export const LIVE_HREF = 'a run in the browser'

/** The mode of a run: its cores, its kernel workers and why there are none. */
export interface LiveMode {
  /** `workers + 1`: the simulation's worker computes too. */
  cores: number
  workers: number
  /** Why the run has no kernel workers, `null` on the pool or for one core chosen. */
  reason: string | null
  /** The error of a pool which failed. */
  detail?: string
}

/** The calls of the kernel pool during a run, `null` without one. */
export type PoolStats = Record<string, number> | null

/** The first message of a run: its mode, root attributes and mesh. */
export interface MeshMessage {
  type: 'mesh'
  mode: LiveMode
  /** The root attributes of the simulation (`Simulation.meta`), at output index 0. */
  meta: ResultMeta
  times: Float64Array
  dimension: 2 | 3
  /** `[V, dimension]` row-major, um. */
  vertices: Float64Array
  /** `[N, dimension + 1]` row-major vertex indices. */
  cells: Uint32Array
  element: BigUint64Array
  /** The tags of the cells: their indices. */
  tags: Record<string, Uint32Array>
  /** The tags of the facets: the vertex indices of each facet, flattened. */
  facets: Record<string, Uint32Array>
  cellIds: BigUint64Array
  /** The steady perfusion of the run, if it has one and posts it. */
  flow?: Flow
  /** The vessel trees of the scene, if it has them and posts them. */
  vessels?: Vessels
  /** The fixed properties per cell or vertex, if the run posts them. */
  properties?: Property[]
  /**
   * The quality report of the generated mesh: `min_angle_deg` of triangles, `min_dihedral_deg` of
   * tetrahedra, and more.
   */
  quality: Record<string, unknown>
  /** Since the worker received the run. */
  seconds: number
}

/** `summary.json` of the run so far (docs/usage.md), as far as the page reads it. */
export interface LiveSummary {
  /** The wall time of the run in each phase, s. */
  phases: Record<string, number>
  /** Per field, one entry per output time so far. */
  fields: Record<string, { total_mass: number[]; l2_norm: number[] }>
  cells?: {
    count: number
    /** What each linked field received from the cells since the start, per output time. */
    exchanged?: Record<string, number[]>
  }
  /** The flows through the tags of the perfusion, um^2/s. */
  perfusion?: { tag_flows?: Record<string, number> }
}

/** One output time: every field and cell value. */
export interface FrameMessage {
  type: 'frame'
  mode: LiveMode
  stats: PoolStats
  index: number
  /** s */
  time: number
  fields: Record<string, Float64Array>
  cells: Record<string, Float64Array>
  summary: LiveSummary
  /** The totals of the run over all output times so far (NaN beyond this one), if it posts them. */
  totals?: Total[]
  /** The bytes of the simulation's wasm memory now: its peak so far. */
  memory: number
  seconds: number
}

/** The end of a run. */
export interface DoneMessage {
  type: 'done'
  mode: LiveMode
  stats: PoolStats
  /** The information of the finished run, if it posts it. */
  run?: RunInfo | null
  /** The bytes of the simulation's wasm memory at the end: its peak. */
  memory: number
  seconds: number
}

/** A run which failed. */
export interface ErrorMessage {
  type: 'error'
  message: string
}

/** What the worker posts. */
export type LiveMessage = MeshMessage | FrameMessage | DoneMessage | ErrorMessage

type Listener = (event: MessageEvent<LiveMessage>) => void

/** The simulation worker, as far as the source listens to it. */
export interface LiveWorker {
  addEventListener(type: 'message', listener: Listener): void
  removeEventListener(type: 'message', listener: Listener): void
}

/** What a live source keeps of its run besides the frames. */
interface LiveState {
  meta: ResultMeta
  /** The totals of the last frame: of every output time so far. */
  totals: Total[]
  /** The run information, posted with the end. */
  run: RunInfo | null
}

/** The source of a live run. */
export interface LiveSource extends MeshSource {
  /** Stops listening: a stopped run's frames stay. */
  close(): void
}

export interface LiveSourceOptions {
  /** The study by name (the simulation calls it `study.json`). */
  study?: string
  /** The bytes all frames of the run may take (default `LIVE_MAX_BYTES`). */
  maxBytes?: number
  /** Gives up the run before its mesh: the source rejects with an `AbortError`. */
  signal?: AbortSignal
  /**
   * Called when the worker posts what the source cannot take (an output time out of order); the
   * source stops listening, its frames so far stay.
   */
  onError?: (message: string) => void
}

/**
 * The bytes the frames of a run may take by default: every output time stays in memory, so that
 * the time bar reaches all of them.
 */
export const LIVE_MAX_BYTES = 1e9

/** A run whose frames would take more memory than the source may keep. */
export class LiveBudgetError extends Error {
  override name = 'LiveBudgetError'
}

/** The bytes of all frames of the run of `mesh`: its fields and cell values at every time. */
export function liveBytes(mesh: MeshMessage): number {
  const V = mesh.vertices.length / mesh.dimension
  const C = mesh.cellIds.length
  const perTime = mesh.meta.fields.length * V + mesh.meta.cell_values.length * C
  return mesh.times.length * perTime * Float64Array.BYTES_PER_ELEMENT
}

/** `bytes` for people: `1.2 GB`. */
function gigabytes(bytes: number): string {
  return `${(bytes / 1e9).toPrecision(2)} GB`
}

/** The smallest and the largest finite value of `values`, undefined without one. */
export function extentOf(values: Float64Array): [number, number] | undefined {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return lo <= hi ? [lo, hi] : undefined
}

interface Frame {
  fields: Record<string, Float64Array>
  cells: Record<string, Float64Array>
}

/**
 * The source of the run `worker` is about to post: it resolves on the run's mesh, with no
 * output time yet, and grows with each frame. It rejects when the worker reports an error before
 * the mesh, when the frames of the run would take more than `maxBytes` (a `LiveBudgetError`), or
 * on `signal`. After the run's end, its error or `close()`, it no longer listens.
 */
export function createLiveSource(
  worker: LiveWorker,
  options: LiveSourceOptions = {},
): Promise<LiveSource> {
  const maxBytes = options.maxBytes ?? LIVE_MAX_BYTES
  return new Promise((resolve, reject) => {
    /** The source once the mesh came, with its root attributes as of the newest frame. */
    let opened: { source: LiveSource; state: LiveState } | undefined
    const frames: Frame[] = []
    const listeners = new Set<() => void>()
    const emit = () => {
      for (const fn of [...listeners]) fn()
    }
    const close = () => {
      worker.removeEventListener('message', listen)
      options.signal?.removeEventListener('abort', abort)
    }
    const abort = () => {
      close()
      // the reason of an abort without one is an AbortError
      reject(new DOMException('the run was stopped', 'AbortError'))
    }

    function listen({ data }: MessageEvent<LiveMessage>): void {
      if (!opened) {
        if (data.type === 'error') {
          close()
          reject(new Error(data.message))
        } else if (data.type === 'mesh') {
          const bytes = liveBytes(data)
          if (bytes > maxBytes) {
            close()
            reject(
              new LiveBudgetError(
                `the run would keep ${gigabytes(bytes)} of output times in the browser, more ` +
                  `than its ${gigabytes(maxBytes)}: shorten the duration or make the lobule ` +
                  'smaller',
              ),
            )
            return
          }
          options.signal?.removeEventListener('abort', abort)
          opened = open(data)
          resolve(opened.source)
        }
        return
      }
      const { state } = opened
      if (data.type === 'frame') {
        if (data.index !== frames.length) {
          close()
          options.onError?.(
            `the worker posted output time ${String(data.index)} where ` +
              `${String(frames.length)} was next`,
          )
          return
        }
        frames.push({ fields: data.fields, cells: data.cells })
        state.meta = { ...state.meta, written: frames.length }
        if (data.totals) state.totals = data.totals
        emit()
      } else if (data.type === 'done') {
        close()
        const complete = frames.length === state.meta.times.length
        state.meta = { ...state.meta, written: frames.length, complete }
        state.run = data.run ?? null
        emit()
      } else if (data.type === 'error') {
        close()
      }
    }

    function open(mesh: MeshMessage): NonNullable<typeof opened> {
      const state: LiveState = {
        meta: {
          ...mesh.meta,
          study: options.study ?? mesh.meta.study,
          written: 0,
          complete: false,
        },
        // The totals of the last frame (all output times so far); the run information at the end.
        totals: [],
        run: null,
      }
      // The tags in the order of the root attributes, as a store has them.
      const tags: CellTag[] = []
      const facets: FacetTag[] = []
      for (const { name } of mesh.meta.tags) {
        const cells = mesh.tags[name]
        const vertices = mesh.facets[name]
        if (cells) tags.push({ name, cells })
        if (vertices) facets.push({ name, vertices })
      }
      const read = (
        what: string,
        pick: (frame: Frame) => Float64Array | undefined,
        t: number,
        signal?: AbortSignal,
      ): Promise<Float64Array> => {
        try {
          signal?.throwIfAborted()
          const T = mesh.times.length
          if (!Number.isInteger(t) || t < 0 || t >= frames.length) {
            throw new Error(
              `time index ${String(t)} is not computed yet ` +
                `(${String(frames.length)} of ${String(T)})`,
            )
          }
          const frame = frames[t]
          const values = frame && pick(frame)
          if (!values) throw new Error(`the live run has no ${what}`)
          return Promise.resolve(values)
        } catch (error) {
          return Promise.reject(error instanceof Error ? error : new Error(String(error)))
        }
      }
      /** The extent of each frame, from when it first was asked for (null: no finite value). */
      const known = new WeakMap<Float64Array, [number, number] | null>()
      const shape: Mesh = {
        dimension: mesh.dimension,
        vertices: mesh.vertices,
        cells: mesh.cells,
        element: mesh.element,
        tags,
        facets,
      }
      const layers = meshLayers(state.meta, mesh.flow, mesh.properties)
      const source: LiveSource = {
        kind: 'live',
        href: LIVE_HREF,
        title: fileTitle(state.meta.study),
        dimension: mesh.dimension,
        box: meshBox(shape),
        caps: meshCaps(state.meta, mesh.flow, mesh.vessels),
        layers: () => layers,
        get meta() {
          return state.meta
        },
        mesh: shape,
        times: mesh.times,
        cellElement: mesh.cellIds,
        ...(mesh.flow ? { flow: mesh.flow } : {}),
        ...(mesh.vessels ? { vessels: mesh.vessels } : {}),
        ...(mesh.properties ? { properties: mesh.properties } : {}),
        totals: () => Promise.resolve({ time: mesh.times, series: state.totals }),
        record: () =>
          Promise.resolve(
            state.run ? { kind: 'fem' as const, info: state.run, scene: state.meta.scene } : null,
          ),
        written: () => frames.length,
        field: (id, t, signal) => read(`field ${id}`, (f) => f.fields[id], t, signal),
        cells: (name, t, signal) => read(`cell value ${name}`, (f) => f.cells[name], t, signal),
        extents(layer, signal) {
          const what = `${layer.kind === 'field' ? 'field' : 'cell value'} ${layer.id}`
          const pick = (f: Frame) => (layer.kind === 'field' ? f.fields : f.cells)[layer.id]
          try {
            signal?.throwIfAborted()
            const rows = new Float64Array(2 * frames.length).fill(NaN)
            for (const [t, frame] of frames.entries()) {
              const values = pick(frame)
              if (!values) throw new Error(`the live run has no ${what}`)
              let e = known.get(values)
              if (e === undefined) known.set(values, (e = extentOf(values) ?? null))
              if (e) rows.set(e, 2 * t)
            }
            return Promise.resolve(rows)
          } catch (error) {
            return Promise.reject(error instanceof Error ? error : new Error(String(error)))
          }
        },
        on(_event, fn) {
          listeners.add(fn)
          return () => {
            listeners.delete(fn)
          }
        },
        refresh: () => Promise.resolve(),
        close,
      }
      return { source, state }
    }

    if (options.signal?.aborted) {
      abort()
      return
    }
    options.signal?.addEventListener('abort', abort)
    worker.addEventListener('message', listen)
  })
}
