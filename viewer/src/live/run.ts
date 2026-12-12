// The runs of the live page: the modules and the model fetched and compiled once, the simulation
// worker (docs/demo/lobule/worker.mjs) kept across runs with its kernel pool, and what the panel
// shows of a run: its phase, its status, its mode and timing. The frames go to a live source
// (source/live.ts), which the viewer shows from the run's mesh on.
//
// A stop terminates the simulation worker, also in the middle of a step, which ends its kernel
// workers too; the next run starts a new one. An error the worker reports leaves it for the next
// run (it remembers which pools failed).
import { reactive, shallowRef, type ShallowRef } from 'vue'
import {
  formatAmount,
  formatNumber,
  formatQuantity,
  formatTime,
  grouped,
  timeUnit,
  type TimeUnit,
} from '../ui/format'
import {
  createLiveSource,
  LiveBudgetError,
  type LiveMessage,
  type LiveMode,
  type LiveSource,
  type LiveSummary,
  type MeshMessage,
  type PoolStats,
} from '../source/live'
import { settleIsolation } from './isolation'
import {
  demoStudy,
  FIELD_IDS,
  isSlab,
  SLABS,
  STUDY_NAMES,
  TAGS,
  type LobuleParams,
  type SceneId,
} from './study'

/** Where a run is. */
export type LivePhase =
  'settling' | 'ready' | 'loading' | 'meshing' | 'running' | 'done' | 'stopped' | 'failed'

/** The phases in which a run goes on: Stop is enabled and the inputs are not. */
export const RUNNING: readonly LivePhase[] = ['loading', 'meshing', 'running']

/** What the panel shows. */
export interface LiveState {
  phase: LivePhase
  /** The page is cross-origin isolated: the kernel pool may run. */
  isolated: boolean
  /** The cores of the control at first: the machine's, or `?workers=N` + 1. */
  cores: number
  /** The largest number of cores the control takes. */
  maxCores: number
  /** The mode of the run, or of the next one (the control's). */
  mode: LiveMode
  /** One sentence of where the run is. */
  status: string
  /** The message of a run which failed. */
  error: string
  /** The wall time of the run in the cells and in the transport, and in all (s). */
  timing: { cells: number; transport: number; total: number } | null
  /** The output times computed of all, `null` while it loads and meshes. */
  progress: { done: number; total: number } | null
  /**
   * The totals of the run's `summary.json` at the newest output time, in the order of the study's
   * fields: the amount of each field, what it received from the cells, the cells and the portal
   * inflow. `null` before the first output time (the panel shows `PENDING_TOTALS` then).
   */
  totals: TotalTerm[] | null
  /** The text where the result would be, without one of this run to show. */
  note: string
}

/** One of the totals: what it is and its value with units, formatted. */
export interface TotalTerm {
  term: string
  value: string
}

/**
 * What the tests (and a curious reader) can see of a run: its inputs, the newest frame (the L2
 * norm of S of voxstrata's summary and the sum of the squares of S's nodal values, the page's
 * arithmetic), whether it is done, its mode, the calls of its kernel pool (`null` without one)
 * and the bytes of its wasm memory (the peak so far; `null` before the first frame).
 */
export interface LiveRun {
  inputs: { scene: object; study: object } | null
  frame: { index: number; time: number; l2: number; squares: number } | null
  done: boolean
  mode: LiveMode | null
  stats: PoolStats
  memory: number | null
}

/** What a run asks for: the scene, the lobule of the 2D scene, the simulated time, the cores. */
export interface RunRequest {
  scene: SceneId
  lobule: LobuleParams
  minutes: number
  cores: number
}

interface Modules {
  voxstrata: WebAssembly.Module
  compiler: WebAssembly.Module
  mathlib: WebAssembly.Module
  sbml: string
}

interface Voxstrata {
  lobuleScene(params: LobuleParams, tags: typeof TAGS): object
}

/** One run. */
interface Run {
  /** Until the run is done, failed or stopped. */
  active: boolean
  worker: Worker | null
  abort: AbortController
  source: LiveSource | null
  minutes: number
  unit: TimeUnit | null
  total: number
  /** The fields of the study, in its order. */
  fieldIds: string[]
  /** The dimension of the run's mesh, once it is there. */
  dimension: 2 | 3
  /** The time of the newest frame, s; `null` before the first. */
  time: number | null
}

/** "4 cores", "1 core: page not cross-origin isolated". */
export function modeText({ cores, reason }: LiveMode): string {
  return `${String(cores)} ${cores === 1 ? 'core' : 'cores'}${reason ? `: ${reason}` : ''}`
}

const NOT_ISOLATED = 'page not cross-origin isolated'

/**
 * The totals of `summary` of a run on a mesh of `dimension`, as the old page showed them: the
 * amount of each field of `fieldIds` (in mol with an SI prefix, `formatAmount`: the mM·µm³ of
 * `summary.json` over the volume of a slab are amol, the mM·µm² over the area of a 2D lobule amol
 * per µm of its thickness), then what each received from the cells since the start (negative:
 * taken up), the cells and the inflow through the portal veins (µm²/s through their walls in the
 * plane, µm³/s in 3D), those of the cells and the inflow only where the run has them.
 */
export function totals(fieldIds: string[], summary: LiveSummary, dimension: 2 | 3): TotalTerm[] {
  const out: TotalTerm[] = []
  const amount = (v: number | undefined) => formatAmount(v ?? NaN, dimension === 2 ? '/µm' : '')
  for (const id of fieldIds) {
    out.push({ term: `Amount of ${id}`, value: amount(summary.fields[id]?.total_mass.at(-1)) })
  }
  for (const id of fieldIds) {
    const exchanged = summary.cells?.exchanged?.[id]
    if (exchanged) out.push({ term: `${id} from the cells`, value: amount(exchanged.at(-1)) })
  }
  if (summary.cells) out.push({ term: 'Cells', value: grouped(summary.cells.count) })
  const inflow = summary.perfusion?.tag_flows?.[TAGS.corner]
  if (inflow !== undefined)
    out.push({ term: 'Portal inflow', value: formatQuantity(inflow, `µm${POWER[dimension]}/s`) })
  return out
}

/** The superscript of the units of a dimension. */
const POWER = { 2: '²', 3: '³' } as const

/**
 * The totals of a run of the demo's study before its first output time: their terms, without
 * values. The panel shows them from the start, so that it does not grow at the first frame.
 */
export const PENDING_TOTALS: TotalTerm[] = totals(
  FIELD_IDS,
  {
    phases: {},
    fields: Object.fromEntries(FIELD_IDS.map((id) => [id, { total_mass: [], l2_norm: [] }])),
    cells: { count: 0, exchanged: Object.fromEntries(FIELD_IDS.map((id) => [id, []])) },
    perfusion: { tag_flows: { [TAGS.corner]: 0 } },
  },
  2,
).map(({ term }) => ({ term, value: '-' }))

/**
 * The live runs of the bundle at `base` (the folder of worker.mjs, voxstrata.mjs, the wasm
 * modules and the SBML), `workers` kernel workers at first (`?workers=N`; `null`: the machine's
 * cores but one), the isolation skipped with `skipIsolation` (`?coi=0`).
 */
export function useLiveRuns(
  base: URL,
  workers: number | null,
  skipIsolation: boolean,
): {
  state: LiveState
  /** The source of the run shown: the newest which reached its mesh. */
  source: ShallowRef<LiveSource | undefined>
  liveRun: LiveRun
  start: (request: RunRequest) => void
  stop: () => void
  /** The cores of the control changed (to a valid count) while no run goes on. */
  plan: (cores: number) => void
  dispose: () => void
} {
  const machine = Math.max(1, navigator.hardwareConcurrency || 1)
  const cores = workers === null ? machine : workers + 1
  const state = reactive<LiveState>({
    phase: 'settling',
    isolated: false,
    cores,
    maxCores: Math.max(machine, cores),
    mode: { cores, workers: cores - 1, reason: null },
    status: 'Setting up the page…',
    error: '',
    timing: null,
    progress: null,
    totals: null,
    note: 'Choose the scene, then Run: the mesh and the simulation run in your browser.',
  })
  const source = shallowRef<LiveSource>()
  const liveRun: LiveRun = {
    inputs: null,
    frame: null,
    done: false,
    mode: null,
    stats: null,
    memory: null,
  }
  let run: Run | null = null
  let worker: Worker | null = null
  let assets: Promise<Modules> | null = null
  let library: Promise<Voxstrata> | null = null
  let disposed = false

  void settleIsolation(new URL('coi.js', base), skipIsolation).then((isolated) => {
    if (disposed) return
    state.isolated = isolated
    if (!isolated) state.cores = 1
    state.mode = planned(state.cores)
    state.phase = 'ready'
    state.status = 'Ready.'
  })

  function planned(n: number): LiveMode {
    if (!state.isolated) return { cores: 1, workers: 0, reason: NOT_ISOLATED }
    return { cores: n, workers: n - 1, reason: null }
  }

  /** The modules and the model, fetched and compiled once (again after a failure). */
  function loadAssets(): Promise<Modules> {
    assets ??= (async () => {
      const compile = async (name: string) =>
        WebAssembly.compile(await (await fetchOk(name)).arrayBuffer())
      const [voxstrata, compiler, mathlib, sbml] = await Promise.all([
        compile('voxstrata.wasm'),
        compile('compiler.wasm'),
        compile('mathlib.wasm'),
        fetchOk('spt_liver_cell.xml').then((r) => r.text()),
      ])
      return { voxstrata, compiler, mathlib, sbml }
    })()
    assets.catch(() => {
      assets = null
    })
    return assets
  }

  /** voxstrata.mjs of the bundle, for `lobuleScene`. */
  function loadLibrary(): Promise<Voxstrata> {
    const url = new URL('voxstrata.mjs', base).href
    library ??= (import(/* @vite-ignore */ url) as Promise<Voxstrata>).catch((error: unknown) => {
      library = null
      throw new Error(`voxstrata.mjs: ${String(error)}. ${NO_BUILD}`, { cause: error })
    })
    return library
  }

  async function fetchOk(name: string): Promise<Response> {
    const response = await fetch(new URL(name, base))
    if (!response.ok) {
      throw new Error(`${name}: ${String(response.status)} ${response.statusText}. ${NO_BUILD}`)
    }
    return response
  }

  function endWorker(): void {
    worker?.terminate()
    worker = null
  }

  function start(request: RunRequest): void {
    if (state.phase === 'settling' || RUNNING.includes(state.phase)) return
    stop(false)
    const current: Run = {
      active: true,
      worker: null,
      abort: new AbortController(),
      source: null,
      minutes: request.minutes,
      unit: null,
      total: 0,
      fieldIds: [],
      dimension: 2,
      time: null,
    }
    run = current
    liveRun.inputs = null
    liveRun.frame = null
    liveRun.done = false
    liveRun.mode = null
    liveRun.stats = null
    liveRun.memory = null
    state.error = ''
    state.timing = null
    state.totals = null
    state.progress = null
    state.mode = planned(request.cores)
    state.phase = 'loading'
    state.status = 'Loading voxstrata…'
    const what = isSlab(request.scene) ? 'slab' : 'lobule'
    if (!source.value) state.note = `The ${what} is meshed and set up in your browser…`
    const kernelWorkers = state.isolated ? request.cores - 1 : 0
    Promise.all([loadAssets(), loadLibrary()])
      .then(([modules, voxstrata]) => {
        if (run !== current || !current.active) return
        const scene = isSlab(request.scene)
          ? SLABS[request.scene].scene
          : voxstrata.lobuleScene(request.lobule, TAGS)
        const study = demoStudy(request.minutes)
        liveRun.inputs = { scene, study }
        state.phase = 'meshing'
        state.status = `Meshing the ${what} and setting up the simulation…`
        worker ??= new Worker(new URL('worker.mjs', base), { type: 'module' })
        const w = worker
        current.worker = w
        const onError = (message: string) => {
          if (run !== current || !current.active) return
          endWorker()
          fail(current, message)
        }
        const options = {
          study: STUDY_NAMES[request.scene],
          signal: current.abort.signal,
          onError,
        }
        createLiveSource(w, options).then(
          (opened) => {
            if (run !== current || !current.active) {
              opened.close()
              return
            }
            current.source = opened
            source.value = opened
          },
          (error: unknown) => {
            // the worker's own errors arrive as messages; the budget is the source's
            if (!(error instanceof LiveBudgetError) || run !== current || !current.active) return
            endWorker()
            fail(current, error.message)
          },
        )
        w.onmessage = ({ data }: MessageEvent<LiveMessage>) => {
          receive(current, data)
        }
        w.onerror = (event) => {
          event.preventDefault()
          endWorker()
          fail(current, event.message || 'the worker failed')
        }
        w.postMessage({ ...modules, scene, study, workers: kernelWorkers })
      })
      .catch((error: unknown) => {
        fail(current, error instanceof Error ? error.message : String(error))
      })
  }

  function receive(current: Run, data: LiveMessage): void {
    if (run !== current || !current.active) return
    if (data.type !== 'error') {
      state.mode = data.mode
      liveRun.mode = data.mode
      if (data.type === 'mesh' && data.mode.detail) {
        console.warn(`lobule demo: ${String(data.mode.reason)}: ${data.mode.detail}`)
      }
    }
    if (data.type === 'frame' || data.type === 'done') {
      liveRun.stats = data.stats
      liveRun.memory = data.memory
    }
    if (data.type === 'mesh') {
      current.unit = timeUnit(data.times)
      current.total = data.times.length
      current.fieldIds = data.meta.fields.map((f) => f.id)
      current.dimension = data.dimension
      state.phase = 'running'
      state.progress = { done: 0, total: current.total }
      state.status = `Meshed in ${data.seconds.toFixed(1)} s: ${meshed(data)}. Running…`
    } else if (data.type === 'frame') {
      current.time = data.time
      let squares = 0
      for (const v of data.fields.S ?? []) squares += v * v
      liveRun.frame = {
        index: data.index,
        time: data.time,
        l2: data.summary.fields.S?.l2_norm.at(-1) ?? NaN,
        squares,
      }
      state.progress = { done: data.index + 1, total: current.total }
      state.totals = totals(current.fieldIds, data.summary, current.dimension)
      state.timing = {
        cells: data.summary.phases.cells ?? 0,
        transport: data.summary.phases.transport ?? 0,
        total: data.seconds,
      }
    } else if (data.type === 'done') {
      current.active = false
      current.worker = null
      liveRun.done = true
      state.phase = 'done'
      if (state.timing) state.timing = { ...state.timing, total: data.seconds }
      const seconds = formatNumber(data.seconds)
      state.status = `Done: ${String(current.minutes)} min simulated in ${seconds} s.`
    } else {
      fail(current, data.message)
    }
  }

  /** Ends `current` with `message`; the worker stays for the next run (it reported the error). */
  function fail(current: Run, message: string): void {
    if (run !== current || !current.active) return
    current.active = false
    current.worker = null
    current.abort.abort()
    current.source?.close()
    state.phase = 'failed'
    state.status = 'The run failed.'
    state.error = sentence(message)
    if (!current.source) {
      source.value = undefined
      state.note = 'Nothing to draw: the run failed, see the message in the panel.'
    }
  }

  /** Stops the run, also while voxstrata loads (if `say`, telling where). */
  function stop(say = true): void {
    const current = run
    if (!current?.active) return
    current.active = false
    const loading = !current.worker
    current.abort.abort()
    current.source?.close()
    // terminating the simulation worker ends its kernel workers too
    if (current.worker) endWorker()
    current.worker = null
    state.phase = 'stopped'
    if (!say) return
    if (current.time !== null && current.unit) {
      state.status = `Stopped at t = ${formatTime(current.time, current.unit)}.`
    } else {
      state.status = loading
        ? 'Stopped while loading voxstrata.'
        : 'Stopped before the first output time.'
      if (!current.source) {
        state.progress = null
        if (!source.value)
          state.note = 'Stopped before the first output time: press Run for a new run.'
      }
    }
  }

  function plan(n: number): void {
    if (state.phase === 'settling' || RUNNING.includes(state.phase)) return
    state.mode = planned(n)
  }

  function dispose(): void {
    disposed = true
    stop(false)
    endWorker()
  }

  return { state, source, liveRun, start, stop, plan, dispose }
}

/** The mesh of a run: its elements and its quality, "3 512 triangles, min angle 24.1°". */
function meshed({ dimension, cells, quality }: MeshMessage): string {
  const elements = grouped(cells.length / (dimension + 1))
  if (dimension === 2) {
    return `${elements} triangles, min angle ${number(quality.min_angle_deg).toFixed(1)}°`
  }
  const dihedral = number(quality.min_dihedral_deg).toFixed(1)
  return `${elements} tetrahedra, min dihedral angle ${dihedral}°`
}

/** A number of the quality report, NaN for anything else. */
function number(value: unknown): number {
  return typeof value === 'number' ? value : NaN
}

/** What a copy of the site without the bundle lacks. */
const NO_BUILD =
  'This copy of the site has no browser build: scripts/wasm/build.sh --browser, then ' +
  'scripts/wasm/bundle.sh into the site.'

/** A message as a sentence. */
function sentence(message: string): string {
  const text = message.charAt(0).toUpperCase() + message.slice(1)
  return /[.!?]$/.test(text) ? text : `${text}.`
}
