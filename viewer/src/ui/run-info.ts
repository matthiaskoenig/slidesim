// The information of a run (`run`, schemas/result-4-run.schema.json) in words, as the About panel
// (RunAbout.vue) lists it: the study and the scene, the builds, the processes and threads, the
// solver's settings, when it ran, and the wall time of each phase.
import type { RunInfo } from '../source/types'
import { formatNumber } from './format'

const NBSP = '\u00a0'

/** A fact of the run: its label and its value in words. */
export interface RunFact {
  label: string
  value: string
}

/** A phase of the run: its name, its wall time (s) and its share of the longest phase. */
export interface PhaseRow {
  name: string
  seconds: number
  share: number
}

/** The phases in the order a step runs them; others after them, as the run has them. */
const PHASES = ['setup', 'pressure', 'transport', 'cells', 'exchange', 'output']

/** Where the number of threads came from, in words. */
const THREADS_FROM: Record<RunInfo['threads']['source'], string> = {
  cli: 'command line',
  env: 'environment',
  default: 'default',
}

/** A time span in words: s under a minute (3 digits), then min and s, from an hour h and min. */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return ''
  if (seconds < 59.995) return `${formatNumber(seconds, 3)}${NBSP}s`
  const whole = Math.round(seconds)
  const pad = (n: number) => String(n).padStart(2, '0')
  if (whole < 3600) return `${String(Math.floor(whole / 60))}${NBSP}min ${pad(whole % 60)}${NBSP}s`
  const minutes = Math.round(whole / 60)
  return `${String(Math.floor(minutes / 60))}${NBSP}h ${pad(minutes % 60)}${NBSP}min`
}

/** A UTC time of the run (`2026-12-03T08:00:00Z`) as `2026-12-03 08:00:00 UTC`. */
function utc(text: string): string {
  return /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(text)
    ? `${text.slice(0, 10)} ${text.slice(11, 19)} UTC`
    : text
}

/** The scene's mesh as it is made (`lobules`, `gmsh`), where the scene says. */
function meshFormat(scene: Record<string, unknown>): string | undefined {
  const mesh = scene.mesh
  if (typeof mesh !== 'object' || mesh === null) return undefined
  const format = (mesh as Record<string, unknown>).format
  return typeof format === 'string' ? format : undefined
}

/** The facts of `run`, whose scene is the file `sceneFile` (the root attribute `scene`). */
export function runFacts(run: RunInfo, sceneFile: string): RunFact[] {
  const format = meshFormat(run.scene)
  const dimension = run.scene.dimension
  const of = [format, typeof dimension === 'number' ? `${String(dimension)}D` : undefined]
    .filter((x) => x !== undefined)
    .join(', ')
  const commit = run.voxstrata.commit === 'unknown' ? '' : ` (${run.voxstrata.commit})`
  const facts: RunFact[] = [
    { label: 'Study', value: run.study_file },
    { label: 'Scene', value: of ? `${sceneFile} (${of})` : sceneFile },
    { label: 'voxstrata', value: `${run.voxstrata.version}${commit}` },
    { label: 'sbmlsim-core', value: run.sbmlsim_core },
    { label: 'Processes', value: String(run.processes) },
    {
      label: 'Threads',
      value: `${String(run.threads.count)} (${THREADS_FROM[run.threads.source]})`,
    },
    { label: 'Partition', value: run.partition.partitioner },
    {
      label: 'Linear solves',
      value: `relative tolerance ${run.solver.linear_rtol.toExponential()}`,
    },
    {
      label: 'PETSc options',
      value: run.petsc_options.length > 0 ? run.petsc_options.join(' ') : 'none',
    },
    { label: 'Started', value: utc(run.started) },
    { label: 'Finished', value: run.finished ? utc(run.finished) : 'not yet' },
  ]
  if (run.finished) {
    const seconds = (Date.parse(run.finished) - Date.parse(run.started)) / 1000
    if (Number.isFinite(seconds)) facts.push({ label: 'Wall time', value: formatDuration(seconds) })
  }
  return facts
}

/** The phases of the run with their wall times, in the order a step runs them. */
export function phaseRows(phases: Record<string, number>): PhaseRow[] {
  const names = Object.keys(phases).sort((a, b) => {
    const [i, j] = [PHASES.indexOf(a), PHASES.indexOf(b)]
    return (i < 0 ? PHASES.length : i) - (j < 0 ? PHASES.length : j)
  })
  const longest = Math.max(0, ...names.map((n) => phases[n] ?? 0))
  return names.map((name) => {
    const seconds = phases[name] ?? 0
    return { name, seconds, share: longest > 0 ? seconds / longest : 0 }
  })
}
