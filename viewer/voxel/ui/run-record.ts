// The record of a run of the voxel engine (`voxstrata.provenance`, docs/methods/voxel/store.md) in
// words, as the About panel (AboutRun.vue) shows it: per section its facts, each a label and a
// value with its units; the inputs, the vessel trees, the phases and the fields as table rows.
import { formatDuration } from '../../src/ui/run-info'
import { formatNumber, grouped } from '../../src/ui/format'
import type {
  CompositionRecord,
  EngineRecord,
  InfrastructureRecord,
  InputFile,
  RunRecord,
  RuntimesRecord,
  SimulationRecord,
  VoxelsRecord,
} from '../store/meta'

/** A fact of the record: its label, its value in words and, where it helps, more in a tooltip. */
export interface Fact {
  label: string
  value: string
  title?: string
}

/** An input of the run: what it is to the run, the file, its size and digest, and its copy. */
export interface InputRow {
  role: string
  file: InputFile
  size: string
}

/** A vessel tree the run simulates: its letter, pieces, terminals, roots and lumen volume. */
export interface TreeRow {
  tree: string
  pieces: string
  terminals: string
  roots: string
  lumen: string
}

/** A phase of the run: its name, its wall time in words and its share of the run's. */
export interface PhaseRow {
  name: string
  time: string
  share: number
}

const TIMES = '\u00d7'
const NBSP = '\u00a0'

/** The phases in the order a run runs them; others after them, by name. */
const PHASES = ['setup', 'perfusion', 'bile', 'transport', 'cells', 'observation', 'output']

/** The IEC units of bytes, a factor of 1024 apart. */
const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB']

/** `bytes` to 3 significant digits in the IEC unit which puts them below 1024: `157 MiB`. */
export function formatBytes(bytes: number): string {
  let k = 0
  let v = bytes
  while (k < BYTE_UNITS.length - 1 && Number(Math.abs(v).toPrecision(3)) >= 1024) {
    v /= 1024
    k++
  }
  return `${k === 0 ? grouped(v) : formatNumber(v)}${NBSP}${BYTE_UNITS[k] ?? ''}`
}

/** The SI prefixes of the litre from femto (1 fL = 1 µm³) up, a factor of 1000 apart. */
const LITRE_PREFIXES = ['f', 'p', 'n', 'µ', 'm', '']

/**
 * A volume of `um3` µm³ in litres, to 3 significant digits with the SI prefix from fL (µm³) up
 * to L which puts them between 1 and 999: `188 mL`, `12.9 µL`.
 */
export function formatVolume(um3: number): string {
  let k = 0
  let v = um3
  while (k < LITRE_PREFIXES.length - 1 && Number(Math.abs(v).toPrecision(3)) >= 1000) {
    v /= 1000
    k++
  }
  return `${formatNumber(v)}${NBSP}${LITRE_PREFIXES[k] ?? ''}L`
}

/** A share of a whole as a percentage, to 3 significant digits: `15.0 %`. */
export function formatShare(part: number, whole: number): string {
  return whole > 0 ? `${formatNumber((100 * part) / whole)}${NBSP}%` : ''
}

/** A UTC time of the record (`2026-12-09T13:57:32Z`) as `2026-12-09 13:57:32 UTC`. */
export function formatUtc(text: string): string {
  const m = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)(?:\.\d+)?Z$/.exec(text)
  return m ? `${m[1] ?? ''} ${m[2] ?? ''} UTC` : text
}

/** A length of the grid to 3 significant digits without trailing zeros: `20`, `0.5`. */
function plain(v: number): string {
  return formatNumber(v)
    .replace(/(\.\d*?)0+(?=e|$)/, '$1')
    .replace(/\.(?=e|$)/, '')
}

/** Voxels along x, y and z: `100 × 100 × 20`. */
function triple(v: readonly number[]): string {
  return v.map((n) => grouped(n)).join(` ${TIMES} `)
}

/** The inputs of the run, the study first, the cell model last where the run has one. */
export function inputRows(s: SimulationRecord): InputRow[] {
  const rows: [string, InputFile | null][] = [
    ['Study', s.study],
    ['Scene', s.scene],
    ['Vessel set', s.vessels],
    ['Cell model', s.cell_model],
  ]
  return rows
    .filter((r): r is [string, InputFile] => r[1] !== null)
    .map(([role, file]) => ({ role, file, size: formatBytes(file.bytes) }))
}

/** The engine: its version, its commit (and whether the source had changes), build and CUDA. */
export function engineFacts(e: EngineRecord): Fact[] {
  const commit: Fact =
    e.commit === null
      ? { label: 'Commit', value: 'unknown' }
      : {
          label: 'Commit',
          value: `${e.commit.slice(0, 12)}${e.dirty === true ? ', with changes beyond it' : ''}`,
          title: e.commit,
        }
  return [
    { label: 'Version', value: e.version },
    commit,
    { label: 'Build', value: e.profile },
    { label: 'Compiler', value: e.rustc },
    { label: 'CUDA', value: e.cuda ? 'built with CUDA' : 'built without CUDA' },
  ]
}

/** The grid: its voxels, their edge, its corner and extent, its levels. */
export function voxelFacts(v: VoxelsRecord): Fact[] {
  const extent = v.dims.map((d) => plain((d * v.voxel_um) / 1000))
  return [
    { label: 'Voxels', value: `${grouped(v.voxels)} (${triple(v.dims)})` },
    { label: 'Voxel edge', value: `${plain(v.voxel_um)}${NBSP}µm` },
    { label: 'Extent', value: `${extent.join(` ${TIMES} `)}${NBSP}mm` },
    {
      label: 'Corner',
      value: `${v.min_um.map((c) => plain(c)).join(', ')}${NBSP}µm`,
    },
    ...v.levels.map((dims, level) => ({
      label: `Level ${String(level)}`,
      value: `${triple(dims)}, ${plain(v.voxel_um * 2 ** level)}${NBSP}µm voxels`,
    })),
  ]
}

/** What the grid is made of: the tissue, its blood and bile, the beads and the secreting voxels. */
export function compositionFacts(c: CompositionRecord, voxels: VoxelsRecord | undefined): Fact[] {
  const share = voxels ? ` (${formatShare(c.tissue_voxels, voxels.voxels)})` : ''
  const facts: Fact[] = [
    {
      label: 'Tissue',
      value: `${grouped(c.tissue_voxels)} voxels${share}`,
    },
    { label: 'Tissue volume', value: formatVolume(c.tissue_um3) },
    {
      label: 'Blood volume',
      value: `${formatVolume(c.blood_um3)} (${formatShare(c.blood_um3, c.tissue_um3)} of the tissue)`,
    },
  ]
  if (c.bile_um3 !== null) {
    facts.push({
      label: 'Bile volume',
      value: `${formatVolume(c.bile_um3)} (${formatShare(c.bile_um3, c.tissue_um3)} of the tissue)`,
    })
  }
  if (c.secreting_voxels !== null) {
    facts.push({ label: 'Secreting voxels', value: grouped(c.secreting_voxels) })
  }
  if (c.held_voxels > 0 || Object.keys(c.pieces).length === 0) {
    facts.push({ label: 'Held voxels', value: grouped(c.held_voxels) })
  }
  return facts
}

/** The vessel trees the run simulates, by their letters (none with beads). */
export function treeRows(c: CompositionRecord): TreeRow[] {
  return Object.keys(c.pieces)
    .sort()
    .map((tree) => ({
      tree,
      pieces: grouped(c.pieces[tree] ?? 0),
      terminals: grouped(c.terminals[tree] ?? 0),
      roots: grouped(c.roots[tree] ?? 0),
      lumen: formatVolume(c.lumen_um3[tree] ?? 0),
    }))
}

/** The device or the precision used, and the one asked for where it differs. */
function choice(used: string, asked: string): string {
  return used === asked ? used : `${used} (asked for ${asked})`
}

const DEVICES: Record<string, string> = { auto: 'auto', cpu: 'CPU', cuda: 'CUDA' }

/** The run: when, how long, how started, on how many threads and processes, the device. */
export function runFacts(r: RunRecord, runtimes: RuntimesRecord | null | undefined): Fact[] {
  const facts: Fact[] = [
    { label: 'Started', value: formatUtc(r.started_utc) },
    { label: 'Ended', value: r.ended_utc ? formatUtc(r.ended_utc) : 'not yet' },
  ]
  const total = runtimes?.phases.total
  const seconds =
    total ??
    (r.ended_utc ? (Date.parse(r.ended_utc) - Date.parse(r.started_utc)) / 1000 : Number.NaN)
  if (Number.isFinite(seconds)) facts.push({ label: 'Wall time', value: formatDuration(seconds) })
  facts.push(
    { label: 'Threads', value: String(r.threads) },
    { label: 'Processes', value: String(r.ranks) },
    {
      label: 'Device',
      value: choice(
        DEVICES[r.device_used] ?? r.device_used,
        DEVICES[r.device_requested] ?? r.device_requested,
      ),
    },
    { label: 'Precision', value: choice(r.precision_used, r.precision_requested) },
  )
  return facts
}

/** The arguments of the command line as a shell would take them: one with a space quoted. */
export function commandArgs(r: RunRecord): string[] {
  return r.command.map((a) => (/^[\w@%+=:,./-]+$/.test(a) ? a : `'${a.replace(/'/g, `'\\''`)}'`))
}

/** The phases of the run with their wall times and shares of the whole run, in their order. */
export function phaseRows(r: RuntimesRecord): PhaseRow[] {
  const phases = r.phases
  const names = Object.keys(phases)
    .filter((n) => n !== 'total')
    .sort((a, b) => {
      const [i, j] = [PHASES.indexOf(a), PHASES.indexOf(b)]
      const order = (i < 0 ? PHASES.length : i) - (j < 0 ? PHASES.length : j)
      return order !== 0 ? order : a.localeCompare(b)
    })
  const whole = phases.total ?? names.reduce((sum, n) => sum + (phases[n] ?? 0), 0)
  return names.map((name) => {
    const seconds = phases[name] ?? 0
    return { name, time: formatDuration(seconds), share: whole > 0 ? seconds / whole : 0 }
  })
}

/** The memory the run held at its peak: the host's and each device's. */
export function memoryFacts(r: RuntimesRecord): Fact[] {
  const facts: Fact[] = []
  if (r.host_peak_bytes !== null) {
    facts.push({ label: 'Host memory', value: `${formatBytes(r.host_peak_bytes)} at its peak` })
  }
  r.device_peak_bytes.forEach((bytes, k) => {
    facts.push({ label: `GPU ${String(k)} memory`, value: `${formatBytes(bytes)} at its peak` })
  })
  return facts
}

/**
 * The machine: its host, system, CPU and memory, and each GPU the run used, by its index in the
 * run's process and the physical card's PCI bus id and UUID, with its software.
 */
export function infrastructureFacts(m: InfrastructureRecord): Fact[] {
  return [
    { label: 'Host', value: m.host },
    { label: 'System', value: m.os },
    { label: 'Kernel', value: m.kernel },
    { label: 'CPU', value: `${m.cpu}, ${String(m.cores)} logical CPUs` },
    { label: 'Memory', value: formatBytes(m.memory_bytes) },
    ...m.devices.flatMap((d) => [
      {
        label: `GPU ${String(d.index)}`,
        value:
          `${d.name}, ${formatBytes(d.memory_bytes)}, ` +
          `compute capability ${d.compute_capability.join('.')}`,
      },
      // the physical card: the index is the process's (CUDA_VISIBLE_DEVICES renumbers the cards)
      ...(d.pci_bus_id ? [{ label: 'PCI bus', value: d.pci_bus_id }] : []),
      ...(d.uuid ? [{ label: 'UUID', value: d.uuid }] : []),
      {
        label: 'Driver',
        value:
          `${d.driver}, CUDA runtime ${d.cuda_runtime ?? 'none'}, ` +
          `NVRTC ${d.nvrtc ?? 'unknown'}`,
      },
    ]),
  ]
}
