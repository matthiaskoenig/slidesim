// What the voxel viewer knows of a result/3 store before it reads a voxel
// (docs/methods/voxel/store.md): the grid, the output times, and per image (a field over time
// or a fixed property) its levels with their shapes and value ranges, all from the root's
// attributes and each level's `zarr.json`; with them the record of the run (the root's
// `slidesim.provenance`) and each image's description (its group's `slidesim`), where the store
// has them (a store written before them has neither).

/** The voxel grid: its corner, the edge of a voxel, the voxels along x, y and z. */
export interface VoxelGrid {
  minUm: [number, number, number]
  voxelUm: number
  dims: [number, number, number]
}

/** One level of an image's pyramid. */
export interface VoxelLevel {
  level: number
  /** The array's shape: `[T, z, y, x]` for a field, `[z, y, x]` for a property. */
  shape: number[]
  /** The edge of a voxel of this level, um. */
  scaleUm: number
  /**
   * The value range: per output time for a field (`null` where the level is not written at that
   * time, or holds no finite value), one entry for a property.
   */
  ranges: ([number, number] | null)[]
}

/** A field (`fields/<name>`, over time) or a property (`properties/<name>`, fixed). */
export interface VoxelImage {
  name: string
  kind: 'field' | 'property'
  levels: VoxelLevel[]
  units?: string
  /** What the image is and how its values come about; undefined where the store has none. */
  info?: ImageInfo
}

export interface VoxelMeta {
  /** Where the store is: its URL, or the name of its local folder. */
  href: string
  grid: VoxelGrid
  times: number[]
  fields: VoxelImage[]
  properties: VoxelImage[]
  /** The level of `mri` that is the MRI volume, `null` without MRI. */
  mriLevel: number | null
  /** The record of the run; undefined where the store has none. */
  provenance?: Provenance
}

// The record of a run and the description of an image as the engine writes them
// (crates/contracts/src/result3.rs; schemas/result-3.schema.json, schemas/image-info.schema.json):
// the keys are its serde names.

/** The record of a run (`slidesim.provenance`). */
export interface Provenance {
  simulation: SimulationRecord
  engine: EngineRecord
  voxels: VoxelsRecord
  composition: CompositionRecord
  /** The study as the run loaded it, its defaults filled in: a JSON object. */
  settings: Record<string, unknown>
  run: RunRecord
  /** `null` while the run has not ended. */
  runtimes: RuntimesRecord | null
  infrastructure: InfrastructureRecord
}

export interface SimulationRecord {
  study: InputFile
  scene: InputFile
  vessels: InputFile
  cell_model: InputFile | null
}

/** An input file of a run. */
export interface InputFile {
  /** The file name, without its directory. */
  name: string
  sha256: string
  bytes: number
  /** The path of its copy under `inputs/` of the store; `null` where it is not stored. */
  stored: string | null
}

export interface EngineRecord {
  version: string
  commit: string | null
  dirty: boolean | null
  profile: string
  rustc: string
  cuda: boolean
}

export interface VoxelsRecord {
  min_um: [number, number, number]
  voxel_um: number
  dims: [number, number, number]
  /** The voxels along x, y and z of each level, level 0 first. */
  levels: [number, number, number][]
  voxels: number
}

/** What the grid is made of; the maps by the letter of a vessel tree. */
export interface CompositionRecord {
  tissue_voxels: number
  tissue_um3: number
  blood_um3: number
  bile_um3: number | null
  lumen_um3: Record<string, number>
  pieces: Record<string, number>
  terminals: Record<string, number>
  roots: Record<string, number>
  bead_voxels: number
  secreting_voxels: number | null
}

export interface RunRecord {
  /** UTC, RFC 3339. */
  started_utc: string
  ended_utc: string | null
  command: string[]
  threads: number
  ranks: number
  device_requested: 'auto' | 'cpu' | 'cuda'
  device_used: 'cpu' | 'cuda'
  precision_requested: 'single' | 'double'
  precision_used: 'single' | 'double'
}

export interface RuntimesRecord {
  /** The wall time of each phase, s. */
  phases: Record<string, number>
  fields: FieldRuntime[]
  host_peak_bytes: number | null
  device_peak_bytes: number[]
}

export interface FieldRuntime {
  field: string
  plan_s: number
  steps_s: number
  output_s: number
}

export interface InfrastructureRecord {
  host: string
  os: string
  kernel: string
  cpu: string
  cores: number
  memory_bytes: number
  devices: DeviceRecord[]
}

export interface DeviceRecord {
  index: number
  name: string
  compute_capability: [number, number]
  memory_bytes: number
  driver: string
  cuda_runtime: string | null
  nvrtc: string | null
}

/** The description of an image (its group's `slidesim`). */
export interface ImageInfo {
  long_name: string
  /** Empty for a unitless quantity. */
  units: string
  kind: 'field' | 'cell_state' | 'observation' | 'property'
  description: string
  derivation: Derivation
}

export interface Derivation {
  method: string
  inputs: DerivationInput[]
  parameters: Parameter[]
  /** The level the values are made at; `null` for level 0. */
  level: number | null
}

export interface DerivationInput {
  name: string
  compartment: string | null
  role: string
}

export interface Parameter {
  name: string
  value: number
  /** Empty for a unitless value. */
  units: string
  /** `null` where the value is a choice of the model. */
  source: Source | null
}

export interface Source {
  citation: string
  doi: string | null
}

/** The edge of a brick: the chunks of every level are 64^3 voxels (at one time). */
export const BRICK = 64

/** The image `name` of the store, field or property; undefined where it has none. */
export function imageOf(meta: VoxelMeta, name: string): VoxelImage | undefined {
  return meta.fields.find((f) => f.name === name) ?? meta.properties.find((p) => p.name === name)
}

/** The voxels of a level along x, y and z. */
export function levelDims(level: VoxelLevel): [number, number, number] {
  const s = level.shape
  const n = s.length
  return [s[n - 1] ?? 0, s[n - 2] ?? 0, s[n - 3] ?? 0]
}

/** The bricks of a level along x, y and z. */
export function levelBricks(level: VoxelLevel): [number, number, number] {
  const [x, y, z] = levelDims(level)
  return [Math.ceil(x / BRICK), Math.ceil(y / BRICK), Math.ceil(z / BRICK)]
}

/** Whether `level` of `image` holds data at output time `t` (a property: always). */
export function heldAt(image: VoxelImage, level: number, t: number): boolean {
  const l = image.levels[level]
  if (l === undefined) return false
  return image.kind === 'property' || l.ranges[t] != null
}

function isTriple(v: unknown): v is [number, number, number] {
  return Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number')
}

function isRange(v: unknown): v is [number, number] {
  return Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === 'number')
}

/** The root's attributes `slidesim` checked; throws naming what is wrong. */
export function rootMeta(
  attrs: Record<string, unknown>,
  error: (message: string) => Error,
): {
  grid: VoxelGrid
  times: number[]
  fields: string[]
  properties: string[]
  mriLevel: number | null
  provenance: Provenance | undefined
} {
  const s = attrs.slidesim as Record<string, unknown> | undefined
  const contract = s?.contract
  if (contract !== 'result/3') {
    throw error(
      `not a result/3 store of the voxel engine (contract ${JSON.stringify(contract ?? attrs.version ?? null)})`,
    )
  }
  const g = s?.grid as Record<string, unknown> | undefined
  const minUm = g?.min_um
  const voxelUm = g?.voxel_um
  const dims = g?.dims
  if (!isTriple(minUm) || typeof voxelUm !== 'number' || !isTriple(dims)) {
    throw error('the root attribute slidesim.grid lacks min_um, voxel_um or dims')
  }
  const names = (key: string): string[] => {
    const v = s?.[key]
    if (!Array.isArray(v) || !v.every((x): x is string => typeof x === 'string')) {
      throw error(`the root attribute slidesim.${key} is not a list of names`)
    }
    return v
  }
  const times = s?.times
  if (!Array.isArray(times) || !times.every((t): t is number => typeof t === 'number')) {
    throw error('the root attribute slidesim.times is not a list of numbers')
  }
  const mri = s?.mri_level
  return {
    grid: { minUm, voxelUm, dims },
    times,
    fields: names('fields'),
    properties: names('properties'),
    mriLevel: typeof mri === 'number' ? mri : null,
    provenance: provenanceOf(s?.provenance),
  }
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

/**
 * The record of a run from the root's `slidesim.provenance`: undefined where the store has none
 * (written before the engine recorded its runs) or it lacks a section.
 */
export function provenanceOf(v: unknown): Provenance | undefined {
  if (!isObject(v)) return undefined
  const sections = ['simulation', 'engine', 'voxels', 'composition', 'settings', 'run']
  const whole =
    sections.every((key) => isObject(v[key])) &&
    isObject(v.infrastructure) &&
    (v.runtimes === null || isObject(v.runtimes))
  return whole ? (v as unknown as Provenance) : undefined
}

/**
 * The description of an image from its group's `slidesim`: undefined where the store has none
 * (written before the engine described its images) or it lacks a part.
 */
export function imageInfoOf(v: unknown): ImageInfo | undefined {
  if (!isObject(v)) return undefined
  const d = v.derivation
  const whole =
    typeof v.long_name === 'string' &&
    typeof v.units === 'string' &&
    typeof v.kind === 'string' &&
    typeof v.description === 'string' &&
    isObject(d) &&
    typeof d.method === 'string' &&
    Array.isArray(d.inputs) &&
    Array.isArray(d.parameters)
  return whole ? (v as unknown as ImageInfo) : undefined
}

/** A level from its array's metadata (`shape`, attributes `range`, `units`). */
export function levelMeta(
  kind: 'field' | 'property',
  level: number,
  scaleUm: number,
  shape: number[],
  attrs: Record<string, unknown>,
  times: number,
): VoxelLevel {
  const range = attrs.range
  let ranges: ([number, number] | null)[]
  if (kind === 'property') {
    ranges = [isRange(range) ? range : null]
  } else {
    ranges = Array.isArray(range)
      ? Array.from({ length: times }, (_, t) => {
          const r: unknown = range[t]
          return isRange(r) ? r : null
        })
      : Array.from({ length: times }, () => null)
  }
  return { level, shape, scaleUm, ranges }
}
