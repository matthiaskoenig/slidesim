// What the voxel viewer knows of a result/5 store before it reads a voxel
// (docs/methods/voxel/store.md): the grid, the output times, and per image (a field over time
// or a fixed property) its levels with their shapes and value ranges, all from the root's
// attributes and each level's `zarr.json`; with them the record of the run (the root's
// `voxstrata.provenance`) and each image's description (its group's `voxstrata`), where the store
// has them (a store written before them has neither).

import { preVoxstrataContract, PRE_VOXSTRATA_REFUSED } from '../../src/source/location'

/** The voxel grid: its corner, the edge of a voxel, the voxels along x, y and z. */
export interface VoxelGrid {
  minUm: [number, number, number]
  voxelUm: number
  dims: [number, number, number]
}

/**
 * The axis along which `grid` is one voxel thick (a 2D lobule's z), the last such where more are;
 * undefined for a grid of more than one layer along every axis. Every level of a flat grid is
 * flat along the same axis (a level halves the voxels, rounding up).
 */
export function flatAxis(grid: VoxelGrid): 0 | 1 | 2 | undefined {
  const axes = ([2, 1, 0] as const).filter((a) => grid.dims[a] === 1)
  return axes[0]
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
  /** Whether the store has the vessel trees (`vessels/`). */
  vessels: boolean
  /**
   * The record of the run, its sections as written; a section of a shape other than its contract's
   * is left out, the others kept. Undefined where the store has none.
   */
  provenance?: Partial<Provenance>
}

// The record of a run and the description of an image as the engine writes them
// (crates/contracts/src/result_voxel.rs; schemas/result-5.schema.json, schemas/image-info.schema.json):
// the keys are its serde names.

/** The record of a run (`voxstrata.provenance`). */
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
  /** `null` for a scene without a vessel set (ideal lobules). */
  vessels: InputFile | null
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
  held_voxels: number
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
  /** The device's ordinal in the run's process (`CUDA_VISIBLE_DEVICES` renumbers the cards). */
  index: number
  name: string
  compute_capability: [number, number]
  memory_bytes: number
  driver: string
  cuda_runtime: string | null
  nvrtc: string | null
  /**
   * The physical card's PCI bus id (`0000:41:00.0`) and UUID (`GPU-...`): null where the driver
   * cannot tell them, absent in a store written before they were recorded.
   */
  pci_bus_id?: string | null
  uuid?: string | null
}

/** The description of an image (its group's `voxstrata`). */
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

/** The root's attributes `voxstrata` checked; throws naming what is wrong. */
export function rootMeta(
  attrs: Record<string, unknown>,
  error: (message: string) => Error,
): {
  grid: VoxelGrid
  times: number[]
  fields: string[]
  properties: string[]
  mriLevel: number | null
  provenance: Partial<Provenance> | undefined
} {
  const before = preVoxstrataContract(attrs)
  if (before !== undefined) throw error(`${before}, ${PRE_VOXSTRATA_REFUSED}`)
  const s = attrs.voxstrata as Record<string, unknown> | undefined
  if (s === undefined) {
    throw error(
      `not a result/5 store of the voxel engine (the root has no attributes voxstrata, version ${JSON.stringify(attrs.version ?? null)})`,
    )
  }
  const contract = s.contract
  if (contract !== 'result/5') {
    throw error(
      `not a result/5 store of the voxel engine (contract ${JSON.stringify(contract ?? null)})`,
    )
  }
  const g = s.grid as Record<string, unknown> | undefined
  const minUm = g?.min_um
  const voxelUm = g?.voxel_um
  const dims = g?.dims
  if (!isTriple(minUm) || typeof voxelUm !== 'number' || !isTriple(dims)) {
    throw error('the root attribute voxstrata.grid lacks min_um, voxel_um or dims')
  }
  const names = (key: string): string[] => {
    const v = s[key]
    if (!Array.isArray(v) || !v.every((x): x is string => typeof x === 'string')) {
      throw error(`the root attribute voxstrata.${key} is not a list of names`)
    }
    return v
  }
  const times = s.times
  if (!Array.isArray(times) || !times.every((t): t is number => typeof t === 'number')) {
    throw error('the root attribute voxstrata.times is not a list of numbers')
  }
  const mri = s.mri_level
  return {
    grid: { minUm, voxelUm, dims },
    times,
    fields: names('fields'),
    properties: names('properties'),
    mriLevel: typeof mri === 'number' ? mri : null,
    provenance: provenanceOf(s.provenance),
  }
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

// The shapes of the record's sections and of an image's description, as their contracts have
// them: what a section of another shape (a damaged store, a writer of another version) is checked
// against before the viewer shows it.

/** Whether a value has a shape. */
type Shape = (v: unknown) => boolean

const str: Shape = (v) => typeof v === 'string'
const num: Shape = (v) => typeof v === 'number'
const bool: Shape = (v) => typeof v === 'boolean'
const nullable =
  (shape: Shape): Shape =>
  (v) =>
    v === null || shape(v)
/** A key its contract does not require (not in its schema's `required`): absent, or `shape`. */
const optional =
  (shape: Shape): Shape =>
  (v) =>
    v === undefined || shape(v)
const oneOf =
  (...values: string[]): Shape =>
  (v) =>
    typeof v === 'string' && values.includes(v)
const list =
  (shape: Shape): Shape =>
  (v) =>
    Array.isArray(v) && v.every(shape)
const tuple =
  (n: number, shape: Shape): Shape =>
  (v) =>
    Array.isArray(v) && v.length === n && v.every(shape)
/** An object of numbers by name (the vessel trees' maps, the phases). */
const numbers: Shape = (v) => isObject(v) && Object.values(v).every(num)
/** An object with at least the keys of `shapes`, each of its shape. */
const object =
  (shapes: Record<string, Shape>): Shape =>
  (v) =>
    isObject(v) && Object.entries(shapes).every(([key, shape]) => shape(v[key]))

const INPUT_FILE = object({ name: str, sha256: str, bytes: num, stored: nullable(str) })

/** The shape of each section of the record (`Provenance`). */
const SECTIONS: { [K in keyof Provenance]: Shape } = {
  simulation: object({
    study: INPUT_FILE,
    scene: INPUT_FILE,
    vessels: nullable(INPUT_FILE),
    cell_model: nullable(INPUT_FILE),
  }),
  engine: object({
    version: str,
    commit: nullable(str),
    dirty: nullable(bool),
    profile: str,
    rustc: str,
    cuda: bool,
  }),
  voxels: object({
    min_um: tuple(3, num),
    voxel_um: num,
    dims: tuple(3, num),
    levels: list(tuple(3, num)),
    voxels: num,
  }),
  composition: object({
    tissue_voxels: num,
    tissue_um3: num,
    blood_um3: num,
    bile_um3: nullable(num),
    lumen_um3: numbers,
    pieces: numbers,
    terminals: numbers,
    roots: numbers,
    held_voxels: num,
    secreting_voxels: nullable(num),
  }),
  settings: isObject,
  run: object({
    started_utc: str,
    ended_utc: nullable(str),
    command: list(str),
    threads: num,
    ranks: num,
    device_requested: oneOf('auto', 'cpu', 'cuda'),
    device_used: oneOf('cpu', 'cuda'),
    precision_requested: oneOf('single', 'double'),
    precision_used: oneOf('single', 'double'),
  }),
  runtimes: nullable(
    object({
      phases: numbers,
      fields: list(object({ field: str, plan_s: num, steps_s: num, output_s: num })),
      host_peak_bytes: nullable(num),
      device_peak_bytes: list(num),
    }),
  ),
  infrastructure: object({
    host: str,
    os: str,
    kernel: str,
    cpu: str,
    cores: num,
    memory_bytes: num,
    devices: list(
      object({
        index: num,
        name: str,
        compute_capability: tuple(2, num),
        memory_bytes: num,
        driver: str,
        cuda_runtime: nullable(str),
        nvrtc: nullable(str),
        pci_bus_id: optional(nullable(str)),
        uuid: optional(nullable(str)),
      }),
    ),
  }),
}

/** The shape of an image's description (`ImageInfo`). */
const IMAGE_INFO = object({
  long_name: str,
  units: str,
  kind: oneOf('field', 'cell_state', 'observation', 'property'),
  description: str,
  derivation: object({
    method: str,
    inputs: list(object({ name: str, compartment: nullable(str), role: str })),
    parameters: list(
      object({
        name: str,
        value: num,
        units: str,
        source: nullable(object({ citation: str, doi: nullable(str) })),
      }),
    ),
    level: nullable(num),
  }),
})

/**
 * The record of a run from the root's `voxstrata.provenance`, each section whose shape is its
 * contract's (a section of another shape is left out, so that it alone reads as not recorded);
 * undefined where the store has none (written before the engine recorded its runs).
 */
export function provenanceOf(v: unknown): Partial<Provenance> | undefined {
  if (!isObject(v)) return undefined
  const read: Partial<Record<keyof Provenance, unknown>> = {}
  for (const key of Object.keys(SECTIONS) as (keyof Provenance)[]) {
    if (SECTIONS[key](v[key])) read[key] = v[key]
  }
  // each section kept is of its contract's shape
  return read as Partial<Provenance>
}

/**
 * The description of an image from its group's `voxstrata`: undefined where the store has none
 * (written before the engine described its images) or its shape is not its contract's.
 */
export function imageInfoOf(v: unknown): ImageInfo | undefined {
  return IMAGE_INFO(v) ? (v as ImageInfo) : undefined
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
