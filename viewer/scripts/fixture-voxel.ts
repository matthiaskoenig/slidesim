// Synthetic result/3 stores of the voxel engine for the voxel viewer's tests, in the layout the
// engine writes (docs/methods/voxel/store.md): the root's attributes `slidesim` (contract, grid,
// times, field and property names, mri_level), `fields/<name>` and `properties/<name>` as
// OME-Zarr 0.5 multiscale images (axes t, z, y, x and z, y, x; float32, NaN fill, zstd, each
// level's attribute `range`: per output time for a field, `null` where the level is not written),
// `vessels/` (start, end, radius, tree and per field the lumen concentration over time) and
// `totals/` (`time` and the time courses, named in the group's attribute `names`); where the
// caller gives them, the record of the run (the root's `slidesim.provenance`), each image's
// description (its group's `slidesim`) and the stored inputs (plain files under `inputs/`).
// `exampleProvenance`, `GED_INFO` and `MRI_INFO` are those of a run of the engine (the
// hepatobiliary trees study at 1000 um), abridged.
//
// The chunks are unsharded (zarrita writes no sharding); the engine's stores shard theirs, which
// zarrita reads the same way chunk by chunk. The values are the caller's (`value`), so a test knows
// what it should read; a chunk the caller skips (`chunk`) is absent, a level a field does not write
// at a time (`written`) has no chunks there and the range `null`.
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import * as zarr from 'zarrita'
import type { ImageInfo, Provenance } from '../voxel/store/meta'

export type Vec3 = [number, number, number]

export interface FieldFixture {
  name: string
  levels: number
  /** The value of voxel (`x`, `y`, `z`) of `level` at output time `t` (NaN: missing). */
  value: (level: number, t: number, x: number, y: number, z: number) => number
  /** Whether the chunk (`cx`, `cy`, `cz`) of `level` at `t` is written (default: all). */
  chunk?: (level: number, t: number, cx: number, cy: number, cz: number) => boolean
  /** Whether `level` is written at `t` (default: all). */
  written?: (level: number, t: number) => boolean
  units?: string
  /** The description of the image (its group's attribute `slidesim`). */
  info?: ImageInfo
}

export interface PropertyFixture {
  name: string
  levels: number
  value: (level: number, x: number, y: number, z: number) => number
  units?: string
  info?: ImageInfo
}

export interface VesselsFixture {
  start: number[]
  end: number[]
  radius: number[]
  tree: number[]
  trees: string[]
  /** Per field, the lumen concentration of piece `i` at output time `t`. */
  values?: Record<string, (t: number, i: number) => number>
}

export interface VoxelFixture {
  grid: { minUm: Vec3; voxelUm: number; dims: Vec3 }
  times: number[]
  fields: FieldFixture[]
  properties?: PropertyFixture[]
  vessels?: VesselsFixture
  /** `time` and the time courses by name, each with its units where `units` names them. */
  totals?: { time: number[]; series: Record<string, number[]>; units?: Record<string, string> }
  /** The edge of a chunk (default 64). */
  chunk?: number
  /** The contract in the root's attributes (default `result/3`). */
  contract?: string
  mriLevel?: number | null
  /** The record of the run (the root's `slidesim.provenance`). */
  provenance?: Provenance
  /** The stored inputs: their content by their path in the store (`inputs/<name>`). */
  inputs?: Record<string, string>
}

/** The voxels of `level` along each axis: level 0 the grid, each next halving, rounding up. */
export function levelDims(dims: Vec3, level: number): Vec3 {
  const f = 2 ** level
  return [Math.ceil(dims[0] / f), Math.ceil(dims[1] / f), Math.ceil(dims[2] / f)]
}

export interface FlatOptions {
  /** The voxels along x and y (default 16 x 16). */
  dims?: [number, number]
  /** The corner of the grid, um (default the origin). */
  minUm?: Vec3
  /** The edge of a voxel, um (default 10). */
  voxelUm?: number
  /** The output times, s (default 0, 60 and 120). */
  times?: number[]
  /** The levels of each image (default 2): a flat grid's stay one voxel thick. */
  levels?: number
}

/** The value of `flatFixture`'s field `ged` at voxel (`x`, `y`) of `level` at time index `t`. */
export const flatValue = (level: number, t: number, x: number, y: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y

/**
 * A flat store (one voxel along z), as the voxel engine writes a 2D lobule: the field `ged` of
 * `flatValue` and the property `zonation` (x over the grid's width), each over `levels` levels.
 */
export function flatFixture(options: FlatOptions = {}): VoxelFixture {
  const [nx, ny] = options.dims ?? [16, 16]
  const levels = options.levels ?? 2
  return {
    grid: { minUm: options.minUm ?? [0, 0, 0], voxelUm: options.voxelUm ?? 10, dims: [nx, ny, 1] },
    times: options.times ?? [0, 60, 120],
    fields: [{ name: 'ged', levels, value: (l, t, x, y) => flatValue(l, t, x, y), units: 'mM' }],
    properties: [{ name: 'zonation', levels, value: (l, x) => (x * 2 ** l) / nx }],
  }
}

const ZSTD = [
  { name: 'bytes', configuration: { endian: 'little' } },
  { name: 'zstd', configuration: { level: 3, checksum: false } },
]

function datasets(fixture: VoxelFixture, levels: number, time: boolean): unknown[] {
  const { minUm, voxelUm } = fixture.grid
  const step = fixture.times.length > 1 ? (fixture.times[1] ?? 0) - (fixture.times[0] ?? 0) : 1
  return Array.from({ length: levels }, (_, k) => {
    const s = voxelUm * 2 ** k
    const tr = [minUm[2] + s / 2, minUm[1] + s / 2, minUm[0] + s / 2]
    return {
      path: String(k),
      coordinateTransformations: [
        { type: 'scale', scale: time ? [step, s, s, s] : [s, s, s] },
        { type: 'translation', translation: time ? [0, ...tr] : tr },
      ],
    }
  })
}

function axes(time: boolean): unknown[] {
  const space = ['z', 'y', 'x'].map((name) => ({ name, type: 'space', unit: 'micrometer' }))
  return time ? [{ name: 't', type: 'time', unit: 'second' }, ...space] : space
}

/** The values of one chunk (z, y, x row-major) and their range over the finite ones. */
function chunkValues(
  dims: Vec3,
  edge: number,
  c: Vec3,
  value: (x: number, y: number, z: number) => number,
): { data: Float32Array; shape: Vec3; range: [number, number] | null } {
  const x0 = c[0] * edge
  const y0 = c[1] * edge
  const z0 = c[2] * edge
  const w = Math.min(edge, dims[0] - x0)
  const h = Math.min(edge, dims[1] - y0)
  const d = Math.min(edge, dims[2] - z0)
  const data = new Float32Array(w * h * d)
  let lo = Infinity
  let hi = -Infinity
  for (let k = 0; k < d; k++)
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const v = Math.fround(value(x0 + i, y0 + j, z0 + k))
        data[(k * h + j) * w + i] = v
        if (Number.isFinite(v)) {
          lo = Math.min(lo, v)
          hi = Math.max(hi, v)
        }
      }
  return { data, shape: [d, h, w], range: lo <= hi ? [lo, hi] : null }
}

function merge(a: [number, number] | null, b: [number, number] | null): [number, number] | null {
  if (a === null) return b
  if (b === null) return a
  return [Math.min(a[0], b[0]), Math.max(a[1], b[1])]
}

/** Writes the store `fixture` into the directory `dir` (created). */
export async function fixtureVoxel(dir: string, fixture: VoxelFixture): Promise<void> {
  await mkdir(dir, { recursive: true })
  const edge = fixture.chunk ?? 64
  const store = zarr.root(new FileSystemStore(dir))
  const { grid, times } = fixture
  await zarr.create(store, {
    attributes: {
      slidesim: {
        contract: fixture.contract ?? 'result/3',
        grid: { min_um: grid.minUm, voxel_um: grid.voxelUm, dims: grid.dims },
        times,
        fields: fixture.fields.map((f) => f.name),
        properties: (fixture.properties ?? []).map((p) => p.name),
        mri_level: fixture.mriLevel ?? null,
        ...(fixture.provenance ? { provenance: fixture.provenance } : {}),
      },
    },
  })
  for (const [path, content] of Object.entries(fixture.inputs ?? {})) {
    await mkdir(dirname(join(dir, path)), { recursive: true })
    await writeFile(join(dir, path), content)
  }
  await zarr.create(store.resolve('fields'))
  for (const field of fixture.fields) {
    const group = store.resolve(`fields/${field.name}`)
    await zarr.create(group, {
      attributes: {
        ome: {
          version: '0.5',
          multiscales: [
            { name: field.name, axes: axes(true), datasets: datasets(fixture, field.levels, true) },
          ],
        },
        ...(field.info ? { slidesim: field.info } : {}),
      },
    })
    for (let level = 0; level < field.levels; level++) {
      const dims = levelDims(grid.dims, level)
      const ranges: ([number, number] | null)[] = []
      const writes: { t: number; c: Vec3; data: Float32Array; shape: Vec3 }[] = []
      for (let t = 0; t < times.length; t++) {
        let range: [number, number] | null = null
        if (field.written?.(level, t) ?? true) {
          for (const c of chunksOf(dims, edge)) {
            if (!(field.chunk?.(level, t, ...c) ?? true)) continue
            const values = chunkValues(dims, edge, c, (x, y, z) => field.value(level, t, x, y, z))
            range = merge(range, values.range)
            writes.push({ t, c, data: values.data, shape: values.shape })
          }
        }
        ranges.push(range)
      }
      const array = await zarr.create(group.resolve(String(level)), {
        shape: [times.length, dims[2], dims[1], dims[0]],
        chunkShape: [1, edge, edge, edge],
        dtype: 'float32',
        codecs: ZSTD,
        fillValue: NaN,
        dimensionNames: ['t', 'z', 'y', 'x'],
        attributes: { range: ranges, ...(field.units ? { units: field.units } : {}) },
      })
      for (const { t, c, data, shape } of writes) {
        await zarr.set(array, [t, ...slices(c, edge, shape)], {
          data,
          shape,
          stride: [shape[1] * shape[2], shape[2], 1],
        })
      }
    }
  }
  await zarr.create(store.resolve('properties'))
  for (const property of fixture.properties ?? []) {
    const group = store.resolve(`properties/${property.name}`)
    await zarr.create(group, {
      attributes: {
        ome: {
          version: '0.5',
          multiscales: [
            {
              name: property.name,
              axes: axes(false),
              datasets: datasets(fixture, property.levels, false),
            },
          ],
        },
        ...(property.info ? { slidesim: property.info } : {}),
      },
    })
    for (let level = 0; level < property.levels; level++) {
      const dims = levelDims(grid.dims, level)
      let range: [number, number] | null = null
      const writes: { c: Vec3; data: Float32Array; shape: Vec3 }[] = []
      for (const c of chunksOf(dims, edge)) {
        const values = chunkValues(dims, edge, c, (x, y, z) => property.value(level, x, y, z))
        range = merge(range, values.range)
        writes.push({ c, data: values.data, shape: values.shape })
      }
      const array = await zarr.create(group.resolve(String(level)), {
        shape: [dims[2], dims[1], dims[0]],
        chunkShape: [edge, edge, edge],
        dtype: 'float32',
        codecs: ZSTD,
        fillValue: NaN,
        dimensionNames: ['z', 'y', 'x'],
        attributes: { range, ...(property.units ? { units: property.units } : {}) },
      })
      for (const { c, data, shape } of writes) {
        await zarr.set(array, slices(c, edge, shape), {
          data,
          shape,
          stride: [shape[1] * shape[2], shape[2], 1],
        })
      }
    }
  }
  if (fixture.vessels) await writeVessels(store, fixture)
  if (fixture.totals) await writeTotals(store, fixture.totals)
}

function slices(c: Vec3, edge: number, shape: Vec3): zarr.Slice[] {
  return [
    zarr.slice(c[2] * edge, c[2] * edge + shape[0]),
    zarr.slice(c[1] * edge, c[1] * edge + shape[1]),
    zarr.slice(c[0] * edge, c[0] * edge + shape[2]),
  ]
}

function* chunksOf(dims: Vec3, edge: number): Generator<Vec3> {
  const n = dims.map((d) => Math.ceil(d / edge)) as Vec3
  for (let cz = 0; cz < n[2]; cz++)
    for (let cy = 0; cy < n[1]; cy++) for (let cx = 0; cx < n[0]; cx++) yield [cx, cy, cz]
}

type Root = zarr.Location<FileSystemStore>

async function whole<D extends 'float64' | 'float32' | 'uint8'>(
  root: Root,
  path: string,
  dtype: D,
  shape: number[],
  data: zarr.TypedArray<D>,
  attributes: Record<string, unknown> = {},
): Promise<void> {
  const array = await zarr.create(root.resolve(path), {
    shape,
    chunkShape: shape.map((s) => Math.max(1, s)),
    dtype,
    codecs: ZSTD,
    attributes,
  })
  await zarr.set(array, null, {
    data,
    shape,
    stride: shape.map((_, i) => shape.slice(i + 1).reduce((a, b) => a * b, 1)),
  })
}

async function writeVessels(root: Root, fixture: VoxelFixture): Promise<void> {
  const v = fixture.vessels
  if (!v) return
  const n = v.radius.length
  await zarr.create(root.resolve('vessels'), { attributes: { trees: v.trees } })
  await whole(root, 'vessels/start', 'float64', [n, 3], Float64Array.from(v.start), { units: 'um' })
  await whole(root, 'vessels/end', 'float64', [n, 3], Float64Array.from(v.end), { units: 'um' })
  await whole(root, 'vessels/radius', 'float64', [n], Float64Array.from(v.radius), { units: 'um' })
  await whole(root, 'vessels/tree', 'uint8', [n], Uint8Array.from(v.tree))
  const T = fixture.times.length
  for (const [field, value] of Object.entries(v.values ?? {})) {
    const data = new Float32Array(T * n)
    for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) data[t * n + i] = value(t, i)
    await whole(root, `vessels/${field}`, 'float32', [T, n], data, { units: 'mM' })
  }
}

async function writeTotals(root: Root, totals: NonNullable<VoxelFixture['totals']>): Promise<void> {
  const names = Object.keys(totals.series)
  await zarr.create(root.resolve('totals'), { attributes: { names } })
  const n = totals.time.length
  await whole(root, 'totals/time', 'float64', [n], Float64Array.from(totals.time), { units: 's' })
  for (const name of names) {
    await whole(
      root,
      `totals/${name}`,
      'float64',
      [n],
      Float64Array.from(totals.series[name] ?? []),
      ...(totals.units?.[name] !== undefined ? [{ units: totals.units[name] }] : []),
    )
  }
}

/** The citation of gadoxetate's r1 in rat blood and bile (crates/voxel/src/provenance/images.rs). */
const ZIEMIAN_2021 = {
  citation:
    'Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo gadoxetate ' +
    'relaxivities in rat liver tissue and blood at five magnetic field strengths from 1.41 to ' +
    '7 T. NMR Biomed 34(1):e4401, Table 2',
  doi: '10.1002/nbm.4401',
}

const THE_STUDY = { citation: 'the study', doi: null }

/** The default of the study contract `what` is (crates/voxel/src/provenance/images.rs). */
function contractDefault(what: string): { citation: string; doi: null } {
  return { citation: `the default of slidesim's study contract: ${what}`, doi: null }
}

/**
 * The record of a run of the engine on the grid `grid` (its `voxels`; the rest as a run of the
 * hepatobiliary trees study at 1000 um on the CPU recorded it).
 */
export function exampleProvenance(grid: VoxelFixture['grid']): Provenance {
  const { minUm, voxelUm, dims } = grid
  return {
    simulation: {
      study: {
        name: 'voxel.study.json',
        sha256: 'd361c8f80f676f89c1f330052c8a10793f7e2cf92468c68baef812719b103e78',
        bytes: 1938,
        stored: 'inputs/voxel.study.json',
      },
      scene: {
        name: 'voxel.scene.json',
        sha256: '7079806e65ed5813534e556be4f7a379ddbc45be99794170f0a2356ce4476aa4',
        bytes: 315,
        stored: 'inputs/voxel.scene.json',
      },
      vessels: {
        name: 'Rectangle_quad_10',
        sha256: '53784371515527e79970a83e129612ae8e065cce2c66e41787fc46d3d05975de',
        bytes: 60042,
        stored: null,
      },
      cell_model: {
        name: 'gdeobdtpa_liver_bile.xml',
        sha256: '21abc2a125b748f99249f781b4e293e15559d764f80e075704d481a76e7ff31a',
        bytes: 43616,
        stored: 'inputs/gdeobdtpa_liver_bile.xml',
      },
    },
    engine: {
      version: '0.1.0',
      commit: 'ede008a9dea0d6637c2647cf19f252d2aae97761',
      dirty: false,
      profile: 'release',
      rustc: 'rustc 1.100.0 (0ef1bc386 2026-11-09)',
      cuda: true,
    },
    voxels: {
      min_um: minUm,
      voxel_um: voxelUm,
      dims,
      levels: [dims, levelDims(dims, 1)],
      voxels: dims[0] * dims[1] * dims[2],
    },
    composition: {
      tissue_voxels: 192910,
      tissue_um3: 187788890625000,
      blood_um3: 28168333593750,
      bile_um3: 938944453125,
      lumen_um3: {
        A: 2243603598373.537,
        B: 12948503291.040197,
        P: 4971606507007.403,
        V: 5692349779417.879,
      },
      pieces: { A: 332, B: 394, P: 391, V: 396 },
      terminals: { A: 11, B: 11, P: 11, V: 11 },
      roots: { A: 1, B: 1, P: 1, V: 1 },
      held_voxels: 0,
      secreting_voxels: 192910,
    },
    settings: {
      version: 'study/1',
      scene: 'voxel.scene.json',
      fields: [{ id: 'ged', diffusion: 300, porosity: 0.15, initial: 0 }],
      time: { end: 600, dt: 0.25 },
    },
    run: {
      started_utc: '2026-12-09T13:57:32Z',
      ended_utc: '2026-12-09T13:58:06Z',
      command: ['slidesim', 'run', 'voxel.study.json', '--out', 'voxel', '--device', 'cpu'],
      threads: 4,
      ranks: 1,
      device_requested: 'cpu',
      device_used: 'cpu',
      precision_requested: 'single',
      precision_used: 'double',
    },
    runtimes: {
      phases: {
        bile: 0.043084131,
        cells: 1.849600395,
        observation: 0.997171013,
        output: 3.746025016,
        perfusion: 0.048039778,
        setup: 0.053057418,
        total: 34.662140391,
        transport: 27.902938984,
      },
      fields: [
        { field: 'ged', plan_s: 0.043992455, steps_s: 14.54796216, output_s: 1.200101588 },
        { field: 'ged_bile', plan_s: 0.039734283, steps_s: 13.271250086, output_s: 1.139159279 },
      ],
      host_peak_bytes: 164425728,
      device_peak_bytes: [],
    },
    infrastructure: {
      host: 'mk-op1',
      os: 'Ubuntu 24.04.5 LTS',
      kernel: '7.0.0-44-generic',
      cpu: '12th Gen Intel(R) Core(TM) i7-12700',
      cores: 20,
      memory_bytes: 67093458944,
      devices: [],
    },
  }
}

/** The description of the field `ged`, gadoxetate in the blood. */
export const GED_INFO: ImageInfo = {
  long_name: 'ged in the blood',
  units: 'mM',
  kind: 'field',
  description:
    "The concentration of ged in the blood of the tissue's sinusoids of each voxel (the image) " +
    "and in the lumen of the vessel pieces of A, P and V (vessels/ged), carried by the blood's " +
    'perfusion and diffusing in the tissue.',
  derivation: {
    method:
      "Finite volumes over the voxels of tissue and the vessel pieces of A, P and V, each step split in two: the advection by the steady flows of the blood's Darcy solve, first-order upwind and backward Euler, solved exactly by one sweep over the cells in the order of their upwind graph, then the diffusion, backward Euler, solved by the conjugate gradient (docs/methods/voxel/transport.md).",
    inputs: [
      {
        name: 'pressure',
        compartment: 'blood',
        role: 'the flows of the phase, from its Darcy solve',
      },
      { name: 'A_root', compartment: 'blood', role: 'the concentration held at the inflow' },
    ],
    parameters: [
      { name: 'diffusion coefficient', value: 300, units: 'um^2/s', source: THE_STUDY },
      { name: 'porosity', value: 0.15, units: '', source: THE_STUDY },
      { name: 'time step', value: 0.25, units: 's', source: THE_STUDY },
      { name: 'concentration at A_root', value: 0.5, units: 'mM', source: THE_STUDY },
    ],
    level: null,
  },
}

/** The description of the image `mri`, at level 1. */
export const MRI_INFO: ImageInfo = {
  long_name: 'MRI signal',
  units: '',
  kind: 'observation',
  description:
    "The MRI signal of a spoiled gradient echo of each voxel, relative to the proton density M0, from the tissue's relaxation and the concentrations of the contrast agents in the compartments of the voxel: ged in the blood and the cells; ged_bile in the bile. Level 1 is the MRI volume, each of its voxels the mean signal of the 2 x 2 x 2 voxels of the grid it holds.",
  derivation: {
    method:
      'S = M0 sin(a) (1 - E1) / (1 - cos(a) E1) exp(-TE R2*) with E1 = exp(-TR R1), of the rates R1 = 1/T1 + sum r1 v C and R2* = 1/T2* + sum r2* v C over each agent and compartment of the voxel (docs/methods/voxel/observation.md).',
    inputs: [
      { name: 'ged', compartment: 'blood', role: 'agent concentration' },
      { name: 'cells.ged', compartment: 'cells', role: 'agent concentration' },
      { name: 'ged_bile', compartment: 'bile', role: 'agent concentration' },
    ],
    parameters: [
      {
        name: 'TR',
        value: 0.1,
        units: 's',
        source: contractDefault("the repetition time of the gadoxetate model's protocol"),
      },
      {
        name: 'T1',
        value: 0.55,
        units: 's',
        source: contractDefault(
          'the T1 of the liver tissue without agent of the gadoxetate model, a property of the tissue',
        ),
      },
      { name: 'field strength', value: 3, units: 'T', source: THE_STUDY },
      { name: 'r1 of ged in blood', value: 6.4, units: '1/(mM s)', source: ZIEMIAN_2021 },
      {
        name: 'r1 of ged in cells',
        value: 14.6,
        units: '1/(mM s)',
        source: {
          citation:
            'the parameter r1_ged (relaxivity of ged) of the cell model gdeobdtpa_liver_bile',
          doi: null,
        },
      },
      { name: 'r1 of ged_bile in bile', value: 5.6, units: '1/(mM s)', source: ZIEMIAN_2021 },
      { name: 'r2* of ged in blood', value: 0, units: '1/(mM s)', source: null },
    ],
    level: 1,
  },
}

/** The value of the flat fixture's voxel (`x`, `y`) of `level` at output time `t`. */
export function flatValue(level: number, t: number, x: number, y: number): number {
  return 1 + 100 * level + 10 * t + 0.5 * x + 0.25 * y
}

/**
 * A flat store, as the voxel engine writes for a 2D lobule: 100 x 80 x 1 voxels of 10 um, every
 * level one voxel thick (100 x 80 x 1, 50 x 40 x 1); the field `S` (mM) of [`flatValue`] at the
 * times 0 and 60 s, NaN outside a hexagon around the grid's centre as the tissue of a lobule,
 * the properties `zonation` and `held_tag`, the totals of S at its portal walls and no vessels.
 */
export function flatFixture(): VoxelFixture {
  const dims: Vec3 = [100, 80, 1]
  const inside = (level: number, x: number, y: number): boolean => {
    const f = 2 ** level
    const [u, v] = [(x + 0.5) * f - 50, (y + 0.5) * f - 40]
    // a hexagon of circumradius 40 voxels, its corners on the x axis
    const [a, b] = [Math.abs(u), Math.abs(v)]
    return b <= 40 * (Math.sqrt(3) / 2) && Math.sqrt(3) * a + b <= 40 * Math.sqrt(3)
  }
  return {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims },
    times: [0, 60],
    fields: [
      {
        name: 'S',
        levels: 2,
        value: (level, t, x, y) => (inside(level, x, y) ? flatValue(level, t, x, y) : NaN),
        units: 'mM',
      },
    ],
    properties: [
      {
        name: 'zonation',
        levels: 2,
        value: (level, x, y) => {
          if (!inside(level, x, y)) return NaN
          const f = 2 ** level
          return Math.min(1, Math.hypot((x + 0.5) * f - 50, (y + 0.5) * f - 40) / 40)
        },
      },
      {
        name: 'held_tag',
        levels: 2,
        value: (level, x, y) => {
          const f = 2 ** level
          return Math.hypot((x + 0.5) * f - 50, (y + 0.5) * f - 40) < 4 ? 2 : 0
        },
      },
    ],
    totals: {
      time: [0, 30, 60],
      series: {
        'S.inflow.portal_wall': [0, 4e7, 8e7],
        'S.residual': [0, 0, 0],
      },
      units: { 'S.inflow.portal_wall': 'mM um^3', 'S.residual': '1' },
    },
  }
}
