// Synthetic result/3 stores of the voxel engine for the voxel viewer's tests, in the layout the
// engine writes (docs/methods/voxel/store.md): the root's attributes `slidesim` (contract, grid,
// times, field and property names, mri_level), `fields/<name>` and `properties/<name>` as
// OME-Zarr 0.5 multiscale images (axes t, z, y, x and z, y, x; float32, NaN fill, zstd, each
// level's attribute `range`: per output time for a field, `null` where the level is not written),
// `vessels/` (start, end, radius, tree and per field the lumen concentration over time) and
// `totals/` (`time` and the time courses, named in the group's attribute `names`).
//
// The chunks are unsharded (zarrita writes no sharding); the engine's stores shard theirs, which
// zarrita reads the same way chunk by chunk. The values are the caller's (`value`), so a test knows
// what it should read; a chunk the caller skips (`chunk`) is absent, a level a field does not write
// at a time (`written`) has no chunks there and the range `null`.
import { mkdir } from 'node:fs/promises'
import FileSystemStore from '@zarrita/storage/fs'
import * as zarr from 'zarrita'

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
}

export interface PropertyFixture {
  name: string
  levels: number
  value: (level: number, x: number, y: number, z: number) => number
  units?: string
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
  /** `time` and the time courses by name. */
  totals?: { time: number[]; series: Record<string, number[]> }
  /** The edge of a chunk (default 64). */
  chunk?: number
  /** The contract in the root's attributes (default `result/3`). */
  contract?: string
  mriLevel?: number | null
}

/** The voxels of `level` along each axis: level 0 the grid, each next halving, rounding up. */
export function levelDims(dims: Vec3, level: number): Vec3 {
  const f = 2 ** level
  return [Math.ceil(dims[0] / f), Math.ceil(dims[1] / f), Math.ceil(dims[2] / f)]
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
      },
    },
  })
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

async function writeTotals(
  root: Root,
  totals: { time: number[]; series: Record<string, number[]> },
): Promise<void> {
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
    )
  }
}
