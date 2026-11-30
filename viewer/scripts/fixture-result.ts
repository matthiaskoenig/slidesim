// A small synthetic result/1 store for the tests, written with zarrita as docs/contracts.md lays
// it out (Zarr v3, zstd): the mesh, two fields, one cell value per triangle, an area and an edge
// tag. The values are `fixtureField` (or the test's own) and `fixtureCells`, so a test knows what
// it should read.
// Times from `written` on have no chunks, as in a store whose run is still going on.
import { mkdir, rm } from 'node:fs/promises'
import { join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import * as zarr from 'zarrita'
import type { ResultMeta, SlideMeta } from '../src/source/types'

export interface FixtureOptions {
  /** `[V, 2]` row-major, um. */
  vertices: Float64Array
  /** `[N, 3]` row-major vertex indices, counterclockwise. */
  triangles: Uint32Array
  /** The output times in s. */
  times: number[]
  /** The number of times written. */
  written: number
  /** Whether the triangles hold cells (default true); without, as a study without cells. */
  cells?: boolean
  /** The coarse id of triangle 0 (default 0n): triangle i has `firstId + i`. */
  firstId?: bigint
  /** `[V]` the values of field `id` at time index `t` (default `fixtureField`). */
  field?: (id: string, t: number) => Float64Array
  /** The slide whose frame the scene lies in (default: none). */
  slide?: SlideMeta
  /** The cell values (default `[FIXTURE_CELL_VALUE]`), each `fixtureCells` of its name. */
  cellValues?: readonly string[]
}

/** The fields of the fixture. */
export const FIXTURE_FIELDS = ['S', 'P'] as const

/** The cell value of the fixture: one cell per triangle (refinements 0). */
export const FIXTURE_CELL_VALUE = 'protein'

/** `[V]` the values of field `id` at time index `t`: none of them a short binary fraction. */
export function fixtureField(id: string, t: number, vertices: number): Float64Array {
  const offset = id === 'S' ? 0 : 100
  return Float64Array.from(
    { length: vertices },
    (_, v) => offset + (Math.sqrt(v + 2) * (t + 1)) / 3,
  )
}

/** `[C]` the cell value `name` at time index `t`. */
export function fixtureCells(name: string, t: number, cells: number): Float64Array {
  const offset = name === FIXTURE_CELL_VALUE ? 0.5 : 0
  return Float64Array.from({ length: cells }, (_, c) => offset + Math.log(c + 2) * (t + 1))
}

/** The grid of `fixtureGrid`: its first vertex in um, its vertices per row and column, their spacing. */
export const GRID = { x0: 30_000, y0: 20_000, cols: 9, rows: 5, spacing: 100 } as const

/**
 * The scene of the end-to-end tests, 800 x 400 um at slide-frame magnitudes: a grid of
 * `GRID.cols` x `GRID.rows` vertices `GRID.spacing` um apart from (`GRID.x0`, `GRID.y0`), the
 * interior ones moved off the grid, two triangles per square with alternating diagonals.
 */
export function fixtureGrid(): { vertices: Float64Array; triangles: Uint32Array } {
  const { x0, y0, cols, rows, spacing } = GRID
  const vertices: number[] = []
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const inside = i > 0 && i < rows - 1 && j > 0 && j < cols - 1
      vertices.push(
        x0 + spacing * j + (inside ? 23 * Math.sin(1.7 * i + 0.3 * j) : 0),
        y0 + spacing * i + (inside ? 19 * Math.cos(1.1 * i + 2.3 * j) : 0),
      )
    }
  }
  const triangles: number[] = []
  for (let i = 0; i + 1 < rows; i++) {
    for (let j = 0; j + 1 < cols; j++) {
      const a = i * cols + j
      if ((i + j) % 2 === 0) triangles.push(a, a + 1, a + cols + 1, a, a + cols + 1, a + cols)
      else triangles.push(a, a + 1, a + cols, a + 1, a + cols + 1, a + cols)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

const ZSTD: zarr.CodecMetadata[] = [
  { name: 'bytes', configuration: { endian: 'little' } },
  { name: 'zstd', configuration: { level: 3, checksum: false } },
]

/**
 * Writes the fixture store `<dir>/result.zarr` (replacing one there) and returns its path. The
 * edge tag `wall` holds the edges of triangle 0, the area tag `tissue` every triangle.
 */
export async function writeFixtureResult(dir: string, options: FixtureOptions): Promise<string> {
  const { vertices, triangles, times, written, cells = true, firstId = 0n } = options
  const cellValues = cells ? (options.cellValues ?? [FIXTURE_CELL_VALUE]) : []
  const V = vertices.length / 2
  const N = triangles.length / 3
  const field = options.field ?? ((id: string, t: number) => fixtureField(id, t, V))
  const T = times.length
  if (!Number.isInteger(V) || !Number.isInteger(N) || written < 0 || written > T) {
    throw new Error('the fixture needs [V, 2] vertices, [N, 3] triangles and written <= times')
  }
  const path = join(dir, 'result.zarr')
  await rm(path, { recursive: true, force: true })
  await mkdir(path, { recursive: true })
  const root = zarr.root(new FileSystemStore(path))

  const wall = edgesOfTriangle(triangles, 0)
  const meta: ResultMeta = {
    version: 'result/1',
    study: 'fixture.study.json',
    scene: 'fixture.scene.json',
    refinements: 0,
    times,
    written,
    complete: written === T,
    fields: FIXTURE_FIELDS.map((id) => ({ id, units: 'mM' })),
    cell_values: [...cellValues],
    tags: [
      { name: 'tissue', dim: 2 },
      { name: 'wall', dim: 1 },
    ],
  }
  if (options.slide) meta.slide = options.slide
  for (const group of ['mesh', 'mesh/tags', 'fields', 'cells']) {
    await zarr.create(root.resolve(group))
  }

  const element = BigUint64Array.from({ length: N }, (_, i) => firstId + BigInt(i))
  await whole(root, 'time', 'float64', [T], Float64Array.from(times))
  await whole(root, 'mesh/vertices', 'float64', [V, 2], vertices)
  await whole(root, 'mesh/triangles', 'uint32', [N, 3], triangles)
  await whole(root, 'mesh/element', 'uint64', [N], element)
  await whole(
    root,
    'mesh/tags/tissue',
    'uint32',
    [N],
    Uint32Array.from({ length: N }, (_, i) => i),
  )
  await whole(root, 'mesh/tags/wall', 'uint32', [wall.length / 2, 2], wall)
  await whole(
    root,
    'cells/element',
    'uint64',
    [cells ? N : 0],
    cells ? element : new BigUint64Array(),
  )

  for (const id of FIXTURE_FIELDS) {
    await rows(root, `fields/${id}`, T, V, written, (t) => field(id, t))
  }
  for (const name of cellValues) {
    await rows(root, `cells/${name}`, T, N, written, (t) => fixtureCells(name, t, N))
  }

  // The root attributes last, as `slidesim run` writes `written` after the chunks it counts.
  await zarr.create(root, { attributes: meta as unknown as Record<string, unknown> })
  return path
}

type Root = zarr.Location<FileSystemStore>

/** The array `path` in one chunk, holding `data`. */
async function whole<D extends 'float64' | 'uint32' | 'uint64'>(
  root: Root,
  path: string,
  dtype: D,
  shape: number[],
  data: zarr.TypedArray<D>,
): Promise<void> {
  const array = await zarr.create(root.resolve(path), {
    shape,
    chunkShape: shape.map((n) => Math.max(n, 1)),
    dtype,
    codecs: ZSTD,
    fillValue: (dtype === 'float64' ? NaN : dtype === 'uint64' ? 0n : 0) as zarr.Scalar<D>,
  })
  // an array of no elements has no chunks (and zarrita cannot set one)
  if (shape.includes(0)) return
  await zarr.set(array, null, { data, shape, stride: strides(shape) })
}

/** The array `path` of `[T, n]` in chunks `[1, n]`, the rows below `written` from `row`. */
async function rows(
  root: Root,
  path: string,
  T: number,
  n: number,
  written: number,
  row: (t: number) => Float64Array,
): Promise<void> {
  const array = await zarr.create(root.resolve(path), {
    shape: [T, n],
    chunkShape: [1, Math.max(n, 1)],
    dtype: 'float64',
    codecs: ZSTD,
    fillValue: NaN,
  })
  for (let t = 0; t < written; t++) {
    await zarr.set(array, [t, null], { data: row(t), shape: [n], stride: [1] })
  }
}

/** The row-major strides of `shape`. */
function strides(shape: number[]): number[] {
  const out = new Array<number>(shape.length).fill(1)
  for (let i = shape.length - 2; i >= 0; i--) {
    out[i] = (out[i + 1] ?? 1) * (shape[i + 1] ?? 1)
  }
  return out
}

/** The edges of triangle `i` as vertex pairs `[min, max]`, the pairs ascending. */
function edgesOfTriangle(triangles: Uint32Array, i: number): Uint32Array {
  const [a = 0, b = 0, c = 0] = triangles.subarray(3 * i, 3 * i + 3)
  const pairs = [
    [a, b],
    [b, c],
    [c, a],
  ]
    .map(([p = 0, q = 0]) => [Math.min(p, q), Math.max(p, q)] as const)
    .sort((x, y) => x[0] - y[0] || x[1] - y[1])
  return Uint32Array.from(pairs.flat())
}
