// The source of a result/4 store (docs/contracts.md): Zarr v3, zstd, read with zarrita over HTTP,
// from a local folder or through a readable the page holds (location.ts). Opening reads the root
// attributes, the times, the mesh (of 2 or 3 dimensions), the cell ids and the metadata of every
// field and cell value and their extents; after that, one output time of one field is one request
// (its chunk `[1, V]`), the extents of all times of a layer another (its one chunk `[T, 2]`), and
// nothing else loads. The steady perfusion (`flow/`) and the vessel trees (`vessels/`) are read
// whole at the opening where the root attributes say the store has them (`flow`, `vessels`): no
// request asks for what may not be there, which a browser would log as an error. Likewise the
// fixed properties (read whole at the opening), the totals over time and the run information
// (read when asked for): zarr-info.ts.
import * as zarr from 'zarrita'
import { fileTitle } from '../ui/format'
import type { RequestFetch } from './index-fetch'
import {
  NO_STORE,
  preVoxstrataContract,
  PRE_VOXSTRATA_REFUSED,
  readerOf,
  readRoot,
  type ReadOptions,
  type RootNode,
} from './location'
import { meshBox, meshCaps, meshLayers } from './mesh'
import type {
  CellTag,
  FacetTag,
  Flow,
  LayerId,
  Mesh,
  MeshSource,
  ResultMeta,
  StoreLocation,
  Vessels,
} from './types'
import {
  checkProperties,
  readProperties,
  runReader,
  totalsReader,
  type StoreAccess,
} from './zarr-info'

export interface ZarrSourceOptions {
  /** The fetch of every request of the store (to count, authenticate or remap them). */
  fetch?: RequestFetch | typeof fetch
  /** The root node as read before (openResult reads it to tell the kinds apart): not read again. */
  root?: RootNode
}

type Store = zarr.AsyncReadable
type Root = zarr.Location<Store>
type Dtype = 'float64' | 'uint8' | 'uint16' | 'uint32' | 'uint64'

/**
 * Opens the result/4 store at `location` (the directory `result.zarr`: its URL, relative to the
 * page in a browser, or its folder). Rejects with a message naming the store when it is missing or
 * is not result/4.
 */
export async function openZarrResult(
  location: StoreLocation,
  options: ZarrSourceOptions = {},
): Promise<MeshSource> {
  const reader = readerOf(location, options.fetch)
  const { store, href } = reader
  const readMeta = async (): Promise<ResultMeta> =>
    meshMeta(await readRoot(reader, 'result/4 store'), href)
  const root = zarr.root(store)
  let meta = options.root ? meshMeta(options.root, href) : await readMeta()
  const T = meta.times.length

  const dim = meta.dimension
  const access: StoreAccess = {
    group: (path, fresh) => groupAttributes(store, href, path, fresh),
    array: (path) => open(root, href, path, 'float64', [null]),
    error: (message) => storeError(href, message),
  }
  const [times, vertices, cellVertices, element, cellElement, flow, vessels, properties] =
    await Promise.all([
      whole(root, href, 'time', 'float64', [T]),
      whole(root, href, 'mesh/vertices', 'float64', [null, dim]),
      whole(root, href, 'mesh/cells', 'uint32', [null, dim + 1]),
      whole(root, href, 'mesh/element', 'uint64', [null]),
      whole(root, href, 'cells/element', 'uint64', [null]),
      meta.flow ? readFlow(root, href, dim) : undefined,
      meta.vessels ? readVessels(store, root, href) : undefined,
      meta.properties ? readProperties(access) : undefined,
    ])
  const V = vertices.length / dim
  const N = cellVertices.length / (dim + 1)
  const C = cellElement.length
  if (properties) checkProperties(access, properties, V, N)
  if (element.length !== N) {
    throw storeError(href, `mesh/element has ${String(element.length)} ids for ${String(N)} cells`)
  }
  if (flow && flow.pressure.length !== V) {
    const n = String(flow.pressure.length)
    throw storeError(href, `flow/pressure has ${n} values for ${String(V)} vertices`)
  }
  if (flow && flow.velocity.length !== N * dim) {
    const rows = String(flow.velocity.length / dim)
    throw storeError(href, `flow/velocity has ${rows} rows for ${String(N)} cells`)
  }
  if (times.some((t, i) => t !== meta.times[i])) {
    throw storeError(href, 'the array time differs from the times of the root attributes')
  }
  // The tags of the cells and of the facets, each in the order of the root attributes.
  const tagged = await Promise.all(
    meta.tags.map(async ({ name, dim: of }): Promise<CellTag | FacetTag> => {
      if (of === dim)
        return { name, cells: await whole(root, href, `mesh/tags/${name}`, 'uint32', [null]) }
      const path = `mesh/facets/${name}`
      return { name, vertices: await whole(root, href, path, 'uint32', [null, dim]) }
    }),
  )
  const mesh: Mesh = {
    dimension: dim,
    vertices,
    cells: cellVertices,
    element,
    tags: tagged.filter((tag): tag is CellTag => 'cells' in tag),
    facets: tagged.filter((tag): tag is FacetTag => 'vertices' in tag),
  }

  const rows = async (path: string, n: number, chunks?: number[]) =>
    [path, await open(root, href, path, 'float64', [T, n], chunks)] as const
  const fields = new Map(await Promise.all(meta.fields.map(({ id }) => rows(`fields/${id}`, V))))
  const cells = new Map(await Promise.all(meta.cell_values.map((n) => rows(`cells/${n}`, C))))
  const extents = new Map(
    await Promise.all([
      ...meta.fields.map(({ id }) => rows(`extents/fields/${id}`, 2, [T, 2])),
      ...meta.cell_values.map((n) => rows(`extents/cells/${n}`, 2, [T, 2])),
    ]),
  )

  /** The extents read, by layer, for the number of times written they were read at. */
  const extentReads = new Map<string, { written: number; read: Promise<Float64Array> }>()

  const listeners = new Set<() => void>()
  let refreshing = Promise.resolve()
  const read = async (
    arrays: Map<string, zarr.Array<'float64', Store>>,
    path: string,
    what: string,
    t: number,
    signal?: AbortSignal,
  ): Promise<Float64Array> => {
    const array = arrays.get(path)
    if (!array) throw new Error(`${href} has no ${what}`)
    if (!Number.isInteger(t) || t < 0 || t >= meta.written) {
      throw new Error(
        `${href}: time index ${String(t)} is not written (${String(meta.written)} of ${String(T)})`,
      )
    }
    signal?.throwIfAborted()
    if (array.shape[1] === 0) return new Float64Array(0)
    const chunk = await zarr.get(array, [t, null], signal ? { signal } : {})
    return chunk.data
  }

  const layers = meshLayers(meta, flow, properties)
  const runInfo = meta.run ? runReader(access, () => meta) : undefined
  return {
    kind: 'store',
    href,
    title: fileTitle(meta.study),
    dimension: dim,
    box: meshBox(mesh),
    caps: meshCaps(meta, flow, vessels),
    layers: () => layers,
    get meta() {
      return meta
    },
    mesh,
    times,
    cellElement,
    ...(flow ? { flow } : {}),
    ...(vessels ? { vessels } : {}),
    ...(properties ? { properties } : {}),
    ...(meta.totals ? { totals: totalsReader(access, () => meta, times) } : {}),
    record: async (signal) =>
      runInfo ? { kind: 'fem', info: await runInfo(signal), scene: meta.scene } : null,
    written: () => meta.written,
    field: (id, t, signal) => read(fields, `fields/${id}`, `field ${id}`, t, signal),
    cells: (name, t, signal) => read(cells, `cells/${name}`, `cell value ${name}`, t, signal),
    async extents(layer: LayerId, signal) {
      const group = layer.kind === 'field' ? 'fields' : 'cells'
      const path = `extents/${group}/${layer.id}`
      const array = extents.get(path)
      if (!array)
        throw new Error(
          `${href} has no ${layer.kind === 'field' ? 'field' : 'cell value'} ${layer.id}`,
        )
      signal?.throwIfAborted()
      const written = meta.written
      let hit = extentReads.get(path)
      if (hit?.written !== written) {
        // read past any HTTP cache: the chunk is replaced at each output time; not for a caller
        // alone, so no signal here
        const read = array
          .getChunk([0, 0], NO_STORE)
          .then((chunk) => chunk.data.slice(0, 2 * written))
        hit = { written, read }
        extentReads.set(path, hit)
        read.catch(() => {
          if (extentReads.get(path) === hit) extentReads.delete(path)
        })
      }
      const rows = await hit.read
      signal?.throwIfAborted()
      return rows
    },
    on(_event, fn) {
      listeners.add(fn)
      return () => {
        listeners.delete(fn)
      }
    },
    refresh() {
      // One refresh at a time: a second one waits for the first and then reads again, so that
      // each growth is seen once and a slower older read never follows a newer one.
      const run = refreshing.then(update)
      refreshing = run.catch(() => undefined)
      return run
    },
  }

  async function update(): Promise<void> {
    const next = await readMeta()
    if (same(next, meta)) return
    if (
      next.dimension !== meta.dimension ||
      !same(next.times, meta.times) ||
      !same(next.fields, meta.fields) ||
      !same(next.cell_values, meta.cell_values) ||
      !same(next.tags, meta.tags) ||
      next.flow !== meta.flow ||
      next.vessels !== meta.vessels ||
      next.properties !== meta.properties ||
      next.totals !== meta.totals ||
      next.run !== meta.run ||
      next.written < meta.written
    ) {
      throw storeError(href, 'the store was written again by another run: open it again')
    }
    meta = next
    for (const fn of [...listeners]) fn()
  }
}

/** Whether two values of JSON are equal. */
function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

function storeError(href: string, message: string): Error {
  return new Error(`the result/4 store at ${href}: ${message}`)
}

/** The root attributes of `root`, checked to be result/4 as far as the source relies on them. */
function meshMeta(root: RootNode, href: string): ResultMeta {
  const meta = root.attributes as Partial<ResultMeta>
  // the voxel engine's store keeps its attributes under `voxstrata` (docs/methods/voxel/store.md)
  const voxel = (root.attributes as { voxstrata?: { contract?: unknown } }).voxstrata
  if (voxel?.contract === 'result/5') {
    throw storeError(href, 'a result/5 store of the voxel engine, not result/4')
  }
  const before = preVoxstrataContract(root.attributes)
  if (before !== undefined) throw storeError(href, `${before}, ${PRE_VOXSTRATA_REFUSED}`)
  if ((meta.version as string | undefined) === 'result/1') {
    throw storeError(href, 'result/1 is no longer read: rerun with this voxstrata')
  }
  if (meta.version !== 'result/4') {
    throw storeError(href, `version ${String(meta.version)}, not result/4`)
  }
  const { dimension, times, written, fields, cell_values, tags, flow, vessels } = meta
  if (
    (flow !== undefined && typeof flow !== 'boolean') ||
    (vessels !== undefined && typeof vessels !== 'boolean')
  ) {
    throw storeError(href, 'the root attributes flow and vessels are not true or false')
  }
  if (
    [meta.properties, meta.totals, meta.run].some(
      (on) => on !== undefined && typeof on !== 'boolean',
    )
  ) {
    throw storeError(href, 'the root attributes properties, totals and run are not true or false')
  }
  if (
    (dimension !== 2 && dimension !== 3) ||
    !Array.isArray(times) ||
    !Array.isArray(fields) ||
    !Array.isArray(cell_values) ||
    !Array.isArray(tags) ||
    typeof written !== 'number' ||
    !Number.isInteger(written) ||
    written < 0 ||
    written > times.length
  ) {
    throw storeError(href, 'the root attributes are not those of result/4')
  }
  // a tag is of the cells or of their facets, as the contract checks it
  for (const { name, dim } of tags) {
    if (dim !== dimension && dim !== dimension - 1) {
      const d = String(dimension)
      throw storeError(
        href,
        `tag '${name}': dim must be ${String(dimension - 1)} or ${d} in a ${d}D result, ` +
          `got ${String(dim)}`,
      )
    }
  }
  return meta as ResultMeta
}

/** The attributes of the group `path` (`vessels`); `fresh`: read past any HTTP cache. */
async function groupAttributes(
  store: Store,
  href: string,
  path: string,
  fresh = false,
): Promise<Record<string, unknown>> {
  const options: ReadOptions = fresh ? NO_STORE : {}
  const bytes = await store.get(`/${path}/zarr.json`, options)
  if (!bytes)
    throw storeError(href, `the root attributes name ${path}, the store has no such group`)
  let node: { node_type?: unknown; attributes?: Record<string, unknown> }
  try {
    node = JSON.parse(new TextDecoder().decode(bytes)) as typeof node
  } catch {
    throw storeError(href, `${path}/zarr.json is not JSON`)
  }
  if (node.node_type !== 'group') throw storeError(href, `${path} is not a group`)
  return node.attributes ?? {}
}

/** The steady perfusion `flow/`; its shapes checked by the caller. */
async function readFlow(root: Root, href: string, dim: number): Promise<Flow> {
  const [pressure, velocity] = await Promise.all([
    whole(root, href, 'flow/pressure', 'float64', [null]),
    whole(root, href, 'flow/velocity', 'float64', [null, dim]),
  ])
  return { pressure, velocity }
}

/** The vessel trees `vessels/`, checked to be of one length. */
async function readVessels(store: Store, root: Root, href: string): Promise<Vessels> {
  const { trees } = await groupAttributes(store, href, 'vessels')
  if (!Array.isArray(trees) || !trees.every((name) => typeof name === 'string')) {
    throw storeError(href, 'vessels has no attribute trees, the names of the trees')
  }
  const [start, end, radius, tree] = await Promise.all([
    whole(root, href, 'vessels/start', 'float64', [null, 3]),
    whole(root, href, 'vessels/end', 'float64', [null, 3]),
    whole(root, href, 'vessels/radius', 'float64', [null]),
    treeIndices(root, href),
  ])
  const n = radius.length
  if (start.length !== 3 * n || end.length !== 3 * n || tree.length !== n) {
    const counts = [start.length / 3, end.length / 3, n, tree.length].map(String)
    throw storeError(
      href,
      `vessels: ${counts[0] ?? ''} starts, ${counts[1] ?? ''} ends, ${counts[2] ?? ''} radii ` +
        `and ${counts[3] ?? ''} trees`,
    )
  }
  const bad = tree.findIndex((t) => t >= trees.length)
  if (bad >= 0) {
    throw storeError(
      href,
      `vessels/tree: segment ${String(bad)} is of tree ${String(tree[bad])}, ` +
        `of ${String(trees.length)} trees`,
    )
  }
  return { start, end, radius, tree, trees: trees }
}

/** `vessels/tree`, of any unsigned integer type of 32 bits at most, as 32-bit indices. */
async function treeIndices(root: Root, href: string): Promise<Uint32Array> {
  const path = 'vessels/tree'
  let array: zarr.Array<zarr.DataType, Store>
  try {
    array = await zarr.open.v3(root.resolve(path), { kind: 'array' })
  } catch (error) {
    throw storeError(href, `cannot open ${path}: ${String(error)}`)
  }
  for (const dtype of ['uint8', 'uint16', 'uint32'] as const) {
    if (array.is(dtype)) return Uint32Array.from(await whole(root, href, path, dtype, [null]))
  }
  throw storeError(href, `${path} is ${array.dtype}, not an unsigned integer of 8 to 32 bits`)
}

/** The array `path` of type `dtype`, its shape checked against `shape` (`null`: any size). */
async function open<D extends Dtype>(
  root: Root,
  href: string,
  path: string,
  dtype: D,
  shape: (number | null)[],
  chunks?: number[],
): Promise<zarr.Array<D, Store>> {
  let array: zarr.Array<zarr.DataType, Store>
  try {
    array = await zarr.open.v3(root.resolve(path), { kind: 'array' })
  } catch (error) {
    throw storeError(href, `cannot open ${path}: ${String(error)}`)
  }
  const fits =
    array.shape.length === shape.length && shape.every((n, i) => n === null || n === array.shape[i])
  if (!array.is(dtype) || !fits) {
    const expected = shape.map((n) => (n === null ? '_' : String(n))).join(', ')
    throw storeError(
      href,
      `${path} is ${array.dtype} [${array.shape.join(', ')}], not ${dtype} [${expected}]`,
    )
  }
  if (chunks?.some((n, i) => n !== array.chunks[i])) {
    throw storeError(
      href,
      `${path} has chunks [${array.chunks.join(', ')}], not [${chunks.join(', ')}]: ` +
        'it was written by another version of voxstrata, rerun it',
    )
  }
  // `is` narrows to zarrita's `NarrowDataType<DataType, D>`, which is `D` itself for these types
  return array as zarr.Array<D, Store>
}

const EMPTY = {
  float64: () => new Float64Array(0),
  uint8: () => new Uint8Array(0),
  uint16: () => new Uint16Array(0),
  uint32: () => new Uint32Array(0),
  uint64: () => new BigUint64Array(0),
}

/** The whole array `path`, flattened row-major. */
async function whole<D extends Dtype>(
  root: Root,
  href: string,
  path: string,
  dtype: D,
  shape: (number | null)[],
): Promise<zarr.TypedArray<D>> {
  const array = await open(root, href, path, dtype, shape)
  // zarrita cannot read an array of no elements (`cells/element` of a study without cells)
  if (array.shape.includes(0)) return EMPTY[dtype]() as zarr.TypedArray<D>
  return (await zarr.get(array)).data
}
