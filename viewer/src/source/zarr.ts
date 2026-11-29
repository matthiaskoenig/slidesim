// The source of a result/1 store (docs/contracts.md): Zarr v3, zstd, read over HTTP with
// zarrita. Opening reads the root attributes, the times, the mesh, the cell ids and the metadata
// of every field and cell value; after that, one output time of one field is one request (its
// chunk `[1, V]`), and nothing else loads.
import * as zarr from 'zarrita'
import type { Mesh, ResultMeta, ResultSource } from './types'

export interface ZarrSourceOptions {
  /** The fetch of every request of the store (to count, authenticate or remap them). */
  fetch?: (request: Request) => Promise<Response>
}

type Store = zarr.FetchStore
type Root = zarr.Location<Store>
type Dtype = 'float64' | 'uint32' | 'uint64'

/**
 * Opens the result/1 store at `url` (the directory `result.zarr`; relative to the page in a
 * browser). Rejects with a message naming the store when it is missing or is not result/1.
 */
export async function openZarrResult(
  url: string,
  options: ZarrSourceOptions = {},
): Promise<ResultSource> {
  const href = absolute(url)
  const store = new zarr.FetchStore(href, options.fetch ? { fetch: options.fetch } : {})
  const root = zarr.root(store)
  let meta = await readMeta(store, href)
  const T = meta.times.length

  const [times, vertices, triangles, element, cellElement] = await Promise.all([
    whole(root, 'time', 'float64', [T]),
    whole(root, 'mesh/vertices', 'float64', [null, 2]),
    whole(root, 'mesh/triangles', 'uint32', [null, 3]),
    whole(root, 'mesh/element', 'uint64', [null]),
    whole(root, 'cells/element', 'uint64', [null]),
  ])
  const V = vertices.length / 2
  const N = triangles.length / 3
  const C = cellElement.length
  if (element.length !== N) {
    throw storeError(
      href,
      `mesh/element has ${String(element.length)} ids for ${String(N)} triangles`,
    )
  }
  if (times.some((t, i) => t !== meta.times[i])) {
    throw storeError(href, 'the array time differs from the times of the root attributes')
  }
  const tags: Mesh['tags'] = {}
  await Promise.all(
    meta.tags.map(async ({ name, dim }) => {
      const data = await whole(root, `mesh/tags/${name}`, 'uint32', dim === 2 ? [null] : [null, 2])
      tags[name] = { dim, data }
    }),
  )
  const mesh: Mesh = { vertices, triangles, element, tags }

  const rows = async (path: string, n: number) =>
    [path, await open(root, path, 'float64', [T, n])] as const
  const fields = new Map(await Promise.all(meta.fields.map(({ id }) => rows(`fields/${id}`, V))))
  const cells = new Map(await Promise.all(meta.cell_values.map((n) => rows(`cells/${n}`, C))))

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

  return {
    kind: 'store',
    get meta() {
      return meta
    },
    mesh,
    times,
    cellElement,
    written: () => meta.written,
    field: (id, t, signal) => read(fields, `fields/${id}`, `field ${id}`, t, signal),
    cells: (name, t, signal) => read(cells, `cells/${name}`, `cell value ${name}`, t, signal),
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
    const next = await readMeta(store, href)
    if (same(next, meta)) return
    if (
      !same(next.times, meta.times) ||
      !same(next.fields, meta.fields) ||
      !same(next.cell_values, meta.cell_values) ||
      !same(next.tags, meta.tags) ||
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

/** `url` as an absolute URL: relative to the page in a browser. */
function absolute(url: string): string {
  const base = typeof location === 'undefined' ? undefined : location.href
  return new URL(url, base).href
}

function storeError(href: string, message: string): Error {
  return new Error(`the result/1 store at ${href}: ${message}`)
}

/**
 * The root attributes, read past any HTTP cache (they change while a run goes on), checked to
 * be result/1 as far as the source relies on them.
 */
async function readMeta(store: Store, href: string): Promise<ResultMeta> {
  let bytes: Uint8Array | undefined
  try {
    bytes = await store.get('/zarr.json', { cache: 'no-store' })
  } catch (error) {
    // fetch rejects with a TypeError, and says no more, where the network or the server's CORS
    // headers keep the response from the page
    const reason =
      error instanceof TypeError
        ? 'the URL is unreachable, or its server does not let this page read it (CORS)'
        : String(error)
    throw new Error(`cannot read the result/1 store at ${href}: ${reason}`, { cause: error })
  }
  if (!bytes) throw new Error(`no result/1 store at ${href} (no zarr.json)`)
  let root: { zarr_format?: unknown; node_type?: unknown; attributes?: Partial<ResultMeta> }
  try {
    root = JSON.parse(new TextDecoder().decode(bytes)) as typeof root
  } catch {
    throw storeError(href, 'zarr.json is not JSON')
  }
  if (root.zarr_format !== 3 || root.node_type !== 'group') {
    throw storeError(href, 'the root is not a Zarr v3 group')
  }
  const meta = root.attributes ?? {}
  if (meta.version !== 'result/1') {
    throw storeError(href, `version ${String(meta.version)}, not result/1`)
  }
  const { times, written, fields, cell_values, tags } = meta
  if (
    !Array.isArray(times) ||
    !Array.isArray(fields) ||
    !Array.isArray(cell_values) ||
    !Array.isArray(tags) ||
    typeof written !== 'number' ||
    !Number.isInteger(written) ||
    written < 0 ||
    written > times.length
  ) {
    throw storeError(href, 'the root attributes are not those of result/1')
  }
  return meta as ResultMeta
}

/** The array `path` of type `dtype`, its shape checked against `shape` (`null`: any size). */
async function open<D extends Dtype>(
  root: Root,
  path: string,
  dtype: D,
  shape: (number | null)[],
): Promise<zarr.Array<D, Store>> {
  const href = root.store.url instanceof URL ? root.store.url.href : root.store.url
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
  // `is` narrows to zarrita's `NarrowDataType<DataType, D>`, which is `D` itself for these types
  return array as zarr.Array<D, Store>
}

const EMPTY = {
  float64: () => new Float64Array(0),
  uint32: () => new Uint32Array(0),
  uint64: () => new BigUint64Array(0),
}

/** The whole array `path`, flattened row-major. */
async function whole<D extends Dtype>(
  root: Root,
  path: string,
  dtype: D,
  shape: (number | null)[],
): Promise<zarr.TypedArray<D>> {
  const array = await open(root, path, dtype, shape)
  // zarrita cannot read an array of no elements (`cells/element` of a study without cells)
  if (array.shape.includes(0)) return EMPTY[dtype]() as zarr.TypedArray<D>
  return (await zarr.get(array)).data
}
