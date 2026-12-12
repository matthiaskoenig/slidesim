// Opens a result/5 store of the voxel engine (docs/methods/voxel/store.md) for the voxel viewer:
// over HTTP (zarrita's FetchStore, range requests for the chunks of a shard), from a local folder
// (FolderStore) or through a readable the page holds (src/source/location.ts). The opening reads
// the root and each image level's metadata (small JSON files, concurrently), or takes them from an
// opening before (the decoding workers take the page's); a refresh reads them again past any HTTP
// cache, as a run writes more times; a chunk is read when asked for, as one 64^3 brick of float32.
// The run's inputs, which the store keeps as plain files under `inputs/`, are read whole when
// asked for.
import * as zarr from 'zarrita'
import type { RequestFetch } from '../../src/source/index-fetch'
import { NO_STORE, readerOf, type RootNode } from '../../src/source/location'
import type { StoreLocation, Totals, Vessels } from '../../src/source/types'
import {
  BRICK,
  imageInfoOf,
  imageOf,
  levelMeta,
  rootMeta,
  type VoxelImage,
  type VoxelLevel,
  type VoxelMeta,
} from './meta'

export interface VoxelStore {
  /** The store's metadata, as of the opening or the last refresh. */
  meta: VoxelMeta
  /**
   * Reads the metadata again, past any HTTP cache (a run writes more times, and each level's
   * ranges with them): resolves whether it changed; rejects where the store was written again by
   * another run (another grid, times or images).
   */
  refresh(): Promise<boolean>
  /**
   * The brick (`x`, `y`, `z`) of `level` of image `name` at output time index `t` (`null` for a
   * property): 64^3 float32, x fastest, NaN past the grid's edge; `'absent'` where the store holds
   * no data there (an all-NaN chunk is not written). Read into `into` where given (a brick of
   * 64^3 float32 to be used again: the decoding workers' buffers), else into a new brick. Rejects
   * naming the image where it fails.
   */
  chunk(
    name: string,
    level: number,
    t: number | null,
    brick: [number, number, number],
    signal?: AbortSignal,
    into?: Float32Array,
  ): Promise<Float32Array | 'absent'>
  vessels(): Promise<Vessels | undefined>
  /** The lumen concentration of each vessel piece at output time index `t`, where stored. */
  vesselValues(field: string, t: number): Promise<Float32Array | undefined>
  /** The time courses of `totals/`, over the store's own times (`totals/time`). */
  totals(): Promise<Totals>
  /**
   * Where the stored input at `path` (an `InputFile.stored`, `inputs/<name>`) is fetched from: its
   * URL; undefined for a store of a local folder, which has none.
   */
  inputUrl(path: string): string | undefined
  /** The bytes of the stored input at `path`; rejects naming it where the store has none. */
  input(path: string): Promise<Blob>
}

type Store = zarr.AsyncReadable
type Root = zarr.Location<Store>

export interface OpenOptions {
  fetch?: RequestFetch | typeof fetch
  /**
   * The store's metadata as an opening of the same store read them: none is read again, an
   * array's own metadata only once a chunk of it is read. The decoding workers take the page's,
   * where each of them read every image's and level's again before (a store with the velocity's
   * images about twice the requests, before the first picture).
   */
  meta?: VoxelMeta
  /** The root node as read before (openResult reads it to tell the kinds apart): not read again. */
  root?: RootNode
}

export async function openVoxelStore(
  source: StoreLocation,
  options: OpenOptions = {},
): Promise<VoxelStore> {
  const reader = readerOf(source, options.fetch)
  const { store, href } = reader
  const error = (message: string): Error => new Error(`the store at ${href}: ${message}`)
  const root = zarr.root(store)

  /** Each array opened, by its path: its chunks are read through it. */
  const arrays = new Map<string, Promise<zarr.Array<zarr.DataType, Store>>>()
  const opener =
    (at: Root, cache?: typeof arrays): OpenArray =>
    (path) => {
      let found = cache?.get(path)
      if (!found) {
        found = zarr.open.v3(at.resolve(path), { kind: 'array' }).catch((e: unknown) => {
          cache?.delete(path)
          throw error(`cannot open ${path}: ${String(e)}`)
        })
        cache?.set(path, found)
      }
      return found
    }
  const openArray = opener(root, arrays)
  // the metadata again, each file read past any HTTP cache (and its arrays not kept: their chunks
  // are read through those opened first, of the same shape)
  const getRange = store.getRange?.bind(store)
  const fresh = zarr.root<Store>({
    get: (key, opts) => store.get(key, { ...opts, ...NO_STORE }),
    ...(getRange
      ? { getRange: (key, range, opts) => getRange(key, range, { ...opts, ...NO_STORE }) }
      : {}),
  })

  const self: VoxelStore = {
    meta:
      options.meta ??
      (await readMeta(root, href, openArray, error, { attributes: options.root?.attributes })),
    refresh,
    chunk,
    vessels,
    vesselValues,
    totals,
    inputUrl,
    input,
  }

  async function refresh(): Promise<boolean> {
    const before = self.meta
    // the vessel trees are written with the grid, before any output time: not asked for again
    // (a store without them would answer each poll with a 404)
    const next = await readMeta(fresh, href, opener(fresh), error, { vessels: before.vessels })
    if (JSON.stringify(next) === JSON.stringify(before)) return false
    const shape = (m: VoxelMeta) =>
      JSON.stringify([
        m.grid,
        m.times,
        m.mriLevel,
        ...[...m.fields, ...m.properties].map((i) => [i.name, i.levels.map((l) => l.shape)]),
      ])
    if (shape(next) !== shape(before)) {
      throw error('the store was written again by another run: open it again')
    }
    self.meta = next
    return true
  }

  async function chunk(
    name: string,
    level: number,
    t: number | null,
    brick: [number, number, number],
    signal?: AbortSignal,
    into?: Float32Array,
  ): Promise<Float32Array | 'absent'> {
    const img = imageOf(self.meta, name)
    const lv = img?.levels[level]
    if (!img || !lv) throw error(`no level ${String(level)} of ${name}`)
    const group = `${img.kind === 'field' ? 'fields' : 'properties'}/${name}`
    const array = await openArray(`${group}/${String(level)}`)
    if (!array.is('float32')) throw error(`${group}/${String(level)} is not float32`)
    const coords =
      img.kind === 'field' ? [t ?? 0, brick[2], brick[1], brick[0]] : [...brick].reverse()
    let got: zarr.Chunk<'float32'>
    try {
      got = await array.getChunk(coords, signal ? { signal } : {})
    } catch (e) {
      if (signal?.aborted) throw e
      throw error(
        `cannot read the chunk ${coords.join(',')} of ${group}/${String(level)}: ${String(e)}`,
      )
    }
    return toBrick(got, lv, brick, into)
  }

  let vesselsRead: Promise<Vessels | undefined> | undefined
  function vessels(): Promise<Vessels | undefined> {
    if (!self.meta.vessels) return Promise.resolve(undefined)
    return (vesselsRead ??= readVessels(root, openArray, error))
  }

  async function vesselValues(field: string, t: number): Promise<Float32Array | undefined> {
    let array: zarr.Array<zarr.DataType, Store>
    try {
      array = await openArray(`vessels/${field}`)
    } catch {
      return undefined
    }
    if (!array.is('float32')) return undefined
    const got = await zarr.get(array, [t, null])
    return got.data
  }

  // read once: the engine writes the totals at the end of its run, the source asks only then
  let totalsRead: Promise<Totals> | undefined
  function totals(): Promise<Totals> {
    return (totalsRead ??= readTotals(root, openArray, error))
  }

  function inputUrl(path: string): string | undefined {
    return reader.url ? inputUrlOf(href, path) : undefined
  }

  async function input(path: string): Promise<Blob> {
    if (!isInput(path)) throw error(`${path} is not an input of the run (inputs/<name>)`)
    let bytes: Uint8Array | undefined
    try {
      bytes = await store.get(`/${path}`)
    } catch (e) {
      throw error(`cannot read ${path}: ${String(e)}`)
    }
    if (!bytes) throw error(`${path} is missing`)
    return new Blob([bytes as Uint8Array<ArrayBuffer>], { type: mediaType(path) })
  }

  return self
}

/** The store's metadata: its root's, then each image's and its levels', concurrently. */
async function readMeta(
  root: Root,
  href: string,
  openArray: OpenArray,
  error: (message: string) => Error,
  known: {
    /** The root's attributes, as read before. */
    attributes?: Record<string, unknown> | undefined
    /** Whether the store has the vessel trees, as read before. */
    vessels?: boolean
  } = {},
): Promise<VoxelMeta> {
  const head = rootMeta(known.attributes ?? (await groupAttributes(root, '', error)), error)
  const T = head.times.length
  const image = async (name: string, kind: 'field' | 'property'): Promise<VoxelImage> => {
    const group = `${kind === 'field' ? 'fields' : 'properties'}/${name}`
    const ga = await groupAttributes(root, group, error)
    const datasets = multiscaleDatasets(ga, group, error)
    let units: string | undefined
    const levels: VoxelLevel[] = await Promise.all(
      datasets.map(async (path, level) => {
        const array = await openArray(`${group}/${path}`)
        const la = array.attrs as Record<string, unknown>
        if (typeof la.units === 'string') units = la.units
        const shape = array.shape
        const want = kind === 'field' ? 4 : 3
        if (shape.length !== want) {
          throw error(`${group}/${path} has ${String(shape.length)} axes, not ${String(want)}`)
        }
        return levelMeta(kind, level, head.grid.voxelUm * 2 ** level, shape, la, T)
      }),
    )
    const info = imageInfoOf(ga.voxstrata)
    return {
      name,
      kind,
      levels,
      ...(units !== undefined ? { units } : {}),
      ...(info !== undefined ? { info } : {}),
    }
  }
  const [fields, properties, vessels] = await Promise.all([
    Promise.all(head.fields.map((n) => image(n, 'field'))),
    Promise.all(head.properties.map((n) => image(n, 'property'))),
    // whether the store has the vessel trees: their group's metadata alone; a group not there
    // is none, any other failure (a server's error, the network) no answer, which fails the
    // opening rather than hide the trees for the page's life
    known.vessels ??
      zarr.open.v3(root.resolve('vessels'), { kind: 'group' }).then(
        () => true,
        (e: unknown) => {
          if (zarr.isZarritaError(e, 'NotFoundError')) return false
          throw error(
            `the vessel trees cannot be read: ${e instanceof Error ? e.message : String(e)}`,
          )
        },
      ),
  ])
  return {
    href,
    grid: head.grid,
    times: head.times,
    fields,
    properties,
    mriLevel: head.mriLevel,
    vessels,
    ...(head.provenance !== undefined ? { provenance: head.provenance } : {}),
  }
}

/**
 * The URL of the stored input at `path` of the store at `href` (resolved against `page`, the
 * viewer's page, where relative), its query kept, as zarrita's FetchStore keeps it for the chunks
 * (a signed URL); undefined where `path` is not an input (`inputs/<name>`).
 */
export function inputUrlOf(
  href: string,
  path: string,
  page: string | undefined = typeof location === 'undefined' ? undefined : location.href,
): string | undefined {
  if (!isInput(path)) return undefined
  const base = new URL(href, page)
  if (!base.pathname.endsWith('/')) base.pathname += '/'
  const url = new URL(path.split('/').map(encodeURIComponent).join('/'), base)
  url.search = base.search
  return url.href
}

/** Whether `path` names a file directly under `inputs/` (none of `..` or a directory). */
function isInput(path: string): boolean {
  const parts = path.split('/')
  const name = parts[1] ?? ''
  return parts.length === 2 && parts[0] === 'inputs' && name !== '' && name !== '.' && name !== '..'
}

/** The media type of an input by its extension: JSON, SBML (XML), else bytes. */
function mediaType(path: string): string {
  if (path.endsWith('.json')) return 'application/json'
  if (path.endsWith('.xml')) return 'application/xml'
  return 'application/octet-stream'
}

/**
 * The chunk as a 64^3 brick (`into` where given, else a new one): padded with NaN past the grid's
 * edge; all NaN reads `'absent'`.
 */
function toBrick(
  got: zarr.Chunk<'float32'>,
  level: VoxelLevel,
  brick: [number, number, number],
  into?: Float32Array,
): Float32Array | 'absent' {
  const n = got.shape.length
  const d = got.shape[n - 3] ?? 0
  const h = got.shape[n - 2] ?? 0
  const w = got.shape[n - 1] ?? 0
  const sz = got.stride[n - 3] ?? 0
  const sy = got.stride[n - 2] ?? 0
  const sx = got.stride[n - 1] ?? 0
  const s = level.shape
  const dims = [s[s.length - 1] ?? 0, s[s.length - 2] ?? 0, s[s.length - 3] ?? 0]
  const out = (
    into?.length === BRICK * BRICK * BRICK ? into : new Float32Array(BRICK * BRICK * BRICK)
  ).fill(NaN)
  let any = false
  for (let z = 0; z < Math.min(d, BRICK); z++) {
    if (brick[2] * BRICK + z >= (dims[2] ?? 0)) break
    for (let y = 0; y < Math.min(h, BRICK); y++) {
      if (brick[1] * BRICK + y >= (dims[1] ?? 0)) break
      for (let x = 0; x < Math.min(w, BRICK); x++) {
        if (brick[0] * BRICK + x >= (dims[0] ?? 0)) break
        const v = got.data[z * sz + y * sy + x * sx] ?? NaN
        out[(z * BRICK + y) * BRICK + x] = v
        if (v === v) any = true
      }
    }
  }
  return any ? out : 'absent'
}

async function groupAttributes(
  root: Root,
  path: string,
  error: (message: string) => Error,
): Promise<Record<string, unknown>> {
  try {
    const group = await zarr.open.v3(path === '' ? root : root.resolve(path), { kind: 'group' })
    return group.attrs
  } catch (e) {
    throw error(`cannot open the group ${path === '' ? '/' : path}: ${String(e)}`)
  }
}

/** The paths of an image's levels, finest first, from its OME-Zarr multiscales. */
function multiscaleDatasets(
  attrs: Record<string, unknown>,
  group: string,
  error: (message: string) => Error,
): string[] {
  const ome = attrs.ome as { multiscales?: { datasets?: { path?: unknown }[] }[] } | undefined
  const datasets = ome?.multiscales?.[0]?.datasets
  if (!Array.isArray(datasets) || datasets.length === 0) {
    throw error(`${group} has no OME-Zarr multiscales`)
  }
  return datasets.map((d, k) => (typeof d.path === 'string' ? d.path : String(k)))
}

type OpenArray = (path: string) => Promise<zarr.Array<zarr.DataType, Store>>

async function wholeFloat64(openArray: OpenArray, path: string): Promise<Float64Array> {
  const array = await openArray(path)
  if (!array.is('float64')) throw new Error(`${path} is ${array.dtype}, not float64`)
  return (await zarr.get(array, null)).data
}

async function readVessels(
  root: Root,
  openArray: OpenArray,
  error: (message: string) => Error,
): Promise<Vessels | undefined> {
  let attrs: Record<string, unknown>
  try {
    attrs = (await zarr.open.v3(root.resolve('vessels'), { kind: 'group' })).attrs
  } catch {
    return undefined
  }
  const trees = attrs.trees
  if (!Array.isArray(trees) || !trees.every((t): t is string => typeof t === 'string')) {
    throw error('vessels has no attribute trees, the names of the trees')
  }
  const [start, end, radius, treeArray] = await Promise.all([
    wholeFloat64(openArray, 'vessels/start'),
    wholeFloat64(openArray, 'vessels/end'),
    wholeFloat64(openArray, 'vessels/radius'),
    openArray('vessels/tree'),
  ])
  let tree: Uint32Array | undefined
  for (const dtype of ['uint8', 'uint16', 'uint32'] as const) {
    if (treeArray.is(dtype)) tree = Uint32Array.from((await zarr.get(treeArray, null)).data)
  }
  if (!tree) throw error(`vessels/tree is ${treeArray.dtype}, not an unsigned integer`)
  const n = radius.length
  if (start.length !== 3 * n || end.length !== 3 * n || tree.length !== n) {
    throw error('vessels: start, end, radius and tree are of different lengths')
  }
  return { start, end, radius, tree, trees }
}

async function readTotals(
  root: Root,
  openArray: OpenArray,
  error: (message: string) => Error,
): Promise<Totals> {
  let names: string[]
  try {
    const attrs = (await zarr.open.v3(root.resolve('totals'), { kind: 'group' })).attrs
    const n = (attrs as Record<string, unknown>).names
    names = Array.isArray(n) ? n.filter((x): x is string => typeof x === 'string') : []
  } catch {
    return { time: new Float64Array(), series: [] }
  }
  const time = await wholeFloat64(openArray, 'totals/time')
  const series = await Promise.all(
    names.map(async (name) => {
      const array = await openArray(`totals/${name}`)
      if (!array.is('float64')) throw error(`totals/${name} is not float64`)
      const values = (await zarr.get(array, null)).data
      if (values.length !== time.length) {
        throw error(
          `totals/${name} has ${String(values.length)} values for ${String(time.length)} times`,
        )
      }
      const a = array.attrs as Record<string, unknown>
      return {
        name,
        units: typeof a.units === 'string' ? a.units : '',
        description: typeof a.description === 'string' ? a.description : '',
        values,
      }
    }),
  )
  return { time, series }
}
