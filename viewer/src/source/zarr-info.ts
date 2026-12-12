// The fixed properties (`properties/`), the totals over time (`totals/`) and the run information
// (`run`) of a result/4 store (docs/contracts.md), read by the store's source (zarr.ts) only where
// the root attributes name them. The properties are read whole at the opening (written once,
// with the mesh); the totals and the run information when asked for, again once more times are
// written (`voxstrata run` rewrites them at each output time and at its end), past any HTTP cache.
// A group names its arrays in its attribute `names`: a reader over HTTP cannot list a group.
import type * as zarr from 'zarrita'
import type { Property, ResultMeta, RunInfo, Total, Totals } from './types'

/** How the readers reach the store: given by the source, which owns its requests. */
export interface StoreAccess {
  /** The attributes of the group `path`; rejects naming it when the store has no such group. */
  group(path: string, fresh?: boolean): Promise<Record<string, unknown>>
  /** The float64 array `path` of one dimension, opened (its metadata read). */
  array(path: string): Promise<zarr.Array<'float64'>>
  /** An error about the store. */
  error(message: string): Error
}

/** The names a group lists in its attribute `names`. */
async function namesOf(access: StoreAccess, group: string): Promise<string[]> {
  const { names } = await access.group(group)
  if (!Array.isArray(names) || !names.every((n): n is string => typeof n === 'string')) {
    throw access.error(`${group} has no attribute names, the names of its arrays`)
  }
  return names
}

/** A text attribute of `array`, empty where it has none. */
function text(array: zarr.Array<'float64'>, key: string): string {
  const value = array.attrs[key]
  return typeof value === 'string' ? value : ''
}

/** The values of `array` in its one chunk (the whole of it), read past any HTTP cache. */
async function chunkOf(
  array: zarr.Array<'float64'>,
  fresh: boolean,
  signal?: AbortSignal,
): Promise<Float64Array> {
  const n = array.shape[0] ?? 0
  if (n === 0) return new Float64Array(0)
  const options: { cache?: RequestCache; signal?: AbortSignal } = fresh ? { cache: 'no-store' } : {}
  if (signal) options.signal = signal
  const chunk = await array.getChunk([0], options)
  return chunk.data.length === n ? chunk.data : chunk.data.slice(0, n)
}

/**
 * The fixed properties, in the order of the group's `names`, each of a `location` of the mesh
 * (`checkProperties` checks their lengths once the mesh is read, which this reads beside).
 */
export async function readProperties(access: StoreAccess): Promise<Property[]> {
  const names = await namesOf(access, 'properties')
  return Promise.all(
    names.map(async (name): Promise<Property> => {
      const path = `properties/${name}`
      const array = await access.array(path)
      const location = text(array, 'location')
      if (location !== 'cell' && location !== 'point') {
        throw access.error(`${path}: location ${location || 'none'}, not cell or point`)
      }
      if (array.chunks[0] !== array.shape[0]) {
        throw access.error(`${path} is not in one chunk`)
      }
      const values = await chunkOf(array, false)
      return {
        name,
        units: text(array, 'units'),
        description: text(array, 'description'),
        location,
        values,
      }
    }),
  )
}

/** Each property has a value per cell or per vertex of a mesh of `V` vertices and `N` cells. */
export function checkProperties(
  access: StoreAccess,
  properties: readonly Property[],
  V: number,
  N: number,
): void {
  for (const { name, location, values } of properties) {
    const [n, of] = location === 'cell' ? [N, 'cells'] : [V, 'vertices']
    if (values.length !== n) {
      const has = String(values.length)
      throw access.error(`properties/${name} has ${has} values for ${String(n)} ${of}`)
    }
  }
}

/**
 * The totals of the store over its output times `times`, as `meta()` has them written: read once
 * per number of times written, NaN for the times not reached.
 */
export function totalsReader(
  access: StoreAccess,
  meta: () => ResultMeta,
  times: Float64Array,
): (signal?: AbortSignal) => Promise<Totals> {
  /** The arrays, opened at the first call (their names fixed at the run's setup). */
  let arrays: Promise<{ name: string; array: zarr.Array<'float64'> }[]> | undefined
  let last: { written: number; read: Promise<Total[]> } | undefined
  const T = () => meta().times.length

  const readAll = async (): Promise<Total[]> => {
    arrays ??= namesOf(access, 'totals').then((names) =>
      Promise.all(
        names.map(async (name) => ({ name, array: await access.array(`totals/${name}`) })),
      ),
    )
    const opened = await arrays
    return Promise.all(
      opened.map(async ({ name, array }) => {
        const path = `totals/${name}`
        const n = array.shape[0] ?? 0
        if (n !== T()) {
          throw access.error(`${path} has ${String(n)} values for ${String(T())} output times`)
        }
        if (array.chunks[0] !== n) throw access.error(`${path} is not in one chunk`)
        return {
          name,
          units: text(array, 'units'),
          description: text(array, 'description'),
          values: await chunkOf(array, true),
        }
      }),
    )
  }

  return async (signal) => {
    signal?.throwIfAborted()
    const written = meta().written
    if (last?.written !== written) {
      const read = readAll()
      const entry = { written, read }
      last = entry
      // a read which failed is made again at the next call
      read.catch(() => {
        if (last === entry) {
          last = undefined
          arrays = undefined
        }
      })
    }
    const series = await last.read
    signal?.throwIfAborted()
    return { time: times, series }
  }
}

/** The keys every run information has, of their JSON types. */
const RUN_KEYS: Record<string, 'string' | 'object' | 'number'> = {
  study_file: 'string',
  study: 'object',
  scene: 'object',
  voxstrata: 'object',
  sbmlsim_core: 'string',
  petsc_options: 'object',
  solver: 'object',
  processes: 'number',
  threads: 'object',
  partition: 'object',
  phases: 'object',
  started: 'string',
}

/** Where the number of threads of a run came from (`ThreadsSummary.source` of the schema). */
const THREAD_SOURCES: readonly string[] = ['cli', 'env', 'default']

/**
 * The run information (the attributes of the group `run`), read once per state of the run
 * (`written` and `complete` of `meta()`): its end and its phases change while it goes on.
 */
export function runReader(
  access: StoreAccess,
  meta: () => ResultMeta,
): (signal?: AbortSignal) => Promise<RunInfo> {
  let last: { state: string; read: Promise<RunInfo> } | undefined
  const readRun = async (): Promise<RunInfo> => {
    const attributes = await access.group('run', true)
    for (const [key, type] of Object.entries(RUN_KEYS)) {
      const value = attributes[key]
      if (typeof value !== type || value === null) {
        throw access.error(`run: ${key} is not a ${type}, the run information of result/4`)
      }
    }
    const threads = attributes.threads as Record<string, unknown>
    if (
      typeof threads.count !== 'number' ||
      typeof threads.source !== 'string' ||
      !THREAD_SOURCES.includes(threads.source)
    ) {
      throw access.error(
        `run: threads is not a count from ${THREAD_SOURCES.join(', ')}, the run information of ` +
          'result/4',
      )
    }
    return attributes as unknown as RunInfo
  }
  return async (signal) => {
    signal?.throwIfAborted()
    const { written, complete } = meta()
    const state = `${String(written)}/${String(complete)}`
    if (last?.state !== state) {
      const entry = { state, read: readRun() }
      last = entry
      entry.read.catch(() => {
        if (last === entry) last = undefined
      })
    }
    const run = await last.read
    signal?.throwIfAborted()
    return run
  }
}
