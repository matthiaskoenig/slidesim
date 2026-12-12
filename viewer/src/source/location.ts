// Where a store is read from: a URL over HTTP (zarrita's FetchStore, a shard's index by a suffix
// range through indexFetch), a local folder (FolderStore, File System Access) or a readable the
// page holds (a run in the browser). The sources of both kinds of store read through it, and
// openResult (open.ts) reads the root's zarr.json with it to tell them apart.
import * as zarr from 'zarrita'
import { FolderStore } from '../../voxel/store/folder-store'
import { indexFetch, type RequestFetch } from './index-fetch'
import type { StoreLocation } from './types'

/** What a refusal of a store of before the rename says it was written by (and what to do). */
export const PRE_VOXSTRATA_REFUSED = 'written by slidesim: rerun it with voxstrata' // voxstrata-rename: keep

/**
 * The contract of a store written before the rename (a root `version`, or the contract under the
 * old key), or undefined where the root is not such a store.
 */
export function preVoxstrataContract(attributes: Record<string, unknown>): string | undefined {
  if (attributes.version === 'result/2') return 'result/2' // voxstrata-rename: keep
  const old = attributes.slidesim as { contract?: unknown } | undefined // voxstrata-rename: keep
  if (old?.contract === 'result/3') return 'result/3' // voxstrata-rename: keep
  return undefined
}

/** The `href` of a store the page holds, which has no URL and no folder. */
export const IN_MEMORY = 'a store in memory'

/** A store's reader and where it is. */
export interface StoreReader {
  store: zarr.AsyncReadable
  /** The store's URL (absolute), the name of its folder, or `IN_MEMORY`. */
  href: string
  /** Whether `href` is the store's URL, from which its files can be fetched. */
  url: boolean
}

/** The options of a request read past any HTTP cache (a store a run is writing changes). */
export type ReadOptions = { signal?: AbortSignal } & RequestInit
export const NO_STORE: ReadOptions = { cache: 'no-store' }

/** Whether `at` is a local folder (a readable has no directories to walk). */
export function isFolder(at: StoreLocation): at is FileSystemDirectoryHandle {
  return typeof at === 'object' && 'getDirectoryHandle' in at
}

/**
 * The reader of the store at `location`: a URL relative to the page in a browser, its every
 * request through `fetch` where given (to count, authenticate or remap them).
 */
export function readerOf(
  at: StoreLocation,
  fetch?: RequestFetch | typeof globalThis.fetch,
): StoreReader {
  if (typeof at === 'string') {
    // the page's location, or a worker's
    const href = new URL(at, typeof location === 'undefined' ? undefined : location.href).href
    // a shard's index by a suffix range (`bytes=-n`), not by a HEAD's length: a host that gzips
    // (GitHub Pages) answers a HEAD with the gzipped length, while the browser asks a range for
    // the file's own bytes (docs/viewer.md)
    const store = new zarr.FetchStore(href, { useSuffixRequest: true, fetch: indexFetch(fetch) })
    return { store, href, url: true }
  }
  if (isFolder(at)) return { store: new FolderStore(at), href: at.name, url: false }
  return { store: at, href: IN_MEMORY, url: false }
}

/** The root node of a store, its `zarr.json`. */
export interface RootNode {
  zarr_format: 3
  node_type: 'group'
  attributes: Record<string, unknown>
}

/**
 * The root node of the store of `reader`, read past any HTTP cache and checked to be a Zarr v3
 * group; rejects naming `what` is looked for (`result/4 store`) where it is not there.
 */
export async function readRoot(reader: StoreReader, what: string): Promise<RootNode> {
  const { store, href } = reader
  let bytes: Uint8Array | undefined
  try {
    bytes = await store.get('/zarr.json', NO_STORE)
  } catch (error) {
    // fetch rejects with a TypeError, and says no more, where the network or the server's CORS
    // headers keep the response from the page
    const reason =
      error instanceof TypeError
        ? 'the URL is unreachable, or its server does not let this page read it (CORS)'
        : String(error)
    throw new Error(`cannot read the ${what} at ${href}: ${reason}`, { cause: error })
  }
  if (!bytes) throw new Error(`no ${what} at ${href} (no zarr.json)`)
  let root: { zarr_format?: unknown; node_type?: unknown; attributes?: unknown }
  try {
    root = JSON.parse(new TextDecoder().decode(bytes)) as typeof root
  } catch {
    throw new Error(`the ${what} at ${href}: zarr.json is not JSON`)
  }
  if (root.zarr_format !== 3 || root.node_type !== 'group') {
    throw new Error(`the ${what} at ${href}: the root is not a Zarr v3 group`)
  }
  const attributes = root.attributes
  return {
    zarr_format: 3,
    node_type: 'group',
    attributes:
      typeof attributes === 'object' && attributes !== null && !Array.isArray(attributes)
        ? (attributes as Record<string, unknown>)
        : {},
  }
}
