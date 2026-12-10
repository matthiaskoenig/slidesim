// Opens a store by what it is: its root's zarr.json, read once, names it. A result/2 store
// (`version: 'result/2'`) opens as a mesh source (zarr.ts), a result/3 store of the voxel engine
// (`slidesim.contract: 'result/3'`) as a voxel source (voxel.ts); anything else is refused, naming
// what was found.
import type { RequestFetch } from './index-fetch'
import { readerOf, readRoot } from './location'
import type { ResultSource, StoreLocation } from './types'
import { openVoxelSource } from './voxel'
import { openZarrResult } from './zarr'

export interface OpenResultOptions {
  /** The fetch of every request of the store (to count, authenticate or remap them). */
  fetch?: RequestFetch | typeof fetch
}

/** Opens the store at `location` (a URL, relative to the page, a folder or a readable). */
export async function openResult(
  location: StoreLocation,
  options: OpenResultOptions = {},
): Promise<ResultSource> {
  const reader = readerOf(location, options.fetch)
  const root = await readRoot(reader, 'store')
  const { version, slidesim } = root.attributes as {
    version?: unknown
    slidesim?: { contract?: unknown }
  }
  if (version === 'result/2') return openZarrResult(location, { ...options, root })
  if (slidesim?.contract === 'result/3') {
    return openVoxelSource(location, { ...options, root: root.attributes })
  }
  const found =
    version !== undefined
      ? `version ${JSON.stringify(version)}`
      : slidesim?.contract !== undefined
        ? `contract ${JSON.stringify(slidesim.contract)}`
        : 'no version'
  const rerun = version === 'result/1' ? ': rerun it with this slidesim' : ''
  throw new Error(`the store at ${reader.href}: ${found}, neither result/2 nor result/3${rerun}`)
}
