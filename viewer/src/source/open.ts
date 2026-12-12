// Opens a store by what it is: its root's zarr.json, read once, names it. A result/4 store
// (`version: 'result/4'`) opens as a mesh source (zarr.ts), a result/5 store of the voxel engine
// (`voxstrata.contract: 'result/5'`) as a voxel source (voxel.ts); anything else is refused, naming
// what was found.
import type { RequestFetch } from './index-fetch'
import { preVoxstrataContract, PRE_VOXSTRATA_REFUSED, readerOf, readRoot } from './location'
import type { ResultSource, StoreLocation } from './types'
import { openVoxelSource } from './voxel'
import { openZarrResult } from './zarr'

export { PRE_VOXSTRATA_REFUSED }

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
  const { version, voxstrata } = root.attributes as {
    version?: unknown
    voxstrata?: { contract?: unknown }
  }
  if (version === 'result/4') return openZarrResult(location, { ...options, root })
  if (voxstrata?.contract === 'result/5') {
    return openVoxelSource(location, { ...options, root })
  }
  const before = preVoxstrataContract(root.attributes)
  if (before !== undefined) {
    throw new Error(`the store at ${reader.href}: ${before}, ${PRE_VOXSTRATA_REFUSED}`)
  }
  const found =
    version !== undefined
      ? `version ${JSON.stringify(version)}`
      : voxstrata?.contract !== undefined
        ? `contract ${JSON.stringify(voxstrata.contract)}`
        : 'no version'
  const rerun = version === 'result/1' ? ': rerun it with this voxstrata' : ''
  throw new Error(`the store at ${reader.href}: ${found}, neither result/4 nor result/5${rerun}`)
}
