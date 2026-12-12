// Opening a store by what it is (src/source/open.ts): a result/4 store of scripts/fixture-result.ts
// and a result/5 store of scripts/fixture-voxel.ts, served by scripts/serve.ts as the viewer reads
// them, or read from a local folder; the root's zarr.json tells them apart.
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import { fixtureGrid, writeFixtureResult } from '../scripts/fixture-result'
import { fixtureVoxel } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { openResult } from '../src/source/open'
import { openZarrResult } from '../src/source/zarr'
import { openVoxelStore } from '../voxel/store/open'
import { fakeDirectory } from './fake-directory'

const TIMES = [0, 60, 120]

let dir: string
let server: Served
/** The directory of the result/4 store `mesh/result.zarr`. */
let mesh: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-open-result-'))
  const { vertices, triangles } = fixtureGrid()
  mesh = await writeFixtureResult(join(dir, 'mesh'), {
    vertices,
    triangles,
    times: TIMES,
    written: 3,
  })
  await fixtureVoxel(join(dir, 'voxel.zarr'), {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims: [16, 16, 8] },
    times: TIMES,
    fields: [{ name: 'ged', levels: 1, value: (_level, t, x) => t + x, units: 'mM' }],
  })
  // a store of before 3D results
  const old = await writeFixtureResult(join(dir, 'old'), {
    vertices,
    triangles,
    times: TIMES,
    written: 3,
  })
  const root = JSON.parse(await readFile(join(old, 'zarr.json'), 'utf8')) as {
    attributes: { version: string }
  }
  root.attributes.version = 'result/1'
  await writeFile(join(old, 'zarr.json'), JSON.stringify(root))
  // stores written before the rename: the mesh one by its old version, the voxel one by its old key
  const oldMesh = await writeFixtureResult(join(dir, 'pre-mesh'), {
    vertices,
    triangles,
    times: TIMES,
    written: 3,
  })
  await rewriteRoot(oldMesh, (attributes) => {
    attributes.version = 'result/2' // voxstrata-rename: keep
  })
  await fixtureVoxel(join(dir, 'pre-voxel.zarr'), {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims: [16, 16, 8] },
    times: TIMES,
    fields: [{ name: 'ged', levels: 1, value: (_level, t, x) => t + x, units: 'mM' }],
  })
  await rewriteRoot(join(dir, 'pre-voxel.zarr'), (attributes) => {
    const written = attributes.voxstrata as { contract: string }
    attributes.slidesim = { ...written, contract: 'result/3' } // voxstrata-rename: keep
    delete attributes.voxstrata
  })
  server = await serve(dir)
})

/** Rewrites the attributes of the root `zarr.json` of the store at `store`. */
async function rewriteRoot(
  store: string,
  change: (attributes: Record<string, unknown>) => void,
): Promise<void> {
  const file = join(store, 'zarr.json')
  const root = JSON.parse(await readFile(file, 'utf8')) as {
    attributes: Record<string, unknown>
  }
  change(root.attributes)
  await writeFile(file, JSON.stringify(root))
}

afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** Counts the requests of a source: a fetch wrapper, as `openResult` takes one. */
function counting(): { fetch: (request: Request) => Promise<Response>; urls: string[] } {
  const urls: string[] = []
  return {
    urls,
    fetch: (request) => {
      urls.push(request.url)
      return fetch(request)
    },
  }
}

describe('opening a result', () => {
  test('a_result4_store_opens_as_a_mesh_source', async () => {
    const requests = counting()
    const url = `${server.url}mesh/result.zarr`
    const source = await openResult(url, { fetch: requests.fetch })
    // the root is read once: to tell the kind, and as the mesh source's root attributes
    expect(requests.urls.filter((u) => u === `${url}/zarr.json`)).toHaveLength(1)
    expect(source.kind).toBe('store')
    expect(source.dimension).toBe(2)
    expect(Array.from(source.times)).toEqual(TIMES)
    expect(source.written()).toBe(3)
  })

  test('a_result5_store_opens_as_a_voxel_source', async () => {
    const requests = counting()
    const url = `${server.url}voxel.zarr`
    const source = await openResult(url, { fetch: requests.fetch })
    expect(requests.urls.filter((u) => u === `${url}/zarr.json`)).toHaveLength(1)
    expect(source.kind).toBe('voxel')
    expect(Array.from(source.times)).toEqual(TIMES)
    expect(source.dimension).toBe(3)
    expect(source.layers().map((l) => l.key)).toEqual(['field:ged'])
  })

  test('another_version_is_refused_naming_it', async () => {
    await expect(openResult(`${server.url}old/result.zarr`)).rejects.toThrow(/result\/1/)
    await expect(openResult(`${server.url}missing/result.zarr`)).rejects.toThrow(
      /no store at .*missing\/result\.zarr/,
    )
  })

  test('a_pre_voxstrata_store_is_refused_naming_voxstrata', async () => {
    await expect(openResult(`${server.url}pre-mesh/result.zarr`)).rejects.toThrow(
      /result\/2, written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
    await expect(openResult(`${server.url}pre-voxel.zarr`)).rejects.toThrow(
      /result\/3, written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
    await expect(openResult(fakeDirectory(join(dir, 'pre-mesh', 'result.zarr')))).rejects.toThrow(
      /written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
    await expect(openResult(fakeDirectory(join(dir, 'pre-voxel.zarr')))).rejects.toThrow(
      /written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
  })

  test('the_readers_refuse_a_pre_voxstrata_store_themselves', async () => {
    await expect(openVoxelStore(`${server.url}pre-voxel.zarr`)).rejects.toThrow(
      /result\/3, written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
    await expect(openZarrResult(`${server.url}pre-mesh/result.zarr`)).rejects.toThrow(
      /result\/2, written by slidesim: rerun it with voxstrata/, // voxstrata-rename: keep
    )
  })

  test('a_result4_folder_opens_as_a_mesh_source', async () => {
    const source = await openResult(fakeDirectory(mesh))
    expect(source.kind).toBe('store')
    expect(source.dimension).toBe(2)
    expect(source.href).toBe('result.zarr')
    if (source.kind === 'voxel') throw new Error('not a mesh source')
    expect(Array.from(await source.field('S', 2))).toHaveLength(source.mesh.vertices.length / 2)
  })

  test('a_result5_folder_opens_as_a_voxel_source', async () => {
    const source = await openResult(fakeDirectory(join(dir, 'voxel.zarr')))
    expect(source.kind).toBe('voxel')
    expect(source.href).toBe('voxel.zarr')
  })
})
