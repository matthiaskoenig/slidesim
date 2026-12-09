// The voxel viewer's store access (voxel/store/): a result/3 store of scripts/fixture-voxel.ts,
// served over HTTP by scripts/serve.ts as the viewer reads it, and the same directory through a
// File System Access handle (the local folder of the viewer), faked here over node:fs.
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import {
  exampleProvenance,
  fixtureVoxel,
  GED_INFO,
  levelDims,
  MRI_INFO,
  type VoxelFixture,
} from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { openZarrResult } from '../src/source/zarr'
import { openVoxelStore } from '../voxel/store/open'

/** An analytic field: exact in float32 for the small integers it takes. */
const value = (level: number, t: number, x: number, y: number, z: number): number =>
  level * 1000 + t * 100 + x + 3 * y + 7 * z

const FIXTURE: VoxelFixture = {
  grid: { minUm: [10, 20, 30], voxelUm: 50, dims: [70, 66, 40] },
  times: [0, 10, 20],
  fields: [
    {
      name: 'ged',
      levels: 2,
      value,
      // chunk (1, 0, 0) of level 0 at t = 1 is absent (all NaN in the engine's stores)
      chunk: (level, t, cx, cy, cz) =>
        !(level === 0 && t === 1 && cx === 1 && cy === 0 && cz === 0),
      units: 'mM',
    },
    {
      name: 'mri',
      levels: 2,
      value: () => 0.25,
      // level 0 only at the first time, as voxel.images writes it
      written: (level, t) => level > 0 || t === 0,
    },
  ],
  properties: [{ name: 'pressure', levels: 2, value: (level, x) => 400 + level + x, units: 'Pa' }],
  vessels: {
    start: [0, 0, 0, 100, 0, 0],
    end: [100, 0, 0, 200, 50, 0],
    radius: [20, 10],
    tree: [0, 3],
    trees: ['A', 'P', 'V', 'B'],
    values: { ged: (t, i) => t + i / 10 },
  },
  totals: { time: [0, 5, 10, 15, 20], series: { 'ged_bile.outflow.B_root': [0, 1, 2, 3, 4] } },
}

/** The store with the record of its run, the images' descriptions and the stored inputs. */
const RECORDED: VoxelFixture = {
  ...FIXTURE,
  fields: FIXTURE.fields.map((f) => ({ ...f, info: f.name === 'ged' ? GED_INFO : MRI_INFO })),
  provenance: exampleProvenance(FIXTURE.grid),
  inputs: {
    'inputs/voxel.study.json': '{"version": "study/1"}\n',
    'inputs/voxel.scene.json': '{"version": "scene/1"}\n',
  },
}

let dir: string
let server: Served
let url: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'slidesim-voxel-store-'))
  await fixtureVoxel(join(dir, 'result.zarr'), FIXTURE)
  await fixtureVoxel(join(dir, 'other.zarr'), { ...FIXTURE, contract: 'result/2' })
  await fixtureVoxel(join(dir, 'recorded.zarr'), RECORDED)
  server = await serve(dir)
  url = `${server.url}result.zarr`
})

afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

describe('voxel store', () => {
  test('the_meta_of_a_store_reads_its_grid_times_images_and_ranges', async () => {
    const store = await openVoxelStore(url)
    const { meta } = store
    expect(meta.grid).toEqual({ minUm: [10, 20, 30], voxelUm: 50, dims: [70, 66, 40] })
    expect(meta.times).toEqual([0, 10, 20])
    expect(meta.fields.map((f) => f.name)).toEqual(['ged', 'mri'])
    expect(meta.properties.map((p) => p.name)).toEqual(['pressure'])
    const ged = meta.fields[0]
    expect(ged?.levels.map((l) => l.shape)).toEqual([
      [3, 40, 66, 70],
      [3, 20, 33, 35],
    ])
    expect(ged?.levels[1]?.scaleUm).toBe(100)
    expect(ged?.units).toBe('mM')
    // level 0 at t = 0: the field's values over the whole grid
    expect(ged?.levels[0]?.ranges[0]).toEqual([0, 69 + 3 * 65 + 7 * 39])
    const mri = meta.fields[1]
    expect(mri?.levels[0]?.ranges).toEqual([[0.25, 0.25], null, null])
    expect(meta.properties[0]?.levels[0]?.ranges).toEqual([[400, 469]])
  })

  test('a_store_s_provenance_and_image_infos_are_read', async () => {
    for (const source of [
      `${server.url}recorded.zarr`,
      fakeDirectory(join(dir, 'recorded.zarr')),
    ]) {
      const store = await openVoxelStore(source)
      expect(store.meta.provenance).toEqual(exampleProvenance(FIXTURE.grid))
      expect(store.meta.fields.map((f) => f.info)).toEqual([GED_INFO, MRI_INFO])
      // a property without a description reads as one without
      expect(store.meta.properties[0]?.info).toBeUndefined()
      const study = await store.input('inputs/voxel.study.json')
      expect(await study.text()).toBe('{"version": "study/1"}\n')
      await expect(store.input('inputs/missing.json')).rejects.toThrow(/inputs\/missing\.json/)
      // a path outside inputs/ is not an input
      await expect(store.input('zarr.json')).rejects.toThrow(/not an input/)
      await expect(store.input('inputs/../zarr.json')).rejects.toThrow(/not an input/)
    }
    const http = await openVoxelStore(`${server.url}recorded.zarr`)
    expect(http.inputUrl('inputs/voxel.study.json')).toBe(
      `${server.url}recorded.zarr/inputs/voxel.study.json`,
    )
    const folder = await openVoxelStore(fakeDirectory(join(dir, 'recorded.zarr')))
    expect(folder.inputUrl('inputs/voxel.study.json')).toBeUndefined()
  })

  test('a_store_without_them_reads_as_not_recorded', async () => {
    const store = await openVoxelStore(url)
    expect(store.meta.provenance).toBeUndefined()
    expect([...store.meta.fields, ...store.meta.properties].map((i) => i.info)).toEqual([
      undefined,
      undefined,
      undefined,
    ])
    await expect(store.input('inputs/voxel.study.json')).rejects.toThrow(/inputs/)
  })

  test('a_chunk_reads_the_values_the_fixture_wrote', async () => {
    const store = await openVoxelStore(url)
    for (const level of [0, 1]) {
      const dims = levelDims(FIXTURE.grid.dims, level)
      // level 0: the second brick along x; level 1 (35 voxels along x): its only brick
      const bx = level === 0 ? 1 : 0
      const data = await store.chunk('ged', level, 2, [bx, 0, 0])
      expect(data).toBeInstanceOf(Float32Array)
      if (!(data instanceof Float32Array)) return
      // a brick is 64^3 float32 whatever the edge of the grid: voxels past the edge are NaN; one
      // comparison of the whole brick (an expect per voxel is too slow on a loaded machine)
      expect(data.length).toBe(64 ** 3)
      const want = new Float32Array(64 ** 3).fill(NaN)
      for (let z = 0; z < Math.min(64, dims[2]); z++)
        for (let y = 0; y < Math.min(64, dims[1]); y++)
          for (let x = 0; x < 64; x++) {
            const gx = 64 * bx + x
            if (gx < dims[0]) want[(z * 64 + y) * 64 + x] = value(level, 2, gx, y, z)
          }
      const differs = data.findIndex((v, i) => !Object.is(v, want[i]))
      expect(differs).toBe(-1)
    }
  })

  test('an_absent_chunk_reads_absent', async () => {
    const store = await openVoxelStore(url)
    expect(await store.chunk('ged', 0, 1, [1, 0, 0])).toBe('absent')
    expect(await store.chunk('mri', 0, 1, [0, 0, 0])).toBe('absent')
  })

  test('a_property_chunk_reads_its_values', async () => {
    const store = await openVoxelStore(url)
    const data = await store.chunk('pressure', 0, null, [0, 0, 0])
    if (!(data instanceof Float32Array)) throw new Error('no data')
    expect(data[5]).toBe(405)
  })

  test('a_store_of_another_contract_is_refused_naming_it', async () => {
    await expect(openVoxelStore(`${server.url}other.zarr`)).rejects.toThrow(/result\/2/)
  })

  test('the_vessels_and_their_lumen_values_read', async () => {
    const store = await openVoxelStore(url)
    const vessels = await store.vessels()
    expect(vessels?.trees).toEqual(['A', 'P', 'V', 'B'])
    expect(Array.from(vessels?.radius ?? [])).toEqual([20, 10])
    expect(Array.from(vessels?.tree ?? [])).toEqual([0, 3])
    const values = await store.vesselValues('ged', 2)
    expect(Array.from(values ?? [])).toEqual([2, Math.fround(2.1)])
    expect(await store.vesselValues('mri', 0)).toBeUndefined()
  })

  test('the_totals_read_over_their_own_times', async () => {
    const store = await openVoxelStore(url)
    const totals = await store.totals()
    expect(Array.from(totals.time)).toEqual([0, 5, 10, 15, 20])
    expect(totals.series.map((s) => s.name)).toEqual(['ged_bile.outflow.B_root'])
    expect(Array.from(totals.series[0]?.values ?? [])).toEqual([0, 1, 2, 3, 4])
  })

  test('a_missing_file_is_a_failed_brick', async () => {
    const copy = join(dir, 'copy.zarr')
    await fixtureVoxel(copy, FIXTURE)
    const store = await openVoxelStore(`${server.url}copy.zarr`)
    // a 404 is what an absent chunk looks like over HTTP; a chunk whose bytes do not decode (a run
    // still writing it, a damaged file) is a failure naming the image
    await writeFile(join(copy, 'fields', 'ged', '1', 'c', '0', '0', '0', '0'), 'not zstd')
    await expect(store.chunk('ged', 1, 0, [0, 0, 0])).rejects.toThrow(/fields\/ged\/1/)
  })

  test('a_folder_store_reads_the_same_chunks', async () => {
    const store = await openVoxelStore(fakeDirectory(join(dir, 'result.zarr')))
    expect(store.meta.times).toEqual([0, 10, 20])
    const data = await store.chunk('ged', 0, 0, [0, 0, 0])
    if (!(data instanceof Float32Array)) throw new Error('no data')
    expect(data[(1 * 64 + 2) * 64 + 3]).toBe(value(0, 0, 3, 2, 1))
    expect(await store.chunk('ged', 0, 1, [1, 0, 0])).toBe('absent')
  })

  test('the_test_server_answers_a_range_with_206', async () => {
    // a sharded store reads its chunks as byte ranges of a shard (the engine's stores)
    const key = `${url}/zarr.json`
    const whole = await (await fetch(key)).text()
    const part = await fetch(key, { headers: { Range: 'bytes=2-9' } })
    expect(part.status).toBe(206)
    expect(part.headers.get('content-range')).toBe(`bytes 2-9/${String(whole.length)}`)
    expect(await part.text()).toBe(whole.slice(2, 10))
    const suffix = await fetch(key, { headers: { Range: 'bytes=-5' } })
    expect(await suffix.text()).toBe(whole.slice(-5))
  })

  test('the_test_server_answers_the_preflight_of_a_suffix_range', async () => {
    // a suffix range (`bytes=-n`, the index of a shard) is no simple header of CORS: a browser
    // asks a server of another origin first, and a store it may not read fails every brick
    const key = `${url}/zarr.json`
    const preflight = await fetch(key, {
      method: 'OPTIONS',
      headers: {
        Origin: 'http://127.0.0.1:1',
        'Access-Control-Request-Method': 'GET',
        'Access-Control-Request-Headers': 'range',
      },
    })
    expect(preflight.status).toBe(204)
    expect(preflight.headers.get('access-control-allow-origin')).toBe('*')
    expect(preflight.headers.get('access-control-allow-methods')).toBe('GET, HEAD')
    expect(preflight.headers.get('access-control-allow-headers')).toBe('range')
  })

  test('a_host_as_github_pages_gives_a_head_the_gzipped_length_and_a_suffix_the_file_s_bytes', async () => {
    // the server's Pages mode, as the site test uses it: why a shard's index is read by a suffix
    const pages = await serve(dir, { gzip: true })
    try {
      const key = `${pages.url}result.zarr/zarr.json`
      const whole = await readFile(join(dir, 'result.zarr', 'zarr.json'))
      const head = await fetch(key, { method: 'HEAD', headers: { 'Accept-Encoding': 'gzip' } })
      expect(head.headers.get('content-encoding')).toBe('gzip')
      expect(Number(head.headers.get('content-length'))).not.toBe(whole.length)
      const suffix = await fetch(key, {
        headers: { Range: 'bytes=-5', 'Accept-Encoding': 'identity' },
      })
      expect(suffix.status).toBe(206)
      expect(Buffer.from(await suffix.arrayBuffer())).toEqual(whole.subarray(whole.length - 5))
    } finally {
      await pages.close()
    }
  })

  test('today_s_viewer_refuses_result_3_with_a_link', async () => {
    // the viewer of result/2 names the voxel viewer's page for the store
    await expect(openZarrResult(url)).rejects.toThrow(/voxel viewer \(voxel\.html\?store=/)
  })

  const REAL = '/datam2/workspaces/slidesim-bile-runs/bile-200um/result.zarr'
  test.skipIf(!existsSync(REAL))('the_real_bile_store_opens', async () => {
    const store = await openVoxelStore(fakeDirectory(REAL))
    expect(store.meta.fields.map((f) => f.name)).toEqual(['ged', 'ged_bile', 'cells.ged', 'mri'])
    expect(store.meta.times.length).toBe(181)
    expect(store.meta.fields[0]?.levels.length).toBe(4)
    const data = await store.chunk('ged', 1, 60, [1, 1, 0])
    if (!(data instanceof Float32Array)) throw new Error('no data')
    expect(data.some((v) => Number.isFinite(v) && v > 0)).toBe(true)
  })
})

/**
 * A File System Access directory handle over a directory of node:fs: the methods the viewer's
 * folder store calls (`getDirectoryHandle`, `getFileHandle`, `getFile`), a missing entry a
 * `NotFoundError` as in the browser.
 */
function fakeDirectory(path: string): FileSystemDirectoryHandle {
  const notFound = (name: string): Error => {
    const error = new Error(`${name} not found`)
    error.name = 'NotFoundError'
    return error
  }
  const handle = {
    kind: 'directory',
    name: path.split('/').pop() ?? '',
    async getDirectoryHandle(name: string) {
      const child = join(path, name)
      if (!existsSync(child) || !(await stat(child)).isDirectory()) throw notFound(name)
      return fakeDirectory(child)
    },
    async getFileHandle(name: string) {
      const child = join(path, name)
      if (!existsSync(child) || !(await stat(child)).isFile()) throw notFound(name)
      return {
        kind: 'file',
        name,
        getFile: async () => new File([await readFile(child)], name),
      }
    },
    async *entries() {
      for (const name of await readdir(path)) yield [name, null]
    },
  }
  return handle as unknown as FileSystemDirectoryHandle
}
