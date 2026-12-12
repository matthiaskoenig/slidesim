// The voxel viewer's store access (voxel/store/): a result/5 store of scripts/fixture-voxel.ts,
// served over HTTP by scripts/serve.ts as the viewer reads it, and the same directory through a
// File System Access handle (the local folder of the viewer), faked here over node:fs.
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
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
import { fakeDirectory } from './fake-directory'
import { openZarrResult } from '../src/source/zarr'
import { type ImageInfo, type Provenance, provenanceOf } from '../voxel/store/meta'
import { inputUrlOf, openVoxelStore } from '../voxel/store/open'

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

/** A record with damaged sections, as a store of a broken writer could hold it. */
const DAMAGED: VoxelFixture = (() => {
  const record = exampleProvenance(FIXTURE.grid) as unknown as Record<
    string,
    Record<string, unknown>
  >
  delete record.composition?.pieces
  if (record.engine) record.engine.cuda = 'yes'
  const fields = record.runtimes?.fields as Record<string, unknown>[] | undefined
  if (fields?.[0]) fields[0].plan_s = '0.04'
  const ged = JSON.parse(JSON.stringify(GED_INFO)) as { derivation: { parameters: object[] } }
  ged.derivation.parameters[0] = { name: 'porosity', value: '0.15', units: '', source: null }
  return {
    ...RECORDED,
    fields: FIXTURE.fields.map((f) => ({
      ...f,
      info: f.name === 'ged' ? (ged as unknown as ImageInfo) : MRI_INFO,
    })),
    provenance: record as unknown as Provenance,
  }
})()

let dir: string
let server: Served
let url: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-store-'))
  await fixtureVoxel(join(dir, 'result.zarr'), FIXTURE)
  await fixtureVoxel(join(dir, 'other.zarr'), { ...FIXTURE, contract: 'result/4' })
  await fixtureVoxel(join(dir, 'nokey.zarr'), FIXTURE)
  const rootFile = join(dir, 'nokey.zarr', 'zarr.json')
  const root = JSON.parse(await readFile(rootFile, 'utf8')) as {
    attributes: Record<string, unknown>
  }
  delete root.attributes.voxstrata
  await writeFile(rootFile, JSON.stringify(root))
  await fixtureVoxel(join(dir, 'recorded.zarr'), RECORDED)
  await fixtureVoxel(join(dir, 'damaged.zarr'), DAMAGED)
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
      // values the store's JSON holds, each section read
      const p = store.meta.provenance
      expect(p?.simulation?.study).toEqual({
        name: 'voxel.study.json',
        sha256: 'd361c8f80f676f89c1f330052c8a10793f7e2cf92468c68baef812719b103e78',
        bytes: 1938,
        stored: 'inputs/voxel.study.json',
      })
      expect(p?.simulation?.vessels?.stored).toBeNull()
      expect(p?.engine?.commit).toBe('ede008a9dea0d6637c2647cf19f252d2aae97761')
      expect(p?.engine?.cuda).toBe(true)
      expect(p?.voxels?.dims).toEqual([70, 66, 40])
      expect(p?.voxels?.levels).toEqual([
        [70, 66, 40],
        [35, 33, 20],
      ])
      expect(p?.composition?.pieces).toEqual({ A: 332, B: 394, P: 391, V: 396 })
      expect(p?.composition?.bile_um3).toBe(938944453125)
      expect(p?.settings?.version).toBe('study/1')
      expect(p?.run?.command[0]).toBe('voxstrata')
      expect(p?.run?.precision_used).toBe('double')
      expect(p?.runtimes?.phases.transport).toBe(27.902938984)
      expect(p?.runtimes?.fields.map((f) => f.field)).toEqual(['ged', 'ged_bile'])
      expect(p?.infrastructure?.memory_bytes).toBe(67093458944)
      expect(p?.infrastructure?.devices).toEqual([])
      const [ged, mri] = store.meta.fields.map((f) => f.info)
      expect(ged?.long_name).toBe('ged in the blood')
      expect(ged?.units).toBe('mM')
      expect(ged?.derivation.level).toBeNull()
      expect(mri?.kind).toBe('observation')
      expect(mri?.units).toBe('')
      expect(mri?.derivation.level).toBe(1)
      expect(mri?.derivation.inputs[1]).toEqual({
        name: 'cells.ged',
        compartment: 'cells',
        role: 'agent concentration',
      })
      const r1 = mri?.derivation.parameters.find((q) => q.name === 'r1 of ged in blood')
      expect(r1?.value).toBe(6.4)
      expect(r1?.units).toBe('1/(mM s)')
      expect(r1?.source?.doi).toBe('10.1002/nbm.4401')
      expect(mri?.derivation.parameters.at(-1)?.source).toBeNull()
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

  test('a_damaged_section_of_a_record_reads_as_not_recorded_the_others_as_written', async () => {
    const store = await openVoxelStore(`${server.url}damaged.zarr`)
    const p = store.meta.provenance
    // composition lacks pieces, engine has a cuda of the wrong type, a field's runtime a string
    expect(p?.composition).toBeUndefined()
    expect(p?.engine).toBeUndefined()
    expect(p?.runtimes).toBeUndefined()
    expect(p?.voxels?.voxels).toBe(70 * 66 * 40)
    expect(p?.run?.threads).toBe(4)
    expect(p?.infrastructure?.host).toBe('mk-op1')
    // an image whose description has a parameter of the wrong type reads as one without
    expect(store.meta.fields.map((f) => f.info?.long_name)).toEqual([undefined, 'MRI signal'])
  })

  test('a_run_not_ended_reads_its_runtimes_as_null', () => {
    const record = { ...exampleProvenance(FIXTURE.grid), runtimes: null }
    expect(provenanceOf(record)?.runtimes).toBeNull()
    expect(provenanceOf({ ...record, runtimes: 'none' })?.runtimes).toBeUndefined()
    expect(provenanceOf('a record')).toBeUndefined()
  })

  test('a_lobule_s_record_without_a_vessel_set_reads_its_simulation', () => {
    // a run of ideal lobules has no vessel set: its simulation reads with vessels null, and
    // its held voxels (the veins') as its composition holds them
    const example = exampleProvenance(FIXTURE.grid)
    const record = {
      ...example,
      simulation: { ...example.simulation, vessels: null },
      composition: { ...example.composition, held_voxels: 296 },
    }
    const p = provenanceOf(record)
    expect(p?.simulation?.vessels).toBeNull()
    expect(p?.simulation?.study.name).toBe(example.simulation.study.name)
    expect(p?.composition?.held_voxels).toBe(296)
  })

  test('an_input_s_url_keeps_the_store_s_query_and_resolves_against_the_page', () => {
    expect(inputUrlOf('https://h/a/result.zarr?sig=1', 'inputs/s s.json')).toBe(
      'https://h/a/result.zarr/inputs/s%20s.json?sig=1',
    )
    expect(inputUrlOf('https://h/a/result.zarr/', 'inputs/x.xml')).toBe(
      'https://h/a/result.zarr/inputs/x.xml',
    )
    expect(inputUrlOf('runs/result.zarr', 'inputs/x.xml', 'https://h/viewer/voxel.html?v=1')).toBe(
      'https://h/viewer/runs/result.zarr/inputs/x.xml',
    )
    expect(inputUrlOf('https://h/result.zarr', 'zarr.json')).toBeUndefined()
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

  test('a_store_opened_with_the_meta_of_another_opening_reads_only_the_arrays_it_reads', async () => {
    // the decoding workers open the store with the meta the page read: none of the root's, the
    // images' or their levels' metadata again, only the array of a chunk they read
    const opened = await openVoxelStore(url)
    const asked: string[] = []
    const counting: typeof fetch = (input, init) => {
      asked.push(new URL(input instanceof Request ? input.url : String(input)).pathname)
      return fetch(input, init)
    }
    const store = await openVoxelStore(url, { fetch: counting, meta: opened.meta })
    expect(store.meta).toEqual(opened.meta)
    expect(asked).toEqual([])
    const data = await store.chunk('ged', 1, 2, [0, 0, 0])
    expect(data).toEqual(await opened.chunk('ged', 1, 2, [0, 0, 0]))
    expect(asked.filter((path) => path.endsWith('zarr.json'))).toEqual([
      '/result.zarr/fields/ged/1/zarr.json',
    ])
  })

  test('a_chunk_read_into_a_brick_given_fills_that_brick', async () => {
    // the decoding workers read into the buffers the page gave back: no new brick a chunk
    const store = await openVoxelStore(url)
    const into = new Float32Array(64 ** 3).fill(12345)
    const data = await store.chunk('ged', 1, 2, [0, 0, 0], undefined, into)
    expect(data === into, 'the brick given').toBe(true)
    const want = await store.chunk('ged', 1, 2, [0, 0, 0])
    if (!(want instanceof Float32Array)) throw new Error('no data')
    // one comparison of the whole brick (a diff of 64^3 values takes minutes)
    expect(into.findIndex((v, i) => !Object.is(v, want[i]))).toBe(-1)
    // an absent chunk leaves it to be used again
    expect((await store.chunk('ged', 0, 1, [1, 0, 0], undefined, into)) === 'absent').toBe(true)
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
    await expect(openVoxelStore(`${server.url}other.zarr`)).rejects.toThrow(/result\/4/)
  })

  test('the_root_check_names_the_voxstrata_key', async () => {
    await expect(openVoxelStore(`${server.url}nokey.zarr`)).rejects.toThrow(/voxstrata/)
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

  test('the_source_of_result_2_refuses_result_3_naming_it', async () => {
    // openResult opens a result/5 store as a voxel source: the mesh source names what it found,
    // and no other page
    const refused = openZarrResult(url)
    await expect(refused).rejects.toThrow(/a result\/5 store of the voxel engine, not result\/4/)
    await expect(refused).rejects.not.toThrow(/voxel\.html/)
  })

  // the reference run at 200 um (docs/viewer.md, "The reference runs"), where the perf gates find
  // it: VOXSTRATA_VOXEL_STORE, else the workstation's copy
  const REAL =
    process.env.VOXSTRATA_VOXEL_STORE ??
    '/datam2/workspaces/slidesim-reference/bile-200um/result.zarr'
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
