// The fixed properties, the totals over time and the run information of a result/4 store
// (`properties/`, `totals/`, `run`), read by the store's source where the root attributes name
// them, and nothing asked for where they do not.
import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import FileSystemStore from '@zarrita/storage/fs'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import * as zarr from 'zarrita'
import {
  FIXTURE_TOTALS,
  fixtureBox3d,
  fixtureProperties,
  fixtureRun,
  fixtureTotal,
  fixtureTotals,
  writeFixtureResult,
} from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import type { MeshSource, RunInfo } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'

/** The run information of a result/4 store: its record's. */
async function infoOf(source: MeshSource): Promise<RunInfo | undefined> {
  const record = await source.record()
  return record?.kind === 'fem' ? record.info : undefined
}

const TIMES = [0, 60, 120, 180]
const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const VOXSTRATA = join(REPO, 'target/release/voxstrata')

/** A grid of `n` x `n` vertices 10 um apart, two counterclockwise triangles per square. */
function grid(n: number): { vertices: Float64Array; triangles: Uint32Array } {
  const vertices: number[] = []
  const triangles: number[] = []
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) vertices.push(10 * j, 10 * i)
  for (let i = 0; i + 1 < n; i++) {
    for (let j = 0; j + 1 < n; j++) {
      const a = i * n + j
      triangles.push(a, a + 1, a + n + 1, a, a + n + 1, a + n)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

/** Counts the requests of the source. */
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

describe('the properties, totals and run information of a result/4 store', () => {
  let dir: string
  let server: Served
  const { vertices, triangles } = grid(4)
  const V = vertices.length / 2
  const N = triangles.length / 3
  const properties = fixtureProperties(2, vertices, triangles)

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-info-'))
    server = await serve(dir)
  })

  afterAll(async () => {
    await server.close()
    await rm(dir, { recursive: true, force: true })
  })

  const write = (name: string, written: number, extra: object = {}) =>
    writeFixtureResult(join(dir, name), {
      vertices,
      triangles,
      times: TIMES,
      written,
      properties,
      totals: fixtureTotals(2, TIMES, written),
      run: fixtureRun(2, written === TIMES.length),
      ...extra,
    })
  const open = (name: string, options = {}) =>
    openZarrResult(`${server.url}${name}/result.zarr`, options)

  test('zarr_source_reads_the_properties_at_the_opening', async () => {
    await write('props', 4)
    const source = await open('props')
    expect(source.meta.properties).toBe(true)
    const read = source.properties ?? []
    expect(read.map((p) => p.name)).toEqual(['mesh.volume', 'zonation', 'S.diffusion'])
    for (const [i, p] of read.entries()) {
      const want = properties[i]
      expect(p.units).toBe(want?.units)
      expect(p.description).toBe(want?.description)
      expect(p.location).toBe(want?.location)
      expect(Array.from(p.values)).toEqual(Array.from(want?.values ?? []))
      expect(p.values.length).toBe(p.location === 'cell' ? N : V)
    }
    // the cells of the grid are 50 um^2 each
    expect(read[0]?.values.every((v) => v === 50)).toBe(true)
  })

  test('zarr_source_reads_the_totals_as_far_as_written', async () => {
    await write('partial', 2)
    const source = await open('partial')
    const totals = (await source.totals?.())?.series ?? []
    expect(totals.map((t) => t.name)).toEqual([...FIXTURE_TOTALS])
    const amount = totals[0]
    expect(amount?.units).toBe('mM*um^2')
    expect(totals[1]?.units).toBe('mM*um^2/s')
    expect(amount?.description).toBe("the fixture's S.amount")
    expect(Array.from(amount?.values ?? [])).toEqual([1000, 1050, NaN, NaN])
    const exchange = totals.find((t) => t.name === 'S.exchange')
    expect(Array.from(exchange?.values ?? [])).toEqual([
      NaN,
      fixtureTotal('S.exchange', 1),
      NaN,
      NaN,
    ])
  })

  test('zarr_source_reads_the_totals_again_once_more_times_are_written', async () => {
    await write('growing', 1)
    const requests = counting()
    const source = await open('growing', { fetch: requests.fetch })
    const first = (await source.totals?.())?.series ?? []
    expect(Array.from(first[0]?.values ?? [])).toEqual([1000, NaN, NaN, NaN])
    // asked again at the same time written: no request
    const before = requests.urls.length
    await source.totals?.()
    expect(requests.urls.length).toBe(before)
    // the run went on: the store has 3 times
    await write('growing', 3)
    await source.refresh()
    expect(source.written()).toBe(3)
    const next = (await source.totals?.())?.series ?? []
    expect(Array.from(next[0]?.values ?? [])).toEqual([1000, 1050, 1100, NaN])
  })

  test('zarr_source_reads_the_run_information_and_its_end', async () => {
    await write('running', 2)
    const source = await open('running')
    const run = await infoOf(source)
    expect(run).toEqual(fixtureRun(2, false))
    expect(run?.finished).toBeUndefined()
    // the run finished: its information says when
    await write('running', 4)
    await source.refresh()
    expect((await infoOf(source))?.finished).toBe('2026-12-03T08:00:48Z')
  })

  test('zarr_source_without_the_groups_has_none_and_asks_for_none', async () => {
    await writeFixtureResult(join(dir, 'bare'), { vertices, triangles, times: TIMES, written: 4 })
    const requests = counting()
    const source = await open('bare', { fetch: requests.fetch })
    expect('properties' in source).toBe(false)
    expect('totals' in source).toBe(false)
    expect('run' in source).toBe(false)
    expect(requests.urls.filter((url) => /\/(properties|totals|run)\//.test(url))).toEqual([])
  })

  test('zarr_source_reads_only_the_groups_the_root_attributes_name', async () => {
    const path = await write('named', 4)
    const root = JSON.parse(await readFile(join(path, 'zarr.json'), 'utf8')) as {
      attributes: Record<string, unknown>
    }
    expect([root.attributes.properties, root.attributes.totals, root.attributes.run]).toEqual([
      true,
      true,
      true,
    ])
    const rewrite = (attributes: Record<string, unknown>) =>
      writeFile(join(path, 'zarr.json'), JSON.stringify({ ...root, attributes }))
    const KEYS = ['properties', 'totals', 'run']
    const without = Object.fromEntries(
      Object.entries(root.attributes).filter(([key]) => !KEYS.includes(key)),
    )
    await rewrite({ ...without, properties: false })
    const requests = counting()
    const source = await open('named', { fetch: requests.fetch })
    expect(['properties' in source, 'totals' in source, 'run' in source]).toEqual([
      false,
      false,
      false,
    ])
    expect(requests.urls.filter((url) => /\/(properties|totals|run)\//.test(url))).toEqual([])
    await rewrite({ ...without, totals: 'yes' })
    await expect(open('named')).rejects.toThrow(
      /the root attributes properties, totals and run are not true or false/,
    )
    // a group named which is not there
    await rewrite({ ...without, run: true })
    await rm(join(path, 'run'), { recursive: true })
    const missing = await open('named')
    await expect(infoOf(missing)).rejects.toThrow(
      /the root attributes name run, the store has no such group/,
    )
  })

  test('zarr_source_refuses_properties_and_totals_which_do_not_fit', async () => {
    const short = properties.map((p) =>
      p.name === 'zonation' ? { ...p, values: p.values.subarray(1) } : p,
    )
    await write('bad-property', 4, { properties: short })
    await expect(open('bad-property')).rejects.toThrow(
      new RegExp(`properties/zonation has ${String(V - 1)} values for ${String(V)} vertices`),
    )
    const where = properties.map((p) =>
      p.name === 'zonation' ? { ...p, location: 'edge' as 'cell' } : p,
    )
    await write('bad-location', 4, { properties: where })
    await expect(open('bad-location')).rejects.toThrow(
      /properties\/zonation: location edge, not cell or point/,
    )
    const totals = fixtureTotals(2, TIMES, 4).map((t, i) =>
      i === 2 ? { ...t, values: t.values.subarray(1) } : t,
    )
    const run = { ...fixtureRun(2, true), threads: { count: 4, source: 'nowhere' as 'cli' } }
    await write('bad-threads', 4, { run })
    await expect(infoOf(await open('bad-threads'))).rejects.toThrow(
      /run: threads is not a count from cli, env, default/,
    )
    await write('bad-total', 4, { totals })
    const source = await open('bad-total')
    await expect(source.totals?.()).rejects.toThrow(
      /totals\/S.inflow.portal_wall has 3 values for 4 output times/,
    )
  })

  test('zarr_source_reads_the_groups_of_a_3d_store', async () => {
    await fixtureBox3d(join(dir, 'box'), {
      n: 2,
      times: TIMES,
      written: 4,
      properties: true,
      totals: true,
      run: true,
    })
    const source = await open('box')
    const volume = source.properties?.find((p) => p.name === 'mesh.volume')
    expect(volume?.units).toBe('um^3')
    // the cells fill the cube of 600 um
    const sum = Array.from(volume?.values ?? []).reduce((a, b) => a + b, 0)
    expect(sum / 600 ** 3).toBeCloseTo(1, 12)
    expect((await source.totals?.())?.series[0]?.units).toBe('mM*um^3')
    expect((await infoOf(source))?.scene).toMatchObject({ dimension: 3 })
  })

  test.skipIf(!existsSync(VOXSTRATA))(
    'zarr_source_reads_the_groups_of_voxstrata_run',
    async () => {
      // the default lobule with the SPT model for 2 outputs over 5 min
      const lobules = join(REPO, 'testdata/studies/lobules')
      const study = JSON.parse(await readFile(join(lobules, 'spt_quick.study.json'), 'utf8')) as {
        scene: string
        cells: { model: string }
        time: { end: number; outputs: number[] }
      }
      study.scene = join(lobules, study.scene)
      study.cells.model = join(lobules, study.cells.model)
      study.time.end = 300
      study.time.outputs = [0, 300]
      const run = join(dir, 'run')
      const file = join(dir, 'run.study.json')
      await writeFile(file, JSON.stringify(study))
      const ran = spawnSync(VOXSTRATA, ['run', file, '--out', run], {
        encoding: 'utf8',
        timeout: 120_000,
        env: { ...process.env, HWLOC_COMPONENTS: '-gl' },
      })
      expect(ran.status, `${ran.stdout}\n${ran.stderr}`).toBe(0)
      const path = join(run, 'result.zarr')
      const source = await openZarrResult(`${server.url}${relative(dir, path)}`)
      const store = zarr.root(new FileSystemStore(path))
      const attributes = async (name: string) =>
        (await zarr.open.v3(store.resolve(name), { kind: 'group' })).attrs
      const array = (name: string) => zarr.open.v3(store.resolve(name), { kind: 'array' })
      // the properties as stored, in the order of their names
      const names = (await attributes('properties')).names as string[]
      expect(source.properties?.map((p) => p.name)).toEqual(names)
      expect(names).toContain('mesh.volume')
      for (const p of source.properties ?? []) {
        const stored = await array(`properties/${p.name}`)
        expect([p.units, p.description, p.location]).toEqual([
          stored.attrs.units,
          stored.attrs.description,
          stored.attrs.location,
        ])
        expect(Array.from(p.values)).toEqual(
          Array.from((await zarr.get(stored)).data as Float64Array),
        )
      }
      // the totals, of both times
      const totals = (await source.totals?.())?.series ?? []
      expect(totals.map((t) => t.name)).toEqual((await attributes('totals')).names)
      for (const t of totals) {
        const stored = (await zarr.get(await array(`totals/${t.name}`))).data as Float64Array
        expect(Array.from(t.values)).toEqual(Array.from(stored))
      }
      expect(totals.find((t) => t.name === 'S.amount')?.values.every(Number.isFinite)).toBe(true)
      // the run information, finished
      const info = await infoOf(source)
      expect(info).toEqual(await attributes('run'))
      expect(info?.finished).toMatch(/Z$/)
    },
    180_000,
  )
})
