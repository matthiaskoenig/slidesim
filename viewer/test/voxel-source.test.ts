// The source of a result/5 store (src/source/voxel.ts): its variables in the groups of the FEM
// viewer, its ranges from the levels' metadata, the times it offers while the engine writes it, and
// its frame; stores of scripts/fixture-voxel.ts served by scripts/serve.ts.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import {
  exampleProvenance,
  fixtureVoxel,
  flatFixture,
  type VoxelFixture,
} from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { openVoxelSource, voxelLayers } from '../src/source/voxel'

const TIMES = [0, 60, 120]

/** An analytic field: exact in float32 for the small integers it takes. */
const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

const GRID: VoxelFixture['grid'] = { minUm: [100, 200, 300], voxelUm: 10, dims: [16, 16, 8] }

/** The images of a run of the gadoxetate model, level 0 of `ged` written at t 0 only. */
const IMAGES: VoxelFixture = {
  grid: GRID,
  times: TIMES,
  fields: [
    { name: 'ged', levels: 2, value, written: (level, t) => level > 0 || t === 0, units: 'mM' },
    { name: 'cells.ged', levels: 2, value, units: 'mM' },
    { name: 'mri', levels: 2, value: () => 0.25 },
  ],
  properties: [
    { name: 'pressure', levels: 2, value: (_level, x) => 400 + x, units: 'Pa' },
    { name: 'velocity_x', levels: 2, value: () => 1, units: 'um/s' },
    { name: 'velocity_y', levels: 2, value: () => 2, units: 'um/s' },
    { name: 'velocity_z', levels: 2, value: () => 3, units: 'um/s' },
    { name: 'zonation', levels: 2, value: (_level, x) => x / 16 },
  ],
  provenance: exampleProvenance(GRID),
  inputs: { 'inputs/voxel.study.json': '{"version": "study/1"}\n' },
}

/** A store the engine is writing: `ged` at the first two times only. */
const WRITING = (times: number): VoxelFixture => ({
  grid: GRID,
  times: TIMES,
  fields: [{ name: 'ged', levels: 2, value, written: (_level, t) => t < times }],
  // the totals of the times written, NaN beyond
  totals: {
    time: TIMES,
    series: { 'ged.amount': TIMES.map((_, t) => (t < times ? t + 1 : NaN)) },
  },
})

/**
 * The record of a run, ended or still running, of a study which writes `early` at t 0 only and
 * every other image at every time (`voxel.images`).
 */
const RECORD = (ended: boolean, images?: unknown[]): NonNullable<VoxelFixture['provenance']> => {
  const record = exampleProvenance(GRID)
  return {
    ...record,
    settings: { ...record.settings, ...(images ? { voxel: { images } } : {}) },
    run: { ...record.run, ended_utc: ended ? record.run.ended_utc : null },
  }
}
/** The schedule of `early` at t 0 only, `ged` at every time. */
const SCHEDULE = [{ images: ['early'], times: [0] }, { images: ['ged'] }]

/**
 * A store whose study writes `early` at t 0 only: `ged` at its first `times` times, the record
 * `provenance` (none: a store written before the engine recorded its runs).
 */
const GAP = (times: number, provenance?: VoxelFixture['provenance']): VoxelFixture => ({
  grid: GRID,
  times: TIMES,
  fields: [
    { name: 'ged', levels: 2, value, written: (_level, t) => t < times },
    { name: 'early', levels: 2, value, written: (_level, t) => t === 0 },
  ],
  ...(provenance ? { provenance } : {}),
})

/** The vessel trees of a store which has them: one piece of tree A. */
const VESSELS: NonNullable<VoxelFixture['vessels']> = {
  start: [0, 0, 0],
  end: [100, 0, 0],
  radius: [20],
  tree: [0],
  trees: ['A'],
}
/** A store the engine is writing, with the vessel trees. */
const TREES = (times: number): VoxelFixture => ({ ...WRITING(times), vessels: VESSELS })

/** Counts the requests of a source: a fetch wrapper, as `openVoxelSource` takes one. */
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

/** The paths the server answers with 500, once each. */
const failing = new Set<string>()

let dir: string
let server: Served

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-source-'))
  await fixtureVoxel(join(dir, 'images.zarr'), IMAGES)
  await fixtureVoxel(join(dir, 'writing.zarr'), WRITING(2))
  await fixtureVoxel(join(dir, 'trees.zarr'), TREES(2))
  await fixtureVoxel(join(dir, 'unrecorded.zarr'), WRITING(2))
  await fixtureVoxel(
    join(dir, 'flat.zarr'),
    flatFixture({ dims: [16, 16], minUm: [0, 0, 50], times: TIMES }),
  )
  // one voxel thick along x: not the 2D picture of a store flat along z
  await fixtureVoxel(join(dir, 'flat-x.zarr'), {
    grid: { minUm: [0, 0, 0], voxelUm: 10, dims: [1, 16, 8] },
    times: TIMES,
    fields: [{ name: 'ged', levels: 2, value, units: 'mM' }],
  })
  await fixtureVoxel(join(dir, 'gap-ended.zarr'), GAP(3, RECORD(true)))
  await fixtureVoxel(join(dir, 'gap-running.zarr'), GAP(2, RECORD(false, SCHEDULE)))
  await fixtureVoxel(join(dir, 'gap-unscheduled.zarr'), GAP(3, RECORD(false)))
  await fixtureVoxel(join(dir, 'gap-unrecorded.zarr'), GAP(3))
  await fixtureVoxel(join(dir, 'gap-unrecorded-writing.zarr'), GAP(2))
  server = await serve(dir, {
    status: (path) => (failing.delete(path) ? 500 : undefined),
  })
})

afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

describe('the source of a result/5 store', () => {
  test('the_images_of_a_voxel_store_are_grouped_as_the_fem_variables', async () => {
    const source = await openVoxelSource(`${server.url}images.zarr`)
    expect(source.layers().map((l) => l.key)).toEqual([
      'field:ged',
      'cells:ged',
      'imaging:mri',
      'flow:pressure',
      'flow:velocity_x',
      'flow:velocity_y',
      'flow:velocity_z',
      'property:zonation',
    ])
    expect(voxelLayers(source.meta)).toEqual(source.layers())
    // a variable names its image: the URL names it so (`cells.ged`)
    const cells = source.layers().find((l) => l.key === 'cells:ged')
    expect(cells).toMatchObject({ kind: 'cells', id: 'cells.ged', units: 'mM' })
    expect(source.layers().map((l) => source.imageOf(l.key))).toEqual([
      'ged',
      'cells.ged',
      'mri',
      'pressure',
      'velocity_x',
      'velocity_y',
      'velocity_z',
      'zonation',
    ])
    expect(() => source.imageOf('field:S')).toThrow(/no variable field:S/)
    expect(source.caps).toEqual({
      edges: true,
      tags: false,
      flow: true,
      vessels: false,
      slide: false,
      levels: true,
    })
  })

  test('the_frame_title_and_record_of_a_voxel_store', async () => {
    const source = await openVoxelSource(`${server.url}images.zarr`)
    expect(source.kind).toBe('voxel')
    expect(source.dimension).toBe(3)
    expect(source.box).toEqual({ min: [100, 200, 300], max: [260, 360, 380] })
    expect(source.title).toBe('voxel')
    const record = await source.record()
    expect(record?.kind).toBe('voxel')
    if (record?.kind !== 'voxel') throw new Error('no record of the voxel engine')
    expect(record.provenance.simulation?.study.name).toBe('voxel.study.json')
    expect(record.inputUrl('inputs/voxel.study.json')).toBe(
      `${server.url}images.zarr/inputs/voxel.study.json`,
    )
    const totals = await source.totals?.()
    expect(totals).toEqual({ time: new Float64Array(), series: [] })
  })

  test('the_extents_come_from_the_finest_level_written_at_every_time', async () => {
    const source = await openVoxelSource(`${server.url}images.zarr`)
    // level 0 of ged is written at t 0 only: level 1 is the finest written at every time
    const level1 = source.meta.fields[0]?.levels[1]?.ranges
    expect(level1).toEqual([
      [1001, 1050],
      [1101, 1150],
      [1201, 1250],
    ])
    expect(source.extent('field:ged', 1)).toEqual([1101, 1150])
    expect(source.extent('field:ged', 'all')).toEqual([1001, 1250])
    // a variable written at level 0 everywhere takes level 0's
    expect(source.extent('cells:ged', 2)).toEqual([201, 310])
    // a property is the same at every time
    expect(source.extent('flow:pressure', 1)).toEqual([400, 415])
    expect(source.extent('flow:pressure', 'all')).toEqual([400, 415])
    expect(source.extent('field:S', 0)).toBeUndefined()
  })

  test('a_store_being_written_offers_only_its_written_times', async () => {
    const source = await openVoxelSource(`${server.url}writing.zarr`)
    expect(source.times.length).toBe(3)
    expect(source.written()).toBe(2)
    // the extents of the times written alone
    expect(source.extent('field:ged', 'all')).toEqual([1, 210])
    expect(source.extent('field:ged', 2)).toBeUndefined()
    let changes = 0
    source.on('change', () => changes++)
    await source.refresh()
    expect(changes).toBe(0)
    // the engine writes t 2
    await fixtureVoxel(join(dir, 'writing.zarr'), WRITING(3))
    await source.refresh()
    expect(changes).toBe(1)
    expect(source.written()).toBe(3)
    expect(source.extent('field:ged', 2)).toEqual([201, 310])
    // the store the engine reads is the source's own, of the new metadata
    expect(source.store.meta.fields[0]?.levels[0]?.ranges[2]).toEqual([201, 310])
    await source.refresh()
    expect(changes).toBe(1)
  })

  test('a_finished_run_offers_every_time_also_of_an_image_written_at_some', async () => {
    // the record's end: every time is written, whatever the images hold
    const source = await openVoxelSource(`${server.url}gap-ended.zarr`)
    expect(source.written()).toBe(3)
    expect(source.complete()).toBe(true)
    // `early` from level 0, the finest level written at every time it is written
    const early = source.meta.fields[1]?.levels[0]?.ranges
    expect(early?.[0]).toEqual([1, 110])
    expect(source.extent('field:early', 0)).toEqual([1, 110])
    expect(source.extent('field:early', 'all')).toEqual([1, 110])
    // not written at t 1: no range there
    expect(source.extent('field:early', 1)).toBeUndefined()
    expect(source.extent('field:ged', 2)).toEqual([201, 310])
  })

  test('a_running_store_counts_a_time_once_every_image_its_study_writes_there_is', async () => {
    // `early` is not written at t 1 by the study, `ged` is: t 1 counts, t 2 waits for `ged`
    const running = await openVoxelSource(`${server.url}gap-running.zarr`)
    expect(running.written()).toBe(2)
    expect(running.complete()).toBe(false)
    expect(running.extent('field:early', 'all')).toEqual([1, 110])
    expect(running.extent('field:ged', 2)).toBeUndefined()
    // the engine writes t 2: every time is written, and the run goes on until its record ends
    await fixtureVoxel(join(dir, 'gap-running.zarr'), GAP(3, RECORD(false, SCHEDULE)))
    await running.refresh()
    expect(running.written()).toBe(3)
    expect(running.complete()).toBe(false)
    let changes = 0
    running.on('change', () => changes++)
    await fixtureVoxel(join(dir, 'gap-running.zarr'), GAP(3, RECORD(true, SCHEDULE)))
    await running.refresh()
    expect(changes).toBe(1)
    expect(running.complete()).toBe(true)
    // a study without a schedule writes every image at every time: `early` is still to come
    const unscheduled = await openVoxelSource(`${server.url}gap-unscheduled.zarr`)
    expect(unscheduled.written()).toBe(1)
    expect(unscheduled.complete()).toBe(false)
  })

  test('a_store_without_a_record_counts_a_time_once_any_image_is_there', async () => {
    const source = await openVoxelSource(`${server.url}gap-unrecorded.zarr`)
    expect(source.written()).toBe(3)
    expect(source.complete()).toBe(true)
    expect(source.extent('field:early', 'all')).toEqual([1, 110])
    // one still written: its times as far as any image holds them, until every time holds one
    const writing = await openVoxelSource(`${server.url}gap-unrecorded-writing.zarr`)
    expect(writing.written()).toBe(2)
    expect(writing.complete()).toBe(false)
  })

  test('a_store_being_written_asks_for_its_totals_only_once_it_is_complete', async () => {
    // the engine writes the totals once, at its end, before the record's end: a store still being
    // written has none to ask for (each request a 404 the browser logs)
    await fixtureVoxel(join(dir, 'writing.zarr'), WRITING(2))
    const requests = counting()
    const source = await openVoxelSource(`${server.url}writing.zarr`, { fetch: requests.fetch })
    const totalsAsked = () => requests.urls.filter((url) => url.includes('/totals')).length
    expect(source.complete()).toBe(false)
    expect(await source.totals?.()).toEqual({ time: new Float64Array(), series: [] })
    await source.refresh()
    expect(await source.totals?.()).toEqual({ time: new Float64Array(), series: [] })
    expect(totalsAsked()).toBe(0)
    // every time written (a store without a record): complete, its totals read once
    await fixtureVoxel(join(dir, 'writing.zarr'), WRITING(3))
    await source.refresh()
    expect(source.complete()).toBe(true)
    const after = await source.totals?.()
    expect(Array.from(after?.series[0]?.values ?? [])).toEqual([1, 2, 3])
    const asked = totalsAsked()
    expect(asked).toBeGreaterThan(0)
    await source.refresh()
    await source.totals?.()
    expect(totalsAsked()).toBe(asked)
  })

  test('a_running_store_with_a_record_asks_for_no_totals', async () => {
    // every time written, but the record says the run goes on
    await fixtureVoxel(join(dir, 'running.zarr'), { ...WRITING(3), provenance: RECORD(false) })
    const requests = counting()
    const source = await openVoxelSource(`${server.url}running.zarr`, {
      fetch: requests.fetch,
    })
    expect(source.complete()).toBe(false)
    expect(await source.totals?.()).toEqual({ time: new Float64Array(), series: [] })
    expect(requests.urls.filter((url) => url.includes('/totals'))).toEqual([])
  })

  test('a_refresh_keeps_the_vessels_and_does_not_ask_for_them_again', async () => {
    const trees = await openVoxelSource(`${server.url}trees.zarr`)
    expect(trees.caps.vessels).toBe(true)
    // the group's metadata fails once while the run writes its next time: no refusal, the trees
    // stay
    failing.add('/trees.zarr/vessels/zarr.json')
    await fixtureVoxel(join(dir, 'trees.zarr'), TREES(3))
    await trees.refresh()
    expect(trees.written()).toBe(3)
    expect(trees.meta.vessels).toBe(true)
    failing.clear()
    // a store without them is not asked for them again: each poll would be a 404 in the console
    const requests = counting()
    const bare = await openVoxelSource(`${server.url}writing.zarr`, { fetch: requests.fetch })
    expect(bare.caps.vessels).toBe(false)
    requests.urls.length = 0
    await bare.refresh()
    expect(requests.urls.length).toBeGreaterThan(0)
    expect(requests.urls.filter((u) => u.endsWith('/vessels/zarr.json'))).toEqual([])
  })

  test('a_failed_read_of_the_vessels_at_opening_is_said_not_taken_for_none', async () => {
    // a server error is no answer of whether the store has the trees: the opening fails naming it,
    // and the next one sees them
    failing.add('/trees.zarr/vessels/zarr.json')
    await expect(openVoxelSource(`${server.url}trees.zarr`)).rejects.toThrow(/vessel trees.*500/)
    expect((await openVoxelSource(`${server.url}trees.zarr`)).caps.vessels).toBe(true)
  })

  test('the_title_follows_the_record_once_it_is_written', async () => {
    const source = await openVoxelSource(`${server.url}unrecorded.zarr`)
    expect(source.title).toBe('unrecorded')
    expect(await source.record()).toBeNull()
    await fixtureVoxel(join(dir, 'unrecorded.zarr'), {
      ...WRITING(3),
      provenance: exampleProvenance(GRID),
    })
    await source.refresh()
    expect(source.title).toBe('voxel')
    expect((await source.record())?.kind).toBe('voxel')
  })

  test('an_aborted_read_of_the_record_or_the_totals_rejects', async () => {
    const source = await openVoxelSource(`${server.url}images.zarr`)
    const abort = new AbortController()
    abort.abort()
    let record: Promise<unknown> | undefined
    expect(() => (record = source.record(abort.signal))).not.toThrow()
    await expect(record).rejects.toMatchObject({ name: 'AbortError' })
    await expect(source.totals?.(abort.signal)).rejects.toMatchObject({ name: 'AbortError' })
  })

  test('a_flat_store_is_two_dimensional', async () => {
    const source = await openVoxelSource(`${server.url}flat.zarr`)
    expect(source.dimension).toBe(2)
    expect(source.box).toEqual({ min: [0, 0, 0], max: [160, 160, 0] })
    // its levels stay one voxel thick
    expect(source.meta.fields[0]?.levels.map((l) => l.shape)).toEqual([
      [3, 1, 16, 16],
      [3, 1, 8, 8],
    ])
    expect(source.layers().map((l) => l.key)).toEqual([
      'field:S',
      'property:zonation',
      'property:held_tag',
    ])
  })

  test('a_store_flat_along_x_is_three_dimensional', async () => {
    // the one rule of a flat store (`flatAxis`): 2D only where it is flat along z, the plane of
    // the 2D picture; along x it shows in 3D, its volume and iso views saying why they are empty
    const source = await openVoxelSource(`${server.url}flat-x.zarr`)
    expect(source.dimension).toBe(3)
    expect(source.box).toEqual({ min: [0, 0, 0], max: [10, 160, 80] })
  })

  test('a_store_in_memory_opens_through_its_readable', async () => {
    // a store the page holds (a run in the browser): no URL, its inputs read through the readable
    const readable = new FileSystemStore(join(dir, 'images.zarr'))
    const source = await openVoxelSource(readable)
    expect(source.layers()).toHaveLength(8)
    expect(source.location).toBe(readable)
    const record = await source.record()
    if (record?.kind !== 'voxel') throw new Error('no record of the voxel engine')
    expect(record.inputUrl('inputs/voxel.study.json')).toBeUndefined()
    // its inputs are read through the readable
    const study = await record.input('inputs/voxel.study.json')
    expect(await study.text()).toBe('{"version": "study/1"}\n')
  })
})
