// The probe of a voxel store (src/source/voxel.ts `valueAt`, voxel/bricks/host-cache.ts): the value
// under a point at the finest level written at the time, read from the bricks on the host through
// a decode pool of the source's own (here its workers run in the test's thread: the decoder of
// decode.worker.ts over the store opened from the served URL, every chunk it reads counted); none
// off the grid; a brick read once; a read the pointer has moved on from is aborted, in the worker
// too. A panel's value is always of the time shown: a new time drops the value before it, only a
// pointer move holds it until the next arrives. A closed source reads no more. Stores of
// scripts/fixture-voxel.ts served by scripts/serve.ts.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import { ref, shallowRef, type Ref } from 'vue'
import { fixtureVoxel, flatFixture, flatValue, type VoxelFixture } from '../scripts/fixture-voxel'
import { serve, type Served } from '../scripts/serve'
import { openVoxelSource } from '../src/source/voxel'
import type { VoxelSource } from '../src/source/types'
import type { Point } from '../src/ui/pins'
import { createVoxelPanel } from '../src/ui/voxel-panel'
import { decoder, type WorkerReply, type WorkerRequest } from '../voxel/bricks/decoder'
import type { PoolWorker } from '../voxel/bricks/pool'
import { openVoxelStore } from '../voxel/store/open'

/** The value of every voxel: exact in float32 for its small integers. */
const value = (level: number, t: number, x: number, y: number, z: number): number =>
  1 + level * 1000 + t * 100 + x + 3 * y + 7 * z

/** 128 x 64 x 8 voxels of 10 um from the origin: two bricks along x at level 0. */
const GRID: VoxelFixture['grid'] = { minUm: [0, 0, 0], voxelUm: 10, dims: [128, 64, 8] }

const ALL: VoxelFixture = {
  grid: GRID,
  times: [0, 60, 120],
  fields: [{ name: 'ged', levels: 2, value, units: 'mM' }],
}

/** Brick (1, 0, 0) of level 0 of ged not written: no value there at level 0. */
const HOLES: VoxelFixture = {
  ...ALL,
  fields: [{ name: 'ged', levels: 2, value, chunk: (level, _t, cx) => level > 0 || cx === 0 }],
}

/** Level 0 of ged written at the first time only. */
const EARLY: VoxelFixture = {
  ...ALL,
  fields: [{ name: 'ged', levels: 2, value, written: (level, t) => level > 0 || t === 0 }],
}

/** A chunk read by a worker: its image, level, time and brick, and its signal. */
interface Read {
  image: string
  level: number
  t: number | null
  brick: [number, number, number]
  signal: AbortSignal | undefined
}

/** Which chunks wait until aborted: by their brick and time index. */
type Held = (brick: [number, number, number], t: number | null) => boolean

/**
 * The decoding workers of a source, in the test's thread: each reads the chunks of its store as
 * decode.worker.ts does, recorded in `reads`; a chunk `held` says waits until aborted. `spawned`
 * counts the workers made.
 */
function workers(reads: Read[], held: Held = () => false, spawned = { count: 0 }) {
  return (): PoolWorker => {
    spawned.count++
    const worker: PoolWorker = {
      onmessage: null,
      onerror: null,
      postMessage(request: WorkerRequest) {
        void handle(request)
      },
      terminate: () => undefined,
    }
    const { handle } = decoder(
      (reply: WorkerReply) => {
        // a worker's reply arrives as a message: after the request's turn
        setTimeout(() => worker.onmessage?.({ data: reply } as MessageEvent<WorkerReply>))
      },
      async (source, options) => {
        const store = await openVoxelStore(source, options)
        const chunk = store.chunk.bind(store)
        store.chunk = (image, level, t, brick, signal, into) => {
          reads.push({ image, level, t, brick, signal })
          if (!held(brick, t)) return chunk(image, level, t, brick, signal, into)
          return new Promise((_, reject) => {
            signal?.addEventListener('abort', () => {
              reject(new Error('aborted'))
            })
          })
        }
        return store
      },
    )
    return worker
  }
}

let dir: string
let server: Served
const opened: VoxelSource[] = []

/** The source of the served store `name`, its workers recording their reads in `reads`. */
async function open(
  name: string,
  reads: Read[] = [],
  held?: Held,
  spawned?: { count: number },
): Promise<VoxelSource> {
  const source = await openVoxelSource(`${server.url}${name}`, {
    workers: workers(reads, held, spawned),
  })
  opened.push(source)
  return source
}

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-voxel-probe-'))
  await fixtureVoxel(join(dir, 'all.zarr'), ALL)
  await fixtureVoxel(join(dir, 'early.zarr'), EARLY)
  await fixtureVoxel(join(dir, 'holes.zarr'), HOLES)
  await fixtureVoxel(join(dir, 'flat.zarr'), flatFixture({ minUm: [0, 0, 50] }))
  // one voxel thick along x (flatAxis 0)
  await fixtureVoxel(join(dir, 'flat-x.zarr'), { ...ALL, grid: { ...GRID, dims: [1, 64, 8] } })
  server = await serve(dir)
})

afterAll(async () => {
  for (const source of opened) source.close()
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** The panel of ged on `source` at time index `t`, its probe at `probe`'s point. */
function panelOf(source: VoxelSource, t: Ref<number>, probe: Ref<Point | undefined>) {
  return createVoxelPanel('field:ged', {
    source,
    t,
    scales: {},
    sample: () => undefined,
    slice: ref('z:40'),
    ready: () => false,
    probe,
  })
}

describe('the probe of a voxel store', () => {
  test('the_probe_reads_the_finest_level_written_at_the_time', async () => {
    // voxel (12, 3, 4) of level 0 at its centre
    const all = await open('all.zarr')
    expect(await all.valueAt('field:ged', 1, [125, 35, 45])).toEqual({
      value: value(0, 1, 12, 3, 4),
      level: 0,
    })
    expect(value(0, 1, 12, 3, 4)).toBe(150)
    // level 0 written at t 0 only: at t 1 level 1's voxel (6, 1, 2), at t 0 level 0's
    const early = await open('early.zarr')
    expect(await early.valueAt('field:ged', 1, [125, 35, 45])).toEqual({ value: 1124, level: 1 })
    expect(value(1, 1, 6, 1, 2)).toBe(1124)
    expect(await early.valueAt('field:ged', 0, [125, 35, 45])).toEqual({
      value: value(0, 0, 12, 3, 4),
      level: 0,
    })
    // a flat store: its one layer, whatever the point's z (the plane of a 2D result is z 0)
    const flat = await open('flat.zarr')
    for (const z of [0, 55, -10]) {
      expect(await flat.valueAt('field:S', 1, [505, 405, z])).toEqual({
        value: flatValue(0, 1, 50, 40),
        level: 0,
      })
    }
    // flat along x: its one layer, whatever the point's x (the one rule of a flat store)
    const flatX = await open('flat-x.zarr')
    for (const x of [5, 500, -10]) {
      expect(await flatX.valueAt('field:ged', 1, [x, 35, 45])).toEqual({
        value: value(0, 1, 0, 3, 4),
        level: 0,
      })
    }
  })

  test('a_point_off_the_grid_reads_nothing', async () => {
    const reads: Read[] = []
    const all = await open('all.zarr', reads)
    for (const um of [
      [-5, 35, 45],
      [1285, 35, 45],
      [125, -1, 45],
      [125, 645, 45],
      [125, 35, -0.5],
      [125, 35, 85],
    ] as const) {
      expect(await all.valueAt('field:ged', 1, [...um])).toBeUndefined()
    }
    // nor at a time not written
    expect(await all.valueAt('field:ged', 3, [125, 35, 45])).toBeUndefined()
    expect(reads).toEqual([])
    // the grid's edges are on it
    expect(await all.valueAt('field:ged', 1, [0, 0, 0])).toEqual({
      value: value(0, 1, 0, 0, 0),
      level: 0,
    })
    expect(await all.valueAt('field:ged', 1, [1280, 640, 80])).toEqual({
      value: value(0, 1, 127, 63, 7),
      level: 0,
    })
  })

  test('the_cache_reads_a_brick_once', async () => {
    const reads: Read[] = []
    const all = await open('all.zarr', reads)
    // two probes in brick (0, 0, 0) of level 0 at t 1: one chunk read
    expect((await all.valueAt('field:ged', 1, [125, 35, 45]))?.value).toBe(value(0, 1, 12, 3, 4))
    expect((await all.valueAt('field:ged', 1, [305, 205, 15]))?.value).toBe(value(0, 1, 30, 20, 1))
    expect(reads.map((r) => [r.image, r.level, r.t, r.brick])).toEqual([['ged', 0, 1, [0, 0, 0]]])
    // at once, in the brick next to it: one more, read once
    const both = await Promise.all([
      all.valueAt('field:ged', 1, [645, 35, 45]),
      all.valueAt('field:ged', 1, [655, 35, 45]),
    ])
    expect(both.map((got) => got?.value)).toEqual([value(0, 1, 64, 3, 4), value(0, 1, 65, 3, 4)])
    expect(reads.map((r) => r.brick)).toEqual([
      [0, 0, 0],
      [1, 0, 0],
    ])
  })

  test('a_superseded_read_is_aborted', async () => {
    // brick (0, 0, 0) is held: the pointer moves on to brick (1, 0, 0) before it arrives
    const reads: Read[] = []
    const source = await open('all.zarr', reads, (brick) => brick[0] === 0)
    const probe = shallowRef<Point>()
    const panel = panelOf(source, ref(1), probe)
    try {
      probe.value = [125, 35, 45]
      await expect.poll(() => reads.length).toBe(1)
      probe.value = [645, 35, 45]
      await expect.poll(() => panel.probeValue).toBe(value(0, 1, 64, 3, 4))
      expect(panel.probeLevel).toBe(0)
      // the held brick's read was aborted in its worker
      expect(reads.map((r) => [r.brick, r.signal?.aborted])).toEqual([
        [[0, 0, 0], true],
        [[1, 0, 0], false],
      ])
      // the pointer away: nothing
      probe.value = undefined
      await expect.poll(() => panel.probeValue).toBeUndefined()
      expect(panel.probeLevel).toBeUndefined()
    } finally {
      panel.dispose()
    }
  })
  test('a_value_of_another_time_is_never_shown_as_the_time_s', async () => {
    // the bricks of t 2 and t 0 held: a slow store
    const reads: Read[] = []
    const source = await open('all.zarr', reads, (_brick, time) => time !== 1)
    const t = ref(1)
    const probe = shallowRef<Point>([125, 35, 45])
    const panel = panelOf(source, t, probe)
    try {
      await expect.poll(() => panel.probeValue).toBe(value(0, 1, 12, 3, 4))
      expect(panel.probeReading).toBe(false)
      // a pointer move within the time: the value is held while the next is read
      probe.value = [645, 35, 45]
      await expect.poll(() => panel.probeValue).toBe(value(0, 1, 64, 3, 4))
      // a new time whose brick does not come: t 1's value is gone at once, the row reads
      t.value = 2
      expect(panel.probeValue).toBeUndefined()
      expect(panel.probeLevel).toBeUndefined()
      expect(panel.probeReading).toBe(true)
      // playback on the slow store: each step aborts the read before it, and no step shows
      // another time's value
      const slow = () => reads.filter((r) => r.t !== 1).length
      await expect.poll(slow).toBe(1)
      for (const [k, step] of [0, 2, 0].entries()) {
        t.value = step
        expect(panel.probeValue).toBeUndefined()
        expect(panel.probeReading).toBe(true)
        await expect.poll(slow).toBe(k + 2)
      }
      expect(reads.filter((r) => r.t !== 1).map((r) => r.signal?.aborted)).toEqual([
        true,
        true,
        true,
        false,
      ])
      // back to a time that comes: its own value
      t.value = 1
      await expect.poll(() => panel.probeValue).toBe(value(0, 1, 64, 3, 4))
      expect(panel.probeReading).toBe(false)
    } finally {
      panel.dispose()
    }
  })

  test('a_panel_made_with_the_pointer_resting_reads_at_once', async () => {
    const source = await open('all.zarr')
    const panel = panelOf(source, ref(1), shallowRef<Point>([125, 35, 45]))
    try {
      await expect.poll(() => panel.probeValue).toBe(value(0, 1, 12, 3, 4))
      expect(panel.probeLevel).toBe(0)
    } finally {
      panel.dispose()
    }
  })

  test('a_voxel_without_a_value_reads_as_none_on_the_grid', async () => {
    // brick (1, 0, 0) of level 0 is not written: NaN there, which is no level's value
    const source = await open('holes.zarr')
    expect(await source.valueAt('field:ged', 1, [645, 35, 45])).toEqual({ value: NaN, level: 0 })
    const panel = panelOf(source, ref(1), shallowRef<Point>([645, 35, 45]))
    try {
      await expect.poll(() => panel.probeReading).toBe(false)
      expect(panel.probeValue).toBeNaN()
      expect(panel.probeLevel).toBeUndefined()
    } finally {
      panel.dispose()
    }
  })

  test('a_closed_source_reads_nothing_and_starts_no_worker', async () => {
    const spawned = { count: 0 }
    const source = await open('all.zarr', [], undefined, spawned)
    expect((await source.valueAt('field:ged', 1, [125, 35, 45]))?.value).toBe(150)
    expect(spawned.count).toBe(2)
    source.close()
    expect(await source.valueAt('field:ged', 1, [125, 35, 45])).toBeUndefined()
    expect(spawned.count).toBe(2)
  })
})
