// The voxel viewer's bricks (voxel/bricks/): which level a view draws, which bricks a slice and a
// volume want and in which order, and the scheduler that loads them (here with a loader of the
// test's own, as the worker pool loads them in the browser).
import { describe, expect, test } from 'vitest'
import { brickId, type BrickKey } from '../voxel/bricks/key'
import { BrickScheduler } from '../voxel/bricks/scheduler'
import {
  isoLevel,
  levelFor,
  wantedForIso,
  wantedForSample,
  wantedForSlice,
  wantedForVolume,
} from '../voxel/bricks/want'
import type { VoxelMeta } from '../voxel/store/meta'

/** A grid of 256 x 192 x 128 voxels of 1 um, a field of 4 levels over 3 times. */
function meta(written: (level: number, t: number) => boolean = () => true): VoxelMeta {
  const dims: [number, number, number] = [256, 192, 128]
  const levels = [0, 1, 2, 3].map((level) => {
    const f = 2 ** level
    return {
      level,
      shape: [3, Math.ceil(128 / f), Math.ceil(192 / f), Math.ceil(256 / f)],
      scaleUm: f,
      ranges: [0, 1, 2].map((t): [number, number] | null => (written(level, t) ? [0, 1] : null)),
    }
  })
  return {
    href: 'test',
    grid: { minUm: [0, 0, 0], voxelUm: 1, dims },
    times: [0, 1, 2],
    fields: [{ name: 'c', kind: 'field', levels }],
    properties: [],
    mriLevel: null,
    vessels: false,
  }
}

describe('levels', () => {
  test('the_level_for_a_scale_is_the_finest_at_least_one_pixel', () => {
    const m = meta()
    expect([0.5, 1, 1.9, 2, 8, 100].map((s) => levelFor(s, m, 'c', 0))).toEqual([0, 0, 0, 1, 3, 3])
  })

  test('a_level_absent_at_a_time_is_skipped_for_the_coarser', () => {
    // level 0 written at t = 0 only, level 1 nowhere
    const m = meta((level, t) => level >= 2 || (level === 0 && t === 0))
    expect(levelFor(0.5, m, 'c', 0)).toBe(0)
    expect(levelFor(0.5, m, 'c', 1)).toBe(2)
    expect(levelFor(2, m, 'c', 1)).toBe(2)
  })
})

describe('wanted bricks', () => {
  const plane = {
    axis: 2 as const,
    positionUm: 10,
    viewBoxUm: [0, 0, 256, 192] as [number, number, number, number],
    umPerPixel: 1,
  }

  test('the_slice_wants_its_coarsest_bricks_first_then_finer_nearest_first', () => {
    const keys = wantedForSlice(plane, meta(), 'c', 0)
    const levels = keys.map((k) => k.level)
    // coarsest first: levels never increase along the list
    expect(levels).toEqual([...levels].sort((a, b) => b - a))
    expect(levels[0]).toBe(3)
    expect(levels.at(-1)).toBe(0)
    // level 0 at z = 10 um: the bricks of z index 0, all 4 x 3 of the plane
    const fine = keys.filter((k) => k.level === 0)
    expect(fine.length).toBe(12)
    expect(fine.every((k) => k.z === 0)).toBe(true)
    // nearest the view's centre (128, 96) first
    const d = (k: BrickKey) => Math.hypot(k.x * 64 + 32 - 128, k.y * 64 + 32 - 96)
    const ds = fine.map(d)
    expect(ds).toEqual([...ds].sort((a, b) => a - b))
  })

  test('a_finer_brick_is_wanted_only_under_a_wanted_parent', () => {
    const keys = wantedForSlice({ ...plane, viewBoxUm: [0, 0, 64, 64] }, meta(), 'c', 0)
    const ids = new Set(keys.map(brickId))
    for (const k of keys) {
      if (k.level === 3) continue
      const parent = { ...k, level: k.level + 1, x: k.x >> 1, y: k.y >> 1, z: k.z >> 1 }
      expect(ids.has(brickId(parent))).toBe(true)
    }
    expect(keys.filter((k) => k.level === 0).length).toBe(1)
  })

  test('a_volume_far_away_wants_only_coarse_bricks', () => {
    const view = { eye: [128, 96, 1e6] as [number, number, number], heightPx: 600 }
    const keys = wantedForVolume(view, meta(), 'c', 0, 1000)
    expect(Math.min(...keys.map((k) => k.level))).toBe(3)
  })

  test('a_volume_close_up_wants_finer_bricks_near_the_eye_within_the_budget', () => {
    const view = { eye: [128, 96, 140] as [number, number, number], heightPx: 1200 }
    const keys = wantedForVolume(view, meta(), 'c', 0, 40)
    expect(keys.length).toBeLessThanOrEqual(40)
    expect(keys.some((k) => k.level === 0)).toBe(true)
    const levels = keys.map((k) => k.level)
    expect(levels).toEqual([...levels].sort((a, b) => b - a))
  })
})

describe('iso bricks', () => {
  test('the_iso_level_is_the_finest_whose_bricks_fit_the_budget', () => {
    // bricks per level of 256 x 192 x 128 voxels: 4 x 3 x 2 = 24, then 2 x 2 x 1 = 4, 1, 1
    expect(isoLevel(meta(), 'c', 0, 24)).toBe(0)
    expect(isoLevel(meta(), 'c', 0, 23)).toBe(1)
    expect(isoLevel(meta(), 'c', 0, 1)).toBe(2)
    // a level not written at the time is skipped
    expect(
      isoLevel(
        meta((level) => level !== 0),
        'c',
        0,
        24,
      ),
    ).toBe(1)
  })

  test('an_iso_view_wants_every_brick_of_its_levels_coarsest_first', () => {
    const keys = wantedForIso(meta(), 'c', 0, 4)
    expect(keys.map((k) => k.level)).toEqual([3, 2, 1, 1, 1, 1])
    const finest = keys.filter((k) => k.level === 1).map((k) => [k.x, k.y, k.z])
    expect(finest).toEqual([
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [1, 1, 0],
    ])
  })
})

describe('sample bricks', () => {
  /** `meta()` with a property `p` of two levels, its coarsest one brick of 64^3 voxels. */
  function withProperty(): VoxelMeta {
    const m = meta()
    const levels = [0, 1].map((level) => ({
      level,
      shape: [64 * (2 - level), 64 * (2 - level), 64 * (2 - level)],
      scaleUm: 2 ** level,
      ranges: [[0, 1] as [number, number]],
    }))
    return { ...m, properties: [{ name: 'p', kind: 'property', levels }] }
  }

  test('a_sample_still_to_come_wants_the_coarsest_level_whole_at_its_time', () => {
    // the field's coarsest level, 32 x 24 x 16 voxels: one brick, at the sample's time
    expect(wantedForSample(meta(), 'c', 2)).toEqual([
      { store: 0, image: 'c', level: 3, time: 2, x: 0, y: 0, z: 0 },
    ])
    // not written at that time: nothing
    const gap = meta((level, t) => !(level === 3 && t === 2))
    expect(wantedForSample(gap, 'c', 2)).toEqual([])
    // a property's bricks are of time 0, whatever the sample's time
    expect(wantedForSample(withProperty(), 'p', 2)).toEqual([
      { store: 0, image: 'p', level: 1, time: 0, x: 0, y: 0, z: 0 },
    ])
  })

  test('no_sample_to_come_wants_nothing_of_a_field_or_a_property', () => {
    expect(wantedForSample(meta(), 'c', undefined)).toEqual([])
    expect(wantedForSample(withProperty(), 'p', undefined)).toEqual([])
    expect(wantedForSample(meta(), 'none', 0)).toEqual([])
  })
})

describe('scheduler', () => {
  const key = (x: number): BrickKey => ({ store: 0, image: 'c', level: 0, time: 0, x, y: 0, z: 0 })

  /** A loader whose requests the test settles by hand. */
  function loader() {
    const pending = new Map<
      string,
      { resolve: (v: Float32Array | 'absent') => void; signal: AbortSignal }
    >()
    const calls: string[] = []
    const load = (k: BrickKey, signal: AbortSignal) =>
      new Promise<Float32Array | 'absent'>((resolve) => {
        calls.push(brickId(k))
        pending.set(brickId(k), { resolve, signal })
      })
    return { load, pending, calls }
  }

  test('at_most_max_in_flight_requests_run', () => {
    const l = loader()
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 2,
      resident: () => false,
      onBrick: () => undefined,
      onFailed: () => undefined,
      release: () => undefined,
    })
    s.want([key(0), key(1), key(2), key(3)])
    expect(l.calls.length).toBe(2)
  })

  test('an_absent_chunk_is_requested_once', async () => {
    const l = loader()
    const got: string[] = []
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 4,
      resident: () => false,
      onBrick: (k, data) => got.push(`${brickId(k)}:${data === 'absent' ? 'absent' : 'data'}`),
      onFailed: () => undefined,
      release: () => undefined,
    })
    s.want([key(0)])
    l.pending.get(brickId(key(0)))?.resolve('absent')
    await Promise.resolve()
    await Promise.resolve()
    s.want([key(0)])
    s.want([key(0)])
    expect(l.calls).toEqual([brickId(key(0))])
    expect(got).toEqual([`${brickId(key(0))}:absent`])
    expect(s.absent.has(brickId(key(0)))).toBe(true)
  })

  test('the_data_of_a_brick_no_longer_wanted_is_given_back', async () => {
    // its buffer goes back to the decoding workers (`release`), not to the page's garbage: a
    // brick of 1 MiB a few hundred times a second made the page's collector run every few frames
    const l = loader()
    const got: string[] = []
    const released: Float32Array[] = []
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 4,
      resident: () => false,
      onBrick: (k) => got.push(brickId(k)),
      onFailed: () => undefined,
      release: (data) => released.push(data),
    })
    s.want([key(0), key(1)])
    s.want([key(1)])
    const late = new Float32Array(8)
    l.pending.get(brickId(key(0)))?.resolve(late)
    l.pending.get(brickId(key(1)))?.resolve(new Float32Array(8))
    await Promise.resolve()
    await Promise.resolve()
    expect(got).toEqual([brickId(key(1))])
    expect(released).toEqual([late])
    expect(released[0]).toBe(late)
  })

  test('a_brick_no_longer_wanted_is_aborted', () => {
    const l = loader()
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 4,
      resident: () => false,
      onBrick: () => undefined,
      onFailed: () => undefined,
      release: () => undefined,
    })
    s.want([key(0), key(1)])
    s.want([key(1), key(2)])
    expect(l.pending.get(brickId(key(0)))?.signal.aborted).toBe(true)
    expect(l.pending.get(brickId(key(1)))?.signal.aborted).toBe(false)
    expect(l.calls).toContain(brickId(key(2)))
  })

  test('a_resident_brick_is_not_requested', () => {
    const l = loader()
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 4,
      resident: (id) => id === brickId(key(1)),
      onBrick: () => undefined,
      onFailed: () => undefined,
      release: () => undefined,
    })
    s.want([key(0), key(1)])
    expect(l.calls).toEqual([brickId(key(0))])
  })

  test('a_failed_brick_is_reported_and_not_retried_at_once', async () => {
    const calls: string[] = []
    const failed: string[] = []
    const s = new BrickScheduler({
      load: (k) => {
        calls.push(brickId(k))
        return Promise.reject(new Error('broken'))
      },
      maxInFlight: 4,
      resident: () => false,
      onBrick: () => undefined,
      onFailed: (k, e) => failed.push(`${brickId(k)}:${e.message}`),
      release: () => undefined,
    })
    s.want([key(0)])
    await new Promise((r) => setTimeout(r, 0))
    s.want([key(0)])
    expect(failed).toEqual([`${brickId(key(0))}:broken`])
    expect(calls.length).toBe(1)
  })

  test('the_rate_is_how_fast_bricks_arrive_while_every_request_runs', async () => {
    let now = 0
    const l = loader()
    const arrived = new Set<string>()
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 2,
      resident: (id) => arrived.has(id),
      onBrick: (k) => arrived.add(brickId(k)),
      onFailed: () => undefined,
      release: () => undefined,
      now: () => now,
    })
    const settle = async (x: number, at: number) => {
      now = at
      l.pending.get(brickId(key(x)))?.resolve(new Float32Array(1))
      await Promise.resolve()
      await Promise.resolve()
    }
    s.want([0, 1, 2, 3, 4, 5].map(key))
    // the first arrival starts the measure: the time before it was a brick's whole way
    await settle(0, 100)
    expect(s.rate).toBeUndefined()
    // both requests running between arrivals 10 ms apart: 100 a second
    await settle(1, 110)
    await settle(2, 120)
    await settle(3, 130)
    expect(s.rate).toBeCloseTo(100)
    // one brick left to load: a request is free, the time until its arrival does not count
    await settle(4, 1000)
    await settle(5, 5000)
    expect(s.rate).toBeCloseTo(1000 / ((10 + 10 + 10 + 870) / 4))
  })

  test('the_rate_counts_bricks_of_data_only', async () => {
    // an absent chunk answers at once: it is no brick the loading delivered
    let now = 0
    const l = loader()
    const arrived = new Set<string>()
    const s = new BrickScheduler({
      load: l.load,
      maxInFlight: 2,
      resident: (id) => arrived.has(id),
      onBrick: (k) => arrived.add(brickId(k)),
      onFailed: () => undefined,
      release: () => undefined,
      now: () => now,
    })
    const settle = async (x: number, at: number, data: boolean) => {
      now = at
      l.pending.get(brickId(key(x)))?.resolve(data ? new Float32Array(1) : 'absent')
      await Promise.resolve()
      await Promise.resolve()
    }
    s.want([0, 1, 2, 3, 4, 5, 6].map(key))
    await settle(0, 100, true)
    // two absent ones between bricks 20 ms apart: 50 bricks a second, not 150
    await settle(1, 101, false)
    await settle(2, 102, false)
    await settle(3, 120, true)
    await settle(4, 140, true)
    expect(s.rate).toBeCloseTo(50)
  })
})
