// The decoding workers' part (voxel/bricks/decoder.ts) on a store of the test's own: a brick's
// buffer given back (`recycle`) is the one the next brick is read into and handed on, moved; one
// not handed on (an absent chunk, an aborted or a failed read) is kept for the next. And the
// metadata a worker gets (pool.ts `workerMeta`): no record of the run, no descriptions.
import { describe, expect, test } from 'vitest'
import { decoder, RECYCLED_KEPT, type WorkerReply } from '../voxel/bricks/decoder'
import { workerMeta } from '../voxel/bricks/pool'
import type { VoxelMeta } from '../voxel/store/meta'
import type { VoxelStore } from '../voxel/store/open'

const BRICK = 64 ** 3

const META = {
  href: 'test.zarr',
  grid: { minUm: [0, 0, 0], voxelUm: 10, dims: [64, 64, 64] },
  times: [0],
  fields: ['data', 'absent', 'fails', 'slow'].map((name) => ({
    name,
    kind: 'field',
    levels: [{ level: 0, shape: [1, 64, 64, 64], scaleUm: 10, ranges: [[0, 1]] }],
    info: { long_name: name },
  })),
  properties: [],
  mriLevel: null,
  vessels: false,
  provenance: { engine: { version: '0.1.0' } },
} as unknown as VoxelMeta

/** A store whose chunks are by their image's name: values, absent, a failure, or slow (abortable). */
function fakeStore(): VoxelStore {
  return {
    meta: META,
    chunk: (name, _level, _t, _brick, signal, into) => {
      if (name === 'absent') return Promise.resolve('absent')
      if (name === 'fails') return Promise.reject(new Error('the chunk does not decode'))
      if (name === 'slow')
        return new Promise((_, reject) => {
          if (signal?.aborted) reject(new Error('aborted'))
          signal?.addEventListener('abort', () => {
            reject(new Error('aborted'))
          })
        })
      return Promise.resolve((into ?? new Float32Array(BRICK)).fill(7))
    },
  } as VoxelStore
}

function start() {
  const replies: { reply: WorkerReply; transfer: Transferable[] }[] = []
  const d = decoder(
    (reply, transfer = []) => replies.push({ reply, transfer }),
    () => Promise.resolve(fakeStore()),
  )
  void d.handle({ type: 'open', store: 0, source: 'test.zarr', meta: META })
  let id = 0
  const load = async (image: string) => {
    const request = { type: 'load', id: ++id, store: 0, image, level: 0, time: 0 } as const
    await d.handle({ ...request, brick: [0, 0, 0] })
    return replies.at(-1)
  }
  return { d, replies, load }
}

describe('the decoding workers', () => {
  test('a_brick_given_back_is_the_one_the_next_brick_is_read_into_and_moved', async () => {
    const { d, load } = start()
    const given = new Float32Array(BRICK)
    await d.handle({ type: 'recycle', brick: given })
    expect(d.kept()).toBe(1)
    const got = await load('data')
    const reply = got?.reply
    expect(reply && 'data' in reply && reply.data === given).toBe(true)
    expect(got?.transfer).toEqual([given.buffer])
    expect(given[0]).toBe(7)
    expect(d.kept()).toBe(0)
    // without one given back, a new brick
    const next = await load('data')
    expect(next?.reply && 'data' in next.reply && next.reply.data !== given).toBe(true)
  })

  test('a_buffer_not_handed_on_is_kept_absent_aborted_or_failed', async () => {
    const { d, replies, load } = start()
    const given = new Float32Array(BRICK)
    await d.handle({ type: 'recycle', brick: given })
    // absent: kept
    expect((await load('absent'))?.reply).toMatchObject({ absent: true })
    expect(d.kept()).toBe(1)
    // failed: kept, the error said
    const failed = (await load('fails'))?.reply
    expect(failed && 'error' in failed ? failed.error : '').toMatch(/decode/)
    expect(d.kept()).toBe(1)
    // aborted: kept, said aborted
    const slow = d.handle({
      type: 'load',
      id: 99,
      store: 0,
      image: 'slow',
      level: 0,
      time: 0,
      brick: [0, 0, 0],
    })
    expect(d.kept()).toBe(0)
    await d.handle({ type: 'abort', id: 99 })
    await slow
    expect(d.kept()).toBe(1)
    const aborted = replies.at(-1)?.reply
    expect(aborted && 'aborted' in aborted ? aborted.aborted : false).toBe(true)
    // the same buffer still, read into by the next brick
    const got = await load('data')
    expect(got?.reply && 'data' in got.reply && got.reply.data === given).toBe(true)
  })

  test('a_worker_keeps_at_most_its_share_of_buffers', async () => {
    const { d } = start()
    for (let k = 0; k < RECYCLED_KEPT + 3; k++)
      await d.handle({ type: 'recycle', brick: new Float32Array(BRICK) })
    expect(d.kept()).toBe(RECYCLED_KEPT)
  })

  test('a_worker_s_metadata_has_no_record_and_no_descriptions', () => {
    const lean = workerMeta(META)
    expect('provenance' in lean).toBe(false)
    expect(lean.fields.every((f) => !('info' in f))).toBe(true)
    expect(lean.fields.map((f) => f.levels)).toEqual(META.fields.map((f) => f.levels))
    expect(lean.grid).toEqual(META.grid)
  })
})
