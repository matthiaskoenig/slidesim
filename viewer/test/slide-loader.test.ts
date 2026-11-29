import { describe, expect, test } from 'vitest'
import { SlideLoader } from '../src/gpu/slide-loader'
import { tileKey, type TileRef } from '../src/gpu/slide-pass'
import type { SlideSource, SlideTile } from '../src/source/slide'

/** A load of the fake source, settled by the test. */
interface Pending {
  key: string
  signal: AbortSignal | undefined
  resolve: () => void
  reject: (error: Error) => void
}

/** A source whose tile loads wait for the test, and record their aborts. */
function fakeSource(tile = 256): { source: SlideSource; pending: Pending[]; aborted: string[] } {
  const pending: Pending[] = []
  const aborted: string[] = []
  const source: SlideSource = {
    url: 'http://x/slide.zarr',
    name: 'fake',
    storeName: 'slide',
    version: '0.5',
    channels: 3,
    rgb: true,
    levels: [
      { path: '0', um_per_px: 1, shape: [4096, 4096], tile: [tile, tile], origin_um: [0, 0] },
    ],
    tile: (level, row, col, signal) =>
      new Promise<SlideTile>((resolve, reject) => {
        const key = tileKey({ level, row, col })
        signal?.addEventListener('abort', () => {
          aborted.push(key)
          reject(new DOMException('aborted', 'AbortError'))
        })
        pending.push({
          key,
          signal,
          resolve: () => {
            resolve({ level, row, col, rows: 1, cols: 1, data: new Uint8Array(4) })
          },
          reject,
        })
      }),
  }
  return { source, pending, aborted }
}

const refs = (n: number, row = 0): TileRef[] =>
  Array.from({ length: n }, (_, col) => ({ level: 0, row, col }))

/** Lets the settled promises' handlers run. */
const settle = () => new Promise((done) => setTimeout(done, 0))

describe('SlideLoader', () => {
  test('loads_in_order_up_to_the_limit', async () => {
    const { source, pending } = fakeSource()
    const got: string[] = []
    let changes = 0
    const loader = new SlideLoader(source, {
      onTile: (ref) => got.push(tileKey(ref)),
      onChange: () => changes++,
      concurrency: 2,
    })
    loader.want(refs(5))
    expect(pending.map((p) => p.key)).toEqual(['0/0/0', '0/0/1'])
    expect(loader.state()).toEqual({ loading: 5 })
    expect(changes).toBe(1)
    pending[1]?.resolve()
    await settle()
    expect(got).toEqual(['0/0/1'])
    // the next in the order takes its place
    expect(pending.map((p) => p.key)).toEqual(['0/0/0', '0/0/1', '0/0/2'])
    expect(loader.state()).toEqual({ loading: 4 })
    expect(changes).toBe(2)
  })

  test('a_load_the_view_no_longer_wants_is_cancelled_and_counted_out', async () => {
    const { source, pending, aborted } = fakeSource()
    const states: number[] = []
    const loader = new SlideLoader(source, {
      onTile: () => undefined,
      onChange: () => states.push(loader.state().loading),
    })
    loader.want(refs(2))
    pending[0]?.resolve()
    await settle()
    expect(states).toEqual([2, 1])
    // the view leaves the tile still loading: cancelled, and the change told
    loader.want([])
    expect(aborted).toEqual(['0/0/1'])
    expect(states).toEqual([2, 1, 0])
    await settle()
    expect(loader.state()).toEqual({ loading: 0 })
  })

  test('a_failed_tile_is_not_asked_for_again_by_this_loader', async () => {
    const { source, pending } = fakeSource()
    const loader = new SlideLoader(source, { onTile: () => undefined, onChange: () => undefined })
    const warn = console.warn
    console.warn = () => undefined
    try {
      loader.want(refs(1))
      pending[0]?.reject(new Error('HTTP 500'))
      await settle()
    } finally {
      console.warn = warn
    }
    expect(loader.state()).toEqual({ loading: 0, error: 'HTTP 500' })
    loader.want(refs(1))
    expect(pending).toHaveLength(1)
    // a new loader (the slide set again) asks again
    const again = new SlideLoader(source, { onTile: () => undefined, onChange: () => undefined })
    again.want(refs(1))
    expect(pending).toHaveLength(2)
  })

  test('tiles_larger_than_the_gpu_takes_are_refused', () => {
    const { source, pending } = fakeSource(9000)
    const loader = new SlideLoader(source, {
      onTile: () => undefined,
      onChange: () => undefined,
      maxTile: () => 8190,
    })
    loader.want(refs(1))
    expect(pending).toEqual([])
    expect(loader.state()).toEqual({
      loading: 0,
      error: "the slide's tiles of 9000 x 9000 px are larger than this GPU's textures (8190 px)",
    })
  })

  test('stop_cancels_everything', async () => {
    const { source, aborted } = fakeSource()
    const got: string[] = []
    const loader = new SlideLoader(source, {
      onTile: (ref) => got.push(tileKey(ref)),
      onChange: () => undefined,
      concurrency: 2,
    })
    loader.want(refs(4))
    loader.stop()
    expect(aborted).toEqual(['0/0/0', '0/0/1'])
    expect(loader.state()).toEqual({ loading: 0 })
    loader.want(refs(4))
    await settle()
    expect(loader.state()).toEqual({ loading: 0 })
    expect(got).toEqual([])
  })
})
