import { describe, expect, test } from 'vitest'
import { shareTiles, type SlideSource, type SlideTile } from '../src/source/slide'

interface Load {
  key: string
  signal: AbortSignal | undefined
  resolve: () => void
}

/** A slide whose tile loads wait for the test, and record their aborts. */
function fakeSlide(): { source: SlideSource; loads: Load[]; aborted: string[] } {
  const loads: Load[] = []
  const aborted: string[] = []
  const source: SlideSource = {
    url: 'http://x/slide.zarr',
    name: 'slide',
    storeName: 'slide',
    version: '0.5',
    levels: [],
    channels: 3,
    rgb: true,
    tile: (level, row, col, signal) =>
      new Promise<SlideTile>((resolve, reject) => {
        const key = `${String(level)}/${String(row)}/${String(col)}`
        signal?.addEventListener('abort', () => {
          aborted.push(key)
          reject(new DOMException('aborted', 'AbortError'))
        })
        loads.push({
          key,
          signal,
          resolve: () => {
            resolve({ level, row, col, rows: 1, cols: 1, data: new Uint8Array(4) })
          },
        })
      }),
  }
  return { source, loads, aborted }
}

describe('the tiles of a slide shared by the panels', () => {
  test('sharing_keeps_every_field_of_the_source', () => {
    const { source } = fakeSlide()
    // `later` stands for a field added to SlideSource after this: a shared source is the source
    // with its tiles taken over, so nothing of it may be left behind by a copy made field by field
    const grown = { ...source, registered: { to: 'he' }, later: 7 } as unknown as SlideSource
    const shared = shareTiles(grown) as unknown as Record<string, unknown>
    const mine = grown as unknown as Record<string, unknown>
    for (const key of Object.keys(mine)) {
      if (key === 'tile') continue
      expect({ [key]: shared[key] }).toEqual({ [key]: mine[key] })
    }
    // the tiles alone are its own, so that the loads are shared
    expect(shared.tile).not.toBe(mine.tile)
  })

  test('sharing_keeps_what_the_slide_is_registered_onto', () => {
    const { source } = fakeSlide()
    const registered = { to: 'he', median_um: 23.3, p95_um: 50.4 }
    const shared = shareTiles({ ...source, registered })
    // the toolbar and the About panel read it off the shared source, not off the opened one
    expect(shared.registered).toEqual(registered)
    expect(shareTiles(source).registered).toBeUndefined()
  })

  test('the_same_tile_loads_once', async () => {
    const { source, loads } = fakeSlide()
    const shared = shareTiles(source)
    expect(shared.name).toBe('slide')
    expect(shared.levels).toBe(source.levels)
    const a = shared.tile(0, 1, 2)
    const b = shared.tile(0, 1, 2)
    expect(loads.map((l) => l.key)).toEqual(['0/1/2'])
    loads[0]?.resolve()
    const [ta, tb] = await Promise.all([a, b])
    expect(ta).toBe(tb)
    // just loaded: kept for the panel which asks a moment later
    expect(await shared.tile(0, 1, 2)).toBe(ta)
    expect(loads).toHaveLength(1)
    // another tile loads on its own
    void shared.tile(0, 1, 3)
    expect(loads.map((l) => l.key)).toEqual(['0/1/2', '0/1/3'])
  })

  test('a_load_is_cancelled_once_no_panel_waits', async () => {
    const { source, loads, aborted } = fakeSlide()
    const shared = shareTiles(source)
    const one = new AbortController()
    const two = new AbortController()
    const a = shared.tile(1, 0, 0, one.signal)
    const b = shared.tile(1, 0, 0, two.signal)
    one.abort()
    await expect(a).rejects.toThrow()
    expect(aborted).toEqual([])
    two.abort()
    await expect(b).rejects.toThrow()
    expect(aborted).toEqual(['1/0/0'])
    // asked for again: a new load
    const c = shared.tile(1, 0, 0)
    expect(loads).toHaveLength(2)
    loads[1]?.resolve()
    await expect(c).resolves.toMatchObject({ level: 1, row: 0, col: 0 })
  })

  test('an_aborted_signal_rejects_at_once', async () => {
    const { source, loads } = fakeSlide()
    const shared = shareTiles(source)
    const gone = new AbortController()
    gone.abort()
    await expect(shared.tile(0, 0, 0, gone.signal)).rejects.toThrow()
    expect(loads).toHaveLength(0)
  })
})
