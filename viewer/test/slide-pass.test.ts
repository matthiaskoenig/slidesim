import { describe, expect, test } from 'vitest'
import { LruBytes } from '../src/gpu/lru'
import { planSlide, tileBox, tileKey } from '../src/gpu/slide-pass'
import type { SlideLevel } from '../src/source/slide'

/** A pyramid of 1000 x 1500 px of 0.5 um, 3 levels, tiles of 256, placed as the source does. */
const LEVELS: SlideLevel[] = [0, 1, 2].map((k) => {
  const f = 2 ** k
  return {
    path: String(k),
    um_per_px: 0.5 * f,
    shape: [Math.floor(1000 / f), Math.floor(1500 / f)] as [number, number],
    tile: [256, 256] as [number, number],
    origin_um: [((f - 1) / 2) * 0.5, ((f - 1) / 2) * 0.5] as [number, number],
  }
})

function level(k: number): SlideLevel {
  const found = LEVELS[k]
  if (!found) throw new Error(`no level ${String(k)}`)
  return found
}

describe('the slide pass', () => {
  test('lru_evicts_by_bytes_but_what_is_kept', () => {
    const released: string[] = []
    const lru = new LruBytes<string>(100, (v) => released.push(v))
    lru.set('a', 'A', 40)
    lru.set('b', 'B', 40)
    expect(lru.get('a')).toBe('A') // a is now the most recently used
    lru.set('c', 'C', 40)
    expect(released).toEqual(['B'])
    expect([lru.has('a'), lru.has('b'), lru.has('c')]).toEqual([true, false, true])
    expect(lru.bytes).toBe(80)
    // the tiles shown stay, over the budget if need be
    lru.set('d', 'D', 90, new Set(['a', 'c']))
    expect(lru.bytes).toBe(170)
    expect(released).toEqual(['B'])
    lru.evict()
    expect(released).toEqual(['B', 'A', 'C'])
    expect(lru.bytes).toBe(90)
    lru.set('d', 'D2', 10)
    expect(released.at(-1)).toBe('D')
    lru.clear()
    expect([lru.size, lru.bytes]).toEqual([0, 0])
  })

  test('tiles_cover_the_level_edge_to_edge', () => {
    const one = level(1)
    // level 1: pixel j centred on level-0 pixels 2 j and 2 j + 1, 0.25 um from level 0's
    expect(tileBox(one, 0, 0)).toEqual({ min: [-0.25, -0.25], max: [255.75, 255.75] })
    // the last tile of a row is less than a tile: 750 - 512 = 238 px
    expect(tileBox(one, 1, 2)).toEqual({ min: [511.75, 255.75], max: [749.75, 499.75] })
    // neighbours share their edge exactly
    expect(tileBox(one, 0, 1).min[0]).toBe(tileBox(one, 0, 0).max[0])
  })

  test('plan_draws_the_visible_tiles_of_the_level_of_the_view', () => {
    const view = { min: [100, 50] as [number, number], max: [300, 200] as [number, number] }
    // 0.9 um per device px: level 0 (0.5 um) is the coarsest not coarser
    const plan = planSlide(LEVELS, view, 0.9, () => true)
    expect(plan.level).toBe(0)
    // x 100 to 300 um is level-0 pixels 200 to 600 (tiles 0 to 2), y 50 to 200 is 100 to 400
    expect(plan.visible.map(tileKey).sort()).toEqual(
      ['0/0/0', '0/0/1', '0/0/2', '0/1/0', '0/1/1', '0/1/2'].sort(),
    )
    // nearest the centre (200, 125) first: tile (0, 1) spans x 127.75 to 255.75, y -0.25 to 127.75
    expect(tileKey(plan.visible[0] ?? { level: -1, row: 0, col: 0 })).toBe('0/0/1')
    expect(plan.quads).toHaveLength(6)
    const q = plan.quads.find((x) => tileKey(x.tile) === '0/1/2')
    expect(q?.texels).toEqual({ min: [0, 0], max: [256, 256] })
  })

  test('a_missing_tile_is_stood_in_for_by_a_coarser_or_finer_one', () => {
    const view = { min: [0, 0] as [number, number], max: [100, 100] as [number, number] }
    // level 1 is the view's; of it, nothing is loaded; level 2's tile (0, 0) is
    const plan = planSlide(LEVELS, view, 1.5, (key) => key === '2/0/0')
    expect(plan.level).toBe(1)
    expect(plan.visible.map(tileKey)).toEqual(['1/0/0'])
    expect(plan.quads).toHaveLength(1)
    const [q] = plan.quads
    expect(tileKey(q?.tile ?? { level: -1, row: 0, col: 0 })).toBe('2/0/0')
    // level 1's tile (0, 0) is level 2's texels 0 to 128 (each 2 x 2 of its pixels): the levels'
    // pixels share their edges, at -0.25 um, half a level-0 pixel left of the um origin
    expect(q?.box).toEqual(tileBox(level(1), 0, 0))
    expect(q?.texels.min[0]).toBeCloseTo(0, 12)
    expect(q?.texels.max[0]).toBeCloseTo(128, 12)

    // none coarser: the finer level's tiles which are there
    const finer = planSlide(LEVELS, view, 1.5, (key) => key === '0/0/0' || key === '0/0/1')
    expect(finer.quads.map((x) => tileKey(x.tile)).sort()).toEqual(['0/0/0', '0/0/1'])
    for (const x of finer.quads) {
      const box = tileBox(level(0), x.tile.row, x.tile.col)
      expect(x.box.min[0]).toBeGreaterThanOrEqual(box.min[0])
      expect(x.box.max[0]).toBeLessThanOrEqual(box.max[0])
    }
    // nothing loaded at all: nothing drawn, the tile asked for
    const none = planSlide(LEVELS, view, 1.5, () => false)
    expect(none.quads).toEqual([])
    expect(none.visible.map(tileKey)).toEqual(['1/0/0'])
  })
})
