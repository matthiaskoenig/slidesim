// The step of the volume's ray march (volume-draw.ts): half the smallest edge of a voxel, the
// voxel the length its opacity is per; the bands of rows the march at rest goes in.
import { describe, expect, it } from 'vitest'
import { VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import {
  bandEnd,
  extinctionOf,
  nextBand,
  shadowOf,
  timeBand,
  voxelStep,
  type BandPlan,
  type LastBand,
  type Shadow,
} from '../src/gpu3d/volume-draw'

describe('the step of the ray march', () => {
  it('is half the smallest edge of a voxel', () => {
    expect(voxelStep([600, 600, 600], [293, 293, 293])).toEqual({
      voxel: 600 / 293,
      step: 300 / 293,
    })
    // the grid follows the box's aspect, not exactly: the smallest edge counts
    expect(voxelStep([1640, 1560, 150], [661, 629, 60])).toEqual({
      voxel: 1560 / 629,
      step: 780 / 629,
    })
  })

  it('leaves out an axis without extent', () => {
    expect(voxelStep([100, 0, 50], [10, 1, 10])).toEqual({ voxel: 5, step: 2.5 })
    expect(voxelStep([0, 0, 0], [1, 1, 1])).toEqual({ voxel: 1, step: 0.5 })
  })
})

describe('the density of the cloud', () => {
  it('is per mean chord of the box, 4 V / S', () => {
    // a cube of side a: 2 a / 3
    expect(extinctionOf([600, 600, 600])).toBeCloseTo(VOLUME_EXTINCTION / 400, 12)
    // a slab of 1000 x 1000 x 75: 4 V / S = 4 * 75e6 / (2e6 + 3e5)
    expect(extinctionOf([1000, 1000, 75])).toBeCloseTo(VOLUME_EXTINCTION / (3e8 / 2.3e6), 12)
    // whatever the order of the sides, and none without extent
    expect(extinctionOf([75, 1000, 1000])).toBe(extinctionOf([1000, 1000, 75]))
    expect(extinctionOf([0, 0, 0])).toBe(0)
  })
})

describe('the shadow of the box', () => {
  // orthographic: x and y of -1 to 1 the whole target, w 1
  const ortho = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)

  it('is the rows and the rectangle the box covers, a row and a column wider each way', () => {
    // the box from -0.5 to 0.5: the middle half of a target of 200 x 100
    expect(shadowOf(ortho, [-0.5, -0.5, -0.5], [1, 1, 1], undefined, [200, 100])).toEqual({
      top: 24,
      bottom: 76,
      area: 52 * 102,
    })
  })

  it('is of the part the clip keeps', () => {
    // y kept below 0: the lower half of the box, the lower rows (y downwards on the target)
    const clip = { axis: 1 as const, position: 0, side: 1 as const }
    expect(shadowOf(ortho, [-0.5, -0.5, -0.5], [1, 1, 1], clip, [200, 100])).toEqual({
      top: 49,
      bottom: 76,
      area: 27 * 102,
    })
    // nothing kept
    const none = { axis: 1 as const, position: -1, side: 1 as const }
    expect(shadowOf(ortho, [-0.5, -0.5, -0.5], [1, 1, 1], none, [200, 100]).area).toBe(0)
  })

  it('is the whole target with a corner behind the eye', () => {
    const behind = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0)
    expect(shadowOf(behind, [-1, -1, -1], [2, 2, 2], undefined, [200, 100])).toEqual({
      top: 0,
      bottom: 100,
      area: 20000,
    })
  })
})

describe('the bands of the march at rest', () => {
  const rows = (...ms: number[]) => Float64Array.from(ms)
  const ends = (plan: BandPlan) => [plan.start, plan.end]
  const all = (height: number): Shadow => ({ top: 0, bottom: height, area: height * height })

  it('take as many rows as fit in the budget by their times, at least one, at most the cap', () => {
    const ten = rows(10, 10, 10, 10, 10)
    expect(bandEnd(ten, 0, 25, all(5), 9)).toEqual({ start: 0, end: 2, estimate: 20, scale: 1 })
    expect(ends(bandEnd(ten, 1, 30, all(5), 9))).toEqual([1, 4])
    // the rest of the rows within the budget: all of them
    expect(ends(bandEnd(rows(1, 1, 1, 1), 1, 100, all(4), 9))).toEqual([1, 4])
    // a row longer than the budget alone
    expect(ends(bandEnd(rows(1, 500, 1), 1, 100, all(3), 9))).toEqual([1, 2])
    expect(ends(bandEnd(rows(1, 1, 1, 1, 1), 0, 100, all(5), 2))).toEqual([0, 2])
    // scaled: the times of an earlier view, twice as long now
    expect(bandEnd(rows(10, 10, 10, 10), 0, 45, all(4), 9, 2).end).toBe(2)
  })

  it('take a row in the shadow as no faster than the row before the band, of this march', () => {
    // timed 1 in an earlier view, 10 in this one before the band
    expect(ends(bandEnd(rows(10, 1, 1, 1, 1, 1), 1, 35, all(6), 9))).toEqual([1, 4])
    // never timed: nothing, the cap alone bounds them
    expect(ends(bandEnd(rows(NaN, NaN, NaN, NaN), 0, 1, all(4), 3))).toEqual([0, 3])
  })

  it('take the rows outside the shadow as nothing, and count the cap in the shadow', () => {
    const shadow = { top: 4, bottom: 8, area: 40 }
    // rows 0 to 4 free, then 2 of the shadow
    expect(ends(bandEnd(new Float64Array(10).fill(100), 0, 1000, shadow, 2))).toEqual([0, 6])
    // past the shadow: all the rest
    expect(ends(bandEnd(new Float64Array(10).fill(100), 8, 1, shadow, 1))).toEqual([8, 10])
  })

  it('time each row of a band in the shadow alike, the others nothing', () => {
    const ms = rows(NaN, NaN, NaN, NaN, NaN)
    timeBand(ms, 1, 4, 30, { top: 2, bottom: 5, area: 3 })
    expect([...ms]).toEqual([NaN, 0, 15, 15, NaN])
    timeBand(ms, 0, 2, 8, { top: 4, bottom: 5, area: 1 })
    expect([...ms].slice(0, 2)).toEqual([4, 4])
  })

  const height = 64
  const last = (band: Partial<LastBand>): LastBand => ({
    start: 0,
    end: 10,
    estimate: 100,
    scale: 1,
    same: true,
    parts: [0],
    height,
    ms: 100,
    ...band,
  })
  const timed = (ms: number) => new Float64Array(height).fill(ms)
  const slow = { ms: 5000, area: height * height }

  it('go on with the march of the same cloud where its last band ended', () => {
    expect(ends(nextBand(timed(1), [0], last({}), slow, all(height), 500))).toEqual([10, 30])
    // another cloud (a move), other parts, another size, or the march whole: from the top
    for (const other of [
      last({ same: false }),
      last({ parts: [0, 1] }),
      last({ height: 32 }),
      last({ start: 60, end: 64 }),
    ]) {
      expect(nextBand(timed(1), [0], other, slow, all(height), 500).start).toBe(0)
    }
  })

  it('start a march with a small band, but on a device which marched the last in budget', () => {
    // 64 rows: 2 at first
    expect(ends(nextBand(timed(1), [0], undefined, slow, all(height), 500))).toEqual([0, 2])
    expect(ends(nextBand(timed(1), [0], undefined, undefined, all(height), 500))).toEqual([0, 2])
    const fast = { ms: 64, area: height * height }
    expect(ends(nextBand(timed(1), [0], undefined, fast, all(height), 500))).toEqual([0, 64])
  })

  it('band a march whose shadow grew past the budget of the last march, fast as that was', () => {
    // the last view: 10 % of the target at 200 ms; this one all of it
    const before = { ms: 200, area: 0.1 * height * height }
    const plan = nextBand(timed(0.1), [0], undefined, before, all(height), 500)
    expect(plan.end).toBeLessThan(height)
  })

  /** The longest band of a march on rows `cost` each, timed before as `stale`, in `shadow`. */
  function longest(cost: (row: number) => number, stale: Float64Array, shadow: Shadow): number {
    const rowMs = stale.slice()
    const budget = 500
    let band: LastBand | undefined
    const taken: number[] = []
    while (!band || band.end < rowMs.length) {
      const plan = nextBand(rowMs, [0], band, { ms: 5000, area: shadow.area }, shadow, budget)
      let ms = 0
      for (let row = plan.start; row < plan.end; row++) ms += cost(row)
      timeBand(rowMs, plan.start, plan.end, ms, shadow)
      band = { ...plan, same: true, parts: [0], height: rowMs.length, ms }
      taken.push(ms)
    }
    return Math.max(...taken)
  }

  it('stay near the budget when the rows take longer than their old times', () => {
    // the times of a view whose rows were cheap; the mesh now fills them, 40 times dearer
    expect(longest(() => 20, new Float64Array(600).fill(0.5), all(600))).toBeLessThanOrEqual(500)
  })

  it('stay near the budget when the march crosses from cheap rows into the mesh', () => {
    for (const top of [60, 100, 150, 250]) {
      // the rows above the mesh cheap, those through it 20 ms, all timed 0.5 ms before
      const cost = (row: number) => (row < top ? 0.1 : 20)
      const shadow = { top, bottom: 600, area: (600 - top) * 800 }
      const ms = longest(cost, new Float64Array(600).fill(0.5), shadow)
      expect(ms, String(top)).toBeLessThanOrEqual(1.5 * 500)
    }
  })
})
