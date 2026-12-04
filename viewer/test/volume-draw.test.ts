// The step of the volume's ray march (volume-draw.ts): half the smallest edge of a voxel, the
// voxel the length its opacity is per; the bands of rows the march at rest goes in.
import { describe, expect, it } from 'vitest'
import { VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import {
  bandEnd,
  extinctionOf,
  nextBand,
  timeBand,
  voxelStep,
  type BandPlan,
  type LastBand,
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

describe('the bands of the march at rest', () => {
  const rows = (...ms: number[]) => Float64Array.from(ms)
  const ends = (plan: BandPlan) => [plan.start, plan.end]

  it('take as many rows as fit in the budget by their times, at least one, at most the cap', () => {
    expect(bandEnd(rows(10, 10, 10, 10, 10), 0, 25, 9)).toEqual({
      start: 0,
      end: 2,
      estimate: 20,
      scale: 1,
    })
    expect(ends(bandEnd(rows(10, 10, 10, 10, 10), 1, 30, 9))).toEqual([1, 4])
    // the rest of the rows within the budget: all of them
    expect(ends(bandEnd(rows(1, 1, 1, 1), 1, 100, 9))).toEqual([1, 4])
    // a row longer than the budget alone
    expect(ends(bandEnd(rows(1, 500, 1), 1, 100, 9))).toEqual([1, 2])
    expect(ends(bandEnd(rows(1, 1, 1, 1, 1), 0, 100, 2))).toEqual([0, 2])
    // scaled: the times of an earlier view, twice as long now
    expect(bandEnd(rows(10, 10, 10, 10), 0, 45, 9, 2)).toEqual({
      start: 0,
      end: 2,
      estimate: 40,
      scale: 2,
    })
  })

  it('take a row never timed as the one before it, nothing without one', () => {
    expect(ends(bandEnd(rows(10, NaN, NaN, NaN, NaN, NaN, NaN), 1, 35, 9))).toEqual([1, 4])
    expect(bandEnd(rows(NaN, NaN, NaN, NaN), 0, 1, 3)).toEqual({
      start: 0,
      end: 3,
      estimate: 0,
      scale: 1,
    })
  })

  it('time each row of a band alike', () => {
    const ms = rows(NaN, NaN, NaN, NaN)
    timeBand(ms, 1, 3, 30)
    expect([...ms]).toEqual([NaN, 15, 15, NaN])
  })

  const last = (band: Partial<LastBand>): LastBand => ({
    start: 0,
    end: 10,
    estimate: 100,
    scale: 1,
    same: true,
    parts: [0],
    height: 64,
    ms: 100,
    ...band,
  })
  const timed = (ms: number) => new Float64Array(64).fill(ms)

  it('go on with the march of the same cloud where its last band ended', () => {
    expect(ends(nextBand(timed(1), [0], last({}), 1000, 500))).toEqual([10, 30])
    // another cloud (a move), other parts, another size, or the march whole: from the top
    for (const other of [
      last({ same: false }),
      last({ parts: [0, 1] }),
      last({ height: 32 }),
      last({ start: 60, end: 64 }),
    ]) {
      expect(nextBand(timed(1), [0], other, 1000, 500).start).toBe(0)
    }
  })

  it('start a march with a small band, but on a device which marched the last in budget', () => {
    // 64 rows: 2 at first
    expect(ends(nextBand(timed(1), [0], undefined, 1000, 500))).toEqual([0, 2])
    expect(ends(nextBand(timed(1), [0], undefined, undefined, 500))).toEqual([0, 2])
    expect(ends(nextBand(timed(1), [0], undefined, 64, 500))).toEqual([0, 64])
  })

  it('stay near the budget when the rows take longer than their old times', () => {
    // the times of a view whose rows were cheap; the mesh now fills them, 40 times dearer
    const height = 600
    const rowMs = new Float64Array(height).fill(0.5)
    const cost = 20
    const budget = 500
    let band: LastBand | undefined
    const taken: number[] = []
    while (!band || band.end < height) {
      const plan = nextBand(rowMs, [0], band, 5000, budget)
      const ms = (plan.end - plan.start) * cost
      timeBand(rowMs, plan.start, plan.end, ms)
      band = { ...plan, same: true, parts: [0], height, ms }
      taken.push(ms)
    }
    expect(Math.max(...taken)).toBeLessThanOrEqual(budget)
    // not narrower than needed either
    expect(taken.length).toBeLessThan(Math.ceil((height * cost) / budget) + 8)
  })
})
