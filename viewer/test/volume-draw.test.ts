// The step of the volume's ray march (volume-draw.ts): half the smallest edge of a voxel, the
// voxel the length its opacity is per; the bands of rows the march at rest goes in.
import { describe, expect, it } from 'vitest'
import { VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import { bandEnd, extinctionOf, timeBand, voxelStep } from '../src/gpu3d/volume-draw'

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

  it('take as many rows as fit in the budget by their times, at least one', () => {
    expect(bandEnd(rows(10, 10, 10, 10, 10), 0, 25, 2)).toBe(2)
    expect(bandEnd(rows(10, 10, 10, 10, 10), 1, 30, 2)).toBe(4)
    // the rest of the rows within the budget: all of them
    expect(bandEnd(rows(1, 1, 1, 1), 1, 100, 1)).toBe(4)
    // a row longer than the budget alone
    expect(bandEnd(rows(1, 500, 1), 1, 100, 1)).toBe(2)
  })

  it('take a row never timed as the one before it, at most `cap` of them', () => {
    const ms = rows(10, NaN, NaN, NaN, NaN, NaN, NaN)
    expect(bandEnd(ms, 1, 35, 10)).toBe(4)
    expect(bandEnd(ms, 1, 1000, 2)).toBe(3)
    // timed rows first, then the cap counts the band's rows
    expect(bandEnd(rows(1, 1, 1, NaN, NaN, NaN), 0, 1000, 4)).toBe(4)
    // none timed: `cap` of them
    expect(bandEnd(rows(NaN, NaN, NaN, NaN), 0, 1, 3)).toBe(3)
    expect(bandEnd(rows(NaN, NaN, NaN, NaN), 2, 1, 3)).toBe(4)
  })

  it('time each row of a band alike', () => {
    const ms = rows(NaN, NaN, NaN, NaN)
    timeBand(ms, 1, 3, 30)
    expect([...ms]).toEqual([NaN, 15, 15, NaN])
  })
})
