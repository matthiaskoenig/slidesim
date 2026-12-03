// The step of the volume's ray march (volume-draw.ts): half the smallest edge of a voxel, the
// voxel the length its opacity is per.
import { describe, expect, it } from 'vitest'
import { VOLUME_EXTINCTION } from '../src/gpu3d/resample'
import { extinctionOf, voxelStep } from '../src/gpu3d/volume-draw'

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
