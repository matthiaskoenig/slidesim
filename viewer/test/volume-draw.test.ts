// The step of the volume's ray march (volume-draw.ts): half the smallest edge of a voxel, the
// voxel the length its opacity is per.
import { describe, expect, it } from 'vitest'
import { voxelStep } from '../src/gpu3d/volume-draw'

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
