// The sample of a voxel image's values (src/ui/voxel-sample.ts): its coarsest level whole at the
// last time written at which the image is written, the same whatever time a session opened at;
// bricks of other times are not taken, and a store which grows moves it to its newest time.
import { describe, expect, test } from 'vitest'
import type { BrickKey } from '../voxel/bricks/key'
import type { VoxelImage, VoxelLevel } from '../voxel/store/meta'
import { SampleGather, sampleTime } from '../src/ui/voxel-sample'

const brick = (time: number, x: number): BrickKey => ({
  store: 0,
  image: 'ged',
  level: 1,
  time,
  x,
  y: 0,
  z: 0,
})
const values = (...v: number[]) => Float32Array.from(v)

/** An image of two levels, its coarsest written at the times `at` of 4. */
function image(kind: VoxelImage['kind'], at: number[]): VoxelImage {
  const level = (written: number[]) =>
    ({
      ranges: Array.from({ length: 4 }, (_, t) => (written.includes(t) ? [0, 1] : null)),
    }) as unknown as VoxelLevel
  return { name: 'ged', kind, levels: [level([0, 1, 2, 3]), level(at)] }
}

describe('the time of the sample of an image', () => {
  test('the_last_written_time_at_which_its_coarsest_level_is', () => {
    expect(sampleTime(image('field', [0, 1, 2, 3]), 4)).toBe(3)
    // a store being written: its newest time
    expect(sampleTime(image('field', [0, 1, 2, 3]), 2)).toBe(1)
    // an image written at the first time only
    expect(sampleTime(image('field', [0]), 4)).toBe(0)
    expect(sampleTime(image('field', []), 4)).toBeUndefined()
    // a property: one value for every time, read at time 0
    expect(sampleTime(image('property', []), 4)).toBe(0)
  })
})

describe('the sample of an image', () => {
  test('a_sample_is_its_coarsest_level_whole_at_its_time', () => {
    const gather = new SampleGather()
    // the time shown's coarsest bricks (the first picture's): not taken
    expect(gather.add(brick(0, 0), values(100), 2, 2)).toBeUndefined()
    expect(gather.add(brick(0, 1), values(100), 2, 2)).toBeUndefined()
    expect(gather.add(brick(2, 0), values(1, 2), 2, 2)).toBeUndefined()
    // the same brick again counts once
    expect(gather.add(brick(2, 0), values(1, 2), 2, 2)).toBeUndefined()
    const sample = gather.add(brick(2, 1), values(3, NaN), 2, 2)
    expect(sample?.sorted).toEqual(Float64Array.from([1, 2, 3]))
  })

  test('a_newer_time_written_starts_it_again_there', () => {
    const gather = new SampleGather()
    gather.add(brick(2, 0), values(1), 2, 2)
    // time 3 was written meanwhile: time 2's bricks are given up for its
    expect(gather.add(brick(3, 0), values(50), 2, 3)).toBeUndefined()
    expect(gather.add(brick(2, 1), values(2), 2, 3)).toBeUndefined()
    const sample = gather.add(brick(3, 1), values(60), 2, 3)
    expect(sample?.sorted).toEqual(Float64Array.from([50, 60]))
  })

  test('absent_bricks_count_and_a_sample_of_no_values_is_none', () => {
    const gather = new SampleGather()
    gather.add(brick(0, 0), 'absent', 2, 0)
    expect(gather.add(brick(0, 1), 'absent', 2, 0)).toBeUndefined()
    // gathered again from the next brick on
    expect(gather.add(brick(0, 0), values(5), 1, 0)?.sorted).toEqual(Float64Array.from([5]))
  })
})
