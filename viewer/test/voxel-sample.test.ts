// The sample of a voxel image's values (src/ui/voxel-sample.ts): its coarsest level whole at one
// time, from the bricks the first pictures bring; another time's bricks wait while that time's
// still arrive, and start it again once they stopped (the time moved on); playback interleaving
// the times keeps the first.
import { describe, expect, test } from 'vitest'
import type { BrickKey } from '../voxel/bricks/key'
import { SAMPLE_STALE_MS, SampleGather } from '../src/ui/voxel-sample'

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

describe('the sample of an image', () => {
  test('a_sample_is_its_coarsest_level_whole_at_one_time', () => {
    const gather = new SampleGather()
    expect(gather.add(brick(0, 0), values(1, 2), 2, 0)).toBeUndefined()
    // another time's brick, while the first time's still arrive: not taken
    expect(gather.add(brick(1, 1), values(100), 2, 10)).toBeUndefined()
    // the same brick again counts once
    expect(gather.add(brick(0, 0), values(1, 2), 2, 20)).toBeUndefined()
    const sample = gather.add(brick(0, 1), values(3, NaN), 2, 30)
    expect(sample?.sorted).toEqual(Float64Array.from([1, 2, 3]))
  })

  test('a_sample_whose_time_was_left_starts_again_at_another', () => {
    const gather = new SampleGather()
    gather.add(brick(0, 0), values(1), 2, 0)
    // the time moved on before time 0's other brick came: once stale, time 2's start it again
    expect(gather.add(brick(2, 0), values(50), 2, SAMPLE_STALE_MS - 1)).toBeUndefined()
    expect(gather.add(brick(2, 0), values(50), 2, SAMPLE_STALE_MS + 1)).toBeUndefined()
    const sample = gather.add(brick(2, 1), values(60), 2, SAMPLE_STALE_MS + 20)
    expect(sample?.sorted).toEqual(Float64Array.from([50, 60]))
  })

  test('a_sample_completes_while_playback_steps_through_the_times', () => {
    const gather = new SampleGather()
    // at 10/s: a brick of the time the sample began, then of each next time, in turn
    let sample
    for (let k = 0; k < 4 && !sample; k++) {
      sample = gather.add(brick(0, k), values(k), 4, 100 * k)
      gather.add(brick(k + 1, 0), values(1000), 4, 100 * k + 50)
    }
    expect(sample?.sorted).toEqual(Float64Array.from([0, 1, 2, 3]))
  })

  test('absent_bricks_count_and_a_sample_of_no_values_is_none', () => {
    const gather = new SampleGather()
    gather.add(brick(0, 0), 'absent', 2, 0)
    expect(gather.add(brick(0, 1), 'absent', 2, 10)).toBeUndefined()
    // gathered again from the next brick on
    expect(gather.add(brick(1, 0), values(5), 1, 20)?.sorted).toEqual(Float64Array.from([5]))
  })
})
