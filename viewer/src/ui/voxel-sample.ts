// The sample of a voxel image's values, which decides its default scale, the low end of its log
// range from 0 and its iso values: its coarsest level whole at one time fixed by the data, the
// last time written at which the image is written (`sampleTime`), so that it is the same whatever
// time a session opened at, and follows the newest time of a store being written. The engine
// reads its bricks with the first view that asks (`PanelView.sample`), and hands each coarsest
// brick to `VoxelEngine.onCoarseBrick`, whatever time it is of: only the sample time's are taken.
import type { BrickKey } from '../../voxel/bricks/key'
import { heldAt, type VoxelImage } from '../../voxel/store/meta'
import { valueSample, type ValueSample } from '../../voxel/ui/ranges'

/**
 * The time index of the sample of `image` among the `written` first: the last at which its
 * coarsest level is written; 0 for a property (one value for every time, read at time 0); none
 * where no such time is written yet.
 */
export function sampleTime(image: VoxelImage, written: number): number | undefined {
  if (image.kind === 'property') return 0
  const coarsest = image.levels.length - 1
  for (let t = written - 1; t >= 0; t--) if (heldAt(image, coarsest, t)) return t
  return undefined
}

interface Gathering {
  time: number
  /** The bricks gathered, `x,y,z`. */
  bricks: Set<string>
  values: number[]
}

/** The samples being gathered, by image. */
export class SampleGather {
  readonly #gathering = new Map<string, Gathering>()

  /**
   * Coarsest brick `k` arrived, `data` its values (`absent`: none), of a level of `whole` bricks,
   * the sample of its image wanted at time `at` (`sampleTime`): the sample once that time's are
   * all in (none where they hold no finite value), else undefined. A brick of another time is not
   * taken; a gathering of an older sample time is given up.
   */
  add(
    k: BrickKey,
    data: Float32Array | 'absent',
    whole: number,
    at: number,
  ): ValueSample | undefined {
    if (k.time !== at) return undefined
    let got = this.#gathering.get(k.image)
    if (got?.time !== at) {
      got = { time: at, bricks: new Set(), values: [] }
      this.#gathering.set(k.image, got)
    }
    const id = `${String(k.x)},${String(k.y)},${String(k.z)}`
    if (got.bricks.has(id)) return undefined
    got.bricks.add(id)
    if (data !== 'absent') for (const v of data) if (Number.isFinite(v)) got.values.push(v)
    if (got.bricks.size < whole) return undefined
    this.#gathering.delete(k.image)
    return got.values.length > 0 ? valueSample(got.values) : undefined
  }
}
