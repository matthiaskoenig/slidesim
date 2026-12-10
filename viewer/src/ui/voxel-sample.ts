// The sample of a voxel image's values, which decides its default scale and iso values: its
// coarsest level whole at one output time, gathered from the coarsest bricks the first pictures
// bring (`VoxelEngine.onCoarseBrick`: no read of its own). It keeps the time of its first brick
// while that time's bricks still arrive, so that playback, which brings each next time's bricks
// in turn, does not start it again at every step; a time whose bricks stopped coming (the time
// shown moved on before they all came) is given up for the next brick's.
import type { BrickKey } from '../../voxel/bricks/key'
import { valueSample, type ValueSample } from '../../voxel/ui/ranges'

/** How long a sample waits for its time's next brick before another time's starts it again, ms. */
export const SAMPLE_STALE_MS = 1000

interface Gathering {
  time: number
  /** The bricks gathered, `x,y,z`. */
  bricks: Set<string>
  values: number[]
  /** When its last brick came, ms. */
  last: number
}

/** The samples being gathered, by image. */
export class SampleGather {
  readonly #gathering = new Map<string, Gathering>()

  /**
   * Coarsest brick `k` arrived at `now` (ms), `data` its values (`absent`: none), of a level of
   * `whole` bricks: the sample of its image once its time's are all in (none where they hold no
   * finite value), else undefined.
   */
  add(
    k: BrickKey,
    data: Float32Array | 'absent',
    whole: number,
    now: number,
  ): ValueSample | undefined {
    let got = this.#gathering.get(k.image)
    if (got && got.time !== k.time) {
      if (now - got.last < SAMPLE_STALE_MS) return undefined
      got = undefined
    }
    if (!got) {
      got = { time: k.time, bricks: new Set(), values: [], last: now }
      this.#gathering.set(k.image, got)
    }
    const id = `${String(k.x)},${String(k.y)},${String(k.z)}`
    if (got.bricks.has(id)) return undefined
    got.bricks.add(id)
    got.last = now
    if (data !== 'absent') for (const v of data) if (Number.isFinite(v)) got.values.push(v)
    if (got.bricks.size < whole) return undefined
    this.#gathering.delete(k.image)
    return got.values.length > 0 ? valueSample(got.values) : undefined
  }
}
