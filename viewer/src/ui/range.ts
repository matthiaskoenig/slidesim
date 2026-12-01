// The range of values the colormap spans: auto per time (the extent of the frame shown), auto over
// all written times (the union of the stored extents of the layer), or fixed (entered by the user).
import type { LayerId, ResultSource } from '../source/types'

export type RangeMode = 'time' | 'all' | 'fixed'

export const RANGE_MODES: readonly { mode: RangeMode; label: string }[] = [
  { mode: 'time', label: 'Auto, this time' },
  { mode: 'all', label: 'Auto, all times' },
  { mode: 'fixed', label: 'Fixed' },
]

export interface RangeInputs {
  mode: RangeMode
  /** The extent of the frame shown. */
  frame: [number, number] | undefined
  /** The extent over all written times, once the extents are read. */
  all: [number, number] | undefined
  /** The values entered. */
  fixed: [number, number]
}

/** The range for the colormap; the frame's while the extent over all times is not read. */
export function resolveRange(inputs: RangeInputs): [number, number] {
  const { mode, frame, all, fixed } = inputs
  if (mode === 'fixed') {
    const [lo, hi] = fixed
    return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : (frame ?? [0, 1])
  }
  if (mode === 'all' && all) return all
  return frame ?? [0, 1]
}

/** The smallest box holding all `extents` (null entries: frames without a finite value). */
export function unionOf(
  extents: readonly ([number, number] | null)[],
): [number, number] | undefined {
  let lo = Infinity
  let hi = -Infinity
  for (const e of extents) {
    if (!e) continue
    lo = Math.min(lo, e[0])
    hi = Math.max(hi, e[1])
  }
  return lo <= hi ? [lo, hi] : undefined
}

/** `v` to 3 significant digits as a number: what a fixed range starts from. */
export function round3(v: number): number {
  return Number.isFinite(v) ? Number(v.toPrecision(3)) : v
}

/** The extents read at once from the source: its requests are small, one per time. */
const EXTENT_BATCH = 64

/**
 * The union of the stored extents of the times `from .. written - 1` of `layer`: no frame is
 * loaded. Times without an extent (not written yet, no finite value) join nothing.
 */
export async function rangeOfAllTimes(
  source: ResultSource,
  layer: LayerId,
  written: number,
  from = 0,
  signal?: AbortSignal,
): Promise<[number, number] | undefined> {
  const found: ([number, number] | null)[] = []
  for (let k = from; k < written; k += EXTENT_BATCH) {
    const ks = Array.from({ length: Math.min(EXTENT_BATCH, written - k) }, (_, i) => k + i)
    const batch = await Promise.all(ks.map((t) => source.extent(layer, t, signal)))
    for (const e of batch) found.push(e ?? null)
  }
  return unionOf(found)
}
