// The range of values the colormap spans: auto per time (the extent of the frame shown), auto over
// all written times (the union of the stored extents of the layer), or fixed (entered by the user).
import type { LayerId, ResultSource } from '../source/types'

export type RangeMode = 'time' | 'all' | 'fixed'

export const RANGE_MODES: readonly { mode: RangeMode; label: string }[] = [
  { mode: 'time', label: 'Auto, this time' },
  { mode: 'all', label: 'Auto, all times' },
  { mode: 'fixed', label: 'Fixed' },
]

/** The modes of a steady layer (the pressure), the same at every time: auto or fixed. */
export const STEADY_RANGE_MODES: readonly { mode: RangeMode; label: string }[] = [
  { mode: 'all', label: 'Auto' },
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

/**
 * The union of the stored extents of the written times of `layer`, from the one read of all its
 * extents: no frame is loaded. A time without an extent (no finite value) joins nothing, nor do
 * rows at or beyond `written` (a store being written may hold more than the `written` of the
 * source) or NaN rows.
 */
export async function rangeOfAllTimes(
  source: ResultSource,
  layer: LayerId,
  written: number,
  signal?: AbortSignal,
): Promise<[number, number] | undefined> {
  const rows = await source.extents(layer, signal)
  const found: ([number, number] | null)[] = []
  for (let t = 0; t < Math.min(written, rows.length / 2); t++) {
    const [lo, hi] = [rows[2 * t], rows[2 * t + 1]]
    found.push(
      lo === undefined || hi === undefined || Number.isNaN(lo) || Number.isNaN(hi)
        ? null
        : [lo, hi],
    )
  }
  return unionOf(found)
}
