// The default colour range of an image: over all output times, from the per-level ranges the store
// records (no voxel read), of the finest level written at every time (the closest to the data);
// a log scale where the typical output time's positive values span more than three decades (a few
// early times of tiny values, a bolus arriving, do not decide it), its low end at most six decades
// below the high end.
import { imageOf, type VoxelMeta } from '../store/meta'

export interface RangeChoice {
  range: [number, number]
  log: boolean
}

/** The default ranges worked out, per store and image: the frames ask for them many times. */
const ranges = new WeakMap<VoxelMeta, Map<string, RangeChoice & { level: number }>>()

export function defaultRange(meta: VoxelMeta, name: string): RangeChoice & { level: number } {
  let known = ranges.get(meta)
  if (!known) {
    known = new Map()
    ranges.set(meta, known)
  }
  let range = known.get(name)
  if (!range) {
    range = rangeOf(meta, name)
    known.set(name, range)
  }
  return { ...range, range: [...range.range] }
}

function rangeOf(meta: VoxelMeta, name: string): RangeChoice & { level: number } {
  const image = imageOf(meta, name)
  if (!image) return { range: [0, 1], log: false, level: 0 }
  const full = image.levels.find((l) => l.ranges.every((r) => r !== null)) ?? image.levels.at(-1)
  if (!full) return { range: [0, 1], log: false, level: 0 }
  let lo = Infinity
  let hi = -Infinity
  let positive = Infinity
  // the decades each time spans: a log scale where the typical time spans more than three
  const spans: number[] = []
  for (const r of full.ranges) {
    if (!r) continue
    lo = Math.min(lo, r[0])
    hi = Math.max(hi, r[1])
    if (r[0] > 0) {
      positive = Math.min(positive, r[0])
      spans.push(r[1] / r[0])
    }
  }
  if (!(lo <= hi)) return { range: [0, 1], log: false, level: full.level }
  spans.sort((a, b) => a - b)
  const typical = spans[Math.floor((spans.length - 1) / 2)] ?? 0
  if (hi > 0 && positive < Infinity && typical > 1e3) {
    return { range: [Math.max(positive, hi * 1e-6), hi], log: true, level: full.level }
  }
  return { range: [lo, hi === lo ? lo + 1 : hi], log: false, level: full.level }
}

/**
 * The output time a fresh view of image `name` opens at: where it shows the most, the time of its
 * largest value (the earliest of equal ones), from the same per-level ranges as its default range
 * (no voxel read). A dose's agent is zero everywhere at the first time, where only the vessels
 * would show. A property, or an image without ranges, opens at the first time.
 */
export function defaultTime(meta: VoxelMeta, name: string): number {
  const image = imageOf(meta, name)
  if (!image || image.kind === 'property') return 0
  const full = image.levels.find((l) => l.ranges.every((r) => r !== null)) ?? image.levels.at(-1)
  let best = 0
  let most = -Infinity
  full?.ranges.forEach((r, t) => {
    if (r && r[1] > most) {
      most = r[1]
      best = t
    }
  })
  return best
}

/** A number in a few significant digits, without trailing zeros (`5e-7`, `0.8`). */
export function formatNumber(v: number): string {
  if (v === 0) return '0'
  const a = Math.abs(v)
  if (a >= 1e-3 && a < 1e5) return String(Number(v.toPrecision(3)))
  const [m, e] = v.toExponential(2).split('e')
  return `${String(Number(m))}e${String(Number(e))}`
}

export function formatRange(range: [number, number], log: boolean): string {
  return `${formatNumber(range[0])} to ${formatNumber(range[1])}${log ? ' (log)' : ''}`
}

/**
 * `n` levels evenly inside `choice`'s range, its ends left out (evenly in the logarithm on a log
 * range): the pressure lines' and the iso-surfaces' default levels. None for an empty range.
 */
export function levelsIn(choice: RangeChoice, n: number): number[] {
  const [lo, hi] = choice.range
  if (!(hi > lo) || n < 1) return []
  if (choice.log && lo > 0) {
    const [a, b] = [Math.log10(lo), Math.log10(hi)]
    return Array.from({ length: n }, (_, k) => 10 ** (a + ((k + 1) * (b - a)) / (n + 1)))
  }
  return Array.from({ length: n }, (_, k) => lo + ((k + 1) * (hi - lo)) / (n + 1))
}
