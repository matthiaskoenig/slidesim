// The default colour range of an image: over all output times, from the per-level ranges the store
// records (no voxel read), of the finest level written at every time (the closest to the data);
// a log scale where the typical output time's positive values span more than three decades (a few
// early times of tiny values, a bolus arriving, do not decide it), its low end at most six decades
// below the high end.
import { displayUnits, molePrefix } from '../../src/ui/format'
import { amountSuffix } from '../../src/ui/totals'
import { imageOf, type VoxelGrid, type VoxelMeta } from '../store/meta'

export interface RangeChoice {
  range: [number, number]
  log: boolean
}

/**
 * The optical depth of the volume at the top of its range across the grid's mean edge (the cube
 * root of its volume): a ray through that much of the grid lets e^-3, 5 %, of what lies behind
 * through. Tied to the grid's extent, not to its voxels: a grid as fine as 200 um looks as the
 * same box at 1000 um, with the vessels' tubes showing through (an opacity per voxel of path
 * hid them behind a 5 times longer count of voxels); at 1000 um of the docs' run (100 x 100 x
 * 20 mm) its voxel is 5 % opaque, as the viewer had it.
 */
export const VOLUME_DEPTH = 3

/** The volume's default extinction at the top of the range, per um of path (`VOLUME_DEPTH`). */
export function defaultExtinction(grid: VoxelGrid): number {
  const meanEdgeUm = Math.cbrt(grid.dims.reduce((p, d) => p * Math.max(d, 1) * grid.voxelUm, 1))
  return VOLUME_DEPTH / meanEdgeUm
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

/**
 * The range of a time course of the totals in words: an amount of substance (`mM um^3`, which is
 * amol, and its rate per s) in mol with the SI prefix of the larger end, as the 2D viewer's totals
 * (`0 to 20.3 µmol`, not `0 to 2.03e13 mM µm³`); other units as they are, a share (`1`) without.
 */
export function formatTotalRange(lo: number, hi: number, units: string): string {
  const suffix = amountSuffix(units)
  if (suffix !== undefined) {
    const { prefix, scale } = molePrefix(Math.max(Math.abs(lo), Math.abs(hi)))
    return `${formatNumber(lo / scale)} to ${formatNumber(hi / scale)} ${prefix}mol${suffix}`
  }
  const shown = units === '1' ? '' : displayUnits(units)
  return `${formatNumber(lo)} to ${formatNumber(hi)}${shown ? ` ${shown}` : ''}`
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
