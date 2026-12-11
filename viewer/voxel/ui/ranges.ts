// The default colour range of an image: over all output times, from the per-level ranges the store
// records, of the finest level written at every time (the closest to the data), linear; log where a
// sample of its values (the coarsest level at the time a fresh view opens at) spans more than three
// decades in its bulk, its low end at most six decades below the high end. The default iso values
// are the sample's quantiles.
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

/**
 * A sample of an image's values (the coarsest level at the time a fresh view opens at): its finite
 * values sorted, once, where it is read (`valueSample`); the defaults read it by index.
 */
export interface ValueSample {
  readonly sorted: Float64Array
}

/** `values` as a sample: their finite ones, sorted. */
export function valueSample(values: Iterable<number>): ValueSample {
  const finite: number[] = []
  for (const v of values) if (Number.isFinite(v)) finite.push(v)
  return { sorted: Float64Array.from(finite).sort() }
}

/** The default ranges worked out, per store and image, and the sample each was of. */
const ranges = new WeakMap<
  VoxelMeta,
  Map<string, { sample: ValueSample | undefined; choice: RangeChoice & { level: number } }>
>()

/**
 * The default colour range of image `name`: from its stored ranges over all times (of the finest
 * level written at every time), linear; a log scale where `sample` spans more than three decades
 * in its bulk (its positive values' 5th to 95th percentile), its low end their 1st percentile,
 * at most six decades below the high end. The stored ranges alone do not decide it: their lows
 * are the single least voxel of each time, far below the bulk (a voxel of set 100 no vessel
 * reaches at 1e-44 mM, its bulk from 0.08 to 0.5 mM).
 */
export function defaultRange(
  meta: VoxelMeta,
  name: string,
  sample?: ValueSample,
): RangeChoice & { level: number } {
  let known = ranges.get(meta)
  if (!known) {
    known = new Map()
    ranges.set(meta, known)
  }
  let found = known.get(name)
  if (!found || found.sample !== sample) {
    found = { sample, choice: rangeOf(meta, name, sample) }
    known.set(name, found)
  }
  return { ...found.choice, range: [...found.choice.range] }
}

function rangeOf(
  meta: VoxelMeta,
  name: string,
  sample: ValueSample | undefined,
): RangeChoice & { level: number } {
  const image = imageOf(meta, name)
  if (!image) return { range: [0, 1], log: false, level: 0 }
  const full = image.levels.find((l) => l.ranges.every((r) => r !== null)) ?? image.levels.at(-1)
  if (!full) return { range: [0, 1], log: false, level: 0 }
  let lo = Infinity
  let hi = -Infinity
  for (const r of full.ranges) {
    if (!r) continue
    lo = Math.min(lo, r[0])
    hi = Math.max(hi, r[1])
  }
  if (!(lo <= hi)) return { range: [0, 1], log: false, level: full.level }
  // a low end of a single voxel's few molecules (1e-40 of 0.5) reads as the zero it is
  const low = lo > 0 && lo < hi * 1e-6 ? 0 : lo
  const linear = { range: [low, hi === low ? low + 1 : hi] as [number, number], log: false }
  if (!sample || !(hi > 0)) return { ...linear, level: full.level }
  const values = sample.sorted
  const positive = values.subarray(above(values, 0))
  if (positive.length < values.length / 2) return { ...linear, level: full.level }
  const p5 = quantile(positive, 0.05)
  const p95 = quantile(positive, 0.95)
  if (!(p5 > 0 && p95 / p5 > 1e3)) return { ...linear, level: full.level }
  return {
    range: [Math.max(quantile(positive, 0.01), hi * 1e-6), hi],
    log: true,
    level: full.level,
  }
}

/** The index of the first of the sorted `values` above `v` (their length where none is). */
function above(values: Float64Array, v: number): number {
  let lo = 0
  let hi = values.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if ((values[mid] ?? Infinity) > v) hi = mid
    else lo = mid + 1
  }
  return lo
}

/** The index of the first of the sorted `values` at or above `v`. */
function atOrAbove(values: Float64Array, v: number): number {
  let lo = 0
  let hi = values.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if ((values[mid] ?? Infinity) >= v) hi = mid
    else lo = mid + 1
  }
  return lo
}

/** The value at fraction `q` of the sorted `values`, between its neighbours. */
function quantile(values: ArrayLike<number>, q: number): number {
  const n = values.length
  if (n === 0) return NaN
  const at = (n - 1) * q
  const k = Math.floor(at)
  const a = values[k] ?? NaN
  const b = values[Math.min(k + 1, n - 1)] ?? NaN
  return a + (b - a) * (at - k)
}

/**
 * The low end of a log scale asked for on `range` (the **log** box) where its low is not above
 * 0: the 1st percentile of the positive values of `sample`, else a thousandth of the high (at
 * 0 every value of a log scale is its top: the panel solid).
 */
export function logLow(range: [number, number], sample: ValueSample | undefined): number {
  const [lo, hi] = range
  if (lo > 0) return lo
  return bulkLow(sample, hi) ?? hi * 1e-3
}

/**
 * The bulk's low end of `sample` under the high end `hi`: the 1st percentile of its positive
 * values; none without a sample, or where that is not below `hi`.
 */
export function bulkLow(sample: ValueSample | undefined, hi: number): number | undefined {
  const values = sample?.sorted
  const positive = values?.subarray(above(values, 0))
  const p1 = positive && positive.length > 0 ? quantile(positive, 0.01) : NaN
  return p1 > 0 && p1 < hi ? p1 : undefined
}

/**
 * The default values of `n` iso-surfaces: the quantiles of `sample` (its values at the time a
 * fresh view opens, the quartiles for three) inside `choice`'s range, where the surfaces cut
 * through the field; evenly inside the range without a sample (`levelsIn`), or where its
 * quantiles are not distinct. By index into the sorted sample: no sort, a frame calls it for
 * every view.
 */
export function defaultIsoLevels(
  choice: RangeChoice,
  sample: ValueSample | undefined,
  n: number,
): number[] {
  if (!sample) return levelsIn(choice, n)
  const [lo, hi] = choice.range
  const values = sample.sorted
  const from = above(values, choice.log ? Math.max(lo, 0) : lo)
  const to = atOrAbove(values, hi)
  const inside = values.subarray(from, Math.max(from, to))
  const levels = Array.from({ length: n }, (_, k) => quantile(inside, (k + 1) / (n + 1)))
  const distinct = levels.every(
    (v, k) => Number.isFinite(v) && (k === 0 || v > (levels[k - 1] ?? v)),
  )
  return distinct ? levels : levelsIn(choice, n)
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
