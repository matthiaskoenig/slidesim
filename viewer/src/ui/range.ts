// The range of values the colormap spans: auto per time (the extent of the frame shown), auto over
// all written times (the union of the stored extents of the layer), or fixed (entered by the user);
// and its scale, linear or log. A log scale needs a low end above 0: a range from 0 or below starts
// at the smallest positive value of the values (`logRange`), and the values at or below it take
// the first colour.
import type { LayerId, MeshSource } from '../source/types'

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

/**
 * The decades a log scale spans at most: its low end is at least the high end times 10^-30, so
 * that the ratio of its ends and the places of its values stay finite in the GPU's f32.
 */
export const LOG_DECADES = 30

/** Whether a log scale can draw `range`: its low end above 0, its high end above that. */
export function logApplies(range: readonly [number, number]): boolean {
  return range[0] > 0 && range[1] > range[0]
}

/**
 * What the shaders take of the scale of `range` (log-place.wgsl): hi / lo in a log scale (`log`,
 * where `logApplies`), 0 in a linear one.
 */
export function logRatio(range: readonly [number, number], log: boolean): number {
  return log && logApplies(range) ? range[1] / range[0] : 0
}

/** The scale `range` is drawn in when `log` is asked for: log where `logApplies`, else linear. */
export function scaleOf(range: readonly [number, number], log: boolean): 'log' | 'linear' {
  return logRatio(range, log) > 0 ? 'log' : 'linear'
}

/**
 * The range of a log scale asked for on `range`: as it is where its low end is above 0, else from
 * the smallest positive value of the values (`smallestPositive`; a voxel store's is
 * `logLow(range, sample)`, the bulk's low), three decades below the high end where there is none
 * (or it is not below the high end), and at most `LOG_DECADES` below the high end. A range whose
 * high end is not above 0 has no log scale: it stays as it is (and is drawn linear).
 */
export function logRange(
  range: readonly [number, number],
  smallestPositive: number | undefined,
): [number, number] {
  const [lo, hi] = range
  if (!(hi > 0) || lo > 0) return [lo, hi]
  const low =
    smallestPositive !== undefined && smallestPositive > 0 && smallestPositive < hi
      ? smallestPositive
      : hi * 1e-3
  return [Math.max(low, hi * 10 ** -LOG_DECADES), hi]
}

/**
 * The place of a value in the colour range `range`, 0 at its low end and 1 at its high end,
 * clamped: linear, a range of no width putting its value in the middle (as the shaders do); in
 * log (`log`, where `logApplies`) `ln(v / lo) / ln(hi / lo)`, a value at or below the low end 0.
 */
export function normaliser(range: readonly [number, number], log: boolean): (v: number) => number {
  const [lo, hi] = range
  const clamp = (t: number) => Math.min(Math.max(t, 0), 1)
  if (log && logApplies(range)) {
    const span = Math.log(hi / lo)
    return (v) => (v > lo ? clamp(Math.log(v / lo) / span) : 0)
  }
  const width = hi - lo
  if (width === 0) return (v) => (v > lo ? 1 : v < lo ? 0 : 0.5)
  return (v) => clamp((v - lo) / width)
}

/** What a legend says of a range over all `written` times: `Range of all 3 times`. */
export function allTimesNote(written: number): string {
  return written === 1 ? 'Range of the one time' : `Range of all ${String(written)} times`
}

/**
 * What a legend says of the scale of a range, after how the range is made: nothing in linear;
 * `log`; `log from <lifted>` where the log scale raised the low end of the range (`linear`) to
 * `drawn`'s (`lifted`: whence, `the least value above 0`); and where log is asked for (`log`) of
 * a range with no value above 0, that it is drawn linear.
 */
export function scaleNote(
  linear: readonly [number, number],
  drawn: readonly [number, number],
  log: boolean,
  lifted: string,
): string {
  if (!log) return ''
  if (!logApplies(drawn)) return 'linear: no value above 0 for log'
  return drawn[0] !== linear[0] ? `log from ${lifted}` : 'log'
}

/** The smallest of `values` above 0 (none: undefined); NaN and infinite values are not taken. */
export function leastPositive(values: Iterable<number>): number | undefined {
  let least = Infinity
  for (const v of values) if (v > 0 && v < least) least = v
  return Number.isFinite(least) ? least : undefined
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
  source: MeshSource,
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
