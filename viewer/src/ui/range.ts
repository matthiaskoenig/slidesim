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

/**
 * The decades a log scale of a range from 0 or below spans where no value of the time shown sets
 * its low end ("Auto, all times", a fixed range): the same whatever times were shown before.
 */
export const LOG_RANGE_DECADES = 6

/**
 * The least ratio of the ends of a log scale drawn in log: a range nearer flat is drawn linear,
 * where log and linear differ by less than (hi / lo - 1) / 8 and a log of f32 so near 1 is noise
 * (log-place.wgsl, which has the same bound).
 */
const LOG_FLAT = 1.001

/** Whether a log scale can draw `range`: its low end above 0, its high end above that. */
export function logApplies(range: readonly [number, number]): boolean {
  return range[0] > 0 && range[1] > range[0]
}

/**
 * What the shaders take of the scale of `range` (log-place.wgsl): hi / lo in a log scale (`log`,
 * where `logApplies` and the ends are not within `LOG_FLAT` of each other), 0 in a linear one.
 * The one rule of which ranges are drawn in log: the legend, the status and the shaders follow it.
 */
export function logRatio(range: readonly [number, number], log: boolean): number {
  const ratio = range[1] / range[0]
  return log && logApplies(range) && ratio > LOG_FLAT ? ratio : 0
}

/** The scale `range` is drawn in when `log` is asked for: log where `logRatio` is, else linear. */
export function scaleOf(range: readonly [number, number], log: boolean): 'log' | 'linear' {
  return logRatio(range, log) > 0 ? 'log' : 'linear'
}

/**
 * What set the low end of a log scale: the range's own low end (`range`), a least value above 0
 * the caller gave (`least`), a number of decades below the high end (`decades`), or the
 * `LOG_DECADES` cap (`floor`).
 */
export type LogLow = 'range' | 'least' | 'decades' | 'floor'

/** The range of a log scale and what set its low end. */
export interface LogScale {
  range: [number, number]
  low: LogLow
}

/**
 * The log scale asked for on `range`: its own low end where that is above 0; from 0 or below,
 * `least` where it is above 0 and below the high end (the least value above 0 of the time shown,
 * the bulk's low end of a voxel store), else `decades` (`LOG_RANGE_DECADES`) below the high end;
 * in every case at most `LOG_DECADES` below the high end. A range whose high end is not above 0
 * has no log scale: it stays as it is (and is drawn linear).
 */
export function logRange(
  range: readonly [number, number],
  least: number | undefined,
  decades = LOG_RANGE_DECADES,
): LogScale {
  const [lo, hi] = range
  if (!(hi > 0)) return { range: [lo, hi], low: 'range' }
  const floor = hi / 10 ** LOG_DECADES
  const [low, by]: [number, LogLow] =
    lo > 0
      ? [lo, 'range']
      : least !== undefined && least > 0 && least < hi
        ? [least, 'least']
        : [hi / 10 ** decades, 'decades']
  return low < floor ? { range: [floor, hi], low: 'floor' } : { range: [low, hi], low: by }
}

/**
 * The place of a value in the colour range `range`, 0 at its low end and 1 at its high end,
 * clamped: linear, a range of no width putting its value in the middle (as the shaders do); in
 * log (`log`, where `logApplies` and the ends are not within `LOG_FLAT` of each other)
 * `ln(v / lo) / ln(hi / lo)`, a value at or below the low end 0.
 */
export function normaliser(range: readonly [number, number], log: boolean): (v: number) => number {
  const [lo, hi] = range
  const clamp = (t: number) => Math.min(Math.max(t, 0), 1)
  const ratio = logRatio(range, log)
  if (ratio > 0) {
    const span = Math.log(ratio)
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
 * What a legend says of the log scale `scale` (`logRange`) where log is asked for (`log`; else
 * nothing): `log` where the range is its own, `log from <least>` where `least` set its low end
 * (`the least value above 0`), `log over 6 decades` where the decades did (as many as the range
 * spans), and where no value is above 0 or the range is nearer flat than `LOG_FLAT`, that it is
 * drawn linear.
 */
export function scaleNote(scale: LogScale, log: boolean, least: string): string {
  if (!log) return ''
  if (!logApplies(scale.range)) return 'linear: no value above 0 for log'
  if (logRatio(scale.range, true) === 0) return 'linear: the range is too narrow for log'
  switch (scale.low) {
    case 'range':
      return 'log'
    case 'least':
      return `log from ${least}`
    case 'decades':
      return `log over ${String(Math.round(Math.log10(scale.range[1] / scale.range[0])))} decades`
    case 'floor':
      return `log over ${String(LOG_DECADES)} decades`
  }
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
