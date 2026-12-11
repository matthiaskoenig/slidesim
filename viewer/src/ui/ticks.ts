// The ticks of an axis of the time-course plot: about `count` round values (1, 2 or 5 times a
// power of ten apart) within the domain, which is the data's extent padded a little.
import { formatTicks } from './format'

/** The domain of `values`: their extent padded by 5 %, or by 1 % of the value (1 if 0) if flat. */
export function domainOf(values: readonly number[]): [number, number] {
  const finite = values.filter(Number.isFinite)
  if (finite.length === 0) return [0, 1]
  const lo = Math.min(...finite)
  const hi = Math.max(...finite)
  if (hi > lo) {
    const pad = (hi - lo) * 0.05
    return [lo - pad, hi + pad]
  }
  const pad = lo !== 0 ? Math.abs(lo) * 0.01 : 1
  return [lo - pad, hi + pad]
}

/** The step of about `count` ticks over [lo, hi]: 1, 2 or 5 times a power of ten. */
export function tickStep(lo: number, hi: number, count = 4): number {
  if (!(hi > lo) || !Number.isFinite(lo) || !Number.isFinite(hi)) return 0
  const raw = (hi - lo) / Math.max(count, 1)
  const power = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power
}

/**
 * The decades (powers of ten) within [lo, hi]: the ticks of a log colour scale; none of a range
 * not above 0.
 */
export function logTicks(lo: number, hi: number): number[] {
  if (!(lo > 0 && hi >= lo) || !Number.isFinite(hi)) return []
  // a hair of slack: log10 of 0.001 is -2.9999999999999996
  const first = Math.ceil(Math.log10(lo) - 1e-9)
  const last = Math.floor(Math.log10(hi) + 1e-9)
  const ticks: number[] = []
  // `1e-3` read as a number, not 10 ** -3 times anything: exact decimals
  for (let k = first; k <= last; k++) ticks.push(Number(`1e${String(k)}`))
  return ticks
}

/** The label of a tick on a bar: its value and the left and right ends of its text, px. */
export interface LabelSpan {
  v: number
  from: number
  to: number
}

/**
 * The decades of a log colour bar whose labels are shown, of `decades` (in order, the decades of
 * `logTicks`): those whose labels lie within [`from`, `to`] (between the labels of the bar's
 * ends), every one where no two labels are nearer than `gap` px, else every second, third, ...
 * (those whose exponent it divides; the decades within are a run of exponents, so at least one
 * is shown); none where none lies within.
 */
export function shownDecades<T extends LabelSpan>(
  decades: readonly T[],
  from: number,
  to: number,
  gap: number,
): T[] {
  const inside = decades.filter((d) => d.from >= from && d.to <= to)
  for (let every = 1; every <= inside.length; every++) {
    const picked = inside.filter((d) => Math.round(Math.log10(d.v)) % every === 0)
    if (picked.every((d, k) => k === 0 || d.from - (picked[k - 1]?.to ?? 0) >= gap)) return picked
  }
  return []
}

/** Round values within [lo, hi], `tickStep` apart. */
export function niceTicks(lo: number, hi: number, count = 4): number[] {
  const step = tickStep(lo, hi, count)
  if (step === 0) return [lo]
  const ticks: number[] = []
  for (let k = Math.ceil(lo / step); k * step <= hi + step * 1e-9; k++) {
    // k * step, not a running sum: no 0.30000000000000004
    ticks.push(Number((k * step).toPrecision(12)))
  }
  return ticks
}

/**
 * The places of labels wanted at `ys` (the ends of the lines), at least `gap` apart in their
 * order and within [lo, hi]: labels too close move apart about their middle. Undefined when they
 * do not fit.
 */
export function spreadLabels(
  ys: readonly number[],
  gap: number,
  lo: number,
  hi: number,
): number[] | undefined {
  if ((ys.length - 1) * gap > hi - lo) return undefined
  const order = ys.map((_, i) => i).sort((a, b) => (ys[a] ?? 0) - (ys[b] ?? 0))
  /** Runs of labels a gap apart: the first's place. */
  const groups: { members: number[]; top: number }[] = []
  const place = (members: number[]) => {
    const mean = members.reduce((sum, i) => sum + (ys[i] ?? 0), 0) / members.length
    const top = mean - ((members.length - 1) * gap) / 2
    return Math.min(Math.max(top, lo), hi - (members.length - 1) * gap)
  }
  for (const i of order) {
    groups.push({ members: [i], top: place([i]) })
    for (;;) {
      const [a, b] = groups.slice(-2)
      if (!a || !b || a.top + a.members.length * gap <= b.top) break
      groups.splice(-2, 2, { members: [...a.members, ...b.members], top: 0 })
      const merged = groups.at(-1)
      if (merged) merged.top = place(merged.members)
    }
  }
  const out = new Array<number>(ys.length)
  for (const { members, top } of groups) members.forEach((i, j) => (out[i] = top + j * gap))
  return out
}

/** A tick of the value axis of a lane: its value, its label (empty: none) and its place, px. */
export interface LaneTick {
  value: number
  label: string
  /** From the lane's top down. */
  y: number
}

/**
 * The value axis of a lane `height` px high over `values`: its domain and about `count` ticks.
 * Values all the same have one tick, theirs, in the middle (no ticks about them which only tell
 * the padding). Under a lane's name (`named`), a tick within `clear` px of the lane's top has no
 * label, which would read as one line with the name.
 */
export function laneAxis(
  values: readonly number[],
  height: number,
  named: boolean,
  count = 4,
  clear = 11,
): { y0: number; y1: number; ticks: LaneTick[] } {
  const [y0, y1] = domainOf(values)
  const finite = values.filter(Number.isFinite)
  const flat = finite.length > 0 && finite.every((v) => v === finite[0])
  const ticks = flat ? [finite[0] ?? 0] : finite.length > 0 ? niceTicks(y0, y1, count) : []
  const labels = flat ? formatTicks(ticks, 0) : formatTicks(ticks, tickStep(y0, y1, count))
  return {
    y0,
    y1,
    ticks: ticks.map((value, i) => {
      const y = (1 - (value - y0) / (y1 - y0)) * height
      return { value, label: named && y < clear ? '' : (labels[i] ?? ''), y }
    }),
  }
}
