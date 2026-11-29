// The ticks of an axis of the time-course plot: about `count` round values (1, 2 or 5 times a
// power of ten apart) within the domain, which is the data's extent padded a little.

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
