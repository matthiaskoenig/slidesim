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
