// The reference speed of the flow arrows and their length, the same in the 2D and the 3D view
// (ruling R20). The reference speed vmax is the 99th percentile of the cells' speeds, those finite
// and above 0, not the fastest. A vessel's few cells can be hundreds of times faster than the
// tissue's; scaled by the fastest, nearly every arrow would be short and dark. Speeds above the
// reference get the longest arrow and the top colour.
//
// The length of an arrow of speed |v| is `a ln(1 + |v| / v0)` (`arrowLength`): v0 the reference
// speed over `SPEED_SPAN` (below v0 the length grows about linearly, above it logarithmically), a
// such that an arrow of vmax, or faster, is `LONGEST` of the spacing of the arrows shown
// (`arrowScale`). The shaders of the 2D and the 3D arrows (gpu/shaders/arrow.wgsl,
// gpu3d/shaders/arrow.wgsl) compute it the same way, as `a ln(1 + SPEED_SPAN min(|v| / vmax, 1))`.
//
// The colour follows the length's log scale: a speed's place in the colormap is
// `ln(1 + s / v0) / ln(1 + vmax / v0)` (`speedPlace`), so that the bulk of the cells, far slower
// than vmax, is not all at the bottom of the colormap.
//
// The percentile is the nearest rank: of n speeds sorted ascending, the one at `ceil(0.99 n)`
// (1-based), found by a selection in O(n) on average (`select`), not a sort.

/** The percentile of the speeds the arrows are scaled by. */
export const REFERENCE_PERCENTILE = 99
/** The span of speeds the length resolves: v0 is the reference speed over this. */
export const SPEED_SPAN = 100
/** The length of an arrow of the reference speed or faster, in spacings of the arrows shown. */
export const LONGEST = 0.8

/** The scale of the arrows shown: their length `a ln(1 + |v| / v0)`, um and um/s. */
export interface ArrowScale {
  /** um */
  a: number
  /** um/s: the reference speed over `SPEED_SPAN` */
  v0: number
  /** um/s: the reference speed of the mesh, a faster one drawn as it */
  vmax: number
  /** um: the spacing of the arrows shown */
  spacing: number
}

/**
 * The scale of the arrows shown `spacing` (um) apart with the reference speed `vmax` (um/s): an
 * arrow of vmax is `LONGEST` of the spacing. None without a speed or a spacing.
 */
export function arrowScale(vmax: number, spacing: number): ArrowScale | undefined {
  if (!(vmax > 0) || !Number.isFinite(vmax) || !(spacing > 0)) return undefined
  return { a: (LONGEST * spacing) / Math.log1p(SPEED_SPAN), v0: vmax / SPEED_SPAN, vmax, spacing }
}

/** The share of vmax `speed` is, clamped to [0, 1]; 0 for NaN. */
function shareOf(speed: number, vmax: number): number {
  const share = Math.min(Math.max(speed / vmax, 0), 1)
  return Number.isNaN(share) ? 0 : share
}

/**
 * The length (um) of an arrow of `speed` (um/s) whose foot reaches `reach` um (the mesh's border:
 * gpu/flow2d.ts, gpu3d/arrows.ts): `a ln(1 + speed / v0)`, as `a ln(1 + SPEED_SPAN speed / vmax)`
 * (the same, and finite for the tiniest vmax, whose v0 may round to 0), the speed clamped to
 * [0, vmax], at most twice the reach.
 */
export function arrowLength(scale: ArrowScale, speed: number, reach = Infinity): number {
  return Math.min(scale.a * Math.log1p(SPEED_SPAN * shareOf(speed, scale.vmax)), 2 * reach)
}

/**
 * The place of `speed` (um/s) in the colormap, 0 to 1, on the log scale of the arrows' length:
 * `ln(1 + SPEED_SPAN s / vmax) / ln(1 + SPEED_SPAN)`, the speed clamped to [0, vmax].
 */
export function speedPlace(speed: number, vmax: number): number {
  return Math.log1p(SPEED_SPAN * shareOf(speed, vmax)) / Math.log1p(SPEED_SPAN)
}

/**
 * The speed of cell k of `velocity` (`[N, dim]`, um/s) from its components: its norm, through
 * `Math.hypot` where its square leaves the doubles (below 1e-154 or above 1e154); NaN where a
 * component is not finite.
 */
function speedAt(velocity: Float64Array, k: number, dim: number): number {
  let sum = 0
  let any = false
  for (let c = 0; c < dim; c++) {
    const v = velocity[k + c] ?? NaN
    if (!Number.isFinite(v)) return NaN
    sum += v * v
    if (v !== 0) any = true
  }
  if (sum === Infinity || (sum === 0 && any)) return Math.hypot(...velocity.subarray(k, k + dim))
  return Math.sqrt(sum)
}

/**
 * The value of rank `k` (0-based, ascending) of `a`, which it reorders: Hoare's selection with
 * the median of three as pivot, O(n) on average.
 */
export function select(a: Float64Array, k: number): number {
  let lo = 0
  let hi = a.length - 1
  while (hi > lo) {
    const mid = (lo + hi) >>> 1
    const x = a[lo] ?? 0
    const y = a[mid] ?? 0
    const z = a[hi] ?? 0
    const pivot = x < y ? (y < z ? y : x < z ? z : x) : x < z ? x : y < z ? z : y
    let i = lo
    let j = hi
    while (i <= j) {
      while ((a[i] ?? 0) < pivot) i++
      while ((a[j] ?? 0) > pivot) j--
      if (i <= j) {
        const t = a[i] ?? 0
        a[i] = a[j] ?? 0
        a[j] = t
        i++
        j--
      }
    }
    if (k <= j) hi = j
    else if (k >= i) lo = i
    else return a[k] ?? 0
  }
  return a[k] ?? 0
}

/**
 * The reference speed of `velocity` (`[N, dim]`, um/s): the `REFERENCE_PERCENTILE`th percentile
 * (nearest rank) of its cells' speeds, those finite and above 0; 0 for none.
 */
export function referenceSpeed(velocity: Float64Array, dim: number): number {
  const speeds = new Float64Array(Math.floor(velocity.length / dim))
  let n = 0
  for (let k = 0; k + dim <= velocity.length; k += dim) {
    const s = speedAt(velocity, k, dim)
    if (s > 0 && s < Infinity) speeds[n++] = s
  }
  if (n === 0) return 0
  const rank = Math.ceil((REFERENCE_PERCENTILE * n) / 100) - 1
  return select(speeds.subarray(0, n), Math.min(Math.max(rank, 0), n - 1))
}
