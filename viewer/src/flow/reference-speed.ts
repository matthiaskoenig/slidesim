// The reference speed of the flow arrows, the same in the 2D and the 3D view (ruling R20): the
// 99th percentile of the cells' speeds, those finite and above 0, not the fastest. A vessel's
// few cells can be hundreds of times faster than the tissue's; scaled by the fastest, nearly
// every arrow would be short and dark. Speeds above the reference get the longest arrow and the
// top colour (gpu3d/arrows.ts `arrowLength`, gpu/flow2d.ts `arrowLength`, the shaders).
//
// The colour follows the length's log scale: a speed's place in the colormap is
// `ln(1 + s / v0) / ln(1 + vmax / v0)`, v0 = vmax / span (`speedPlace`), so that the bulk of the
// cells, far slower than vmax, is not all at the bottom of the colormap.
//
// The percentile is the nearest rank: of n speeds sorted ascending, the one at `ceil(0.99 n)`
// (1-based), found by a selection in O(n) on average (`select`), not a sort.

/** The percentile of the speeds the arrows are scaled by. */
export const REFERENCE_PERCENTILE = 99

/**
 * The place of `speed` (um/s) in the colormap, 0 to 1, on the log scale of the arrows' length:
 * `ln(1 + span s / vmax) / ln(1 + span)` (v0 = vmax / span), the speed clamped to [0, vmax].
 */
export function speedPlace(speed: number, vmax: number, span: number): number {
  const share = Math.min(Math.max(speed / vmax, 0), 1)
  return Number.isNaN(share) ? 0 : Math.log1p(span * share) / Math.log1p(span)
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
