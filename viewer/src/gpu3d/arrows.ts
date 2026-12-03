// The flow arrows of the 3D view: where they stand, which way they point, how long they are and
// their colour, from the steady perfusion's velocity per cell (`Flow.velocity`, um/s), by the 2D
// view's convention (gpu/flow2d.ts of the 2D view, rulings R12 and R14), so that the 2D slice and
// the 3D cut of one result show the same arrows.
//
// Where: on a grid of `ARROW_SPACING` um anchored at the origin (doubled while the box holds more
// than `ARROW_MAX_FEET` of its points). On the cut face (`cut`: the cutaway mode with the clip on)
// the grid lies in the plane, on its two axes; in the volume (`volume`: the volume and the iso
// mode) it is the 3D grid. The cutaway without its clip has none (`arrowLayout`): its arrows would
// lie under the opaque surface. Each grid point (the arrow's foot, its middle) takes the velocity
// of the tetrahedron it lies in (tet-walk.ts); off the mesh it has none. The grid is thinned by
// powers of two as the view zooms out (`arrowLevel`): level k keeps the points whose indices are
// all multiples of 2^k, at least `ARROW_MIN_PX` CSS px apart on the screen. The feet are sorted
// coarsest level first, so that the arrows of a level are a prefix (`counts`), and an arrow stays
// where it is as the level changes; a zoom draws another prefix, it finds nothing again.
//
// Which way and how long: on the cut face an arrow is the projection of the velocity on the
// plane, its direction and its length those of the velocity in the plane (a flow straight across
// the plane draws a short arrow, or none), its colour that of the cell's whole speed (ruling
// R15); in the volume the whole velocity gives all three. A velocity of 0 in the picture, or not
// finite, has no arrow.
//
// The length: `a ln(1 + |v| / v0)` of that speed: v0 the fastest speed of the mesh over `SPEED_SPAN` (a
// hundredth), a such that the fastest arrow is `LONGEST` (0.8) of the spacing of the arrows shown.
// An arrow is centred on its foot and kept inside the mesh: no longer than twice the distance from
// its foot to the mesh's border along it, forwards or backwards, whichever is nearer (its
// `reach`: the outline, a hole, a lumen); a foot on the border has none, also one whose arrow
// would run along the border.
//
// Colour: the speed over the fastest, linear (0 still, 1 the fastest), in `SPEED_COLORMAP`:
// magma's share from 0.4 (red) to 1 (light yellow).
//
// A foot is `ARROW_FLOATS` numbers: its point (um, x y z), its unit direction, the speed of its
// length and the speed of its colour (um/s), and its reach (um; Infinity beyond half the longest
// arrow it can have).
import { colormaps, COLORMAP_SIZE, sampleColormap } from '../gpu/colormap'
import type { Axis, Box3, SlicePlane } from '../slice/plane'
import { planeAxes } from '../slice/slice'
import type { Mode3d } from './renderer3d'
import type { TetWalker } from './tet-walk'

/** The spacing of the arrows' grid, um (at the finest level). */
export const ARROW_SPACING = 10
/** The most points of the arrows' grid over the box. */
export const ARROW_MAX_FEET = 2 ** 18
/** The least distance between two arrows on the screen, CSS px. */
export const ARROW_MIN_PX = 24
/** The coarsest level of the grid (its spacing `2^ARROW_LEVELS` times the finest). */
export const ARROW_LEVELS = 24
/** The span of speeds the length resolves: v0 is the fastest speed over this. */
export const SPEED_SPAN = 100
/** The fastest arrow's length, in spacings of the arrows shown. */
export const LONGEST = 0.8
/** The share of magma the speeds from 0 to the fastest take. */
export const SPEED_SPAN_OF_MAP = [0.4, 1] as const
/** The numbers of a foot: its point (3), direction (3), the speeds of its length and colour, reach. */
export const ARROW_FLOATS = 9

/** Where the arrows stand: on the cut face, or on the grid in the volume. */
export type ArrowLayout = 'cut' | 'volume'

/** The scale of the arrows shown: length `a ln(1 + |v| / v0)`, um and um/s. */
export interface ArrowScale {
  /** um */
  a: number
  /** um/s: the fastest speed over `SPEED_SPAN` */
  v0: number
  /** um/s: the fastest speed of the mesh */
  vmax: number
  /** um: the spacing of the arrows shown */
  spacing: number
}

/** The feet of a grid: `ARROW_FLOATS` numbers each, the coarsest level first. */
export interface ArrowFeet {
  /** The spacing of the grid at level 0, um. */
  spacing: number
  data: Float64Array
  /** `[ARROW_LEVELS + 1]` the feet of level k or coarser: the first `counts[k]`. */
  counts: Uint32Array
}

/** The arrows of `mode`: on the cut face where it is drawn; none in the cutaway without clip. */
export function arrowLayout(mode: Mode3d, clip: boolean): ArrowLayout | undefined {
  if (mode === 'cutaway') return clip ? 'cut' : undefined
  return 'volume'
}

/**
 * The fastest finite speed of `velocity` (`[N, dim]`, um/s): the largest square, one root; 0 for
 * none. Speeds whose squares leave the doubles (below 1e-154 or above 1e154) are found again
 * by their norms.
 */
export function maxSpeed(velocity: Float64Array, dim: number): number {
  let most = 0
  let unsquared = false
  for (let k = 0; k + dim <= velocity.length; k += dim) {
    let sum = 0
    let any = false
    for (let c = 0; c < dim; c++) {
      const v = velocity[k + c] ?? 0
      sum += v * v
      if (v !== 0) any = true
    }
    if (sum < Infinity && sum > most) most = sum
    // a square below or beyond the doubles, of finite components
    if (
      (sum === 0 && any) ||
      (sum === Infinity && velocity.subarray(k, k + dim).every(Number.isFinite))
    ) {
      unsquared = true
    }
  }
  if (!unsquared) return Math.sqrt(most)
  let fastest = Math.sqrt(most)
  for (let k = 0; k + dim <= velocity.length; k += dim) {
    const s = Math.hypot(...velocity.subarray(k, k + dim))
    if (s > fastest && s < Infinity) fastest = s
  }
  return fastest
}

/** The indices of the grid points of `spacing`, anchored at the origin, within [lo, hi]. */
function gridRange(lo: number, hi: number, spacing: number): [number, number] {
  return [Math.ceil(lo / spacing), Math.floor(hi / spacing)]
}

/** The points of the grid of `spacing` over `box` on `axes`. */
function gridCount(box: Box3, axes: readonly Axis[], spacing: number): number {
  let count = 1
  for (const a of axes) {
    const [i0, i1] = gridRange(box.min[a], box.max[a], spacing)
    count *= Math.max(i1 - i0 + 1, 0)
  }
  return count
}

/** The spacing of the grid over `box` on `axes`: `ARROW_SPACING`, doubled while too many. */
export function gridSpacing(box: Box3, axes: readonly Axis[]): number {
  let spacing = ARROW_SPACING
  while (gridCount(box, axes, spacing) > ARROW_MAX_FEET) spacing *= 2
  return spacing
}

/** The coarsest level whose grid holds index `i`: its trailing zero bits, at most the last. */
function levelOf(i: number): number {
  if (i === 0) return ARROW_LEVELS
  let k = 0
  let n = Math.abs(i)
  while (n % 2 === 0 && k < ARROW_LEVELS) {
    n /= 2
    k++
  }
  return k
}

/**
 * The level of a grid of `spacing` (um) shown at `scale` CSS px per um: the finest whose arrows
 * are at least `ARROW_MIN_PX` apart, at most `ARROW_LEVELS`.
 */
export function arrowLevel(spacing: number, scale: number): number {
  let k = 0
  while (k < ARROW_LEVELS && spacing * 2 ** k * scale < ARROW_MIN_PX) k++
  return k
}

/** The scale of the arrows shown at `spacing` um with the fastest speed `vmax`; none: no flow. */
export function arrowScale(vmax: number, spacing: number): ArrowScale | undefined {
  if (!(vmax > 0) || !Number.isFinite(vmax) || !(spacing > 0)) return undefined
  return {
    a: (LONGEST * spacing) / Math.log1p(SPEED_SPAN),
    v0: vmax / SPEED_SPAN,
    vmax,
    spacing,
  }
}

/**
 * The length of an arrow of `speed` (um/s) and `reach` (um): `a ln(1 + speed / v0)`, as
 * `ln(1 + SPEED_SPAN speed / vmax)` (the same, and finite for the tiniest vmax, whose v0 may round
 * to 0), at most twice its reach.
 */
export function arrowLength(scale: ArrowScale, speed: number, reach = Infinity): number {
  return Math.min(scale.a * Math.log1p(SPEED_SPAN * (speed / scale.vmax)), 2 * reach)
}

/** The place of `speed` in the colormap, 0 to 1: its share of the fastest. */
export function speedPlace(scale: ArrowScale, speed: number): number {
  return Math.min(Math.max(speed / scale.vmax, 0), 1)
}

/** A foot within this share of the spacing of the border lies on it. */
const BORDER = 1e-9

/** Collects feet with their levels, then orders them coarsest first. */
class FeetWriter {
  private readonly found: number[] = []
  private readonly perLevel = new Uint32Array(ARROW_LEVELS + 1)
  private last: number | undefined

  constructor(
    private readonly walker: TetWalker,
    private readonly velocity: Float64Array,
    private readonly spacing: number,
  ) {}

  /** A new row of the grid: its first foot is found by the locator. */
  row(): void {
    this.last = undefined
  }

  /**
   * The foot at `p` of grid `level`: the velocity of its tetrahedron on `axes` (the cut's plane:
   * its two) gives its direction and length, the cell's whole speed its colour.
   */
  add(p: readonly [number, number, number], level: number, axes: readonly Axis[]): void {
    const tet = this.walker.locate(p, this.last)
    if (tet === undefined) return
    this.last = tet
    const v = [0, 1, 2].map((a) => this.velocity[3 * tet + a] ?? NaN)
    const d = [0, 0, 0]
    for (const a of axes) d[a] = v[a] ?? NaN
    const norm = Math.hypot(d[0] ?? 0, d[1] ?? 0, d[2] ?? 0)
    const speed = Math.hypot(v[0] ?? 0, v[1] ?? 0, v[2] ?? 0)
    if (!(norm > 0) || !Number.isFinite(norm) || !Number.isFinite(speed)) return
    // as unit vectors go: `d / norm`, exact for an axis-aligned velocity
    const dir = [(d[0] ?? 0) / norm, (d[1] ?? 0) / norm, (d[2] ?? 0) / norm] as const
    const back = [-dir[0], -dir[1], -dir[2]] as const
    const step = BORDER * this.spacing
    // a foot on the border has none: its arrow leaves the mesh at once (its reach, below), or
    // runs along the border: a step across it, a little before or after the foot, leaves at once
    if (this.along(p, dir, axes.length === 2 ? axes : undefined, step)) return
    // half the longest arrow of the foot's coarsest level: no need to look further
    const cap = 0.5 * LONGEST * this.spacing * 2 ** level
    const reach = Math.min(
      this.walker.toBorder(tet, p, dir, cap),
      this.walker.toBorder(tet, p, back, cap),
    )
    if (!(reach > step)) return
    this.found.push(p[0], p[1], p[2], ...dir, norm, speed, reach, level)
    this.perLevel[level] = (this.perLevel[level] ?? 0) + 1
  }

  /**
   * Whether the arrow from `p` along the unit `dir` runs along the border: from a point `offset`
   * before or after `p` (a thousand `step`s), a step of twice that across it (in the plane of
   * `plane`'s two axes, or any way across in 3D) leaves the mesh.
   */
  private along(
    p: readonly [number, number, number],
    dir: readonly [number, number, number],
    plane: readonly Axis[] | undefined,
    step: number,
  ): boolean {
    const across = acrossOf(dir, plane)
    const offset = 1e3 * step
    for (const sign of [1, -1]) {
      const q: [number, number, number] = [
        p[0] + sign * offset * dir[0],
        p[1] + sign * offset * dir[1],
        p[2] + sign * offset * dir[2],
      ]
      const tet = this.walker.locate(q, this.last)
      // off the mesh a little along the arrow: its reach is about 0, which drops it
      if (tet === undefined) continue
      for (const d of across) {
        if (this.walker.toBorder(tet, q, d, 2 * offset) <= 2 * offset) return true
      }
    }
    return false
  }

  done(): ArrowFeet {
    const counts = new Uint32Array(ARROW_LEVELS + 1)
    let sum = 0
    for (let k = ARROW_LEVELS; k >= 0; k--) {
      sum += this.perLevel[k] ?? 0
      counts[k] = sum
    }
    // the feet of level k go after those of the coarser levels
    const next = Uint32Array.from({ length: ARROW_LEVELS + 1 }, (_, k) => counts[k + 1] ?? 0)
    const data = new Float64Array(ARROW_FLOATS * sum)
    const step = ARROW_FLOATS + 1
    for (let f = 0; f < this.found.length; f += step) {
      const level = this.found[f + ARROW_FLOATS] ?? 0
      const at = next[level] ?? 0
      next[level] = at + 1
      data.set(this.found.slice(f, f + ARROW_FLOATS), ARROW_FLOATS * at)
    }
    return { spacing: this.spacing, data, counts }
  }
}

/**
 * The unit directions across `dir`, both ways: in the plane of the two axes `plane` (two), or
 * in 3D (four: two perpendicular directions).
 */
function acrossOf(
  dir: readonly [number, number, number],
  plane: readonly Axis[] | undefined,
): (readonly [number, number, number])[] {
  let first: [number, number, number]
  if (plane) {
    const [u = 0, w = 1] = plane
    first = [0, 0, 0]
    first[u] = -dir[w]
    first[w] = dir[u]
  } else {
    // a vector not along `dir`, crossed with it
    const helper = Math.abs(dir[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]
    const c = [
      dir[1] * (helper[2] ?? 0) - dir[2] * (helper[1] ?? 0),
      dir[2] * (helper[0] ?? 0) - dir[0] * (helper[2] ?? 0),
      dir[0] * (helper[1] ?? 0) - dir[1] * (helper[0] ?? 0),
    ]
    const norm = Math.hypot(...c)
    first = [(c[0] ?? 0) / norm, (c[1] ?? 0) / norm, (c[2] ?? 0) / norm]
  }
  const out: (readonly [number, number, number])[] = [first, [-first[0], -first[1], -first[2]]]
  if (!plane) {
    const second = [
      dir[1] * first[2] - dir[2] * first[1],
      dir[2] * first[0] - dir[0] * first[2],
      dir[0] * first[1] - dir[1] * first[0],
    ] as const
    out.push(second, [-second[0], -second[1], -second[2]])
  }
  return out
}

/** The feet of the arrows on `plane` of the mesh of `walker` (box `box`, `[N, 3]` velocity). */
export function cutFeet(
  walker: TetWalker,
  velocity: Float64Array,
  box: Box3,
  plane: SlicePlane,
): ArrowFeet {
  const axes = planeAxes(plane.axis) as [Axis, Axis]
  const [u, w] = axes
  const spacing = gridSpacing(box, axes)
  const out = new FeetWriter(walker, velocity, spacing)
  const [i0, i1] = gridRange(box.min[u], box.max[u], spacing)
  const [j0, j1] = gridRange(box.min[w], box.max[w], spacing)
  const p: [number, number, number] = [0, 0, 0]
  p[plane.axis] = plane.position
  for (let j = j0; j <= j1; j++) {
    out.row()
    const lj = levelOf(j)
    for (let i = i0; i <= i1; i++) {
      p[u] = i * spacing
      p[w] = j * spacing
      out.add(p, Math.min(levelOf(i), lj), axes)
    }
  }
  return out.done()
}

/** The feet of the arrows on the 3D grid in the box `box` of the mesh of `walker`. */
export function volumeFeet(walker: TetWalker, velocity: Float64Array, box: Box3): ArrowFeet {
  const axes = [0, 1, 2] as const
  const spacing = gridSpacing(box, axes)
  const out = new FeetWriter(walker, velocity, spacing)
  const [i0, i1] = gridRange(box.min[0], box.max[0], spacing)
  const [j0, j1] = gridRange(box.min[1], box.max[1], spacing)
  const [k0, k1] = gridRange(box.min[2], box.max[2], spacing)
  const p: [number, number, number] = [0, 0, 0]
  for (let k = k0; k <= k1; k++) {
    const lk = levelOf(k)
    for (let j = j0; j <= j1; j++) {
      out.row()
      const lj = Math.min(levelOf(j), lk)
      for (let i = i0; i <= i1; i++) {
        p[0] = i * spacing
        p[1] = j * spacing
        p[2] = k * spacing
        out.add(p, Math.min(levelOf(i), lj), axes)
      }
    }
  }
  return out.done()
}

/** The colormap of the speed: magma from 0.4 (still) to 1 (the fastest), RGBA. */
export const SPEED_COLORMAP: Uint8Array = (() => {
  const table = new Uint8Array(COLORMAP_SIZE * 4)
  const [lo, hi] = SPEED_SPAN_OF_MAP
  for (let k = 0; k < COLORMAP_SIZE; k++) {
    const rgb = sampleColormap(colormaps.magma, lo + ((hi - lo) * k) / (COLORMAP_SIZE - 1))
    table.set([...rgb.map(Math.round), 255], 4 * k)
  }
  return table
})()
