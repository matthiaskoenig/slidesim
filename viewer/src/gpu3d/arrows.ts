// The flow arrows of the 3D view: where they stand, which way they point, how long they are and
// their colour, from the steady perfusion's velocity per cell (`Flow.velocity`, um/s).
//
// Where: on an even grid. On the cut face (`cut`, the cutaway mode with the clip on) the grid
// lies in the plane, `CUT_ARROWS` across the longer side of the plane's box, as many along the
// other side as fit at the same spacing, centred on the box; elsewhere (`volume`: the volume and
// the iso mode, the cutaway mode without its clip) a coarse 3D grid, `VOLUME_ARROWS` across the
// longest side of the box. Each grid point (the arrow's foot, its middle) takes the velocity of
// the tetrahedron it lies in (a `locate`, slice/locate3d.ts); off the mesh it has no arrow.
//
// Which way: on the cut face along the velocity in the plane (its component along the plane's
// axis left out); in the volume along the whole velocity. The length and the colour are of the
// whole speed of the cell either way, as the 2D view's arrows on a slice (ruling R12).
//
// How long: `a ln(1 + |v| / v0)`, so that both a slow and a fast flow read: v0 is a stated share
// of the fastest speed of the mesh (`vmax / SPEED_SPAN`, a hundredth), a makes the fastest arrow
// `LONGEST` spacings long (0.8), the 2D view's convention. Both are per mesh, not per plane: an
// arrow keeps its length as the clip moves. A velocity of 0 in the picture (stagnant tissue, a
// flow straight across the plane), NaN or infinite, has no arrow; a tiny speed a tiny one. No
// flow at all (every speed 0) has no scale and no arrows.
//
// Colour: the speed over the fastest, linear (0 still, 1 the fastest), in `SPEED_COLORMAP`:
// magma's share from 0.4 (red) to 1 (light yellow), as the 2D view's arrows.
//
// The arrows are `ARROW_FLOATS` numbers each: the foot (um, x y z), the unit direction, the
// length (um) and the place of the speed in the colormap (0 to 1).
import { colormaps, COLORMAP_SIZE, sampleColormap } from '../gpu/colormap'
import type { Axis, Box3, SlicePlane } from '../slice/plane'
import { planeAxes } from '../slice/slice'
import type { Mode3d } from './renderer3d'

/** The arrows across the longer side of the cut's plane. */
export const CUT_ARROWS = 20
/** The arrows across the longest side of the box in the volume. */
export const VOLUME_ARROWS = 10
/** The span of speeds the length resolves: v0 is the fastest speed over this. */
export const SPEED_SPAN = 100
/** The fastest arrow's length, in spacings of its grid. */
export const LONGEST = 0.8
/** The share of magma the speeds from 0 to the fastest take. */
export const SPEED_SPAN_OF_MAP = [0.4, 1] as const
/** The numbers of an arrow: the foot (3), the direction (3), the length, the place of its speed. */
export const ARROW_FLOATS = 8

/** Where the arrows stand: on the cut face, or on a coarse grid in the volume. */
export type ArrowLayout = 'cut' | 'volume'

/** The scale of the arrows of a mesh: length `a ln(1 + |v| / v0)`, um and um/s. */
export interface ArrowScale {
  /** um */
  a: number
  /** um/s: the fastest speed over `SPEED_SPAN` */
  v0: number
  /** um/s: the fastest speed of the mesh */
  vmax: number
  /** um: the spacing of the grid */
  spacing: number
}

/** The arrows of a grid: `count` of `ARROW_FLOATS` numbers each in `data`. */
export interface Arrows {
  count: number
  data: Float64Array
}

/** The arrows of `mode`: on the cut face where it is drawn (the cutaway with the clip on). */
export function arrowLayout(mode: Mode3d, clip: boolean): ArrowLayout {
  return mode === 'cutaway' && clip ? 'cut' : 'volume'
}

/**
 * The spacing of the grid of `layout` over `box`, um: the longer side of the plane across `axis`
 * over `CUT_ARROWS`, or the longest side of the box over `VOLUME_ARROWS`.
 */
export function arrowSpacing(box: Box3, layout: ArrowLayout, axis: Axis): number {
  const sides = [0, 1, 2].map((a) => box.max[a as Axis] - box.min[a as Axis])
  if (layout === 'volume') return Math.max(...sides) / VOLUME_ARROWS
  const [u, w] = planeAxes(axis) as [Axis, Axis]
  return Math.max(sides[u] ?? 0, sides[w] ?? 0) / CUT_ARROWS
}

/** The fastest finite speed of `velocity` (`[N, dim]`, um/s); 0 for none. */
export function maxSpeed(velocity: Float64Array, dim: number): number {
  let fastest = 0
  for (let k = 0; k + dim <= velocity.length; k += dim) {
    const s = speedAt(velocity, k, dim)
    if (Number.isFinite(s) && s > fastest) fastest = s
  }
  return fastest
}

/** The scale of arrows on a grid of `spacing` um with the fastest speed `vmax`; none: no flow. */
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
 * `a ln(1 + speed / v0)`, um, as `ln(1 + SPEED_SPAN speed / vmax)`: the same, and finite for the
 * tiniest vmax, whose v0 may round to 0.
 */
export function arrowLength(scale: ArrowScale, speed: number): number {
  return scale.a * Math.log1p(SPEED_SPAN * (speed / scale.vmax))
}

/** The place of `speed` in the colormap, 0 to 1: its share of the fastest. */
export function speedPlace(scale: ArrowScale, speed: number): number {
  return Math.min(Math.max(speed / scale.vmax, 0), 1)
}

/** The tetrahedron at a point (um), or undefined off the mesh. */
export type Locate = (p: readonly [number, number, number]) => number | undefined

/**
 * The arrows on the plane `plane` of the mesh of box `box`: the velocity in the plane of the
 * tetrahedron at each point of the grid (`[N, 3]` velocity), on the scale `scale`.
 */
export function cutArrows(
  locate: Locate,
  velocity: Float64Array,
  box: Box3,
  plane: SlicePlane,
  scale: ArrowScale,
): Arrows {
  const [u, w] = planeAxes(plane.axis) as [Axis, Axis]
  const us = axisFeet(box, u, scale.spacing)
  const ws = axisFeet(box, w, scale.spacing)
  const out = new ArrowWriter(us.length * ws.length)
  const p: [number, number, number] = [0, 0, 0]
  p[plane.axis] = plane.position
  for (const y of ws) {
    for (const x of us) {
      p[u] = x
      p[w] = y
      const tet = locate(p)
      if (tet === undefined) continue
      const whole = [0, 1, 2].map((a) => velocity[3 * tet + a] ?? NaN)
      const v = [0, 0, 0]
      v[u] = whole[u] ?? NaN
      v[w] = whole[w] ?? NaN
      out.push(p, v, Math.hypot(...whole), scale)
    }
  }
  return out.done()
}

/** The arrows of the whole velocity on the coarse grid in the box `box`, on the scale `scale`. */
export function volumeArrows(
  locate: Locate,
  velocity: Float64Array,
  box: Box3,
  scale: ArrowScale,
): Arrows {
  const [xs, ys, zs] = ([0, 1, 2] as const).map((a) => axisFeet(box, a, scale.spacing))
  const out = new ArrowWriter((xs?.length ?? 0) * (ys?.length ?? 0) * (zs?.length ?? 0))
  const p: [number, number, number] = [0, 0, 0]
  for (const z of zs ?? []) {
    for (const y of ys ?? []) {
      for (const x of xs ?? []) {
        p[0] = x
        p[1] = y
        p[2] = z
        const tet = locate(p)
        if (tet === undefined) continue
        const v = [0, 1, 2].map((a) => velocity[3 * tet + a] ?? NaN)
        out.push(p, v, Math.hypot(...v), scale)
      }
    }
  }
  return out.done()
}

/**
 * The feet of the grid on `axis` of `box`: as many as fit at `spacing` (one at least), centred
 * on the box's side, `spacing` apart.
 */
function axisFeet(box: Box3, axis: Axis, spacing: number): number[] {
  const lo = box.min[axis]
  const side = box.max[axis] - lo
  const count = Math.max(1, Math.round(side / spacing))
  const first = lo + (side - (count - 1) * spacing) / 2
  return Array.from({ length: count }, (_, i) => first + i * spacing)
}

/** The speed of the row of `velocity` at `k` of `dim` components. */
function speedAt(velocity: Float64Array, k: number, dim: number): number {
  const x = velocity[k] ?? 0
  const y = velocity[k + 1] ?? 0
  return dim === 3 ? Math.hypot(x, y, velocity[k + 2] ?? 0) : Math.hypot(x, y)
}

/** Collects arrows, those of no direction or of a speed not finite left out. */
class ArrowWriter {
  private readonly data: Float64Array
  private count = 0

  constructor(most: number) {
    this.data = new Float64Array(ARROW_FLOATS * most)
  }

  /** The arrow at `foot` along `v`, of `speed` (the whole speed of its cell). */
  push(foot: readonly number[], v: readonly number[], speed: number, scale: ArrowScale): void {
    const norm = Math.hypot(v[0] ?? 0, v[1] ?? 0, v[2] ?? 0)
    if (!(norm > 0) || !Number.isFinite(norm) || !Number.isFinite(speed)) return
    const o = ARROW_FLOATS * this.count++
    this.data.set(foot, o)
    // as unit vectors go: `v / norm`, exact for an axis-aligned velocity
    for (let a = 0; a < 3; a++) this.data[o + 3 + a] = (v[a] ?? 0) / norm
    this.data[o + 6] = arrowLength(scale, speed)
    this.data[o + 7] = speedPlace(scale, speed)
  }

  done(): Arrows {
    return { count: this.count, data: this.data.slice(0, ARROW_FLOATS * this.count) }
  }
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
