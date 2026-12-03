// The pressure lines and the flow arrows of the 2D view (a 2D result, or the slice of a 3D one),
// on the CPU: what the renderer draws (flow2d-overlay.ts), made on a worker (flow2d.worker.ts),
// and the oracle of the tests.
//
// Pressure lines: the contours of the nodal pressure (P1) at `PRESSURE_LEVELS` levels evenly
// spaced inside the range of the pressure over the whole mesh, its ends left out (a level at the
// lowest or the highest pressure is a point or a border, not a line), by marching triangles: a
// vertex at or above a level counts as above, a triangle with vertices on both sides gives the
// segment between the crossings of its two edges which change sides (linear along them). So a
// level through a vertex gives no dot and one along an edge gives that edge once. The levels are
// those of the whole mesh on every slice, so that a line keeps its level as the plane moves.
//
// Flow arrows: their feet on a square grid in um anchored at the origin (`ARROW_SPACING`, doubled
// while the box of the picture holds more than `ARROW_MAX_FEET` of its points), each in the
// triangle it lies in, with that triangle's velocity (the cell's, in-plane on a slice); a foot
// off the mesh or of a zero velocity has none. The grid is thinned by powers of two as the view
// zooms out (`arrowLevel`): level k keeps the points whose two indices are multiples of 2^k, at
// least `ARROW_MIN_PX` CSS px apart on the screen. The feet are sorted coarsest level first, so
// that the arrows of a level are a prefix (`counts`), and an arrow stays where it is when the
// level changes. An arrow's length is a·ln(1 + |v|/v0) um: v0 a share of the fastest speed of the
// mesh, a such that the fastest arrow is a share of the spacing shown (`ARROW_LENGTH`).
import type { Flow } from '../source/types'
import { pictureSign, type SlicePlane } from '../slice/plane'
import { planeAxes, sliceTets, sliceValues } from '../slice/slice'
import { Locator } from '../ui/locate'
import { bounds, type Bounds } from './geometry'

/** The number of pressure levels. */
export const PRESSURE_LEVELS = 10

/** The spacing of the arrows' grid, um (at the finest level). */
export const ARROW_SPACING = 10

/** The most points of the arrows' grid over the box of the picture. */
export const ARROW_MAX_FEET = 2 ** 18

/** The least distance between two arrows on the screen, CSS px. */
export const ARROW_MIN_PX = 24

/** The coarsest level of the arrows' grid (its spacing `2^ARROW_LEVELS` times the finest). */
export const ARROW_LEVELS = 24

/**
 * The convention of the arrows' length a·ln(1 + |v|/v0): v0 is `v0Share` of the fastest speed of
 * the mesh (below it the length grows about linearly, above it logarithmically), and a such that
 * the fastest arrow is `longest` of the spacing of the arrows shown.
 */
export const ARROW_LENGTH = { v0Share: 0.01, longest: 0.8 } as const

/** The constants of the arrows' length a·ln(1 + |v|/v0). */
export interface ArrowScale {
  /** um */
  a: number
  /** um/s */
  v0: number
}

/** The feet of the arrows of a picture. */
export interface ArrowFeet {
  /** The spacing of the grid at level 0, um. */
  spacing: number
  /** `[n, 4]` x, y (um, the picture's), vx, vy (um/s): the coarsest level first. */
  feet: Float64Array
  /** `[ARROW_LEVELS + 1]` the feet of level k or coarser: the first `counts[k]`. */
  counts: Uint32Array
}

/** What the 2D view draws of the perfusion on a picture. */
export interface FlowGeometry {
  /** `[s, 4]` the segments of the pressure lines, um of the picture: x0, y0, x1, y1. */
  lines: Float64Array
  /** The pressure levels, Pa (those of the whole mesh). */
  levels: number[]
  arrows: ArrowFeet
  /** The fastest speed of the mesh, um/s (of the whole velocity, also off the plane). */
  vmax: number
}

/** The perfusion on a plane: a triangulation of its picture with its pressure and velocity. */
export interface PlaneFlow {
  /** `[p, 2]` um, the picture's coordinates (plane.ts `toPicture`). */
  points: Float64Array
  /** `[q, 3]` */
  triangles: Uint32Array
  /** `[p]` Pa */
  pressure: Float64Array
  /** `[q, 2]` the in-plane velocity of each triangle in the picture's axes, um/s. */
  velocity: Float64Array
}

/** `n` levels evenly spaced inside `lo` to `hi`, the ends left out; none without a range. */
export function pressureLevels(lo: number, hi: number, n: number = PRESSURE_LEVELS): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return []
  return Array.from({ length: n }, (_, k) => lo + ((hi - lo) * (k + 1)) / (n + 1))
}

/**
 * The segments of the contours of `values` (`[p]`, P1 on `triangles` `[q, 3]` of `points`
 * `[p, 2]`) at `levels`: `[s, 4]` x0, y0, x1, y1. A triangle with a value which is not finite has
 * none.
 */
export function contourSegments(
  points: Float64Array,
  triangles: Uint32Array,
  values: Float64Array,
  levels: readonly number[],
): Float64Array {
  const out: number[] = []
  const corner = [0, 0, 0]
  const value = [0, 0, 0]
  for (let t = 0; t + 2 < triangles.length; t += 3) {
    let lo = Infinity
    let hi = -Infinity
    for (let c = 0; c < 3; c++) {
      const v = triangles[t + c] ?? 0
      const x = values[v] ?? NaN
      corner[c] = v
      value[c] = x
      lo = Math.min(lo, x)
      hi = Math.max(hi, x)
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue
    for (const level of levels) {
      if (level < lo || level > hi) continue
      let crossings = 0
      let x0 = 0
      let y0 = 0
      for (let c = 0; c < 3; c++) {
        const d = (c + 1) % 3
        const a = value[c] ?? 0
        const b = value[d] ?? 0
        if (a >= level === b >= level) continue
        const s = (level - a) / (b - a)
        const pa = corner[c] ?? 0
        const pb = corner[d] ?? 0
        const ax = points[2 * pa] ?? 0
        const ay = points[2 * pa + 1] ?? 0
        const x = ax + s * ((points[2 * pb] ?? 0) - ax)
        const y = ay + s * ((points[2 * pb + 1] ?? 0) - ay)
        if (crossings === 0) {
          x0 = x
          y0 = y
        } else if (x !== x0 || y !== y0) {
          out.push(x0, y0, x, y)
        }
        crossings++
      }
    }
  }
  return Float64Array.from(out)
}

/** The fastest of `velocity` (`[N, dimension]`), um/s; 0 for none. */
export function maxSpeed(velocity: Float64Array, dimension: 2 | 3): number {
  let most = 0
  for (let k = 0; k + dimension <= velocity.length; k += dimension) {
    let sum = 0
    for (let c = 0; c < dimension; c++) sum += (velocity[k + c] ?? 0) ** 2
    if (sum > most) most = sum
  }
  return Math.sqrt(most)
}

/** The points of a grid of `spacing` anchored at the origin over `box`, per axis. */
function gridRange(lo: number, hi: number, spacing: number): [number, number] {
  return [Math.ceil(lo / spacing), Math.floor(hi / spacing)]
}

function gridCount(box: Bounds, spacing: number): number {
  const [i0, i1] = gridRange(box.min[0], box.max[0], spacing)
  const [j0, j1] = gridRange(box.min[1], box.max[1], spacing)
  return Math.max(i1 - i0 + 1, 0) * Math.max(j1 - j0 + 1, 0)
}

/** The spacing of the arrows' grid over `box`: `ARROW_SPACING`, doubled while too many. */
export function arrowSpacing(box: Bounds): number {
  let spacing = ARROW_SPACING
  while (gridCount(box, spacing) > ARROW_MAX_FEET) spacing *= 2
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
 * The feet of the arrows on the grid of `spacing` over the triangles `[q, 3]` of `points`
 * `[p, 2]`, each with the velocity of its triangle (`velocity` `[q, 2]`); those off the triangles
 * or of a velocity of zero (or not finite) left out.
 */
export function arrowFeet(
  points: Float64Array,
  triangles: Uint32Array,
  velocity: Float64Array,
  spacing: number,
): ArrowFeet {
  const counts = new Uint32Array(ARROW_LEVELS + 1)
  if (triangles.length < 3) return { spacing, feet: new Float64Array(), counts }
  const box = bounds(points)
  const locator = new Locator({ vertices: points, cells: triangles })
  const [i0, i1] = gridRange(box.min[0], box.max[0], spacing)
  const [j0, j1] = gridRange(box.min[1], box.max[1], spacing)
  const found: number[] = []
  const perLevel = new Uint32Array(ARROW_LEVELS + 1)
  for (let j = j0; j <= j1; j++) {
    const y = j * spacing
    const lj = levelOf(j)
    for (let i = i0; i <= i1; i++) {
      const x = i * spacing
      const hit = locator.find(x, y)
      if (!hit) continue
      const vx = velocity[2 * hit.cell] ?? NaN
      const vy = velocity[2 * hit.cell + 1] ?? NaN
      if (!Number.isFinite(vx) || !Number.isFinite(vy) || (vx === 0 && vy === 0)) continue
      const level = Math.min(levelOf(i), lj)
      found.push(x, y, vx, vy, level)
      perLevel[level] = (perLevel[level] ?? 0) + 1
    }
  }
  // counts[k]: the feet of level k or coarser; the coarsest first
  let sum = 0
  for (let k = ARROW_LEVELS; k >= 0; k--) {
    sum += perLevel[k] ?? 0
    counts[k] = sum
  }
  // the feet of level k go after those of the coarser levels
  const next = Uint32Array.from({ length: ARROW_LEVELS + 1 }, (_, k) => counts[k + 1] ?? 0)
  const feet = new Float64Array(4 * sum)
  for (let f = 0; f < found.length; f += 5) {
    const level = found[f + 4] ?? 0
    const at = next[level] ?? 0
    next[level] = at + 1
    feet.set(found.slice(f, f + 4), 4 * at)
  }
  return { spacing, feet, counts }
}

/**
 * The level of the arrows' grid of `spacing` (um) shown at `scale` CSS px per um: the finest
 * whose arrows are at least `ARROW_MIN_PX` apart, at most `ARROW_LEVELS`.
 */
export function arrowLevel(spacing: number, scale: number): number {
  let k = 0
  while (k < ARROW_LEVELS && spacing * 2 ** k * scale < ARROW_MIN_PX) k++
  return k
}

/**
 * The constants of the arrows' length for the fastest speed `vmax` (um/s) and the spacing of the
 * arrows shown `spacing` (um): `ARROW_LENGTH`. None without a speed.
 */
export function arrowScale(
  vmax: number,
  spacing: number,
  convention: { v0Share: number; longest: number } = ARROW_LENGTH,
): ArrowScale | undefined {
  if (!Number.isFinite(vmax) || !(vmax > 0)) return undefined
  const v0 = convention.v0Share * vmax
  return { a: (convention.longest * spacing) / Math.log1p(vmax / v0), v0 }
}

/** The length of the arrow of `speed` (um/s), um. */
export function arrowLength(speed: number, scale: ArrowScale): number {
  return scale.a * Math.log1p(speed / scale.v0)
}

/**
 * The perfusion `flow` of a tetrahedral mesh on `plane`: the CPU's slice (slice.ts, the GPU's
 * oracle) in the picture's coordinates, the pressure at its points, and the velocity of each
 * triangle's tetrahedron on the plane's two axes (the second one's sign that of the picture).
 */
export function sliceFlow(
  mesh: { vertices: Float64Array; cells: Uint32Array },
  flow: Flow,
  plane: SlicePlane,
): PlaneFlow {
  const slice = sliceTets(mesh.vertices, mesh.cells, plane.axis, plane.position)
  const sign = pictureSign(plane.axis)
  const points = slice.points.slice()
  if (sign < 0) for (let k = 1; k < points.length; k += 2) points[k] = 0 - (points[k] ?? 0)
  const [u, w] = planeAxes(plane.axis)
  const q = slice.tet.length
  const velocity = new Float64Array(2 * q)
  for (let k = 0; k < q; k++) {
    const c = 3 * (slice.tet[k] ?? 0)
    velocity[2 * k] = flow.velocity[c + u] ?? NaN
    velocity[2 * k + 1] = sign * (flow.velocity[c + w] ?? NaN)
  }
  return {
    points,
    triangles: slice.triangles,
    pressure: sliceValues(slice, flow.pressure),
    velocity,
  }
}

/** The lowest and highest of `values`, the values not finite left out. */
function extent(values: Float64Array): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return [lo, hi]
}

/**
 * What the 2D view draws of `flow`: on a 2D mesh (`[V, 2]` vertices, `[N, 3]` triangles), or on
 * the slice of a tetrahedral one by `plane`.
 */
export function flowGeometry(
  mesh: { vertices: Float64Array; cells: Uint32Array },
  flow: Flow,
  plane?: SlicePlane,
): FlowGeometry {
  const [lo, hi] = extent(flow.pressure)
  const levels = pressureLevels(lo, hi)
  const picture: PlaneFlow = plane
    ? sliceFlow(mesh, flow, plane)
    : {
        points: mesh.vertices,
        triangles: mesh.cells,
        pressure: flow.pressure,
        velocity: flow.velocity,
      }
  const spacing = arrowSpacing(bounds(picture.points))
  return {
    lines: contourSegments(picture.points, picture.triangles, picture.pressure, levels),
    levels,
    arrows: arrowFeet(picture.points, picture.triangles, picture.velocity, spacing),
    vmax: maxSpeed(flow.velocity, plane ? 3 : 2),
  }
}
