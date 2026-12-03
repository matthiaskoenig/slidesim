// The orbit camera of the 3D view: a target, two angles and a distance, all in the frame of the
// mesh (um, z up, radians). Yaw turns about z, pitch lifts the eye above the horizon through the
// target. The matrices are column-major with the depth range 0..1 of WebGPU; the view looks
// along -z, the projection is perspective.
import type { Box3 } from '../slice/plane'

export interface Orbit {
  target: [number, number, number]
  yaw: number
  pitch: number
  distance: number
}

export type Vec3 = [number, number, number]

/** The vertical field of view. */
export const FOV_Y = Math.PI / 6
/** Just short of looking straight down or up, where the screen's up is undefined. */
export const PITCH_LIMIT = Math.PI / 2 - 0.01

/** Radians of turn per pixel dragged. */
const RADIANS_PER_PX = 0.005

const centre = (box: Box3): Vec3 => [
  (box.min[0] + box.max[0]) / 2,
  (box.min[1] + box.max[1]) / 2,
  (box.min[2] + box.max[2]) / 2,
]

/** The radius of the sphere about the box's centre which holds it. */
const radius = (box: Box3): number =>
  Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]) / 2

/** The room around the box in the default view, as a factor of the distance. */
const FIT_MARGIN = 1.03

/** The 8 corners of the box. */
export const corners = (box: Box3): Vec3[] =>
  [0, 1].flatMap((i) =>
    [0, 1].flatMap((j) =>
      [0, 1].map((k): Vec3 => [
        (i ? box.max : box.min)[0],
        (j ? box.max : box.min)[1],
        (k ? box.max : box.min)[2],
      ]),
    ),
  )

/**
 * From above and the side, looking at the centre of the box (the pivot of a drag), at the distance
 * where its 8 corners fit the view of the real aspect, with a margin (`fitOrbit`). The pitch is
 * pi/4: at 16:9 a flat box at pi/6 fills only 75 % of the height, as the target stays at the
 * centre of the bounds.
 */
export function defaultOrbit(box: Box3, aspect: number): Orbit {
  return fitOrbit(centre(box), corners(box).flat(), aspect)
}

/**
 * From above and the side, looking at `target` (the pivot of a drag), at the distance where the
 * points `points` (`[x, y, z, ...]`, um) fit the view of the real aspect, with a margin. A point at
 * `s` along the view direction and `x` across it needs the eye at least `|x| / tan(half angle) -
 * s` from the target. The picture is not centred when the perspective makes the near points
 * larger, or the points lie off the target.
 */
export function fitOrbit(target: Vec3, points: ArrayLike<number>, aspect: number): Orbit {
  const o: Orbit = { target: [...target], yaw: -Math.PI / 4, pitch: Math.PI / 4, distance: 0 }
  const { right, up, forward } = basis(o)
  const tanY = Math.tan(FOV_Y / 2)
  const tanX = tanY * aspect
  let distance = 0
  for (let k = 0; k + 2 < points.length; k += 3) {
    const d: Vec3 = [
      (points[k] ?? 0) - target[0],
      (points[k + 1] ?? 0) - target[1],
      (points[k + 2] ?? 0) - target[2],
    ]
    const s = dot(d, forward)
    distance = Math.max(
      distance,
      Math.abs(dot(d, right)) / tanX - s,
      Math.abs(dot(d, up)) / tanY - s,
    )
  }
  // A box of no extent still gets a positive distance.
  o.distance = Math.max(distance * FIT_MARGIN, 1)
  return o
}

/** Whether `a` and `b` are the same orbit. */
export function sameOrbit(a: Orbit, b: Orbit): boolean {
  return (
    a.yaw === b.yaw &&
    a.pitch === b.pitch &&
    a.distance === b.distance &&
    a.target.every((v, k) => v === b.target[k])
  )
}

/** `angle` (radians) turned by whole turns into (-pi, pi]. */
const wrap = (angle: number): number =>
  angle - 2 * Math.PI * Math.ceil((angle - Math.PI) / (2 * Math.PI))

/**
 * Turns the orbit by a drag of the pointer: right turns the scene to the right, down tilts up.
 * The yaw stays within (-pi, pi], however many turns.
 */
export function orbitBy(o: Orbit, dxPx: number, dyPx: number): Orbit {
  const pitch = Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, o.pitch + dyPx * RADIANS_PER_PX))
  return { ...o, yaw: wrap(o.yaw - dxPx * RADIANS_PER_PX), pitch }
}

/**
 * The distances of the eye from the target in a view of a mesh of the box `box`: from a
 * thousandth of the radius of its bounding sphere (a part of the mesh close up) to 50 of them
 * (the mesh small in the middle). Beyond them a zoom in would get stuck, as a pan moves by the
 * distance, and a zoom out would shrink the mesh to a dot.
 */
export function distanceRange(box: Box3): [number, number] {
  const r = radius(box)
  return [Math.max(r * 1e-3, 1e-6), Math.max(r * 50, 1)]
}

/** The orbit with its distance within `distanceRange(box)`. */
export function clampDistance(o: Orbit, box: Box3): Orbit {
  const [near, far] = distanceRange(box)
  return { ...o, distance: Math.min(Math.max(o.distance, near), far) }
}

/**
 * Moves the eye towards the target by `factor` (> 1 is closer), within the distances of a view of
 * the box `box` (`distanceRange`).
 */
export function zoomBy(o: Orbit, factor: number, box: Box3): Orbit {
  return clampDistance({ ...o, distance: o.distance / factor }, box)
}

/** The camera's axes in the world: right, up and the direction it looks along. */
function basis(o: Orbit): { right: Vec3; up: Vec3; forward: Vec3 } {
  const [cy, sy, cp, sp] = [Math.cos(o.yaw), Math.sin(o.yaw), Math.cos(o.pitch), Math.sin(o.pitch)]
  const forward: Vec3 = [-cp * cy, -cp * sy, -sp]
  const right: Vec3 = [-sy, cy, 0]
  const up: Vec3 = [-sp * cy, -sp * sy, cp]
  return { right, up, forward }
}

/** Slides the target in the screen's plane so the scene follows a drag of the pointer. */
export function panBy(o: Orbit, dxPx: number, dyPx: number, heightPx: number): Orbit {
  const perPx = (2 * o.distance * Math.tan(FOV_Y / 2)) / Math.max(1, heightPx)
  const { right, up } = basis(o)
  const target: Vec3 = [0, 1, 2].map(
    (a) => (o.target[a] ?? 0) - (right[a] ?? 0) * dxPx * perPx + (up[a] ?? 0) * dyPx * perPx,
  ) as Vec3
  return { ...o, target }
}

export function eye(o: Orbit): Vec3 {
  const { forward } = basis(o)
  return [0, 1, 2].map((a) => (o.target[a] ?? 0) - (forward[a] ?? 0) * o.distance) as Vec3
}

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

/** World to view. */
export function viewMatrix(o: Orbit): Float32Array {
  const { right, up, forward } = basis(o)
  const e = eye(o)
  // Rows: right, up, back (= -forward); the translation takes the eye to the origin.
  return Float32Array.from([
    right[0],
    up[0],
    -forward[0],
    0,
    right[1],
    up[1],
    -forward[1],
    0,
    right[2],
    up[2],
    -forward[2],
    0,
    -dot(right, e),
    -dot(up, e),
    dot(forward, e),
    1,
  ])
}

/** The depth range of the perspective: the box's bounding sphere, seen from the eye. */
function clipRange(o: Orbit, box: Box3): { near: number; far: number } {
  const e = eye(o)
  const c = centre(box)
  const d = Math.hypot(c[0] - e[0], c[1] - e[1], c[2] - e[2])
  const r = radius(box)
  // A pad keeps near < far for a box of no extent (and the eye inside or at the box).
  const pad = Math.max(1e-3 * d, 1e-6)
  const far = d + r + pad
  return { far, near: Math.max(d - r - pad, far * 1e-3) }
}

/** View to clip, depth 0..1; near and far enclose the box. */
export function projMatrix(o: Orbit, aspect: number, box: Box3): Float32Array {
  const { near, far } = clipRange(o, box)
  const f = 1 / Math.tan(FOV_Y / 2)
  return Float32Array.from([
    f / aspect,
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    far / (near - far),
    -1,
    0,
    0,
    (near * far) / (near - far),
    0,
  ])
}

/** The world point of a clip-space point `ndc` (x, y in -1..1, depth 0..1). */
export function unproject(o: Orbit, aspect: number, box: Box3, ndc: Vec3): Vec3 {
  const { near, far } = clipRange(o, box)
  const f = 1 / Math.tan(FOV_Y / 2)
  // The depth of the view z: ndc_z = (A z + B) / -z.
  const a = far / (near - far)
  const b = (near * far) / (near - far)
  const z = -b / (ndc[2] + a)
  const depth = -z
  const { right, up, forward } = basis(o)
  const e = eye(o)
  const [x, y] = [(ndc[0] * depth * aspect) / f, (ndc[1] * depth) / f]
  return [0, 1, 2].map(
    (k) => (e[k] ?? 0) + (right[k] ?? 0) * x + (up[k] ?? 0) * y + (forward[k] ?? 0) * depth,
  ) as Vec3
}

/**
 * The picture's point of the world point `p`, in f64: x and y of clip space (-1..1 across the
 * view) and the depth along the view, um; undefined for a point at or behind the eye.
 */
export function project(o: Orbit, aspect: number, p: Vec3): Vec3 | undefined {
  const { right, up, forward } = basis(o)
  const e = eye(o)
  const d: Vec3 = [p[0] - e[0], p[1] - e[1], p[2] - e[2]]
  const depth = dot(d, forward)
  if (!(depth > 0)) return undefined
  const f = 1 / Math.tan(FOV_Y / 2)
  return [(dot(d, right) * f) / (aspect * depth), (dot(d, up) * f) / depth, depth]
}

/**
 * `cam=tx,ty,tz,yaw_deg,pitch_deg,distance` of the page's URL: um and degrees, one decimal; the
 * yaw within (-180, 180].
 */
export function formatOrbit(o: Orbit): string {
  const tenth = (r: number) => Math.round((r * 1800) / Math.PI) / 10
  const yaw = tenth(o.yaw)
  return [
    ...o.target.map((v) => v.toFixed(1)),
    (yaw - 360 * Math.ceil((yaw - 180) / 360)).toFixed(1),
    tenth(o.pitch).toFixed(1),
    o.distance.toFixed(1),
  ].join(',')
}

/**
 * The orbit of `formatOrbit`, or undefined for nothing or anything else: its yaw within (-pi, pi],
 * its pitch short of straight up or down, and with the box `box` of the mesh its distance within
 * those of a view of it (`distanceRange`).
 */
export function parseOrbit(text: string | null | undefined, box?: Box3): Orbit | undefined {
  if (!text) return undefined
  const parts = text.split(',')
  if (parts.length !== 6 || parts.some((p) => p.trim() === '')) return undefined
  const [tx, ty, tz, yaw, pitch, distance] = parts.map(Number) as [
    number,
    number,
    number,
    number,
    number,
    number,
  ]
  if (![tx, ty, tz, yaw, pitch, distance].every(Number.isFinite) || distance <= 0) return undefined
  const rad = (d: number) => (d * Math.PI) / 180
  const o: Orbit = {
    target: [tx, ty, tz],
    yaw: wrap(rad(yaw)),
    pitch: Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, rad(pitch))),
    distance,
  }
  return box ? clampDistance(o, box) : o
}

/** The inverse of the column-major 4x4 matrix `m` (its cofactors over its determinant), in f64. */
export function invertMatrix(m: Float32Array): Float32Array {
  const a = Array.from(m)
  const at = (c: number, r: number) => a[4 * c + r] ?? 0
  /** The minor of the element (row `r`, column `c`): the determinant of the other 3 x 3. */
  const minor = (r: number, c: number): number => {
    const rows = [0, 1, 2, 3].filter((k) => k !== r)
    const cols = [0, 1, 2, 3].filter((k) => k !== c)
    const e = (i: number, j: number) => at(cols[j] ?? 0, rows[i] ?? 0)
    return (
      e(0, 0) * (e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1)) -
      e(0, 1) * (e(1, 0) * e(2, 2) - e(1, 2) * e(2, 0)) +
      e(0, 2) * (e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0))
    )
  }
  const cofactor = (r: number, c: number) => ((r + c) % 2 === 0 ? 1 : -1) * minor(r, c)
  let det = 0
  for (let c = 0; c < 4; c++) det += at(c, 0) * cofactor(0, c)
  const out = new Float32Array(16)
  // the inverse's element (r, c) is the cofactor of (c, r) over the determinant
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) out[4 * c + r] = cofactor(c, r) / det
  }
  return out
}
