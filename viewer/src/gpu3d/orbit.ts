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
const corners = (box: Box3): Vec3[] =>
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
 * From above and the side, the target and the distance chosen so the box's 8 corners fill the view
 * of the real aspect, a margin left. A corner at `s` along the view direction and `x` across it
 * needs the eye at least `|x| / tan(half angle) - s` from the target; the perspective makes the
 * near corners larger, so the target is moved in the screen's plane until the corners are centred
 * (a few steps converge) and the distance is fitted again.
 */
export function defaultOrbit(box: Box3, aspect: number): Orbit {
  const o: Orbit = { target: centre(box), yaw: -Math.PI / 4, pitch: Math.PI / 6, distance: 0 }
  const { right, up, forward } = basis(o)
  const tanY = Math.tan(FOV_Y / 2)
  const tanX = tanY * aspect
  const points = corners(box)
  for (let step = 0; step < 8; step++) {
    let distance = 0
    for (const p of points) {
      const d: Vec3 = [p[0] - o.target[0], p[1] - o.target[1], p[2] - o.target[2]]
      const s = dot(d, forward)
      distance = Math.max(
        distance,
        Math.abs(dot(d, right)) / tanX - s,
        Math.abs(dot(d, up)) / tanY - s,
      )
    }
    o.distance = Math.max(distance, 1e-3)
    // Centre the projected extent: the middle of it, as a shift at the target's depth.
    const lo = [Infinity, Infinity]
    const hi = [-Infinity, -Infinity]
    for (const p of points) {
      const d: Vec3 = [p[0] - o.target[0], p[1] - o.target[1], p[2] - o.target[2]]
      const depth = o.distance + dot(d, forward)
      const x = dot(d, right) / depth / tanX
      const y = dot(d, up) / depth / tanY
      lo[0] = Math.min(lo[0] ?? 0, x)
      hi[0] = Math.max(hi[0] ?? 0, x)
      lo[1] = Math.min(lo[1] ?? 0, y)
      hi[1] = Math.max(hi[1] ?? 0, y)
    }
    const dx = (((lo[0] ?? 0) + (hi[0] ?? 0)) / 2) * tanX * o.distance
    const dy = (((lo[1] ?? 0) + (hi[1] ?? 0)) / 2) * tanY * o.distance
    o.target = [0, 1, 2].map(
      (a) => (o.target[a] ?? 0) + (right[a] ?? 0) * dx + (up[a] ?? 0) * dy,
    ) as Vec3
  }
  o.distance *= FIT_MARGIN
  return o
}

/** Turns the orbit by a drag of the pointer: right turns the scene to the right, down tilts up. */
export function orbitBy(o: Orbit, dxPx: number, dyPx: number): Orbit {
  const pitch = Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, o.pitch + dyPx * RADIANS_PER_PX))
  return { ...o, yaw: o.yaw - dxPx * RADIANS_PER_PX, pitch }
}

/** Moves the eye towards the target by `factor` (> 1 is closer). */
export function zoomBy(o: Orbit, factor: number): Orbit {
  return { ...o, distance: o.distance / factor }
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
  const far = Math.max(d + r, 1e-3)
  return { far, near: Math.max(d - r, far * 1e-3) }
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

/** `cam=tx,ty,tz,yaw_deg,pitch_deg,distance` of the page's URL: um and degrees, one decimal. */
export function formatOrbit(o: Orbit): string {
  const deg = (r: number) => ((r * 180) / Math.PI).toFixed(1)
  return [
    ...o.target.map((v) => v.toFixed(1)),
    deg(o.yaw),
    deg(o.pitch),
    o.distance.toFixed(1),
  ].join(',')
}

/** The orbit of `formatOrbit`, or undefined for nothing or anything else. */
export function parseOrbit(text: string | null | undefined): Orbit | undefined {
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
  return {
    target: [tx, ty, tz],
    yaw: rad(yaw),
    pitch: Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, rad(pitch))),
    distance,
  }
}
