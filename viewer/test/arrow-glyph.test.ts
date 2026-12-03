// The glyph of the flow arrows (src/gpu3d/arrow-pass.ts `arrowGlyph`): placed as
// shaders/arrow.wgsl places it, every triangle is counterclockwise seen from outside, so that the
// pass culls the back faces; and the camera of the 3D view keeps that order on the screen
// (counterclockwise in NDC is the front face of WebGPU's `frontFace: 'ccw'`).
import { describe, expect, test } from 'vitest'
import { arrowGlyph, GLYPH, GLYPH_FLOATS, GLYPH_SIDES } from '../src/gpu3d/arrow-pass'
import { eye, projMatrix, viewMatrix, type Orbit, type Vec3 } from '../src/gpu3d/orbit'

type V = [number, number, number]
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const cross = (a: V, b: V): V => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

/** The glyph's vertex `k` of an arrow of `length` along x, as the shader places it. */
function place(glyph: Float32Array, k: number, length: number): { p: V; kind: number } {
  const [station = 0, ring = 0, c = 0, s = 0, kind = 0] = glyph.subarray(
    GLYPH_FLOATS * k,
    GLYPH_FLOATS * (k + 1),
  )
  const headLength = Math.min(GLYPH.headLength, length)
  const scale = headLength / GLYPH.headLength
  const along = [-0.5 * length, 0.5 * length - headLength, 0.5 * length][station] ?? NaN
  const radius = [0, GLYPH.shaft * scale, GLYPH.head * scale][ring] ?? NaN
  return { p: [along, radius * c, radius * s], kind }
}

describe('the glyph of an arrow', () => {
  test('its_triangles_face_outwards', () => {
    const glyph = arrowGlyph()
    const vertices = glyph.length / GLYPH_FLOATS
    // a disc, a side and a ring of two each, a cone: 6 triangles a side
    expect(vertices).toBe(3 * 6 * GLYPH_SIDES)
    for (const length of [0.9, 0.1]) {
      for (let t = 0; t < vertices / 3; t++) {
        const [a, b, c] = [0, 1, 2].map((i) => place(glyph, 3 * t + i, length))
        if (!a || !b || !c) throw new Error('no triangle')
        const normal = cross(sub(b.p, a.p), sub(c.p, a.p))
        const area = Math.hypot(...normal)
        // the shaft of an arrow shorter than its head has no length
        if (area < 1e-12) continue
        const centre: V = [0, 1, 2].map(
          (x) => ((a.p[x] ?? 0) + (b.p[x] ?? 0) + (c.p[x] ?? 0)) / 3,
        ) as V
        // outwards: backwards for the discs, away from the axis (and forwards) for the sides
        const outward: V = a.kind === 2 ? [-1, 0, 0] : [0, centre[1], centre[2]]
        expect(dot(normal, outward)).toBeGreaterThan(0)
      }
    }
  })

  test('the_camera_keeps_a_face_seen_from_outside_counterclockwise', () => {
    const o: Orbit = { target: [0, 0, 0], yaw: 0.7, pitch: 0.4, distance: 10 }
    const e = eye(o)
    // a small triangle facing the eye, counterclockwise about its normal (towards the eye)
    const n = e.map((v) => v / Math.hypot(...e)) as V
    const u = cross(n, [0, 0, 1])
    const w = cross(n, u)
    const corner = (x: number, y: number): Vec3 =>
      [0, 1, 2].map((k) => x * (u[k] ?? 0) + y * (w[k] ?? 0)) as Vec3
    const [a, b, c] = [corner(0, 0), corner(1, 0), corner(0, 1)]
    expect(dot(cross(sub(b, a), sub(c, a)), n)).toBeGreaterThan(0)
    // as the GPU takes them: the projection times the view, column-major, then the divide by w
    const box = { min: [-1, -1, -1] as Vec3, max: [1, 1, 1] as Vec3 }
    const [view, proj] = [viewMatrix(o), projMatrix(o, 1, box)]
    const apply = (m: Float32Array, q: readonly number[]) =>
      [0, 1, 2, 3].map((r) =>
        [0, 1, 2, 3].reduce((s, k) => s + (m[4 * k + r] ?? 0) * (q[k] ?? 0), 0),
      )
    const ndc = (p: Vec3) => {
      const clip = apply(proj, apply(view, [...p, 1]))
      return [(clip[0] ?? 0) / (clip[3] ?? 1), (clip[1] ?? 0) / (clip[3] ?? 1)]
    }
    const [pa = [], pb = [], pc = []] = [a, b, c].map(ndc)
    const [ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0] = [...pa, ...pb, ...pc]
    const signed = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    expect(signed).toBeGreaterThan(0)
  })
})
