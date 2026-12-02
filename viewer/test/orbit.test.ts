// The orbit camera of the 3D view (src/gpu3d/orbit.ts): the default view, the limits of a drag,
// the projection and its inverse, and the URL's form.
import { describe, expect, it } from 'vitest'
import {
  FOV_Y,
  PITCH_LIMIT,
  defaultOrbit,
  formatOrbit,
  orbitBy,
  panBy,
  parseOrbit,
  projMatrix,
  unproject,
  viewMatrix,
  zoomBy,
  type Orbit,
} from '../src/gpu3d/orbit'
import type { Box3 } from '../src/slice/plane'

const BOX: Box3 = { min: [0, 0, 0], max: [1000, 1000, 75] }
const ASPECT = 16 / 9

const corners = (b: Box3): [number, number, number][] =>
  [0, 1].flatMap((i) =>
    [0, 1].flatMap((j) =>
      [0, 1].map((k): [number, number, number] => [
        (i ? b.max : b.min)[0],
        (j ? b.max : b.min)[1],
        (k ? b.max : b.min)[2],
      ]),
    ),
  )

/** The clip-space point of a world point: view, then projection. */
function toNdc(o: Orbit, aspect: number, box: Box3, p: [number, number, number]) {
  const [v, m] = [viewMatrix(o), projMatrix(o, aspect, box)]
  const w = [p[0], p[1], p[2], 1]
  const view = [0, 1, 2, 3].map((r) =>
    [0, 1, 2, 3].reduce((s, c) => s + (v[4 * c + r] ?? 0) * (w[c] ?? 0), 0),
  )
  const clip = [0, 1, 2, 3].map((r) =>
    [0, 1, 2, 3].reduce((s, c) => s + (m[4 * c + r] ?? 0) * (view[c] ?? 0), 0),
  )
  const q = clip[3] ?? 1
  return [(clip[0] ?? 0) / q, (clip[1] ?? 0) / q, (clip[2] ?? 0) / q] as [number, number, number]
}

describe('orbit', () => {
  it('default view sees the whole box', () => {
    for (const aspect of [ASPECT, 1, 0.5]) {
      const o = defaultOrbit(BOX, aspect)
      const ndc = corners(BOX).map((c) => toNdc(o, aspect, BOX, c))
      for (const [x, y, z] of ndc) {
        expect(Math.abs(x)).toBeLessThanOrEqual(1)
        expect(Math.abs(y)).toBeLessThanOrEqual(1)
        expect(z).toBeGreaterThanOrEqual(0)
        expect(z).toBeLessThanOrEqual(1)
      }
      const span = (a: 0 | 1) =>
        Math.max(...ndc.map((p) => p[a])) - Math.min(...ndc.map((p) => p[a]))
      // The box fills at least 80 % of the axis it is widest along.
      expect(Math.max(span(0), span(1)) / 2).toBeGreaterThanOrEqual(0.8)
    }
  })

  it('pitch is limited', () => {
    const o = defaultOrbit(BOX, ASPECT)
    expect(orbitBy(o, 0, 1e6).pitch).toBe(PITCH_LIMIT)
    expect(orbitBy(o, 0, -1e6).pitch).toBe(-PITCH_LIMIT)
  })

  it('unproject inverts the projection', () => {
    const o = orbitBy(defaultOrbit(BOX, ASPECT), 120, -40)
    for (const c of corners(BOX)) {
      const back = unproject(o, ASPECT, BOX, toNdc(o, ASPECT, BOX, c))
      for (let a = 0; a < 3; a++)
        expect(Math.abs((back[a] ?? 0) - (c[a] ?? 0))).toBeLessThan(1e-6 * 1000)
    }
  })

  it('zoom and pan move the camera as a drag shows', () => {
    const o = defaultOrbit(BOX, ASPECT)
    expect(zoomBy(o, 2).distance).toBeCloseTo(o.distance / 2, 9)
    // A point at the target stays under the pointer after a pan which carries the scene by dx.
    const p = panBy(o, 100, 0, 900)
    const [x0] = toNdc(p, ASPECT, BOX, o.target)
    expect(x0).toBeGreaterThan(0)
    expect(x0 * 450 * ASPECT).toBeCloseTo(100, 1)
  })

  it('orbit round-trips the URL', () => {
    const o: Orbit = { target: [500, 400.4, 37.5], yaw: -0.7, pitch: 0.5, distance: 1234.5 }
    const back = parseOrbit(formatOrbit(o))
    expect(back).toBeDefined()
    expect(back?.yaw).toBeCloseTo(o.yaw, 1)
    expect(back?.pitch).toBeCloseTo(o.pitch, 1)
    expect(back?.distance).toBeCloseTo(o.distance, 1)
    expect(back?.target[1]).toBeCloseTo(400.4, 1)
    expect(parseOrbit('1,2,3')).toBeUndefined()
    expect(parseOrbit(null)).toBeUndefined()
  })
  it('keeps the field of view', () => {
    expect(FOV_Y).toBeCloseTo(Math.PI / 6, 12)
  })
})
