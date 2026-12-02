// The orbit camera of the 3D view (src/gpu3d/orbit.ts): the default view, the limits of a drag,
// the projection and its inverse, and the URL's form.
import { describe, expect, it } from 'vitest'
import {
  FOV_Y,
  corners,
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
    const boxes: Box3[] = [BOX, { min: [0, 0, 0], max: [100000, 100000, 20000] }]
    for (const box of boxes) {
      for (const aspect of [ASPECT, 1, 390 / 700]) {
        const o = defaultOrbit(box, aspect)
        // The pivot of a drag is the centre of the bounds, exactly.
        expect(o.target).toEqual([0, 1, 2].map((a) => ((box.min[a] ?? 0) + (box.max[a] ?? 0)) / 2))
        const ndc = corners(box).map((c) => toNdc(o, aspect, box, c))
        for (const [x, y, z] of ndc) {
          expect(Math.abs(x)).toBeLessThanOrEqual(1)
          expect(Math.abs(y)).toBeLessThanOrEqual(1)
          expect(z).toBeGreaterThanOrEqual(0)
          expect(z).toBeLessThanOrEqual(1)
        }
        const span = (a: 0 | 1) =>
          Math.max(...ndc.map((p) => p[a])) - Math.min(...ndc.map((p) => p[a]))
        // The box fills at least 80 % of the axis which limits it.
        expect(Math.max(span(0), span(1)) / 2).toBeGreaterThanOrEqual(0.8)
      }
    }
  })

  it('a box without extent gives finite matrices', () => {
    const flat: Box3 = { min: [0, 0, 5], max: [1000, 1000, 5] }
    const point: Box3 = { min: [7, 7, 7], max: [7, 7, 7] }
    for (const box of [flat, point]) {
      const o = defaultOrbit(box, ASPECT)
      expect(o.distance).toBeGreaterThan(0)
      for (const m of [viewMatrix(o), projMatrix(o, ASPECT, box)]) {
        expect([...m].every(Number.isFinite)).toBe(true)
      }
      const p = projMatrix(o, ASPECT, box)
      // near < far: the depth of a point nearer than the box is below that of one beyond it.
      expect(p[10]).toBeLessThan(0)
      expect(p[14]).toBeLessThan(0)
    }
  })

  it('pitch is limited', () => {
    const o = defaultOrbit(BOX, ASPECT)
    expect(orbitBy(o, 0, 1e6).pitch).toBe(PITCH_LIMIT)
    expect(orbitBy(o, 0, -1e6).pitch).toBe(-PITCH_LIMIT)
  })

  it('unproject inverts the projection', () => {
    const block: Box3 = { min: [0, 0, 0], max: [100000, 100000, 20000] }
    for (const box of [BOX, block]) {
      const size = Math.max(...[0, 1, 2].map((a) => (box.max[a] ?? 0) - (box.min[a] ?? 0)))
      const o = orbitBy(defaultOrbit(box, ASPECT), 120, -40)
      for (const c of corners(box)) {
        const back = unproject(o, ASPECT, box, toNdc(o, ASPECT, box, c))
        for (let a = 0; a < 3; a++) {
          expect(Math.abs((back[a] ?? 0) - (c[a] ?? 0))).toBeLessThan(1e-6 * size)
        }
      }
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
    const o: Orbit = {
      target: [500.04, 400.41, -37.5],
      yaw: -0.7071,
      pitch: 0.5236,
      distance: 1234.56,
    }
    const back = parseOrbit(formatOrbit(o))
    expect(back).toBeDefined()
    const deg = (r: number) => (r * 180) / Math.PI
    // The format keeps one decimal: half of it at most is lost.
    expect(Math.abs(deg(back?.yaw ?? NaN) - deg(o.yaw))).toBeLessThanOrEqual(0.05 + 1e-9)
    expect(Math.abs(deg(back?.pitch ?? NaN) - deg(o.pitch))).toBeLessThanOrEqual(0.05 + 1e-9)
    expect(Math.abs((back?.distance ?? NaN) - o.distance)).toBeLessThanOrEqual(0.05 + 1e-9)
    for (let a = 0; a < 3; a++) {
      expect(Math.abs((back?.target[a] ?? NaN) - (o.target[a] ?? 0))).toBeLessThanOrEqual(
        0.05 + 1e-9,
      )
    }
    expect(parseOrbit('1,2,3')).toBeUndefined()
    expect(parseOrbit(null)).toBeUndefined()
  })
  it('keeps the field of view', () => {
    expect(FOV_Y).toBeCloseTo(Math.PI / 6, 12)
  })
})
