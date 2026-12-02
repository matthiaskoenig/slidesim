// The orbit camera of the 3D view (src/gpu3d/orbit.ts): the default view, the limits of a drag,
// the projection and its inverse, and the URL's form; and the orbit the panels share
// (src/ui/orbit-link.ts).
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
  project,
  projMatrix,
  unproject,
  viewMatrix,
  zoomBy,
  type Orbit,
} from '../src/gpu3d/orbit'
import type { Box3 } from '../src/slice/plane'
import { OrbitLink } from '../src/ui/orbit-link'
import { keptBox, type Side } from '../src/ui/view3d'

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

describe('project', () => {
  it('is the projection of the matrices, in f64', () => {
    const block: Box3 = { min: [0, 0, 0], max: [100000, 100000, 20000] }
    for (const box of [BOX, block]) {
      const o = orbitBy(defaultOrbit(box, ASPECT), -70, 25)
      for (const c of corners(box)) {
        const [x, y] = toNdc(o, ASPECT, box, c)
        const p = project(o, ASPECT, c)
        expect(p).toBeDefined()
        expect(p?.[0]).toBeCloseTo(x, 5)
        expect(p?.[1]).toBeCloseTo(y, 5)
        // the depth along the view: unproject of the point's ndc lies at it
        const back = unproject(o, ASPECT, box, toNdc(o, ASPECT, box, c))
        const e = [0, 1, 2].map((a) => (back[a] ?? 0) - (c[a] ?? 0))
        expect(Math.hypot(...e)).toBeLessThan(1e-6 * 100000)
        expect(p?.[2]).toBeGreaterThan(0)
      }
    }
  })

  it('is undefined behind the eye', () => {
    const o = defaultOrbit(BOX, ASPECT)
    // the target is at the centre of the picture, at the orbit's distance
    const [x, y, depth] = project(o, ASPECT, o.target) ?? []
    expect(x).toBeCloseTo(0, 9)
    expect(y).toBeCloseTo(0, 9)
    expect(depth).toBeCloseTo(o.distance, 6)
    // beyond the eye, on the far side of it from the target
    expect(project(o, ASPECT, toEyeSide(o, 10))).toBeUndefined()
  })
})

/** A point on the line from the target through the eye, `k` distances from the target. */
function toEyeSide(o: Orbit, k: number): [number, number, number] {
  const [cy, sy, cp, sp] = [Math.cos(o.yaw), Math.sin(o.yaw), Math.cos(o.pitch), Math.sin(o.pitch)]
  const back = [cp * cy, cp * sy, sp]
  return [0, 1, 2].map((a) => (o.target[a] ?? 0) + (back[a] ?? 0) * o.distance * k) as [
    number,
    number,
    number,
  ]
}

describe('the orbit the panels share', () => {
  it('fits the panels until a move, and after a reset', () => {
    const link = new OrbitLink(() => BOX)
    const heard: [Orbit, object | undefined][] = []
    link.on((o, from) => heard.push([o, from]))
    expect(link.current).toBeUndefined()
    expect(link.fitted).toBe(true)
    const a = {}
    link.resize(ASPECT, a)
    expect(link.current).toEqual(defaultOrbit(BOX, ASPECT))
    expect(heard).toEqual([[defaultOrbit(BOX, ASPECT), a]])
    // the same aspect again: nothing
    link.resize(ASPECT, {})
    expect(heard).toHaveLength(1)
    // a fitted view fits another aspect
    link.resize(1, a)
    expect(link.current).toEqual(defaultOrbit(BOX, 1))
    // a move: no longer fitted, the others hear it from its canvas
    const moved = orbitBy(defaultOrbit(BOX, 1), 50, 10)
    link.set(moved, a)
    expect(link.fitted).toBe(false)
    expect(heard.at(-1)).toEqual([moved, a])
    link.resize(ASPECT, a)
    expect(link.current).toEqual(moved)
    // a reset: the default at the panels' aspect, from nobody
    link.reset()
    expect(link.fitted).toBe(true)
    expect(heard.at(-1)).toEqual([defaultOrbit(BOX, ASPECT), undefined])
  })

  it('keeps a copy of what it is given', () => {
    const start: Orbit = { target: [1, 2, 3], yaw: 0.5, pitch: 0.25, distance: 900 }
    const link = new OrbitLink(() => BOX, start)
    expect(link.fitted).toBe(false)
    start.target[0] = 99
    expect(link.current?.target).toEqual([1, 2, 3])
    // a canvas's aspect does not move a view that was moved
    link.resize(ASPECT)
    expect(link.current?.target).toEqual([1, 2, 3])
    const off = link.on(() => {
      throw new Error('removed')
    })
    off()
    link.set({ ...start, target: [4, 5, 6] })
    expect(link.current?.target).toEqual([4, 5, 6])
  })

  it('a reset before any canvas waits for one', () => {
    const link = new OrbitLink(() => BOX, {
      target: [1, 2, 3],
      yaw: 0.5,
      pitch: 0.25,
      distance: 900,
    })
    link.reset()
    expect(link.current).toBeUndefined()
    link.resize(ASPECT)
    expect(link.current).toEqual(defaultOrbit(BOX, ASPECT))
  })
})

describe('the default view of the part the clip keeps', () => {
  it('fits the kept half, its centre the pivot', () => {
    const shapes: Box3[] = [
      { min: [0, 0, 0], max: [600, 600, 75] },
      { min: [0, 0, 0], max: [100000, 100000, 20000] },
      { min: [0, 0, 0], max: [600, 600, 600] },
    ]
    for (const box of shapes) {
      for (const side of ['below', 'above'] as Side[]) {
        for (const aspect of [1.9, ASPECT, 1, 0.6]) {
          const plane = { axis: 2 as const, position: box.max[2] / 2 }
          const kept = keptBox(box, plane, true, side)
          const link = new OrbitLink(() => kept)
          link.resize(aspect)
          const o = link.current
          expect(o).toEqual(defaultOrbit(kept, aspect))
          const z = side === 'below' ? box.max[2] / 4 : (3 * box.max[2]) / 4
          expect(o?.target).toEqual([box.max[0] / 2, box.max[1] / 2, z])
          // the kept part fills at least 80 % of the axis it limits
          const ndc = corners(kept).map((c) =>
            toNdc(o ?? defaultOrbit(kept, aspect), aspect, kept, c),
          )
          const span = (a: 0 | 1) =>
            Math.max(...ndc.map((p) => p[a])) - Math.min(...ndc.map((p) => p[a]))
          expect(Math.max(span(0), span(1)) / 2).toBeGreaterThanOrEqual(0.8)
        }
      }
    }
  })

  it('a clip moved later fits at the next reset, not before', () => {
    const box: Box3 = { min: [0, 0, 0], max: [600, 600, 600] }
    let plane = { axis: 2 as const, position: 300 }
    const link = new OrbitLink(() => keptBox(box, plane, true, 'below'))
    link.resize(ASPECT)
    const first = link.current
    plane = { axis: 2, position: 100 }
    expect(link.current).toEqual(first)
    link.reset()
    expect(link.current).toEqual(defaultOrbit(keptBox(box, plane, true, 'below'), ASPECT))
    expect(link.current?.target[2]).toBe(50)
  })

  it('the clip off keeps the whole box', () => {
    const box: Box3 = { min: [-5, 0, 10], max: [5, 20, 30] }
    expect(keptBox(box, { axis: 0, position: 1 }, false, 'below')).toEqual(box)
    expect(keptBox(box, { axis: 0, position: 1 }, true, 'above')).toEqual({
      min: [1, 0, 10],
      max: [5, 20, 30],
    })
    // a plane outside the box keeps a part of no extent at its bound
    expect(keptBox(box, { axis: 1, position: -9 }, true, 'below').max[1]).toBe(0)
  })
})

describe('a default view left as it is', () => {
  it('unfit keeps the orbit through a resize and a later fit', () => {
    const box: Box3 = { min: [0, 0, 0], max: [600, 600, 600] }
    let plane = { axis: 2 as const, position: 300 }
    const link = new OrbitLink(() => keptBox(box, plane, true, 'below'))
    // nothing shown yet: nothing to keep
    link.unfit()
    expect(link.fitted).toBe(true)
    link.resize(ASPECT)
    const shown = link.current
    plane = { axis: 2, position: 100 }
    link.unfit()
    expect(link.fitted).toBe(false)
    link.resize(1)
    expect(link.current).toEqual(shown)
    link.reset()
    expect(link.current).toEqual(defaultOrbit(keptBox(box, plane, true, 'below'), 1))
  })
})
