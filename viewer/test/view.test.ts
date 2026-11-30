import { describe, expect, test } from 'vitest'
import { View } from '../src/gpu/view'

/** A view of a scene in the slide frame (about 3e4 um from the origin), 800 x 600 CSS px. */
function slideView(dpr: number): View {
  const view = new View()
  view.setBounds({ min: [30_000, 20_000], max: [30_800, 20_400] })
  view.setSize({ width: 800, height: 600, dpr })
  view.fit()
  return view
}

describe('view', () => {
  for (const dpr of [1, 2]) {
    test(`view_round_trips at dpr ${String(dpr)}`, () => {
      const view = slideView(dpr)
      view.zoomAt([123.25, 456.5], 3.7)
      view.panBy(-41.5, 17.25)
      view.zoomAt([700, 20], 0.6)
      for (const px of [
        [0, 0],
        [800, 600],
        [123.25, 456.5],
        [400.5, 299.75],
      ] as const) {
        const um = view.toUm(px)
        const back = view.toPx(um)
        expect(back[0]).toBeCloseTo(px[0], 9)
        expect(back[1]).toBeCloseTo(px[1], 9)
        // the transform of the GPU (clip space of vertices relative to the scene centre) puts the
        // point on the same device pixel
        const [cx, cy] = view.toClip(um)
        expect(((cx + 1) / 2) * 800 * dpr).toBeCloseTo(px[0] * dpr, 3)
        expect(((1 - cy) / 2) * 600 * dpr).toBeCloseTo(px[1] * dpr, 3)
      }
    })
  }

  test('view_uniforms_keep_f32_precision_at_slide_magnitudes', () => {
    const view = slideView(2)
    // zoomed in to a fine triangle: 1 um over 400 CSS px
    view.zoomAt([400, 300], 400 / view.scale)
    const um: [number, number] = [30_400.123, 20_200.456]
    const relative = Float32Array.from([um[0] - view.origin[0], um[1] - view.origin[1]])
    const u = view.uniforms()
    const clipX = (Math.fround(relative[0] ?? 0) - (u[2] ?? 0)) * (u[0] ?? 0)
    const exact = view.toClip(um)[0]
    // within a twentieth of a device pixel (clip [-1, 1] spans 1600 device px at dpr 2); in
    // absolute f32 coordinates the error would be about 1.6 device px
    expect(Math.abs(clipX - exact)).toBeLessThan((0.05 * 2) / 1600)
  })

  test('recentre_keeps_f32_precision_far_from_the_scene_centre', () => {
    // a slide-wide scene, 3e4 x 2e4 um: zoomed all the way in at a corner, dpr 2
    const view = new View()
    view.setBounds({ min: [0, 0], max: [30_000, 20_000] })
    view.setSize({ width: 800, height: 600, dpr: 2 })
    const corner: [number, number] = [123.4567, 19_876.5432]
    view.lookAt(corner, View.MAX_SCALE)
    expect(view.toPx(corner)).toEqual([400, 300])
    // device px of the GPU's transform (the vertex relative to the origin in f32, less the
    // offset in f32) against f64, at a point 100 CSS px from the view's centre
    const um: [number, number] = [corner[0] + 0.2 + 1e-7, corner[1] - 0.1 + 3e-7]
    const error = () => {
      const u = view.uniforms()
      const x = (Math.fround(um[0] - view.origin[0]) - (u[2] ?? 0)) * (u[0] ?? 0)
      const y = (Math.fround(um[1] - view.origin[1]) - (u[3] ?? 0)) * (u[1] ?? 0)
      const [ex, ey] = view.toClip(um)
      return Math.max(Math.abs(x - ex) * 800, Math.abs(y - ey) * 600)
    }
    // relative to the scene's centre, about 1.5e4 um away: up to about a device px off
    expect(error()).toBeGreaterThan(0.1)
    expect(view.recentre()).toBe(true)
    expect(view.origin).toEqual(corner)
    expect(error()).toBeLessThan(1e-3)
    // near the new origin it stays
    expect(view.recentre()).toBe(false)
    // fitted again: centred on the scene, not on the moved origin; that far out it needs none
    view.fit()
    expect(view.toPx([15_000, 10_000])).toEqual([400, 300])
    expect(view.recentre()).toBe(false)
  })

  test('fit_frames_the_mesh', () => {
    const view = slideView(1)
    // the scene is 2:1 and the canvas 4:3, so the width limits: it spans the canvas less the
    // margin, centred in height
    const [x0, y0] = view.toPx([30_000, 20_000])
    const [x1, y1] = view.toPx([30_800, 20_400])
    expect(x0).toBeCloseTo(View.MARGIN, 9)
    expect(x1).toBeCloseTo(800 - View.MARGIN, 9)
    expect((y0 + y1) / 2).toBeCloseTo(300, 9)
    expect(y1 - y0).toBeCloseTo((800 - 2 * View.MARGIN) / 2, 9)
    // y grows downwards, as in the slide frame (um = level-0 pixel index times the pixel size)
    expect(y1).toBeGreaterThan(y0)

    // a tall canvas: the height limits
    view.setSize({ width: 300, height: 900, dpr: 1 })
    view.fit()
    const [a0, b0] = view.toPx([30_000, 20_000])
    const [a1, b1] = view.toPx([30_800, 20_400])
    expect(a0).toBeCloseTo(View.MARGIN, 9)
    expect(a1).toBeCloseTo(300 - View.MARGIN, 9)
    expect((b0 + b1) / 2).toBeCloseTo(450, 9)
  })

  test('a fitted view stays fitted on resize, a moved one keeps its centre and scale', () => {
    const view = slideView(1)
    view.setSize({ width: 400, height: 600, dpr: 1 })
    expect(view.toPx([30_000, 20_000])[0]).toBeCloseTo(View.MARGIN, 9)
    view.panBy(10, 0)
    const scale = view.scale
    const centre = view.toUm([200, 300])
    view.setSize({ width: 1000, height: 600, dpr: 2 })
    expect(view.scale).toBe(scale)
    const now = view.toUm([500, 300])
    expect(now[0]).toBeCloseTo(centre[0], 9)
    expect(now[1]).toBeCloseTo(centre[1], 9)
  })

  test('zoom keeps the point under the cursor and pan moves with the pointer', () => {
    const view = slideView(1)
    const px: [number, number] = [612.5, 101.25]
    const before = view.toUm(px)
    view.zoomAt(px, 2.5)
    const after = view.toUm(px)
    expect(after[0]).toBeCloseTo(before[0], 9)
    expect(after[1]).toBeCloseTo(before[1], 9)

    const um = view.toUm([300, 300])
    view.panBy(25, -10)
    const moved = view.toPx(um)
    expect(moved[0]).toBeCloseTo(325, 9)
    expect(moved[1]).toBeCloseTo(290, 9)
  })

  test('zoom and pan are bounded: the scene stays in view', () => {
    const view = slideView(1)
    const fit = view.scale
    view.zoomAt([400, 300], 1e-6)
    expect(view.scale).toBeCloseTo(fit * View.MIN_ZOOM, 12)
    view.zoomAt([400, 300], 1e12)
    expect(view.scale).toBe(View.MAX_SCALE)
    view.fit()
    view.panBy(1e7, -1e7)
    // the centre of the canvas stays within the scene
    const [x, y] = view.toUm([400, 300])
    expect(x).toBeCloseTo(30_000, 6)
    expect(y).toBeCloseTo(20_400, 6)
  })

  test('view_camera_is_shared_between_views', () => {
    const a = slideView(1)
    const b = slideView(2)
    // a fitted camera: each view fits its own canvas
    b.setSize({ width: 600, height: 600, dpr: 2 })
    expect(a.getCamera().fitted).toBe(true)
    b.setCamera(a.getCamera())
    const fitB = b.scale
    b.setSize({ width: 300, height: 600, dpr: 2 })
    expect(b.scale).toBeLessThan(fitB)

    // a moved one: the same point at each canvas's centre, at the same scale
    a.zoomAt([123.25, 456.5], 3.7)
    a.panBy(-41.5, 17.25)
    const camera = a.getCamera()
    expect(camera.fitted).toBe(false)
    b.setSize({ width: 800, height: 600, dpr: 2 })
    b.setCamera(camera)
    expect(b.getCamera()).toEqual(camera)
    for (const px of [
      [0, 0],
      [400, 300],
      [700.5, 20.25],
    ] as const) {
      const [x, y] = b.toPx(a.toUm(px))
      expect(x).toBeCloseTo(px[0], 9)
      expect(y).toBeCloseTo(px[1], 9)
    }
    // the camera is a copy: moving a does not move b
    a.panBy(10, 10)
    expect(b.getCamera()).toEqual(camera)
    // a resize keeps a moved camera
    b.setSize({ width: 400, height: 300, dpr: 2 })
    expect(b.getCamera()).toEqual(camera)
    // fitted again
    a.fit()
    b.setCamera(a.getCamera())
    expect(b.getCamera().fitted).toBe(true)
  })
})
