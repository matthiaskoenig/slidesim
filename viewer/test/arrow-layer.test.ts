// The requests of the flow arrows of a 3D renderer (src/gpu3d/arrow-layer.ts) on a field of the
// worker made here by hand: a request answered after the flow changed (a stale one) leaves the
// request of the new flow alone.
import { describe, expect, test, vi } from 'vitest'
import type { ArrowFeet } from '../src/gpu3d/arrows'
import type { Mesh } from '../src/source/types'

/** The requests of the feet made, each with how to answer it. */
const feetAsked: { resolve: (feet: ArrowFeet) => void }[] = []

vi.mock('../src/gpu3d/arrow-field', () => ({
  shareArrowField: () => ({
    reference: () => Promise.resolve(1),
    feet: () =>
      new Promise<ArrowFeet>((resolve) => {
        feetAsked.push({ resolve })
      }),
  }),
  releaseArrowField: () => undefined,
}))

const { ArrowLayer } = await import('../src/gpu3d/arrow-layer')

/** One tetrahedron in the box `[0, 10]^3`. */
const MESH: Mesh = {
  dimension: 3,
  vertices: Float64Array.of(0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10),
  cells: Uint32Array.of(0, 1, 2, 3),
  element: new Uint32Array(1),
  tags: [],
  facets: [],
}
const BOX = { min: [0, 0, 0], max: [10, 10, 10] } as const
const PLANE = { axis: 2, position: 5 } as const
const FEET: ArrowFeet = { spacing: 10, data: new Float64Array(), counts: new Uint32Array(25) }

/** Lets the promises answered so far run their handlers. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 0))

describe('the requests of the flow arrows', () => {
  test('a stale answer does not forget the request of the new flow', async () => {
    feetAsked.length = 0
    const layer = new ArrowLayer(
      () => undefined,
      () => undefined,
    )
    layer.setMesh(MESH, { min: [...BOX.min], max: [...BOX.max] })
    layer.setVelocity(Float64Array.of(1, 0, 0))
    layer.setOn(true)
    const settle = () => layer.settle('cutaway', true, PLANE)
    // the reference speed, then the feet of the plane
    expect(settle()).toBe(false)
    await settled()
    expect(settle()).toBe(false)
    expect(feetAsked).toHaveLength(1)
    // another flow: its reference speed, then its feet of the same plane
    layer.setVelocity(Float64Array.of(0, 1, 0))
    expect(settle()).toBe(false)
    await settled()
    expect(settle()).toBe(false)
    expect(feetAsked).toHaveLength(2)
    // the old flow's answer arrives: the new request still stands, not asked again
    feetAsked[0]?.resolve(FEET)
    await settled()
    expect(settle()).toBe(false)
    expect(feetAsked).toHaveLength(2)
    // the new answer: had
    feetAsked[1]?.resolve(FEET)
    await settled()
    expect(settle()).toBe(true)
    expect(feetAsked).toHaveLength(2)
  })
})
