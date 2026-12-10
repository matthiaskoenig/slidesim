// The tubes' colours along their bands (src/gpu3d/tubes.ts `TubePass`) on a device of the test's
// own: new colours of the same bands are written alone, the tubes stay (no buffer made again, the
// solids' version as it was); and the pieces' colours of the voxel viewer in an order of the
// test's (voxel/gpu/vessel-pass.ts `pieceColours`).
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { TubePass, VesselState } from '../src/gpu3d/tubes'
import type { Vessels } from '../src/source/types'
import { pieceColours } from '../voxel/gpu/vessel-pass'

const VESSELS: Vessels = {
  start: Float64Array.from([0, 0, 0, 10, 0, 0, 20, 0, 0]),
  end: Float64Array.from([10, 0, 0, 20, 0, 0, 30, 0, 0]),
  radius: Float64Array.from([2, 2, 2]),
  tree: Uint32Array.from([0, 0, 2]),
  trees: ['A', 'P', 'V'],
}

interface Made {
  label: string
}

function fakeDevice() {
  const made: Made[] = []
  const writes: { label: string; data: Uint32Array }[] = []
  const device = {
    createBuffer: (d: { label?: string; size: number }) => {
      const b = { label: d.label ?? '', size: d.size, destroy: () => undefined }
      made.push(b)
      return b
    },
    createBindGroup: () => ({}),
    createBindGroupLayout: () => ({}),
    queue: {
      writeBuffer: (b: Made, _offset: number, data: ArrayBuffer | ArrayBufferView) => {
        const bytes =
          data instanceof ArrayBuffer
            ? data.slice(0)
            : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
        writes.push({ label: b.label, data: new Uint32Array(bytes) })
      },
    },
  }
  return { device: device as unknown as GPUDevice, made, writes }
}

beforeEach(() => {
  vi.stubGlobal('GPUBufferUsage', { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, VERTEX: 32 })
  vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
})
afterEach(() => {
  vi.unstubAllGlobals()
})

describe("the tubes' colours", () => {
  test('new_colours_of_the_same_bands_are_written_alone', () => {
    const { device, made, writes } = fakeDevice()
    const pass = new TubePass(device, 'rgba8unorm', 4)
    const state = new VesselState()
    state.setBox({ min: [0, 0, 0], max: [30, 10, 10] })
    state.setVessels(VESSELS)
    const first = Uint32Array.from([0, 1, 2, 3])
    const at = Float32Array.from([0, 0.5, 0, 0])
    state.bands = { first, at, colour: Uint32Array.from([10, 11, 12, 13]) }
    pass.upload(state, [15, 5, 5])
    const buffers = made.length
    const version = pass.solidsVersion
    // a new time: the same runs, new colours
    const colour = Uint32Array.from([20, 21, 22, 23])
    state.bands = { first, at, colour }
    pass.upload(state, [15, 5, 5])
    expect(made.length).toBe(buffers)
    expect(pass.solidsVersion).toBe(version)
    expect(writes.at(-2)).toEqual({ label: 'tube band colours', data: colour })
    // other bands: the tubes made again
    state.bands = { first, at: Float32Array.from([0, 0.25, 0, 0]), colour }
    pass.upload(state, [15, 5, 5])
    expect(made.length).toBeGreaterThan(buffers)
    expect(pass.solidsVersion).toBeGreaterThan(version)
  })
})

describe("the pieces' colours", () => {
  test('in_an_order_each_is_the_colour_of_its_piece', () => {
    const values = Float32Array.from([0, 5, 10])
    const plain = pieceColours(VESSELS, values, [0, 10], false, 'viridis')
    const order = Uint32Array.from([2, 0, 1, 2])
    const ordered = pieceColours(VESSELS, values, [0, 10], false, 'viridis', order)
    expect(Array.from(ordered)).toEqual([plain[2], plain[0], plain[1], plain[2]])
    // no value: its tree's, in the order too
    const none = pieceColours(VESSELS, undefined, [0, 10], false, 'viridis', order)
    const trees = pieceColours(VESSELS, undefined, [0, 10], false, 'viridis')
    expect(Array.from(none)).toEqual([trees[2], trees[0], trees[1], trees[2]])
  })
})
