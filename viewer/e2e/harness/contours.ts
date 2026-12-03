// The page of the pressure lines' end-to-end test (e2e/contours.spec.ts): the lines of
// src/gpu3d/contour-pass.ts on a mesh, its slicer's cut and its boundary surface, of a field and
// levels the test gives, extracted and read back, driven through `window.contours`.
import { acquireDevice, canvasFormat, SAMPLES } from '../../src/gpu/device'
import { surfaceOf } from '../../src/gpu3d/boundary'
import { contourExtractions, PressureLines } from '../../src/gpu3d/contour-pass'
import { Line3dPass } from '../../src/gpu3d/lines3d'
import { releaseSurface, shareSurface } from '../../src/gpu3d/shared-surface'
import { GpuSlicer, planeCentre } from '../../src/slice/gpu-slice'
import { pictureSign, type Axis } from '../../src/slice/plane'
import type { Mesh } from '../../src/source/types'

/** The lines read back, um: the cut's in the plane's axes, the surface's in x, y, z. */
export interface LinesRead {
  /** `[k, 4]` the cut's segments, and `[k, 6]` the surface's. */
  cut: number[]
  surface: number[]
  /** The segments each asked for, and those its buffers hold. */
  asked: { cut: number; surface: number }
  /** The slots of the slice. */
  slots: number
  /** The slice's points, `[4 slots, 2]` in um of the plane's axes, and the tetrahedron of each. */
  points: number[]
  tets: number[]
}

export interface ContoursHarness {
  /** The lines of `pressure` at `levels` on the mesh. */
  load(
    mesh: { vertices: number[]; cells: number[] },
    pressure: readonly number[],
    levels: readonly number[],
  ): Promise<void>
  /**
   * Slices at `x[axis] = position` and extracts the lines of the cut, and of the surface the first
   * time, as a frame does; read back. A second call on the same plane extracts nothing (the slice
   * is the same one): the read shows the lines extracted before.
   */
  slice(axis: Axis, position: number): Promise<LinesRead>
  /** The widest span of the pressure over a tetrahedron, as the GPU found it. */
  widest(): Promise<number | undefined>
  /** The extractions dispatched on the page (`contourExtractions`). */
  extractions(): { surface: number; cut: number }
  /**
   * The widest span of the lines of the same mesh and field on two devices, one after the other:
   * the first destroyed while its read is pending (its lines bound by the worst case), the second
   * reading its own.
   */
  widestOfTwo(
    mesh: { vertices: number[]; cells: number[] },
    pressure: readonly number[],
    levels: readonly number[],
  ): Promise<[number | undefined, number | undefined]>
}

declare global {
  interface Window {
    contours: ContoursHarness
  }
}

let slicer: GpuSlicer | undefined
let lines: PressureLines | undefined
let pass: Line3dPass | undefined
let mesh: Mesh | undefined
let device: GPUDevice | undefined

/** `[k, 2]` points of the picture relative to its centre, in um of the plane's axes. */
function absolute(relative: Float32Array, centre: [number, number], axis: Axis): number[] {
  const sign = pictureSign(axis)
  return Array.from(relative, (v, k) => (k % 2 === 0 ? v + centre[0] : sign * (v + centre[1])))
}

window.contours = {
  async load(plain, pressure, levels) {
    lines?.destroy()
    pass?.destroy()
    if (device && mesh) releaseSurface(device, mesh)
    slicer?.destroy()
    device = await acquireDevice()
    const vertices = Float64Array.from(plain.vertices)
    const cells = Uint32Array.from(plain.cells)
    mesh = {
      dimension: 3,
      vertices,
      cells,
      element: new Uint32Array(cells.length / 4),
      tags: [],
      facets: [],
    }
    slicer = new GpuSlicer(device, vertices, cells, [])
    const cpu = surfaceOf(mesh)
    const gpu = shareSurface(device, mesh, cpu)
    pass = new Line3dPass(device, canvasFormat(), SAMPLES)
    lines = new PressureLines(
      pass,
      slicer,
      mesh,
      { pressure: Float64Array.from(pressure), levels },
      { cpu, gpu },
    )
  },
  async slice(axis, position) {
    if (!slicer || !lines || !device) throw new Error('load a mesh first')
    // as a frame: sliced when the plane is not the one settled
    // as a frame of the cut: once the bound of its lines is back from the GPU
    await lines.bound
    const plane = { axis, position }
    const slots = slicer.isAt(plane) ? slicer.slots : await slicer.sliceTo(plane)
    const encoder = device.createCommandEncoder({ label: 'contours harness' })
    lines.extract(encoder, true)
    device.queue.submit([encoder.finish()])
    const read = await lines.read()
    const cut = await slicer.read()
    const centre = planeCentre(slicer.centre, axis)
    const [cx, cy, cz] = slicer.centre
    return {
      cut: absolute(read.cut, centre, axis),
      surface: Array.from(read.surface, (v, k) => v + ([cx, cy, cz][k % 3] ?? 0)),
      asked: read.asked,
      slots,
      points: absolute(cut.points, centre, axis),
      tets: Array.from(cut.tets),
    }
  },
  extractions() {
    return contourExtractions()
  },
  async widest() {
    if (!lines) throw new Error('load a mesh first')
    return lines.widestSpan()
  },
  async widestOfTwo(plain, pressure, levels) {
    const vertices = Float64Array.from(plain.vertices)
    const cells = Uint32Array.from(plain.cells)
    const field = { pressure: Float64Array.from(pressure), levels }
    const linesOn = (on: GPUDevice) => {
      const cutOnly = new GpuSlicer(on, vertices, cells, [])
      const made = new PressureLines(
        new Line3dPass(on, canvasFormat(), SAMPLES),
        cutOnly,
        { cells },
        field,
      )
      return made
    }
    const lost = await acquireDevice()
    const first = linesOn(lost)
    lost.destroy()
    const second = linesOn(await acquireDevice())
    return [await first.widestSpan(), await second.widestSpan()]
  },
}
