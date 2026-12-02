// The page of the GPU slicer's end-to-end test (e2e/gpu-slice.spec.ts): the slicer of
// src/slice/gpu-slice.ts on a mesh the test gives, its slices read back, driven through
// `window.slicer`.
import { acquireDevice } from '../../src/gpu/device'
import { GpuSlicer, planeCentre, type GpuSliceColours } from '../../src/slice/gpu-slice'
import { pictureSign, type Axis } from '../../src/slice/plane'
import type { FacetTag } from '../../src/source/types'

/**
 * A slice read back, in um of the plane's axes (`planeAxes`; the GPU's points are those of the
 * picture relative to its centre: here the centre added and z, upwards in the picture, back).
 */
export interface SliceRead {
  /** The slots the slice asked for (`sliceTo`) and those the buffers hold. */
  slots: number
  capacity: number
  /** Whether `fit()` after the slice settled found it fitted. */
  fitted: boolean
  /** `[4 slots, 2]` the points; `[4 slots]` the nodal values gathered (range [0, 1]). */
  points: number[]
  values: number[]
  /** `[2 slots]` the cell values gathered per triangle. */
  cellValues: number[]
  tets: number[]
  /** `[k, 4]` the edges of the cut and the cut of each facet tag. */
  edges: number[]
  /** `[k, 2]` the smaller and the larger size of each edge's cuts (4 area / perimeter, um). */
  edgeSizes: number[]
  outlines: Record<string, number[]>
}

export interface SlicerHarness {
  /** A slicer of the mesh, of `capacity` slots at first (default: its estimate). */
  load(
    mesh: { vertices: number[]; cells: number[]; facets: { name: string; vertices: number[] }[] },
    capacity?: number,
  ): Promise<void>
  /** Slices at `x[axis] = position`, coloured by `nodal` and `cells`, read back. */
  slice(axis: Axis, position: number, nodal: number[], cells: number[]): Promise<SliceRead>
  /**
   * `sliceTo` of the same plane twice, from two callers (two equal objects, as two panels ask):
   * the slices dispatched.
   */
  twice(axis: Axis, position: number): Promise<number>
  /**
   * `sliceTo(first)` and at once `sliceTo(second)`, as a drag does: the planes drawable when the
   * slicer told its listeners (the first, fitted, while the second waits), and the one settled.
   */
  overtaken(
    axis: Axis,
    first: number,
    second: number,
  ): Promise<{ told: (number | undefined)[]; settled: number | undefined }>
}

declare global {
  interface Window {
    slicer: SlicerHarness
  }
}

let slicer: GpuSlicer | undefined
let nodalColours: GpuSliceColours | undefined
let cellColours: GpuSliceColours | undefined
/** The facet tags of the mesh. */
let names: string[] = []

/** `[k, 2]` points of the picture relative to its centre, in um of the plane's axes. */
function absolute(relative: Float32Array, centre: [number, number], axis: Axis): number[] {
  const sign = pictureSign(axis)
  return Array.from(relative, (v, k) => (k % 2 === 0 ? v + centre[0] : sign * (v + centre[1])))
}

window.slicer = {
  async load(mesh, capacity) {
    nodalColours?.destroy()
    cellColours?.destroy()
    slicer?.destroy()
    const device = await acquireDevice()
    names = mesh.facets.map((f) => f.name)
    const facets: FacetTag[] = mesh.facets.map((f) => ({
      name: f.name,
      vertices: Uint32Array.from(f.vertices),
    }))
    slicer = new GpuSlicer(
      device,
      Float64Array.from(mesh.vertices),
      Uint32Array.from(mesh.cells),
      facets,
      capacity,
    )
    nodalColours = slicer.colours()
    cellColours = slicer.colours()
  },
  async slice(axis, position, nodal, cells) {
    if (!slicer || !nodalColours || !cellColours) throw new Error('load a mesh first')
    const s = slicer
    nodalColours.set('nodal', Float64Array.from(nodal), [0, 1])
    cellColours.set('cells', Float64Array.from(cells), [0, 1])
    const slots = await s.sliceTo({ axis, position })
    const fitted = await s.fit()
    nodalColours.gather()
    cellColours.gather()
    const read = await s.read(nodalColours)
    const cellRead = await s.read(cellColours)
    const centre = planeCentre(s.centre, axis)
    const outlines: Record<string, number[]> = {}
    for (const name of names) {
      const outline = s.outline(name)
      if (outline) outlines[name] = absolute(await s.readSegments(outline), centre, axis)
    }
    return {
      slots,
      capacity: s.capacity,
      fitted,
      points: absolute(read.points, centre, axis),
      values: Array.from(read.values),
      cellValues: Array.from(cellRead.values.subarray(0, 2 * read.slots)),
      tets: Array.from(read.tets),
      edges: absolute(await s.readSegments(s.edges), centre, axis),
      edgeSizes: Array.from(await s.readEdgeSizes()),
      outlines,
    }
  },
  async twice(axis, position) {
    if (!slicer) throw new Error('load a mesh first')
    const before = slicer.generation
    await Promise.all([slicer.sliceTo({ axis, position }), slicer.sliceTo({ axis, position })])
    return slicer.generation - before
  },
  async overtaken(axis, first, second) {
    const s = slicer
    if (!s) throw new Error('load a mesh first')
    const told: (number | undefined)[] = []
    const off = s.onSettled(() => told.push(s.drawable()?.position))
    const a = s.sliceTo({ axis, position: first })
    const b = s.sliceTo({ axis, position: second })
    await Promise.all([a, b])
    off()
    return { told, settled: s.drawable()?.position }
  },
}
