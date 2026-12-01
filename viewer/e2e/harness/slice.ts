// The page of the GPU slicer's end-to-end test (e2e/gpu-slice.spec.ts): the slicer of
// src/slice/gpu-slice.ts on a mesh the test gives, its slices read back, driven through
// `window.slicer`.
import { acquireDevice } from '../../src/gpu/device'
import { GpuSlicer, planeCentre, type GpuSliceColours } from '../../src/slice/gpu-slice'
import type { Axis } from '../../src/slice/plane'
import type { FacetTag } from '../../src/source/types'

/** A slice read back, in um of the plane (the plane's centre added). */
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

/** `[k, 2]` points relative to the plane's centre, in um of the plane. */
function absolute(relative: Float32Array, centre: [number, number]): number[] {
  return Array.from(relative, (v, k) => v + (centre[k % 2] ?? 0))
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
      if (outline) outlines[name] = absolute(await s.readSegments(outline), centre)
    }
    return {
      slots,
      capacity: s.capacity,
      fitted,
      points: absolute(read.points, centre),
      values: Array.from(read.values),
      cellValues: Array.from(cellRead.values.subarray(0, 2 * read.slots)),
      tets: Array.from(read.tets),
      edges: absolute(await s.readSegments(s.edges), centre),
      outlines,
    }
  },
}
