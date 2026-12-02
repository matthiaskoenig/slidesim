// The page of the iso-surfaces' end-to-end test (e2e/iso.spec.ts): the iso pass of
// src/gpu3d/iso-pass.ts on the slicer of a mesh the test gives, fed the nodal values as a panel
// feeds them (`GpuSliceColours.inputs`), its triangles read back, driven through `window.iso`.
import { acquireDevice } from '../../src/gpu/device'
import { IsoPass } from '../../src/gpu3d/iso-pass'
import { GpuSlicer, type GpuSliceColours } from '../../src/slice/gpu-slice'

/** An extraction read back. */
export interface IsoRead {
  /** What `extract` resolved to: the triangles over all levels. */
  triangles: number
  /** The triangles the buffer holds, and its version (grows with the buffer). */
  capacity: number
  version: number
  /** The vertex count of the draw's indirect arguments. */
  drawn: number
  /** Per level: `[3k, 3]` the vertices of its triangles, um (the slicer's centre added). */
  points: number[][]
  /** Per level: `[3k, 3]` the normals of its vertices. */
  normals: number[][]
}

export interface IsoHarness {
  /** The slicer of the mesh and an iso pass of `capacity` triangles at first (default: its own). */
  load(mesh: { vertices: number[]; cells: number[] }, capacity?: number): Promise<void>
  /** The iso-surfaces of `nodal` (NaN: missing) at `levels`, read back. */
  extract(nodal: readonly number[], levels: readonly number[]): Promise<IsoRead>
  /**
   * `extract(first)` and at once `extract(second)`, as two changes of a level in a row: what each
   * resolved to, and the levels and triangles settled.
   */
  overtaken(
    nodal: readonly number[],
    first: readonly number[],
    second: readonly number[],
  ): Promise<{ resolved: number[]; levels: number[]; triangles: number }>
  /** The median time of `runs` extractions, from the call until it resolved, ms. */
  time(nodal: readonly number[], levels: readonly number[], runs: number): Promise<number>
}

declare global {
  interface Window {
    iso: IsoHarness
  }
}

let slicer: GpuSlicer | undefined
let colours: GpuSliceColours | undefined
let pass: IsoPass | undefined

/** The values buffer of `nodal`, as a panel's colours hold it. */
function inputsOf(nodal: readonly number[]): GPUBuffer {
  if (!colours) throw new Error('load a mesh first')
  colours.set('nodal', Float64Array.from(nodal), [0, 1])
  const inputs = colours.inputs
  if (!inputs) throw new Error('no inputs')
  return inputs
}

window.iso = {
  async load(mesh, capacity) {
    pass?.destroy()
    colours?.destroy()
    slicer?.destroy()
    const device = await acquireDevice()
    slicer = new GpuSlicer(
      device,
      Float64Array.from(mesh.vertices),
      Uint32Array.from(mesh.cells),
      [],
    )
    colours = slicer.colours()
    pass = new IsoPass(device, slicer, capacity)
  },
  async extract(nodal, levels) {
    if (!pass || !slicer) throw new Error('load a mesh first')
    const triangles = await pass.extract(inputsOf(nodal), levels)
    const all = await pass.read()
    const points: number[][] = levels.map(() => [])
    const normals: number[][] = levels.map(() => [])
    const { centre } = slicer
    for (let k = 0; k < all.length; k += 8) {
      const level = all[k + 3] ?? NaN
      const p = points[level]
      const n = normals[level]
      if (!p || !n) throw new Error(`a vertex of level ${String(level)}`)
      for (let x = 0; x < 3; x++) {
        p.push((all[k + x] ?? NaN) + (centre[x] ?? NaN))
        n.push(all[k + 4 + x] ?? NaN)
      }
    }
    return {
      triangles,
      capacity: pass.capacity,
      version: pass.version,
      drawn: all.length / 8,
      points,
      normals,
    }
  },
  async overtaken(nodal, first, second) {
    if (!pass) throw new Error('load a mesh first')
    const values = inputsOf(nodal)
    const resolved = await Promise.all([pass.extract(values, first), pass.extract(values, second)])
    return { resolved, levels: [...pass.levels], triangles: pass.triangles }
  },
  async time(nodal, levels, runs) {
    if (!pass) throw new Error('load a mesh first')
    const values = inputsOf(nodal)
    await pass.extract(values, levels)
    const times: number[] = []
    for (let r = 0; r < runs; r++) {
      const start = performance.now()
      await pass.extract(values, levels)
      times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
}
