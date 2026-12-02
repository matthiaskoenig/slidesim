// The page of the volume's end-to-end test (e2e/volume.spec.ts): a volume grid and its passes
// (src/gpu3d/volume-pass.ts) on the slicer of a mesh the test serves (`MESH_URL`), fed values as
// a panel feeds them (`GpuSliceColours.inputs`), the owners and textures read back, driven
// through `window.volume`.
import { acquireDevice } from '../../src/gpu/device'
import type { VolumeMode } from '../../src/gpu3d/resample'
import { VolumeGrid, VolumePass } from '../../src/gpu3d/volume-pass'
import { GpuSlicer, type GpuSliceColours } from '../../src/slice/gpu-slice'

/**
 * Where the page fetches the mesh: `[V, N]` u32, then `[V, 3]` f64 vertices, then `[N, 4]` u32
 * cells (the test serves it, so a mesh of 10^6 tetrahedra need not pass through `evaluate`).
 */
export const MESH_URL = '/volume-mesh.bin'

export interface VolumeHarness {
  /**
   * The slicer of the mesh at `MESH_URL`, a volume grid of `grid` and `panels` passes on it (each
   * read before any resampling); how long the grid took, ms.
   */
  load(grid: [number, number, number], panels?: number): Promise<number>
  /** A grid of `grid` on the loaded slicer, made and freed: the error it was refused with. */
  refused(grid: [number, number, number]): Promise<string | undefined>
  /** The voxels' tetrahedra read back (-1: none). */
  owners(): Promise<number[]>
  /** Pass `panel`'s texture as it is (x fastest, missing as stored). */
  texture(panel?: number): Promise<number[]>
  /** `values` (NaN: missing) of `mode` resampled by pass `panel`, its texture read back. */
  resample(values: readonly number[], mode?: VolumeMode, panel?: number): Promise<number[]>
  /** The median time of `runs` resamplings of `values`, from the call until it resolved, ms. */
  time(values: readonly number[], runs: number, mode?: VolumeMode): Promise<number>
}

declare global {
  interface Window {
    volume: VolumeHarness
  }
}

let slicer: GpuSlicer | undefined
let colours: GpuSliceColours | undefined
let volume: VolumeGrid | undefined
let passes: VolumePass[] = []

/** The values buffer of `values`, as a panel's colours hold it. */
function inputsOf(values: readonly number[], mode: VolumeMode): GPUBuffer {
  if (!colours) throw new Error('load a mesh first')
  colours.set(mode, Float64Array.from(values), [0, 1])
  const inputs = colours.inputs
  if (!inputs) throw new Error('no inputs')
  return inputs
}

/** `texture` read back: `[nx ny nz]`, x fastest. */
async function readTexture(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
  const [nx, ny, nz] = [texture.width, texture.height, texture.depthOrArrayLayers]
  const bytesPerRow = Math.ceil((4 * nx) / 256) * 256
  const buffer = device.createBuffer({
    label: 'volume read',
    size: bytesPerRow * ny * nz,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  const encoder = device.createCommandEncoder({ label: 'volume read' })
  encoder.copyTextureToBuffer(
    { texture },
    { buffer, bytesPerRow, rowsPerImage: ny },
    { width: nx, height: ny, depthOrArrayLayers: nz },
  )
  device.queue.submit([encoder.finish()])
  await buffer.mapAsync(GPUMapMode.READ)
  const rows = new Float32Array(buffer.getMappedRange())
  const out = new Float32Array(nx * ny * nz)
  const stride = bytesPerRow / 4
  for (let r = 0; r < ny * nz; r++) {
    out.set(rows.subarray(r * stride, r * stride + nx), r * nx)
  }
  buffer.unmap()
  buffer.destroy()
  return out
}

function passOf(panel: number): VolumePass {
  const pass = passes[panel]
  if (!pass || !slicer) throw new Error(`no pass ${String(panel)}`)
  return pass
}

window.volume = {
  async load(grid, panels = 1) {
    for (const pass of passes) pass.destroy()
    volume?.destroy()
    colours?.destroy()
    slicer?.destroy()
    const device = await acquireDevice()
    const bytes = await (await fetch(MESH_URL)).arrayBuffer()
    const [V = 0, N = 0] = new Uint32Array(bytes, 0, 2)
    const vertices = new Float64Array(bytes, 8, 3 * V)
    const cells = new Uint32Array(bytes, 8 + 24 * V, 4 * N)
    slicer = new GpuSlicer(device, vertices, cells, [])
    colours = slicer.colours()
    const start = performance.now()
    volume = await VolumeGrid.create(device, slicer, grid)
    await device.queue.onSubmittedWorkDone()
    const took = performance.now() - start
    const made = volume
    passes = await Promise.all(Array.from({ length: panels }, () => VolumePass.create(made)))
    return took
  },
  async refused(grid) {
    if (!slicer) throw new Error('load a mesh first')
    try {
      const made = await VolumeGrid.create(slicer.device, slicer, grid)
      made.destroy()
      return undefined
    } catch (error) {
      return String(error)
    }
  },
  async owners() {
    if (!volume) throw new Error('load a mesh first')
    return [...(await volume.readOwners())]
  },
  async texture(panel = 0) {
    const pass = passOf(panel)
    return [...(await readTexture(pass.volume.device, pass.texture))]
  },
  async resample(values, mode = 'nodal', panel = 0) {
    const pass = passOf(panel)
    await pass.resample(inputsOf(values, mode), mode)
    return [...(await readTexture(pass.volume.device, pass.texture))]
  },
  async time(values, runs, mode = 'nodal') {
    const pass = passOf(0)
    const inputs = inputsOf(values, mode)
    await pass.resample(inputs, mode)
    const times: number[] = []
    for (let r = 0; r < runs; r++) {
      const start = performance.now()
      await pass.resample(inputs, mode)
      times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
}
