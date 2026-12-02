// The page of the volume's end-to-end test (e2e/volume.spec.ts): the volume pass of
// src/gpu3d/volume-pass.ts on the slicer of a mesh the test serves (`MESH_URL`), fed the nodal
// values as a panel feeds them (`GpuSliceColours.inputs`), its texture read back, driven through
// `window.volume`.
import { acquireDevice } from '../../src/gpu/device'
import { VolumePass } from '../../src/gpu3d/volume-pass'
import { GpuSlicer, type GpuSliceColours } from '../../src/slice/gpu-slice'

/**
 * Where the page fetches the mesh: `[V, N]` u32, then `[V, 3]` f64 vertices, then `[N, 4]` u32
 * cells (the test serves it, so a mesh of 10^6 tetrahedra need not pass through `evaluate`).
 */
export const MESH_URL = '/volume-mesh.bin'

export interface VolumeHarness {
  /** The slicer of the mesh at `MESH_URL` and a volume pass of `grid`; how long the pass took, ms. */
  load(grid: [number, number, number]): Promise<number>
  /** `nodal` (NaN: missing) resampled, the texture read back (x fastest, missing as stored). */
  resample(nodal: readonly number[]): Promise<number[]>
  /** The median time of `runs` resamplings of `nodal`, from the call until it resolved, ms. */
  time(nodal: readonly number[], runs: number): Promise<number>
}

declare global {
  interface Window {
    volume: VolumeHarness
  }
}

let slicer: GpuSlicer | undefined
let colours: GpuSliceColours | undefined
let pass: VolumePass | undefined

/** The values buffer of `nodal`, as a panel's colours hold it. */
function inputsOf(nodal: readonly number[]): GPUBuffer {
  if (!colours) throw new Error('load a mesh first')
  colours.set('nodal', Float64Array.from(nodal), [0, 1])
  const inputs = colours.inputs
  if (!inputs) throw new Error('no inputs')
  return inputs
}

/** The texture of `pass` read back: `[nx ny nz]`, x fastest. */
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

window.volume = {
  async load(grid) {
    pass?.destroy()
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
    pass = new VolumePass(device, slicer, grid)
    await device.queue.onSubmittedWorkDone()
    return performance.now() - start
  },
  async resample(nodal) {
    if (!pass || !slicer) throw new Error('load a mesh first')
    await pass.resample(inputsOf(nodal))
    return [...(await readTexture(slicer.device, pass.texture))]
  },
  async time(nodal, runs) {
    if (!pass) throw new Error('load a mesh first')
    const values = inputsOf(nodal)
    await pass.resample(values)
    const times: number[] = []
    for (let r = 0; r < runs; r++) {
      const start = performance.now()
      await pass.resample(values)
      times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
}
