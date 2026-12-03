// The page of the volume's end-to-end test (e2e/volume.spec.ts): a volume grid and its passes
// (src/gpu3d/volume-pass.ts) on the slicer of a mesh the test serves (`MESH_URL`), fed values as
// a panel feeds them (`GpuSliceColours.inputs`), the owners and textures read back, driven
// through `window.volume`.
import { acquireDevice } from '../../src/gpu/device'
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
  /** `nodal` (NaN: missing) resampled by pass `panel`, its texture read back. */
  resample(nodal: readonly number[], panel?: number): Promise<number[]>
  /**
   * Two grids made at the same time on the loaded slicer, of `refused` and of `grid`: what each
   * rejected with, and the texture of a pass on the second (if it was made) with `nodal`.
   */
  together(
    refused: [number, number, number],
    grid: [number, number, number],
    nodal: readonly number[],
  ): Promise<{ errors: (string | undefined)[]; texture: number[] | undefined }>
  /**
   * The loaded grid destroyed: whether its passes are gone, and what a resampling of `nodal` by
   * pass 0 and a new pass rejected with.
   */
  destroyGrid(nodal: readonly number[]): Promise<{ gone: boolean[]; errors: string[] }>
  /** The median time of `runs` resamplings of `nodal`, from the call until it resolved, ms. */
  time(nodal: readonly number[], runs: number): Promise<number>
  /** The shader modules and compute pipelines of the volume made on the page so far. */
  compiled(): number
}

declare global {
  interface Window {
    volume: VolumeHarness
  }
}

// The volume's shader modules and compute pipelines made: wrapped where the browser makes them.
let compiled = 0
for (const name of ['createShaderModule', 'createComputePipeline'] as const) {
  const make = Object.getOwnPropertyDescriptor(GPUDevice.prototype, name)?.value as (
    this: GPUDevice,
    descriptor: { label?: string },
  ) => unknown
  Object.defineProperty(GPUDevice.prototype, name, {
    configurable: true,
    writable: true,
    value(this: GPUDevice, descriptor: { label?: string }) {
      if (descriptor.label?.startsWith('volume')) compiled++
      return make.call(this, descriptor)
    },
  })
}

let slicer: GpuSlicer | undefined
let colours: GpuSliceColours | undefined
let volume: VolumeGrid | undefined
let passes: VolumePass[] = []

/** The values buffer of `nodal`, as a panel's colours hold it. */
function inputsOf(nodal: readonly number[]): GPUBuffer {
  if (!colours) throw new Error('load a mesh first')
  colours.set('nodal', Float64Array.from(nodal), [0, 1])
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
  async resample(nodal, panel = 0) {
    const pass = passOf(panel)
    await pass.resample(inputsOf(nodal))
    return [...(await readTexture(pass.volume.device, pass.texture))]
  },
  async together(refused, grid, nodal) {
    if (!slicer) throw new Error('load a mesh first')
    const { device } = slicer
    const made = await Promise.allSettled([
      VolumeGrid.create(device, slicer, refused),
      VolumeGrid.create(device, slicer, grid),
    ])
    const errors = made.map((m) => (m.status === 'rejected' ? String(m.reason) : undefined))
    const [, other] = made
    const second = other.status === 'fulfilled' ? other.value : undefined
    let texture: number[] | undefined
    if (second) {
      const pass = await VolumePass.create(second)
      await pass.resample(inputsOf(nodal))
      texture = [...(await readTexture(device, pass.texture))]
    }
    for (const m of made) if (m.status === 'fulfilled') m.value.destroy()
    return { errors, texture }
  },
  async destroyGrid(nodal) {
    if (!volume) throw new Error('load a mesh first')
    const grid = volume
    grid.destroy()
    const errors: string[] = []
    const rejected = async (run: () => Promise<unknown>) => {
      try {
        await run()
        errors.push('resolved')
      } catch (error) {
        errors.push(String(error))
      }
    }
    await rejected(() => passOf(0).resample(inputsOf(nodal)))
    await rejected(() => VolumePass.create(grid))
    return { gone: passes.map((p) => p.gone), errors }
  },
  async time(nodal, runs) {
    const pass = passOf(0)
    const inputs = inputsOf(nodal)
    await pass.resample(inputs)
    const times: number[] = []
    for (let r = 0; r < runs; r++) {
      const start = performance.now()
      await pass.resample(inputs)
      times.push(performance.now() - start)
    }
    times.sort((a, b) => a - b)
    return times[Math.floor(runs / 2)] ?? NaN
  },
  compiled() {
    return compiled
  },
}
