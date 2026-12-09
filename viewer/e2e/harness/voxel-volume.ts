// The page of the volume's end-to-end test (e2e/voxel-volume.spec.ts): an atlas with one page table
// on a grid of 128 x 64 x 8 voxels of 1 um, bricks from a field of the position, and a volume pass
// (voxel/gpu/volume-pass.ts) seen from above, orthographically, into an offscreen target, read back.
import { acquireDevice } from '../../src/gpu/device'
import { Atlas, PageTable } from '../../voxel/gpu/atlas'
import { orthoFromAbove } from '../../voxel/gpu/plane'
import { VolumePass } from '../../voxel/gpu/volume-pass'

type Vec3 = [number, number, number]
const DIMS: Vec3 = [128, 64, 8]
const W = 128
const H = 64

export interface VoxelVolumeHarness {
  init(field: 'linear' | 'constant'): Promise<void>
  upload(level: number, brick: Vec3, absent?: boolean): boolean
  /** RGBA bytes per pixel, row 0 at y = 0. */
  colours(options: {
    mode: 'composite' | 'mip'
    opacity: number
    clip?: { min: Vec3; max: Vec3 }
  }): Promise<number[]>
  /** The largest value along each pixel's ray (value mode), row 0 at y = 0. */
  mip(): Promise<number[]>
}

declare global {
  interface Window {
    voxelVolume: VoxelVolumeHarness
  }
}

let device: GPUDevice | undefined
let atlas: Atlas | undefined
let table: PageTable | undefined
let field: (p: Vec3) => number = () => 0

const fields = {
  linear: (p: Vec3) => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2],
  constant: () => 1,
}

async function draw(
  format: GPUTextureFormat,
  bytesPerPixel: number,
  record: (pass: GPURenderPassEncoder) => void,
): Promise<ArrayBuffer> {
  if (!device) throw new Error('init first')
  const texture = device.createTexture({
    size: [W, H],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  })
  const bytesPerRow = Math.ceil((W * bytesPerPixel) / 256) * 256
  const read = device.createBuffer({
    size: bytesPerRow * H,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      { view: texture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
    ],
  })
  record(pass)
  pass.end()
  encoder.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow }, [W, H])
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const rows = new Uint8Array(read.getMappedRange())
  const out = new Uint8Array(W * H * bytesPerPixel)
  for (let r = 0; r < H; r++) {
    out.set(
      rows.subarray(r * bytesPerRow, r * bytesPerRow + W * bytesPerPixel),
      (H - 1 - r) * W * bytesPerPixel,
    )
  }
  read.unmap()
  read.destroy()
  texture.destroy()
  return out.buffer
}

window.voxelVolume = {
  async init(kind) {
    device = await acquireDevice()
    atlas = await Atlas.create(device, 8 * 1024 ** 2)
    field = fields[kind]
    table = new PageTable(device, 'volume', [{ dims: DIMS }], [0, 0, 0], 1)
  },
  upload(level, brick, absent = false) {
    if (!atlas || !table) throw new Error('init first')
    if (absent) return atlas.upload(table, level, brick, 'absent', 0)
    const data = new Float32Array(64 ** 3).fill(NaN)
    for (let z = 0; z < 64; z++)
      for (let y = 0; y < 64; y++)
        for (let x = 0; x < 64; x++) {
          const g: Vec3 = [brick[0] * 64 + x, brick[1] * 64 + y, brick[2] * 64 + z]
          if (g[0] >= DIMS[0] || g[1] >= DIMS[1] || g[2] >= DIMS[2]) continue
          data[(z * 64 + y) * 64 + x] = field([g[0] + 0.5, g[1] + 0.5, g[2] + 0.5])
        }
    return atlas.upload(table, level, brick, data, 0)
  },
  async colours(options) {
    if (!device || !atlas || !table) throw new Error('init first')
    const shown = table
    const pass = new VolumePass(device, atlas, 'rgba8unorm', 'colour')
    const viewProj = orthoFromAbove([0, 0, 0], DIMS, 1)
    const bytes = await draw('rgba8unorm', 4, (p) => {
      pass.draw(p, {
        table: shown,
        viewProj,
        viewport: [W, H],
        finest: 0,
        range: [0, 1],
        log: false,
        colormap: 'grey',
        opacity: options.opacity,
        mode: options.mode,
        ...(options.clip ? { clip: options.clip } : {}),
        moving: false,
      })
    })
    return [...new Uint8Array(bytes)]
  },
  async mip() {
    if (!device || !atlas || !table) throw new Error('init first')
    const shown = table
    const pass = new VolumePass(device, atlas, 'rg32float', 'value')
    const viewProj = orthoFromAbove([0, 0, 0], DIMS, 1)
    const bytes = await draw('rg32float', 8, (p) => {
      pass.draw(p, {
        table: shown,
        viewProj,
        viewport: [W, H],
        finest: 0,
        range: [0, 1],
        log: false,
        colormap: 'grey',
        opacity: 1,
        mode: 'mip',
        moving: false,
      })
    })
    const f = new Float32Array(bytes)
    return Array.from({ length: W * H }, (_, i) => f[2 * i] ?? NaN)
  },
}
