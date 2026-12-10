// The page of the volume's end-to-end test (e2e/voxel-volume.spec.ts): an atlas with one page table
// on a grid of 128 x 64 x 8 voxels of 1 um, bricks from a field of the position, and a volume pass
// (voxel/gpu/volume-pass.ts) seen from above, orthographically, into an offscreen target, read back;
// and a vessel's tube (voxel/gpu/vessel-tubes.ts) in it, seen from above in perspective, the volume
// drawn over it in its multisampled target with its depth, as the viewer's volume view draws them;
// and a tube halfway down a deep grid (`throughVolume`), the volume at a given extinction over it.
import { acquireDevice } from '../../src/gpu/device'
import { PITCH_LIMIT, projMatrix, viewMatrix, type Orbit } from '../../src/gpu3d/orbit'
import type { Box3 } from '../../src/slice/plane'
import { Atlas, PageTable } from '../../voxel/gpu/atlas'
import { ISO_DEPTH, ISO_SAMPLES } from '../../voxel/gpu/iso-pass'
import { multiply, orthoFromAbove } from '../../voxel/gpu/plane'
import { VesselTubes } from '../../voxel/gpu/vessel-tubes'
import { VolumePass } from '../../voxel/gpu/volume-pass'

type Vec3 = [number, number, number]
const DIMS: Vec3 = [128, 64, 8]
/** The extinction per um of an opacity `a` per voxel of the grid's 1 um. */
const extinctionOf = (a: number): number => -Math.log(1 - a)
const W = 128
const H = 64

export interface VoxelVolumeHarness {
  init(field: 'linear' | 'constant'): Promise<void>
  upload(level: number, brick: Vec3, absent?: boolean): boolean
  /** RGBA bytes per pixel, row 0 at y = 0. */
  colours(options: {
    mode: 'composite' | 'mip'
    /** The opacity of a voxel (1 um) of path at the top of the range. */
    opacity: number
    clip?: { min: Vec3; max: Vec3 }
  }): Promise<number[]>
  /** The largest value along each pixel's ray (value mode), row 0 at y = 0. */
  mip(): Promise<number[]>
  /**
   * RGBA bytes of a short tube of tree A (radius 2 um, from (62, 32, 8) to (66, 32, 8) um: on the grid's top, which cuts its upper half) seen
   * from straight above, 40 um above the grid's middle, in the middle of the picture; `volume`:
   * with the volume (white, 0.3 per voxel) drawn over it, ending at its depth; `behind`: with a
   * tube of tree V under it (radius 2.5 um, from (64, 20, 3) to (64, 44, 3) um), across it.
   */
  overTube(options: { volume: boolean; behind?: boolean }): Promise<number[]>
  /**
   * RGBA bytes of a tube of tree A (radius 6 um, along y at x = 64 um, z = 50 um) halfway down a
   * grid of 128 x 64 x 100 voxels of 1 um, of a constant field at the top of the range, seen from
   * above, the volume drawn over it at `extinction` per voxel (per um here): the 100 voxels of a
   * grid's depth at 200 um, the tube under 44 of them.
   */
  throughVolume(extinction: number): Promise<number[]>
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

/** Draws one pass (cleared) into a target of `format`, read back. */
async function draw(
  format: GPUTextureFormat,
  bytesPerPixel: number,
  record: (pass: GPURenderPassEncoder) => void,
): Promise<ArrayBuffer> {
  return render(format, bytesPerPixel, (encoder, view) => {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
    })
    record(pass)
    pass.end()
  })
}

/** Records the passes of `record` into a target of `format` (`view`), read back. */
async function render(
  format: GPUTextureFormat,
  bytesPerPixel: number,
  record: (encoder: GPUCommandEncoder, view: GPUTextureView) => void,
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
  record(encoder, texture.createView())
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

/** The deep grid of `throughVolume`, its constant bricks uploaded once. */
const DEEP: Vec3 = [128, 64, 100]
let deep: PageTable | undefined

/** The tubes of `tubes` drawn, the volume of `shown` over them, seen by `orbit` (`volume.ts`). */
async function tubesUnderVolume(
  gpu: GPUDevice,
  shownAtlas: Atlas,
  shown: PageTable,
  dims: Vec3,
  vessels: Parameters<VesselTubes['set']>[0],
  orbit: Orbit,
  extinction: number | undefined,
): Promise<number[]> {
  const grid: Box3 = { min: [0, 0, 0], max: [...dims] }
  const tubes = new VesselTubes(gpu, 'rgba8unorm')
  tubes.set(vessels, grid, undefined)
  const viewProj = multiply(projMatrix(orbit, W / H, grid), viewMatrix(orbit))
  tubes.prepare({ viewProj, orbit, viewport: [W, H] })
  const target = (format: GPUTextureFormat) =>
    gpu.createTexture({
      size: [W, H],
      format,
      sampleCount: ISO_SAMPLES,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
  const volume = extinction !== undefined
  const colour = target('rgba8unorm')
  const depth = target(ISO_DEPTH)
  const pass = new VolumePass(gpu, shownAtlas, 'rgba8unorm', 'colour')
  const bytes = await render('rgba8unorm', 4, (encoder, view) => {
    const first = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colour.createView(),
          // with the volume, resolved after it
          ...(volume ? {} : { resolveTarget: view }),
          loadOp: 'clear',
          storeOp: volume ? 'store' : 'discard',
          clearValue: [0, 0, 0, 0],
        },
      ],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    })
    tubes.encode(first)
    first.end()
    if (!volume) return
    const over = encoder.beginRenderPass({
      colorAttachments: [
        { view: colour.createView(), resolveTarget: view, loadOp: 'load', storeOp: 'discard' },
      ],
    })
    pass.draw(over, {
      table: shown,
      viewProj,
      viewport: [W, H],
      finest: 0,
      range: [0, 1],
      log: false,
      colormap: 'grey',
      extinction,
      mode: 'composite',
      moving: false,
      depth,
    })
    over.end()
  })
  colour.destroy()
  depth.destroy()
  tubes.destroy()
  pass.destroy()
  return [...new Uint8Array(bytes)]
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
        extinction: extinctionOf(options.opacity),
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
        extinction: 1,
        mode: 'mip',
        moving: false,
      })
    })
    const f = new Float32Array(bytes)
    return Array.from({ length: W * H }, (_, i) => f[2 * i] ?? NaN)
  },
  async overTube({ volume, behind = false }) {
    if (!device || !atlas || !table) throw new Error('init first')
    return tubesUnderVolume(
      device,
      atlas,
      table,
      DIMS,
      {
        start: Float64Array.of(62, 32, 8, ...(behind ? [64, 20, 3] : [])),
        end: Float64Array.of(66, 32, 8, ...(behind ? [64, 44, 3] : [])),
        radius: Float64Array.of(2, ...(behind ? [2.5] : [])),
        tree: Uint32Array.of(0, ...(behind ? [2] : [])),
        trees: ['A', 'P', 'V'],
      },
      { target: [64, 32, 4], yaw: -Math.PI / 2, pitch: PITCH_LIMIT, distance: 40 },
      volume ? extinctionOf(0.3) : undefined,
    )
  },
  async throughVolume(extinction) {
    if (!device || !atlas) throw new Error('init first')
    if (!deep) {
      deep = new PageTable(device, 'deep', [{ dims: DEEP }], [0, 0, 0], 1)
      const ones = new Float32Array(64 ** 3).fill(1)
      for (const brick of [
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 1],
      ] as Vec3[]) {
        const data = ones.slice()
        // NaN past the grid's top (z 100 to 127 of the second layer of bricks)
        if (brick[2] === 1) data.fill(NaN, (DEEP[2] - 64) * 64 * 64)
        atlas.upload(deep, 0, brick, data, 0)
      }
    }
    return tubesUnderVolume(
      device,
      atlas,
      deep,
      DEEP,
      {
        start: Float64Array.of(64, 4, 50),
        end: Float64Array.of(64, 60, 50),
        radius: Float64Array.of(6),
        tree: Uint32Array.of(0),
        trees: ['A', 'P', 'V'],
      },
      { target: [64, 32, 50], yaw: -Math.PI / 2, pitch: PITCH_LIMIT, distance: 150 },
      extinction,
    )
  },
}
