// The page of the slices' end-to-end test (e2e/voxel-slice.spec.ts): an atlas with one page table
// on a grid of 128 x 64 x 8 voxels of 1 um (two levels), bricks filled from a field of the position,
// and a slice pass (voxel/gpu/slice-pass.ts) drawing a plane face on into an offscreen target, as
// the viewer draws it (the FEM viewer's picture: y downwards across z, z upwards across x and y),
// read back.
import { acquireDevice } from '../../src/gpu/device'
import type { ColormapName } from '../../src/gpu/colormap'
import { Atlas, PageTable } from '../../voxel/gpu/atlas'
import { SlicePass } from '../../voxel/gpu/slice-pass'
import { orthoForCamera, planeAxes } from '../../voxel/gpu/plane'
import { toPicture } from '../../src/slice/plane'

type Vec3 = [number, number, number]
const DIMS: Vec3 = [128, 64, 8]

export interface SliceHarness {
  init(field: 'linear' | 'decades'): Promise<void>
  upload(level: number, brick: Vec3, absent?: boolean): boolean
  /**
   * The plane drawn in value mode: per pixel its value and level, row 0 at the picture's bottom
   * (the plane's high y across z, its low z across x and y).
   */
  values(view: {
    axis: 0 | 1 | 2
    positionUm: number
    width: number
    height: number
    finest: number
  }): Promise<{ values: number[]; levels: number[] }>
  /** The plane drawn in colour mode: RGBA bytes per pixel (row 0 at the picture's bottom). */
  colours(view: {
    axis: 0 | 1 | 2
    positionUm: number
    width: number
    height: number
    range: [number, number]
    log: boolean
    colormap: ColormapName
  }): Promise<number[]>
  /** Only the iso-lines of `levels` of the field, drawn over a clear picture: alpha per pixel. */
  lines(view: {
    axis: 0 | 1 | 2
    positionUm: number
    width: number
    height: number
    levels: number[]
  }): Promise<number[]>
}

declare global {
  interface Window {
    slice: SliceHarness
  }
}

let device: GPUDevice | undefined
let atlas: Atlas | undefined
let table: PageTable | undefined
let field: (p: Vec3) => number = () => 0

const fields = {
  linear: (p: Vec3) => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2],
  decades: (p: Vec3) => 10 ** Math.floor(p[0] / 32),
}

/**
 * The view-projection of the plane normal to `axis` filling a target of `width` px across its u:
 * the whole plane, its picture as the viewer's.
 */
function wholePlane(axis: 0 | 1 | 2, width: number, height: number): Float32Array {
  const [u, v] = planeAxes(axis)
  const centre = toPicture([(DIMS[u] ?? 0) / 2, (DIMS[v] ?? 0) / 2], axis)
  return orthoForCamera(axis, centre, width / (DIMS[u] ?? 1), width, height)
}

/** Draws into an offscreen texture of `format`, reads its rows back, the picture's bottom first. */
async function draw(
  format: GPUTextureFormat,
  width: number,
  height: number,
  bytesPerPixel: number,
  record: (pass: GPURenderPassEncoder) => void,
): Promise<ArrayBuffer> {
  if (!device) throw new Error('init first')
  const texture = device.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  })
  const bytesPerRow = Math.ceil((width * bytesPerPixel) / 256) * 256
  const read = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: texture.createView(),
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: -7, g: -2, b: 0, a: 0 },
      },
    ],
  })
  record(pass)
  pass.end()
  encoder.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow }, [width, height])
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const rows = new Uint8Array(read.getMappedRange())
  // the texture's row 0 is the top of the picture: flipped, its bottom first
  const out = new Uint8Array(width * height * bytesPerPixel)
  for (let r = 0; r < height; r++) {
    out.set(
      rows.subarray(r * bytesPerRow, r * bytesPerRow + width * bytesPerPixel),
      (height - 1 - r) * width * bytesPerPixel,
    )
  }
  read.unmap()
  read.destroy()
  texture.destroy()
  return out.buffer
}

window.slice = {
  async init(kind) {
    device = await acquireDevice()
    atlas = await Atlas.create(device, 8 * 1024 ** 2)
    field = fields[kind]
    table = new PageTable(device, 'slice', [{ dims: DIMS }, { dims: [64, 32, 4] }], [0, 0, 0], 1)
  },
  upload(level, brick, absent = false) {
    if (!atlas || !table) throw new Error('init first')
    if (absent) return atlas.upload(table, level, brick, 'absent', 0)
    const l = table.levels[level]
    if (!l) throw new Error('no level')
    const h = 2 ** level
    const data = new Float32Array(64 ** 3).fill(NaN)
    for (let z = 0; z < 64; z++)
      for (let y = 0; y < 64; y++)
        for (let x = 0; x < 64; x++) {
          const g: Vec3 = [brick[0] * 64 + x, brick[1] * 64 + y, brick[2] * 64 + z]
          if (g[0] >= l.dims[0] || g[1] >= l.dims[1] || g[2] >= l.dims[2]) continue
          data[(z * 64 + y) * 64 + x] = field([
            (g[0] + 0.5) * h,
            (g[1] + 0.5) * h,
            (g[2] + 0.5) * h,
          ])
        }
    return atlas.upload(table, level, brick, data, 0)
  },
  async values(view) {
    if (!device || !atlas || !table) throw new Error('init first')
    const shown = table
    const pass = new SlicePass(device, atlas, 'rg32float', 'value')
    const viewProj = wholePlane(view.axis, view.width, view.height)
    const bytes = await draw('rg32float', view.width, view.height, 8, (p) => {
      pass.draw(p, {
        table: shown,
        axis: view.axis,
        positionUm: view.positionUm,
        viewProj,
        finest: view.finest,
        range: [0, 1],
        log: false,
        colormap: 'grey',
      })
    })
    const f = new Float32Array(bytes)
    const values: number[] = []
    const levels: number[] = []
    for (let i = 0; i < f.length / 2; i++) {
      values.push(f[2 * i] ?? NaN)
      levels.push(f[2 * i + 1] ?? NaN)
    }
    return { values, levels }
  },
  async colours(view) {
    if (!device || !atlas || !table) throw new Error('init first')
    const shown = table
    const pass = new SlicePass(device, atlas, 'rgba8unorm', 'colour')
    const viewProj = wholePlane(view.axis, view.width, view.height)
    const bytes = await draw('rgba8unorm', view.width, view.height, 4, (p) => {
      pass.draw(p, {
        table: shown,
        axis: view.axis,
        positionUm: view.positionUm,
        viewProj,
        finest: 0,
        range: view.range,
        log: view.log,
        colormap: view.colormap,
      })
    })
    return [...new Uint8Array(bytes)]
  },
  async lines(view) {
    if (!device || !atlas || !table) throw new Error('init first')
    const shown = table
    const pass = new SlicePass(device, atlas, 'rgba8unorm', 'colour')
    const viewProj = wholePlane(view.axis, view.width, view.height)
    const bytes = await draw('rgba8unorm', view.width, view.height, 4, (p) => {
      pass.drawLines(p, {
        table: shown,
        axis: view.axis,
        positionUm: view.positionUm,
        viewProj,
        finest: 0,
        levels: view.levels,
      })
    })
    const rgba = new Uint8Array(bytes)
    return Array.from({ length: view.width * view.height }, (_, i) => rgba[4 * i + 3] ?? 0)
  },
}
