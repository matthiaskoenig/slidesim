// The iso-surfaces of a voxel image (shaders/marching-cubes.wgsl, shaders/iso.wgsl): marching
// cubes on the GPU over the resident bricks of one level, the triangles of up to four levels
// appended to one buffer of a fixed size, drawn by an indirect draw with depth, so that the count
// never comes back to the host. `build` runs again when the time, the level, the values or the
// bricks change; `draw` only draws; `encodePick` draws them for a pick (pick-pass.ts).
import { renderPipelineAsync, shaderModule } from '../../src/gpu/compiled'
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../../src/gpu/colormap'
import { DEPTH_FORMAT, PICK_FORMAT } from '../../src/gpu3d/surface-pass'
import { ATLAS_WGSL, Atlas, type PageTable } from './atlas'
import { marchingTable } from './marching'
import drawCode from './shaders/iso.wgsl?raw'
import marchCode from './shaders/marching-cubes.wgsl?raw'
import pickCode from './shaders/pick.wgsl?raw'

/** The most bricks one build marches (a dispatch's z of 16 workgroups per brick). */
export const MAX_ISO_BRICKS = 4095
/** The most iso values at once. */
export const MAX_ISO_LEVELS = 4
/** The most vertices the buffer holds (3 per triangle, 16 bytes each: 48 MiB). */
export const ISO_CAPACITY = 3 * 1024 * 1024
/**
 * The depth format of the iso view's pass: that of the vessels' tubes (src/gpu3d/tubes.ts), which
 * are drawn into it among the surfaces.
 */
export const ISO_DEPTH: GPUTextureFormat = DEPTH_FORMAT
/** The samples of the iso view's pass, and of the tubes' pass of the volume view: the tubes'. */
export const ISO_SAMPLES = 4

export interface IsoFrame {
  viewProj: Float32Array
  eye: [number, number, number]
  range: [number, number]
  log: boolean
  colormap: ColormapName
  /** The clip box, um: the cutaway; default none. */
  clip?: { min: [number, number, number]; max: [number, number, number] }
}

/** What a pick draws the surfaces with: the frame's, and its pixel. */
export interface IsoPick {
  viewProj: Float32Array
  clip?: { min: [number, number, number]; max: [number, number, number] }
  /** The picked texel of the canvas (device px from its top left), and the canvas's size. */
  texel: readonly [number, number]
  size: readonly [number, number]
}

const BUILD_BYTES = 32
const DRAW_BYTES = 64 + 16 + 16 + 16 + 16 + 16
/** The bytes of pick.wgsl's uniforms. */
const PICK_BYTES = 64 + 16 + 16 + 16

/**
 * The pipeline of the surfaces' picks on `device` (pick.wgsl, one sample, into a `PICK_FORMAT`
 * target with an `ISO_DEPTH` depth), made ahead off the frame's path.
 */
export function isoPickPipeline(device: GPUDevice): Promise<GPURenderPipeline> {
  const module = shaderModule(device, { label: 'voxel iso pick', code: pickCode })
  return renderPipelineAsync(device, {
    label: 'voxel iso pick',
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: PICK_FORMAT }] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: ISO_DEPTH, depthWriteEnabled: true, depthCompare: 'less' },
  })
}

export class IsoPass {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  readonly #march: GPUComputePipeline
  readonly #finish: GPUComputePipeline
  readonly #pipeline: GPURenderPipeline
  readonly #build: GPUBuffer
  readonly #cases: GPUBuffer
  readonly #vertices: GPUBuffer
  readonly #indirect: GPUBuffer
  readonly #draw: GPUBuffer
  #bricks: GPUBuffer | undefined
  /** The uniforms of a pick, made at the first. */
  #pick: GPUBuffer | undefined
  readonly #colormaps = new Map<ColormapName, GPUTexture>()
  /** The values of the last build, which the draw colours by. */
  #values: number[] = []

  /** The vertices the buffer holds, a multiple of 3. */
  readonly capacity: number

  constructor(
    device: GPUDevice,
    atlas: Atlas,
    format: GPUTextureFormat,
    capacity: number = ISO_CAPACITY,
  ) {
    this.#device = device
    this.#atlas = atlas
    this.capacity = Math.max(3, 3 * Math.floor(capacity / 3))
    const march = device.createShaderModule({
      label: 'voxel marching cubes',
      code: ATLAS_WGSL + marchCode,
    })
    this.#march = device.createComputePipeline({
      label: 'voxel marching cubes',
      layout: 'auto',
      compute: { module: march, entryPoint: 'march' },
    })
    this.#finish = device.createComputePipeline({
      label: 'voxel marching cubes finish',
      layout: 'auto',
      compute: { module: march, entryPoint: 'finish' },
    })
    const draw = device.createShaderModule({ label: 'voxel iso', code: drawCode })
    this.#pipeline = device.createRenderPipeline({
      label: 'voxel iso',
      layout: 'auto',
      vertex: { module: draw, entryPoint: 'vs' },
      fragment: { module: draw, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: ISO_DEPTH, depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: ISO_SAMPLES },
    })
    this.#build = device.createBuffer({
      label: 'voxel iso build',
      size: BUILD_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const table = marchingTable()
    this.#cases = device.createBuffer({
      label: 'voxel marching cubes cases',
      size: table.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.#cases, 0, table)
    this.#vertices = device.createBuffer({
      label: 'voxel iso vertices',
      size: this.capacity * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    this.#indirect = device.createBuffer({
      label: 'voxel iso draw',
      size: 32,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
    device.queue.writeBuffer(this.#indirect, 0, new Uint32Array([0, 1, 0, 0, 0, 0, 0, 0]))
    this.#draw = device.createBuffer({
      label: 'voxel iso draw uniform',
      size: DRAW_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  /**
   * Builds the surfaces of `values` (at most [`MAX_ISO_LEVELS`]) of `table`'s image at `level`
   * from its bricks `bricks` (brick coordinates of the level, resident); the cells of a brick
   * whose neighbours are not resident make nothing there.
   */
  build(
    table: PageTable,
    values: number[],
    level: number,
    bricks: [number, number, number][],
  ): void {
    const device = this.#device
    this.#values = values.slice(0, MAX_ISO_LEVELS)
    table.syncKeeping(device, this.#atlas.axes[0], this.#atlas.axes[1])
    device.queue.writeBuffer(this.#indirect, 0, new Uint32Array([0, 1, 0, 0, 0, 0, 0, 0]))
    const list = bricks.slice(0, MAX_ISO_BRICKS)
    const data = new ArrayBuffer(BUILD_BYTES)
    const u = new Uint32Array(data)
    const f = new Float32Array(data)
    u[0] = level
    u[1] = this.#values.length
    u[2] = this.capacity
    u[3] = list.length
    f.set(this.#values, 4)
    device.queue.writeBuffer(this.#build, 0, data)
    const brickData = new Uint32Array(Math.max(1, list.length) * 4)
    list.forEach((b, i) => {
      brickData.set([b[0], b[1], b[2], 0], 4 * i)
    })
    if (!this.#bricks || this.#bricks.size < brickData.byteLength) {
      this.#bricks?.destroy()
      this.#bricks = device.createBuffer({
        label: 'voxel iso bricks',
        size: Math.max(256, brickData.byteLength * 2),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
    }
    device.queue.writeBuffer(this.#bricks, 0, brickData)
    const encoder = device.createCommandEncoder({ label: 'voxel iso build' })
    const pass = encoder.beginComputePass({ label: 'voxel marching cubes' })
    if (list.length > 0 && this.#values.length > 0) {
      pass.setPipeline(this.#march)
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: this.#march.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.#build } },
            { binding: 1, resource: { buffer: this.#bricks } },
            { binding: 2, resource: { buffer: this.#cases } },
            { binding: 3, resource: { buffer: this.#vertices } },
            { binding: 4, resource: { buffer: this.#indirect } },
          ],
        }),
      )
      pass.setBindGroup(1, this.#atlas.bindGroup(this.#march.getBindGroupLayout(1), table))
      pass.dispatchWorkgroups(16, 16, 16 * list.length)
    }
    pass.setPipeline(this.#finish)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: this.#finish.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#build } },
          { binding: 4, resource: { buffer: this.#indirect } },
        ],
      }),
    )
    pass.dispatchWorkgroups(1)
    pass.end()
    device.queue.submit([encoder.finish()])
  }

  /**
   * The vertices of the last build: drawn (at most [`IsoPass.capacity`]) and made (more where the
   * buffer was full: the surfaces are cut).
   */
  async counts(): Promise<{ drawn: number; made: number }> {
    const device = this.#device
    const count = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(this.#indirect, 0, count, 0, 32)
    device.queue.submit([encoder.finish()])
    await count.mapAsync(GPUMapMode.READ)
    const u = new Uint32Array(count.getMappedRange())
    const out = { drawn: u[0] ?? 0, made: u[4] ?? 0 }
    count.unmap()
    count.destroy()
    return out
  }

  /** The vertices the last build drew. */
  async vertexCount(): Promise<number> {
    return (await this.counts()).drawn
  }

  /** The vertices of the last build (x, y, z, the level's index per vertex), for the tests. */
  async readVertices(): Promise<Float32Array> {
    const device = this.#device
    const n = await this.vertexCount()
    if (n === 0) return new Float32Array(0)
    const read = device.createBuffer({
      size: n * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(this.#vertices, 0, read, 0, n * 16)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const out = new Float32Array(read.getMappedRange().slice(0))
    read.unmap()
    read.destroy()
    return out
  }

  #colormap(name: ColormapName): GPUTexture {
    let texture = this.#colormaps.get(name)
    if (!texture) {
      texture = this.#device.createTexture({
        label: `voxel iso colormap ${name}`,
        size: [COLORMAP_SIZE, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      this.#device.queue.writeTexture(
        { texture },
        colormaps[name] as Uint8Array<ArrayBuffer>,
        { bytesPerRow: COLORMAP_SIZE * 4 },
        [COLORMAP_SIZE, 1],
      )
      this.#colormaps.set(name, texture)
    }
    return texture
  }

  /** Draws the last build's surfaces into `pass` (which has an [`ISO_DEPTH`] attachment). */
  draw(pass: GPURenderPassEncoder, frame: IsoFrame): void {
    const data = new ArrayBuffer(DRAW_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.viewProj, 0)
    f.set(frame.eye, 16)
    u[19] = frame.log ? 1 : 0
    f[20] = frame.range[0]
    f[21] = frame.range[1]
    u[22] = this.#values.length
    f.set(this.#values, 24)
    f.set(frame.clip?.min ?? [-Infinity, -Infinity, -Infinity], 28)
    f.set(frame.clip?.max ?? [Infinity, Infinity, Infinity], 32)
    this.#device.queue.writeBuffer(this.#draw, 0, data)
    pass.setPipeline(this.#pipeline)
    pass.setBindGroup(
      0,
      this.#device.createBindGroup({
        layout: this.#pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#draw } },
          { binding: 1, resource: { buffer: this.#vertices } },
          { binding: 2, resource: this.#colormap(frame.colormap).createView() },
        ],
      }),
    )
    pass.drawIndirect(this.#indirect, 0)
  }

  /**
   * Draws the last build's surfaces for a pick of `frame`'s texel into `pass`, whose one texel
   * (a `PICK_FORMAT` target with an `ISO_DEPTH` depth) gets the depth of the nearest surface
   * there and the id 3 (`PICKED.iso`); `pipeline` is `isoPickPipeline`'s.
   */
  encodePick(pass: GPURenderPassEncoder, pipeline: GPURenderPipeline, frame: IsoPick): void {
    const device = this.#device
    this.#pick ??= device.createBuffer({
      label: 'voxel iso pick',
      size: PICK_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const [x, y] = frame.texel
    const [width, height] = frame.size
    const f = new Float32Array(PICK_BYTES / 4)
    f.set(frame.viewProj, 0)
    f.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2, width, height], 16)
    f.set(frame.clip?.min ?? [-Infinity, -Infinity, -Infinity], 20)
    f.set(frame.clip?.max ?? [Infinity, Infinity, Infinity], 24)
    device.queue.writeBuffer(this.#pick, 0, f)
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#pick } },
          { binding: 1, resource: { buffer: this.#vertices } },
        ],
      }),
    )
    pass.drawIndirect(this.#indirect, 0)
  }

  destroy(): void {
    this.#pick?.destroy()
    this.#build.destroy()
    this.#cases.destroy()
    this.#vertices.destroy()
    this.#indirect.destroy()
    this.#draw.destroy()
    this.#bricks?.destroy()
    for (const t of this.#colormaps.values()) t.destroy()
  }
}
