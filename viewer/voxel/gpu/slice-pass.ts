// Draws a slice of the voxel grid (shaders/slice.wgsl): an axis-aligned plane through the atlas,
// in colour (the colormap over the range) or as values (the value and the level drawn, for the
// probe and the tests).
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../../src/gpu/colormap'
import { ATLAS_WGSL, Atlas, type PageTable } from './atlas'
import sliceCode from './shaders/slice.wgsl?raw'

export interface SliceFrame {
  table: PageTable
  /** The plane's normal: 0 x, 1 y, 2 z. */
  axis: 0 | 1 | 2
  positionUm: number
  viewProj: Float32Array
  /** The finest level to draw (the view's level: finer bricks are not wanted). */
  finest: number
  range: [number, number]
  log: boolean
  colormap: ColormapName
  /** The colour of NaN (no data), RGBA 0..1; default transparent. */
  nanColour?: [number, number, number, number]
}

const UNIFORM_BYTES = 64 + 16 + 16 + 16 + 16

export class SlicePass {
  readonly #device: GPUDevice
  readonly #atlas: Atlas
  readonly #pipeline: GPURenderPipeline
  readonly #uniform: GPUBuffer
  readonly #colormaps = new Map<ColormapName, GPUTexture>()
  readonly #groups = new WeakMap<PageTable, GPUBindGroup>()
  readonly #value: boolean

  constructor(device: GPUDevice, atlas: Atlas, format: GPUTextureFormat, mode: 'colour' | 'value') {
    this.#device = device
    this.#atlas = atlas
    this.#value = mode === 'value'
    const module = device.createShaderModule({ label: 'voxel slice', code: ATLAS_WGSL + sliceCode })
    this.#pipeline = device.createRenderPipeline({
      label: 'voxel slice',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        targets: [
          this.#value
            ? { format }
            : {
                format,
                blend: {
                  color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
                  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                },
              },
        ],
      },
      primitive: { topology: 'triangle-list' },
    })
    this.#uniform = device.createBuffer({
      label: 'voxel slice',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  #colormap(name: ColormapName): GPUTexture {
    let texture = this.#colormaps.get(name)
    if (!texture) {
      texture = this.#device.createTexture({
        label: `voxel colormap ${name}`,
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

  draw(pass: GPURenderPassEncoder, frame: SliceFrame): void {
    const { table } = frame
    const dims = table.levels[0]?.dims ?? [1, 1, 1]
    table.sync(this.#device, frame.finest, this.#atlas.axes[0], this.#atlas.axes[1])
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.viewProj, 0)
    f.set(table.minUm, 16)
    u[19] = frame.axis
    f.set(
      table.minUm.map((m, a) => m + (dims[a] ?? 0) * table.voxelUm),
      20,
    )
    f[23] = frame.positionUm
    f[24] = frame.range[0]
    f[25] = frame.range[1]
    u[26] = frame.log ? 1 : 0
    u[27] = this.#value ? 1 : 0
    f.set(frame.nanColour ?? [0, 0, 0, 0], 28)
    this.#device.queue.writeBuffer(this.#uniform, 0, data)
    const group0 = this.#device.createBindGroup({
      label: 'voxel slice',
      layout: this.#pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.#uniform } },
        { binding: 1, resource: this.#colormap(frame.colormap).createView() },
      ],
    })
    let group1 = this.#groups.get(table)
    if (!group1) {
      group1 = this.#atlas.bindGroup(this.#pipeline.getBindGroupLayout(1), table)
      this.#groups.set(table, group1)
    }
    pass.setPipeline(this.#pipeline)
    pass.setBindGroup(0, group0)
    pass.setBindGroup(1, group1)
    pass.draw(6)
  }

  destroy(): void {
    this.#uniform.destroy()
    for (const t of this.#colormaps.values()) t.destroy()
  }
}
