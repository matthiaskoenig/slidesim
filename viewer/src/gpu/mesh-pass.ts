// The mesh pass: the fine triangles coloured by nodal (P1) or per-triangle values through the
// colormap texture (shaders/mesh.wgsl). The positions and triangles are the renderer's buffers;
// the pass owns the values, the colormap texture and its uniforms. A slice computed on the GPU
// (slice/gpu-slice.ts) brings its own values and an indirect draw: its count stays on the GPU.
import { COLORMAP_SIZE } from './colormap'
import meshCode from './shaders/mesh.wgsl?raw'
import logPlace from './shaders/log-place.wgsl?raw'
import { renderPipeline, shaderModule } from './compiled'

const code = `${meshCode}\n${logPlace}`

/** The bytes of the uniforms of shaders/mesh.wgsl (28, rounded up to 16). */
const UNIFORM_BYTES = 32

export class MeshPass {
  private readonly pipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly sampler: GPUSampler
  private readonly colormap: GPUTexture
  private geometry:
    { positions: GPUBuffer; triangles: GPUBuffer; count: number | GPUBuffer } | undefined
  private values: GPUBuffer | undefined
  /** Values on a buffer the caller owns (`setValueBuffer`), drawn instead of `values`. */
  private external: GPUBuffer | undefined
  private perTriangle = false
  /** The scale of the colours: hi / lo of a log one, 0 linear (range.ts `logRatio`). */
  private logRatio = 0
  private bindGroup: GPUBindGroup | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const module = shaderModule(device, { label: 'mesh', code })
    this.pipeline = renderPipeline(device, {
      label: 'mesh',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sampleCount },
    })
    this.uniforms = device.createBuffer({
      label: 'mesh uniforms',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    // linear between the entries, in the value space of the table (texel centres at k / 255)
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    // the sRGB bytes as they are (not an -srgb format): the canvas is not sRGB either
    this.colormap = device.createTexture({
      label: 'colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
  }

  /**
   * The renderer's buffers of the mesh: `count` triangles, or the indirect arguments of the draw
   * (`[vertices, 1, 0, 0]` u32) on the GPU.
   */
  setGeometry(positions: GPUBuffer, triangles: GPUBuffer, count: number | GPUBuffer): void {
    this.geometry = { positions, triangles, count }
    this.values?.destroy()
    this.values = undefined
    this.external = undefined
    this.bindGroup = undefined
  }

  /** Normalised values on a buffer of the caller's (computed on the GPU), as `setValues`. */
  setValueBuffer(values: GPUBuffer, perTriangle: boolean): void {
    this.values?.destroy()
    this.values = undefined
    if (this.external !== values) this.bindGroup = undefined
    this.external = values
    this.perTriangle = perTriangle
  }

  /** Normalised values (geometry.ts `normalise`), per vertex or per triangle. */
  setValues(values: Float32Array, perTriangle: boolean): void {
    if (this.external) {
      this.external = undefined
      this.bindGroup = undefined
    }
    const bytes = Math.max(values.byteLength, 4)
    if (this.values?.size !== bytes) {
      this.values?.destroy()
      this.values = this.device.createBuffer({
        label: 'mesh values',
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      this.bindGroup = undefined
    }
    this.device.queue.writeBuffer(this.values, 0, source(values))
    this.perTriangle = perTriangle
  }

  /** Drops the values: the mesh is not drawn until there are new ones. */
  clearValues(): void {
    this.values?.destroy()
    this.values = undefined
    this.external = undefined
    this.bindGroup = undefined
  }

  /** A table of `colormap.ts`: 256 RGBA entries. */
  setColormap(table: Uint8Array): void {
    this.device.queue.writeTexture(
      { texture: this.colormap },
      source(table),
      { bytesPerRow: COLORMAP_SIZE * 4 },
      [COLORMAP_SIZE, 1],
    )
  }

  /** The scale of the colours: hi / lo of the range of a log one, 0 linear (`logRatio`). */
  setScale(logRatio: number): void {
    this.logRatio = logRatio
  }

  /** Draws the mesh into `pass`, with the view's transform `[kx, ky, ox, oy]` (view.ts). */
  encode(pass: GPURenderPassEncoder, view: Float32Array, opacity: number): void {
    const { geometry } = this
    const values = this.external ?? this.values
    if (!geometry || !values || geometry.count === 0 || opacity <= 0) return
    const data = new ArrayBuffer(UNIFORM_BYTES)
    new Float32Array(data, 0, 5).set([...view, opacity])
    new Uint32Array(data, 20, 1)[0] = this.perTriangle ? 1 : 0
    new Float32Array(data, 24, 1)[0] = this.logRatio
    this.device.queue.writeBuffer(this.uniforms, 0, data)
    this.bindGroup ??= this.device.createBindGroup({
      label: 'mesh',
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: { buffer: geometry.positions } },
        { binding: 2, resource: { buffer: geometry.triangles } },
        { binding: 3, resource: { buffer: values } },
        { binding: 4, resource: this.colormap.createView() },
        { binding: 5, resource: this.sampler },
      ],
    })
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bindGroup)
    if (typeof geometry.count === 'number') pass.draw(3 * geometry.count)
    else pass.drawIndirect(geometry.count, 0)
  }

  destroy(): void {
    this.uniforms.destroy()
    this.colormap.destroy()
    this.values?.destroy()
  }
}

/** Blending of premultiplied colours: what is drawn over what is there. */
export const PREMULTIPLIED: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
}

/**
 * `data` as WebGPU takes it. The writes take views of shared memory too (the IDL's
 * `AllowSharedBufferSource`: a live run's arrays may be in a SharedArrayBuffer), which the
 * types of @webgpu/types do not say.
 */
export function source(data: ArrayBufferView): GPUAllowSharedBufferSource {
  return data as ArrayBufferView<ArrayBuffer>
}

/** Whether `a` and `b` hold the same bytes (none and none alike). */
export function sameBytes(a: ArrayBuffer | undefined, b: ArrayBuffer | undefined): boolean {
  if (!a || !b) return a === b
  if (a.byteLength !== b.byteLength) return false
  const [x, y] = [new Uint8Array(a), new Uint8Array(b)]
  return x.every((v, k) => v === y[k])
}
