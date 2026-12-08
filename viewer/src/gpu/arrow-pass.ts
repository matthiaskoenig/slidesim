// The flow arrows of the 2D view (shaders/arrow.wgsl): one instance per foot of a buffer of feet
// (`[n, 8]` f32: x, y relative to the scene's centre in um, vx, vy in um/s in the picture, the
// speed in um/s, the reach in um, two unused), the first `count` of
// them drawn (the arrows of the level shown: flow2d.ts), coloured by speed through the colormap
// of `ARROW_STYLE`, inside its halo, at an opacity.
import { SPEED_SPAN, type ArrowScale } from '../flow/reference-speed'
import { colormaps, COLORMAP_SIZE } from './colormap'
import { ARROW_STYLE } from './flow2d-style'
import { PREMULTIPLIED, source } from './mesh-pass'
import code from './shaders/arrow.wgsl?raw'
import { renderPipeline, shaderModule } from './compiled'

/** The bytes of the uniforms of shaders/arrow.wgsl. */
const UNIFORM_BYTES = 96

export class ArrowPass {
  private readonly pipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly sampler: GPUSampler
  private readonly colormap: GPUTexture
  private bound: { feet: GPUBuffer; group: GPUBindGroup } | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const module = shaderModule(device, { label: 'arrow', code })
    this.pipeline = renderPipeline(device, {
      label: 'arrow',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sampleCount },
    })
    this.uniforms = device.createBuffer({
      label: 'arrow uniforms',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.colormap = device.createTexture({
      label: 'arrow colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture(
      { texture: this.colormap },
      source(colormaps[ARROW_STYLE.colormap]),
      { bytesPerRow: COLORMAP_SIZE * 4 },
      [COLORMAP_SIZE, 1],
    )
  }

  /**
   * Draws the first `count` arrows of `feet` into `render`, with the view's transform
   * `[kx, ky, ox, oy]` (view.ts), the canvas in device px and its device px per CSS px, their
   * length's constants, the speed at the end of the colours (um/s) and the opacity.
   */
  encode(
    render: GPURenderPassEncoder,
    feet: GPUBuffer,
    count: number,
    view: Float32Array,
    viewport: readonly [number, number],
    dpr: number,
    scale: ArrowScale,
    vmax: number,
    opacity: number,
  ): void {
    if (count <= 0 || opacity <= 0) return
    const s = ARROW_STYLE
    const [r, g, b, a] = s.haloColour
    this.device.queue.writeBuffer(
      this.uniforms,
      0,
      Float32Array.from([
        ...view,
        viewport[0],
        viewport[1],
        scale.a,
        SPEED_SPAN,
        vmax,
        dpr,
        opacity,
        s.halo,
        s.span[0],
        s.span[1],
        s.shaft,
        s.headMax,
        s.headShare,
        s.headWidth,
        0,
        0,
        r,
        g,
        b,
        a,
      ]),
    )
    if (this.bound?.feet !== feet) {
      this.bound = {
        feet,
        group: this.device.createBindGroup({
          label: 'arrow',
          layout: this.pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.uniforms } },
            { binding: 1, resource: { buffer: feet } },
            { binding: 2, resource: this.colormap.createView() },
            { binding: 3, resource: this.sampler },
          ],
        }),
      }
    }
    render.setPipeline(this.pipeline)
    render.setBindGroup(0, this.bound.group)
    render.draw(6, count)
  }

  destroy(): void {
    this.uniforms.destroy()
    this.colormap.destroy()
  }
}
