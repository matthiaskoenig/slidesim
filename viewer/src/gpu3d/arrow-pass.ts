// The pass which draws the flow arrows of the 3D view (shaders/arrow.wgsl): a glyph (a shaft and
// a head, `arrowGlyph`) instanced once per foot of arrows.ts, depth tested and writing depth,
// its back faces culled (the glyph is closed, its triangles counterclockwise seen from outside),
// so that a see-through arrow blends its near side alone. It owns its colormap texture (the
// speed's, arrows.ts `SPEED_COLORMAP`), its uniforms and the buffer of the feet given last, of
// which a frame draws a prefix (those of the level of its zoom), their length of its scale.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, source } from '../gpu/mesh-pass'
import { HEADLIGHT } from '../gpu/style'
import type { Axis } from '../slice/plane'
import { SPEED_SPAN, speedPlace, type ArrowScale } from '../flow/reference-speed'
import { ARROW_FLOATS, SPEED_COLORMAP } from './arrows'
import shader from './shaders/arrow.wgsl?raw'
import { DEPTH_FORMAT } from './surface-pass'
import { bindGroupLayout, pipelineLayout, renderPipeline, shaderModule } from '../gpu/compiled'

/** The bytes of the uniforms of shaders/arrow.wgsl. */
const UNIFORM_BYTES = 144
/** The sides of the glyph's shaft and head. */
export const GLYPH_SIDES = 10
/** The glyph's numbers a vertex: the station, the ring, cos, sin; the kind of its normal. */
export const GLYPH_FLOATS = 5
/**
 * The numbers of a foot on the device: its point (relative to the centre), the speed of its
 * length over vmax (at most 1), its direction, its colour's place (flow/reference-speed.ts), reach.
 */
const INSTANCE_FLOATS = 9
/** A reach beyond any arrow: an Infinity of arrows.ts, finite for the GPU. */
const FAR = 1e30
/**
 * The glyph's proportions, in spacings of the arrows shown: the radius of the shaft and of the
 * head, and the head's length (an arrow is at most flow/reference-speed.ts `LONGEST` spacings
 * long).
 */
export const GLYPH = { shaft: 0.06, head: 0.15, headLength: 0.35 } as const

/** What a frame draws the arrows with. */
export interface ArrowFrame {
  /** World to clip, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  /** The unit vector towards the camera. */
  toEye: readonly [number, number, number]
  /** 0 to 1. */
  opacity: number
  /** The scale of the arrows shown (its spacing the glyph's size). */
  scale: ArrowScale
  /**
   * The arrows lie on the cut face of the plane across `axis`: lifted towards the side the clip
   * removes, `side` (1: above). None: arrows in the volume.
   */
  lift?: { axis: Axis; side: 1 | -1 } | undefined
  /** The clip of arrows in the volume (position relative to the mesh's centre); none: none. */
  clip?: { axis: Axis; position: number; side: 1 | -1 } | undefined
}

/**
 * The glyph, a vertex of `GLYPH_FLOATS` numbers each, three a triangle (counterclockwise seen
 * from outside): the tail's disc, the shaft's side, the ring at the neck and the cone of the head,
 * `GLYPH_SIDES` sides each. Its station (0 the tail, 1 the neck, 2 the tip), its ring (0 the
 * axis, 1 the shaft, 2 the head), cos and sin of its angle, and the kind of its normal (0 the
 * shaft's, 1 the cone's, 2 backwards).
 */
export function arrowGlyph(): Float32Array<ArrayBuffer> {
  const out: number[] = []
  const vertex = (station: number, ring: number, angle: number, kind: number) => {
    out.push(station, ring, Math.cos(angle), Math.sin(angle), kind)
  }
  const step = (2 * Math.PI) / GLYPH_SIDES
  for (let k = 0; k < GLYPH_SIDES; k++) {
    const [a0, a1] = [k * step, (k + 1) * step]
    const mid = (a0 + a1) / 2
    // the tail's disc, facing backwards
    vertex(0, 0, mid, 2)
    vertex(0, 1, a1, 2)
    vertex(0, 1, a0, 2)
    // the shaft's side
    vertex(0, 1, a0, 0)
    vertex(0, 1, a1, 0)
    vertex(1, 1, a1, 0)
    vertex(0, 1, a0, 0)
    vertex(1, 1, a1, 0)
    vertex(1, 1, a0, 0)
    // the ring between the shaft and the head's base, facing backwards
    vertex(1, 1, a0, 2)
    vertex(1, 1, a1, 2)
    vertex(1, 2, a1, 2)
    vertex(1, 1, a0, 2)
    vertex(1, 2, a1, 2)
    vertex(1, 2, a0, 2)
    // the cone, its tip's normal that of the side's middle
    vertex(1, 2, a0, 1)
    vertex(1, 2, a1, 1)
    vertex(2, 0, mid, 1)
  }
  return Float32Array.from(out)
}

export class ArrowPass {
  private readonly pipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly colormap: GPUTexture
  private readonly glyph: GPUBuffer
  private readonly glyphVertices: number
  private readonly group: GPUBindGroup
  private instances: GPUBuffer | undefined
  /** The feet given. */
  private total = 0

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const layout = bindGroupLayout(device, {
      label: 'arrows',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    })
    const module = shaderModule(device, { label: 'arrows', code: shader })
    this.pipeline = renderPipeline(device, {
      label: 'arrows',
      layout: pipelineLayout(device, { bindGroupLayouts: [layout] }),
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [
          {
            arrayStride: 4 * GLYPH_FLOATS,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x4' },
              { shaderLocation: 1, offset: 16, format: 'float32' },
            ],
          },
          {
            arrayStride: 4 * INSTANCE_FLOATS,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 2, offset: 0, format: 'float32x3' },
              { shaderLocation: 3, offset: 12, format: 'float32' },
              { shaderLocation: 4, offset: 16, format: 'float32x3' },
              { shaderLocation: 5, offset: 28, format: 'float32' },
              { shaderLocation: 6, offset: 32, format: 'float32' },
            ],
          },
        ],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: sampleCount },
    })
    this.uniforms = device.createBuffer({
      label: 'arrows uniforms',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.colormap = device.createTexture({
      label: 'arrows colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture(
      { texture: this.colormap },
      source(SPEED_COLORMAP),
      { bytesPerRow: COLORMAP_SIZE * 4 },
      [COLORMAP_SIZE, 1],
    )
    const glyph = arrowGlyph()
    this.glyphVertices = glyph.length / GLYPH_FLOATS
    this.glyph = device.createBuffer({
      label: 'arrow glyph',
      size: glyph.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.glyph, 0, glyph)
    // as the surface's colormap: linear between the entries, the sRGB bytes as they are
    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.group = device.createBindGroup({
      label: 'arrows',
      layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: this.colormap.createView() },
        { binding: 2, resource: sampler },
      ],
    })
  }

  /**
   * The feet drawn from: `data` of arrows.ts's numbers, um, their points less `centre`, their
   * length's speed over the reference speed `vmax` (at most 1), their colours' places.
   */
  setFeet(data: Float64Array, centre: readonly number[], vmax: number): void {
    this.instances?.destroy()
    this.instances = undefined
    const count = data.length / ARROW_FLOATS
    this.total = count
    if (count === 0) return
    const out = new Float32Array(INSTANCE_FLOATS * count)
    for (let k = 0; k < count; k++) {
      const i = ARROW_FLOATS * k
      const o = INSTANCE_FLOATS * k
      for (let a = 0; a < 3; a++) {
        out[o + a] = (data[i + a] ?? 0) - (centre[a] ?? 0)
        out[o + 4 + a] = data[i + 3 + a] ?? 0
      }
      out[o + 3] = Math.min((data[i + 6] ?? 0) / vmax, 1)
      out[o + 7] = speedPlace(data[i + 7] ?? 0, vmax)
      out[o + 8] = Math.min(data[i + 8] ?? 0, FAR)
    }
    this.instances = this.device.createBuffer({
      label: 'arrows',
      size: out.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.device.queue.writeBuffer(this.instances, 0, out)
  }

  /** Writes the uniforms of `frame`, which `encode` draws with. */
  prepare(frame: ArrowFrame): void {
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.viewProj, 0)
    f.set(frame.toEye, 16)
    f[19] = frame.opacity
    const { scale, lift, clip } = frame
    const spacing = scale.spacing
    if (lift) f[20 + lift.axis] = lift.side
    f[23] = GLYPH.shaft * spacing
    f[24] = GLYPH.head * spacing
    f[25] = GLYPH.headLength * spacing
    f[26] = HEADLIGHT.ambient
    f[27] = HEADLIGHT.diffuse
    u[28] = clip?.axis ?? 0
    f[29] = clip?.position ?? 0
    f[30] = clip?.side ?? 0
    f[31] = scale.a
    f[32] = SPEED_SPAN
    this.device.queue.writeBuffer(this.uniforms, 0, data)
  }

  /** Draws the first `count` feet into `pass`, with the uniforms `prepare` wrote. */
  encode(pass: GPURenderPassEncoder, count: number): void {
    const shown = Math.min(count, this.total)
    if (!this.instances || shown === 0) return
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.group)
    pass.setVertexBuffer(0, this.glyph)
    pass.setVertexBuffer(1, this.instances)
    pass.draw(this.glyphVertices, shown)
  }

  destroy(): void {
    this.instances?.destroy()
    this.instances = undefined
    this.uniforms.destroy()
    this.colormap.destroy()
    this.glyph.destroy()
  }
}
