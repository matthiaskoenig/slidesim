// The pass which draws the volume mode's cloud (shaders/volume.wgsl): a panel's texture of the
// field (volume-pass.ts `VolumePass.texture`) ray marched per pixel, front to back, into a target
// of its own, which `encodeComposite` draws (premultiplied) over what the frame drew before it.
// It owns its colormap texture and uniforms.
//
// Two qualities: a frame at rest marches every pixel at steps of half a voxel (at most
// `MAX_STEPS` a ray: a longer ray takes longer steps) into a target of the canvas's size
// (`march`); a frame of a view which moves (the camera turned, the opacity or the clip plane
// dragged: `coarse`) marches a target of half the canvas's size in each direction at steps of 2
// voxels (at most `COARSE_STEPS`, `encodeCoarse`), drawn over the frame upsampled linearly: about
// a sixteenth of the work, so that a large volume turns smoothly; the picture at rest is drawn
// once the view stops.
//
// The march at rest goes in bands of rows of its target, each in a frame of its own submitted
// once the band before it is done, as many rows as take about `BAND_MS` by the times of the
// rows' last bands, scaled by how the band before took against its own (`nextBand`): so that a
// move during it waits for one band only, not for the whole march, which takes seconds on a slow
// device (SwiftShader). The rows' times may be of another view: the rows outside the shadow of
// the box on the target (`shadowOf`) cost next to nothing, and of those in it a march takes few
// in its first band and where it enters the shadow, then at most twice as many in each band. A
// move abandons the bands left; the march at rest after it starts again. A device whose last
// march, scaled by the shadow's area now against then, took less than `BAND_MS` marches in one.
//
// The march is the frame's work: all else of a frame of the volume mode (the surface and the cut
// face in the depth buffer, the lines, the tubes) is a small part of it. The cloud at rest is
// therefore kept, with what it was marched from (the uniforms of `prepare`, the field's texels,
// the colormap, the solids): a frame which changes none of them (a line or a tag's outline shown
// or hidden, the flow arrows, the ink) draws it again without marching.
//
// A pick marches the ray of the picked pixel into one texel of the picks' target per pick
// (`encodePicks`), in the row it is given, as the iso-surfaces' pass does.
//
// The rays end at the opaque things inside the cloud: the depth of each pixel's nearest of them
// (the vessels: tubes.ts `encodeSolids`) is a texture of the canvas's size (`solids`, the far
// plane where there is none), so that the cloud is drawn in front of them only; see-through
// solids are drawn between the cloud beyond them (`march` with `beyond`) and the cloud before
// them.
import { COLORMAP_SIZE } from '../gpu/colormap'
import { PREMULTIPLIED, sameBytes, source } from '../gpu/mesh-pass'
import type { Axis } from '../slice/plane'
import type { Vec3 } from './orbit'
import { VOLUME_EXTINCTION } from './resample'
import volumeShader from './shaders/volume.wgsl?raw'
import logPlace from '../gpu/shaders/log-place.wgsl?raw'
import { DEPTH_FORMAT, PICK_FORMAT, PICKS_PER_FRAME } from './surface-pass'
import { bindGroupLayout, pipelineLayout, renderPipeline, shaderModule } from '../gpu/compiled'

const shader = `${volumeShader}\n${logPlace}`

/** The bytes of the uniforms of shaders/volume.wgsl (212, rounded up to 16). */
const UNIFORM_BYTES = 224
/** The bytes between the uniforms of two picks (the alignment of a dynamic offset). */
const PICK_STRIDE = 256
/** The bytes between the two parts of the rays (`parts`). */
const PART_STRIDE = 256
/** The most samples of a ray at rest, and in a frame of a moving view. */
export const MAX_STEPS = 512
export const COARSE_STEPS = 256
/** The format of the target of a moving view's cloud: premultiplied, without banding. */
const COARSE_FORMAT: GPUTextureFormat = 'rgba16float'
/**
 * The format of the cloud at rest: premultiplied, drawn over the frame a texel a px, with nothing
 * interpolated between its texels, so the canvas's own 8 bits are enough. Its colour and alpha
 * are rounded to 8 bits before the blend as well as after: a pixel lies within about 1 of the
 * 255 of one blended straight from the march (half a step for the colour, half for the alpha
 * times what lies under it).
 */
const REST_FORMAT: GPUTextureFormat = 'rgba8unorm'

/** A texture, and a count of the changes of what it holds: the same count, the same texels. */
export interface Versioned {
  texture: GPUTexture
  version: number
}

/**
 * The longest a band of the march at rest should take, ms: about the most a move waits for its
 * first coarse frame while the cloud at rest is marched (on SwiftShader on 2 CPUs a coarse frame
 * takes about 700 ms itself). Long enough that the bands take about as long as the march in one,
 * as a row costs SwiftShader more in a narrow band: on 2 CPUs, the cloud of 800 x 600 px of
 * render3d.spec.ts in 19 bands as in one, 9.6 s; in 42 bands of 250 ms, 10.5 s.
 */
export const BAND_MS = 500
/**
 * The share of the rows of the first band of a march (`nextBand`): the times of the rows, if any,
 * are of an earlier view, which may have shown its mesh in other rows.
 */
const FIRST_BAND = 1 / 32
/** How much longer or shorter than expected a band may say the rows after it take, at most. */
const MAX_RATIO = 100

/** What a part of the cloud at rest was marched from: all the march reads. */
interface MarchedFrom {
  uniforms: ArrayBuffer
  field: GPUTexture
  fills: number
  colormap: number
  solids: GPUTexture
  solidsVersion: number
}

/**
 * The target of a part of the cloud at rest, its composite's bind group, and the cloud it holds
 * whole (none: nothing known, or a part of one).
 */
interface RestTarget {
  target: GPUTexture
  group: GPUBindGroup
  from: MarchedFrom | undefined
}

/** The parts of the rays: before the solids, beyond them. */
export type Part = 0 | 1

/**
 * A band of the march at rest: its rows, the time they are expected to take, ms, and the scale of
 * the rows' last times in it (`bandEnd`).
 */
export interface BandPlan {
  start: number
  end: number
  estimate: number
  scale: number
}

/**
 * The last band of the march at rest under way, as `nextBand` takes it: whether the march now is
 * of the same cloud (`same`: the same uniforms, texels, colormap and solids), its parts, the
 * height of its target, and how long it took (`ms`; undefined: not timed).
 */
export interface LastBand extends BandPlan {
  same: boolean
  parts: readonly Part[]
  height: number
  ms: number | undefined
}

/**
 * A band of the march at rest as `VolumeDrawPass` keeps it: what it marches, the time of the
 * bands of its march so far (`marchMs`, this one's once it is done), and when the device had done
 * the work submitted before it (`idle`, ms): its time is from then, not that of the work ahead of
 * it (a coarse frame, another panel's).
 */
interface Band extends LastBand {
  from: MarchedFrom
  shadow: Shadow
  marchMs: number
  idle: Promise<number>
}

/**
 * What a march at rest did: nothing (the cloud kept), a band of it (`band`: more to march), or
 * the last band (`marched`: the cloud whole).
 */
export type Marched = 'kept' | 'band' | 'marched'

/**
 * The rows of a target which the part of the cloud's box the clip keeps covers in a view
 * (`shadowOf`), from `top` to `bottom`, and the pixels of the rectangle around it (`area`): a
 * ray outside it misses the box, a row outside it costs the march next to nothing.
 */
export interface Shadow {
  top: number
  bottom: number
  area: number
}

/** The march at rest made whole last: its bands' time together, ms, and its shadow's area. */
export interface LastMarch {
  ms: number
  area: number
}

/**
 * The shadow of the box from `lo` of `size` (the clip's kept part of it: where
 * `(x[axis] - position) side <= 0`) under `viewProj` (column-major) on a target of `viewport`
 * px, a row and a column wider each way; the whole target when a corner lies behind the eye,
 * nothing when the clip keeps nothing.
 */
export function shadowOf(
  viewProj: Float32Array,
  lo: readonly number[],
  size: readonly number[],
  clip: { axis: Axis; position: number; side: 1 | -1 } | undefined,
  viewport: readonly [number, number],
): Shadow {
  const [width, height] = viewport
  const min = [0, 1, 2].map((a) => lo[a] ?? 0)
  const max = [0, 1, 2].map((a) => (lo[a] ?? 0) + (size[a] ?? 0))
  if (clip) {
    if (clip.side > 0) max[clip.axis] = Math.min(max[clip.axis] ?? 0, clip.position)
    else min[clip.axis] = Math.max(min[clip.axis] ?? 0, clip.position)
    if ((max[clip.axis] ?? 0) < (min[clip.axis] ?? 0)) return { top: 0, bottom: 0, area: 0 }
  }
  const m = (row: number, col: number) => viewProj[4 * col + row] ?? 0
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity]
  for (let corner = 0; corner < 8; corner++) {
    const p = [0, 1, 2].map((a) => ((corner >> a) & 1 ? max[a] : min[a]) ?? 0)
    const at = (row: number) =>
      m(row, 0) * (p[0] ?? 0) + m(row, 1) * (p[1] ?? 0) + m(row, 2) * (p[2] ?? 0) + m(row, 3)
    const w = at(3)
    if (w <= 1e-9) return { top: 0, bottom: height, area: width * height }
    const x = ((at(0) / w + 1) / 2) * width
    const y = ((1 - at(1) / w) / 2) * height
    x0 = Math.min(x0, x)
    x1 = Math.max(x1, x)
    y0 = Math.min(y0, y)
    y1 = Math.max(y1, y)
  }
  const clamp = (v: number, n: number) => Math.min(Math.max(v, 0), n)
  const top = clamp(Math.floor(y0) - 1, height)
  const bottom = clamp(Math.ceil(y1) + 1, height)
  const columns = clamp(Math.ceil(x1) + 1, width) - clamp(Math.floor(x0) - 1, width)
  return { top, bottom, area: (bottom - top) * columns }
}

/** The rows from `start` to `end` within `shadow`. */
const inShadow = (start: number, end: number, shadow: Shadow) =>
  Math.max(0, Math.min(end, shadow.bottom) - Math.max(start, shadow.top))

/**
 * The next band of a march at rest of `parts` on a target of `rowMs.length` rows, the box's
 * `shadow` on it: after `last` when that is of the same march (the same cloud, parts and height,
 * not yet whole), else from the top. As many rows as take about `budget` ms (`bandEnd`): those
 * outside the shadow nothing, those in it by `rowMs`, scaled by how much longer than expected the
 * bands before took, as they may be of an earlier view. At most twice the rows in the shadow of
 * `last`; `FIRST_BAND` of the rows (or as many as `last` had, if fewer) where a band enters the
 * shadow, and in the first band of a march. But one band for a device whose last march, its time
 * scaled by the area of the shadow now against then, takes less than `budget`.
 */
export function nextBand(
  rowMs: Float64Array,
  parts: readonly Part[],
  last: LastBand | undefined,
  lastMarch: LastMarch | undefined,
  shadow: Shadow,
  budget: number,
): BandPlan {
  const height = rowMs.length
  const first = Math.ceil(height * FIRST_BAND)
  const goesOn =
    last !== undefined &&
    last.same &&
    last.height === height &&
    last.end < height &&
    last.parts.length === parts.length &&
    last.parts.every((part, k) => part === parts[k])
  if (!goesOn) {
    let expected = Infinity
    if (lastMarch && lastMarch.area > 0) expected = (lastMarch.ms * shadow.area) / lastMarch.area
    else if (lastMarch && shadow.area === 0) expected = lastMarch.ms
    return bandEnd(rowMs, 0, budget, shadow, expected < budget ? height : first)
  }
  const ratio = last.ms !== undefined && last.estimate > 0 ? last.ms / last.estimate : 1
  const scale = last.scale * Math.min(Math.max(ratio, 1 / MAX_RATIO), MAX_RATIO)
  const before = inShadow(last.start, last.end, shadow)
  const cap = before > 0 ? 2 * before : Math.min(first, last.end - last.start)
  return bandEnd(rowMs, last.end, budget, shadow, cap, scale)
}

/**
 * The band of the march at rest from row `start` of a target of `rowMs.length` rows: as many rows
 * as take `budget` ms, at least one, and at most `cap` of them in `shadow`. A row outside it takes
 * nothing; one in it as long as it took in its last band (NaN: never timed, nothing) times
 * `scale`, but no less than the row before the band when that is in the shadow too: timed in this
 * march, of this view.
 */
export function bandEnd(
  rowMs: Float64Array,
  start: number,
  budget: number,
  shadow: Shadow,
  cap: number,
  scale = 1,
): BandPlan {
  const height = rowMs.length
  const inside = (row: number) => row >= shadow.top && row < shadow.bottom
  const before = start > 0 && inside(start - 1) ? (rowMs[start - 1] ?? NaN) : NaN
  const floor = Number.isNaN(before) ? 0 : before
  let end = start
  let estimate = 0
  let shaded = 0
  while (end < height) {
    let row = 0
    if (inside(end)) {
      if (shaded >= Math.max(cap, 1)) break
      const ms = rowMs[end] ?? NaN
      row = Math.max(Number.isNaN(ms) ? 0 : ms * scale, floor)
    }
    if (estimate + row > budget && end > start) break
    estimate += row
    if (inside(end)) shaded++
    end++
  }
  return { start, end, estimate, scale }
}

/**
 * The band of rows `start` to `end` of `rowMs` took `ms`: the same time for each of its rows in
 * `shadow`, nothing for the others (all alike when none is in it).
 */
export function timeBand(
  rowMs: Float64Array,
  start: number,
  end: number,
  ms: number,
  shadow: Shadow,
): void {
  const shaded = inShadow(start, end, shadow)
  if (shaded === 0) {
    rowMs.fill(ms / (end - start), start, end)
    return
  }
  rowMs.fill(0, start, end)
  rowMs.fill(ms / shaded, Math.max(start, shadow.top), Math.min(end, shadow.bottom))
}

/** What a frame draws the cloud with. */
export interface VolumeFrame {
  /** World to clip and back, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  invViewProj: Float32Array
  /** The box of the texture, relative to the mesh's centre: its lowest corner and its size. */
  lo: Vec3
  size: Vec3
  /** The voxels on each axis. */
  grid: readonly [number, number, number]
  /** The scale of the cloud's opacity, 0 to 1. */
  opacity: number
  /** The colour range. */
  range: readonly [number, number]
  /** The scale of the colours: hi / lo of the range of a log one, 0 linear (range.ts `logRatio`). */
  logRatio: number
  /** The clip (none: the whole box), as the surface's. */
  clip: { axis: Axis; position: number; side: 1 | -1 } | undefined
  /** The canvas, device px. */
  viewport: readonly [number, number]
  /** A frame of a moving view: half the resolution, longer steps. */
  coarse: boolean
}

/**
 * The smallest edge of a voxel of `grid` over a box of `size` (an axis without extent left out),
 * and the step of a ray at rest: half of it.
 */
export function voxelStep(
  size: readonly number[],
  grid: readonly number[],
): { voxel: number; step: number } {
  let voxel = Infinity
  for (let a = 0; a < 3; a++) {
    const edge = (size[a] ?? 0) / (grid[a] ?? 1)
    if (edge > 0) voxel = Math.min(voxel, edge)
  }
  if (!Number.isFinite(voxel)) voxel = 1
  return { voxel, step: voxel / 2 }
}

/**
 * The density per um of the highest value at full opacity in a box of `size` um: per its mean
 * chord, `4 V / S` (an axis without extent left out: the chord of the rectangle or the segment).
 */
export function extinctionOf(size: readonly number[]): number {
  const sides = size.filter((s) => s > 0)
  if (sides.length === 0) return 0
  const [a = 0, b = 0, c = 0] = sides
  // in 3D 4 V / S; in 2D (pi A / P, Cauchy's of the plane) and 1D the length, as limits
  const chord =
    sides.length === 3
      ? (4 * a * b * c) / (2 * (a * b + b * c + c * a))
      : sides.length === 2
        ? (Math.PI * a * b) / (2 * (a + b))
        : a
  return VOLUME_EXTINCTION / chord
}

/** The size of the target of a moving view's cloud on a canvas of `width` x `height`. */
const coarseSize = (width: number, height: number): [number, number] => [
  Math.max(Math.ceil(width / 2), 1),
  Math.max(Math.ceil(height / 2), 1),
]

/**
 * Draws a cloud marched into a target over the frame (premultiplied): a moving view's upsampled
 * (`fs`, linear between its texels), the one at rest a texel a px (`fs_rest`).
 */
const COMPOSITE = `
@group(0) @binding(0) var cloud: texture_2d<f32>;
@group(0) @binding(1) var cloud_sampler: sampler;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  // a texel of the target is 2 x 2 px of the canvas
  let uv = position.xy / (2.0 * vec2f(textureDimensions(cloud)));
  return textureSampleLevel(cloud, cloud_sampler, uv, 0.0);
}

@fragment
fn fs_rest(@builtin(position) position: vec4f) -> @location(0) vec4f {
  return textureLoad(cloud, vec2i(position.xy), 0);
}
`

export class VolumeDrawPass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  private readonly restPipeline: GPURenderPipeline
  private readonly coarsePipeline: GPURenderPipeline
  private readonly compositePipeline: GPURenderPipeline
  private readonly restCompositePipeline: GPURenderPipeline
  private readonly pickPipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly colormap: GPUTexture
  private readonly sampler: GPUSampler
  private readonly pickGroup: GPUBindGroup
  /** The part of the rays marched: before the solids (at 0), beyond them (at `PART_STRIDE`). */
  private readonly parts: GPUBuffer
  /** The bind group of the texture and the solids drawn last. */
  private group: { texture: GPUTexture; solids: GPUTexture; group: GPUBindGroup } | undefined
  /** The target of a moving view's cloud, of the last size, and its composite's bind group. */
  private coarse: { target: GPUTexture; group: GPUBindGroup } | undefined
  /** The cloud at rest: the rays' parts before the solids, and beyond them (`march`). */
  private readonly rest: [RestTarget | undefined, RestTarget | undefined] = [undefined, undefined]
  /**
   * The march at rest under way: the last band submitted of one not yet whole (its rows from 0 to
   * `end` are in the targets of its parts).
   */
  private underway: Band | undefined
  /** The band `march` encoded, until it is submitted (`submitted`). */
  private encoded: Band | undefined
  /** The time each row of the targets at rest took in its last band, ms (`nextBand`). */
  private rowMs = new Float64Array(0)
  /** The last march at rest made whole: its bands' time together, its shadow (`nextBand`). */
  private lastMarch: LastMarch | undefined
  /** The shadow of the box in the view of the last `prepare` (`nextBand`). */
  private shadow: Shadow = { top: 0, bottom: 0, area: 0 }
  /** The uniforms of the last `prepare`. */
  private prepared: ArrayBuffer | undefined
  /** The tables written to the colormap (`setColormap`). */
  private colormaps = 0

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const fragment = GPUShaderStage.FRAGMENT
    this.layout = bindGroupLayout(device, {
      label: 'volume draw',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: fragment,
          texture: { sampleType: 'unfilterable-float', viewDimension: '3d' },
        },
        { binding: 2, visibility: fragment, texture: {} },
        { binding: 3, visibility: fragment, sampler: {} },
        { binding: 4, visibility: fragment, texture: { sampleType: 'depth' } },
        { binding: 5, visibility: fragment, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    this.pickLayout = bindGroupLayout(device, {
      label: 'volume pick',
      entries: [
        { binding: 0, visibility: fragment, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    const module = shaderModule(device, { label: 'volume draw', code: shader })
    const layout = (pick: boolean) =>
      pipelineLayout(device, {
        bindGroupLayouts: pick ? [this.layout, this.pickLayout] : [this.layout],
      })
    // the cloud is not in the depth buffer; a pick writes the depth it reached
    const depth = (write: boolean): GPUDepthStencilState => ({
      format: DEPTH_FORMAT,
      depthWriteEnabled: write,
      depthCompare: 'always',
    })
    this.restPipeline = renderPipeline(device, {
      label: 'volume rest',
      layout: layout(false),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: REST_FORMAT }] },
    })
    this.coarsePipeline = renderPipeline(device, {
      label: 'volume coarse',
      layout: layout(false),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: COARSE_FORMAT }] },
    })
    this.pickPipeline = renderPipeline(device, {
      label: 'volume pick',
      layout: layout(true),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] },
      depthStencil: depth(true),
    })
    const composite = shaderModule(device, { label: 'volume composite', code: COMPOSITE })
    const compositeOf = (entryPoint: string) =>
      renderPipeline(device, {
        label: `volume composite ${entryPoint}`,
        layout: 'auto',
        vertex: { module: composite, entryPoint: 'vs' },
        fragment: { module: composite, entryPoint, targets: [{ format, blend: PREMULTIPLIED }] },
        depthStencil: depth(false),
        multisample: { count: sampleCount },
      })
    this.compositePipeline = compositeOf('fs')
    this.restCompositePipeline = compositeOf('fs_rest')
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('volume draw uniforms', UNIFORM_BYTES)
    this.parts = uniforms('volume parts', 2 * PART_STRIDE)
    device.queue.writeBuffer(this.parts, PART_STRIDE, Uint32Array.of(1, 0, 0, 0))
    this.pickUniforms = uniforms('volume pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.colormap = device.createTexture({
      label: 'volume colormap',
      size: [COLORMAP_SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    // as the surface's: linear between the entries, the sRGB bytes as they are
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.pickGroup = device.createBindGroup({
      label: 'volume pick',
      layout: this.pickLayout,
      entries: [{ binding: 0, resource: { buffer: this.pickUniforms, size: 16 } }],
    })
  }

  /** Whether a march at rest is under way: bands of it marched, not all. */
  get marching(): boolean {
    return this.underway !== undefined
  }

  /** A table of `colormap.ts`: 256 RGBA entries. */
  setColormap(table: Uint8Array): void {
    this.device.queue.writeTexture(
      { texture: this.colormap },
      source(table),
      { bytesPerRow: COLORMAP_SIZE * 4 },
      [COLORMAP_SIZE, 1],
    )
    this.colormaps++
  }

  /** Writes the uniforms of `frame`, which the draws and picks of the frame use. */
  prepare(frame: VolumeFrame): void {
    const data = new ArrayBuffer(UNIFORM_BYTES)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    f.set(frame.invViewProj, 0)
    f.set(frame.viewProj, 16)
    const { voxel, step } = voxelStep(frame.size, frame.grid)
    f.set(frame.lo, 32)
    f[35] = frame.coarse ? 2 * voxel : step
    f.set(frame.size, 36)
    f[39] = extinctionOf(frame.size)
    f.set(frame.grid, 40)
    f[43] = frame.opacity
    const [width, height] = frame.viewport
    // a texel of the coarse target is 2 x 2 px: its centres on the canvas's grid of 2 px. Half
    // the canvas, not the target's size (`coarseSize`, which rounds up): the composite samples
    // texel i at canvas px 2 i + 1, where the march must put it; on an odd canvas the target's
    // last texel lies half outside the canvas
    f.set(frame.coarse ? [width / 2, height / 2] : [width, height], 44)
    f[46] = frame.range[0]
    f[47] = frame.range[1] - frame.range[0]
    const clip = frame.clip
    u[48] = clip?.axis ?? 0
    f[49] = clip?.position ?? 0
    f[50] = clip?.side ?? 0
    u[51] = frame.coarse ? COARSE_STEPS : MAX_STEPS
    f[52] = frame.logRatio
    this.device.queue.writeBuffer(this.uniforms, 0, data)
    this.prepared = data
    if (!frame.coarse) {
      this.shadow = shadowOf(frame.viewProj, frame.lo, frame.size, clip, frame.viewport)
    }
  }

  /**
   * Marches the next band of the cloud at rest of `field` (r32float, the frame's grid), its rays
   * ending at the depth of `solids` (`DEPTH_FORMAT`, one sample, the canvas's size), into a
   * target of the canvas's size (`width` x `height` device px), in a pass of its own in
   * `encoder`, after `prepare` of a frame at rest; `beyond`: the rays' parts beyond the solids as
   * well (none where there is none), into a target of their own. `encodeComposite` draws them
   * over the frame once they are whole (`marched`). A part whose target holds the cloud of the
   * same uniforms, texels, colormap and solids (known once `submitted` is called after the
   * encoder's work is) is not marched again; a march under way of the same goes on where its last
   * band ended, another starts again at the top.
   */
  march(
    encoder: GPUCommandEncoder,
    field: Versioned,
    solids: Versioned,
    width: number,
    height: number,
    beyond: boolean,
  ): Marched {
    const uniforms = this.prepared
    if (!uniforms) throw new Error('the cloud marched before its frame was prepared')
    const from: MarchedFrom = {
      uniforms,
      field: field.texture,
      fills: field.version,
      colormap: this.colormaps,
      solids: solids.texture,
      solidsVersion: solids.version,
    }
    if (!beyond) this.dropRest(1)
    const parts = (beyond ? ([0, 1] as const) : ([0] as const)).filter((part) => {
      const rest = this.restTarget(part, width, height)
      return !(rest.from && sameMarch(rest.from, from))
    })
    this.encoded = undefined
    if (parts.length === 0) return 'kept'
    const on = this.underway
    if (this.rowMs.length !== height) this.rowMs = new Float64Array(height).fill(NaN)
    const last = on && { ...on, same: sameMarch(on.from, from) }
    const shadow = this.shadow
    const plan = nextBand(this.rowMs, parts, last, this.lastMarch, shadow, BAND_MS)
    const { start, end } = plan
    for (const part of parts) {
      const rest = this.restTarget(part, width, height)
      const pass = encoder.beginRenderPass({
        label: 'volume rest',
        colorAttachments: [
          {
            view: rest.target.createView(),
            clearValue: [0, 0, 0, 0],
            // the rows of the bands before kept
            loadOp: start === 0 ? 'clear' : 'load',
            storeOp: 'store',
          },
        ],
      })
      pass.setPipeline(this.restPipeline)
      pass.setBindGroup(0, this.bind(field.texture, solids.texture), [part * PART_STRIDE])
      pass.setScissorRect(0, start, width, end - start)
      pass.draw(3)
      pass.end()
      // what it holds is known once the march is submitted
      rest.from = undefined
    }
    // done once the work submitted before it is (in the order of submission)
    const now = () => performance.now()
    const idle = this.device.queue.onSubmittedWorkDone().then(now, now)
    const marchMs = start > 0 && on ? on.marchMs : 0
    const band = { ...plan, from, parts, height, shadow, same: true, marchMs, idle }
    this.encoded = { ...band, ms: undefined }
    return end === height ? 'marched' : 'band'
  }

  /**
   * The work of `encoder` given to `march` was submitted: its targets hold what it marched, whole
   * after its last band. A band encoded and never submitted (the frame failed before) is marched
   * again. Resolves once the device has done the work, the band's rows timed.
   */
  submitted(): Promise<void> {
    const band = this.encoded
    this.encoded = undefined
    if (!band) return Promise.resolve()
    if (band.end === band.height) {
      for (const part of band.parts) {
        const rest = this.rest[part]
        if (rest) rest.from = band.from
      }
      this.underway = undefined
    } else {
      this.underway = band
    }
    const submitted = performance.now()
    const rowMs = this.rowMs
    const done = this.device.queue.onSubmittedWorkDone()
    return Promise.all([band.idle, done]).then(
      ([idle]) => {
        const ms = performance.now() - Math.max(submitted, idle)
        band.ms = ms
        band.marchMs += ms
        if (band.end === band.height) {
          this.lastMarch = { ms: band.marchMs, area: band.shadow.area }
        }
        if (this.rowMs === rowMs) timeBand(rowMs, band.start, band.end, ms, band.shadow)
      },
      () => undefined,
    )
  }

  /**
   * Marches the cloud of `texture` of a moving view into the target of half the canvas's size
   * (`width` x `height` device px), in a pass of its own in `encoder`, after `prepare` of a
   * `coarse` frame; `encodeComposite` draws it over the frame.
   */
  encodeCoarse(
    encoder: GPUCommandEncoder,
    texture: GPUTexture,
    solids: GPUTexture,
    width: number,
    height: number,
  ): void {
    const [w, h] = coarseSize(width, height)
    if (this.coarse?.target.width !== w || this.coarse.target.height !== h) {
      this.coarse?.target.destroy()
      const target = this.device.createTexture({
        label: 'volume coarse',
        size: [w, h],
        format: COARSE_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
      this.coarse = {
        target,
        group: this.device.createBindGroup({
          label: 'volume composite',
          layout: this.compositePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: target.createView() },
            { binding: 1, resource: this.sampler },
          ],
        }),
      }
    }
    const pass = encoder.beginRenderPass({
      label: 'volume coarse',
      colorAttachments: [
        {
          view: this.coarse.target.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
    pass.setPipeline(this.coarsePipeline)
    pass.setBindGroup(0, this.bind(texture, solids), [0])
    pass.draw(3)
    pass.end()
  }

  /**
   * Draws a cloud marched over `pass`: that of `encodeCoarse` upsampled (`coarse`), or a part of
   * the one at rest of `march`, a texel a px (`front`: before the solids; `beyond` them).
   */
  encodeComposite(pass: GPURenderPassEncoder, cloud: 'coarse' | 'front' | 'beyond'): void {
    const drawn = cloud === 'coarse' ? this.coarse : this.rest[cloud === 'front' ? 0 : 1]
    if (!drawn) return
    pass.setPipeline(cloud === 'coarse' ? this.compositePipeline : this.restCompositePipeline)
    pass.setBindGroup(0, drawn.group)
    pass.draw(3)
  }

  /**
   * Marches the rays of the picks of `pixels` (device px of the canvas of `size`): texel
   * `(k, row)` of a `PICK_FORMAT` target gets the depth where the cloud of pick k's pixel reaches
   * half its opacity and the id 4 (`PICKED.volume`), or nothing. Call it after `prepare` of the
   * same frame.
   */
  encodePicks(
    pass: GPURenderPassEncoder,
    texture: GPUTexture,
    solids: GPUTexture,
    pixels: readonly (readonly [number, number])[],
    size: readonly [number, number],
    row: number,
  ): void {
    if (pixels.length > PICKS_PER_FRAME) throw new Error('too many picks for one frame')
    const [width, height] = size
    const data = new Float32Array((PICK_STRIDE / 4) * Math.max(pixels.length, 1))
    pixels.forEach(([x, y], k) => {
      data.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2], (PICK_STRIDE / 4) * k)
    })
    this.device.queue.writeBuffer(this.pickUniforms, 0, data)
    pass.setPipeline(this.pickPipeline)
    pass.setBindGroup(0, this.bind(texture, solids), [0])
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.draw(3)
    })
  }

  destroy(): void {
    this.uniforms.destroy()
    this.parts.destroy()
    this.pickUniforms.destroy()
    this.colormap.destroy()
    this.coarse?.target.destroy()
    this.coarse = undefined
    this.dropRest(0)
    this.dropRest(1)
  }

  /** The target of `part` of the cloud at rest, of `width` x `height` px. */
  private restTarget(part: Part, width: number, height: number): RestTarget {
    const now = this.rest[part]
    if (now?.target.width === width && now.target.height === height) return now
    this.dropRest(part)
    const target = this.device.createTexture({
      label: part === 0 ? 'volume rest' : 'volume rest beyond',
      size: [width, height],
      format: REST_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
    const made: RestTarget = {
      target,
      group: this.device.createBindGroup({
        label: 'volume rest composite',
        layout: this.restCompositePipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: target.createView() }],
      }),
      from: undefined,
    }
    this.rest[part] = made
    return made
  }

  private dropRest(part: Part): void {
    this.rest[part]?.target.destroy()
    this.rest[part] = undefined
    // the rows of its bands gone
    if (this.underway?.parts.includes(part)) this.underway = undefined
  }

  private bind(texture: GPUTexture, solids: GPUTexture): GPUBindGroup {
    if (this.group?.texture !== texture || this.group.solids !== solids) {
      this.group = {
        texture,
        solids,
        group: this.device.createBindGroup({
          label: 'volume draw',
          layout: this.layout,
          entries: [
            { binding: 0, resource: { buffer: this.uniforms } },
            { binding: 1, resource: texture.createView() },
            { binding: 2, resource: this.colormap.createView() },
            { binding: 3, resource: this.sampler },
            { binding: 4, resource: solids.createView() },
            { binding: 5, resource: { buffer: this.parts, size: 16 } },
          ],
        }),
      }
    }
    return this.group.group
  }
}

/** Whether two marches read the same: the same cloud. */
function sameMarch(a: MarchedFrom, b: MarchedFrom): boolean {
  return (
    a.field === b.field &&
    a.fills === b.fills &&
    a.colormap === b.colormap &&
    a.solids === b.solids &&
    a.solidsVersion === b.solidsVersion &&
    sameBytes(a.uniforms, b.uniforms)
  )
}
