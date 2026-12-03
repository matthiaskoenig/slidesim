// The vessel trees in the 3D view: a lit tube along each segment of a result's trees
// (`Vessels`), coloured by its tree, cut by the mesh's box and the clip plane
// (shaders/tube.wgsl). `tubeSet` makes the tubes on the CPU, once per result: the segments which
// reach into the box (the trees reach beyond it), each a round cone from its own radius at its
// start to that of the widest segment of its tree which continues from its end (tapered where
// the radii of joined segments differ; a cylinder otherwise), its ends rounded, so that the
// segments of a tree join without a gap. `TubePass` draws them, instanced (one box of 12
// triangles per tube, the tube traced in it per sample), on the mesh's centre as the surface is.
//
// Opaque (the default) the tubes are drawn as any surface, before the tissue's, which a
// see-through tissue then blends over: so they show through it at any of its opacities, and
// hide what lies behind them. See-through (`setOpacity` < 1) only the nearest layer of the tubes
// is blended, whatever the order of their boxes: their depth first, then their colour where the
// depth is theirs. The caps on the clip plane are drawn again after the cut face, over it
// (`encode` with `caps`). In the volume mode the renderer draws their depth into a texture of its
// own as well (`encodeSolids`), at which the cloud's rays end.
//
// A pick reads the depth of the tube under a pixel and its id, `PICKED.vessel` plus the index of
// its segment in the result's trees.
import { PREMULTIPLIED } from '../gpu/mesh-pass'
import { HEADLIGHT, TAG_COLOURS, tagColour } from '../gpu/style'
import type { Box3 } from '../slice/plane'
import type { Vessels } from '../source/types'
import shader from './shaders/tube.wgsl?raw'
import { DEPTH_FORMAT, PICK_FORMAT, PICKS_PER_FRAME, type SurfaceFrame } from './surface-pass'

/** The most trees a result may have: the filter of the trees shown is a bit per tree. */
export const MAX_TREES = 32

/** The colour of each tree of the liver: that of its walls (arterial, portal, venous, biliary). */
const TREE_COLOURS: Record<string, readonly [number, number, number]> = {
  A: TAG_COLOURS.A_terminal ?? [230, 57, 70],
  P: TAG_COLOURS.P_terminal ?? [190, 70, 230],
  V: TAG_COLOURS.V_terminal ?? [60, 110, 250],
  B: TAG_COLOURS.block ?? [126, 231, 135],
}

/** The names of the trees of the liver. */
const TREE_LABELS: Record<string, string> = {
  A: 'Arterial',
  P: 'Portal',
  V: 'Venous',
  B: 'Biliary',
}

/**
 * The colour of tree `name` among a result's `trees`, sRGB bytes: that of its walls for the trees
 * of the liver, else one of the colours of the other tags (style.ts `tagColour`), each its own.
 */
export function treeColour(
  name: string,
  trees: readonly string[],
): readonly [number, number, number] {
  return (
    TREE_COLOURS[name] ??
    tagColour(
      name,
      trees.filter((n) => !(n in TREE_COLOURS)),
    )
  )
}

/** The name of tree `name` (`A`: Arterial); another by its own name. */
export function treeLabel(name: string): string {
  return TREE_LABELS[name] ?? name
}

/** A segment of the trees picked: its index in the result's trees, its tree, its radius. */
export interface VesselHit {
  segment: number
  /** The name of its tree (`A`). */
  tree: string
  /** um. */
  radius: number
}

/** The tubes of the segments of a result's trees which reach into the mesh's box. */
export interface TubeSet {
  /** `[count, 8]` um: the start and its radius, the end and its radius (`ax ay az ra bx by bz rb`). */
  geometry: Float64Array
  /** `[count]` the tree of each, its index in the result's trees. */
  tree: Uint32Array
  /** `[count]` the segment of each, its index in the result's trees. */
  segment: Uint32Array
  count: number
}

/**
 * The tubes of `vessels` within `box`: the segments whose tube reaches into it (a segment whose
 * numbers are not finite, or whose radius is not above 0, is none), each from its radius at its
 * start to that of the widest segment of its tree which starts where it ends (its own where none
 * does). Throws for more than `MAX_TREES` trees.
 */
export function tubeSet(vessels: Vessels, box: Box3): TubeSet {
  const { start, end, radius, tree, trees } = vessels
  if (trees.length > MAX_TREES) {
    throw new Error(
      `the 3D view draws at most ${String(MAX_TREES)} trees, not ${String(trees.length)}`,
    )
  }
  const n = radius.length
  const key = (points: Float64Array, k: number) =>
    `${String(tree[k])}:${String(points[3 * k])},${String(points[3 * k + 1])},${String(points[3 * k + 2])}`
  /** The widest radius of a segment starting at each node of each tree. */
  const widest = new Map<string, number>()
  for (let k = 0; k < n; k++) {
    const r = radius[k] ?? 0
    const at = key(start, k)
    if (r > (widest.get(at) ?? 0)) widest.set(at, r)
  }
  const geometry = new Float64Array(8 * n)
  const trees_ = new Uint32Array(n)
  const segment = new Uint32Array(n)
  let count = 0
  for (let k = 0; k < n; k++) {
    const ra = radius[k] ?? NaN
    const rb = widest.get(key(end, k)) ?? ra
    const a = [start[3 * k] ?? NaN, start[3 * k + 1] ?? NaN, start[3 * k + 2] ?? NaN]
    const b = [end[3 * k] ?? NaN, end[3 * k + 1] ?? NaN, end[3 * k + 2] ?? NaN]
    if (![...a, ...b, ra].every(Number.isFinite) || !(ra > 0)) continue
    const reach = Math.max(ra, rb)
    let inside = true
    for (let axis = 0; axis < 3; axis++) {
      const lo = Math.min(a[axis] ?? 0, b[axis] ?? 0) - reach
      const hi = Math.max(a[axis] ?? 0, b[axis] ?? 0) + reach
      if (hi < box.min[axis as 0] || lo > box.max[axis as 0]) inside = false
    }
    if (!inside) continue
    geometry.set(
      [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0, ra, b[0] ?? 0, b[1] ?? 0, b[2] ?? 0, rb],
      8 * count,
    )
    trees_[count] = tree[k] ?? 0
    segment[count] = k
    count++
  }
  return {
    geometry: geometry.slice(0, 8 * count),
    tree: trees_.slice(0, count),
    segment: segment.slice(0, count),
    count,
  }
}

/** The bytes of a tube on the device (tube.wgsl `Tube`). */
const TUBE_BYTES = 48
/** The bytes of the uniforms of tube.wgsl (148, rounded up to 16). */
const UNIFORM_BYTES = 160
/** The bytes between the uniforms of the two draws of a frame (the alignment of an offset). */
const UNIFORM_STRIDE = 256
/** The bytes between the uniforms of two picks. */
const PICK_STRIDE = 256
/** The vertices of a tube's box: 12 triangles. */
const BOX_VERTICES = 36

/** What a frame draws the tubes with. */
export interface TubeFrame {
  /** World to clip, column-major, the world relative to the mesh's centre. */
  viewProj: Float32Array
  /** The eye, relative to the mesh's centre. */
  eye: readonly [number, number, number]
  /** The unit vector towards the camera. */
  toEye: readonly [number, number, number]
  /** The mesh's box, relative to its centre: the tubes are cut by it. */
  box: Box3
  /** The clip, as the surface's (`SurfaceFrame.clip`). */
  clip: SurfaceFrame['clip']
  /** How far a cap is brought towards the eye, um. */
  lift: number
}

export class TubePass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  /** Opaque; the depth of the see-through ones, and their colour at it; picks; their depth alone. */
  private readonly opaque: GPURenderPipeline
  private readonly depth: GPURenderPipeline
  private readonly blended: GPURenderPipeline
  private readonly pick: GPURenderPipeline
  private readonly solids: GPURenderPipeline
  /** The uniforms of a frame's draws: all of the tubes, and the caps on the clip plane only. */
  private readonly uniforms: GPUBuffer
  private readonly colours: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly pickGroup: GPUBindGroup
  private tubes: { buffer: GPUBuffer; count: number; group: GPUBindGroup } | undefined
  private trees = 0
  private opacity = 1

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
  ) {
    const vertex = GPUShaderStage.VERTEX
    const fragment = GPUShaderStage.FRAGMENT
    this.layout = device.createBindGroupLayout({
      label: 'tubes',
      entries: [
        {
          binding: 0,
          visibility: vertex | fragment,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        { binding: 1, visibility: vertex | fragment, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: fragment, buffer: { type: 'uniform' } },
      ],
    })
    this.pickLayout = device.createBindGroupLayout({
      label: 'tube pick',
      entries: [
        { binding: 0, visibility: vertex, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    })
    const module = device.createShaderModule({ label: 'tubes', code: shader })
    const layout = (pick: boolean) =>
      device.createPipelineLayout({
        bindGroupLayouts: pick ? [this.layout, this.pickLayout] : [this.layout],
      })
    const pipeline = (
      label: string,
      fragment: GPUFragmentState,
      depthStencil: Omit<GPUDepthStencilState, 'format'>,
      samples: number,
      pick = false,
    ) =>
      device.createRenderPipeline({
        label,
        layout: layout(pick),
        vertex: { module, entryPoint: pick ? 'vs_pick' : 'vs' },
        fragment,
        // the far faces of the boxes: an eye inside one still sees its tube
        primitive: { topology: 'triangle-list', cullMode: 'front', frontFace: 'ccw' },
        depthStencil: { format: DEPTH_FORMAT, ...depthStencil },
        multisample: { count: samples },
      })
    const write = { depthWriteEnabled: true, depthCompare: 'less' } as const
    this.opaque = pipeline(
      'tubes',
      { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      write,
      sampleCount,
    )
    this.depth = pipeline(
      'tubes depth',
      { module, entryPoint: 'fs_depth', targets: [{ format, writeMask: 0 }] },
      write,
      sampleCount,
    )
    this.blended = pipeline(
      'tubes see-through',
      { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      { depthWriteEnabled: false, depthCompare: 'equal' },
      sampleCount,
    )
    this.pick = pipeline(
      'tubes pick',
      { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] },
      write,
      1,
      true,
    )
    this.solids = pipeline(
      'tubes solids',
      { module, entryPoint: 'fs_depth', targets: [] },
      write,
      1,
    )
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('tube uniforms', 2 * UNIFORM_STRIDE)
    this.colours = uniforms('tree colours', 16 * MAX_TREES)
    this.pickUniforms = uniforms('tube pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.pickGroup = device.createBindGroup({
      label: 'tube pick',
      layout: this.pickLayout,
      entries: [{ binding: 0, resource: { buffer: this.pickUniforms, size: 16 } }],
    })
  }

  /** The tubes of `set`, relative to the mesh's `centre`; none: nothing is drawn. */
  setTubes(set: TubeSet | undefined, centre: readonly number[]): void {
    this.tubes?.buffer.destroy()
    this.tubes = undefined
    if (!set || set.count === 0) return
    const data = new ArrayBuffer(TUBE_BYTES * set.count)
    const f = new Float32Array(data)
    const u = new Uint32Array(data)
    const [cx = 0, cy = 0, cz = 0] = centre
    for (let k = 0; k < set.count; k++) {
      const g = set.geometry.subarray(8 * k, 8 * k + 8)
      const o = (TUBE_BYTES / 4) * k
      f[o] = (g[0] ?? 0) - cx
      f[o + 1] = (g[1] ?? 0) - cy
      f[o + 2] = (g[2] ?? 0) - cz
      f[o + 3] = g[3] ?? 0
      f[o + 4] = (g[4] ?? 0) - cx
      f[o + 5] = (g[5] ?? 0) - cy
      f[o + 6] = (g[6] ?? 0) - cz
      f[o + 7] = g[7] ?? 0
      u[o + 8] = set.tree[k] ?? 0
      u[o + 9] = set.segment[k] ?? 0
    }
    const buffer = this.device.createBuffer({
      label: 'tubes',
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.device.queue.writeBuffer(buffer, 0, data)
    const group = this.device.createBindGroup({
      label: 'tubes',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniforms, size: UNIFORM_BYTES } },
        { binding: 1, resource: { buffer } },
        { binding: 2, resource: { buffer: this.colours } },
      ],
    })
    this.tubes = { buffer, count: set.count, group }
  }

  /** The colour of each tree, sRGB bytes, by its index. */
  setColours(colours: readonly (readonly [number, number, number])[]): void {
    const data = new Float32Array(4 * MAX_TREES)
    colours.slice(0, MAX_TREES).forEach(([r, g, b], k) => {
      data.set([r / 255, g / 255, b / 255, 1], 4 * k)
    })
    this.device.queue.writeBuffer(this.colours, 0, data)
  }

  /** The trees shown: bit k for tree k. */
  setTrees(mask: number): void {
    this.trees = mask >>> 0
  }

  /** The tubes' opacity, 0 to 1. */
  setOpacity(opacity: number): void {
    this.opacity = opacity
  }

  /** Whether a frame draws any tube (and a pick reads them): some, of a tree shown, not clear. */
  get shown(): boolean {
    return this.tubes !== undefined && this.trees !== 0 && this.opacity > 0
  }

  /** Writes the uniforms of `frame`, which its draws, picks and solids use. */
  prepare(frame: TubeFrame): void {
    if (!this.shown) return
    const data = new ArrayBuffer(2 * UNIFORM_STRIDE)
    for (const caps of [0, 1]) {
      const f = new Float32Array(data, caps * UNIFORM_STRIDE, UNIFORM_BYTES / 4)
      const u = new Uint32Array(data, caps * UNIFORM_STRIDE, UNIFORM_BYTES / 4)
      f.set(frame.viewProj, 0)
      f.set(frame.eye, 16)
      f[19] = this.opacity
      f.set(frame.toEye, 20)
      f[23] = HEADLIGHT.ambient
      f.set(frame.box.min, 24)
      f[27] = HEADLIGHT.diffuse
      f.set(frame.box.max, 28)
      const clip = frame.clip
      u[31] = clip?.axis ?? 0
      f[32] = clip?.position ?? 0
      f[33] = clip?.side ?? 0
      u[34] = this.trees
      u[35] = caps
      f[36] = frame.lift
    }
    this.device.queue.writeBuffer(this.uniforms, 0, data)
  }

  /**
   * Draws the tubes into `pass` (of the frame's colour and depth), after `prepare`; `caps`: the
   * caps on the clip plane only, over the cut face drawn before them.
   */
  encode(pass: GPURenderPassEncoder, caps = false): void {
    const tubes = this.tubes
    if (!tubes || !this.shown) return
    const offset = caps ? UNIFORM_STRIDE : 0
    pass.setBindGroup(0, tubes.group, [offset])
    const pipelines = this.opacity < 1 ? [this.depth, this.blended] : [this.opaque]
    for (const pipeline of pipelines) {
      pass.setPipeline(pipeline)
      pass.draw(BOX_VERTICES, tubes.count)
    }
  }

  /**
   * Draws the depth of the tubes alone into `depth` (`DEPTH_FORMAT`, one sample), in a pass of its
   * own in `encoder`, after `prepare`: cleared to the far plane where there is none.
   */
  encodeSolids(encoder: GPUCommandEncoder, depth: GPUTexture): void {
    const pass = encoder.beginRenderPass({
      label: 'tube solids',
      colorAttachments: [],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    })
    const tubes = this.tubes
    if (tubes && this.shown) {
      pass.setPipeline(this.solids)
      pass.setBindGroup(0, tubes.group, [0])
      pass.draw(BOX_VERTICES, tubes.count)
    }
    pass.end()
  }

  /**
   * Draws the tubes for the picks of `pixels` (device px of the canvas of `size`) into a pass of
   * the picks: texel `(k, row)` of a `PICK_FORMAT` target gets the depth of the tube pick k's pixel
   * shows nearest and its id, or nothing. Call it after `prepare` of the same frame.
   */
  encodePicks(
    pass: GPURenderPassEncoder,
    pixels: readonly (readonly [number, number])[],
    size: readonly [number, number],
    row: number,
  ): void {
    const tubes = this.tubes
    if (!tubes || !this.shown) return
    if (pixels.length > PICKS_PER_FRAME) throw new Error('too many picks for one frame')
    const [width, height] = size
    const data = new Float32Array((PICK_STRIDE / 4) * Math.max(pixels.length, 1))
    pixels.forEach(([x, y], k) => {
      const o = (PICK_STRIDE / 4) * k
      data.set([((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2, width, height], o)
    })
    this.device.queue.writeBuffer(this.pickUniforms, 0, data)
    pass.setPipeline(this.pick)
    pass.setBindGroup(0, tubes.group, [0])
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.draw(BOX_VERTICES, tubes.count)
    })
  }

  destroy(): void {
    this.tubes?.buffer.destroy()
    this.tubes = undefined
    this.uniforms.destroy()
    this.colours.destroy()
    this.pickUniforms.destroy()
  }
}
