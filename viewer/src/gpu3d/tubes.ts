// The vessel trees in the 3D view: a lit tube along each segment of a result's trees
// (`Vessels`), coloured by its tree (or by colours of its own along it, `VesselState.bands`: the
// voxel viewer's lumen concentrations), cut by the mesh's box and the clip plane
// (shaders/tube.wgsl). `tubeSet` makes the tubes on the CPU, once per result: the segments which
// reach into the box (the trees reach beyond it), each a round cone from its own radius at its
// start to that of the widest segment of its tree which continues from its end (tapered where
// the radii of joined segments differ; a cylinder otherwise), its ends rounded, so that the
// segments of a tree join without a gap. `TubePass` draws them, instanced (a quad facing the
// eye per tube, or its box seen end-on or from near it; the tube traced in it per pixel, and per
// sample where its outline crosses the pixel), on the mesh's centre as the surface is.
//
// Opaque (the default) the tubes are drawn as any surface, before the tissue's, which a
// see-through tissue then blends over: so they show through it at any of its opacities, and
// hide what lies behind them. See-through (`setOpacity` < 1) only the nearest layer of the tubes
// is blended, whatever the order of their boxes: they are drawn opaque into a target and depth of
// their own first (`encodeLayer`, before the frame's pass), which is then drawn over the frame
// at their opacity and depth (shaders/tube-layer.wgsl). The caps on the clip plane are drawn again
// after the cut face, over it (`encode` with `caps`): at the opacity, at a depth which is that
// of the plane under the sample whichever tube it is of, so that the overlap of two caps where
// their segments join is blended once. In the volume mode the renderer draws their depth into a
// texture of its own as well (`encodeSolids`), at which the cloud's rays end.
//
// A pick reads the depth of the tube under a pixel and its id, `PICKED.vessel` plus the index of
// its segment in the result's trees.
import {
  bindGroupLayout,
  madeRenderPipeline,
  pipelineLayout,
  renderPipeline,
  renderPipelineAsync,
  shaderModule,
} from '../gpu/compiled'
import { PREMULTIPLIED, sameBytes } from '../gpu/mesh-pass'
import { HEADLIGHT, TAG_COLOURS, tagColour } from '../gpu/style'
import type { Box3 } from '../slice/plane'
import type { Vessels } from '../source/types'
import layerShader from './shaders/tube-layer.wgsl?raw'
import shader from './shaders/tube.wgsl?raw'
import type { Vec3 } from './orbit'
import {
  DEPTH_FORMAT,
  PICK_FORMAT,
  PICKED,
  PICKS_PER_FRAME,
  type SurfaceFrame,
} from './surface-pass'

/** The most trees a result may have: the filter of the trees shown is a bit per tree. */
export const MAX_TREES = 32

/** The colour of each tree of the liver: that of its walls (arterial, portal, venous, biliary). */
const TREE_COLOURS: Record<string, readonly [number, number, number]> = {
  A: TAG_COLOURS.A_terminal ?? [230, 57, 70],
  P: TAG_COLOURS.P_terminal ?? [190, 70, 230],
  V: TAG_COLOURS.V_terminal ?? [60, 110, 250],
  B: TAG_COLOURS.bile_wall ?? [126, 231, 135],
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

/**
 * Colours along the segments of a result's trees (`VesselState.bands`): segment k's bands are
 * those from `first[k]` to `first[k + 1]` (none: the colour of its tree), band j in `colour[j]`
 * (RGBA8 sRGB, red the low byte) from `at[j]` along the segment (0 its start, 1 its end; rising)
 * to the next band's `at`, the first's from the segment's start.
 */
export interface Bands {
  /** `[n + 1]`. */
  first: Uint32Array
  at: Float32Array
  colour: Uint32Array
}

/** The tubes of the segments of a result's trees which reach into the mesh's box (or all). */
export interface TubeSet {
  /** `[count, 8]` um: the start and its radius, the end and its radius (`ax ay az ra bx ..`). */
  geometry: Float64Array
  /** `[count]` the tree of each, its index in the result's trees. */
  tree: Uint32Array
  /** `[count]` the segment of each, its index in the result's trees. */
  segment: Uint32Array
  count: number
  /** The box of the tubes, um (none: no tube). */
  bounds: Box3 | undefined
  /** The trees past the first `MAX_TREES`, which are not drawn. */
  omitted: string[]
}

/** A segment's tube: its ends and their radii, and the box it reaches into, um. */
interface Tube {
  a: [number, number, number]
  b: [number, number, number]
  ra: number
  rb: number
  from: [number, number, number]
  to: [number, number, number]
}

/**
 * The tubes of `vessels`' segments, one at a time: the widest radius of a segment starting at each
 * node of each tree, from which `tubeOf` makes each segment's tube.
 */
function tubesOf(vessels: Vessels): (k: number, box?: Box3) => Tube | undefined {
  const { start, end, radius, tree } = vessels
  const key = (points: Float64Array, k: number) =>
    [tree[k], points[3 * k], points[3 * k + 1], points[3 * k + 2]].map(String).join(',')
  const widest = new Map<string, number>()
  for (let k = 0; k < radius.length; k++) {
    const r = radius[k] ?? 0
    const at = key(start, k)
    if (r > (widest.get(at) ?? 0)) widest.set(at, r)
  }
  return (k, box) => {
    if ((tree[k] ?? 0) >= MAX_TREES) return undefined
    const ra = radius[k] ?? NaN
    const rb = widest.get(key(end, k)) ?? ra
    const a: [number, number, number] = [
      start[3 * k] ?? NaN,
      start[3 * k + 1] ?? NaN,
      start[3 * k + 2] ?? NaN,
    ]
    const b: [number, number, number] = [
      end[3 * k] ?? NaN,
      end[3 * k + 1] ?? NaN,
      end[3 * k + 2] ?? NaN,
    ]
    if (![...a, ...b, ra].every(Number.isFinite) || !(ra > 0)) return undefined
    const reach = Math.max(ra, rb)
    const from = [0, 1, 2].map((axis) => Math.min(a[axis] ?? 0, b[axis] ?? 0) - reach) as [
      number,
      number,
      number,
    ]
    const to = [0, 1, 2].map((axis) => Math.max(a[axis] ?? 0, b[axis] ?? 0) + reach) as [
      number,
      number,
      number,
    ]
    if (
      box &&
      [0, 1, 2].some((x) => (to[x] ?? 0) < box.min[x as 0] || (from[x] ?? 0) > box.max[x as 0])
    ) {
      return undefined
    }
    return { a, b, ra, rb, from, to }
  }
}

/** The segments of `vessels` `tubeSet` makes a tube of within `box`, counted. */
export function tubesWithin(vessels: Vessels, box: Box3): number {
  const tubeOf = tubesOf(vessels)
  let n = 0
  for (let k = 0; k < vessels.radius.length; k++) if (tubeOf(k, box)) n++
  return n
}

/**
 * The tubes of `vessels` within `box` (none: all of them): the segments whose tube reaches into
 * it (a segment whose numbers are not finite, or whose radius is not above 0, is none), each from
 * its radius at its start to that of the widest segment of its tree which starts where it ends
 * (its own where none does), its reach the wider of the two. The trees past the first
 * `MAX_TREES` are left out.
 */
export function tubeSet(vessels: Vessels, box?: Box3): TubeSet {
  const { radius, tree, trees } = vessels
  const n = radius.length
  const tubeOf = tubesOf(vessels)
  const geometry = new Float64Array(8 * n)
  const trees_ = new Uint32Array(n)
  const segment = new Uint32Array(n)
  const lo = [Infinity, Infinity, Infinity]
  const hi = [-Infinity, -Infinity, -Infinity]
  let count = 0
  for (let k = 0; k < n; k++) {
    const tube = tubeOf(k, box)
    if (!tube) continue
    const { a, b, ra, rb, from, to } = tube
    for (let x = 0; x < 3; x++) {
      lo[x] = Math.min(lo[x] ?? 0, from[x] ?? 0)
      hi[x] = Math.max(hi[x] ?? 0, to[x] ?? 0)
    }
    geometry.set([a[0], a[1], a[2], ra, b[0], b[1], b[2], rb], 8 * count)
    trees_[count] = tree[k] ?? 0
    segment[count] = k
    count++
  }
  return {
    geometry: geometry.slice(0, 8 * count),
    tree: trees_.slice(0, count),
    segment: segment.slice(0, count),
    count,
    bounds:
      count === 0
        ? undefined
        : { min: [lo[0] ?? 0, lo[1] ?? 0, lo[2] ?? 0], max: [hi[0] ?? 0, hi[1] ?? 0, hi[2] ?? 0] },
    omitted: trees.slice(MAX_TREES),
  }
}

/**
 * The vessel trees of a renderer as it draws them, kept over a lost device: the result's
 * (`setVessels`), the trees shown (none set: all) and their opacity, whether whole or cut by the
 * mesh's box, and their tubes.
 */
export class VesselState {
  vessels: Vessels | undefined
  /**
   * The colours along the segments of the result's trees; none: each by its tree. New bands for
   * new colours: the tubes are uploaded again.
   */
  bands: Bands | undefined
  /** The names of the trees shown; none: all. */
  shown: string[] | undefined
  opacity = 1
  whole = false
  tubes: TubeSet | undefined
  private box: Box3 | undefined

  setVessels(vessels: Vessels | undefined): void {
    if (vessels === this.vessels) return
    this.vessels = vessels
    this.make()
  }

  /** The mesh's box (um), which cuts the trees but whole. */
  setBox(box: Box3): void {
    this.box = box
    this.make()
  }

  setWhole(on: boolean): void {
    if (on === this.whole) return
    this.whole = on
    this.make()
  }

  /** The trees shown, bit k for tree k of the result. */
  mask(): number {
    let mask = 0
    ;(this.vessels?.trees ?? []).slice(0, MAX_TREES).forEach((name, k) => {
      if (!this.shown || this.shown.includes(name)) mask |= 2 ** k
    })
    return mask >>> 0
  }

  /** The colour of each tree, by its index. */
  colours(): (readonly [number, number, number])[] {
    const trees = this.vessels?.trees ?? []
    return trees.map((name) => treeColour(name, trees))
  }

  /**
   * The box the depth of a frame spans, um: the mesh's `box`, with the whole trees' too when they
   * are drawn whole.
   */
  depthBox(box: Box3): Box3 {
    const bounds = this.whole ? this.tubes?.bounds : undefined
    if (!bounds) return box
    return {
      min: [0, 1, 2].map((a) => Math.min(box.min[a as 0], bounds.min[a as 0])) as Box3['min'],
      max: [0, 1, 2].map((a) => Math.max(box.max[a as 0], bounds.max[a as 0])) as Box3['max'],
    }
  }

  /** What the view should say of the trees: those it does not draw (past `MAX_TREES`). */
  notice(): string {
    const omitted = this.tubes?.omitted ?? []
    if (omitted.length === 0) return ''
    return (
      `The 3D view draws the first ${String(MAX_TREES)} vessel trees: ` +
      `${omitted.join(', ')} ${omitted.length === 1 ? 'is' : 'are'} not drawn.`
    )
  }

  /** Segment `segment` of the vessels. */
  hit(segment: number): VesselHit | undefined {
    const vessels = this.vessels
    const tree = vessels?.trees[vessels.tree[segment] ?? -1]
    const radius = vessels?.radius[segment]
    if (tree === undefined || radius === undefined) return undefined
    return { segment, tree, radius }
  }

  private make(): void {
    const { vessels, box } = this
    this.tubes = vessels && box ? tubeSet(vessels, this.whole ? undefined : box) : undefined
  }
}

/**
 * What a pick of a pixel sees of the vessels: the point and the segment of the tube there
 * (`tube`: the point of the depth read in the tubes' row, and its id: `PICKED.vessel` plus the
 * segment, negated on a cap), when it is what the pixel shows rather than what it shows else
 * (`seen`, its id `PICKED`): a tube nearer than that (a cap on a face of the tissue in the same
 * plane, which is drawn `lift` um nearer, by as much), or one seen through the tissue
 * (`seeThrough`: the tissue's surface and cut face see-through, or the volume mode's).
 */
export function seenVessel(
  tube: { point: Vec3 | undefined; id: number },
  seen: { point: Vec3 | undefined; id: number },
  eye: Vec3,
  lift: number,
  seeThrough: boolean,
): { point: Vec3; segment: number } | undefined {
  const id = Math.abs(tube.id)
  if (!tube.point || id < PICKED.vessel) return undefined
  const cap = tube.id < 0
  const tissue = seen.id === PICKED.surface || seen.id === PICKED.cut
  const far = (p: Vec3) => Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2])
  const nearer = !seen.point || far(tube.point) - (cap ? lift : 0) <= far(seen.point)
  if (!(nearer || (tissue && seeThrough))) return undefined
  return { point: tube.point, segment: id - PICKED.vessel }
}

/** The bytes of a tube on the device (tube.wgsl `Tube`). */
const TUBE_BYTES = 48
/** The bytes of the uniforms of tube.wgsl. */
const UNIFORM_BYTES = 224
/** The bytes between the uniforms of the draws of a frame (the alignment of an offset). */
const UNIFORM_STRIDE = 256
/**
 * The draws of a frame, a copy of the uniforms each: the tubes (but the caps on the clip plane
 * where they are drawn again, `CAPS`), the caps on the clip plane only, the see-through tubes'
 * layer (opaque, the same tubes as `TUBES`), and all of them as they are (the picks, the solids).
 */
const DRAW = { tubes: 0, caps: 1, layer: 2, all: 3 } as const
const DRAWS = 4
/** `caps_only` of tube.wgsl: all, the caps on the clip plane only, all but those. */
const CAPS = { all: 0, only: 1, none: 2 } as const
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
  /** Clip to world, column-major (`viewProj` inverted), and the frame's size in device px. */
  invViewProj: Float32Array
  viewport: readonly [number, number]
  /** The caps on the clip plane are drawn again over the cut face (`encode` with `caps`). */
  capsRedrawn: boolean
}

export class TubePass {
  private readonly layout: GPUBindGroupLayout
  private readonly pickLayout: GPUBindGroupLayout
  /** The uniforms of a frame's draws: all of the tubes, and the caps on the clip plane only. */
  private readonly uniforms: GPUBuffer
  private readonly colours: GPUBuffer
  private readonly pickUniforms: GPUBuffer
  private readonly pickGroup: GPUBindGroup
  private tubes:
    | { buffer: GPUBuffer; at: GPUBuffer; colour: GPUBuffer; count: number; group: GPUBindGroup }
    | undefined
  /** The set, bands and centre of the tubes uploaded last (`setTubes`). */
  private uploaded:
    { set: TubeSet | undefined; bands: Bands | undefined; centre: number[] } | undefined
  /** The opacity of the see-through ones' layer. */
  private readonly layerOpacity: GPUBuffer
  /**
   * The layer of the see-through tubes, of the last frame's size, and its bind group; drawn this
   * frame (`encodeLayer`), or not.
   */
  private layer: { colour: GPUTexture; depth: GPUTexture; group: GPUBindGroup } | undefined
  private layered = false
  /** The depth of the tubes alone for the volume mode (`encodeSolids`): of the frame's size. */
  private solidsTexture: GPUTexture | undefined
  /**
   * What `encodeSolids` draws as of the last `prepare`: its uniforms (none: no tube shown), and
   * `solidsVersion`, which counts their changes and those of the tubes.
   */
  private solids: { uniforms: ArrayBuffer | undefined; version: number } = {
    uniforms: undefined,
    version: 0,
  }
  private trees = 0
  private opacity = 1

  private readonly format: GPUTextureFormat
  private readonly sampleCount: number
  /** The pipelines this pass has drawn with, by name. */
  private readonly made = new Map<TubePipeline, GPURenderPipeline>()

  /** `boxes`: every tube drawn in its box, no quad (the tests: the quads cover the same). */
  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
    private readonly boxes = false,
  ) {
    // tube.wgsl's `fs` places its rays at the 4 samples of WebGPU's standard pattern
    if (sampleCount !== TUBE_SAMPLES)
      throw new Error(`the tubes are drawn with 4 samples, not ${String(sampleCount)}`)
    ;({ tubes: this.layout, pick: this.pickLayout } = tubeLayouts(device))
    this.format = format
    this.sampleCount = sampleCount
    const uniforms = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.uniforms = uniforms('tube uniforms', DRAWS * UNIFORM_STRIDE)
    this.layerOpacity = uniforms('tube layer opacity', 16)
    this.colours = uniforms('tree colours', 16 * MAX_TREES)
    this.pickUniforms = uniforms('tube pick uniforms', PICK_STRIDE * PICKS_PER_FRAME)
    this.pickGroup = device.createBindGroup({
      label: 'tube pick',
      layout: this.pickLayout,
      entries: [{ binding: 0, resource: { buffer: this.pickUniforms, size: 16 } }],
    })
  }

  /**
   * The tubes of `set`, relative to the mesh's `centre`, coloured along by `bands`
   * (`VesselState.bands`); none: nothing is drawn. The same set and bands about the same centre
   * as the tubes there: they stay.
   */
  private setTubes(
    set: TubeSet | undefined,
    bands: Bands | undefined,
    centre: readonly number[],
  ): void {
    const now = this.uploaded
    const same = now !== undefined && now.set === set && now.centre.every((c, k) => c === centre[k])
    if (same && now.bands === bands) return
    // new colours along the same bands (a new time's lumen values): their buffer written again,
    // the tubes as they are (set 10 000's 118 000 tubes made again took a frame of 80 ms)
    const before = now?.bands
    if (same && this.tubes && bands && before?.first === bands.first && before.at === bands.at) {
      this.uploaded = { set, bands, centre: [...centre] }
      this.device.queue.writeBuffer(this.tubes.colour, 0, bands.colour as Uint32Array<ArrayBuffer>)
      return
    }
    this.uploaded = { set, bands, centre: [...centre] }
    this.destroyTubes()
    this.tubes = undefined
    this.solids.version++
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
      const segment = set.segment[k] ?? 0
      u[o + 8] = set.tree[k] ?? 0
      u[o + 9] = segment
      // its bands: the first, and how many
      const first = bands?.first[segment] ?? 0
      u[o + 10] = first
      u[o + 11] = (bands?.first[segment + 1] ?? first) - first
    }
    const buffer = this.device.createBuffer({
      label: 'tubes',
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.device.queue.writeBuffer(buffer, 0, data)
    // the bands: where each starts, and its colour; one where there are none (a binding is not
    // empty)
    const storage = (label: string, data: Float32Array | Uint32Array) => {
      const b = this.device.createBuffer({
        label,
        size: Math.max(data.byteLength, 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      if (data.byteLength > 0)
        this.device.queue.writeBuffer(
          b,
          0,
          data as Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>,
        )
      return b
    }
    const at = storage('tube band starts', bands?.at ?? new Float32Array(1))
    const colour = storage('tube band colours', bands?.colour ?? new Uint32Array(1))
    const group = this.device.createBindGroup({
      label: 'tubes',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniforms, size: UNIFORM_BYTES } },
        { binding: 1, resource: { buffer } },
        { binding: 2, resource: { buffer: this.colours } },
        { binding: 3, resource: { buffer: at } },
        { binding: 4, resource: { buffer: colour } },
      ],
    })
    this.tubes = { buffer, at, colour, count: set.count, group }
  }

  /** The tubes of `state` on the device, relative to the mesh's `centre` (none: no tubes). */
  upload(state: VesselState, centre: readonly number[] | undefined): void {
    this.setTubes(centre && state.tubes, state.bands, centre ?? [0, 0, 0])
    this.setColours(state.colours())
  }

  /** The colour of each tree, sRGB bytes, by its index. */
  private setColours(colours: readonly (readonly [number, number, number])[]): void {
    const data = new Float32Array(4 * MAX_TREES)
    colours.slice(0, MAX_TREES).forEach(([r, g, b], k) => {
      data.set([r / 255, g / 255, b / 255, 1], 4 * k)
    })
    this.device.queue.writeBuffer(this.colours, 0, data)
  }

  /** Whether a frame draws any tube (and a pick reads them): some, of a tree shown, not clear. */
  get shown(): boolean {
    return this.tubes !== undefined && this.trees !== 0 && this.opacity > 0
  }

  /**
   * Writes the uniforms of `frame` and `state` (the trees shown, their opacity, whole or cut by
   * the mesh's box), which its draws, picks and solids use.
   */
  prepare(frame: TubeFrame, state: VesselState): void {
    this.trees = state.mask()
    this.opacity = state.opacity
    this.layered = false
    if (!this.shown) {
      this.preparedSolids(undefined)
      return
    }
    const data = new ArrayBuffer(DRAWS * UNIFORM_STRIDE)
    const box = state.whole ? EVERYWHERE : frame.box
    const tubes = frame.capsRedrawn ? CAPS.none : CAPS.all
    const caps = [tubes, CAPS.only, tubes, CAPS.all]
    for (let draw = 0; draw < DRAWS; draw++) {
      const f = new Float32Array(data, draw * UNIFORM_STRIDE, UNIFORM_BYTES / 4)
      const u = new Uint32Array(data, draw * UNIFORM_STRIDE, UNIFORM_BYTES / 4)
      f.set(frame.viewProj, 0)
      f.set(frame.eye, 16)
      f[19] = draw === DRAW.layer ? 1 : this.opacity
      f.set(frame.toEye, 20)
      f[23] = HEADLIGHT.ambient
      f.set(box.min, 24)
      f[27] = HEADLIGHT.diffuse
      f.set(box.max, 28)
      const clip = frame.clip
      u[31] = clip?.axis ?? 0
      f[32] = clip?.position ?? 0
      f[33] = clip?.side ?? 0
      u[34] = this.trees
      u[35] = caps[draw] ?? CAPS.all
      f[36] = frame.lift
      u[37] = this.boxes ? 1 : 0
      f.set(frame.viewport, 38)
      f.set(frame.invViewProj, 40)
    }
    this.device.queue.writeBuffer(this.uniforms, 0, data)
    this.device.queue.writeBuffer(this.layerOpacity, 0, Float32Array.of(this.opacity))
    this.preparedSolids(data)
  }

  /**
   * A count which changes whenever what `encodeSolids` draws may: the tubes (`upload`: the set,
   * whole or cut), or any byte of the uniforms of `prepare` (the camera, the canvas, the trees
   * shown, the opacity, the box or none, the clip, the caps), or whether any tube is shown. The
   * same count, the same depth for the same size: the volume's cloud at rest is kept by it
   * (volume-draw.ts `march`).
   */
  get solidsVersion(): number {
    return this.solids.version
  }

  /** The uniforms `prepare` wrote (none: no tube shown): a change counts. */
  private preparedSolids(uniforms: ArrayBuffer | undefined): void {
    if (sameBytes(uniforms, this.solids.uniforms)) return
    this.solids = { uniforms, version: this.solids.version + 1 }
  }

  /**
   * Draws the see-through tubes opaque into their layer of `width` x `height` device px, in a pass
   * of its own in `encoder`, after `prepare` and before the frame's pass, which `encode` then
   * draws it in. Nothing for opaque tubes (or none).
   */
  encodeLayer(encoder: GPUCommandEncoder, width: number, height: number): void {
    const tubes = this.tubes
    if (!tubes || !this.shown || this.opacity >= 1) {
      this.dropLayer()
      return
    }
    const layer = this.layerOf(width, height)
    const pass = encoder.beginRenderPass({
      label: 'tube layer',
      colorAttachments: [
        {
          view: layer.colour.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: layer.depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    })
    pass.setPipeline(this.pipeline('opaque'))
    pass.setBindGroup(0, tubes.group, [DRAW.layer * UNIFORM_STRIDE])
    pass.draw(BOX_VERTICES, tubes.count)
    pass.end()
    this.layered = true
  }

  /**
   * Draws the tubes into `pass` (of the frame's colour and depth), after `prepare` (and,
   * see-through, `encodeLayer`); `caps`: the caps on the clip plane only, over the cut face and
   * its lines drawn before them (at a depth of their own, the same for every tube: drawn where it
   * is not yet, so that the overlap of two is drawn once).
   */
  encode(pass: GPURenderPassEncoder, caps = false): void {
    const tubes = this.tubes
    if (!tubes || !this.shown) return
    if (!caps && this.opacity < 1) {
      if (!this.layered || !this.layer) return
      pass.setPipeline(this.pipeline('composite'))
      pass.setBindGroup(0, this.layer.group)
      pass.draw(3)
      return
    }
    pass.setPipeline(this.pipeline(caps ? 'caps' : 'opaque'))
    pass.setBindGroup(0, tubes.group, [(caps ? DRAW.caps : DRAW.tubes) * UNIFORM_STRIDE])
    pass.draw(BOX_VERTICES, tubes.count)
  }

  /**
   * Draws the depth of the opaque tubes alone into `pass` (of the frame's colour, which it leaves
   * as it is, and a depth of its own), after `prepare`: what is drawn after it in that pass is
   * hidden where a tube is in front of it, as the flow arrows over the picture. Nothing for
   * see-through tubes (or none), which hide nothing.
   */
  encodeDepth(pass: GPURenderPassEncoder): void {
    const tubes = this.tubes
    if (!tubes || !this.shown || this.opacity < 1) return
    pass.setPipeline(this.pipeline('depth'))
    pass.setBindGroup(0, tubes.group, [DRAW.all * UNIFORM_STRIDE])
    pass.draw(BOX_VERTICES, tubes.count)
  }

  /**
   * Draws the depth of the tubes alone into a texture of `width` x `height` device px
   * (`DEPTH_FORMAT`, one sample), in a pass of its own in `encoder`, after `prepare`: the far
   * plane where there is none; one texel of it without tubes. Its texture, which the volume's
   * rays end at (volume-draw.ts).
   */
  encodeSolids(encoder: GPUCommandEncoder, width: number, height: number): GPUTexture {
    const [w, h] = this.tubes && this.shown ? [width, height] : [1, 1]
    if (this.solidsTexture?.width !== w || this.solidsTexture.height !== h) {
      this.solidsTexture?.destroy()
      this.solidsTexture = this.device.createTexture({
        label: 'solids',
        size: [w, h],
        format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
    }
    const depth = this.solidsTexture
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
      pass.setPipeline(this.pipeline('solids'))
      pass.setBindGroup(0, tubes.group, [DRAW.all * UNIFORM_STRIDE])
      pass.draw(BOX_VERTICES, tubes.count)
    }
    pass.end()
    return depth
  }

  /**
   * Draws the tubes for the picks of `pixels` (device px of the canvas of `size`) into a pass of
   * the picks: texel `(k, row)` of a `PICK_FORMAT` target gets the depth of the tube pick k's
   * pixel shows nearest and its id (`seenVessel`), or nothing. Call it after `prepare` of the same
   * frame.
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
    pass.setPipeline(this.pipeline('pick'))
    pass.setBindGroup(0, tubes.group, [DRAW.all * UNIFORM_STRIDE])
    pixels.forEach((_, k) => {
      pass.setViewport(k, row, 1, 1, 0, 1)
      pass.setScissorRect(k, row, 1, 1)
      pass.setBindGroup(1, this.pickGroup, [PICK_STRIDE * k])
      pass.draw(BOX_VERTICES, tubes.count)
    })
  }

  /** The tubes' buffers given back. */
  private destroyTubes(): void {
    this.tubes?.buffer.destroy()
    this.tubes?.at.destroy()
    this.tubes?.colour.destroy()
  }

  destroy(): void {
    this.destroyTubes()
    this.tubes = undefined
    this.uploaded = undefined
    this.dropLayer()
    this.solidsTexture?.destroy()
    this.solidsTexture = undefined
    this.layerOpacity.destroy()
    this.uniforms.destroy()
    this.colours.destroy()
    this.pickUniforms.destroy()
  }

  /** The layer of the see-through tubes at `width` x `height`, made again at another size. */
  private layerOf(
    width: number,
    height: number,
  ): { colour: GPUTexture; depth: GPUTexture; group: GPUBindGroup } {
    const old = this.layer
    if (old?.colour.width === width && old.colour.height === height) return old
    this.dropLayer()
    const make = (label: string, format: GPUTextureFormat) =>
      this.device.createTexture({
        label,
        size: [width, height],
        format,
        sampleCount: this.sampleCount,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
    const colour = make('tube layer', this.format)
    const depth = make('tube layer depth', DEPTH_FORMAT)
    const group = this.device.createBindGroup({
      label: 'tube layer',
      layout: this.pipeline('composite').getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: colour.createView() },
        { binding: 1, resource: depth.createView() },
        { binding: 2, resource: { buffer: this.layerOpacity } },
      ],
    })
    this.layer = { colour, depth, group }
    return this.layer
  }

  /** Frees the layer of the see-through tubes (none drawn while they are opaque). */
  private dropLayer(): void {
    this.layer?.colour.destroy()
    this.layer?.depth.destroy()
    this.layer = undefined
    this.layered = false
  }

  /**
   * The pipeline `name`, made the first time it is wanted (a 3D view without vessel trees
   * compiles none, one drawing them opaque only `opaque`), or ahead (`warmTubes`).
   */
  private pipeline(name: TubePipeline): GPURenderPipeline {
    let made = this.made.get(name)
    if (!made) {
      made = renderPipeline(this.device, tubeDescriptor(this.device, this.format, name))
      this.made.set(name, made)
    }
    return made
  }
}

/** A box which cuts nothing of the trees, relative to the mesh's centre (um). */
const EVERYWHERE: Box3 = { min: [-1e30, -1e30, -1e30], max: [1e30, 1e30, 1e30] }

/**
 * The pipelines of `TubePass`: the tubes (`opaque`), their caps on a clip plane, the see-through
 * ones' layer over the frame (`composite`), picks, their depth alone (`solids`) and their depth in
 * a pass of the frame's colour (`depth`).
 */
export type TubePipeline = 'opaque' | 'caps' | 'composite' | 'pick' | 'solids' | 'depth'

/** The bind group layouts of the tubes and of their picks on `device`. */
function tubeLayouts(device: GPUDevice): { tubes: GPUBindGroupLayout; pick: GPUBindGroupLayout } {
  const vertex = GPUShaderStage.VERTEX
  const fragment = GPUShaderStage.FRAGMENT
  return {
    tubes: bindGroupLayout(device, {
      label: 'tubes',
      entries: [
        {
          binding: 0,
          visibility: vertex | fragment,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        { binding: 1, visibility: vertex | fragment, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: fragment, buffer: { type: 'uniform' } },
        { binding: 3, visibility: fragment, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: fragment, buffer: { type: 'read-only-storage' } },
      ],
    }),
    pick: bindGroupLayout(device, {
      label: 'tube pick',
      entries: [
        { binding: 0, visibility: vertex, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    }),
  }
}

/** The descriptor of `TubePass`'s pipeline `name` on `device`, into targets of `format`. */
function tubeDescriptor(
  device: GPUDevice,
  format: GPUTextureFormat,
  name: TubePipeline,
): GPURenderPipelineDescriptor {
  const layouts = tubeLayouts(device)
  const write = { depthWriteEnabled: true, depthCompare: 'less' } as const
  const blended = [{ format, blend: PREMULTIPLIED }]
  if (name === 'composite') {
    const layer = shaderModule(device, { label: 'tube layer', code: layerShader })
    return {
      label: 'tube layer',
      layout: 'auto',
      vertex: { module: layer, entryPoint: 'vs' },
      fragment: { module: layer, entryPoint: 'fs', targets: blended },
      depthStencil: { format: DEPTH_FORMAT, ...write },
      multisample: { count: TUBE_SAMPLES },
    }
  }
  const module = shaderModule(device, { label: 'tubes', code: shader })
  const pick = name === 'pick'
  const [label, fragment, depthStencil, samples]: [
    string,
    GPUFragmentState,
    Omit<GPUDepthStencilState, 'format'>,
    number,
  ] =
    name === 'opaque'
      ? ['tubes', { module, entryPoint: 'fs', targets: blended }, write, TUBE_SAMPLES]
      : name === 'pick'
        ? [
            'tubes pick',
            { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] },
            write,
            1,
          ]
        : name === 'solids'
          ? ['tubes solids', { module, entryPoint: 'fs_depth', targets: [] }, write, 1]
          : name === 'caps'
            ? // the caps over the cut face's lines, which leave the depth under them as they
              // please: nothing kept is in front of the plane, and a cap is drawn where its depth
              // is not yet
              [
                'tube caps',
                { module, entryPoint: 'fs', targets: blended },
                { depthWriteEnabled: true, depthCompare: 'not-equal' },
                TUBE_SAMPLES,
              ]
            : // the depth of the opaque tubes in a pass of the frame's colour, which it leaves as
              // it is
              [
                'tubes depth',
                { module, entryPoint: 'fs_depth_covered', targets: [{ format, writeMask: 0 }] },
                write,
                TUBE_SAMPLES,
              ]
  return {
    label,
    layout: pipelineLayout(device, {
      bindGroupLayouts: pick ? [layouts.tubes, layouts.pick] : [layouts.tubes],
    }),
    vertex: { module, entryPoint: pick ? 'vs_pick' : 'vs' },
    fragment,
    // the far faces of the boxes (an eye inside one still sees its tube), the quads as those
    primitive: { topology: 'triangle-list', cullMode: 'front', frontFace: 'ccw' },
    depthStencil: { format: DEPTH_FORMAT, ...depthStencil },
    multisample: { count: samples },
  }
}

/** The samples the tubes are drawn with (tube.wgsl's `fs` places its rays at the 4 of them). */
const TUBE_SAMPLES = 4

/**
 * Compiles `TubePass`'s pipelines `names` into targets of `format` ahead, off the frame's path
 * (`createRenderPipelineAsync`): the passes take them once made.
 */
export async function warmTubes(
  device: GPUDevice,
  format: GPUTextureFormat,
  names: readonly TubePipeline[],
): Promise<void> {
  await Promise.all(
    names.map((name) => renderPipelineAsync(device, tubeDescriptor(device, format, name))),
  )
}

/** Whether `TubePass`'s pipelines `names` into targets of `format` are made. */
export function tubesWarm(
  device: GPUDevice,
  format: GPUTextureFormat,
  names: readonly TubePipeline[],
): boolean {
  return names.every(
    (name) => madeRenderPipeline(device, tubeDescriptor(device, format, name)) !== undefined,
  )
}
