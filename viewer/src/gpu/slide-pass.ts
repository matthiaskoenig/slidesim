// The slide pass: the tiles of the slide pyramid under the mesh (shaders/slide.wgsl). What to draw
// is planned on the CPU (`planSlide`): the visible tiles of the level of the view, each one quad;
// a tile not loaded yet is stood in for by the part of a coarser one which is (or by the finer
// ones of the level below), so that zooming does not blank the slide. The pass holds the loaded
// tiles as textures in a cache bounded by bytes (least recently used first out); a tile's texture
// has an apron of one texel holding its neighbours' edges, filled in as they arrive.
import type { SlideLevel, SlideTile } from '../source/slide'
import { chooseLevel, tilesInBox } from '../source/slide'
import type { Bounds } from './geometry'
import { LruBytes } from './lru'
import { PREMULTIPLIED, source } from './mesh-pass'
import code from './shaders/slide.wgsl?raw'
import { renderPipeline, shaderModule } from './compiled'

/**
 * How the slide is drawn: brightness -1 to 1 (added), contrast 0 up (about the middle), opacity 0
 * to 1.
 */
export interface SlideDisplay {
  brightness: number
  contrast: number
  opacity: number
}

export const DEFAULT_SLIDE_DISPLAY: SlideDisplay = { brightness: 0, contrast: 1, opacity: 1 }

/** A tile of the pyramid. */
export interface TileRef {
  level: number
  row: number
  col: number
}

/** The key of a tile in the cache. */
export function tileKey({ level, row, col }: TileRef): string {
  return `${String(level)}/${String(row)}/${String(col)}`
}

/**
 * A quad to draw: a box of the slide frame (um) and the texels of tile `tile` it shows, in the
 * tile's texel coordinates (without the apron: texel k spans `[k, k + 1)`).
 */
export interface Quad {
  tile: TileRef
  box: Bounds
  texels: Bounds
}

export interface SlidePlan {
  /** The level of the view. */
  level: number
  /** Its tiles the view shows, nearest to the view's centre first. */
  visible: TileRef[]
  /** What is drawn of them now. */
  quads: Quad[]
}

/** The pixels of tile (`row`, `col`) of `level`, `[rows, cols]`: less at the border. */
export function tileSize(level: SlideLevel, row: number, col: number): [number, number] {
  return [
    Math.min(level.tile[0], level.shape[0] - row * level.tile[0]),
    Math.min(level.tile[1], level.shape[1] - col * level.tile[1]),
  ]
}

/** The box of the slide frame a tile covers, um: from the edge of its first pixel to its last's. */
export function tileBox(level: SlideLevel, row: number, col: number): Bounds {
  const [rows, cols] = tileSize(level, row, col)
  const [ox, oy] = level.origin_um
  const s = level.um_per_px
  const r0 = row * level.tile[0]
  const c0 = col * level.tile[1]
  return {
    min: [ox + (c0 - 0.5) * s, oy + (r0 - 0.5) * s],
    max: [ox + (c0 + cols - 0.5) * s, oy + (r0 + rows - 0.5) * s],
  }
}

/**
 * The plan of a frame: the view shows `view` (um) with `umPerScreenPx` um per device pixel;
 * `loaded` says which tiles are in the cache.
 */
export function planSlide(
  levels: readonly SlideLevel[],
  view: Bounds,
  umPerScreenPx: number,
  loaded: (key: string) => boolean,
): SlidePlan {
  const k = chooseLevel(levels, umPerScreenPx)
  const level = levels[k]
  if (!level) return { level: k, visible: [], quads: [] }
  const { rows, cols } = tilesInBox(level, view)
  const centre = [(view.min[0] + view.max[0]) / 2, (view.min[1] + view.max[1]) / 2]
  const visible: TileRef[] = []
  for (let row = rows[0]; row < rows[1]; row++) {
    for (let col = cols[0]; col < cols[1]; col++) visible.push({ level: k, row, col })
  }
  const distance = (t: TileRef) => {
    const box = tileBox(level, t.row, t.col)
    return Math.hypot(
      (box.min[0] + box.max[0]) / 2 - (centre[0] ?? 0),
      (box.min[1] + box.max[1]) / 2 - (centre[1] ?? 0),
    )
  }
  visible.sort((a, b) => distance(a) - distance(b))

  const quads: Quad[] = []
  for (const tile of visible) {
    const box = tileBox(level, tile.row, tile.col)
    if (loaded(tileKey(tile))) {
      quads.push(quad(level, tile, box))
      continue
    }
    const stand = ancestor(levels, k, box, loaded)
    if (stand) {
      quads.push(stand)
      continue
    }
    // the finer tiles of the level below, where there are
    const finer = levels[k - 1]
    if (!finer) continue
    const inner = tilesInBox(finer, shrink(box, finer.um_per_px / 4))
    for (let row = inner.rows[0]; row < inner.rows[1]; row++) {
      for (let col = inner.cols[0]; col < inner.cols[1]; col++) {
        const child = { level: k - 1, row, col }
        if (!loaded(tileKey(child))) continue
        const part = intersect(tileBox(finer, row, col), box)
        if (part) quads.push(quad(finer, child, part))
      }
    }
  }
  return { level: k, visible, quads }
}

/** The part of a loaded tile of a coarser level which covers all of `box`, or none. */
function ancestor(
  levels: readonly SlideLevel[],
  k: number,
  box: Bounds,
  loaded: (key: string) => boolean,
): Quad | undefined {
  for (let m = k + 1; m < levels.length; m++) {
    const level = levels[m]
    if (!level) break
    const t0 = texelOf(level, box.min)
    const t1 = texelOf(level, box.max)
    const row = Math.floor(t0[1] / level.tile[0])
    const col = Math.floor(t0[0] / level.tile[1])
    const inside =
      row === Math.floor((t1[1] - 1e-9) / level.tile[0]) &&
      col === Math.floor((t1[0] - 1e-9) / level.tile[1]) &&
      row >= 0 &&
      col >= 0 &&
      row * level.tile[0] < level.shape[0] &&
      col * level.tile[1] < level.shape[1]
    if (!inside) continue
    const tile = { level: m, row, col }
    if (loaded(tileKey(tile))) return quad(level, tile, box)
  }
  return undefined
}

/** The level's texel coordinates of a point (um): pixel j spans `[j, j + 1)`. */
function texelOf(level: SlideLevel, um: readonly [number, number]): [number, number] {
  const s = level.um_per_px
  return [(um[0] - level.origin_um[0]) / s + 0.5, (um[1] - level.origin_um[1]) / s + 0.5]
}

/** `box` of `tile` (of `level`) as a quad. */
function quad(level: SlideLevel, tile: TileRef, box: Bounds): Quad {
  const r0 = tile.row * level.tile[0]
  const c0 = tile.col * level.tile[1]
  const a = texelOf(level, box.min)
  const b = texelOf(level, box.max)
  return { tile, box, texels: { min: [a[0] - c0, a[1] - r0], max: [b[0] - c0, b[1] - r0] } }
}

function intersect(a: Bounds, b: Bounds): Bounds | undefined {
  const min: [number, number] = [Math.max(a.min[0], b.min[0]), Math.max(a.min[1], b.min[1])]
  const max: [number, number] = [Math.min(a.max[0], b.max[0]), Math.min(a.max[1], b.max[1])]
  return min[0] < max[0] && min[1] < max[1] ? { min, max } : undefined
}

function shrink(box: Bounds, by: number): Bounds {
  return { min: [box.min[0] + by, box.min[1] + by], max: [box.max[0] - by, box.max[1] - by] }
}

/** The bytes of the uniforms of shaders/slide.wgsl (20, rounded up). */
const UNIFORM_BYTES = 32
/** f32 per vertex: the position and the texel. */
const VERTEX_FLOATS = 4

interface TileTexture {
  texture: GPUTexture
  bindGroup: GPUBindGroup
  rows: number
  cols: number
}

/** The 8 neighbours of a tile: `[dr, dc]`. */
const NEIGHBOURS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
] as const

export class SlidePass {
  /** The tiles on the GPU. */
  readonly cache: LruBytes<TileTexture>
  private readonly pipeline: GPURenderPipeline
  private readonly uniforms: GPUBuffer
  private readonly sampler: GPUSampler
  private vertices: GPUBuffer | undefined

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    sampleCount: number,
    budget: number,
  ) {
    const module = shaderModule(device, { label: 'slide', code })
    this.pipeline = renderPipeline(device, {
      label: 'slide',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [
          {
            arrayStride: VERTEX_FLOATS * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x2' },
              { shaderLocation: 1, offset: 8, format: 'float32x2' },
            ],
          },
        ],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sampleCount },
    })
    this.uniforms = device.createBuffer({
      label: 'slide uniforms',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    this.cache = new LruBytes<TileTexture>(budget, (tile) => {
      tile.texture.destroy()
    })
  }

  /** The largest tile side a texture holds, with its apron. */
  get maxTile(): number {
    return this.device.limits.maxTextureDimension2D - 2
  }

  /**
   * Puts the pixels `tile` of the tile `ref` on the GPU, its apron filled from the neighbours there
   * (and theirs from it); then evicts down to the budget, but for the tiles `keep`.
   */
  add(ref: TileRef, tile: SlideTile, keep: ReadonlySet<string>): void {
    const { rows, cols, data } = tile
    const w = cols + 2
    const h = rows + 2
    // the tile with its edges repeated into the apron, until the neighbours are there
    const padded = new Uint8Array(w * h * 4)
    for (let i = 0; i < h; i++) {
      const si = Math.min(Math.max(i - 1, 0), rows - 1)
      const row = data.subarray(si * cols * 4, (si + 1) * cols * 4)
      padded.set(row, (i * w + 1) * 4)
      padded.set(row.subarray(0, 4), i * w * 4)
      padded.set(row.subarray((cols - 1) * 4), (i * w + cols + 1) * 4)
    }
    const texture = this.device.createTexture({
      label: `slide tile ${tileKey(ref)}`,
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    })
    this.device.queue.writeTexture({ texture }, source(padded), { bytesPerRow: w * 4 }, [w, h])
    const bindGroup = this.device.createBindGroup({
      label: 'slide tile',
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: texture.createView() },
      ],
    })
    const mine: TileTexture = { texture, bindGroup, rows, cols }
    const encoder = this.device.createCommandEncoder({ label: 'slide aprons' })
    for (const [dr, dc] of NEIGHBOURS) {
      const other = this.cache.peek(
        tileKey({ level: ref.level, row: ref.row + dr, col: ref.col + dc }),
      )
      if (other) {
        apron(encoder, other, mine, -dr, -dc)
        apron(encoder, mine, other, dr, dc)
      }
    }
    this.device.queue.submit([encoder.finish()])
    this.cache.set(tileKey(ref), mine, w * h * 4, keep)
  }

  /**
   * Draws `quads` into `pass`: their boxes relative to `centre` (um, the view's), with the view's
   * clip scale `[kx, ky]` (clip = (um - centre) * k).
   */
  encode(
    pass: GPURenderPassEncoder,
    quads: readonly Quad[],
    centre: readonly [number, number],
    scale: readonly [number, number],
    display: SlideDisplay,
  ): void {
    const draws = quads.flatMap((q) => {
      const tile = this.cache.get(tileKey(q.tile))
      return tile ? [{ q, tile }] : []
    })
    if (draws.length === 0 || display.opacity <= 0) return
    const data = new Float32Array(draws.length * 6 * VERTEX_FLOATS)
    draws.forEach(({ q }, n) => {
      const x0 = q.box.min[0] - centre[0]
      const x1 = q.box.max[0] - centre[0]
      const y0 = q.box.min[1] - centre[1]
      const y1 = q.box.max[1] - centre[1]
      // texel coordinates of the texture: the apron is texel 0
      const u0 = q.texels.min[0] + 1
      const u1 = q.texels.max[0] + 1
      const v0 = q.texels.min[1] + 1
      const v1 = q.texels.max[1] + 1
      data.set(
        [
          x0,
          y0,
          u0,
          v0,
          x1,
          y0,
          u1,
          v0,
          x1,
          y1,
          u1,
          v1,
          x0,
          y0,
          u0,
          v0,
          x1,
          y1,
          u1,
          v1,
          x0,
          y1,
          u0,
          v1,
        ],
        n * 6 * VERTEX_FLOATS,
      )
    })
    if (!this.vertices || this.vertices.size < data.byteLength) {
      this.vertices?.destroy()
      this.vertices = this.device.createBuffer({
        label: 'slide quads',
        size: Math.max(data.byteLength, 1024),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      })
    }
    this.device.queue.writeBuffer(this.vertices, 0, data)
    const uniforms = new Float32Array(UNIFORM_BYTES / 4)
    uniforms.set([scale[0], scale[1], display.brightness, display.contrast, display.opacity])
    this.device.queue.writeBuffer(this.uniforms, 0, uniforms)
    pass.setPipeline(this.pipeline)
    pass.setVertexBuffer(0, this.vertices)
    draws.forEach(({ tile }, n) => {
      pass.setBindGroup(0, tile.bindGroup)
      pass.draw(6, 1, 6 * n)
    })
  }

  destroy(): void {
    this.cache.clear()
    this.uniforms.destroy()
    this.vertices?.destroy()
  }
}

/**
 * Copies the edge of `from` which faces `to` into `to`'s apron: `to` lies `dr`, `dc` tiles from
 * `from` (each -1, 0 or 1), the two of the same level.
 */
function apron(
  encoder: GPUCommandEncoder,
  from: TileTexture,
  to: TileTexture,
  dr: number,
  dc: number,
): void {
  // along x: the column of `from` nearest `to`, into the apron column of `to` facing `from`
  const along = (d: number, fromSize: number, toSize: number) =>
    d === 0
      ? { src: 1, dst: 1, size: fromSize }
      : d > 0
        ? { src: fromSize, dst: 0, size: 1 }
        : { src: 1, dst: toSize + 1, size: 1 }
  const x = along(dc, from.cols, to.cols)
  const y = along(dr, from.rows, to.rows)
  encoder.copyTextureToTexture(
    { texture: from.texture, origin: [x.src, y.src] },
    { texture: to.texture, origin: [x.dst, y.dst] },
    [x.size, y.size],
  )
}
