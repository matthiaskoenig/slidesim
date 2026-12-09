// The voxel viewer's engine: the stores, the atlas and its page tables, the decoding workers and the
// scheduler, and the panels' frames. Each frame asks every panel for the bricks it wants (coarsest
// first), hands the union to the scheduler, uploads what has arrived within a small budget of time,
// and draws each panel that changed. Nothing here waits for a brick: a panel draws what is resident
// and the shaders fall back to coarser levels.
import { releaseDevice, shareDevice } from '../../src/gpu/device'
import type { ColormapName } from '../../src/gpu/colormap'
import {
  defaultOrbit,
  eye,
  projMatrix,
  viewMatrix,
  type Orbit,
  type Vec3,
} from '../../src/gpu3d/orbit'
import type { Box3 } from '../../src/slice/plane'
import type { Vessels } from '../../src/source/types'
import { brickId, type BrickKey } from '../bricks/key'
import { DecodePool } from '../bricks/pool'
import { BrickScheduler } from '../bricks/scheduler'
import { isoLevel, levelFor, wantedForIso, wantedForSlice, wantedForVolume } from '../bricks/want'
import { Atlas, MAX_LEVELS, NOT_RESIDENT, ABSENT, PageTable } from '../gpu/atlas'
import { Arrows } from '../gpu/arrows'
import { FlowLines, FLOW_STEPS, type VelocityTables } from '../gpu/flowlines'
import { ISO_DEPTH, ISO_SAMPLES, IsoPass, MAX_ISO_BRICKS } from '../gpu/iso-pass'
import { multiply, orthoForView, planeAxes } from '../gpu/plane'
import { SlicePass } from '../gpu/slice-pass'
import { pieceColours, piecesWithin, VesselPass } from '../gpu/vessel-pass'
import { VesselTubes } from '../gpu/vessel-tubes'
import { VolumePass, type VolumeFrame } from '../gpu/volume-pass'
import { imageOf, levelDims, type VoxelMeta } from '../store/meta'
import { openVoxelStore, type VoxelStore } from '../store/open'

export interface PanelView {
  store: number
  image: string
  time: number
  view: 'volume' | 'slice' | 'iso'
  axis: 0 | 1 | 2
  /** The slice's position along its normal, um. */
  slicePos: number
  orbit?: Orbit
  zoom?: { centre: [number, number]; umPerPixel: number }
  range: [number, number]
  log: boolean
  colormap: ColormapName
  opacity: number
  /** A slice's iso-lines of an image of the same store (the pressure lines) at `levels`. */
  lines?: { image: string; levels: number[] }
  /** The iso view's levels of the image. */
  iso?: { levels: number[] }
  /** The flow of the store's velocity: lines from seeds on the slice plane, arrows on a slice. */
  flow?: { lines: boolean; arrows: boolean; range: [number, number] }
  /** The cutaway: the box kept of the volume, the iso-surfaces and the tubes, um. */
  clip?: { min: Vec3; max: Vec3 }
  /**
   * The vessels of a volume or iso view (none: not drawn): as tubes of their radii or as lines,
   * coloured by their lumen concentration of the image (where the store has it) or by tree.
   */
  vessels?: { style: 'tubes' | 'lines'; colour: 'lumen' | 'tree' }
  /**
   * Playback's levels: the view draws this many levels coarser than at rest (none: 0, no coarser
   * than the image's coarsest), and wants no finer bricks.
   */
  coarser?: number
}

/** How playback loads (`VoxelEngine.playback`). */
export interface PlaybackPlan {
  /** The levels coarser than at rest the panels draw while playing. */
  coarser: number
  /** The output times loaded ahead of the one shown. */
  ahead: number
}

/** The velocity's properties, x, y and z. */
export const VELOCITY_IMAGES = ['velocity_x', 'velocity_y', 'velocity_z'] as const

export interface EngineStats {
  /** The durations of the last frames that drew, from their start to the GPU done, ms. */
  frameMs: number[]
  /** The times of the last bricks from their request to their arrival, ms. */
  brickMs: number[]
  /** The bricks a second the loading delivers at most (measured while it is busy). */
  brickRate: number | undefined
  /** When the first frame with a brick resident drew, ms after the engine was made. */
  firstPicture: number | undefined
  /** The bytes of the atlas on the GPU. */
  atlasBytes: number
  /** Bricks on the GPU. */
  resident: number
  /** Bricks in flight. */
  loading: number
  /** Frames drawn. */
  frames: number
  /** Vessel pieces drawn in the last frame (of the panel which drew the most), as tubes or lines. */
  vessels: number
  /** The tubes they were drawn as (a tube per run of pieces along a straight vessel). */
  tubes: number
  failed: number
  /** Why the last brick failed. */
  lastFailure: string
  /** The page tables held (one per store, image and time recently shown). */
  tables: number
  /** Why the GPU device was lost, where it was. */
  deviceLost: string | undefined
  /** The last iso-surfaces' build: its level and its time on the GPU, ms. */
  iso: { level: number; ms: number; key: string } | undefined
  /** The last flow lines' trace: its level, its time on the GPU (ms) and its vertices. */
  flow: { level: number; ms: number; key: string; vertices: number } | undefined
  /** The GPU memory of the panels' own passes (iso-surfaces, depth, flow), bytes. */
  panelBytes: number
}

interface PanelGpu {
  context: GPUCanvasContext
  canvas: HTMLCanvasElement
  slice: SlicePass
  volume: VolumePass
  /** The vessels as lines (and how many of them reach into the grid), and as tubes (made at the
   * panel's first tubes, kept as its views change). */
  vessels: VesselPass
  linesWithin: number
  tubes?: VesselTubes
  /** What the vessels were last set of (their key), and the key being read. */
  vesselsKey: string
  vesselsPending: string
  /** The vessel pieces the last frame drew (as lines or tubes), and the tubes. */
  drawn: { pieces: number; tubes: number }
  last: string
  /** The finest level the panel draws now (its note). */
  level: number
  /** The camera of the last frame: a change starts a move. */
  cameraKey: string
  /** While the camera moves (until this time, ms), the volume draws coarser and faster. */
  movingUntil: number
  /** The iso-surfaces, made at the panel's first iso view. */
  iso?: IsoPass
  /** What the iso-surfaces were last built of; the table and the level they show. */
  isoKey: string
  isoTable?: string
  isoLevel?: number
  /** The last frame drew the iso-surfaces. */
  isoShown: boolean
  /** Why the iso-surfaces are not whole, where they are not. */
  isoNote: string
  /**
   * The multisampled colour and depth of the iso view, and of the volume view's tubes, the
   * canvas's size (`ISO_SAMPLES` samples, resolved into the canvas).
   */
  targets?: { colour: GPUTexture; depth: GPUTexture }
  /** The flow lines and the arrows, made at the panel's first flow. */
  flowLines?: FlowLines
  arrows?: Arrows
  /** What the flow lines and the arrows were last made of. */
  flowKey: string
  arrowsKey: string
}

/** The most bricks of the level the flow is traced at (per component). */
const FLOW_BRICKS = 64
/** The seeds of the flow lines along each in-plane axis of the plane. */
const FLOW_SEEDS = 16
/** The arrows' spacing on the screen, px. */
const ARROW_PX = 28

/** The most bricks of the level an iso view builds its surfaces at. */
const ISO_BRICKS = 160

/** The lumen values of the vessels kept (store, field and time each): playback's times ahead too. */
const VESSEL_VALUES_KEPT = 40
/** The frames a page table not wanted is kept (about 2 s at 60 frames a second). */
const TABLE_FRAMES_KEPT = 120

/** How long after the camera's last change it counts as moving, ms. */
const MOVING_MS = 250
/** The levels a moving volume draws coarser than at rest; playback draws at most as many. */
export const MOVING_LEVELS = 2

/**
 * Playback's margins on the measured brick rate: a time's bricks at the speed take at most this
 * much of it (a finer level than the one playing only within the stricter one, so that the level
 * does not flip at the margin).
 */
const PLAY_RATE_SHARE = 0.8
const PLAY_FINER_SHARE = 0.6

/**
 * The bricks `keys` of a view of `image` drawn at level `finest`, played `coarser` levels coarser:
 * each image's from `coarser` levels above `finest` on (at most its coarsest), and the level the
 * view draws.
 */
function coarsened(
  keys: BrickKey[],
  finest: number,
  image: string,
  coarser: number,
): { keys: BrickKey[]; finest: number } {
  const floor = finest + coarser
  const coarsest = new Map<string, number>()
  for (const k of keys) coarsest.set(k.image, Math.max(coarsest.get(k.image) ?? 0, k.level))
  return {
    keys: keys.filter((k) => k.level >= Math.min(floor, coarsest.get(k.image) ?? floor)),
    finest: Math.min(floor, coarsest.get(image) ?? floor),
  }
}

/** The grid's box, um. */
export function gridBox(meta: VoxelMeta): Box3 {
  const { minUm, voxelUm, dims } = meta.grid
  return {
    min: [...minUm],
    max: [minUm[0] + dims[0] * voxelUm, minUm[1] + dims[1] * voxelUm, minUm[2] + dims[2] * voxelUm],
  }
}

export class VoxelEngine {
  readonly device: GPUDevice
  readonly atlas: Atlas
  readonly stores: VoxelStore[] = []
  readonly #sources: (string | FileSystemDirectoryHandle)[] = []
  readonly #pool: DecodePool
  readonly #scheduler: BrickScheduler
  readonly #tables = new Map<string, PageTable>()
  /** The frame each table was last wanted in: a table not wanted for a while is dropped. */
  readonly #tableFrame = new Map<string, number>()
  readonly #arrived: { k: BrickKey; data: Float32Array | 'absent' }[] = []
  /** The ids of the bricks arrived but not yet uploaded: not requested again meanwhile. */
  readonly #arrivedIds = new Set<string>()
  readonly #panels = new Map<number, PanelGpu>()
  readonly #vessels = new Map<number, Promise<Vessels | undefined>>()
  /** The lumen values of the vessels per store, field and time: the last few, as promises. */
  readonly #vesselValues = new Map<string, Promise<Float32Array | undefined>>()
  /** The keys of `#vesselValues` whose read has ended. */
  readonly #vesselValuesDone = new Set<string>()
  readonly #format: GPUTextureFormat
  #frames = 0
  readonly #frameMs: number[] = []
  /** How long the last bricks took from their request to their arrival, ms. */
  readonly #brickMs: number[] = []
  readonly #made = performance.now()
  #firstPicture: number | undefined
  #dirty = true
  /** A camera moved in the last frame. */
  #moving = false
  #failed = 0
  #lastFailure = ''
  #deviceLost: string | undefined
  #iso: { level: number; ms: number; key: string } | undefined
  #flow: { level: number; ms: number; key: string; vertices: number } | undefined

  private constructor(device: GPUDevice, atlas: Atlas) {
    this.device = device
    this.atlas = atlas
    void device.lost.then((info) => {
      this.#deviceLost = info.message || info.reason
    })
    this.#format = navigator.gpu.getPreferredCanvasFormat()
    this.#pool = new DecodePool()
    this.#scheduler = new BrickScheduler({
      load: (k, signal) => {
        const start = performance.now()
        return this.#pool.load(k, signal).then((data) => {
          this.#brickMs.push(performance.now() - start)
          if (this.#brickMs.length > 400) this.#brickMs.shift()
          return data
        })
      },
      maxInFlight: 2 * this.#pool.size + 2,
      resident: (id) => this.#resident(id),
      onBrick: (k, data) => {
        this.#arrived.push({ k, data })
        this.#arrivedIds.add(brickId(k))
        this.#dirty = true
      },
      onFailed: (_k, error) => {
        this.#failed++
        this.#lastFailure = error.message
      },
    })
  }

  static async create(budgetBytes: number): Promise<VoxelEngine> {
    const device = await shareDevice()
    return new VoxelEngine(device, await Atlas.create(device, budgetBytes))
  }

  async addStore(source: string | FileSystemDirectoryHandle): Promise<number> {
    const store = await openVoxelStore(source)
    const index = this.stores.length
    this.stores.push(store)
    this.#sources.push(source)
    // a URL as the store resolved it: a relative one would resolve against the workers' module
    this.#pool.register(index, typeof source === 'string' ? store.meta.href : source)
    this.#dirty = true
    return index
  }

  stats(): EngineStats {
    let vessels = 0
    let tubes = 0
    for (const p of this.#panels.values()) {
      vessels = Math.max(vessels, p.drawn.pieces)
      tubes = Math.max(tubes, p.drawn.tubes)
    }
    return {
      frameMs: [...this.#frameMs],
      brickMs: [...this.#brickMs],
      brickRate: this.#scheduler.rate,
      firstPicture: this.#firstPicture,
      atlasBytes: this.atlas.bytes,
      resident: this.atlas.used,
      loading: this.#scheduler.loading + this.#arrived.length,
      frames: this.#frames,
      vessels,
      tubes,
      failed: this.#failed,
      lastFailure: this.#lastFailure,
      tables: this.#tables.size,
      deviceLost: this.#deviceLost,
      iso: this.#iso,
      flow: this.#flow,
      panelBytes: this.#panelBytes(),
    }
  }

  /** The bricks of image `image` of store `store` at `time` on the GPU (resident). */
  residentAt(store: number, image: string, time: number): number {
    const s = this.stores[store]
    const t = s && imageOf(s.meta, image)?.kind === 'property' ? 0 : time
    const table = this.#tables.get(this.#tableKey(store, image, t))
    if (!table) return 0
    let n = 0
    table.levels.forEach((l, level) => {
      for (let z = 0; z < l.bricks[2]; z++)
        for (let y = 0; y < l.bricks[1]; y++)
          for (let x = 0; x < l.bricks[0]; x++) if (this.atlas.has(table, level, [x, y, z])) n++
    })
    return n
  }

  /** The vertices of panel `id`'s iso-surfaces (0 before its first build). */
  async isoVertices(id: number): Promise<number> {
    return (await this.#panels.get(id)?.iso?.vertexCount()) ?? 0
  }

  /** The images with a brick on the GPU, by name. */
  residentImages(): string[] {
    const out = new Set<string>()
    for (const table of this.#tables.values()) {
      if (table.entries.some((e) => e !== NOT_RESIDENT && e !== ABSENT)) {
        out.add(table.key.split('/')[1] ?? '')
      }
    }
    return [...out]
  }

  /** The size of panel `id`'s canvas, device px. */
  canvasSize(id: number): [number, number] | undefined {
    const p = this.#panels.get(id)
    return p ? [p.canvas.width, p.canvas.height] : undefined
  }

  /** The level panel `id` draws now. */
  levelOf(id: number): number | undefined {
    return this.#panels.get(id)?.level
  }

  attach(id: number, canvas: HTMLCanvasElement): void {
    const context = canvas.getContext('webgpu')
    if (!context) throw new Error('no WebGPU context for the canvas')
    context.configure({ device: this.device, format: this.#format, alphaMode: 'premultiplied' })
    this.#panels.set(id, {
      context,
      canvas,
      slice: new SlicePass(this.device, this.atlas, this.#format, 'colour'),
      volume: new VolumePass(this.device, this.atlas, this.#format, 'colour'),
      vessels: new VesselPass(this.device, this.#format),
      vesselsKey: '',
      vesselsPending: '',
      linesWithin: 0,
      drawn: { pieces: 0, tubes: 0 },
      last: '',
      level: 0,
      cameraKey: '',
      movingUntil: 0,
      isoKey: '',
      isoShown: false,
      isoNote: '',
      flowKey: '',
      arrowsKey: '',
    })
    this.#dirty = true
  }

  detach(id: number): void {
    const p = this.#panels.get(id)
    if (!p) return
    p.slice.destroy()
    p.volume.destroy()
    p.vessels.destroy()
    p.tubes?.destroy()
    p.iso?.destroy()
    this.#dropTargets(p)
    p.flowLines?.destroy()
    p.arrows?.destroy()
    this.#panels.delete(id)
  }

  invalidate(): void {
    this.#dirty = true
  }

  #tableKey(store: number, image: string, time: number): string {
    return `${String(store)}/${image}/${String(time)}`
  }

  table(store: number, image: string, time: number): PageTable | undefined {
    const s = this.stores[store]
    const img = s ? imageOf(s.meta, image) : undefined
    if (!s || !img) return undefined
    const t = img.kind === 'property' ? 0 : time
    const key = this.#tableKey(store, image, t)
    let table = this.#tables.get(key)
    if (!table) {
      if (img.levels.length > MAX_LEVELS) {
        this.#lastFailure = `${image} has ${String(img.levels.length)} levels, more than the ${String(MAX_LEVELS)} the viewer draws`
        return undefined
      }
      table = new PageTable(
        this.device,
        key,
        img.levels.map((l) => ({ dims: levelDims(l) })),
        s.meta.grid.minUm,
        s.meta.grid.voxelUm,
      )
      this.#tables.set(key, table)
    }
    return table
  }

  #resident(id: string): boolean {
    if (this.#arrivedIds.has(id)) return true
    // `brickId`: store/image/level/time/x,y,z; the tables are keyed store/image/time
    const [store, image, level, time, xyz] = id.split('/')
    const table = this.#tables.get(`${store ?? ''}/${image ?? ''}/${time ?? ''}`)
    if (!table) return false
    const brick = (xyz ?? '').split(',').map(Number) as [number, number, number]
    return this.atlas.has(table, Number(level), brick)
  }

  /** The bricks panel `view` wants (`width` x `height` px), and the level it draws. */
  #wanted(view: PanelView, width: number, height: number): { keys: BrickKey[]; finest: number } {
    const store = this.stores[view.store]
    if (!store) return { keys: [], finest: 0 }
    const meta = store.meta
    const img = imageOf(meta, view.image)
    const time = img?.kind === 'property' ? 0 : view.time
    let keys: BrickKey[]
    let finest: number
    // the bricks of other images the view draws (its lines'), after its own
    const extra: BrickKey[] = []
    if (view.view === 'slice') {
      const zoom = view.zoom ?? this.fitZoom(meta, view.axis, width, height)
      const [w, h] = [width * zoom.umPerPixel, height * zoom.umPerPixel]
      keys = wantedForSlice(
        {
          axis: view.axis,
          positionUm: view.slicePos,
          viewBoxUm: [
            zoom.centre[0] - w / 2,
            zoom.centre[1] - h / 2,
            zoom.centre[0] + w / 2,
            zoom.centre[1] + h / 2,
          ],
          umPerPixel: zoom.umPerPixel,
        },
        meta,
        view.image,
        view.time,
      )
      finest = levelFor(zoom.umPerPixel, meta, view.image, view.time)
      // the lines' image on the same plane, after the image's own bricks
      const lines = view.lines && imageOf(meta, view.lines.image)
      if (view.lines && lines) {
        const lineTime = lines.kind === 'property' ? 0 : view.time
        const more = wantedForSlice(
          {
            axis: view.axis,
            positionUm: view.slicePos,
            viewBoxUm: [
              zoom.centre[0] - w / 2,
              zoom.centre[1] - h / 2,
              zoom.centre[0] + w / 2,
              zoom.centre[1] + h / 2,
            ],
            umPerPixel: zoom.umPerPixel,
          },
          meta,
          view.lines.image,
          view.time,
        )
        extra.push(...more.map((k) => ({ ...k, store: view.store, time: lineTime })))
      }
    } else if (view.view === 'iso') {
      keys = wantedForIso(meta, view.image, view.time, ISO_BRICKS)
      finest = isoLevel(meta, view.image, view.time, ISO_BRICKS)
    } else {
      const orbit = view.orbit ?? defaultOrbit(gridBox(meta), width / Math.max(1, height))
      keys = wantedForVolume(
        { eye: eye(orbit), heightPx: height },
        meta,
        view.image,
        view.time,
        256,
      )
      finest = keys.reduce((m, k) => Math.min(m, k.level), Infinity)
      if (!Number.isFinite(finest)) finest = 0
    }
    keys = [...keys.map((k) => ({ ...k, store: view.store, time })), ...extra]
    if (view.coarser) ({ keys, finest } = coarsened(keys, finest, view.image, view.coarser))
    if (view.flow && (view.flow.lines || view.flow.arrows)) {
      for (const name of VELOCITY_IMAGES) {
        if (!imageOf(meta, name)) continue
        keys.push(
          ...wantedForIso(meta, name, 0, FLOW_BRICKS).map((k) => ({ ...k, store: view.store })),
        )
      }
    }
    return { keys, finest }
  }

  /**
   * The finest level from `from` of `tables` at which every brick of each has arrived (resident
   * or absent); none while a level of each is still loading.
   */
  #wholeLevel(tables: PageTable[], from: number): number | undefined {
    const first = tables[0]
    if (!first) return undefined
    for (let l = Math.max(0, from); l < first.levels.length; l++) {
      const whole = tables.every((table) => {
        const lv = table.levels[l]
        if (!lv) return false
        const [nx, ny, nz] = lv.bricks
        for (let z = 0; z < nz; z++)
          for (let y = 0; y < ny; y++)
            for (let x = 0; x < nx; x++) {
              if (table.get(l, [x, y, z]) === NOT_RESIDENT) return false
            }
        return true
      })
      if (whole) return l
    }
    return undefined
  }

  /** The velocity's tables of panel `view`'s store, where it has one. */
  #velocity(view: PanelView): VelocityTables | undefined {
    const tables = VELOCITY_IMAGES.map((name) => this.table(view.store, name, 0))
    const [x, y, z] = tables
    return x && y && z ? [x, y, z] : undefined
  }

  /**
   * The flow of panel `p` drawn into `pass`: its lines traced again where the plane, the level
   * or the store changed, its arrows (a slice) again where the view did; `depth` among the
   * iso-surfaces.
   */
  #drawFlow(
    p: PanelGpu,
    view: PanelView,
    pass: GPURenderPassEncoder,
    viewProj: Float32Array,
    depth: boolean,
  ): void {
    const flow = view.flow
    const store = this.stores[view.store]
    const tables = flow && this.#velocity(view)
    if (!flow || !store || !tables) return
    const meta = store.meta
    const from = isoLevel(meta, VELOCITY_IMAGES[0], 0, FLOW_BRICKS)
    const level = this.#wholeLevel(tables, from)
    if (level === undefined) return
    const frame = { viewProj, range: flow.range, log: true, colormap: 'magma' as const }
    if (flow.lines) {
      p.flowLines ??= new FlowLines(this.device, this.atlas, this.#format)
      const key = JSON.stringify([view.store, level, view.axis, view.slicePos])
      if (key !== p.flowKey) {
        p.flowKey = key
        const box = gridBox(meta)
        const [u, v] = planeAxes(view.axis)
        const seeds = new Float32Array(FLOW_SEEDS * FLOW_SEEDS * 3)
        for (let j = 0; j < FLOW_SEEDS; j++)
          for (let i = 0; i < FLOW_SEEDS; i++) {
            const at = 3 * (j * FLOW_SEEDS + i)
            seeds[at + view.axis] = view.slicePos
            const [u0, u1] = [box.min[u] ?? 0, box.max[u] ?? 0]
            const [v0, v1] = [box.min[v] ?? 0, box.max[v] ?? 0]
            seeds[at + u] = u0 + ((i + 0.5) / FLOW_SEEDS) * (u1 - u0)
            seeds[at + v] = v0 + ((j + 0.5) / FLOW_SEEDS) * (v1 - v0)
          }
        // a step of half the level's voxel: about a voxel's worth of line per two steps
        const stepUm = 0.5 * meta.grid.voxelUm * 2 ** level
        const start = performance.now()
        p.flowLines.trace(tables, level, seeds, FLOW_STEPS, stepUm)
        this.device.queue.onSubmittedWorkDone().then(
          () => {
            this.#flow = {
              level,
              ms: performance.now() - start,
              key,
              vertices: p.flowLines?.count ?? 0,
            }
          },
          (error: unknown) => {
            this.#lastFailure = `the flow lines: ${String(error)}`
          },
        )
      }
      p.flowLines.draw(pass, frame, depth)
    }
    if (flow.arrows && view.view === 'slice') {
      p.arrows ??= new Arrows(this.device, this.atlas, this.#format)
      const zoom = view.zoom ?? this.fitZoom(meta, view.axis, p.canvas.width, p.canvas.height)
      const spacing = ARROW_PX * zoom.umPerPixel
      const counts: [number, number] = [
        Math.min(128, Math.ceil(p.canvas.width / ARROW_PX)),
        Math.min(128, Math.ceil(p.canvas.height / ARROW_PX)),
      ]
      const origin: [number, number] = [
        zoom.centre[0] - ((counts[0] - 1) / 2) * spacing,
        zoom.centre[1] - ((counts[1] - 1) / 2) * spacing,
      ]
      const key = JSON.stringify([
        view.store,
        level,
        view.axis,
        view.slicePos,
        origin,
        spacing,
        flow.range,
      ])
      if (key !== p.arrowsKey) {
        p.arrowsKey = key
        p.arrows.build(
          tables,
          level,
          { axis: view.axis, positionUm: view.slicePos, origin, spacingUm: spacing, counts },
          flow.range,
          true,
        )
      }
      p.arrows.draw(pass, frame)
    }
  }

  /** The zoom of a slice view that shows the whole plane. */
  fitZoom(
    meta: VoxelMeta,
    axis: 0 | 1 | 2,
    width: number,
    height: number,
  ): { centre: [number, number]; umPerPixel: number } {
    const box = gridBox(meta)
    const [u, v] = planeAxes(axis)
    const at = (c: Vec3, a: number): number => c[a] ?? 0
    const eu = at(box.max, u) - at(box.min, u)
    const ev = at(box.max, v) - at(box.min, v)
    return {
      centre: [(at(box.min, u) + at(box.max, u)) / 2, (at(box.min, v) + at(box.max, v)) / 2],
      umPerPixel: Math.max(eu / Math.max(1, width), ev / Math.max(1, height)),
    }
  }

  viewProj(view: PanelView, width: number, height: number): Float32Array | undefined {
    const store = this.stores[view.store]
    if (!store) return undefined
    if (view.view === 'slice') {
      const zoom = view.zoom ?? this.fitZoom(store.meta, view.axis, width, height)
      return orthoForView(view.axis, zoom.centre, zoom.umPerPixel, width, height)
    }
    const box = gridBox(store.meta)
    const aspect = width / Math.max(1, height)
    const orbit = this.#orbitOf(store.meta, view, width, height)
    return multiply(projMatrix(orbit, aspect, box), viewMatrix(orbit))
  }

  /** The camera of a 3D view of `view` on a canvas of `width` x `height`. */
  #orbitOf(meta: VoxelMeta, view: PanelView, width: number, height: number): Orbit {
    return view.orbit ?? defaultOrbit(gridBox(meta), width / Math.max(1, height))
  }

  /**
   * Where the point `p` (um) lies in panel `id`'s canvas drawn with `view`, CSS px from its top
   * left; none behind the eye.
   */
  screenOf(id: number, view: PanelView, p: Vec3): [number, number] | undefined {
    const canvas = this.#panels.get(id)?.canvas
    const m = canvas && this.viewProj(view, canvas.width, canvas.height)
    if (!canvas || !m) return undefined
    const clip = [0, 1, 2, 3].map(
      (r) =>
        (m[r] ?? 0) * p[0] + (m[4 + r] ?? 0) * p[1] + (m[8 + r] ?? 0) * p[2] + (m[12 + r] ?? 0),
    )
    const w = clip[3] ?? 0
    if (w <= 0) return undefined
    return [
      (((clip[0] ?? 0) / w + 1) / 2) * canvas.clientWidth,
      ((1 - (clip[1] ?? 0) / w) / 2) * canvas.clientHeight,
    ]
  }

  /**
   * Whether every brick panels `views` (by id) want has arrived on the GPU (or is absent from the
   * store, or failed: nothing to wait for), and the vessels' lumen values they are coloured by: a
   * time playback can step to.
   */
  ready(views: Map<number, PanelView>): boolean {
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      for (const k of this.#wanted(view, p.canvas.width, p.canvas.height).keys) {
        const brick = brickId(k)
        if (this.#scheduler.absent.has(brick) || this.#scheduler.failed.has(brick)) continue
        const table = this.#tables.get(this.#tableKey(k.store, k.image, k.time))
        if (!table || !this.atlas.has(table, k.level, [k.x, k.y, k.z])) return false
      }
      const lumen = view.vessels?.colour === 'lumen' && view.view !== 'slice'
      const meta = this.stores[view.store]?.meta
      const field = meta !== undefined && imageOf(meta, view.image)?.kind === 'field'
      if (lumen && field && !this.#vesselValuesDone.has(this.#lumenKey(view))) {
        return false
      }
    }
    return true
  }

  /**
   * How playing the panels at `speed` output times a second loads, `times` their views at rest
   * (by id) of the next times, nearest first: the levels coarser than at rest they draw, the least
   * of 0 to `MOVING_LEVELS` at which the measured rate delivers the bricks of the costliest of
   * those times (of the images over time: a property's are read once) within a step, by a margin
   * (finer than `current`, the level playing, only by a stricter one), and coarser still where the
   * atlas holds no two times of them; and the times loaded ahead, `ahead` as far as the atlas
   * holds them. Before the rate is measured, `MOVING_LEVELS`.
   */
  playback(
    times: Map<number, PanelView>[],
    speed: number,
    current: number,
    ahead: number,
  ): PlaybackPlan {
    const capacity = Math.floor(0.9 * this.atlas.slots)
    /** Per time, its panels' bricks at rest and the level each draws. */
    const atRest = times.map((views) =>
      [...views].flatMap(([id, view]) => {
        const p = this.#panels.get(id)
        const meta = this.stores[view.store]?.meta
        if (!p || !meta) return []
        const { keys, finest } = this.#wanted(view, p.canvas.width, p.canvas.height)
        const fields = keys.filter((k) => imageOf(meta, k.image)?.kind === 'field')
        return [{ keys: fields, finest, image: view.image }]
      }),
    )
    /** The bricks of the costliest time at `coarser` levels coarser than at rest. */
    const perTime = (coarser: number): number =>
      Math.max(
        0,
        ...atRest.map((panels) => {
          const ids = new Set<string>()
          for (const { keys, finest, image } of panels) {
            for (const k of coarsened(keys, finest, image, coarser).keys) ids.add(brickId(k))
          }
          return ids.size
        }),
      )
    const rate = this.#scheduler.rate
    let coarser = MOVING_LEVELS
    if (rate !== undefined) {
      for (let d = 0; d < MOVING_LEVELS; d++) {
        const share = d < current ? PLAY_FINER_SHARE : PLAY_RATE_SHARE
        if (perTime(d) * speed <= share * rate) {
          coarser = d
          break
        }
      }
    }
    let n = perTime(coarser)
    while (2 * n > capacity && coarser < MAX_LEVELS) {
      coarser++
      n = perTime(coarser)
    }
    return {
      coarser,
      ahead: Math.max(1, Math.min(ahead, Math.floor(capacity / Math.max(1, n)) - 1)),
    }
  }

  /**
   * One frame of the panels `views` (by id): wants, uploads, draws. `ahead`: the views of the
   * times to load next (by id, nearest first), wanted after everything shown now.
   */
  frame(views: Map<number, PanelView>, ahead: Map<number, PanelView>[] = []): void {
    this.#frames++
    const frameStart = performance.now()
    let drew = false
    let anyMoving = false
    const wanted: BrickKey[] = []
    const levels = new Map<number, number>()
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      const { keys, finest } = this.#wanted(view, p.canvas.width, p.canvas.height)
      levels.set(id, finest)
      wanted.push(...keys)
    }
    for (const next of ahead) {
      for (const [id, view] of next) {
        const p = this.#panels.get(id)
        if (!p) continue
        wanted.push(...this.#wanted(view, p.canvas.width, p.canvas.height).keys)
        // the vessels' lumen values of the times ahead too, read meanwhile
        if (view.vessels?.colour === 'lumen' && view.view !== 'slice') void this.#lumenOf(view)
      }
    }
    const unique = new Map(wanted.map((k) => [brickId(k), k]))
    // the bricks of the times shown now first (a property's of a panel too: at time 0 whatever
    // the time), then the other properties' (the flow's: read once), then those of each time
    // ahead in turn; within each, every panel's coarsest bricks before any panel's finer ones (a
    // stable sort keeps each level's order: the panels in turn, nearest first)
    const shown = [...unique.values()]
    const order = new Map(shown.map((k, i) => [k, i]))
    const timeRanks = new Map<string, number>()
    const propertyTables = new Set<string>()
    const ranked = (vs: Map<number, PanelView>, rank: number) => {
      for (const v of vs.values()) {
        const at = `${String(v.store)}/${String(v.time)}`
        timeRanks.set(at, Math.min(timeRanks.get(at) ?? rank, rank))
        const meta = this.stores[v.store]?.meta
        if (meta && imageOf(meta, v.image)?.kind === 'property')
          propertyTables.add(this.#tableKey(v.store, v.image, 0))
      }
    }
    ranked(views, 0)
    ahead.forEach((next, j) => {
      ranked(next, j + 2)
    })
    const ranks = new Map<BrickKey, number>()
    for (const k of shown) {
      const meta = this.stores[k.store]?.meta
      const property = meta && imageOf(meta, k.image)?.kind === 'property'
      ranks.set(
        k,
        property
          ? propertyTables.has(this.#tableKey(k.store, k.image, 0))
            ? 0
            : 1
          : (timeRanks.get(`${String(k.store)}/${String(k.time)}`) ?? ahead.length + 2),
      )
    }
    shown.sort((a, b) => {
      const pa = ranks.get(a) ?? 0
      const pb = ranks.get(b) ?? 0
      if (pa !== pb) return pa - pb
      if (a.level !== b.level) return b.level - a.level
      return (order.get(a) ?? 0) - (order.get(b) ?? 0)
    })
    // never more than the atlas holds (with room to turn over): the finest and the next time's
    // bricks past it wait; coarser levels stand in for them
    const fit = shown.slice(0, Math.max(1, Math.floor(0.9 * this.atlas.slots)))
    this.#scheduler.want(fit)
    // the bricks wanted now are drawn now: they keep their slots, also against this frame's
    // uploads; their tables are in use
    const fitIds = new Set<string>()
    for (const k of fit) {
      fitIds.add(brickId(k))
      const key = this.#tableKey(k.store, k.image, k.time)
      this.#tableFrame.set(key, this.#frames)
      const table = this.#tables.get(key)
      if (table) this.atlas.touch(table, k.level, [k.x, k.y, k.z], this.#frames)
    }
    // uploads within about 6 ms while a camera moves (the frame stays smooth), 14 ms at rest; an
    // arrival no longer wanted is dropped
    const start = performance.now()
    const uploadMs = this.#moving ? 6 : 14
    while (this.#arrived.length > 0 && performance.now() - start < uploadMs) {
      const next = this.#arrived.shift()
      if (!next) break
      this.#arrivedIds.delete(brickId(next.k))
      if (!fitIds.has(brickId(next.k))) continue
      const table = this.table(next.k.store, next.k.image, next.k.time)
      if (!table) continue
      if (
        !this.atlas.upload(
          table,
          next.k.level,
          [next.k.x, next.k.y, next.k.z],
          next.data,
          this.#frames,
        )
      ) {
        this.#arrived.unshift(next)
        this.#arrivedIds.add(brickId(next.k))
        break
      }
      this.#dirty = true
    }
    // the tables of the views mark themselves used too (their bricks may all be absent)
    for (const v of views.values()) {
      const meta = this.stores[v.store]?.meta
      const t = meta && imageOf(meta, v.image)?.kind === 'property' ? 0 : v.time
      this.#tableFrame.set(this.#tableKey(v.store, v.image, t), this.#frames)
    }
    // a table not wanted for a while gives back its bricks and buffers
    for (const [key, table] of this.#tables) {
      if (this.#frames - (this.#tableFrame.get(key) ?? 0) > TABLE_FRAMES_KEPT) {
        this.atlas.dropTable(table)
        this.#tables.delete(key)
        this.#tableFrame.delete(key)
      }
    }
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      const finest = levels.get(id) ?? 0
      // an iso view draws the level its surfaces were built at
      p.level = view.view === 'iso' ? (p.isoLevel ?? finest) : finest
      const camera = JSON.stringify([view.orbit, view.zoom, view.slicePos, view.axis, view.view])
      const now = performance.now()
      if (camera !== p.cameraKey) {
        if (p.cameraKey !== '') p.movingUntil = now + MOVING_MS
        p.cameraKey = camera
      }
      const moving = now < p.movingUntil
      if (moving) anyMoving = true
      const key = JSON.stringify([view, p.canvas.width, p.canvas.height, finest, moving])
      if (!this.#dirty && key === p.last) continue
      p.last = key
      this.#draw(p, view, finest, moving)
      drew = true
    }
    this.#dirty = this.#arrived.length > 0 || this.#scheduler.loading > 0 || anyMoving
    this.#moving = anyMoving
    if (drew) {
      const resident = this.atlas.used > 0
      this.device.queue.onSubmittedWorkDone().then(
        () => {
          const now = performance.now()
          this.#frameMs.push(now - frameStart)
          if (this.#frameMs.length > 600) this.#frameMs.shift()
          if (resident && this.#firstPicture === undefined) this.#firstPicture = now - this.#made
        },
        (error: unknown) => {
          this.#lastFailure = `a frame: ${String(error)}`
        },
      )
    }
  }

  #draw(p: PanelGpu, view: PanelView, finest: number, moving: boolean): void {
    this.#release(p, view)
    p.drawn = { pieces: 0, tubes: 0 }
    const table = this.table(view.store, view.image, view.time)
    const viewProj = this.viewProj(view, p.canvas.width, p.canvas.height)
    if (view.view === 'iso') {
      this.#drawIso(p, view, finest, table, viewProj)
      return
    }
    const encoder = this.device.createCommandEncoder({ label: 'voxel frame' })
    const canvas = p.context.getCurrentTexture().createView()
    const volumeFrame = (t: PageTable, m: Float32Array): VolumeFrame => ({
      table: t,
      viewProj: m,
      viewport: [p.canvas.width, p.canvas.height],
      // moving: coarser levels and a longer step; at rest the finest the view wants
      finest: moving ? Math.min(t.levels.length - 1, finest + MOVING_LEVELS) : finest,
      range: view.range,
      log: view.log,
      colormap: view.colormap,
      opacity: view.opacity,
      mode: 'composite',
      moving,
      ...(view.clip ? { clip: view.clip } : {}),
    })
    // the volume's tubes first, multisampled; the volume over them in their target, each sample's
    // ray ending at what it shows of them; resolved into the canvas
    const tubes =
      view.view === 'volume' && table && viewProj ? this.#tubesFor(p, view, viewProj) : undefined
    // a slice, or a volume without tubes, draws nothing multisampled
    if (!tubes) this.#dropTargets(p)
    if (tubes && table && viewProj) {
      const first = this.#beginMultisampled(encoder, p, undefined, true)
      tubes.encode(first)
      first.end()
      p.drawn = { pieces: tubes.pieces, tubes: tubes.count }
      const targets = p.targets
      if (targets) {
        const over = encoder.beginRenderPass({
          label: 'voxel volume over the tubes',
          colorAttachments: [
            {
              view: targets.colour.createView(),
              resolveTarget: canvas,
              loadOp: 'load',
              storeOp: 'discard',
            },
          ],
        })
        p.volume.draw(over, { ...volumeFrame(table, viewProj), depth: targets.depth })
        over.end()
      }
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: canvas,
          loadOp: tubes ? 'load' : 'clear',
          storeOp: 'store',
          clearValue: [0, 0, 0, 0],
        },
      ],
    })
    if (table && viewProj) {
      if (view.view === 'slice') {
        p.slice.draw(pass, {
          table,
          axis: view.axis,
          positionUm: view.slicePos,
          viewProj,
          finest,
          range: view.range,
          log: view.log,
          colormap: view.colormap,
        })
        const lines = view.lines
        const linesTable = lines && this.table(view.store, lines.image, view.time)
        if (lines && linesTable) {
          p.slice.drawLines(pass, {
            table: linesTable,
            axis: view.axis,
            positionUm: view.slicePos,
            viewProj,
            finest: Math.min(finest, linesTable.levels.length - 1),
            levels: lines.levels,
          })
        }
        this.#drawFlow(p, view, pass, viewProj, false)
      } else {
        if (!tubes) {
          if (this.#linesFor(p, view)) {
            p.vessels.draw(pass, viewProj, this.#keptBox(view))
            p.drawn.pieces = p.linesWithin
          }
          p.volume.draw(pass, volumeFrame(table, viewProj))
        }
        this.#drawFlow(p, view, pass, viewProj, false)
      }
    }
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /**
   * Begins a pass of panel `p`'s multisampled targets (`ISO_SAMPLES` samples, made again at a new
   * size), cleared, resolved into `canvas` (none: its colour kept for a later pass); `keepDepth`:
   * its depth kept for a later pass (the volume's rays end at it).
   */
  #beginMultisampled(
    encoder: GPUCommandEncoder,
    p: PanelGpu,
    canvas: GPUTextureView | undefined,
    keepDepth = false,
  ): GPURenderPassEncoder {
    const { width, height } = p.canvas
    if (p.targets?.colour.width !== width || p.targets.colour.height !== height) {
      this.#dropTargets(p)
      const target = (label: string, format: GPUTextureFormat, usage: number) =>
        this.device.createTexture({
          label,
          size: [width, height],
          format,
          sampleCount: ISO_SAMPLES,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | usage,
        })
      p.targets = {
        colour: target('voxel multisampled colour', this.#format, 0),
        depth: target('voxel multisampled depth', ISO_DEPTH, GPUTextureUsage.TEXTURE_BINDING),
      }
    }
    return encoder.beginRenderPass({
      label: 'voxel multisampled',
      colorAttachments: [
        {
          view: p.targets.colour.createView(),
          ...(canvas ? { resolveTarget: canvas } : {}),
          loadOp: 'clear',
          storeOp: canvas ? 'discard' : 'store',
          clearValue: [0, 0, 0, 0],
        },
      ],
      depthStencilAttachment: {
        view: p.targets.depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: keepDepth ? 'store' : 'discard',
      },
    })
  }

  /** Frees panel `p`'s multisampled targets. */
  #dropTargets(p: PanelGpu): void {
    p.targets?.colour.destroy()
    p.targets?.depth.destroy()
    delete p.targets
  }

  /** Gives back the GPU memory of the passes panel `p` no longer draws with `view`. */
  #release(p: PanelGpu, view: PanelView): void {
    const tubes = view.view !== 'slice' && view.vessels?.style === 'tubes'
    const lines = view.view !== 'slice' && view.vessels?.style === 'lines'
    // the tubes' buffers given back, the pass kept (its pipelines are the device's anyway)
    if (!tubes && p.tubes && p.tubes.count > 0) {
      p.tubes.clear()
      p.vesselsKey = ''
    }
    if (!lines && p.vessels.count > 0) {
      p.vessels.set(undefined, undefined)
      p.vesselsKey = ''
    }
    if (view.view !== 'iso' && p.iso) {
      p.iso.destroy()
      delete p.iso
      delete p.isoTable
      delete p.isoLevel
      p.isoKey = ''
      p.isoShown = false
      p.isoNote = ''
    }
    if (!view.flow?.lines && p.flowLines) {
      p.flowLines.destroy()
      delete p.flowLines
      p.flowKey = ''
    }
    if (!(view.flow?.arrows && view.view === 'slice') && p.arrows) {
      p.arrows.destroy()
      delete p.arrows
      p.arrowsKey = ''
    }
  }

  /** The GPU memory of the panels' own passes (iso-surfaces, depth, flow), bytes. */
  #panelBytes(): number {
    let bytes = 0
    for (const p of this.#panels.values()) {
      if (p.iso) bytes += p.iso.capacity * 16
      // 4 bytes of colour and 4 of depth per sample
      if (p.targets) bytes += p.targets.colour.width * p.targets.colour.height * ISO_SAMPLES * 8
      bytes += (p.flowLines?.bytes ?? 0) + (p.arrows?.bytes ?? 0)
    }
    return bytes
  }

  /** Whether panel `id`'s last frame drew iso-surfaces. */
  isoShown(id: number): boolean {
    return this.#panels.get(id)?.isoShown ?? false
  }

  /** What panel `id`'s layers have to say (a cut iso-surface). */
  noteOf(id: number): string {
    return this.#panels.get(id)?.isoNote ?? ''
  }

  /**
   * The iso view of panel `p`: its surfaces built at the finest level from `finest` up whose bricks
   * have all arrived (a coarser one stands in meanwhile; one level, so no seams), again where the
   * image, the time, that level or the values change; then drawn with the vessels and the flow
   * among them, depth tested, multisampled (as the tubes are).
   */
  #drawIso(
    p: PanelGpu,
    view: PanelView,
    finest: number,
    table: PageTable | undefined,
    viewProj: Float32Array | undefined,
  ): void {
    const store = this.stores[view.store]
    p.iso ??= new IsoPass(this.device, this.atlas, this.#format)
    const iso = p.iso
    const values = view.iso?.levels ?? []
    if (table && store) {
      // the finest whole level: every brick arrived (resident or absent)
      const level = this.#wholeLevel([table], finest)
      const key = JSON.stringify([table.key, level, values])
      if (level !== undefined && key !== p.isoKey) {
        p.isoKey = key
        p.isoTable = table.key
        p.isoLevel = level
        const lv = table.levels[level]
        const n = (lv?.dims ?? [0, 0, 0]).map((d) => Math.ceil(d / 64))
        const bricks: [number, number, number][] = []
        for (let z = 0; z < (n[2] ?? 0); z++)
          for (let y = 0; y < (n[1] ?? 0); y++)
            for (let x = 0; x < (n[0] ?? 0); x++) {
              if (table.get(level, [x, y, z]) !== ABSENT) bricks.push([x, y, z])
            }
        const start = performance.now()
        iso.build(table, values, level, bricks.slice(0, MAX_ISO_BRICKS))
        const built = level
        const cut = bricks.length > MAX_ISO_BRICKS
        this.device.queue.onSubmittedWorkDone().then(
          () => {
            this.#iso = { level: built, ms: performance.now() - start, key }
            return iso.counts().then((c) => {
              p.isoNote =
                c.made > c.drawn || cut
                  ? `iso-surfaces cut at ${String(c.drawn / 3)} triangles: fewer values, or a smaller grid`
                  : ''
              this.#dirty = true
            })
          },
          (error: unknown) => {
            this.#lastFailure = `the iso-surfaces: ${String(error)}`
          },
        )
      }
    }
    const encoder = this.device.createCommandEncoder({ label: 'voxel iso frame' })
    const pass = this.#beginMultisampled(encoder, p, p.context.getCurrentTexture().createView())
    // the surfaces of the table shown now only: an older time's or image's are not drawn while
    // the new ones load (nor ever for a time the image is not written at)
    p.isoShown = viewProj !== undefined && store !== undefined && p.isoTable === table?.key
    if (viewProj && store) {
      if (p.isoShown) {
        const { width, height } = p.canvas
        iso.draw(pass, {
          viewProj,
          eye: eye(this.#orbitOf(store.meta, view, width, height)),
          range: view.range,
          log: view.log,
          colormap: view.colormap,
          ...(view.clip ? { clip: view.clip } : {}),
        })
      }
      const tubes = this.#tubesFor(p, view, viewProj)
      if (tubes) {
        tubes.encode(pass)
        p.drawn = { pieces: tubes.pieces, tubes: tubes.count }
      }
      if (this.#linesFor(p, view)) {
        p.vessels.draw(pass, viewProj, this.#keptBox(view), true)
        p.drawn.pieces = p.linesWithin
      }
      this.#drawFlow(p, view, pass, viewProj, true)
    }
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /**
   * Panel `p`'s tubes for a frame of `view` (`viewProj`), prepared, where it draws its vessels as
   * tubes and has some within the grid; else none.
   */
  #tubesFor(p: PanelGpu, view: PanelView, viewProj: Float32Array): VesselTubes | undefined {
    const store = this.stores[view.store]
    if (view.vessels?.style !== 'tubes' || !store) return undefined
    this.#vesselsFor(p, view)
    const tubes = p.tubes
    if (!tubes || tubes.count === 0) return undefined
    const { width, height } = p.canvas
    tubes.prepare({
      viewProj,
      orbit: this.#orbitOf(store.meta, view, width, height),
      viewport: [width, height],
      ...(view.clip ? { clip: view.clip } : {}),
    })
    return tubes
  }

  /** What a 3D view of `view` keeps of the grid (um): its box, cut by the cutaway's. */
  #keptBox(view: PanelView): Box3 {
    const store = this.stores[view.store]
    const grid: Box3 = store ? gridBox(store.meta) : { min: [0, 0, 0], max: [0, 0, 0] }
    const clip = view.clip ?? grid
    return {
      min: [0, 1, 2].map((a) => Math.max(grid.min[a as 0], clip.min[a as 0])) as Vec3,
      max: [0, 1, 2].map((a) => Math.min(grid.max[a as 0], clip.max[a as 0])) as Vec3,
    }
  }

  /** Whether panel `p` draws its vessels as lines with `view` (and has some). */
  #linesFor(p: PanelGpu, view: PanelView): boolean {
    if (view.vessels?.style !== 'lines') return false
    this.#vesselsFor(p, view)
    return p.vessels.count > 0
  }

  /**
   * Panel `p`'s vessels as `view` draws them (tubes or lines), read once per store, coloured by
   * the field's lumen values at its time or by tree: one read of the values per store, field and
   * time (the last few kept), started once whatever the frames that ask meanwhile; a read that
   * fails is reported, and the vessels keep what they were.
   */
  #vesselsFor(p: PanelGpu, view: PanelView): void {
    const drawn = view.vessels
    const store = this.stores[view.store]
    if (!drawn || !store) return
    const lumen = drawn.colour === 'lumen'
    const key = JSON.stringify([
      view.store,
      drawn,
      ...(lumen ? [view.image, view.time, view.range, view.log, view.colormap] : []),
    ])
    if (p.vesselsKey === key || p.vesselsPending === key) return
    p.vesselsPending = key
    let vessels = this.#vessels.get(view.store)
    if (!vessels) {
      vessels = store.vessels()
      this.#vessels.set(view.store, vessels)
    }
    const valuesKey = this.#lumenKey(view)
    const values = lumen ? this.#lumenOf(view) : Promise.resolve(undefined)
    const grid = gridBox(store.meta)
    Promise.all([vessels, values]).then(
      ([v, lumenValues]) => {
        if (p.vesselsPending !== key) return
        p.vesselsPending = ''
        p.vesselsKey = key
        const colours = v && pieceColours(v, lumenValues, view.range, view.log, view.colormap)
        if (drawn.style === 'tubes') {
          p.tubes ??= new VesselTubes(this.device, this.#format)
          p.tubes.set(v, grid, colours)
        } else {
          p.vessels.set(v, colours)
          p.linesWithin = v ? piecesWithin(v, grid) : 0
        }
        this.#dirty = true
      },
      (error: unknown) => {
        if (p.vesselsPending === key) p.vesselsPending = ''
        p.vesselsKey = key
        // read again when asked again; playback does not wait for values that fail
        if (lumen) this.#vesselValues.delete(valuesKey)
        this.#lastFailure = `the vessels: ${String(error instanceof Error ? error.message : error)}`
      },
    )
  }

  #lumenKey(view: PanelView): string {
    return `${String(view.store)}/${view.image}/${String(view.time)}`
  }

  /**
   * The vessels' lumen values of `view`'s image at its time (none for a property: they are stored
   * per field over time): read once, the last few kept.
   */
  #lumenOf(view: PanelView): Promise<Float32Array | undefined> {
    const key = this.#lumenKey(view)
    let values = this.#vesselValues.get(key)
    if (values) return values
    const store = this.stores[view.store]
    const field = store && imageOf(store.meta, view.image)?.kind === 'field'
    values = field ? store.vesselValues(view.image, view.time) : Promise.resolve(undefined)
    this.#vesselValues.set(key, values)
    const done = () => {
      if (this.#vesselValues.get(key) === values) this.#vesselValuesDone.add(key)
    }
    values.then(done, done)
    while (this.#vesselValues.size > VESSEL_VALUES_KEPT) {
      const oldest = this.#vesselValues.keys().next().value
      if (oldest === undefined) break
      this.#vesselValues.delete(oldest)
      this.#vesselValuesDone.delete(oldest)
    }
    return values
  }

  /** The value and the level a slice panel's plane holds at `p` (um), drawn in value mode. */
  async probe(view: PanelView, p: Vec3): Promise<{ value: number; level: number } | undefined> {
    const table = this.table(view.store, view.image, view.time)
    if (!table) return undefined
    const pass = new SlicePass(this.device, this.atlas, 'rg32float', 'value')
    const axis = view.axis
    const [u, v] = planeAxes(axis)
    const viewProj = orthoForView(axis, [p[u] ?? 0, p[v] ?? 0], 1, 1, 1)
    const texture = this.device.createTexture({
      size: [1, 1],
      format: 'rg32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    })
    const read = this.device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    const encoder = this.device.createCommandEncoder()
    const rp = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: [0, -1, 0, 0],
        },
      ],
    })
    pass.draw(rp, {
      table,
      axis,
      positionUm: p[axis],
      viewProj,
      finest: this.#panelsFinest(view),
      range: view.range,
      log: view.log,
      colormap: view.colormap,
    })
    rp.end()
    encoder.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow: 256 }, [1, 1])
    this.device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const f = new Float32Array(read.getMappedRange().slice(0, 8))
    read.unmap()
    read.destroy()
    texture.destroy()
    pass.destroy()
    return { value: f[0] ?? NaN, level: f[1] ?? -1 }
  }

  #panelsFinest(view: PanelView): number {
    for (const p of this.#panels.values()) if (p.last.includes(`"${view.image}"`)) return p.level
    return 0
  }

  destroy(): void {
    this.#scheduler.cancelAll()
    this.#pool.destroy()
    for (const id of [...this.#panels.keys()]) this.detach(id)
    for (const t of this.#tables.values()) t.destroy()
    this.atlas.destroy()
    releaseDevice()
  }
}
