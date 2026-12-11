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
import { View, type Camera } from '../../src/gpu/view'
import { fromPicture, planeBounds, type Box3 } from '../../src/slice/plane'
import { isFolder } from '../../src/source/location'
import type { StoreLocation, Vessels } from '../../src/source/types'
import { brickId, type BrickKey } from '../bricks/key'
import { DecodePool } from '../bricks/pool'
import { BrickScheduler } from '../bricks/scheduler'
import { isoLevel, levelFor, wantedForIso, wantedForSlice, wantedForVolume } from '../bricks/want'
import { Atlas, atlasBudget, MAX_LEVELS, NOT_RESIDENT, ABSENT, PageTable } from '../gpu/atlas'
import { Arrows } from '../gpu/arrows'
import { FlowLines, FLOW_STEPS, type VelocityTables } from '../gpu/flowlines'
import { ISO_DEPTH, ISO_SAMPLES, IsoPass, MAX_ISO_BRICKS } from '../gpu/iso-pass'
import { PickPass, pickAt, type VoxelPick } from '../gpu/pick-pass'
import { multiply, orthoForCamera, planeAxes } from '../gpu/plane'
import { SlicePass } from '../gpu/slice-pass'
import { pieceColours, piecesWithin, VesselPass } from '../gpu/vessel-pass'
import { VesselTubes } from '../gpu/vessel-tubes'
import { Kept } from './kept'
import { warmTubes } from '../../src/gpu3d/tubes'
import { VolumePass, type VolumeFrame } from '../gpu/volume-pass'
import { flatAxis, heldAt, imageOf, levelBricks, levelDims, type VoxelMeta } from '../store/meta'
import type { VoxelStore } from '../store/open'
import { planPanel } from './plan'

export interface PanelView {
  store: number
  image: string
  time: number
  view: 'volume' | 'slice' | 'iso'
  axis: 0 | 1 | 2
  /** The slice's position along its normal, um. */
  slicePos: number
  orbit?: Orbit
  /**
   * The camera of a slice view, as the FEM viewer's (src/gpu/view.ts: the picture's point at the
   * canvas's centre, CSS px per um); none: the plane fitted to the canvas, as the FEM viewer fits
   * it. The picture is the FEM viewer's: y downwards on a slice across z, z upwards across x or y.
   */
  camera?: Camera
  range: [number, number]
  log: boolean
  colormap: ColormapName
  /** The volume's extinction at the top of the range, per um of path (`defaultExtinction`). */
  extinction: number
  /**
   * Its bricks wanted, not drawn yet: its range waits for its image's sample (VoxelApp
   * `waitsForSample`), so that its first picture is in the range it keeps.
   */
  held?: boolean
  /**
   * The time index of its image's sample, still to come: the image's coarsest level wanted whole
   * at that time (`onCoarseBrick`), whatever time the view draws.
   */
  sample?: number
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

/** A read: its promise, and once it has ended its data (none where it failed). */
interface Read<T> {
  promise: Promise<T>
  ended: boolean
  data?: { value: T }
}

/** `promise` as a read whose end is known at once once it has ended. */
function read<T>(promise: Promise<T>): Read<T> {
  const r: Read<T> = { promise, ended: false }
  promise.then(
    (value) => {
      r.ended = true
      r.data = { value }
    },
    () => {
      r.ended = true
    },
  )
  return r
}

/** A slice view under its camera: the plane's point at its centre (u, v, um), um per device px. */
interface SliceZoom {
  centre: [number, number]
  umPerPixel: number
  /** The picture's point at the centre (src/slice/plane.ts `toPicture`), um. */
  picture: [number, number]
}

/** The bricks a frame wants, in the order they load (`VoxelEngine.#order`). */
interface Wants {
  /** As many as the atlas holds, their ids and their tables' keys. */
  fit: BrickKey[]
  fitIds: Set<string>
  tableKeys: string[]
  /** The ids of those past what the atlas holds. */
  cut: Set<string>
  /** The tables the panels draw now. */
  now: Set<string>
  /** Each panel's (by id) note of what of its flow and lines the atlas holds only in part. */
  overlayNotes: Map<number, string>
}

/** How playback loads (`VoxelEngine.playback`). */
export interface PlaybackPlan {
  /** The levels coarser than at rest the panels draw while playing. */
  coarser: number
  /** The output times loaded ahead of the one shown. */
  ahead: number
  /** The atlas has room for the next time at that level (else it is shown in part). */
  fits: boolean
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
  /**
   * The panels whose last frame drew the volume over its tubes resolved into the canvas, a ray a
   * pixel (a moving view's frame).
   */
  resolved: number
  /** The tubes' colours set ready made (worked out ahead for playback's times ahead, or kept). */
  coloursReady: number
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
  /**
   * The 3D picks (`pick`): those run, the most in flight at once (one: they run in turn), those
   * which failed and why the last one did.
   */
  picks: { run: number; most: number; failed: number; lastFailure: string }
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
  /** Something of this panel alone changed (its vessels): it draws again. */
  stale: boolean
  /** The vessel pieces the last frame drew (as lines or tubes), and the tubes. */
  drawn: { pieces: number; tubes: number; resolved: boolean }
  last: string
  /** The view the panel last drew at rest (its JSON), '' where it drew it moving. */
  shown: string
  /** The finest level the panel draws now (its note). */
  level: number
  /** The camera of the last frame: a change starts a move. */
  cameraKey: string
  /** When the panel drew last (`performance.now`), ms, and whether it showed a brick then. */
  drawnAt: number
  drewBricks: boolean
  /** A refinement held (`REFINE_MS`): the panel draws it once due, the others are not dirty. */
  refine: boolean
  /** The scale the panel last drew in (log or linear); undefined before it drew. */
  drawnLog?: boolean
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
  /** Why the panel's view draws nothing of its store (`flatNote`), or ''. */
  flatNote: string
  /** What of the flow and the lines the atlas holds only in part (`#order`), or ''. */
  overlayNote: string
  /**
   * The bricks of the panel's own image the atlas left out (`#order`'s cut, not on the GPU) when
   * it last drew at rest: coarser levels stand in for them.
   */
  restCut: number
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

/**
 * The tubes' colours kept (a panel's vessels at a time): those of playback's times ahead, a second
 * of them at 10/s and a little (2.3 MB each for the 576 000 pieces of set 10 000).
 */
const TUBE_COLOURS_KEPT = 12
/** The frames a page table not wanted is kept (about 2 s at 60 frames a second). */
const TABLE_FRAMES_KEPT = 120

/** How long after the camera's last change it counts as moving, ms. */
const MOVING_MS = 250
/** The views' wanted bricks kept (`VoxelEngine.#wanted`): the views of a frame and of its times ahead. */
const WANTED_KEPT = 256

/** The frames after the first drawn by which the tubes are drawn, whatever arrived (1 s at 60 Hz). */
const TUBES_AFTER_FRAMES = 60

/** The tubes' pipelines the voxel viewer draws with: opaque tubes only (no caps, picks, layer). */
const TUBE_PIPELINES = ['opaque'] as const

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

/**
 * Why panel view `v` draws nothing of the store of `meta`, one voxel thick along an axis
 * (`flatAxis`, a 2D lobule's z), which only the slice across that axis shows: a volume,
 * iso-surfaces, or a slice across another axis (one line of voxels, not drawn); '' where it
 * draws.
 */
export function flatNote(v: Pick<PanelView, 'view' | 'axis'>, meta: VoxelMeta | undefined): string {
  const axis = meta ? flatAxis(meta.grid) : undefined
  if (axis === undefined || (v.view === 'slice' && v.axis === axis)) return ''
  const along = 'xyz'[axis] ?? ''
  if (v.view === 'slice') {
    return `this store is one voxel thick along ${along}: the slice across ${along} shows it, not one across ${'xyz'[v.axis] ?? ''}`
  }
  const what = v.view === 'iso' ? 'iso-surfaces need' : 'the volume view needs'
  return `${what} more than one layer, and this store is one voxel thick along ${along}: the slice view shows it`
}

/** The images panel view `v` draws over its own: the flow's velocity, the lines' image. */
function overlaysOf(v: PanelView): string[] {
  const names: string[] = []
  if (v.flow && (v.flow.lines || v.flow.arrows)) names.push(...VELOCITY_IMAGES)
  if (v.lines) names.push(v.lines.image)
  return names
}

export class VoxelEngine {
  readonly device: GPUDevice
  readonly atlas: Atlas
  readonly stores: VoxelStore[] = []
  readonly #pool: DecodePool
  readonly #scheduler: BrickScheduler
  readonly #tables = new Map<string, PageTable>()
  /** The frame each table was last wanted in: a table not wanted for a while is dropped. */
  readonly #tableFrame = new Map<string, number>()
  readonly #arrived: { k: BrickKey; data: Float32Array | 'absent' }[] = []
  /** The ids of the bricks arrived but not yet uploaded: not requested again meanwhile. */
  readonly #arrivedIds = new Set<string>()
  readonly #panels = new Map<number, PanelGpu>()
  readonly #vessels = new Map<number, Read<Vessels | undefined>>()
  /** The lumen values of the vessels per store, field and time: the last few, as promises. */
  readonly #vesselValues = new Kept<Read<Float32Array | undefined>>(VESSEL_VALUES_KEPT)
  /**
   * The tubes' colours of the pieces per panel's vessels key (`#vesselsKey`), in the tubes' bands'
   * order: those of the times ahead worked out when the page is idle, so that a step only writes
   * them (576 000 pieces of set 10 000 took 6 to 12 ms of the step's frame, more on a loaded CPU).
   */
  readonly #tubeColours = new Kept<Uint32Array>(TUBE_COLOURS_KEPT)
  /** The vessels keys whose colours are being worked out ahead. */
  readonly #colouring = new Set<string>()
  #coloursReady = 0
  readonly #format: GPUTextureFormat
  #frames = 0
  /**
   * The frames that drew whose work the GPU has not done yet: counted up at each frame's submit,
   * down when its `onSubmittedWorkDone` settles, resolved or rejected (on a lost device it
   * resolves). A volume's refinement waits while it is above 0 (`planPanel`'s `busy`): were a
   * frame's promise never to settle, every refinement at rest would wait for good.
   */
  #inFlight = 0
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
  /**
   * The bricks each view wants, by the view and its canvas's size (`#wanted`: a view's do not
   * change while it does), the last few; and the order of the last frame's (`#order`), by its
   * views'.
   */
  readonly #wantedOf = new Map<string, { keys: BrickKey[]; finest: number; key: string }>()
  #wants: (Wants & { key: string }) | undefined
  /** The requests the scheduler runs at once. */
  readonly #maxInFlight: number
  /** The bricks the last frame wanted but left out, past what the atlas holds. */
  #cutIds = new Set<string>()
  /**
   * The tubes may be drawn: once the first picture is drawn without them (their runs are worked
   * out on the CPU after it), or no picture of bricks comes, or a while after the first frame.
   */
  #tubesOpen = false
  /** The frame that drew first. */
  #firstDrawn: number | undefined

  #openTubes(): void {
    if (this.#tubesOpen) return
    this.#tubesOpen = true
    this.#dirty = true
  }

  /** The pipelines of the tubes and of the volume over them are made (`#warm`). */
  #tubesWarm = false
  #flow: { level: number; ms: number; key: string; vertices: number } | undefined
  /** The 3D picks' pass, made at the first; those run, in flight, the most at once, the failed. */
  #pickPass: PickPass | undefined
  readonly #picks = { run: 0, inFlight: 0, most: 0, failed: 0, lastFailure: '' }
  /** The last pick asked: the next runs once it has ended (the pick pass reads one at a time). */
  #lastPick: Promise<unknown> = Promise.resolve()
  /** Destroyed: no pick runs, and one in flight picks nothing. */
  #destroyed = false

  private constructor(device: GPUDevice, atlas: Atlas) {
    this.device = device
    this.atlas = atlas
    void device.lost.then((info) => {
      this.#deviceLost = info.message || info.reason
    })
    this.#format = navigator.gpu.getPreferredCanvasFormat()
    this.#pool = new DecodePool()
    this.#maxInFlight = 2 * this.#pool.size + 2
    this.#scheduler = new BrickScheduler({
      load: (k, signal) => {
        const start = performance.now()
        return this.#pool.load(k, signal).then((data) => {
          this.#brickMs.push(performance.now() - start)
          if (this.#brickMs.length > 400) this.#brickMs.shift()
          return data
        })
      },
      maxInFlight: this.#maxInFlight,
      resident: (id, k) => this.#resident(id, k),
      onBrick: (k, data) => {
        // drawn once uploaded, where a panel shows it
        this.#arrived.push({ k, data })
        this.#arrivedIds.add(brickId(k))
      },
      onFailed: (_k, error) => {
        this.#failed++
        this.#lastFailure = error.message
      },
      release: (data) => {
        this.#pool.recycle(data)
      },
    })
  }

  static async create(budgetBytes: number): Promise<VoxelEngine> {
    const device = await shareDevice()
    const engine = new VoxelEngine(device, await Atlas.create(device, budgetBytes))
    engine.budgetNote = atlasBudget(budgetBytes, device.limits).note
    engine.#warm()
    return engine
  }

  /** What the atlas's budget says where the GPU holds less than `?budget=` (`atlasBudget`). */
  budgetNote = ''

  /**
   * Called with each brick of an image's coarsest level as it arrives, its values before they go
   * to the GPU (absent: none): the samples of the images' values (VoxelApp), from the first
   * picture's own bricks, no read of their own.
   */
  onCoarseBrick: ((k: BrickKey, data: Float32Array | 'absent') => void) | undefined

  /**
   * Compiles the pipelines of the tubes and of the volume over them ahead, while the stores open:
   * off the first picture's path. The panels draw without tubes until they are made.
   */
  #warm(): void {
    Promise.all([
      warmTubes(this.device, this.#format, TUBE_PIPELINES),
      VolumePass.warm(this.device, this.#format),
    ]).then(
      () => {
        this.#tubesWarm = true
        this.#dirty = true
      },
      (error: unknown) => {
        this.#lastFailure = `the tubes' pipelines: ${String(error)}`
      },
    )
  }

  /**
   * Adds `store`, opened from `location` (a source's: the engine reads its bricks through the
   * decoding workers, which open the same location with the store's metadata); its index.
   */
  addStore(store: VoxelStore, location: StoreLocation): number {
    // a URL as the store resolved it: a relative one would resolve against the workers' module
    const at = typeof location === 'string' ? store.meta.href : location
    if (typeof at !== 'string' && !isFolder(at)) {
      throw new Error(
        `the store at ${store.meta.href} is held in the page: ` +
          'the engine reads its bricks from a URL or a folder',
      )
    }
    const index = this.stores.length
    this.stores.push(store)
    this.#pool.register(index, at, store.meta)
    this.#dirty = true
    return index
  }

  stats(): EngineStats {
    let vessels = 0
    let tubes = 0
    let resolved = 0
    for (const p of this.#panels.values()) {
      vessels = Math.max(vessels, p.drawn.pieces)
      tubes = Math.max(tubes, p.drawn.tubes)
      if (p.drawn.resolved) resolved++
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
      resolved,
      coloursReady: this.#coloursReady,
      failed: this.#failed,
      lastFailure: this.#lastFailure,
      tables: this.#tables.size,
      deviceLost: this.#deviceLost,
      iso: this.#iso,
      flow: this.#flow,
      panelBytes: this.#panelBytes(),
      picks: {
        run: this.#picks.run,
        most: this.#picks.most,
        failed: this.#picks.failed,
        lastFailure: this.#picks.lastFailure,
      },
    }
  }

  /** The bricks of image `image` of store `store` at `time` on the GPU (resident). */
  residentAt(store: number, image: string, time: number, most = Infinity): number {
    const s = this.stores[store]
    const t = s && imageOf(s.meta, image)?.kind === 'property' ? 0 : time
    const table = this.#tables.get(this.#tableKey(store, image, t))
    if (!table) return 0
    let n = 0
    // the coarsest level first: where `most` is few (whether any is there), its few bricks answer
    // without a look at each of the finest level's thousands (every frame of every panel asks)
    for (let level = table.levels.length - 1; level >= 0; level--) {
      const l = table.levels[level]
      if (!l) continue
      for (let z = 0; z < l.bricks[2]; z++)
        for (let y = 0; y < l.bricks[1]; y++)
          for (let x = 0; x < l.bricks[0]; x++) {
            if (this.atlas.has(table, level, [x, y, z])) n++
            if (n >= most) return n
          }
    }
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
      stale: false,
      drawnAt: 0,
      drewBricks: false,
      refine: false,
      linesWithin: 0,
      drawn: { pieces: 0, tubes: 0, resolved: false },
      last: '',
      shown: '',
      level: 0,
      cameraKey: '',
      movingUntil: 0,
      isoKey: '',
      isoShown: false,
      isoNote: '',
      flatNote: '',
      overlayNote: '',
      restCut: 0,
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

  #resident(id: string, k: BrickKey): boolean {
    if (this.#arrivedIds.has(id)) return true
    const table = this.#tables.get(this.#tableKey(k.store, k.image, k.time))
    return table !== undefined && this.atlas.has(table, k.level, [k.x, k.y, k.z])
  }

  /** The bricks panel `view` wants (`width` x `height` px), and the level it draws. */
  #wanted(
    view: PanelView,
    width: number,
    height: number,
  ): { keys: BrickKey[]; finest: number; key: string } {
    const key = JSON.stringify([view, width, height])
    let found = this.#wantedOf.get(key)
    if (!found) {
      found = { ...this.#wantedNow(view, width, height), key }
      // a store not open yet wants nothing yet
      if (this.stores[view.store]) this.#wantedOf.set(key, found)
      if (this.#wantedOf.size > WANTED_KEPT) {
        const oldest = this.#wantedOf.keys().next().value
        if (oldest !== undefined) this.#wantedOf.delete(oldest)
      }
    }
    return found
  }

  /** `#wanted`, made. */
  #wantedNow(view: PanelView, width: number, height: number): { keys: BrickKey[]; finest: number } {
    const store = this.stores[view.store]
    if (!store) return { keys: [], finest: 0 }
    const meta = store.meta
    // a volume or iso-surfaces of a flat store draw nothing (`flatNote`): no brick to wait for
    if (flatNote(view, meta) !== '') return { keys: [], finest: 0 }
    const img = imageOf(meta, view.image)
    const time = img?.kind === 'property' ? 0 : view.time
    let keys: BrickKey[]
    let finest: number
    // the bricks of other images the view draws (its lines'), after its own
    const extra: BrickKey[] = []
    if (view.view === 'slice') {
      const zoom = this.sliceZoom(meta, view.axis, view.camera, width, height)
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
    // a view whose image's sample is still to come (`sample`): the image's coarsest level whole
    // at the sample's time, first, a few bricks (where written at that time), its sample
    // (`onCoarseBrick`) with the first picture, whatever level and time the view draws
    const coarsest = img && img.levels.length - 1
    const at = img?.kind === 'property' ? 0 : view.sample
    if (
      at !== undefined &&
      img &&
      coarsest !== undefined &&
      coarsest >= 0 &&
      heldAt(img, coarsest, at)
    ) {
      const level = img.levels[coarsest]
      const [bx, by, bz] = level ? levelBricks(level) : [0, 0, 0]
      const whole: BrickKey[] = []
      for (let z = 0; z < bz; z++)
        for (let y = 0; y < by; y++)
          for (let x = 0; x < bx; x++)
            whole.push({ store: view.store, image: view.image, level: coarsest, time: at, x, y, z })
      const ids = new Set(keys.map(brickId))
      keys = [...whole.filter((k) => !ids.has(brickId(k))), ...keys]
    }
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
      const zoom = this.sliceZoom(meta, view.axis, view.camera, p.canvas.width, p.canvas.height)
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

  /**
   * The slice view of the plane normal to `axis` under `camera` (none: fitted) on a canvas of
   * `width` x `height` device px, placed as the FEM viewer's `View` places it (the same fit, its
   * margin, centre and scale): the plane's and the picture's point at the centre, um per device px.
   */
  sliceZoom(
    meta: VoxelMeta,
    axis: 0 | 1 | 2,
    camera: Camera | undefined,
    width: number,
    height: number,
  ): SliceZoom {
    const dpr = globalThis.devicePixelRatio || 1
    const view = new View()
    view.setBounds(planeBounds(gridBox(meta), axis))
    view.setSize({ width: width / dpr, height: height / dpr, dpr })
    if (camera) view.setCamera(camera)
    const picture = view.getCentre()
    return { centre: fromPicture(picture, axis), umPerPixel: 1 / (view.scale * dpr), picture }
  }

  viewProj(view: PanelView, width: number, height: number): Float32Array | undefined {
    const store = this.stores[view.store]
    if (!store) return undefined
    if (view.view === 'slice') {
      const zoom = this.sliceZoom(store.meta, view.axis, view.camera, width, height)
      return orthoForCamera(view.axis, zoom.picture, 1 / zoom.umPerPixel, width, height)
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
   * What panel `id`'s 3D view `view` shows first at (`x`, `y`), CSS px of its canvas from its top
   * left (pick-pass.ts): an iso-surface or a vessel's tube as its last frame drew them, else, in a
   * volume view, where the ray enters the box the view keeps of the grid; none in a slice view,
   * where the pixel shows nothing to pick, or before the panel is attached, or on a lost GPU. One
   * pass of a single texel outside the frames, read back: no frame waits for it. The picks of all
   * panels run in turn, one at a time; one which fails is counted (`stats().picks`) and throws.
   */
  pick(id: number, view: PanelView, x: number, y: number): Promise<VoxelPick | undefined> {
    if (view.view === 'slice' || this.#gone()) return Promise.resolve(undefined)
    const turn = this.#lastPick.then(() => this.#pickNow(id, view, x, y))
    this.#lastPick = turn.catch(() => undefined)
    return turn
  }

  async #pickNow(
    id: number,
    view: PanelView,
    x: number,
    y: number,
  ): Promise<VoxelPick | undefined> {
    if (this.#gone()) return undefined
    const picks = (this.#pickPass ??= new PickPass(this.device))
    const counts = this.#picks
    counts.run++
    counts.most = Math.max(counts.most, ++counts.inFlight)
    try {
      await picks.ready()
      // the panel and what it draws as of now, after the wait
      const panel = this.#panels.get(id)
      const store = this.stores[view.store]
      if (!panel || !store) return undefined
      const { width, height, clientWidth, clientHeight } = panel.canvas
      const viewProj = this.viewProj(view, width, height)
      if (!viewProj || !(clientWidth > 0 && clientHeight > 0)) return undefined
      const orbit = this.#orbitOf(store.meta, view, width, height)
      const t = imageOf(store.meta, view.image)?.kind === 'property' ? 0 : view.time
      const iso =
        view.view === 'iso' &&
        panel.isoShown &&
        panel.isoTable === this.#tableKey(view.store, view.image, t)
          ? panel.iso
          : undefined
      const tubes =
        view.vessels?.style === 'tubes' && panel.drawn.tubes > 0
          ? this.#prepareTubes(panel, view, viewProj)
          : undefined
      return await pickAt(
        picks,
        {
          orbit,
          grid: gridBox(store.meta),
          size: [width, height],
          cssHeight: clientHeight,
          viewProj,
          ...(iso ? { iso: { pass: iso, clip: view.clip } } : {}),
          ...(tubes ? { tubes } : {}),
          kept: this.#keptBox(view),
          entry: view.view === 'volume',
        },
        [(x * width) / clientWidth, (y * height) / clientHeight],
      )
    } catch (error) {
      // the engine gone, or the GPU lost, while it ran: nothing to pick, no failure
      if (this.#gone()) return undefined
      counts.failed++
      counts.lastFailure = error instanceof Error ? error.message : String(error)
      throw error
    } finally {
      counts.inFlight--
    }
  }

  /** The engine destroyed, or its GPU lost: nothing to pick. */
  #gone(): boolean {
    return this.#destroyed || this.#deviceLost !== undefined
  }

  /**
   * What a pick of panel `id` sees as its last frame drew it, in a word: its iso-surfaces (what they
   * were built of: the time, the level, the values) and whether its tubes. Where it changes, what
   * lies under a resting pointer may have.
   */
  pickable(id: number): string {
    const p = this.#panels.get(id)
    if (!p) return ''
    return `${p.isoShown ? p.isoKey : ''}|${String(p.drawn.tubes > 0)}`
  }

  /**
   * Whether every brick panels `views` (by id) want has arrived on the GPU (or is absent from the
   * store, or failed, or was left out of the last frame's wants as more than the atlas holds:
   * nothing to wait for), and the vessels' lumen values they are coloured by: a time playback can
   * step to. A panel not attached yet has nothing drawn: not ready.
   */
  ready(views: Map<number, PanelView>): boolean {
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) return false
      for (const k of this.#wanted(view, p.canvas.width, p.canvas.height).keys) {
        const brick = brickId(k)
        if (this.#awaited(k, brick) === 'missing') return false
      }
      const meta = this.stores[view.store]?.meta
      // a flat store's volume or iso-surfaces: nothing drawn, its note shown (`flatNote`)
      if (flatNote(view, meta) !== '') continue
      const lumen = view.vessels?.colour === 'lumen' && view.view !== 'slice'
      const field = meta !== undefined && imageOf(meta, view.image)?.kind === 'field'
      if (
        lumen &&
        field &&
        !(this.#vesselValues.get(this.#lumenKey(view), this.#frames)?.ended ?? false)
      ) {
        return false
      }
    }
    return true
  }

  /** The bricks panels `views` (by id) want that the last frame left out (the atlas is full). */
  cut(views: Map<number, PanelView>): number {
    let n = 0
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      for (const k of this.#wanted(view, p.canvas.width, p.canvas.height).keys) {
        if (this.#awaited(k, brickId(k)) === 'cut') n++
      }
    }
    return n
  }

  /** The bricks of `view`'s own image (not its lines' or flow's) the atlas left out of panel `p`. */
  #ownCut(p: PanelGpu, view: PanelView): number {
    let n = 0
    for (const k of this.#wanted(view, p.canvas.width, p.canvas.height).keys) {
      if (k.image === view.image && this.#awaited(k, brickId(k)) === 'cut') n++
    }
    return n
  }

  /** Brick `k` (`id`): on the GPU, nothing to wait for, left out by the last frame, or missing. */
  #awaited(k: BrickKey, id: string): 'there' | 'cut' | 'missing' {
    if (this.#scheduler.absent.has(id) || this.#scheduler.failed.has(id)) return 'there'
    const table = this.#tables.get(this.#tableKey(k.store, k.image, k.time))
    if (table && this.atlas.has(table, k.level, [k.x, k.y, k.z])) return 'there'
    return this.#cutIds.has(id) ? 'cut' : 'missing'
  }

  /**
   * How playing the panels at `speed` output times a second loads, `shown` their views of the time
   * shown (as drawn) and `times` their views at rest of the next times, nearest first:
   *
   * - the levels coarser than at rest the next times are loaded at: the least of 0 to
   *   `MOVING_LEVELS` at which the measured rate delivers the bricks of the costliest of those
   *   times (of the images over time: a property's are read once) within a step, by a margin
   *   (finer than `current`, the level playing, only by a stricter one); before the rate is
   *   measured, 0 where a time's bricks are fewer than the requests run at once, else
   *   `MOVING_LEVELS`;
   * - coarser still where the atlas, after what it holds before the next time (the time shown, the
   *   panels' properties, the flow's and the lines'), has no room for one time of them (`fits`:
   *   not even at the coarsest);
   * - the times loaded ahead, `ahead` as far as that room holds them.
   */
  playback(
    shown: Map<number, PanelView>,
    times: Map<number, PanelView>[],
    speed: number,
    current: number,
    ahead: number,
  ): PlaybackPlan {
    /** Every brick ranked before the next time's: the time shown's, and every property's. */
    const before = new Set<string>()
    for (const [id, view] of shown) {
      const p = this.#panels.get(id)
      if (!p) continue
      for (const k of this.#wanted(view, p.canvas.width, p.canvas.height).keys)
        before.add(brickId(k))
    }
    /** Per time, its panels' bricks of the images over time at rest and the level each draws. */
    const atRest = times.map((views) =>
      [...views].flatMap(([id, view]) => {
        const p = this.#panels.get(id)
        const meta = this.stores[view.store]?.meta
        if (!p || !meta) return []
        const { keys, finest } = this.#wanted(view, p.canvas.width, p.canvas.height)
        const fields: BrickKey[] = []
        for (const k of keys) {
          if (imageOf(meta, k.image)?.kind === 'field') fields.push(k)
          else before.add(brickId(k))
        }
        return [{ keys: fields, finest, image: view.image }]
      }),
    )
    const room = Math.floor(0.9 * this.atlas.slots) - before.size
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
    if (rate === undefined) {
      if (perTime(0) < this.#maxInFlight) coarser = 0
    } else {
      for (let d = 0; d < MOVING_LEVELS; d++) {
        const share = d < current ? PLAY_FINER_SHARE : PLAY_RATE_SHARE
        if (perTime(d) * speed <= share * rate) {
          coarser = d
          break
        }
      }
    }
    let n = perTime(coarser)
    while (n > room && coarser < MAX_LEVELS) {
      // a level past every image's coarsest holds no fewer
      const fewer = perTime(coarser + 1)
      if (fewer >= n) break
      coarser++
      n = fewer
    }
    return {
      coarser,
      ahead: Math.max(1, Math.min(ahead, Math.floor(room / Math.max(1, n)))),
      fits: n <= room,
    }
  }

  /**
   * The bricks panels `views` and the times `ahead` want, in the order they are loaded: those of
   * the times shown now first (a property's of a panel too: at time 0 whatever the time), then
   * the other properties' (the flow's: read once), then those of each time ahead in turn; within
   * each, every panel's coarsest bricks before any panel's finer ones (a stable sort keeps each
   * level's order: the panels in turn, nearest first). Never more than the atlas holds (with room
   * to turn over): the finest and the later times' bricks past it wait (`cut`), coarser levels
   * standing in for them.
   */
  #order(views: Map<number, PanelView>, ahead: Map<number, PanelView>[]): Wants {
    const wanted: BrickKey[] = []
    /** The tables the panels draw now: their own, their lines', the flow's. */
    const now = new Set<string>()
    /** Each panel's flow's and lines' bricks (by id), for what its note says of them. */
    const overlaid = new Map<number, { keys: BrickKey[]; view: PanelView }>()
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      // the panel's flow and lines first among its own bricks (not before another panel's image:
      // one panel's velocity does not make another panel's image coarser)
      const names = overlaysOf(view).filter((n) => n !== view.image)
      const keys = this.#wanted(view, p.canvas.width, p.canvas.height).keys
      const over = keys.filter((k) => names.includes(k.image))
      overlaid.set(id, { keys: over, view })
      for (const k of [...over, ...keys.filter((k) => !names.includes(k.image))]) {
        wanted.push(k)
        now.add(this.#tableKey(k.store, k.image, k.time))
      }
    }
    for (const vs of ahead) {
      for (const [id, view] of vs) {
        const p = this.#panels.get(id)
        if (p) wanted.push(...this.#wanted(view, p.canvas.width, p.canvas.height).keys)
      }
    }
    const shown = [...new Map(wanted.map((k) => [brickId(k), k])).values()]
    const order = new Map(shown.map((k, i) => [k, i]))
    const timeRanks = new Map<string, number>()
    const propertyTables = new Set<string>()
    // the flow's and the lines' tables of the panels drawn now: ranked as the images' own
    const overlays = new Set<string>()
    for (const v of views.values()) {
      const meta = this.stores[v.store]?.meta
      if (!meta) continue
      for (const name of overlaysOf(v)) {
        const img = imageOf(meta, name)
        if (img) overlays.add(this.#tableKey(v.store, name, img.kind === 'property' ? 0 : v.time))
      }
    }
    // the tables of the samples the views drawn now wait for (`PanelView.sample`): ranked as the
    // views' own, whatever time they are of (their coarsest level first, as every level is)
    const sampled = new Set<string>()
    const ranked = (vs: Map<number, PanelView>, rank: number) => {
      for (const v of vs.values()) {
        const at = `${String(v.store)}/${String(v.time)}`
        timeRanks.set(at, Math.min(timeRanks.get(at) ?? rank, rank))
        if (rank === 0 && v.sample !== undefined)
          sampled.add(this.#tableKey(v.store, v.image, v.sample))
        const meta = this.stores[v.store]?.meta
        if (meta && imageOf(meta, v.image)?.kind === 'property')
          propertyTables.add(this.#tableKey(v.store, v.image, 0))
      }
    }
    for (const key of overlays) propertyTables.add(key)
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
          : sampled.has(this.#tableKey(k.store, k.image, k.time))
            ? 0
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
    const fit = shown.slice(0, Math.max(1, Math.floor(0.9 * this.atlas.slots)))
    const cut = new Set(shown.slice(fit.length).map(brickId))
    // what of each panel's flow and lines the atlas leaves out: said, not silently missing (the
    // lines of the panel's own image are its image's bricks, not the lines')
    const overlayNotes = new Map<number, string>()
    for (const [id, { keys, view }] of overlaid) {
      const left = keys.filter((k) => cut.has(brickId(k)))
      const what = [
        ...(left.some((k) => VELOCITY_IMAGES.some((v) => v === k.image)) ? ['the flow'] : []),
        ...(left.some((k) => k.image === view.lines?.image) ? ['the lines'] : []),
      ]
      overlayNotes.set(
        id,
        what.length > 0
          ? `the GPU budget holds ${what.join(' and ')} only in part, drawn coarser: open with a larger ?budget= (MiB)`
          : '',
      )
    }
    return {
      fit,
      fitIds: new Set(fit.map(brickId)),
      tableKeys: fit.map((k) => this.#tableKey(k.store, k.image, k.time)),
      cut,
      now,
      overlayNotes,
    }
  }

  /**
   * One frame of the panels `views` (by id): wants, uploads, draws. `ahead`: the views of the
   * times to load next (by id, nearest first), wanted after everything shown now; `playing`: the
   * uploads take a moving camera's budget, so that the steps' frames stay smooth.
   */
  frame(
    views: Map<number, PanelView>,
    ahead: Map<number, PanelView>[] = [],
    { playing = false }: { playing?: boolean } = {},
  ): void {
    this.#frames++
    const frameStart = performance.now()
    // the tubes at the latest a while after the first frame drawn, whatever it showed
    if (this.#firstDrawn !== undefined && this.#frames - this.#firstDrawn >= TUBES_AFTER_FRAMES) {
      this.#openTubes()
    }
    let drew = false
    let anyMoving = false
    const levels = new Map<number, number>()
    const keyParts: string[] = [String(this.atlas.slots), String(ahead.length)]
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      const { finest, key } = this.#wanted(view, p.canvas.width, p.canvas.height)
      levels.set(id, finest)
      keyParts.push(key)
    }
    for (const next of ahead) {
      keyParts.push('|')
      for (const [id, view] of next) {
        const p = this.#panels.get(id)
        if (!p) continue
        keyParts.push(this.#wanted(view, p.canvas.width, p.canvas.height).key)
        // the vessels' lumen values of the times ahead too, read meanwhile, and their tubes'
        // colours worked out once the page is idle
        if (view.vessels?.colour === 'lumen' && view.view !== 'slice') {
          this.#lumenOf(view)
          this.#colourAhead(p, view)
        }
      }
    }
    // the bricks wanted and their order are made again only where a view changed (a step, the
    // camera, a panel), not every frame
    const key = keyParts.join('\n')
    if (this.#wants?.key !== key) {
      this.#wants = { key, ...this.#order(views, ahead) }
      this.#scheduler.want(this.#wants.fit)
      this.#cutIds = this.#wants.cut
      for (const [id, note] of this.#wants.overlayNotes) {
        const p = this.#panels.get(id)
        if (p) p.overlayNote = note
      }
    }
    const { fit, fitIds, tableKeys, now } = this.#wants
    // the bricks wanted now are drawn now: they keep their slots, also against this frame's
    // uploads; their tables are in use
    fit.forEach((k, i) => {
      const tableKey = tableKeys[i] ?? ''
      this.#tableFrame.set(tableKey, this.#frames)
      const table = this.#tables.get(tableKey)
      if (table) this.atlas.touch(table, k.level, [k.x, k.y, k.z], this.#frames)
    })
    // uploads within about 6 ms while a camera moves or playback plays (the frame stays smooth),
    // 14 ms at rest; an arrival no longer wanted is dropped; the buffer of one uploaded (the
    // queue copies it) or dropped goes back to the decoding workers
    const start = performance.now()
    const uploadMs = this.#moving || playing ? 6 : 14
    while (this.#arrived.length > 0 && performance.now() - start < uploadMs) {
      const next = this.#arrived.shift()
      if (!next) break
      this.#arrivedIds.delete(brickId(next.k))
      // an image's coarsest brick: a sample of its values (`onCoarseBrick`), read before its
      // buffer goes back
      const meta = this.stores[next.k.store]?.meta
      const levels = meta && imageOf(meta, next.k.image)?.levels.length
      if (this.onCoarseBrick && levels !== undefined && next.k.level === levels - 1)
        this.onCoarseBrick(next.k, next.data)
      const table = fitIds.has(brickId(next.k))
        ? this.table(next.k.store, next.k.image, next.k.time)
        : undefined
      if (!table) {
        if (next.data !== 'absent') this.#pool.recycle(next.data)
        continue
      }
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
      if (next.data !== 'absent') this.#pool.recycle(next.data)
      // the panels draw again for a brick of what they show, not for one of a time ahead
      if (now.has(table.key)) this.#dirty = true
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
    const arriving = this.#scheduler.loading > 0 || this.#arrived.length > 0
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      const finest = levels.get(id) ?? 0
      // an iso view draws the level its surfaces were built at
      p.level = view.view === 'iso' ? (p.isoLevel ?? finest) : finest
      const camera = JSON.stringify([view.orbit, view.camera, view.slicePos, view.axis, view.view])
      const now = performance.now()
      if (camera !== p.cameraKey) {
        if (p.cameraKey !== '') p.movingUntil = now + MOVING_MS
        p.cameraKey = camera
      }
      const moving = now < p.movingUntil
      if (moving) anyMoving = true
      const key = JSON.stringify([view, p.canvas.width, p.canvas.height, finest, moving, playing])
      if (view.held) continue
      const plan = planPanel(p, {
        unchanged: !p.stale && key === p.last,
        volume: view.view === 'volume',
        dirty: this.#dirty,
        arriving,
        now,
        busy: this.#inFlight > 0,
      })
      if (plan !== 'draw') continue
      p.stale = false
      p.last = key
      p.shown = moving ? '' : JSON.stringify(view)
      p.drawnLog = view.log
      p.drewBricks = this.residentAt(view.store, view.image, view.time, 1) > 0
      this.#draw(p, view, finest, moving, playing)
      if (!moving && !playing) p.restCut = this.#ownCut(p, view)
      drew = true
    }
    this.#dirty = anyMoving
    this.#moving = anyMoving
    if (drew) {
      const resident = this.atlas.used > 0
      this.#firstDrawn ??= this.#frames
      this.#inFlight++
      this.device.queue.onSubmittedWorkDone().then(
        () => {
          this.#inFlight--
          const now = performance.now()
          this.#frameMs.push(now - frameStart)
          if (this.#frameMs.length > 600) this.#frameMs.shift()
          if (resident && this.#firstPicture === undefined) {
            this.#firstPicture = now - this.#made
            // for the page's gate, which counts from the store's opening (and a trace)
            performance.mark('voxel:first-picture')
          }
          // the tubes, left out of the first picture; and where none comes (every brick of the
          // time shown absent, a store of vessels only) once nothing more is loading
          if (resident || (this.#scheduler.loading === 0 && this.#arrived.length === 0)) {
            this.#openTubes()
          }
        },
        (error: unknown) => {
          this.#inFlight--
          this.#lastFailure = `a frame: ${String(error)}`
        },
      )
    }
  }

  /**
   * Draws panel `p`'s `view` at `finest`; `moving` (its camera): two levels coarser and half the
   * samples; `playing`: half the samples (a frame a step stays within a frame's time).
   */
  #draw(p: PanelGpu, view: PanelView, finest: number, moving: boolean, playing: boolean): void {
    this.#release(p, view)
    p.drawn = { pieces: 0, tubes: 0, resolved: false }
    p.flatNote = flatNote(view, this.stores[view.store]?.meta)
    if (p.flatNote !== '') {
      // a volume or iso-surfaces of one layer would show a faint sheet: nothing (the panel says
      // why)
      this.#dropTargets(p)
      const encoder = this.device.createCommandEncoder({ label: 'voxel flat store' })
      encoder
        .beginRenderPass({
          colorAttachments: [
            {
              view: p.context.getCurrentTexture().createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: [0, 0, 0, 0],
            },
          ],
        })
        .end()
      this.device.queue.submit([encoder.finish()])
      return
    }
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
      extinction: view.extinction,
      mode: 'composite',
      moving: moving || playing,
      ...(view.clip ? { clip: view.clip } : {}),
    })
    // the volume's tubes first, multisampled; the volume over them in their target, each sample's
    // ray ending at what it shows of them; resolved into the canvas
    const tubes =
      view.view === 'volume' && table && viewProj ? this.#tubesFor(p, view, viewProj) : undefined
    // a slice, or a volume without tubes, draws nothing multisampled
    if (!tubes) this.#dropTargets(p)
    // moving, the tubes are resolved into the canvas and the volume drawn over them there, a ray a
    // pixel (as without tubes); at rest into their multisampled target, a ray over each sample
    const resolved = moving && tubes !== undefined
    if (tubes && table && viewProj) {
      const first = this.#beginMultisampled(encoder, p, resolved ? canvas : undefined, true)
      tubes.encode(first)
      first.end()
      p.drawn = { pieces: tubes.pieces, tubes: tubes.count, resolved }
      const targets = p.targets
      if (targets && !resolved) {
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
        } else if (resolved && p.targets) {
          p.volume.draw(pass, {
            ...volumeFrame(table, viewProj),
            depth: p.targets.depth,
            resolved: true,
          })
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

  /**
   * Whether panel `id`'s canvas shows `view` whole: its last frame drew that view at rest, nothing
   * of it held back, and every brick it wants has arrived (`ready`). What a panel reports once its
   * picture is on the screen (the shell's `drawn`).
   */
  shows(id: number, view: PanelView): boolean {
    const p = this.#panels.get(id)
    if (!p || view.held || p.refine || p.shown !== JSON.stringify(view)) return false
    return this.ready(new Map([[id, view]]))
  }

  /** The scale panel `id` last drew in: log, linear (false), or undefined before it drew. */
  drawnLog(id: number): boolean | undefined {
    return this.#panels.get(id)?.drawnLog
  }

  /** Whether panel `id`'s last frame drew iso-surfaces. */
  isoShown(id: number): boolean {
    return this.#panels.get(id)?.isoShown ?? false
  }

  /**
   * What panel `id`'s layers have to say: why it draws nothing of a flat store (`flatNote`), a cut
   * iso-surface, a flow or lines held in part.
   */
  notesOf(id: number): string[] {
    const p = this.#panels.get(id)
    return [p?.flatNote ?? '', p?.isoNote ?? '', p?.overlayNote ?? ''].filter((n) => n !== '')
  }

  /** `notesOf`, in one clause. */
  noteOf(id: number): string {
    return this.notesOf(id).join('; ')
  }

  /**
   * The bricks of panel `id`'s own image the atlas left out when the panel last drew at rest
   * (coarser levels drawn in their place): counted as it draws, not asked each frame.
   */
  restCut(id: number): number {
    return this.#panels.get(id)?.restCut ?? 0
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
        p.drawn = { pieces: tubes.pieces, tubes: tubes.count, resolved: false }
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
    // none until their pipelines are made (a frame never waits for a compile), nor made before
    // the first picture (the volume alone, at once; the tubes, their runs worked out on the CPU,
    // after it)
    if (!this.#tubesWarm || !this.#tubesOpen) return undefined
    this.#vesselsFor(p, view)
    if (!p.tubes || p.tubes.count === 0) return undefined
    return this.#prepareTubes(p, view, viewProj)
  }

  /** Panel `p`'s tubes, if any, prepared for its canvas's frame of `view` (`viewProj`). */
  #prepareTubes(p: PanelGpu, view: PanelView, viewProj: Float32Array): VesselTubes | undefined {
    const store = this.stores[view.store]
    const tubes = p.tubes
    if (!store || !tubes) return undefined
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
    const key = this.#vesselsKey(view)
    if (p.vesselsKey === key || p.vesselsPending === key) return
    let vessels = this.#vessels.get(view.store)
    if (!vessels) {
      vessels = read(store.vessels())
      this.#vessels.set(view.store, vessels)
    }
    const values = lumen ? this.#lumenOf(view) : read(Promise.resolve(undefined))
    const grid = gridBox(store.meta)
    const apply = (v: Vessels | undefined, lumenValues: Float32Array | undefined) => {
      p.vesselsPending = ''
      p.vesselsKey = key
      const colours = (order?: Uint32Array) =>
        v && pieceColours(v, lumenValues, view.range, view.log, view.colormap, order)
      if (drawn.style === 'tubes') {
        const tubes = (p.tubes ??= new VesselTubes(this.device, this.#format))
        // in the tubes' bands' order: no second pass over the pieces; worked out ahead where
        // playback's times ahead had them
        const coloured = (v: Vessels) => {
          const kept = this.#tubeColours.get(key, this.#frames)
          if (kept) {
            this.#coloursReady++
            return kept
          }
          const fresh = colours(tubes.order(v))
          if (fresh) this.#tubeColours.set(key, fresh, this.#frames)
          return fresh
        }
        tubes.set(v, grid, v && coloured(v))
      } else {
        p.vessels.set(v, colours())
        p.linesWithin = v ? piecesWithin(v, grid) : 0
      }
    }
    // read already (playback reads the values of the times ahead): set in the frame that draws
    // them, so a step is drawn once, its tubes in its colours
    if (vessels.data && values.data) {
      apply(vessels.data.value, values.data.value)
      return
    }
    p.vesselsPending = key
    const valuesKey = this.#lumenKey(view)
    Promise.all([vessels.promise, values.promise]).then(
      ([v, lumenValues]) => {
        if (p.vesselsPending !== key) return
        apply(v, lumenValues)
        // that panel only draws again
        p.stale = true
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

  /** What panel's vessels drawn with `view` are of: the store, the style, the colours' inputs. */
  #vesselsKey(view: PanelView): string {
    const drawn = view.vessels
    // the panel's own inputs joined, the vessels' choices by their JSON (a small object)
    const parts = [String(view.store), JSON.stringify(drawn ?? null)]
    if (drawn?.colour === 'lumen') {
      const [lo, hi] = view.range
      parts.push(view.image, String(view.time), `${String(lo)},${String(hi)}`, String(view.log))
      parts.push(view.colormap)
    }
    return parts.join('\n')
  }

  /**
   * The tubes' colours of panel `p`'s vessels drawn with `view` (a time ahead), worked out once
   * their vessels and lumen values have arrived and the page is idle (a frame keeps its time).
   */
  #colourAhead(p: PanelGpu, view: PanelView): void {
    const tubes = p.tubes
    // what needs no key first: it is asked of every time ahead every frame
    const vessels = this.#vessels.get(view.store)
    if (view.vessels?.style !== 'tubes' || !tubes || !vessels) return
    const key = this.#vesselsKey(view)
    if (this.#colouring.has(key) || this.#tubeColours.has(key)) return
    this.#colouring.add(key)
    const values = this.#lumenOf(view)
    const idle = (fn: () => void) => {
      if (typeof requestIdleCallback === 'function') requestIdleCallback(fn, { timeout: 250 })
      else setTimeout(fn, 0)
    }
    Promise.all([vessels.promise, values.promise]).then(
      ([v, lumenValues]) => {
        idle(() => {
          this.#colouring.delete(key)
          if (!v || this.#tubeColours.has(key)) return
          const colours = pieceColours(
            v,
            lumenValues,
            view.range,
            view.log,
            view.colormap,
            tubes.order(v),
          )
          this.#tubeColours.set(key, colours, this.#frames)
        })
      },
      () => this.#colouring.delete(key),
    )
  }

  #lumenKey(view: PanelView): string {
    return `${String(view.store)}/${view.image}/${String(view.time)}`
  }

  /**
   * The vessels' lumen values of `view`'s image at its time (none for a property: they are stored
   * per field over time): read once, the last few kept.
   */
  #lumenOf(view: PanelView): Read<Float32Array | undefined> {
    const key = this.#lumenKey(view)
    const kept = this.#vesselValues.get(key, this.#frames)
    if (kept) return kept
    const store = this.stores[view.store]
    const field = store && imageOf(store.meta, view.image)?.kind === 'field'
    const values = read(
      field ? store.vesselValues(view.image, view.time) : Promise.resolve(undefined),
    )
    this.#vesselValues.set(key, values, this.#frames)
    return values
  }

  destroy(): void {
    this.#destroyed = true
    this.#pickPass?.destroy()
    this.#pickPass = undefined
    this.#scheduler.cancelAll()
    this.#pool.destroy()
    for (const id of [...this.#panels.keys()]) this.detach(id)
    for (const t of this.#tables.values()) t.destroy()
    this.atlas.destroy()
    releaseDevice()
  }
}
