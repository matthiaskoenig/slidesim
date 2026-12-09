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
import { levelFor, wantedForSlice, wantedForVolume } from '../bricks/want'
import { Atlas, MAX_LEVELS, PageTable } from '../gpu/atlas'
import { multiply, orthoForView, planeAxes } from '../gpu/plane'
import { SlicePass } from '../gpu/slice-pass'
import { VesselPass } from '../gpu/vessel-pass'
import { VolumePass } from '../gpu/volume-pass'
import { imageOf, levelDims, type VoxelMeta } from '../store/meta'
import { openVoxelStore, type VoxelStore } from '../store/open'

export interface PanelView {
  store: number
  image: string
  time: number
  view: 'volume' | 'slice'
  axis: 0 | 1 | 2
  /** The slice's position along its normal, um. */
  slicePos: number
  orbit?: Orbit
  zoom?: { centre: [number, number]; umPerPixel: number }
  range: [number, number]
  log: boolean
  colormap: ColormapName
  opacity: number
}

export interface EngineStats {
  /** The durations of the last frames that drew, from their start to the GPU done, ms. */
  frameMs: number[]
  /** The times of the last bricks from their request to their arrival, ms. */
  brickMs: number[]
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
  /** Vessel pieces drawn in the last frame. */
  vessels: number
  failed: number
  /** Why the last brick failed. */
  lastFailure: string
  /** The page tables held (one per store, image and time recently shown). */
  tables: number
  /** Why the GPU device was lost, where it was. */
  deviceLost: string | undefined
}

interface PanelGpu {
  context: GPUCanvasContext
  canvas: HTMLCanvasElement
  slice: SlicePass
  volume: VolumePass
  vessels: VesselPass
  vesselsKey: string
  /** The vessels' colours being read (their key). */
  vesselsPending: string
  last: string
  /** The finest level the panel draws now (its note). */
  level: number
  /** The camera of the last frame: a change starts a move. */
  cameraKey: string
  /** While the camera moves (until this time, ms), the volume draws coarser and faster. */
  movingUntil: number
}

/** The lumen values of the vessels kept (store, field and time each). */
const VESSEL_VALUES_KEPT = 16
/** The frames a page table not wanted is kept (about 2 s at 60 frames a second). */
const TABLE_FRAMES_KEPT = 120

/** How long after the camera's last change it counts as moving, ms. */
const MOVING_MS = 250
/** The levels a moving volume draws coarser than at rest. */
const MOVING_LEVELS = 2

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
    for (const p of this.#panels.values()) vessels = Math.max(vessels, p.vessels.count)
    return {
      frameMs: [...this.#frameMs],
      brickMs: [...this.#brickMs],
      firstPicture: this.#firstPicture,
      atlasBytes: this.atlas.bytes,
      resident: this.atlas.used,
      loading: this.#scheduler.loading + this.#arrived.length,
      frames: this.#frames,
      vessels,
      failed: this.#failed,
      lastFailure: this.#lastFailure,
      tables: this.#tables.size,
      deviceLost: this.#deviceLost,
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
      last: '',
      level: 0,
      cameraKey: '',
      movingUntil: 0,
    })
    this.#dirty = true
  }

  detach(id: number): void {
    const p = this.#panels.get(id)
    if (!p) return
    p.slice.destroy()
    p.volume.destroy()
    p.vessels.destroy()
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
    return { keys: keys.map((k) => ({ ...k, store: view.store, time })), finest }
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
    const orbit = view.orbit ?? defaultOrbit(box, aspect)
    return multiply(projMatrix(orbit, aspect, box), viewMatrix(orbit))
  }

  /** One frame of the panels `views` (by id): wants, uploads, draws. */
  frame(views: Map<number, PanelView>, prefetch: Map<number, PanelView>): void {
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
    // the next time's coarse bricks after everything shown now
    for (const [id, view] of prefetch) {
      const p = this.#panels.get(id)
      if (!p) continue
      wanted.push(...this.#wanted(view, p.canvas.width, p.canvas.height).keys.slice(0, 64))
    }
    const unique = new Map(wanted.map((k) => [brickId(k), k]))
    // every panel's coarsest bricks before any panel's finer ones (a stable sort keeps each
    // level's order: the panels in turn, nearest first), then the next time's
    const shown = [...unique.values()]
    const order = new Map(shown.map((k, i) => [k, i]))
    // the bricks of the tables shown now (a property's at time 0 whatever the time) first
    const now = new Set<string>()
    for (const v of views.values()) {
      const meta = this.stores[v.store]?.meta
      const t = meta && imageOf(meta, v.image)?.kind === 'property' ? 0 : v.time
      now.add(this.#tableKey(v.store, v.image, t))
    }
    const rank = (k: BrickKey) => (now.has(this.#tableKey(k.store, k.image, k.time)) ? 0 : 1)
    shown.sort((a, b) => {
      const pa = rank(a)
      const pb = rank(b)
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
      p.level = finest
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
    const table = this.table(view.store, view.image, view.time)
    const viewProj = this.viewProj(view, p.canvas.width, p.canvas.height)
    const encoder = this.device.createCommandEncoder({ label: 'voxel frame' })
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: p.context.getCurrentTexture().createView(),
          loadOp: 'clear',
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
      } else {
        this.#vesselsFor(p, view)
        p.vessels.draw(pass, viewProj)
        p.volume.draw(pass, {
          table,
          viewProj,
          viewport: [p.canvas.width, p.canvas.height],
          // moving: coarser levels and a longer step; at rest the finest the view wants
          finest: moving ? Math.min(table.levels.length - 1, finest + MOVING_LEVELS) : finest,
          range: view.range,
          log: view.log,
          colormap: view.colormap,
          opacity: view.opacity,
          mode: 'composite',
          moving,
        })
      }
    }
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /**
   * The panel's vessels, read once per store, coloured by the field's lumen values at its time:
   * one read per store, field and time (the last few kept), started once whatever the frames
   * that ask meanwhile; a read that fails is reported and the vessels keep their tree colours.
   */
  #vesselsFor(p: PanelGpu, view: PanelView): void {
    const key = JSON.stringify([
      view.store,
      view.image,
      view.time,
      view.range,
      view.log,
      view.colormap,
    ])
    if (p.vesselsKey === key || p.vesselsPending === key) return
    const store = this.stores[view.store]
    if (!store) return
    p.vesselsPending = key
    let vessels = this.#vessels.get(view.store)
    if (!vessels) {
      vessels = store.vessels()
      this.#vessels.set(view.store, vessels)
    }
    const valuesKey = `${String(view.store)}/${view.image}/${String(view.time)}`
    let values = this.#vesselValues.get(valuesKey)
    if (!values) {
      // the lumen concentrations are stored per field over time, none for a property
      const field = imageOf(store.meta, view.image)?.kind === 'field'
      values = field ? store.vesselValues(view.image, view.time) : Promise.resolve(undefined)
      this.#vesselValues.set(valuesKey, values)
      while (this.#vesselValues.size > VESSEL_VALUES_KEPT) {
        const oldest = this.#vesselValues.keys().next().value
        if (oldest === undefined) break
        this.#vesselValues.delete(oldest)
      }
    }
    Promise.all([vessels, values]).then(
      ([v, lumen]) => {
        if (p.vesselsPending !== key) return
        p.vesselsPending = ''
        p.vesselsKey = key
        p.vessels.set(v, lumen, view.range, view.log, view.colormap)
        this.#dirty = true
      },
      (error: unknown) => {
        if (p.vesselsPending === key) p.vesselsPending = ''
        p.vesselsKey = key
        this.#vesselValues.delete(valuesKey)
        this.#lastFailure = `the vessels: ${String(error instanceof Error ? error.message : error)}`
      },
    )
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
