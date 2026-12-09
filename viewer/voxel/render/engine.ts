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
import { Atlas, PageTable } from '../gpu/atlas'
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
  /** Bricks on the GPU. */
  resident: number
  /** Bricks in flight. */
  loading: number
  /** Frames drawn. */
  frames: number
  /** Vessel pieces drawn in the last frame. */
  vessels: number
  failed: number
}

interface PanelGpu {
  context: GPUCanvasContext
  canvas: HTMLCanvasElement
  slice: SlicePass
  volume: VolumePass
  vessels: VesselPass
  vesselsKey: string
  last: string
  /** The finest level the panel draws now (its note). */
  level: number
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
  readonly #arrived: { k: BrickKey; data: Float32Array | 'absent' }[] = []
  /** The ids of the bricks arrived but not yet uploaded: not requested again meanwhile. */
  readonly #arrivedIds = new Set<string>()
  readonly #panels = new Map<number, PanelGpu>()
  readonly #vessels = new Map<number, Promise<Vessels | undefined>>()
  readonly #vesselValues = new Map<string, Float32Array | undefined>()
  readonly #format: GPUTextureFormat
  #frames = 0
  #dirty = true
  #failed = 0

  private constructor(device: GPUDevice, budgetBytes: number) {
    this.device = device
    this.atlas = new Atlas(device, budgetBytes)
    this.#format = navigator.gpu.getPreferredCanvasFormat()
    this.#pool = new DecodePool()
    this.#scheduler = new BrickScheduler({
      load: (k, signal) => this.#pool.load(k, signal),
      maxInFlight: 2 * this.#pool.size + 2,
      resident: (id) => this.#resident(id),
      onBrick: (k, data) => {
        this.#arrived.push({ k, data })
        this.#arrivedIds.add(brickId(k))
        this.#dirty = true
      },
      onFailed: () => {
        this.#failed++
      },
    })
  }

  static async create(budgetBytes: number): Promise<VoxelEngine> {
    const device = await shareDevice()
    return new VoxelEngine(device, budgetBytes)
  }

  async addStore(source: string | FileSystemDirectoryHandle): Promise<number> {
    const store = await openVoxelStore(source)
    const index = this.stores.length
    this.stores.push(store)
    this.#sources.push(source)
    this.#pool.register(index, source)
    this.#dirty = true
    return index
  }

  stats(): EngineStats {
    let vessels = 0
    for (const p of this.#panels.values()) vessels = Math.max(vessels, p.vessels.count)
    return {
      resident: this.atlas.used,
      loading: this.#scheduler.loading + this.#arrived.length,
      frames: this.#frames,
      vessels,
      failed: this.#failed,
    }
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
      last: '',
      level: 0,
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
    this.#scheduler.want([...unique.values()])
    // uploads within about 6 ms
    const start = performance.now()
    while (this.#arrived.length > 0 && performance.now() - start < 6) {
      const next = this.#arrived.shift()
      if (!next) break
      this.#arrivedIds.delete(brickId(next.k))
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
    // the bricks wanted now are drawn now: they keep their slots
    for (const k of unique.values()) {
      const table = this.#tables.get(this.#tableKey(k.store, k.image, k.time))
      if (table) this.atlas.touch(table, k.level, [k.x, k.y, k.z], this.#frames)
    }
    for (const [id, view] of views) {
      const p = this.#panels.get(id)
      if (!p) continue
      const finest = levels.get(id) ?? 0
      p.level = finest
      const key = JSON.stringify([view, p.canvas.width, p.canvas.height, finest])
      if (!this.#dirty && key === p.last) continue
      p.last = key
      this.#draw(p, view, finest)
    }
    this.#dirty = this.#arrived.length > 0 || this.#scheduler.loading > 0
  }

  #draw(p: PanelGpu, view: PanelView, finest: number): void {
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
          finest,
          range: view.range,
          log: view.log,
          colormap: view.colormap,
          opacity: view.opacity,
          mode: 'composite',
          moving: false,
        })
      }
    }
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /** The panel's vessels, loaded once per store, coloured by the field's lumen values at its time. */
  #vesselsFor(p: PanelGpu, view: PanelView): void {
    const key = JSON.stringify([
      view.store,
      view.image,
      view.time,
      view.range,
      view.log,
      view.colormap,
    ])
    if (p.vesselsKey === key) return
    const store = this.stores[view.store]
    if (!store) return
    let vessels = this.#vessels.get(view.store)
    if (!vessels) {
      vessels = store.vessels()
      this.#vessels.set(view.store, vessels)
    }
    const valuesKey = `${String(view.store)}/${view.image}/${String(view.time)}`
    void vessels.then(async (v) => {
      if (!this.#vesselValues.has(valuesKey)) {
        // the lumen concentrations are stored per field over time, none for a property
        const field = imageOf(store.meta, view.image)?.kind === 'field'
        this.#vesselValues.set(
          valuesKey,
          field ? await store.vesselValues(view.image, view.time) : undefined,
        )
      }
      if (p.vesselsKey === key) return
      p.vesselsKey = key
      p.vessels.set(v, this.#vesselValues.get(valuesKey), view.range, view.log, view.colormap)
      this.#dirty = true
    })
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
