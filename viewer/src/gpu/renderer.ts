// The renderer of a canvas: the slide under the mesh, the mesh coloured by nodal or cell values,
// its edges and the outlines of its tags, in that order, under the view's pan and zoom. It keeps
// what it draws on the CPU, so that a lost device (a driver reset, a background tab) is recreated
// and drawn again without the caller doing anything; the slide's tiles then load again. 4x
// multisampling smooths the mesh's border and the lines.
//
// The slide's tiles load as the view needs them: those of the level of the view which it shows,
// at most `MAX_TILE_LOADS` at a time, nearest the centre first; a load the view no longer needs is
// cancelled. Loaded tiles stay on the GPU within `SLIDE_CACHE_BYTES`, least recently used out.
import type { SlideSource } from '../source/slide'
import type { Mesh } from '../source/types'
import { colormaps, type ColormapName } from './colormap'
import { acquireDevice, canvasFormat, configure, watchSize, WebGPUUnavailableError } from './device'
import { bounds, normalise, outline, uniqueEdges } from './geometry'
import { LinePass, type LineLayer } from './line-pass'
import { MeshPass, source } from './mesh-pass'
import {
  DEFAULT_SLIDE_DISPLAY,
  planSlide,
  SlidePass,
  tileKey,
  type SlideDisplay,
  type TileRef,
} from './slide-pass'
import { EDGE_STYLE, tagStyles } from './style'
import { View } from './view'

export type ValueKind = 'nodal' | 'element'

export type RendererEvent = 'lost' | 'restored' | 'slide' | 'resize'

/** The loading of the slide's tiles. */
export interface SlideState {
  /** Tile loads in flight or waiting. */
  loading: number
  /** Why a tile did not load (the last such), if one did not. */
  error?: string
}

export type { SlideDisplay }

export interface Renderer {
  /** Pan and zoom; call `draw()` after changing it. */
  readonly view: View
  /** The mesh to draw; drops the values, keeps the colormap, edges and tags, fits the view. */
  setMesh(mesh: Mesh): void
  /**
   * The values to colour the mesh by: `nodal` one per vertex (P1, linear within triangles),
   * `element` one per fine triangle (flat; `geometry.ts` `perTriangle` maps cell values to
   * them). NaN or infinite values are not drawn: a triangle with one is left out.
   */
  setValues(kind: ValueKind, values: Float64Array): void
  /** The colormap, and the range of values its ends stand for (values outside are clamped). */
  setColormap(name: ColormapName, range: readonly [number, number]): void
  /** The opacity of the coloured mesh, 0 to 1 (the lines stay opaque). */
  setOpacity(opacity: number): void
  /**
   * The slide drawn under the mesh, in the um of the mesh (the slide frame), or none. Its tiles
   * stay cached while it is set again after `null`; another slide drops them.
   */
  setSlide(slide: SlideSource | null): void
  /** The slide's brightness, contrast and opacity. */
  setSlideDisplay(display: SlideDisplay): void
  /** The loading of the slide's tiles; `slide` events tell when it changed. */
  slideState(): SlideState
  /** Whether the mesh edges are drawn. */
  setEdges(on: boolean): void
  /** The tags whose outlines are drawn (names of `mesh.tags`), in `style.ts` `tagColour`. */
  setTags(names: readonly string[]): void
  /**
   * Draws on the next animation frame (calls coalesce); resolves once the GPU has done it. While
   * the device is lost it waits for the restore; when the device cannot be restored, it rejects
   * (and so do the draws after). After `destroy()` it resolves at once without drawing.
   */
  draw(): Promise<void>
  /**
   * `lost`: the device is gone and nothing is drawn; `restored`: it is back and drawn again;
   * `slide`: `slideState()` changed; `resize`: the canvas's size changed, and the view with it.
   */
  on(event: RendererEvent, fn: () => void): () => void
  /** Frees the device; the renderer draws no more. */
  destroy(): void
}

export { WebGPUUnavailableError }

/** The samples per pixel. */
const SAMPLES = 4
/** The bytes of the slide's tiles kept on the GPU (more while the view shows more). */
export const SLIDE_CACHE_BYTES = 256 * 2 ** 20
/** Tile loads at a time (each one request per chunk: three for the channels of bioformats2raw). */
export const MAX_TILE_LOADS = 6

/** A renderer of `canvas`; rejects with `WebGPUUnavailableError` without WebGPU. */
export async function createRenderer(canvas: HTMLCanvasElement): Promise<Renderer> {
  const device = await acquireDevice()
  const context = canvas.getContext('webgpu')
  if (!context) {
    device.destroy()
    throw new WebGPUUnavailableError('the canvas has no webgpu context')
  }
  const renderer = new WebGPURenderer(context)
  renderer.build(device)
  await renderer.watch(canvas)
  return renderer
}

/** What lives on the device: rebuilt from the renderer's state after a loss. */
interface Gpu {
  device: GPUDevice
  mesh: MeshPass
  lines: LinePass
  slide: SlidePass
  positions?: GPUBuffer | undefined
  triangles?: GPUBuffer | undefined
  edges?: LineLayer | undefined
  tags: Map<string, LineLayer>
  target?: GPUTexture | undefined
}

class WebGPURenderer implements Renderer {
  readonly view = new View()
  private gpu: Gpu | undefined
  private mesh: Mesh | undefined
  /** The vertices relative to the view's origin, f32. */
  private positions = new Float32Array()
  private edgePairs: Uint32Array | undefined
  private readonly outlines = new Map<string, Uint32Array>()
  private values: { kind: ValueKind; data: Float64Array } | undefined
  private colormap: ColormapName = 'viridis'
  private range: [number, number] = [0, 1]
  private opacity = 1
  private edges = false
  private tags: string[] = []
  private slide: SlideSource | undefined
  /** The slide whose tiles the cache holds. */
  private cached: SlideSource | undefined
  private slideDisplay: SlideDisplay = { ...DEFAULT_SLIDE_DISPLAY }
  /** Tile loads in flight, by key. */
  private readonly loads = new Map<string, AbortController>()
  /** Tiles waiting to load, nearest the view's centre first. */
  private queue: TileRef[] = []
  /** Tiles which did not load: not asked for again until another slide is set. */
  private readonly failedTiles = new Set<string>()
  private slideError: string | undefined
  /** The tiles the last frame showed, kept in the cache. */
  private shown = new Set<string>()
  private readonly listeners: Record<RendererEvent, Set<() => void>> = {
    lost: new Set(),
    restored: new Set(),
    slide: new Set(),
    resize: new Set(),
  }
  private waiting: { resolve: () => void; reject: (error: Error) => void }[] = []
  /** Set when a lost device could not be restored: draws reject with it. */
  private failed: Error | undefined
  private frame: number | undefined
  private unwatch: (() => void) | undefined
  private destroyed = false

  constructor(private readonly context: GPUCanvasContext) {}

  setMesh(mesh: Mesh): void {
    this.mesh = mesh
    const box = bounds(mesh.vertices)
    this.view.setBounds(box)
    this.positions = this.relative(mesh)
    this.edgePairs = undefined
    this.outlines.clear()
    this.values = undefined
    this.tags = this.tags.filter((name) => name in mesh.tags)
    if (this.gpu) this.uploadMesh(this.gpu)
  }

  setValues(kind: ValueKind, values: Float64Array): void {
    const mesh = this.requireMesh()
    const expected = kind === 'nodal' ? mesh.vertices.length / 2 : mesh.triangles.length / 3
    if (values.length !== expected) {
      throw new Error(
        `${kind} values are one per ${kind === 'nodal' ? 'vertex' : 'triangle'}: ` +
          `${String(expected)}, not ${String(values.length)}`,
      )
    }
    this.values = { kind, data: values.slice() }
    if (this.gpu) this.uploadValues(this.gpu)
  }

  setColormap(name: ColormapName, range: readonly [number, number]): void {
    if (!Number.isFinite(range[0]) || !Number.isFinite(range[1])) {
      throw new Error(`a colormap range is two finite numbers, not ${String(range)}`)
    }
    const newMap = name !== this.colormap
    const newRange = range[0] !== this.range[0] || range[1] !== this.range[1]
    this.colormap = name
    this.range = [range[0], range[1]]
    if (!this.gpu) return
    if (newMap) this.gpu.mesh.setColormap(colormaps[name])
    if (newRange) this.uploadValues(this.gpu)
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  setSlide(slide: SlideSource | null): void {
    if (slide === (this.slide ?? null)) return
    this.slide = slide ?? undefined
    for (const controller of this.loads.values()) controller.abort()
    this.loads.clear()
    this.queue = []
    if (slide && slide !== this.cached) {
      this.gpu?.slide.cache.clear()
      this.cached = slide
      this.failedTiles.clear()
    }
    this.slideError = undefined
    this.shown.clear()
    this.emit('slide')
  }

  setSlideDisplay(display: SlideDisplay): void {
    const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)
    this.slideDisplay = {
      brightness: clamp(display.brightness, -1, 1),
      contrast: Math.max(display.contrast, 0),
      opacity: clamp(display.opacity, 0, 1),
    }
  }

  slideState(): SlideState {
    const state: SlideState = { loading: this.loads.size + this.queue.length }
    if (this.slideError !== undefined) state.error = this.slideError
    return state
  }

  setEdges(on: boolean): void {
    this.edges = on
    if (this.gpu) this.uploadLines(this.gpu)
  }

  setTags(names: readonly string[]): void {
    const mesh = this.requireMesh()
    for (const name of names) {
      if (!(name in mesh.tags)) throw new Error(`the mesh has no tag ${name}`)
    }
    this.tags = [...new Set(names)]
    if (this.gpu) this.uploadLines(this.gpu)
  }

  draw(): Promise<void> {
    if (this.destroyed) return Promise.resolve()
    if (this.failed) return Promise.reject(this.failed)
    const done = new Promise<void>((resolve, reject) => this.waiting.push({ resolve, reject }))
    this.frame ??= requestAnimationFrame(() => {
      this.frame = undefined
      this.render()
    })
    return done
  }

  on(event: RendererEvent, fn: () => void): () => void {
    this.listeners[event].add(fn)
    return () => this.listeners[event].delete(fn)
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    if (this.frame !== undefined) cancelAnimationFrame(this.frame)
    this.unwatch?.()
    for (const controller of this.loads.values()) controller.abort()
    this.loads.clear()
    this.queue = []
    for (const { resolve } of this.waiting.splice(0)) resolve()
    const gpu = this.gpu
    this.gpu = undefined
    this.context.unconfigure()
    gpu?.slide.destroy()
    gpu?.device.destroy()
  }

  /** Builds what lives on `device` from the state, and watches for its loss. */
  build(device: GPUDevice): void {
    configure(this.context, device)
    const format = canvasFormat()
    const gpu: Gpu = {
      device,
      mesh: new MeshPass(device, format, SAMPLES),
      lines: new LinePass(device, format, SAMPLES),
      slide: new SlidePass(device, format, SAMPLES, SLIDE_CACHE_BYTES),
      tags: new Map(),
    }
    // the tiles of the lost device load again
    this.cached = this.slide
    this.shown.clear()
    gpu.mesh.setColormap(colormaps[this.colormap])
    this.gpu = gpu
    this.uploadMesh(gpu)
    void device.lost.then((info) => {
      this.lost(device, info)
    })
  }

  /** Follows the canvas size: the backing store in device px, the view in CSS px. */
  async watch(canvas: HTMLCanvasElement): Promise<void> {
    this.unwatch = await watchSize(canvas, ({ width, height, deviceWidth }) => {
      // the device px per CSS px of the backing store as it is, from the width (the height has
      // the same ratio but for the rounding of the device px)
      const dpr = width > 0 ? deviceWidth / width : devicePixelRatio
      this.view.setSize({ width, height, dpr })
      this.emit('resize')
      void this.draw()
    })
  }

  /** The vertices of `mesh` relative to the view's origin, f32. */
  private relative(mesh: Mesh): Float32Array<ArrayBuffer> {
    const [ox, oy] = this.view.origin
    const out = new Float32Array(mesh.vertices.length)
    for (let k = 0; k + 1 < mesh.vertices.length; k += 2) {
      out[k] = (mesh.vertices[k] ?? 0) - ox
      out[k + 1] = (mesh.vertices[k + 1] ?? 0) - oy
    }
    return out
  }

  /**
   * The tiles of the slide this frame draws, its loads started for those missing (and those it
   * no longer needs cancelled); the quads to draw.
   */
  private planSlide(gpu: Gpu): ReturnType<typeof planSlide> | undefined {
    const slide = this.slide
    if (!slide) return undefined
    const { dpr } = this.view.getSize()
    const plan = planSlide(slide.levels, this.view.visible(), 1 / (this.view.scale * dpr), (key) =>
      gpu.slide.cache.has(key),
    )
    this.shown = new Set(plan.visible.map(tileKey))
    for (const q of plan.quads) this.shown.add(tileKey(q.tile))
    const wanted = plan.visible.filter((t) => {
      const key = tileKey(t)
      return !gpu.slide.cache.has(key) && !this.failedTiles.has(key)
    })
    const keys = new Set(wanted.map(tileKey))
    const before = this.loads.size + this.queue.length
    for (const [key, controller] of this.loads) {
      if (!keys.has(key)) {
        controller.abort()
        this.loads.delete(key)
      }
    }
    this.queue = wanted.filter((t) => !this.loads.has(tileKey(t)))
    this.pump(slide)
    if (this.loads.size + this.queue.length !== before) this.emit('slide')
    return plan
  }

  /** Starts the waiting loads, up to `MAX_TILE_LOADS` in flight. */
  private pump(slide: SlideSource): void {
    while (this.loads.size < MAX_TILE_LOADS) {
      const tile = this.queue.shift()
      if (!tile) return
      const key = tileKey(tile)
      const level = slide.levels[tile.level]
      const max = this.gpu?.slide.maxTile ?? Infinity
      if (level && Math.max(...level.tile) > max) {
        this.failedTiles.add(key)
        this.slideError =
          `the slide's tiles of ${level.tile.join(' x ')} px are larger than this GPU's ` +
          `textures (${String(max)} px)`
        continue
      }
      const controller = new AbortController()
      this.loads.set(key, controller)
      slide.tile(tile.level, tile.row, tile.col, controller.signal).then(
        (data) => {
          if (this.loads.get(key) !== controller) return
          this.loads.delete(key)
          const gpu = this.gpu
          if (gpu && this.slide === slide && !this.destroyed) gpu.slide.add(tile, data, this.shown)
          this.pump(slide)
          this.emit('slide')
          void this.draw()
        },
        (error: unknown) => {
          if (this.loads.get(key) !== controller) return
          this.loads.delete(key)
          if (!controller.signal.aborted) {
            this.failedTiles.add(key)
            this.slideError = error instanceof Error ? error.message : String(error)
            console.warn(`slide tile ${key}:`, error)
          }
          this.pump(slide)
          this.emit('slide')
        },
      )
    }
  }

  private requireMesh(): Mesh {
    if (!this.mesh) throw new Error('set a mesh first')
    return this.mesh
  }

  private uploadMesh(gpu: Gpu): void {
    // the line layers of the old mesh point at its positions and segments: rebuilt below
    gpu.edges?.destroy()
    gpu.edges = undefined
    for (const layer of gpu.tags.values()) layer.destroy()
    gpu.tags.clear()
    gpu.positions?.destroy()
    gpu.triangles?.destroy()
    gpu.positions = undefined
    gpu.triangles = undefined
    const mesh = this.mesh
    if (mesh) {
      gpu.positions = storage(gpu.device, 'positions', this.positions)
      gpu.triangles = storage(gpu.device, 'triangles', mesh.triangles)
      gpu.mesh.setGeometry(gpu.positions, gpu.triangles, mesh.triangles.length / 3)
    }
    this.uploadValues(gpu)
    this.uploadLines(gpu)
  }

  private uploadValues(gpu: Gpu): void {
    if (!this.values) {
      gpu.mesh.clearValues()
      return
    }
    const { kind, data } = this.values
    gpu.mesh.setValues(normalise(data, this.range[0], this.range[1]), kind === 'element')
  }

  /** The line layers of the edges and tags drawn now; the others are freed. */
  private uploadLines(gpu: Gpu): void {
    const { mesh } = this
    const positions = gpu.positions
    if (!mesh || !positions) {
      gpu.edges?.destroy()
      gpu.edges = undefined
      for (const layer of gpu.tags.values()) layer.destroy()
      gpu.tags.clear()
      return
    }
    if (this.edges && !gpu.edges) {
      this.edgePairs ??= uniqueEdges(mesh.triangles, mesh.vertices.length / 2)
      gpu.edges = gpu.lines.layer(positions, this.edgePairs, [EDGE_STYLE])
    } else if (!this.edges && gpu.edges) {
      gpu.edges.destroy()
      gpu.edges = undefined
    }
    for (const [name, layer] of gpu.tags) {
      if (!this.tags.includes(name)) {
        layer.destroy()
        gpu.tags.delete(name)
      }
    }
    for (const name of this.tags) {
      if (gpu.tags.has(name)) continue
      let pairs = this.outlines.get(name)
      if (!pairs) {
        pairs = outline(mesh, name)
        this.outlines.set(name, pairs)
      }
      gpu.tags.set(name, gpu.lines.layer(positions, pairs, tagStyles(name)))
    }
  }

  private render(): void {
    const gpu = this.gpu
    // lost: the waiting draws resolve once the device is back and drawn again
    if (!gpu || this.destroyed) return
    const done = this.waiting.splice(0)
    // far from the origin, the vertices are uploaded again relative to the view (view.ts)
    if (this.view.recentre() && this.mesh) {
      this.positions = this.relative(this.mesh)
      if (gpu.positions) gpu.device.queue.writeBuffer(gpu.positions, 0, this.positions)
    }
    const texture = this.context.getCurrentTexture()
    if (gpu.target?.width !== texture.width || gpu.target.height !== texture.height) {
      gpu.target?.destroy()
      gpu.target = gpu.device.createTexture({
        label: 'multisampled target',
        size: [texture.width, texture.height],
        format: texture.format,
        sampleCount: SAMPLES,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      })
    }
    const encoder = gpu.device.createCommandEncoder({ label: 'frame' })
    const pass = encoder.beginRenderPass({
      label: 'layers',
      colorAttachments: [
        {
          view: gpu.target.createView(),
          resolveTarget: texture.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'discard',
        },
      ],
    })
    const view = this.view.uniforms()
    const viewport = [texture.width, texture.height] as const
    const { dpr } = this.view.getSize()
    const plan = this.planSlide(gpu)
    if (plan) {
      const scale = [view[0] ?? 0, view[1] ?? 0] as const
      gpu.slide.encode(pass, plan.quads, this.view.getCentre(), scale, this.slideDisplay)
    }
    gpu.mesh.encode(pass, view, this.opacity)
    gpu.edges?.encode(pass, 0, view, viewport, dpr)
    const tags = this.tags.flatMap((name) => gpu.tags.get(name) ?? [])
    const styles = Math.max(0, ...tags.map((layer) => layer.styles))
    for (let index = 0; index < styles; index++) {
      for (const layer of tags) layer.encode(pass, index, view, viewport, dpr)
    }
    pass.end()
    gpu.device.queue.submit([encoder.finish()])
    gpu.device.queue.onSubmittedWorkDone().then(
      () => {
        for (const { resolve } of done) resolve()
      },
      () => {
        // the device went: these draws are done by the one after the restore
        this.waiting.push(...done)
      },
    )
  }

  /** The device is gone: a new one, built from the state, then drawn again. */
  private lost(device: GPUDevice, info: GPUDeviceLostInfo): void {
    if (this.destroyed || this.gpu?.device !== device) return
    this.gpu = undefined
    console.warn(`WebGPU device lost (${info.reason}): ${info.message}`)
    this.emit('lost')
    void this.restore()
  }

  private async restore(): Promise<void> {
    for (const delay of [0, 250, 1000, 2000, 4000]) {
      await new Promise((done) => setTimeout(done, delay))
      if (this.destroyed) return
      try {
        this.build(await acquireDevice())
      } catch (error) {
        console.warn('WebGPU device not restored yet:', error)
        continue
      }
      this.emit('restored')
      // drawn again, with the draws asked for while it was lost
      void this.draw()
      return
    }
    this.failed = new Error('WebGPU device lost and not restored: reload the page')
    console.error(this.failed.message)
    for (const { reject } of this.waiting.splice(0)) reject(this.failed)
  }

  private emit(event: RendererEvent): void {
    for (const fn of this.listeners[event]) fn()
  }
}

/** A storage buffer holding `data`. */
function storage(device: GPUDevice, label: string, data: Float32Array | Uint32Array): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: Math.max(data.byteLength, 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  device.queue.writeBuffer(buffer, 0, source(data))
  return buffer
}
