// The renderer of a canvas: the slide under the mesh, the mesh coloured by nodal or cell values,
// its edges and the outlines of its tags, in that order, under the view's pan and zoom. It keeps
// what it draws on the CPU, so that a lost device (a driver reset, a background tab) is recreated
// and drawn again without the caller doing anything; the slide's tiles then load again. 4x
// multisampling smooths the mesh's border and the lines.
//
// The slide's tiles load as the view needs them (slide-loader.ts): those of the level of the view
// which it shows. Loaded tiles stay on the GPU within `SLIDE_CACHE_BYTES`, least recently used out.
//
// A 3D mesh is drawn as its slice by an axis-aligned plane (`setSlice`), computed on the GPU
// (slice/gpu-slice.ts): the renderers of the page share the mesh and its slice on the device, each
// gathers its own values at the slice's points. The slice is made again on a new plane, not on new
// values; a frame is drawn once the slice of its plane has settled (fitted into its buffers), so
// a picture is never a truncated slice.
import { box3, defaultSlice, planeBounds, type Box3, type SlicePlane } from '../slice/plane'
import {
  releaseSlicer,
  shareSlicer,
  type GpuSliceColours,
  type GpuSlicer,
} from '../slice/gpu-slice'
import type { SlideSource } from '../source/slide'
import type { Mesh } from '../source/types'
import { colormaps, type ColormapName } from './colormap'
import {
  canvasFormat,
  configure,
  currentDevice,
  releaseDevice,
  shareDevice,
  watchSize,
  WebGPUUnavailableError,
} from './device'
import { bounds, hasTag, normalise, outline, uniqueEdges } from './geometry'
import { LinePass, type LineLayer } from './line-pass'
import { MeshPass, source } from './mesh-pass'
import { SlideLoader, type SlideState } from './slide-loader'
import {
  DEFAULT_SLIDE_DISPLAY,
  planSlide,
  SlidePass,
  tileKey,
  type SlideDisplay,
} from './slide-pass'
import { EDGE_STYLE, SLICE_EDGE_STYLE, tagStyles } from './style'
import { View } from './view'

export type ValueKind = 'nodal' | 'element'

export type RendererEvent = 'lost' | 'restored' | 'slide' | 'resize' | 'sliced'

export type { SlideDisplay, SlideState }

export interface Renderer {
  /** Pan and zoom; call `draw()` after changing it. */
  readonly view: View
  /**
   * The mesh to draw; drops the values, keeps the colormap, edges and tags, fits the view. A 3D
   * mesh is drawn as its slice: z at mid-height until `setSlice`.
   */
  setMesh(mesh: Mesh): void
  /**
   * The plane of the slice of a 3D mesh (within its bounds: the caller clamps it); a new axis
   * fits the view to the mesh's extent on the other two. Call `draw()` after changing it.
   */
  setSlice(plane: SlicePlane): void
  /** The plane of the slice settled last and its cut tetrahedra; undefined in 2D or before. */
  sliced(): { plane: SlicePlane; slots: number } | undefined
  /**
   * The values to colour the mesh by: `nodal` one per vertex (P1, linear within triangles or
   * tetrahedra), `element` one per fine cell (flat; `geometry.ts` `perTriangle` maps cell values
   * to them). NaN or infinite values are not drawn: a triangle with one is left out.
   */
  setValues(kind: ValueKind, values: Float64Array): void
  /** The colormap, and the range of values its ends stand for (values outside are clamped). */
  setColormap(name: ColormapName, range: readonly [number, number]): void
  /** The opacity of the coloured mesh, 0 to 1 (the lines stay opaque). */
  setOpacity(opacity: number): void
  /**
   * The slide drawn under the mesh, in the um of the mesh (the slide frame), or none. Its tiles
   * stay cached while it is set again after `null`, and those which did not load are asked for
   * again; another slide drops them.
   */
  setSlide(slide: SlideSource | null): void
  /** The slide's brightness, contrast and opacity. */
  setSlideDisplay(display: SlideDisplay): void
  /**
   * The bytes of the slide's tiles kept on the GPU (default `SLIDE_CACHE_BYTES`): the panels of a
   * view share that, each drawing its part of the room.
   */
  setSlideCache(bytes: number): void
  /** The loading of the slide's tiles; `slide` events tell when it changed. */
  slideState(): SlideState
  /** Whether the mesh edges are drawn. */
  setEdges(on: boolean): void
  /**
   * The tags whose outlines are drawn (names of `mesh.tags` and `mesh.facets`), in `style.ts`
   * `tagColour`.
   */
  setTags(names: readonly string[]): void
  /**
   * Draws on the next animation frame (calls coalesce); resolves once the GPU has done it. While
   * the device is lost it waits for the restore; when the device cannot be restored, it rejects
   * (and so do the draws after). After `destroy()` it resolves at once without drawing.
   */
  draw(): Promise<void>
  /**
   * `lost`: the device is gone and nothing is drawn; `restored`: it is back and drawn again;
   * `slide`: `slideState()` changed; `resize`: the canvas's size changed, and the view with it;
   * `sliced`: the slice of a 3D mesh settled (`sliced()`).
   */
  on(event: RendererEvent, fn: () => void): () => void
  /** Frees the device; the renderer draws no more. */
  destroy(): void
}

export { WebGPUUnavailableError }

/** The samples per pixel. */
const SAMPLES = 4
/** How long a failed slice waits to tell a lost device (whose restore draws again), ms. */
const LOSS_WAIT_MS = 1000
/** The bytes of the slide's tiles kept on the GPU (more while the view shows more). */
export const SLIDE_CACHE_BYTES = 256 * 2 ** 20

/**
 * A renderer of `canvas`, on the device the renderers of the page share (device.ts); rejects
 * with `WebGPUUnavailableError` without WebGPU.
 */
export async function createRenderer(canvas: HTMLCanvasElement): Promise<Renderer> {
  const device = await shareDevice()
  const context = canvas.getContext('webgpu')
  if (!context) {
    releaseDevice()
    throw new WebGPUUnavailableError('the canvas has no webgpu context')
  }
  const renderer = new WebGPURenderer(context)
  try {
    renderer.build(device)
    await renderer.watch(canvas)
  } catch (error) {
    // what it holds goes, the shared device's count with it
    renderer.destroy()
    throw error
  }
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
  /**
   * A 3D mesh: its slicer (shared), this renderer's colours, the slicer's version bound, the
   * removal of its listener.
   */
  slice?:
    | {
        mesh: Mesh
        slicer: GpuSlicer
        colours: GpuSliceColours
        version: number
        off: () => void
      }
    | undefined
}

class WebGPURenderer implements Renderer {
  readonly view = new View()
  private gpu: Gpu | undefined
  private mesh: Mesh | undefined
  /** The vertices relative to the view's origin, f32. */
  private positions = new Float32Array()
  /** A 3D mesh: its box and the plane of its slice. */
  private box: Box3 | undefined
  private plane: SlicePlane | undefined
  /** The plane the slice settled on last, and its slots. */
  private settled: { plane: SlicePlane; slots: number } | undefined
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
  private slideCache = SLIDE_CACHE_BYTES
  /** The loads of the slide's tiles: one loader per setting of a slide. */
  private loader: SlideLoader | undefined
  /** The tiles the last frame showed, kept in the cache. */
  private shown = new Set<string>()
  private readonly listeners: Record<RendererEvent, Set<() => void>> = {
    lost: new Set(),
    restored: new Set(),
    slide: new Set(),
    resize: new Set(),
    sliced: new Set(),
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
    this.settled = undefined
    if (mesh.dimension === 3) {
      this.box = box3(mesh.vertices)
      this.plane = defaultSlice(this.box)
      this.view.setBounds(planeBounds(this.box, this.plane.axis))
      this.positions = new Float32Array()
    } else {
      this.box = undefined
      this.plane = undefined
      this.view.setBounds(bounds(mesh.vertices))
      this.positions = this.relative(mesh)
    }
    this.edgePairs = undefined
    this.outlines.clear()
    this.values = undefined
    this.tags = this.tags.filter((name) => hasTag(mesh, name))
    if (this.gpu) this.uploadMesh(this.gpu)
  }

  setSlice(plane: SlicePlane): void {
    const box = this.box
    if (!box) throw new Error('a slice is of a 3D mesh')
    const axis = this.plane?.axis
    this.plane = { axis: plane.axis, position: plane.position }
    if (plane.axis !== axis) this.view.setBounds(planeBounds(box, plane.axis))
  }

  sliced(): { plane: SlicePlane; slots: number } | undefined {
    return this.settled
      ? { plane: { ...this.settled.plane }, slots: this.settled.slots }
      : undefined
  }

  setValues(kind: ValueKind, values: Float64Array): void {
    const mesh = this.requireMesh()
    const d = mesh.dimension
    const expected = kind === 'nodal' ? mesh.vertices.length / d : mesh.cells.length / (d + 1)
    if (values.length !== expected) {
      const cell = d === 3 ? 'tetrahedron' : 'triangle'
      throw new Error(
        `${kind} values are one per ${kind === 'nodal' ? 'vertex' : cell}: ` +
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
    if (!newRange) return
    // a slice gathers its values in the new range; a 2D mesh uploads them normalised again
    if (this.gpu.slice) this.gpu.slice.colours.setRange(this.range)
    else this.uploadValues(this.gpu)
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  setSlide(slide: SlideSource | null): void {
    if (slide === (this.slide ?? null)) return
    this.slide = slide ?? undefined
    this.loader?.stop()
    this.loader = undefined
    if (slide) {
      if (slide !== this.cached) {
        this.gpu?.slide.cache.clear()
        this.cached = slide
      }
      this.loader = new SlideLoader(slide, {
        onTile: (ref, tile) => {
          const gpu = this.gpu
          if (gpu && !this.destroyed) gpu.slide.add(ref, tile, this.shown)
          void this.draw()
        },
        onChange: () => {
          this.emit('slide')
        },
        maxTile: () => this.gpu?.slide.maxTile ?? Infinity,
      })
    }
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

  setSlideCache(bytes: number): void {
    this.slideCache = bytes
    this.gpu?.slide.cache.setBudget(bytes, this.shown)
  }

  slideState(): SlideState {
    return this.loader?.state() ?? { loading: 0 }
  }

  setEdges(on: boolean): void {
    this.edges = on
    if (this.gpu) this.uploadLines(this.gpu)
  }

  setTags(names: readonly string[]): void {
    const mesh = this.requireMesh()
    for (const name of names) {
      if (!hasTag(mesh, name)) throw new Error(`the mesh has no tag ${name}`)
    }
    this.tags = [...new Set(names)]
    if (this.gpu) this.uploadLines(this.gpu)
  }

  draw(): Promise<void> {
    if (this.destroyed) return Promise.resolve()
    if (this.failed) return Promise.reject(this.failed)
    const done = new Promise<void>((resolve, reject) => this.waiting.push({ resolve, reject }))
    this.schedule()
    return done
  }

  /** A frame on the next animation frame (calls coalesce), for the draws waiting. */
  private schedule(): void {
    this.frame ??= requestAnimationFrame(() => {
      this.frame = undefined
      this.render()
    })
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
    this.loader?.stop()
    for (const { resolve } of this.waiting.splice(0)) resolve()
    const gpu = this.gpu
    this.gpu = undefined
    this.context.unconfigure()
    if (gpu) destroyGpu(gpu)
    // the device itself is the page's: the last renderer to go destroys it
    releaseDevice()
  }

  /** Builds what lives on `device` from the state, and watches for its loss. */
  build(device: GPUDevice): void {
    configure(this.context, device)
    const format = canvasFormat()
    const gpu: Gpu = {
      device,
      mesh: new MeshPass(device, format, SAMPLES),
      lines: new LinePass(device, format, SAMPLES),
      slide: new SlidePass(device, format, SAMPLES, this.slideCache),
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
   * The tiles of the slide this frame draws, the loads of those missing asked for (and those it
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
    this.loader?.want(plan.visible.filter((t) => !gpu.slide.cache.has(tileKey(t))))
    return plan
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
    releaseSlice(gpu)
    const mesh = this.mesh
    if (mesh?.dimension === 3) {
      const slicer = shareSlicer(gpu.device, mesh)
      // a plane overtaken by a newer one is drawn while that one is sliced
      const off = slicer.onSettled(() => {
        if (!this.destroyed && this.gpu === gpu) this.schedule()
      })
      gpu.slice = { mesh, slicer, colours: slicer.colours(), version: -1, off }
      this.bindSlice(gpu)
    } else if (mesh) {
      gpu.positions = storage(gpu.device, 'positions', this.positions)
      gpu.triangles = storage(gpu.device, 'triangles', mesh.cells)
      gpu.mesh.setGeometry(gpu.positions, gpu.triangles, mesh.cells.length / 3)
    }
    this.uploadValues(gpu)
    this.uploadLines(gpu)
  }

  /** The mesh pass and the lines on the slicer's buffers (again after they grew). */
  private bindSlice(gpu: Gpu): void {
    const slice = gpu.slice
    if (!slice) return
    const { slicer, colours } = slice
    gpu.mesh.setGeometry(slicer.positions, slicer.triangles, slicer.args)
    if (this.values) gpu.mesh.setValueBuffer(colours.values, this.values.kind === 'element')
    // the line layers on the old buffers go
    gpu.edges?.destroy()
    gpu.edges = undefined
    for (const layer of gpu.tags.values()) layer.destroy()
    gpu.tags.clear()
    slice.version = slicer.version
    this.uploadLines(gpu)
  }

  private uploadValues(gpu: Gpu): void {
    if (!this.values) {
      gpu.mesh.clearValues()
      return
    }
    const { kind, data } = this.values
    const slice = gpu.slice
    if (slice) {
      slice.colours.set(kind === 'nodal' ? 'nodal' : 'cells', data, this.range)
      gpu.mesh.setValueBuffer(slice.colours.values, kind === 'element')
      return
    }
    gpu.mesh.setValues(normalise(data, this.range[0], this.range[1]), kind === 'element')
  }

  /** The line layers of the edges and tags drawn now; the others are freed. */
  private uploadLines(gpu: Gpu): void {
    if (gpu.slice) {
      this.uploadSliceLines(gpu, gpu.slice.slicer)
      return
    }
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
      this.edgePairs ??= uniqueEdges(mesh.cells, mesh.vertices.length / 2)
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

  /**
   * The lines of a slice: its edges and the cut of the facet tags, on the slicer's buffers (the
   * tags of the cells have no outline in 3D).
   */
  private uploadSliceLines(gpu: Gpu, slicer: GpuSlicer): void {
    if (this.edges && !gpu.edges) {
      const { positions, args, sizes } = slicer.edges
      gpu.edges = gpu.lines.layer(positions, slicer.identity, [SLICE_EDGE_STYLE], args, sizes)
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
      const outline = slicer.outline(name)
      if (gpu.tags.has(name) || !outline) continue
      const layer = gpu.lines.layer(
        outline.positions,
        slicer.identity,
        tagStyles(name),
        outline.args,
      )
      gpu.tags.set(name, layer)
    }
  }

  private render(): void {
    const gpu = this.gpu
    // lost: the waiting draws resolve once the device is back and drawn again
    if (!gpu || this.destroyed) return
    const slice = gpu.slice
    const plane = this.plane
    /** A frame of a plane overtaken by this one's, drawn while this one is sliced. */
    let interim = false
    if (slice && plane && !slice.slicer.isAt(plane)) {
      // the frame of this plane waits for its slice to settle
      slice.slicer.sliceTo(plane).then(
        () => {
          if (!this.destroyed && this.gpu === gpu) this.schedule()
        },
        (error: unknown) => {
          this.sliceFailed(gpu, error)
        },
      )
      // a frame of another axis would show its slice under this plane's picture axes
      if (slice.slicer.drawable()?.axis !== plane.axis) return
      interim = true
    } else if (slice && plane && this.settled?.plane !== plane) {
      // settled (by this renderer or another of the mesh): told before it is drawn
      this.settled = { plane, slots: slice.slicer.slots }
      this.emit('sliced')
    }
    // the draws asked for are of the plane asked for: an interim frame resolves none
    const done = interim ? [] : this.waiting.splice(0)
    // far from the origin, the vertices are uploaded again relative to the view (view.ts); a
    // slice's points are relative to the plane's centre, the origin, and stay
    if (!slice && this.view.recentre() && this.mesh) {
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
    if (slice) {
      // the values at the slice's points, before the pass which draws them
      slice.colours.encode(encoder)
      if (slice.version !== slice.slicer.version) this.bindSlice(gpu)
    }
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

  /**
   * A slice failed: by the loss of the device (the restore draws again), or else the draws asked
   * for until then fail with the error, and it is reported. Draws asked for after the failure
   * (of a later plane) are left to their own frames.
   */
  private sliceFailed(gpu: Gpu, error: unknown): void {
    const failed = this.waiting.splice(0)
    const lost = gpu.device.lost.then(() => true)
    const alive = new Promise<boolean>((done) => {
      setTimeout(() => {
        done(false)
      }, LOSS_WAIT_MS)
    })
    void Promise.race([lost, alive]).then((isLost) => {
      if (this.destroyed) {
        // as destroy() ends the draws waiting
        for (const { resolve } of failed) resolve()
        return
      }
      if (isLost || this.gpu !== gpu) {
        // drawn again on the restored device, as the draws asked for while it is lost
        this.waiting.unshift(...failed)
        this.schedule()
        return
      }
      const failure = error instanceof Error ? error : new Error(String(error))
      console.error(`The slice of the mesh failed: ${failure.message}`)
      for (const { reject } of failed) reject(failure)
    })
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
        this.build(await currentDevice())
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

/** Frees the renderer's colours of a slice and its share of the slicer. */
function releaseSlice(gpu: Gpu): void {
  const slice = gpu.slice
  if (!slice) return
  gpu.slice = undefined
  slice.off()
  slice.colours.destroy()
  releaseSlicer(gpu.device, slice.mesh)
}

/** Frees what a renderer put on the device (the device itself is shared). */
function destroyGpu(gpu: Gpu): void {
  releaseSlice(gpu)
  gpu.slide.destroy()
  gpu.edges?.destroy()
  for (const layer of gpu.tags.values()) layer.destroy()
  gpu.lines.destroy()
  gpu.positions?.destroy()
  gpu.triangles?.destroy()
  gpu.target?.destroy()
  gpu.mesh.destroy()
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
