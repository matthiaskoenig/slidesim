// The renderer of a canvas in the 3D view: the boundary surface of a tetrahedral mesh coloured by
// nodal or cell values and lit by a light at the camera, cut by an axis-aligned clip plane whose
// cut face is the slice of the 2D view, under an orbit camera (orbit.ts). It shares the device
// with the 2D renderers (gpu/device.ts) and the mesh's slicer with them (slice/gpu-slice.ts): the
// cut face is the slicer's slice, coloured by this renderer's own colours and lifted onto the
// plane, so it shows exactly what the 2D slice shows. Like the 2D renderer it keeps what it draws
// on the CPU, so that a lost device is recreated and drawn again without the caller doing
// anything; 4x multisampling smooths the edges, a depth buffer orders the faces.
//
// The boundary is found once per mesh on a worker (boundary.ts). The vertices are uploaded in f32
// relative to the mesh's centre, as the slicer's, and the camera is moved by the same offset, so
// a mesh far from the origin (1e5 um) keeps its precision.
//
// The clip plane is the slice's plane (`setSlice`); a frame with the clip is drawn once the slice
// of its plane has settled, so a picture never shows a truncated cut. While a newer plane is
// sliced, the plane settled last is drawn: its cut face with the surface clipped at it.
import { colormaps, type ColormapName } from '../gpu/colormap'
import {
  canvasFormat,
  configure,
  currentDevice,
  LOSS_WAIT_MS,
  releaseDevice,
  SAMPLES,
  shareDevice,
  storage,
  watchSize,
  WebGPUUnavailableError,
} from '../gpu/device'
import { hasTag } from '../gpu/geometry'
import type { ValueKind } from '../gpu/renderer'
import {
  releaseSlicer,
  shareSlicer,
  type GpuSliceColours,
  type GpuSlicer,
} from '../slice/gpu-slice'
import { box3, defaultSlice, pictureSign, type Box3, type SlicePlane } from '../slice/plane'
import { planeRule } from '../slice/slice'
import type { Mesh } from '../source/types'
import { boundaryInWorker, type Boundary } from './boundary'
import { defaultOrbit, eye, projMatrix, viewMatrix, type Orbit, type Vec3 } from './orbit'
import { DEPTH_FORMAT, SurfacePass, type SurfaceFrame } from './surface-pass'

/** The modes of the 3D view. */
export type Mode3d = 'cutaway' | 'iso' | 'volume'

/** The clip by the slice's plane: on or off, and which side it removes. */
export interface Clip {
  on: boolean
  /** false: the side above the position along the axis is removed; true: the side below. */
  flip: boolean
}

export type Renderer3dEvent = 'lost' | 'restored' | 'resize' | 'sliced'

export interface Renderer3d {
  /**
   * The mesh to draw (3D); drops the values, keeps the colormap, edges and tags; the clip plane
   * at mid-height on z and the default camera. Resolves once its boundary is found (on a worker)
   * and uploaded.
   */
  setMesh(mesh: Mesh): Promise<void>
  /** The camera; call `draw()` after changing it. */
  setOrbit(o: Orbit): void
  orbit(): Orbit
  /** The clip plane (within the mesh's bounds: the caller clamps it); call `draw()` after. */
  setSlice(plane: SlicePlane): void
  /** The clip on or off and its side; call `draw()` after. */
  setClip(clip: Clip): void
  /**
   * The values to colour by: `nodal` one per vertex (P1), `element` one per tetrahedron (flat).
   * NaN or infinite values are missing: a face with one is the page, as on the 2D slice.
   */
  setValues(kind: ValueKind, values: Float64Array): void
  /** The colormap, and the range of values its ends stand for (values outside are clamped). */
  setColormap(name: ColormapName, range: readonly [number, number]): void
  /** The opacity of the coloured surface and cut face, 0 to 1. */
  setOpacity(opacity: number): void
  /** Whether the tetrahedra's edges are drawn on the surfaces. */
  setEdges(on: boolean): void
  /** The tags drawn (names of `mesh.tags` and `mesh.facets`). */
  setTags(names: readonly string[]): void
  /** The point (um) drawn under the canvas point `px` (CSS px), or none. */
  pick(px: [number, number]): Promise<[number, number, number] | undefined>
  /**
   * Draws on the next animation frame (calls coalesce); resolves once the GPU has done it. While
   * the device is lost it waits for the restore; when the device cannot be restored, it rejects
   * (and so do the draws after). After `destroy()` it resolves at once without drawing.
   */
  draw(): Promise<void>
  /**
   * `lost`: the device is gone and nothing is drawn; `restored`: it is back and drawn again;
   * `resize`: the canvas's size changed; `sliced`: the slice of the clip plane settled.
   */
  on(event: Renderer3dEvent, fn: () => void): () => void
  /** Frees the device; the renderer draws no more. */
  destroy(): void
}

/**
 * A 3D renderer of `canvas`, on the device the renderers of the page share; rejects with
 * `WebGPUUnavailableError` without WebGPU.
 */
export async function createRenderer3d(canvas: HTMLCanvasElement): Promise<Renderer3d> {
  const device = await shareDevice()
  const context = canvas.getContext('webgpu')
  if (!context) {
    releaseDevice()
    throw new WebGPUUnavailableError('the canvas has no webgpu context')
  }
  const renderer = new WebGPURenderer3d(context)
  try {
    renderer.build(device)
    await renderer.watch(canvas)
  } catch (error) {
    renderer.destroy()
    throw error
  }
  return renderer
}

/** What lives on the device: rebuilt from the renderer's state after a loss. */
interface Gpu {
  device: GPUDevice
  pass: SurfacePass
  positions?: GPUBuffer | undefined
  triangles?: GPUBuffer | undefined
  cells?: GPUBuffer | undefined
  /** The multisampled colour and depth of the frames, of the canvas's size. */
  attachments?: { target: GPUTexture; depth: GPUTexture } | undefined
  /** The mesh's slicer (shared), this renderer's colours, the slicer's version bound. */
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

class WebGPURenderer3d implements Renderer3d {
  private gpu: Gpu | undefined
  private mesh: Mesh | undefined
  private box: Box3 | undefined
  /** The centre of the mesh's box, um: what the positions on the GPU are relative to. */
  private centre: Vec3 = [0, 0, 0]
  /** The vertices relative to the centre, f32. */
  private positions = new Float32Array()
  private boundary: Boundary | undefined
  private plane: SlicePlane | undefined
  /** The plane the slice settled on last. */
  private settled: SlicePlane | undefined
  private clip: Clip = { on: true, flip: false }
  private camera: Orbit = { target: [0, 0, 0], yaw: 0, pitch: 0, distance: 1 }
  private values: { kind: ValueKind; data: Float64Array } | undefined
  private colormap: ColormapName = 'viridis'
  private range: [number, number] = [0, 1]
  private opacity = 1
  /** The edges and tags drawn on the surfaces (kept, not drawn yet). */
  private layers: { edges: boolean; tags: string[] } = { edges: false, tags: [] }
  /** The canvas's backing store, device px. */
  private size = { width: 1, height: 1 }
  private readonly listeners: Record<Renderer3dEvent, Set<() => void>> = {
    lost: new Set(),
    restored: new Set(),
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

  async setMesh(mesh: Mesh): Promise<void> {
    if (mesh.dimension !== 3) throw new Error('the 3D view draws a mesh of tetrahedra')
    const box = box3(mesh.vertices)
    this.mesh = mesh
    this.box = box
    this.centre = [0, 1, 2].map((a) => (box.min[a as 0] + box.max[a as 0]) / 2) as Vec3
    this.positions = relative(mesh.vertices, this.centre)
    this.boundary = undefined
    this.plane = defaultSlice(box)
    this.settled = undefined
    this.camera = defaultOrbit(box, this.size.width / this.size.height)
    this.values = undefined
    this.layers.tags = this.layers.tags.filter((name) => hasTag(mesh, name))
    if (this.gpu) this.uploadMesh(this.gpu)
    const boundary = await boundaryInWorker(mesh)
    if (this.mesh !== mesh || this.destroyed) return
    this.boundary = boundary
    if (this.gpu) this.uploadSurface(this.gpu)
  }

  setOrbit(o: Orbit): void {
    this.camera = { ...o, target: [...o.target] }
  }

  orbit(): Orbit {
    return { ...this.camera, target: [...this.camera.target] }
  }

  setSlice(plane: SlicePlane): void {
    if (!this.box) throw new Error('set a mesh first')
    this.plane = { axis: plane.axis, position: plane.position }
  }

  setClip(clip: Clip): void {
    this.clip = { on: clip.on, flip: clip.flip }
  }

  setValues(kind: ValueKind, values: Float64Array): void {
    const mesh = this.requireMesh()
    const expected = kind === 'nodal' ? mesh.vertices.length / 3 : mesh.cells.length / 4
    if (values.length !== expected) {
      throw new Error(
        `${kind} values are one per ${kind === 'nodal' ? 'vertex' : 'tetrahedron'}: ` +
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
    if (newMap) this.gpu.pass.setColormap(colormaps[name])
    // the surface takes the range as a uniform; the cut face gathers its values in it
    if (newRange) this.gpu.slice?.colours.setRange(this.range)
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  setEdges(on: boolean): void {
    this.layers.edges = on
  }

  setTags(names: readonly string[]): void {
    const mesh = this.requireMesh()
    for (const name of names) {
      if (!hasTag(mesh, name)) throw new Error(`the mesh has no tag ${name}`)
    }
    this.layers.tags = [...new Set(names)]
  }

  pick(): Promise<[number, number, number] | undefined> {
    return Promise.resolve(undefined)
  }

  draw(): Promise<void> {
    if (this.destroyed) return Promise.resolve()
    if (this.failed) return Promise.reject(this.failed)
    const done = new Promise<void>((resolve, reject) => this.waiting.push({ resolve, reject }))
    this.schedule()
    return done
  }

  on(event: Renderer3dEvent, fn: () => void): () => void {
    this.listeners[event].add(fn)
    return () => this.listeners[event].delete(fn)
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    if (this.frame !== undefined) cancelAnimationFrame(this.frame)
    this.unwatch?.()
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
    const gpu: Gpu = { device, pass: new SurfacePass(device, canvasFormat(), SAMPLES) }
    gpu.pass.setColormap(colormaps[this.colormap])
    this.gpu = gpu
    this.uploadMesh(gpu)
    void device.lost.then((info) => {
      this.lost(device, info)
    })
  }

  /** Follows the canvas size (its backing store in device px). */
  async watch(canvas: HTMLCanvasElement): Promise<void> {
    this.unwatch = await watchSize(canvas, ({ deviceWidth, deviceHeight }) => {
      this.size = { width: Math.max(deviceWidth, 1), height: Math.max(deviceHeight, 1) }
      this.emit('resize')
      void this.draw()
    })
  }

  /** A frame on the next animation frame (calls coalesce), for the draws waiting. */
  private schedule(): void {
    this.frame ??= requestAnimationFrame(() => {
      this.frame = undefined
      this.render()
    })
  }

  private requireMesh(): Mesh {
    if (!this.mesh) throw new Error('set a mesh first')
    return this.mesh
  }

  /** The mesh's positions and its slicer on the device; the surface and values if there. */
  private uploadMesh(gpu: Gpu): void {
    gpu.positions?.destroy()
    gpu.positions = undefined
    releaseSurface(gpu)
    releaseSlice(gpu)
    const mesh = this.mesh
    if (!mesh) return
    gpu.positions = storage(gpu.device, 'surface positions', this.positions)
    const slicer = shareSlicer(gpu.device, mesh)
    // a plane overtaken by a newer one is drawn while that one is sliced
    const off = slicer.onSettled(() => {
      if (!this.destroyed && this.gpu === gpu) this.schedule()
    })
    gpu.slice = { mesh, slicer, colours: slicer.colours(), version: -1, off }
    this.uploadSurface(gpu)
    this.uploadValues(gpu)
  }

  /** The boundary's triangles and their tetrahedra on the device, once found. */
  private uploadSurface(gpu: Gpu): void {
    releaseSurface(gpu)
    const { boundary } = this
    if (!boundary || !gpu.positions) return
    gpu.triangles = storage(gpu.device, 'surface triangles', boundary.triangles)
    gpu.cells = storage(gpu.device, 'surface tetrahedra', boundary.cell)
    gpu.pass.setSurface({
      positions: gpu.positions,
      triangles: gpu.triangles,
      cells: gpu.cells,
      count: boundary.cell.length,
    })
  }

  private uploadValues(gpu: Gpu): void {
    const values = this.values
    gpu.pass.setValues(values?.data, values?.kind === 'element')
    if (values) {
      gpu.slice?.colours.set(values.kind === 'nodal' ? 'nodal' : 'cells', values.data, this.range)
    }
    this.bindCut(gpu)
  }

  /** The cut face on the slicer's buffers and this renderer's colours (again after they grew). */
  private bindCut(gpu: Gpu): void {
    const slice = gpu.slice
    if (!slice || !this.values) {
      gpu.pass.setCut(undefined)
      return
    }
    const { slicer, colours } = slice
    gpu.pass.setCut({
      positions: slicer.positions,
      triangles: slicer.triangles,
      args: slicer.args,
      values: colours.values,
      perTriangle: this.values.kind === 'element',
    })
    slice.version = slicer.version
  }

  private render(): void {
    const gpu = this.gpu
    // lost: the waiting draws resolve once the device is back and drawn again
    if (!gpu || this.destroyed) return
    const slice = gpu.slice
    const plane = this.plane
    /** The plane of the clip drawn: the one asked for, or the one settled before it. */
    let at: SlicePlane | undefined
    let interim = false
    if (slice && plane && this.clip.on) {
      if (!slice.slicer.isAt(plane)) {
        // the frame of this plane waits for its slice to settle
        slice.slicer.sliceTo(plane).then(
          () => {
            if (!this.destroyed && this.gpu === gpu) this.schedule()
          },
          (error: unknown) => {
            this.sliceFailed(gpu, error)
          },
        )
        at = slice.slicer.drawable()
        if (!at) return
        interim = true
      } else {
        at = plane
        if (this.settled !== plane) {
          // settled (by this renderer or another of the mesh): told before it is drawn
          this.settled = plane
          this.emit('sliced')
        }
      }
    }
    // the draws asked for are of the plane asked for: an interim frame resolves none
    const done = interim ? [] : this.waiting.splice(0)
    const texture = this.context.getCurrentTexture()
    const { target, depth } = attachments(gpu, texture)
    const encoder = gpu.device.createCommandEncoder({ label: '3d frame' })
    if (slice && at) {
      // the values at the slice's points, before the pass which draws them
      slice.colours.encode(encoder)
      if (slice.version !== slice.slicer.version) this.bindCut(gpu)
    }
    const pass = encoder.beginRenderPass({
      label: 'surface',
      colorAttachments: [
        {
          view: target.createView(),
          resolveTarget: texture.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'discard',
        },
      ],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    })
    gpu.pass.encode(pass, this.frameOf(texture.width / texture.height, at))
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
   * The camera, colours and clip of a frame of `aspect`, clipped at `at`, all relative to the
   * mesh's centre.
   */
  private frameOf(aspect: number, at: SlicePlane | undefined): SurfaceFrame {
    const c = this.centre
    const box = this.box ?? { min: [0, 0, 0], max: [0, 0, 0] }
    const o: Orbit = {
      ...this.camera,
      target: [0, 1, 2].map((a) => this.camera.target[a as 0] - c[a as 0]) as Vec3,
    }
    const local: Box3 = {
      min: [0, 1, 2].map((a) => box.min[a as 0] - c[a as 0]) as Vec3,
      max: [0, 1, 2].map((a) => box.max[a as 0] - c[a as 0]) as Vec3,
    }
    const e = eye(o)
    const toEye = [0, 1, 2].map((a) => (e[a as 0] - o.target[a as 0]) / o.distance) as Vec3
    let clip: SurfaceFrame['clip']
    if (at && this.clip.on) {
      const { axis, position } = at
      clip = {
        axis,
        position: position - c[axis],
        side: this.clip.flip ? -1 : 1,
        tol: planeRule(box.min[axis], box.max[axis], position).tol,
        sign: pictureSign(axis),
      }
    }
    return {
      viewProj: multiply(projMatrix(o, aspect, local), viewMatrix(o)),
      toEye,
      opacity: this.opacity,
      range: this.range,
      clip,
    }
  }

  /**
   * A slice failed: by the loss of the device (the restore draws again), or else the draws asked
   * for until then fail with the error, and it is reported.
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
        for (const { resolve } of failed) resolve()
        return
      }
      if (isLost || this.gpu !== gpu) {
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
      void this.draw()
      return
    }
    this.failed = new Error('WebGPU device lost and not restored: reload the page')
    console.error(this.failed.message)
    for (const { reject } of this.waiting.splice(0)) reject(this.failed)
  }

  private emit(event: Renderer3dEvent): void {
    for (const fn of this.listeners[event]) fn()
  }
}

/** `[V, 3]` vertices relative to `centre`, f32. */
function relative(vertices: Float64Array, centre: Vec3): Float32Array<ArrayBuffer> {
  const out = new Float32Array(vertices.length)
  for (let k = 0; k < vertices.length; k++) out[k] = (vertices[k] ?? 0) - centre[(k % 3) as 0]
  return out
}

/** `a b` of column-major 4x4 matrices, in f64, as f32. */
function multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16)
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0
      for (let k = 0; k < 4; k++) sum += (a[4 * k + r] ?? 0) * (b[4 * c + k] ?? 0)
      out[4 * c + r] = sum
    }
  }
  return out
}

/** The multisampled colour and depth attachments of frames into `texture`, made at its size. */
function attachments(gpu: Gpu, texture: GPUTexture): { target: GPUTexture; depth: GPUTexture } {
  const old = gpu.attachments
  if (old?.target.width === texture.width && old.target.height === texture.height) return old
  old?.target.destroy()
  old?.depth.destroy()
  const make = (label: string, format: GPUTextureFormat) =>
    gpu.device.createTexture({
      label,
      size: [texture.width, texture.height],
      format,
      sampleCount: SAMPLES,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })
  gpu.attachments = {
    target: make('multisampled target', texture.format),
    depth: make('depth', DEPTH_FORMAT),
  }
  return gpu.attachments
}

/** Frees the boundary's buffers. */
function releaseSurface(gpu: Gpu): void {
  gpu.pass.setSurface(undefined)
  gpu.triangles?.destroy()
  gpu.cells?.destroy()
  gpu.triangles = undefined
  gpu.cells = undefined
}

/** Frees the renderer's colours of the slice and its share of the slicer. */
function releaseSlice(gpu: Gpu): void {
  const slice = gpu.slice
  if (!slice) return
  gpu.slice = undefined
  gpu.pass.setCut(undefined)
  slice.off()
  slice.colours.destroy()
  releaseSlicer(gpu.device, slice.mesh)
}

/** Frees what the renderer put on the device (the device itself is shared). */
function destroyGpu(gpu: Gpu): void {
  releaseSlice(gpu)
  releaseSurface(gpu)
  gpu.positions?.destroy()
  gpu.attachments?.target.destroy()
  gpu.attachments?.depth.destroy()
  gpu.pass.destroy()
}
