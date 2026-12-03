// The renderer of a canvas in the 3D view: the boundary surface of a tetrahedral mesh coloured by
// nodal or cell values and lit by a light at the camera, cut by an axis-aligned clip plane whose
// cut face is the slice of the 2D view, under an orbit camera (orbit.ts). It shares the device
// with the 2D renderers (gpu/device.ts) and the mesh's slicer with them (slice/gpu-slice.ts): the
// cut face is the slicer's slice, coloured by this renderer's own colours and lifted onto the
// plane, so it shows exactly what the 2D slice shows. Like the 2D renderer it keeps what it draws
// on the CPU and runs its frames on the shared frame loop (gpu/frame-loop.ts), so that a lost
// device is recreated and drawn again without the caller doing anything; 4x multisampling smooths
// the edges, a depth buffer orders the faces: the surface and the lines on it, then the cut face
// over them, then the cut's lines on it.
//
// The surface is found once per mesh on a worker (boundary.ts `surfaceOf`): the boundary, the
// walls of the facet tags inside the mesh, the tags of each triangle and the edges. Like the
// slicer it is shared (shared-surface.ts): one worker per mesh, whichever panel or view asks
// first, kept with the mesh, and on the device once for all the renderers which draw it. It is
// drawn on the slicer's vertices (f32 relative to the mesh's centre) and coloured by the values
// this renderer's slice colours hold, so the mesh and the values are on the device once; the
// camera is moved by the same centre, so a mesh far from the origin (1e5 um) keeps its precision.
//
// The clip plane is the slice's plane (`setSlice`); a frame with the clip is drawn once the slice
// of its plane has settled, so a picture never shows a truncated cut. While a newer plane is
// sliced, the plane settled last is drawn: its cut face with the surface clipped at it.
//
// On the surface and the cut face: the edges (the surface's, those of the walls inside while their
// tag is drawn, and the cut's, faded as the slice's), the walls of the tags drawn (their faces
// tinted, their cut outlined on the cut face; lines3d.ts).
// A pick draws the frame's surface and cut face again into a depth and an id of one pixel, reads
// them back and unprojects: the point on the surface, or exactly on the plane on the cut face.
import { colormaps, type ColormapName } from '../gpu/colormap'
import {
  canvasFormat,
  configure,
  releaseDevice,
  SAMPLES,
  shareDevice,
  watchSize,
  WebGPUUnavailableError,
} from '../gpu/device'
import { FrameLoop, type FrameRequest } from '../gpu/frame-loop'
import { hasTag } from '../gpu/geometry'
import type { ValueKind } from '../gpu/renderer'
import { SLICE_EDGE_STYLE, tagColour, tagNamesOf, tagStyles } from '../gpu/style'
import {
  releaseSlicer,
  samePlane,
  shareSlicer,
  sliceInputs,
  type GpuSliceColours,
  type GpuSlicer,
} from '../slice/gpu-slice'
import { box3, defaultSlice, pictureSign, type Box3, type SlicePlane } from '../slice/plane'
import { planeRule } from '../slice/slice'
import type { Mesh } from '../source/types'
import { SURFACE_TAGS, type Surface } from './boundary'
import { Line3dPass, type Line3dFrame, type Line3dLayer } from './lines3d'
import {
  defaultOrbit,
  eye,
  FOV_Y,
  invertMatrix,
  projMatrix,
  unproject,
  viewMatrix,
  type Orbit,
  type Vec3,
} from './orbit'
import { findSurface, releaseSurface, shareSurface, type GpuSurface } from './shared-surface'
import {
  DEPTH_FORMAT,
  PICK_FORMAT,
  PICKED,
  PICKS_PER_FRAME,
  SurfacePass,
  type SurfaceFrame,
} from './surface-pass'

/** The modes of the 3D view. */
export type Mode3d = 'cutaway' | 'iso' | 'volume'

/** The clip by the slice's plane: on or off, and which side it removes. */
export interface Clip {
  on: boolean
  /** false: the side above the position along the axis is removed; true: the side below. */
  flip: boolean
}

export type Renderer3dEvent = 'lost' | 'restored' | 'resize' | 'sliced' | 'notice'

export interface Renderer3d {
  /**
   * The mesh to draw (3D); drops the values, keeps the colormap, edges and tags; the clip plane
   * at mid-height on z and the default camera. Resolves once its surface is found (on a worker,
   * shared with the other renderers of the mesh) and uploaded, or once a later `setMesh` took its
   * place (its worker then ends, unless another renderer waits for it).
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
  /**
   * Whether the edges are drawn: the surface's triangles' and the cut's, faded where they get
   * small on the screen as the 2D slice's (style.ts `SLICE_EDGE_STYLE`).
   */
  setEdges(on: boolean): void
  /**
   * The tags drawn (names of `mesh.tags` and `mesh.facets`): the faces of a facet tag tinted in
   * its colour (style.ts `tagColour`, `WALL_TINT`), its cut outlined on the cut face as the 2D
   * slice outlines it. A facet tag's faces inside the mesh are drawn only while it is. The tags
   * of the cells are not drawn in 3D; nor are the faces of the facet tags past the first
   * `SURFACE_TAGS` of the mesh (their cuts are), which `notice()` then says.
   */
  setTags(names: readonly string[]): void
  /**
   * What the view should tell the user about the picture, or '' (the viewer shows it in its
   * notice line); `notice` events tell when it changed.
   */
  notice(): string
  /**
   * The point (um) drawn under the canvas point `px` (CSS px), read from the GPU in a frame of
   * the state now: on the surface, or exactly on the plane on the cut face; undefined on the page
   * or outside the canvas. Waits for the restore of a lost device, as `draw()`.
   */
  pick(px: [number, number]): Promise<Vec3 | undefined>
  /**
   * `pick`, with the orbit of the frame which read it (a move between the call and the frame
   * reads the pixel of the newer picture); undefined outside the canvas or after `destroy()`.
   */
  pickSeen(px: [number, number]): Promise<Seen | undefined>
  /**
   * Draws on the next animation frame (calls coalesce); resolves once the GPU has done it. While
   * the device is lost it waits for the restore; when the device cannot be restored, it rejects
   * (and so do the draws after). After `destroy()` it resolves at once without drawing.
   */
  draw(): Promise<void>
  /**
   * `lost`: the device is gone and nothing is drawn; `restored`: it is back and drawn again;
   * `resize`: the canvas's size changed; `sliced`: with the clip on, the slice of the clip plane
   * settled at a plane other than the one told last (by value), before its frame is drawn. With
   * the clip off nothing is sliced and nothing told. `notice`: `notice()` changed.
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
    renderer.start(device)
    await renderer.watch(canvas)
  } catch (error) {
    renderer.destroy()
    throw error
  }
  return renderer
}

/** The frames whose times `stats` keeps, the newest. */
const FRAME_TIMES = 256

/**
 * What the 3D renderers of the page did, for the tests and the timing gates: the frames drawn to
 * a canvas, the picks read of points in a canvas (a pick of the picture on the screen draws no
 * frame), and the times of the newest frames drawn to a canvas, ms from the start of the frame's
 * work (its animation frame) to the GPU having done it.
 */
const stats = { frames: 0, picks: 0, timed: 0, frameMs: [] as number[] }

/**
 * `stats`, as they are now: `timed` counts the frames whose times were taken, of which `frameMs`
 * holds the newest.
 */
export function renderer3dStats(): {
  frames: number
  picks: number
  timed: number
  frameMs: number[]
} {
  return { ...stats, frameMs: [...stats.frameMs] }
}

/** A frame drawn to a canvas took `ms`. */
function timed(ms: number): void {
  stats.timed++
  stats.frameMs.push(ms)
  if (stats.frameMs.length > FRAME_TIMES) stats.frameMs.shift()
}

/** What a pick read: the point (none: the page there), and the orbit of its frame. */
export interface Seen {
  point: Vec3 | undefined
  orbit: Orbit
}

/** A pick: the CSS px of the canvas. */
interface PickJob {
  px: [number, number]
}

/** The bytes of the picks' read-back: their row of the target (8 bytes each), 256 aligned. */
const PICK_ROW_BYTES = Math.ceil((8 * PICKS_PER_FRAME) / 256) * 256

/** What lives on the device: rebuilt from the renderer's state after a loss. */
interface Gpu {
  device: GPUDevice
  pass: SurfacePass
  lines: Line3dPass
  /** The surface of the mesh on the device (shared). */
  surface?: { mesh: Mesh; shared: GpuSurface } | undefined
  /** The multisampled colour and depth of the frames, of the canvas's size. */
  attachments?: { target: GPUTexture; depth: GPUTexture } | undefined
  /**
   * The picks of a frame: a row of `PICKS_PER_FRAME` texels (the depth and id of each), and its
   * depth buffer; the same size whatever the canvas.
   */
  picks: { depth: GPUTexture; target: GPUTexture }
  /**
   * The layers of the lines drawn: the surface's edges, those of the walls inside, the cut's, and
   * the tags' outlines.
   */
  edges?: Line3dLayer | undefined
  innerEdges?: Line3dLayer | undefined
  cutEdges?: Line3dLayer | undefined
  outlines: Map<string, Line3dLayer>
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
  private surface: Surface | undefined
  /** Ends the worker of the surface under way, when a newer mesh takes its place. */
  private finding: AbortController | undefined
  private plane: SlicePlane | undefined
  /** The plane the slice settled on last, told by `sliced`. */
  private settled: SlicePlane | undefined
  private clip: Clip = { on: true, flip: false }
  private camera: Orbit = { target: [0, 0, 0], yaw: 0, pitch: 0, distance: 1 }
  /** The values as the GPU takes them (`sliceInputs`), per vertex or per tetrahedron. */
  private values: { kind: ValueKind; inputs: Float32Array } | undefined
  private colormap: ColormapName = 'viridis'
  private range: [number, number] = [0, 1]
  private opacity = 1
  private edges = false
  private tags: string[] = []
  /** The canvas: CSS px, and its backing store in device px. */
  private size = { width: 1, height: 1, deviceWidth: 1, deviceHeight: 1 }
  private readonly listeners: Record<Renderer3dEvent, Set<() => void>> = {
    lost: new Set(),
    restored: new Set(),
    resize: new Set(),
    sliced: new Set(),
    notice: new Set(),
  }
  /** What `notice()` says. */
  private told = ''
  /** The frames, their draws and picks, and the restore of a lost device. */
  private readonly loop = new FrameLoop<PickJob, Seen>({
    build: (device) => {
      this.build(device)
    },
    render: () => {
      this.render()
    },
    lost: () => {
      // the surface shared on the lost device: this renderer's share ends (its buffers are gone)
      if (this.gpu) dropSurface(this.gpu)
      this.gpu = undefined
      this.emit('lost')
    },
    restored: () => {
      this.emit('restored')
    },
  })
  private unwatch: (() => void) | undefined

  constructor(private readonly context: GPUCanvasContext) {}

  private get destroyed(): boolean {
    return this.loop.destroyed
  }

  async setMesh(mesh: Mesh): Promise<void> {
    if (mesh.dimension !== 3) throw new Error('the 3D view draws a mesh of tetrahedra')
    const box = box3(mesh.vertices)
    this.mesh = mesh
    this.box = box
    this.surface = undefined
    this.plane = defaultSlice(box)
    this.settled = undefined
    this.camera = defaultOrbit(box, this.size.deviceWidth / this.size.deviceHeight)
    this.values = undefined
    this.tags = this.tags.filter((name) => hasTag(mesh, name))
    this.tell()
    if (this.gpu) this.uploadMesh(this.gpu)
    // the surface of an earlier mesh is not wanted any more: its worker ends
    this.finding?.abort()
    const finding = new AbortController()
    this.finding = finding
    let surface: Surface
    try {
      surface = await findSurface(mesh, finding.signal)
    } catch (error) {
      // superseded (or the renderer gone): this mesh is not drawn, which is no failure
      if (finding.signal.aborted || this.mesh !== mesh || this.destroyed) return
      throw error
    }
    if (this.finding === finding) this.finding = undefined
    if (this.mesh !== mesh || this.destroyed) return
    this.surface = surface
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
    // one pass over the values: the copy kept is the one the GPU takes
    this.values = { kind, inputs: sliceInputs(values) }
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
    this.edges = on
    if (this.gpu) this.uploadLines(this.gpu)
  }

  setTags(names: readonly string[]): void {
    const mesh = this.requireMesh()
    for (const name of names) {
      if (!hasTag(mesh, name)) throw new Error(`the mesh has no tag ${name}`)
    }
    this.tags = [...new Set(names)]
    this.tell()
    if (this.gpu) this.uploadLines(this.gpu)
  }

  notice(): string {
    return this.told
  }

  pick(px: [number, number]): Promise<Vec3 | undefined> {
    return this.pickSeen(px).then((seen) => seen?.point)
  }

  pickSeen(px: [number, number]): Promise<Seen | undefined> {
    return this.loop.request({ px: [px[0], px[1]] })
  }

  draw(): Promise<void> {
    return this.loop.draw()
  }

  on(event: Renderer3dEvent, fn: () => void): () => void {
    this.listeners[event].add(fn)
    return () => this.listeners[event].delete(fn)
  }

  destroy(): void {
    if (this.destroyed) return
    this.loop.destroy()
    this.finding?.abort()
    this.unwatch?.()
    const gpu = this.gpu
    this.gpu = undefined
    this.context.unconfigure()
    if (gpu) destroyGpu(gpu)
    // the device itself is the page's: the last renderer to go destroys it
    releaseDevice()
  }

  /** Builds on `device` and watches for its loss (the frame loop restores a lost one). */
  start(device: GPUDevice): void {
    this.loop.start(device)
  }

  /** Builds what lives on `device` from the state. */
  private build(device: GPUDevice): void {
    configure(this.context, device)
    const format = canvasFormat()
    const gpu: Gpu = {
      device,
      pass: new SurfacePass(device, format, SAMPLES),
      lines: new Line3dPass(device, format, SAMPLES),
      picks: pickTargets(device),
      outlines: new Map(),
    }
    gpu.pass.setColormap(colormaps[this.colormap])
    this.gpu = gpu
    this.uploadMesh(gpu)
  }

  /** Follows the canvas size: CSS px, and its backing store in device px. */
  async watch(canvas: HTMLCanvasElement): Promise<void> {
    this.unwatch = await watchSize(canvas, ({ width, height, deviceWidth, deviceHeight }) => {
      this.size = {
        width: Math.max(width, 1),
        height: Math.max(height, 1),
        deviceWidth: Math.max(deviceWidth, 1),
        deviceHeight: Math.max(deviceHeight, 1),
      }
      this.emit('resize')
      void this.draw()
    })
  }

  private requireMesh(): Mesh {
    if (!this.mesh) throw new Error('set a mesh first')
    return this.mesh
  }

  /** The mesh's slicer on the device; the surface, values and lines if there. */
  private uploadMesh(gpu: Gpu): void {
    dropSurface(gpu)
    releaseSlice(gpu)
    const mesh = this.mesh
    if (!mesh) return
    const slicer = shareSlicer(gpu.device, mesh)
    // a plane overtaken by a newer one is drawn while that one is sliced
    const off = slicer.onSettled(() => {
      if (!this.destroyed && this.gpu === gpu) this.loop.schedule()
    })
    // the layers of the lines are made once on the slicer's buffers as they are (`bindCut` makes
    // them again when the buffers grow)
    gpu.slice = { mesh, slicer, colours: slicer.colours(), version: slicer.version, off }
    this.uploadSurface(gpu)
    this.uploadValues(gpu)
  }

  /** The mesh's surface on the device (shared), once found. */
  private uploadSurface(gpu: Gpu): void {
    dropSurface(gpu)
    const { surface, mesh } = this
    const slicer = gpu.slice?.slicer
    if (surface && mesh && slicer) {
      const shared = shareSurface(gpu.device, mesh, surface)
      gpu.surface = { mesh, shared }
      gpu.pass.setSurface({
        positions: slicer.coords,
        triangles: shared.triangles,
        cells: shared.cells,
        tags: shared.tags,
        count: shared.count,
        boundary: shared.boundary,
      })
    }
    this.uploadLines(gpu)
  }

  private uploadValues(gpu: Gpu): void {
    const { values } = this
    const colours = gpu.slice?.colours
    if (values && colours) {
      colours.setInputs(values.kind === 'nodal' ? 'nodal' : 'cells', values.inputs, this.range)
      gpu.pass.setValues(colours.inputs, values.kind === 'element')
    } else {
      gpu.pass.setValues(undefined, false)
    }
    this.bindCut(gpu)
  }

  /** The cut face and its lines on the slicer's buffers (again after they grew). */
  private bindCut(gpu: Gpu): void {
    const slice = gpu.slice
    if (!slice) return
    const { slicer, colours } = slice
    gpu.pass.setCut(
      this.values
        ? {
            positions: slicer.positions,
            triangles: slicer.triangles,
            args: slicer.args,
            values: colours.values,
            perTriangle: this.values.kind === 'element',
          }
        : undefined,
    )
    if (slice.version !== slicer.version) {
      // the layers on the old buffers (the cut's edges, the segments of every cut) go
      gpu.cutEdges?.destroy()
      gpu.cutEdges = undefined
      for (const layer of gpu.outlines.values()) layer.destroy()
      gpu.outlines.clear()
      slice.version = slicer.version
      this.uploadLines(gpu)
    }
  }

  /** The facet tags drawn whose faces the surface knows (bit k: facet tag k of the mesh). */
  private walls(): number {
    const facets = this.mesh?.facets ?? []
    let mask = 0
    for (const name of this.tags) {
      const k = facets.findIndex((tag) => tag.name === name)
      if (k >= 0 && k < SURFACE_TAGS) mask |= 2 ** k
    }
    return mask >>> 0
  }

  /** The walls tinted, and the layers of the lines drawn now; the others are freed. */
  private uploadLines(gpu: Gpu): void {
    const mesh = this.mesh
    const facets = mesh?.facets ?? []
    const names = mesh ? tagNamesOf(mesh) : []
    gpu.pass.setWalls(
      this.walls(),
      facets.map((tag) => tagColour(tag.name, names)),
    )
    const slicer = gpu.slice?.slicer
    const surface = gpu.surface?.shared
    const edges = this.edges && surface && slicer
    if (edges && !gpu.edges) {
      gpu.edges = gpu.lines.layer(
        {
          kind: 'edges',
          positions: slicer.coords,
          edges: surface.edges(),
          triangles: surface.triangles,
        },
        [SLICE_EDGE_STYLE],
      )
      // the walls inside: drawn while their tags are (`Line3dFrame.walls`)
      const inner = surface.innerEdges()
      gpu.innerEdges = inner
        ? gpu.lines.layer(
            {
              kind: 'edges',
              positions: slicer.coords,
              edges: inner,
              triangles: surface.triangles,
              tags: surface.tags,
            },
            [SLICE_EDGE_STYLE],
          )
        : undefined
    } else if (!edges && gpu.edges) {
      gpu.edges.destroy()
      gpu.edges = undefined
      gpu.innerEdges?.destroy()
      gpu.innerEdges = undefined
    }
    if (this.edges && slicer && !gpu.cutEdges) {
      const { positions, args, sizes } = slicer.edges
      gpu.cutEdges = gpu.lines.layer(
        { kind: 'lifted', positions, identity: slicer.identity, args, sizes },
        [SLICE_EDGE_STYLE],
      )
    } else if (!this.edges && gpu.cutEdges) {
      gpu.cutEdges.destroy()
      gpu.cutEdges = undefined
    }
    for (const [name, layer] of gpu.outlines) {
      if (!this.tags.includes(name)) {
        layer.destroy()
        gpu.outlines.delete(name)
      }
    }
    for (const name of this.tags) {
      const outline = slicer?.outline(name)
      if (gpu.outlines.has(name) || !slicer || !outline) continue
      const segments = {
        kind: 'lifted' as const,
        positions: outline.positions,
        identity: slicer.identity,
        args: outline.args,
      }
      gpu.outlines.set(name, gpu.lines.layer(segments, tagStyles(name, names)))
    }
  }

  private render(): void {
    const started = performance.now()
    const gpu = this.gpu
    // lost: the waiting requests are served once the device is back and drawn again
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
            if (!this.destroyed && this.gpu === gpu) this.loop.schedule()
          },
          (error: unknown) => {
            this.loop.sliceFailed(gpu.device, error)
          },
        )
        at = slice.slicer.drawable()
        if (!at) return
        interim = true
      } else {
        at = plane
        if (!samePlane(this.settled, plane)) {
          // settled (by this renderer or another of the mesh): told before it is drawn
          this.settled = { ...plane }
          this.emit('sliced')
        }
      }
    }
    // picks only, of the picture on the screen: no frame drawn to the canvas, which keeps its own
    const picksOnly = !interim && this.loop.onlyJobs()
    // the requests are of the state asked for: an interim frame serves none
    const done = interim ? [] : this.loop.take(PICKS_PER_FRAME)
    const encoder = gpu.device.createCommandEncoder({ label: '3d frame' })
    const centre = slice?.slicer.centre ?? [0, 0, 0]
    if (picksOnly) {
      // the picture on the screen read as it is; but for a slicer which grew since (another
      // renderer of the mesh sliced): its values then gathered and the cut bound to its buffers
      if (slice && at && slice.version !== slice.slicer.version) {
        slice.colours.encode(encoder)
        this.bindCut(gpu)
      }
      const canvas = this.context.canvas
      const frame = this.frameOf(canvas.width, canvas.height, centre, at)
      gpu.pass.prepare(frame.surface)
      const picks = this.encodePicks(gpu, encoder, frame, done)
      gpu.device.queue.submit([encoder.finish()])
      stats.picks += picks?.count ?? 0
      void this.loop.submitted(gpu.device, done, picks?.read())
      return
    }
    if (slice && at) {
      // the values at the slice's points, before the pass which draws them
      slice.colours.encode(encoder)
      if (slice.version !== slice.slicer.version) this.bindCut(gpu)
    }
    const texture = this.context.getCurrentTexture()
    const { target, depth } = attachments(gpu, texture)
    const frame = this.frameOf(texture.width, texture.height, centre, at)
    stats.frames++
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
    // the surface and the lines on it, then the cut face over them, then the cut's lines on it
    gpu.pass.encode(pass, frame.surface)
    gpu.edges?.encode(pass, 0, frame.lines)
    gpu.innerEdges?.encode(pass, 0, frame.lines)
    gpu.pass.encodeCutFace(pass, frame.surface)
    if (at) {
      gpu.cutEdges?.encode(pass, 0, frame.lines)
      const tags = this.tags.flatMap((name) => gpu.outlines.get(name) ?? [])
      const styles = Math.max(0, ...tags.map((layer) => layer.styles))
      for (let index = 0; index < styles; index++) {
        for (const layer of tags) layer.encode(pass, index, frame.lines)
      }
    }
    pass.end()
    const picks = this.encodePicks(gpu, encoder, frame, done)
    stats.picks += picks?.count ?? 0
    gpu.device.queue.submit([encoder.finish()])
    void this.loop.submitted(gpu.device, done, picks?.read()).then((ok) => {
      if (ok) timed(performance.now() - started)
    })
  }

  /**
   * The picks among `done`, drawn at their pixels into the picks' target (the depth and id of
   * what each shows) and copied to a read-back: how many are of points in the canvas (none: no
   * pass), and the read, once the frame is submitted, of the points, one per request (none for a
   * draw).
   */
  private encodePicks(
    gpu: Gpu,
    encoder: GPUCommandEncoder,
    frame: Frame,
    done: FrameRequest<PickJob, Seen>[],
  ): { count: number; read: () => Promise<(Seen | undefined)[]> } | undefined {
    const { width, height } = frame
    /** The texel of the canvas of each request, and its column of the picks' target. */
    const texels: (readonly [number, number])[] = []
    const columns = done.map(({ job }) => {
      if (!job) return -1
      const x = Math.floor((job.px[0] * width) / this.size.width)
      const y = Math.floor((job.px[1] * height) / this.size.height)
      if (x < 0 || x >= width || y < 0 || y >= height) return -1
      return texels.push([x, y]) - 1
    })
    if (texels.length === 0) return undefined
    const { depth, target } = gpu.picks
    const pass = encoder.beginRenderPass({
      label: 'picks',
      colorAttachments: [
        {
          view: target.createView(),
          clearValue: [1, PICKED.none, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    })
    gpu.pass.encodePicks(pass, frame.surface, texels, [width, height])
    pass.end()
    const read = gpu.device.createBuffer({
      label: 'pick read-back',
      size: PICK_ROW_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: read, bytesPerRow: PICK_ROW_BYTES },
      [texels.length, 1],
    )
    return {
      count: texels.length,
      read: () =>
        read.mapAsync(GPUMapMode.READ).then(
          () => {
            const data = new Float32Array(read.getMappedRange())
            const points = columns.map((k, i): Seen | undefined => {
              const texel = texels[k]
              // a draw reads nothing; a pick outside the canvas, the page
              if (!texel) return done[i]?.job ? { point: undefined, orbit: frame.orbit } : undefined
              const [z = 1, id = PICKED.none] = data.subarray(2 * k, 2 * k + 2)
              return { point: this.picked(frame, texel, z, id), orbit: frame.orbit }
            })
            read.destroy()
            return points
          },
          (error: unknown) => {
            read.destroy()
            throw error
          },
        ),
    }
  }

  /** The point of the frame's texel `(x, y)` of depth `z`, on what `id` says it shows. */
  private picked(
    frame: Frame,
    [x, y]: readonly [number, number],
    z: number,
    id: number,
  ): Vec3 | undefined {
    if (id === PICKED.none) return undefined
    const { orbit, aspect, box, width, height, at } = frame
    const ndc = (depth: number): Vec3 => [
      ((x + 0.5) / width) * 2 - 1,
      1 - ((y + 0.5) / height) * 2,
      depth,
    ]
    if (id === PICKED.cut && at) {
      // on the cut face: where the pixel's ray meets the plane, exactly on it
      const near = unproject(orbit, aspect, box, ndc(0))
      const far = unproject(orbit, aspect, box, ndc(1))
      const a = at.axis
      const s = (at.position - near[a]) / (far[a] - near[a])
      const p = [0, 1, 2].map((k) => near[k as 0] + s * (far[k as 0] - near[k as 0])) as Vec3
      p[a] = at.position
      return p
    }
    return unproject(orbit, aspect, box, ndc(z))
  }

  /**
   * The camera, colours, clip and lines of a frame of `width` x `height` device px, clipped at
   * `at`, all relative to the mesh's `centre` on the GPU; and what a pick of it unprojects with
   * (in um of the mesh).
   */
  private frameOf(
    width: number,
    height: number,
    centre: readonly number[],
    at: SlicePlane | undefined,
  ): Frame {
    const c = [centre[0] ?? 0, centre[1] ?? 0, centre[2] ?? 0] as Vec3
    const box = this.box ?? { min: [0, 0, 0], max: [0, 0, 0] }
    const aspect = width / height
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
      const side = this.clip.flip ? -1 : 1
      clip = {
        axis,
        position: position - c[axis],
        side,
        tol: planeRule(box.min[axis], box.max[axis], position).tol,
        sign: pictureSign(axis),
        // the eye on the side the clip removes: the cut face shows
        seen: (eye(this.camera)[axis] - position) * side > 0,
      }
    }
    const proj = projMatrix(o, aspect, local)
    const viewProj = multiply(proj, viewMatrix(o))
    return {
      surface: { viewProj, toEye, opacity: this.opacity, range: this.range, clip },
      lines: {
        viewProj,
        invViewProj: invertMatrix(viewProj),
        eye: e,
        pxPerUm: height / 2 / Math.tan(FOV_Y / 2),
        depthB: proj[14] ?? 0,
        viewport: [width, height],
        dpr: height / this.size.height,
        clip,
        plane: clip,
        walls: this.walls(),
      },
      orbit: this.orbit(),
      aspect,
      box,
      width,
      height,
      at: clip ? at : undefined,
    }
  }

  /** `notice()` of the tags drawn now, told when it changed. */
  private tell(): void {
    const facets = this.mesh?.facets ?? []
    const past = this.tags.filter(
      (name) => facets.findIndex((tag) => tag.name === name) >= SURFACE_TAGS,
    )
    const told =
      past.length === 0
        ? ''
        : `The 3D view tints the walls of the first ${String(SURFACE_TAGS)} facet tags of a ` +
          `mesh only: ${past.join(', ')} ${past.length === 1 ? 'is' : 'are'} outlined on the ` +
          'cut, not tinted.'
    if (told === this.told) return
    this.told = told
    this.emit('notice')
  }

  private emit(event: Renderer3dEvent): void {
    for (const fn of this.listeners[event]) fn()
  }
}

/** What a frame draws with, and what a pick of it unprojects with (um of the mesh). */
interface Frame {
  surface: SurfaceFrame
  lines: Line3dFrame
  orbit: Orbit
  aspect: number
  box: Box3
  /** The frame's texture, device px. */
  width: number
  height: number
  /** The clip plane drawn, with its cut face. */
  at: SlicePlane | undefined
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

/** The targets of the picks of a frame (`Gpu.picks`). */
function pickTargets(device: GPUDevice): Gpu['picks'] {
  const make = (label: string, format: GPUTextureFormat, usage: number) =>
    device.createTexture({ label, size: [PICKS_PER_FRAME, 1], format, usage })
  const target = GPUTextureUsage.RENDER_ATTACHMENT
  return {
    depth: make('picks depth', DEPTH_FORMAT, target),
    target: make('picks', PICK_FORMAT, target | GPUTextureUsage.COPY_SRC),
  }
}

/** Frees the lines on the surface and the renderer's share of it. */
function dropSurface(gpu: Gpu): void {
  gpu.pass.setSurface(undefined)
  gpu.edges?.destroy()
  gpu.edges = undefined
  gpu.innerEdges?.destroy()
  gpu.innerEdges = undefined
  if (gpu.surface) releaseSurface(gpu.device, gpu.surface.mesh)
  gpu.surface = undefined
}

/** Frees the renderer's colours of the slice, the lines on it and its share of the slicer. */
function releaseSlice(gpu: Gpu): void {
  const slice = gpu.slice
  gpu.cutEdges?.destroy()
  gpu.cutEdges = undefined
  for (const layer of gpu.outlines.values()) layer.destroy()
  gpu.outlines.clear()
  if (!slice) return
  gpu.slice = undefined
  gpu.pass.setCut(undefined)
  gpu.pass.setValues(undefined, false)
  slice.off()
  slice.colours.destroy()
  releaseSlicer(gpu.device, slice.mesh)
}

/** Frees what the renderer put on the device (the device itself is shared). */
function destroyGpu(gpu: Gpu): void {
  dropSurface(gpu)
  releaseSlice(gpu)
  gpu.attachments?.target.destroy()
  gpu.attachments?.depth.destroy()
  gpu.picks.depth.destroy()
  gpu.picks.target.destroy()
  gpu.lines.destroy()
  gpu.pass.destroy()
}
