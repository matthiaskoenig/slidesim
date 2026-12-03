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
//
// The iso mode (`setMode('iso')`) draws the iso-surfaces of the values at the levels of `setIso`
// (iso-pass.ts, marching tetrahedra on the GPU, over the slicer's tetrahedra): opaque, each in its
// level's colour times the light (iso-draw.ts), under the boundary surface drawn after them as a
// see-through shell (the opacity), without the cut face; the clip cuts both. Cell values are
// averaged to the vertices first (average-pass.ts, by the mesh's table, made on a worker once and
// shared by the renderers of the mesh as the slicer is). A frame of the iso mode is drawn once
// the extraction of its values and levels has settled; while the table is made, frames without
// the iso-surfaces are drawn in its place (they serve no `draw()`). Its picks land on what the
// pixel shows: an iso-surface seen through the shell, else the shell. An extraction or a table
// which fails leaves the iso-surfaces out, and `notices()` says why.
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
import { GpuVertexAverage, releaseVertexTable, shareVertexTable } from './average-pass'
import { SURFACE_TAGS, type Surface } from './boundary'
import { IsoDrawPass, type IsoFrame } from './iso-draw'
import { IsoPass, MAX_LEVELS } from './iso-pass'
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
  /**
   * The opacity of the coloured surface and cut face, 0 to 1; in the iso mode, of the boundary
   * surface over the iso-surfaces.
   */
  setOpacity(opacity: number): void
  /**
   * The mode: `cutaway` (the surface and the cut face) or `iso` (the iso-surfaces of `setIso`
   * under the surface seen through); call `draw()` after.
   */
  setMode(mode: Mode3d): void
  /**
   * The levels of the iso-surfaces, in the values' units (at most `MAX_LEVELS`; none: no
   * iso-surface), each coloured by its place in the colormap's range; call `draw()` after. Cell
   * values are averaged to the vertices for them.
   */
  setIso(levels: readonly number[]): void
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
   * `SURFACE_TAGS` of the mesh (their cuts are), which `notices()` then says.
   */
  setTags(names: readonly string[]): void
  /**
   * What the view should tell the user about the picture, a sentence each (the viewer shows them
   * in its notice line); none: nothing. `notice` events tell when they changed.
   */
  notices(): readonly string[]
  /**
   * The triangles of the iso-surfaces drawn now: in the iso mode, once its extraction settled and
   * of values; else undefined.
   */
  isoTriangles(): number | undefined
  /**
   * The span of the field the iso-surfaces are of, of the values now: the lowest and the highest
   * of the nodal values, or of the average at the vertices of cell values (read back from the
   * GPU); none without values, or (cell values) before their first average. Found once per
   * values set (and average of them), the same promise for each call after.
   */
  isoSpan(): Promise<[number, number] | undefined>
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
   * the clip off nothing is sliced and nothing told. `notice`: `notices()` changed.
   */
  on(event: Renderer3dEvent, fn: () => void): () => void
  /** Frees the device; the renderer draws no more. */
  destroy(): void
}

/** What the tests may set of a renderer: the most triangles of its iso-surfaces. */
export interface Renderer3dOptions {
  maxIsoTriangles?: number
}

/**
 * A 3D renderer of `canvas`, on the device the renderers of the page share; rejects with
 * `WebGPUUnavailableError` without WebGPU.
 */
export async function createRenderer3d(
  canvas: HTMLCanvasElement,
  options: Renderer3dOptions = {},
): Promise<Renderer3d> {
  const device = await shareDevice()
  const context = canvas.getContext('webgpu')
  if (!context) {
    releaseDevice()
    throw new WebGPUUnavailableError('the canvas has no webgpu context')
  }
  const renderer = new WebGPURenderer3d(context, options)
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
/** A value as the GPU takes it below which is missing (slice.wgsl and average.wgsl). */
const MISSING_BELOW = -1e37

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

/** The bytes of a row of the picks' read-back: a row of the target (8 bytes each), 256 aligned. */
const PICK_ROW_BYTES = Math.ceil((8 * PICKS_PER_FRAME) / 256) * 256
/**
 * The rows of the picks' target: what each picked pixel shows nearest, and the iso-surfaces alone
 * (what a pixel shows through the see-through surface of the iso mode).
 */
const PICK_ROWS = 2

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
  /**
   * The iso mode's passes: the extraction and its draw, the average of cell values to the
   * vertices; the extractions asked for and the last settled of them (by count), and whether
   * there is nothing to draw (no values).
   */
  iso?:
    | {
        pass: IsoPass
        draw: IsoDrawPass
        average?: GpuVertexAverage | undefined
        /** The mesh whose table of the average this holds a share of (asked for once). */
        tabled?: Mesh | undefined
        /** The extraction asked for last waits for that table: frames are drawn without it. */
        tabling?: boolean
        asked: number
        settled: number
        empty: boolean
      }
    | undefined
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

/** The values as the GPU takes them (`sliceInputs`), per vertex or per tetrahedron. */
interface Values {
  kind: ValueKind
  inputs: Float32Array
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
  private values: Values | undefined
  private mode: Mode3d = 'cutaway'
  /** The levels of the iso-surfaces, in the values' units. */
  private iso: number[] = []
  /** The extraction settled last asked for more triangles than the device holds. */
  private isoTruncated = false
  /** Why the iso-surfaces could not be drawn (an extraction or the average's table failed). */
  private isoFailure = ''
  /**
   * The span `isoSpan` gave last, of those values and (cell values) that average of them: read
   * once per values, not per frame.
   */
  private spanOf:
    | {
        values: Values
        average: GpuVertexAverage | undefined
        span: Promise<[number, number] | undefined>
      }
    | undefined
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
  /** What `notices()` says. */
  private told: string[] = []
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

  constructor(
    private readonly context: GPUCanvasContext,
    private readonly options: Renderer3dOptions = {},
  ) {}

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
    this.isoTruncated = false
    this.isoFailure = ''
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
    if (newMap) {
      this.gpu.pass.setColormap(colormaps[name])
      this.gpu.iso?.draw.setColormap(colormaps[name])
    }
    // the surface takes the range as a uniform; the cut face gathers its values in it
    if (newRange) this.gpu.slice?.colours.setRange(this.range)
  }

  setOpacity(opacity: number): void {
    this.opacity = Math.min(Math.max(opacity, 0), 1)
  }

  setMode(mode: Mode3d): void {
    if (mode === this.mode) return
    if (mode === 'volume') throw new Error('the volume mode is not drawn yet')
    this.mode = mode
    this.isoTruncated = false
    this.isoFailure = ''
    this.tell()
    if (this.gpu) this.uploadIso(this.gpu)
  }

  setIso(levels: readonly number[]): void {
    if (levels.length > MAX_LEVELS) {
      throw new Error(`${String(levels.length)} iso levels, at most ${String(MAX_LEVELS)}`)
    }
    if (!levels.every(Number.isFinite)) {
      throw new Error(`iso levels are finite numbers, not ${String(levels)}`)
    }
    if (levels.length === this.iso.length && levels.every((v, k) => v === this.iso[k])) return
    this.iso = [...levels]
    if (this.gpu) this.extractIso(this.gpu)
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

  notices(): readonly string[] {
    return [...this.told]
  }

  isoTriangles(): number | undefined {
    const iso = this.gpu?.iso
    if (this.mode !== 'iso' || !iso || iso.empty || iso.settled !== iso.asked) return undefined
    return iso.pass.triangles
  }

  isoSpan(): Promise<[number, number] | undefined> {
    const values = this.values
    if (!values) return Promise.resolve(undefined)
    // of cell values: of their average on the device now (another after a lost device), which
    // the extraction of these values, asked for when they were set, wrote
    const average = values.kind === 'element' ? this.gpu?.iso?.average : undefined
    if (values.kind === 'element' && !average) return Promise.resolve(undefined)
    const last = this.spanOf
    if (last?.values === values && last.average === average) return last.span
    const span = average ? average.readSpan() : Promise.resolve(nodalSpan(values.inputs))
    this.spanOf = { values, average, span }
    // a failed read (the device lost meanwhile) is read again
    span.catch(() => {
      if (this.spanOf?.span === span) this.spanOf = undefined
    })
    return span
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
    this.uploadIso(gpu)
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
    this.extractIso(gpu)
  }

  /**
   * The passes of the iso mode on the device, and an extraction of the values and levels now;
   * freed in another mode.
   */
  private uploadIso(gpu: Gpu): void {
    const slicer = gpu.slice?.slicer
    if (this.mode !== 'iso' || !slicer) {
      releaseIso(gpu)
      return
    }
    if (!gpu.iso) {
      const draw = new IsoDrawPass(gpu.device, canvasFormat(), SAMPLES)
      draw.setColormap(colormaps[this.colormap])
      const { maxIsoTriangles } = this.options
      const pass = new IsoPass(
        gpu.device,
        slicer,
        maxIsoTriangles === undefined ? {} : { maxTriangles: maxIsoTriangles },
      )
      gpu.iso = { pass, draw, asked: 0, settled: 0, empty: true }
    }
    this.extractIso(gpu)
  }

  /**
   * Extracts the iso-surfaces of the values and levels now (in the iso mode): cell values
   * averaged to the vertices first, once the mesh's table is on the device. The frames wait for
   * it to settle, but not for the table.
   */
  private extractIso(gpu: Gpu): void {
    const iso = gpu.iso
    if (!iso) return
    const key = ++iso.asked
    iso.tabling = false
    const inputs = gpu.slice?.colours.inputs
    const values = this.values
    if (!values || !inputs) {
      // nothing to draw
      settleEmpty(iso)
      return
    }
    let nodal = inputs
    if (values.kind === 'element') {
      if (!iso.average) {
        // extracted again once the table is there; the frames meanwhile are drawn without them
        iso.tabling = true
        this.shareTable(gpu, iso)
        return
      }
      iso.average.average(inputs)
      nodal = iso.average.nodal
    }
    iso.empty = false
    iso.pass.extract(nodal, this.iso).then(
      () => {
        if (this.destroyed || this.gpu !== gpu || gpu.iso !== iso) return
        iso.settled = Math.max(iso.settled, key)
        if (iso.settled === iso.asked) {
          this.isoTruncated = iso.pass.truncated
          this.isoFailure = ''
          this.tell()
        }
        this.loop.schedule()
      },
      (error: unknown) => {
        this.isoFailed(gpu, iso, error)
      },
    )
  }

  /**
   * The iso-surfaces of `iso` could not be made (`error`): the frames go on without them, and
   * `notices()` says why. On a lost device the restore makes them again.
   */
  private isoFailed(gpu: Gpu, iso: NonNullable<Gpu['iso']>, error: unknown): void {
    if (this.destroyed || this.gpu !== gpu || gpu.iso !== iso) return
    settleEmpty(iso)
    this.isoFailure = error instanceof Error ? error.message : String(error)
    this.tell()
    this.loop.schedule()
  }

  /**
   * A share of the table of the mesh's vertex average on the device (made on a worker the first
   * time), for `iso`; the iso-surfaces extracted again once it is there.
   */
  private shareTable(gpu: Gpu, iso: NonNullable<Gpu['iso']>): void {
    const mesh = gpu.slice?.mesh
    if (!mesh || iso.tabled) return
    iso.tabled = mesh
    shareVertexTable(gpu.device, mesh).then(
      (table) => {
        // released with the iso passes, which are gone or of another mesh
        if (this.destroyed || this.gpu !== gpu || gpu.iso !== iso) return
        iso.average = new GpuVertexAverage(gpu.device, table)
        this.extractIso(gpu)
      },
      (error: unknown) => {
        if (this.destroyed || this.gpu !== gpu || gpu.iso !== iso) return
        // the frames go on without the iso-surfaces; another extraction asks again
        iso.tabled = undefined
        iso.tabling = false
        releaseVertexTable(gpu.device, mesh)
        this.isoFailed(gpu, iso, error)
      },
    )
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
    const iso = this.mode === 'iso'
    if (iso) {
      // the frame of the iso mode waits for its extraction to settle (the extraction writes the
      // buffer the frame draws), but not for the table of the average of cell values (made on a
      // worker): an interim frame without the iso-surfaces then; the clip needs no slice
      const pending = gpu.iso && gpu.iso.settled < gpu.iso.asked
      if (pending && !gpu.iso?.tabling) return
      interim = !!pending
      at = this.clip.on ? plane : undefined
    } else if (slice && plane && this.clip.on) {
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
      if (!iso && slice && at && slice.version !== slice.slicer.version) {
        slice.colours.encode(encoder)
        this.bindCut(gpu)
      }
      const canvas = this.context.canvas
      const frame = this.frameOf(canvas.width, canvas.height, centre, at)
      gpu.pass.prepare(frame.surface)
      this.isoShown(gpu)?.draw.prepare(frame.iso)
      const picks = this.encodePicks(gpu, encoder, frame, done)
      gpu.device.queue.submit([encoder.finish()])
      stats.picks += picks?.count ?? 0
      void this.loop.submitted(gpu.device, done, picks?.read())
      return
    }
    if (!iso && slice && at) {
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
    const isoShown = this.isoShown(gpu)
    if (isoShown) {
      // the iso-surfaces, opaque, then the surface over them, see-through (no cut face then)
      isoShown.draw.prepare(frame.iso)
      isoShown.draw.encode(pass, isoShown.pass)
    }
    // the surface and the lines on it, then the cut face over them, then the cut's lines on it
    gpu.pass.encode(pass, frame.surface)
    gpu.edges?.encode(pass, 0, frame.lines)
    gpu.innerEdges?.encode(pass, 0, frame.lines)
    gpu.pass.encodeCutFace(pass, frame.surface)
    if (at && !iso) {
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
    const isoShown = this.isoShown(gpu)
    if (isoShown) {
      // nearest among the surface's, and alone in the second row
      for (const row of [0, 1]) {
        isoShown.draw.encodePicks(pass, isoShown.pass, texels, [width, height], row)
      }
    }
    pass.end()
    const read = gpu.device.createBuffer({
      label: 'pick read-back',
      size: PICK_ROWS * PICK_ROW_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: read, bytesPerRow: PICK_ROW_BYTES, rowsPerImage: PICK_ROWS },
      [texels.length, PICK_ROWS],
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
              // an iso-surface seen through the surface: what the pixel shows
              const row = PICK_ROW_BYTES / 4 + 2 * k
              const [isoZ = 1, isoId = PICKED.none] = data.subarray(row, row + 2)
              const through = isoShown && frame.surface.opacity < 1 && isoId === PICKED.iso
              const [zSeen, idSeen] = through ? [isoZ, isoId] : [z, id]
              return { point: this.picked(frame, texel, zSeen, idSeen), orbit: frame.orbit }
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
    const shell = this.mode === 'iso'
    return {
      surface: { viewProj, toEye, opacity: this.opacity, range: this.range, clip, shell },
      iso: { viewProj, toEye, clip, levels: this.isoPlaces() },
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

  /** The iso-surfaces a frame draws now: in the iso mode, settled, of values. */
  private isoShown(gpu: Gpu): NonNullable<Gpu['iso']> | undefined {
    const iso = gpu.iso
    return this.mode === 'iso' && iso && !iso.empty && iso.settled === iso.asked ? iso : undefined
  }

  /**
   * The place of each level of the extraction settled in the colour range, 0 to 1, as the
   * surface's shader normalises a value (a range of no width puts its value in the middle).
   */
  private isoPlaces(): number[] {
    const levels = this.gpu?.iso?.pass.levels ?? []
    const [lo, hi] = this.range
    const width = hi - lo
    return levels.map((v) => {
      if (width === 0) return v > lo ? 1 : v < lo ? 0 : 0.5
      return Math.min(Math.max((v - lo) / width, 0), 1)
    })
  }

  /** `notices()` of the tags drawn now and of the iso-surfaces, told when they changed. */
  private tell(): void {
    const facets = this.mesh?.facets ?? []
    const past = this.tags.filter(
      (name) => facets.findIndex((tag) => tag.name === name) >= SURFACE_TAGS,
    )
    const tags =
      past.length === 0
        ? ''
        : `The 3D view tints the walls of the first ${String(SURFACE_TAGS)} facet tags of a ` +
          `mesh only: ${past.join(', ')} ${past.length === 1 ? 'is' : 'are'} outlined on the ` +
          'cut, not tinted.'
    const limit = this.gpu?.iso?.pass.limit ?? 0
    const iso =
      this.mode === 'iso' && this.isoTruncated
        ? 'The iso-surface is incomplete: it has more triangles than the graphics device holds ' +
          `(${limit.toLocaleString('en')}); those past them are not drawn.`
        : ''
    const failed =
      this.mode === 'iso' && this.isoFailure
        ? `The iso-surfaces could not be drawn (${this.isoFailure}).`
        : ''
    const told = [tags, iso, failed].filter(Boolean)
    if (told.join('\n') === this.told.join('\n')) return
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
  iso: IsoFrame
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
    device.createTexture({ label, size: [PICKS_PER_FRAME, PICK_ROWS], format, usage })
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

/** The iso-surfaces asked for settled as none: the frames waiting for them are drawn. */
function settleEmpty(iso: NonNullable<Gpu['iso']>): void {
  iso.empty = true
  iso.settled = iso.asked
}

/** The lowest and the highest of the nodal `inputs` not missing; none when all are. */
function nodalSpan(inputs: Float32Array): [number, number] | undefined {
  let [lo, hi] = [Infinity, -Infinity]
  for (const v of inputs) {
    if (v < MISSING_BELOW || !Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return lo <= hi ? [lo, hi] : undefined
}

/** Frees the passes of the iso mode. */
function releaseIso(gpu: Gpu): void {
  const iso = gpu.iso
  if (!iso) return
  gpu.iso = undefined
  iso.pass.destroy()
  iso.draw.destroy()
  iso.average?.destroy()
  if (iso.tabled) releaseVertexTable(gpu.device, iso.tabled)
}

/** Frees the renderer's colours of the slice, the lines on it and its share of the slicer. */
function releaseSlice(gpu: Gpu): void {
  // the iso-surfaces are of the slicer's tetrahedra
  releaseIso(gpu)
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
