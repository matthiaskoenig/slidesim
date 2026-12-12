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
//
// The volume mode (`setMode('volume')`) draws the values as a see-through cloud: they are
// resampled into a 3D texture over the mesh's box (volume-pass.ts, on a grid of voxels shared by
// the panels of the mesh in the mode: shared-volume.ts), which is ray marched per pixel
// (volume-draw.ts), clipped by the plane, its density scaled by `setOpacity`; while the view
// moves at half the resolution, at rest in full, the cloud at rest kept until what it shows
// changes (a line shown or hidden draws it again unmarched). The cloud at rest is marched in
// bands, a frame each which draws nothing to the canvas, the picture of the view's last move kept
// on it until the last band: a move meanwhile is drawn after the band in work, not after the
// whole march. Cell values are averaged to the vertices first, as for the iso-surfaces. The
// boundary surface and the cut face are drawn into the depth buffer alone, not seen: the cloud is
// the picture, and a surface over it would tint every pixel of it; the boundary's feature edges
// and the walls' cuts outline it, faint, hidden behind them. A frame of the volume mode is drawn
// once the resampling of its values has settled (and, with the clip on, the slice of its plane:
// the cut face is still picked); a grid the GPU refuses is told in `notices()`, the frames drawn
// without the cloud. Its picks land where the cloud of the pixel reaches half its opacity, else
// (a thin cloud, or none) where the pixel's ray enters the mesh's kept part: the boundary, or the
// cut face.
//
// The vessel trees of a result (`setVessels`, tubes.ts) are drawn in every mode as lit tubes cut
// by the mesh's box and the clip: before the tissue, which a see-through tissue blends over;
// their caps on the clip plane again over the cut face; in the volume mode the cloud's rays end
// at them. A pick of a tube reads its point and its segment (`Seen.vessel`).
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
import {
  faintTagStyles,
  SLICE_EDGE_STYLE,
  tagColour,
  tagNamesOf,
  tagStyles,
  VOLUME_EDGE_STYLE,
} from '../gpu/style'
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
import type { Flow, Mesh, Vessels } from '../source/types'
import { ArrowLayer, type ArrowsShown } from './arrow-layer'
import { meanShadow } from './arrows'
import { GpuVertexAverage, releaseVertexTable, shareVertexTable } from './average-pass'
import { SURFACE_TAGS, type Surface } from './boundary'
import { contourLevels } from '../flow/pressure-levels'
import { PressureLines, type PressureField } from './contour-pass'
import { DEFAULT_INK } from './contours'
import { IsoDrawPass, type IsoFrame } from './iso-draw'
import { IsoPass, MAX_LEVELS } from './iso-pass'
import { Line3dPass, type Line3dFrame, type Line3dLayer } from './lines3d'
import {
  defaultOrbit,
  eye,
  FOV_Y,
  invertMatrix,
  projMatrix,
  sameOrbit,
  unproject,
  viewMatrix,
  type Orbit,
  type Vec3,
} from './orbit'
import { findSurface, releaseSurface, shareSurface, type GpuSurface } from './shared-surface'
import { joinVolume } from './shared-volume'
import {
  DEPTH_FORMAT,
  PICK_FORMAT,
  PICKED,
  PICKS_PER_FRAME,
  SurfacePass,
  type SurfaceFrame,
} from './surface-pass'
import { seenVessel, TubePass, VesselState, type TubeFrame, type VesselHit } from './tubes'
import { VolumeDrawPass, type VolumeFrame } from './volume-draw'
import { VolumePass, type VolumeGrid } from './volume-pass'
import { logRatio, normaliser } from '../ui/range'

/** The modes of the 3D view. */
export type Mode3d = 'cutaway' | 'iso' | 'volume'

/** The clip by the slice's plane: on or off, and which side it removes. */
export interface Clip {
  on: boolean
  /** false: the side above the position along the axis is removed; true: the side below. */
  flip: boolean
}

export type Renderer3dEvent = 'lost' | 'restored' | 'resize' | 'sliced' | 'notice' | 'arrows'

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
  /**
   * The colormap, the range of values its ends stand for (values outside are clamped), and its
   * scale: log (`log`, where the range is above 0: range.ts `logApplies`) or linear.
   */
  setColormap(name: ColormapName, range: readonly [number, number], log: boolean): void
  /**
   * The opacity of the coloured surface and cut face, 0 to 1; in the iso mode, of the boundary
   * surface over the iso-surfaces; in the volume mode, the scale of the cloud's opacity.
   */
  setOpacity(opacity: number): void
  /**
   * The mode: `cutaway` (the surface and the cut face), `iso` (the iso-surfaces of `setIso`
   * under the surface seen through) or `volume` (the values as a see-through cloud); call
   * `draw()` after.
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
   * The run's steady perfusion of the mesh, or none: its pressure per vertex (Pa) is what the
   * pressure lines show, its velocity per tetrahedron (`[N, 3]` um/s) what the flow arrows show.
   * `setMesh` drops it.
   */
  setFlow(flow: Flow | undefined): void
  /**
   * Whether the pressure lines are drawn (contour-pass.ts): on the boundary surface and on the
   * cut face, in every mode (faint over the volume's cloud), of the pressure of `setFlow` at its
   * levels (flow/pressure-levels.ts `contourLevels`).
   */
  setPressureLines(on: boolean): void
  /** The page's ink (its text colour, 0 to 1), which lines drawn faint over the volume take. */
  setInk(ink: readonly [number, number, number]): void
  /**
   * The flow arrows on or off (gpu3d/arrows.ts): on the cut face in the cutaway mode with the
   * clip on, in the volume in the volume and the iso mode (over the cloud, inside the see-through
   * boundary); none in the cutaway without its clip, which `notices()` then says. Found on a
   * worker when the clip's plane or the layout change, never for a turn or a zoom (another prefix
   * of them is drawn: those at least 24 px apart). A frame drawn before those of its state are
   * found serves no `draw()`.
   */
  setFlowArrows(on: boolean): void
  /** The opacity of the flow arrows, 0 to 1. */
  setArrowOpacity(opacity: number): void
  /** What the last frame drew of the flow arrows; none: off, or no flow. */
  arrowsDrawn(): ArrowsShown | undefined
  /**
   * The vessel trees of the result, drawn as tubes (tubes.ts) of the trees `setTrees` names (all,
   * until it is called), clipped to the mesh's box; none: no tubes. Call `draw()` after.
   */
  setVessels(vessels: Vessels | undefined): void
  /** The whole trees (on), or cut by the mesh's box (off, the default); call `draw()` after. */
  setWholeTrees(on: boolean): void
  /** The trees whose tubes are drawn, by name (`A`); a name the vessels have not is none. */
  setTrees(names: readonly string[]): void
  /** The tubes' opacity, 0 to 1 (1: opaque, the default). */
  setVesselOpacity(opacity: number): void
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
   * The span of the field the iso-surfaces or the volume are of, of the values now: the lowest
   * and the highest of the nodal values, or of the average at the vertices of cell values (read
   * back from the GPU); none without values, or (cell values) before their first average. Found
   * once per values set (and average of them), the same promise for each call after.
   */
  fieldSpan(): Promise<[number, number] | undefined>
  /**
   * The point (um) drawn under the canvas point `px` (CSS px), read from the GPU in a frame of
   * the state now: on the surface, or exactly on the plane on the cut face; in the volume mode
   * where the pixel's cloud reaches half its opacity, else on the surface or the cut face where
   * its ray enters the mesh; undefined on the page or outside the canvas. Waits for the restore
   * of a lost device, as `draw()`.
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
   * the clip off nothing is sliced and nothing told. `notice`: `notices()` changed. `arrows`:
   * flow arrows asked for were found (the next frame draws them).
   */
  on(event: Renderer3dEvent, fn: () => void): () => void
  /** Frees the device; the renderer draws no more. */
  destroy(): void
}

/**
 * What the tests may set of a renderer: the most triangles of its iso-surfaces, and the GPU
 * memory of the volume (resample.ts `VOLUME_BUDGET`, else: a smaller one is a coarser grid).
 */
export interface Renderer3dOptions {
  maxIsoTriangles?: number
  volumeBudget?: number
  /** Every vessel's tube drawn in its box, never a quad (tubes.ts): what the quads must cover. */
  tubeBoxes?: boolean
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

/**
 * How far the vessels' caps on the faces of the tissue are drawn towards the eye, of the mesh's
 * diagonal: so that they win over a face in the same plane, whose depth the rasteriser rounds.
 */
const TUBE_LIFT = 1e-3

/** The frames whose times `stats` keeps, the newest. */
const FRAME_TIMES = 256
/** How long after the last move of a view the volume mode draws its frame at rest, ms. */
const REST_MS = 150
/** A value as the GPU takes it below which is missing (slice.wgsl and average.wgsl). */
const MISSING_BELOW = -1e37

/**
 * What the 3D renderers of the page did, for the tests and the timing gates: the frames drawn to
 * a canvas (`coarse` of them those of a moving view in the volume mode; `marched`, the frames at
 * rest which ray marched their cloud rather than drawing the one kept, in its last band), the
 * frames of the bands of such a march before its last (`bands`: nothing drawn to the canvas),
 * the picks read of points in a canvas (a pick of the picture on the screen draws no frame), and
 * the times of the newest frames drawn to a canvas, ms from the start of the frame's work (its
 * animation frame) to the GPU having done it.
 */
const stats = {
  frames: 0,
  coarse: 0,
  marched: 0,
  bands: 0,
  picks: 0,
  timed: 0,
  frameMs: [] as number[],
}

/**
 * `stats`, as they are now: `timed` counts the frames whose times were taken, of which `frameMs`
 * holds the newest.
 */
export function renderer3dStats(): {
  frames: number
  coarse: number
  marched: number
  bands: number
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

/**
 * What a pick read: the point (none: the page there), and the orbit of its frame; on a vessel's
 * tube, its segment.
 */
export interface Seen {
  point: Vec3 | undefined
  orbit: Orbit
  vessel?: VesselHit | undefined
}

/** A pick: the CSS px of the canvas. */
interface PickJob {
  px: [number, number]
}

/** The bytes of a row of the picks' read-back: a row of the target (8 bytes each), 256 aligned. */
const PICK_ROW_BYTES = Math.ceil((8 * PICKS_PER_FRAME) / 256) * 256
/**
 * The rows of the picks' target: what each picked pixel shows nearest, the iso-surfaces alone
 * (what a pixel shows through the see-through surface of the iso mode), and the vessels alone.
 */
const PICK_ROWS = 3

/** What lives on the device: rebuilt from the renderer's state after a loss. */
interface Gpu {
  device: GPUDevice
  pass: SurfacePass
  lines: Line3dPass
  tubes: TubePass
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
  /** Of the volume mode: the boundary's feature edges, and whether the outlines are faint. */
  features?: Line3dLayer | undefined
  faint?: boolean | undefined
  /** The pressure lines while they are on: of the field, slicer and surface they were made of. */
  pressure?:
    | {
        lines: PressureLines
        field: PressureField
        slicer: GpuSlicer
        surface: GpuSurface | undefined
      }
    | undefined
  /**
   * The iso mode's passes: the extraction and its draw, the average of cell values to the
   * vertices; the extractions asked for and the last settled of them (by count), and whether
   * there is nothing to draw (no values).
   */
  iso?:
    | (Averaging & {
        pass: IsoPass
        draw: IsoDrawPass
        /** The extraction asked for last waits for that table: frames are drawn without it. */
        tabling?: boolean
        asked: number
        settled: number
        empty: boolean
      })
    | undefined
  /**
   * The volume mode's: its draw, its share of the mesh's grid (`leave` ends it), the grid given
   * and this renderer's texture on it, the average of cell values to the vertices; the
   * resamplings asked for and the last settled of them (by count), and whether there is nothing
   * to draw (no values, or no grid to be had); why there is no grid to be had (the GPU's error).
   */
  volume?:
    | (Averaging & {
        draw: VolumeDrawPass
        leave: () => void
        grid?: VolumeGrid | undefined
        pass?: VolumePass | undefined
        asked: number
        settled: number
        empty: boolean
        refused?: string | undefined
      })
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

/** The work of a mode the frames wait for: asked for, settled (by count), nothing to draw. */
interface Work {
  asked: number
  settled: number
  empty: boolean
}

/** The average of a mode's cell values to the vertices, by a share of the mesh's table. */
interface Averaging {
  average?: GpuVertexAverage | undefined
  /** The mesh whose table of the average this holds a share of (asked for once). */
  tabled?: Mesh | undefined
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
   * The span `fieldSpan` gave last, of those values and (cell values) that average of them: read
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
  /** The scale of the colours: hi / lo of the range of a log one, 0 linear (`logRatio`). */
  private logRatio = 0
  private opacity = 1
  /**
   * The view moves (the camera, the opacity, the clip plane or its side changed within
   * `REST_MS`) in the volume mode: its frames are coarse (volume-draw.ts) and serve no request;
   * the frame at rest is drawn once the timer `rest` ends it, and a coarse frame drew the last
   * move (`unseen`: none yet), so that each move is seen at once, also when the animation frame
   * after it comes later than `REST_MS` (a slow device busy with a band of the march at rest).
   */
  private moving = false
  private unseen = false
  private rest: ReturnType<typeof setTimeout> | undefined
  /**
   * The device a band of the cloud at rest is marched on now (volume-draw.ts `march`): no frame at
   * rest until it is done, which asks for the next one.
   */
  private banding: GPUDevice | undefined
  private edges = false
  private tags: string[] = []
  private flow: Flow | undefined
  private pressureLines = false
  private ink: readonly [number, number, number] = DEFAULT_INK
  /** The vessel trees, the trees shown, their opacity, whole or not, and their tubes. */
  private readonly vessels = new VesselState()
  /** The canvas: CSS px, and its backing store in device px. */
  private size = { width: 1, height: 1, deviceWidth: 1, deviceHeight: 1 }
  private readonly listeners: Record<Renderer3dEvent, Set<() => void>> = {
    lost: new Set(),
    restored: new Set(),
    resize: new Set(),
    sliced: new Set(),
    notice: new Set(),
    arrows: new Set(),
  }
  /** What `notices()` says. */
  private told: string[] = []
  /** The flow arrows: found on the mesh's worker, drawn by their pass. */
  private readonly flowArrows = new ArrowLayer(
    () => {
      if (this.destroyed) return
      this.loop.schedule()
      this.emit('arrows')
    },
    (error) => {
      if (this.gpu) this.loop.workFailed(this.gpu.device, error, 'The flow arrows')
    },
  )
  /** The frames, their draws and picks, and the restore of a lost device. */
  private readonly loop = new FrameLoop<PickJob, Seen>({
    build: (device) => {
      this.build(device)
    },
    render: () => {
      this.render()
    },
    lost: () => {
      // the surface and the volume's grid shared on the lost device: this renderer's shares end
      // (their buffers are gone)
      if (this.gpu) {
        dropSurface(this.gpu)
        releaseVolume(this.gpu)
      }
      this.flowArrows.lost()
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
    this.flow = undefined
    this.flowArrows.setMesh(mesh, box)
    this.vessels.setBox(box)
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
    if (!sameOrbit(o, this.camera)) this.moved()
    this.camera = { ...o, target: [...o.target] }
  }

  orbit(): Orbit {
    return { ...this.camera, target: [...this.camera.target] }
  }

  setSlice(plane: SlicePlane): void {
    if (!this.box) throw new Error('set a mesh first')
    // a drag of the plane moves the view: coarse frames of the volume until it rests
    if (!samePlane(this.plane, plane)) this.moved()
    this.plane = { axis: plane.axis, position: plane.position }
  }

  setClip(clip: Clip): void {
    if (clip.on !== this.clip.on || clip.flip !== this.clip.flip) this.moved()
    this.clip = { on: clip.on, flip: clip.flip }
    this.tell()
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

  setColormap(name: ColormapName, range: readonly [number, number], log: boolean): void {
    if (!Number.isFinite(range[0]) || !Number.isFinite(range[1])) {
      throw new Error(`a colormap range is two finite numbers, not ${String(range)}`)
    }
    const newMap = name !== this.colormap
    const newRange = range[0] !== this.range[0] || range[1] !== this.range[1]
    this.colormap = name
    this.range = [range[0], range[1]]
    // the values stay normalised linearly: the shaders take each pixel's place in the log scale
    this.logRatio = logRatio(this.range, log)
    if (!this.gpu) return
    if (newMap) {
      this.gpu.pass.setColormap(colormaps[name])
      this.gpu.iso?.draw.setColormap(colormaps[name])
      this.gpu.volume?.draw.setColormap(colormaps[name])
    }
    // the surface takes the range as a uniform; the cut face gathers its values in it
    if (newRange) this.gpu.slice?.colours.setRange(this.range)
  }

  setOpacity(opacity: number): void {
    const next = Math.min(Math.max(opacity, 0), 1)
    if (next !== this.opacity) this.moved()
    this.opacity = next
  }

  /** The view moved: in the volume mode, coarse frames until `REST_MS` after the last move. */
  private moved(): void {
    if (this.mode !== 'volume') return
    this.moving = true
    this.unseen = true
    clearTimeout(this.rest)
    this.rest = setTimeout(() => {
      this.rest = undefined
      this.moving = false
      if (!this.destroyed) this.loop.schedule()
    }, REST_MS)
  }

  setMode(mode: Mode3d): void {
    if (mode === this.mode) return
    this.mode = mode
    this.isoTruncated = false
    this.isoFailure = ''
    this.tell()
    if (this.gpu) {
      this.uploadIso(this.gpu)
      this.uploadVolume(this.gpu)
      this.uploadLines(this.gpu)
    }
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

  setFlow(flow: Flow | undefined): void {
    this.requireMesh()
    this.flow = flow
    this.flowArrows.setVelocity(flow?.velocity)
    if (this.gpu) this.uploadPressureLines(this.gpu)
    this.tell()
  }

  setInk(ink: readonly [number, number, number]): void {
    this.ink = [ink[0], ink[1], ink[2]]
    this.gpu?.pressure?.lines.setInk(this.ink)
  }

  setPressureLines(on: boolean): void {
    this.pressureLines = on
    if (this.gpu) this.uploadPressureLines(this.gpu)
  }

  setFlowArrows(on: boolean): void {
    this.flowArrows.setOn(on)
    this.tell()
  }

  setArrowOpacity(opacity: number): void {
    this.flowArrows.setOpacity(opacity)
  }

  arrowsDrawn(): ArrowsShown | undefined {
    return this.flowArrows.shown()
  }

  setVessels(vessels: Vessels | undefined): void {
    this.vessels.setVessels(vessels)
    this.tell()
    if (this.gpu) this.gpu.tubes.upload(this.vessels, this.gpu.slice?.slicer.centre)
  }

  setWholeTrees(on: boolean): void {
    this.vessels.setWhole(on)
    if (this.gpu) this.gpu.tubes.upload(this.vessels, this.gpu.slice?.slicer.centre)
  }

  setTrees(names: readonly string[]): void {
    this.vessels.shown = [...names]
  }

  setVesselOpacity(opacity: number): void {
    const next = Math.min(Math.max(opacity, 0), 1)
    if (next !== this.vessels.opacity) this.moved()
    this.vessels.opacity = next
  }

  notices(): readonly string[] {
    return [...this.told]
  }

  isoTriangles(): number | undefined {
    const iso = this.gpu?.iso
    if (this.mode !== 'iso' || !iso || iso.empty || iso.settled !== iso.asked) return undefined
    return iso.pass.triangles
  }

  fieldSpan(): Promise<[number, number] | undefined> {
    const values = this.values
    if (!values) return Promise.resolve(undefined)
    // of cell values: of their average on the device now (another after a lost device), which
    // the extraction of these values, asked for when they were set, wrote
    const average =
      values.kind === 'element' ? (this.gpu?.iso?.average ?? this.gpu?.volume?.average) : undefined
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
    clearTimeout(this.rest)
    this.loop.destroy()
    this.finding?.abort()
    this.flowArrows.destroy()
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
      tubes: new TubePass(device, format, SAMPLES, this.options.tubeBoxes),
      picks: pickTargets(device),
      outlines: new Map(),
    }
    gpu.pass.setColormap(colormaps[this.colormap])
    this.flowArrows.build(device, format, SAMPLES)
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
    this.uploadVolume(gpu)
    gpu.tubes.upload(this.vessels, gpu.slice.slicer.centre)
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
    this.resampleVolume(gpu)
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
        this.shareTable(gpu, iso, () => {
          this.extractIso(gpu)
        })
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
   * time), for the passes of the iso or the volume mode, `holder`; its work done `again` once it
   * is there.
   */
  private shareTable(gpu: Gpu, holder: Averaging & Work, again: () => void): void {
    const mesh = gpu.slice?.mesh
    if (!mesh || holder.tabled) return
    holder.tabled = mesh
    // released with the mode's passes, which are gone or of another mesh
    const held = () =>
      !this.destroyed && this.gpu === gpu && (gpu.iso === holder || gpu.volume === holder)
    shareVertexTable(gpu.device, mesh).then(
      (table) => {
        if (!held()) return
        holder.average = new GpuVertexAverage(gpu.device, table)
        again()
      },
      (error: unknown) => {
        if (!held()) return
        // the frames go on without the mode's picture; its next work asks again
        holder.tabled = undefined
        releaseVertexTable(gpu.device, mesh)
        if (gpu.iso === holder) {
          gpu.iso.tabling = false
          this.isoFailed(gpu, gpu.iso, error)
        } else if (gpu.volume === holder) {
          this.refuseVolume(gpu.volume, error)
        }
      },
    )
  }

  /**
   * The volume mode on the device: its draw, a share of the mesh's grid (shared-volume.ts) on
   * which a texture of this renderer's is made, and a resampling of the values now; freed in
   * another mode.
   */
  private uploadVolume(gpu: Gpu): void {
    const slice = gpu.slice
    if (this.mode !== 'volume' || !slice) {
      releaseVolume(gpu)
      return
    }
    if (!gpu.volume) {
      const draw = new VolumeDrawPass(gpu.device, canvasFormat(), SAMPLES)
      draw.setColormap(colormaps[this.colormap])
      const volume: NonNullable<Gpu['volume']> = {
        draw,
        leave: () => undefined,
        asked: 0,
        settled: 0,
        empty: true,
      }
      gpu.volume = volume
      const held = () => !this.destroyed && this.gpu === gpu && gpu.volume === volume
      volume.leave = joinVolume(gpu.device, slice.mesh, slice.slicer, this.options.volumeBudget, {
        grid: (grid) => {
          if (!held()) return
          // the texture on the grid before went with it
          volume.pass = undefined
          volume.grid = grid
          if (volume.refused !== undefined) {
            volume.refused = undefined
            this.tell()
          }
          if (grid) this.makeTexture(gpu, volume, grid)
          else volume.asked++
        },
        failed: (error) => {
          if (held()) this.refuseVolume(volume, error)
        },
      })
    }
    this.resampleVolume(gpu)
  }

  /** This renderer's texture on `grid`, then the values resampled into it. */
  private makeTexture(gpu: Gpu, volume: NonNullable<Gpu['volume']>, grid: VolumeGrid): void {
    const held = () =>
      !this.destroyed && this.gpu === gpu && gpu.volume === volume && volume.grid === grid
    VolumePass.create(grid).then(
      (pass) => {
        if (!held() || grid.gone) {
          pass.destroy()
          return
        }
        volume.pass = pass
        this.resampleVolume(gpu)
      },
      (error: unknown) => {
        if (held()) this.refuseVolume(volume, error)
      },
    )
  }

  /**
   * The volume cannot be had (its grid or texture refused by the GPU): the frames are drawn
   * without the cloud, and `notices()` says why, until another grid is given.
   */
  private refuseVolume(volume: NonNullable<Gpu['volume']>, error: unknown): void {
    volume.refused = error instanceof Error ? error.message : String(error)
    settleEmpty(volume)
    this.tell()
    this.loop.schedule()
  }

  /**
   * Resamples the values now into this renderer's texture (in the volume mode, once it is
   * there): cell values averaged to the vertices first. The frames wait for it to settle.
   */
  private resampleVolume(gpu: Gpu): void {
    const volume = gpu.volume
    if (!volume) return
    const key = ++volume.asked
    const colours = gpu.slice?.colours
    const inputs = colours?.inputs
    const values = this.values
    if (!values || !inputs) {
      // nothing to draw
      settleEmpty(volume)
      return
    }
    const pass = volume.pass
    if (!pass) {
      // none to be had: drawn without; else resampled again once the texture is there
      if (volume.refused !== undefined) settleEmpty(volume)
      return
    }
    let nodal = inputs
    if (values.kind === 'element') {
      if (!volume.average) {
        this.shareTable(gpu, volume, () => {
          this.resampleVolume(gpu)
        })
        return
      }
      volume.average.average(inputs)
      nodal = volume.average.nodal
    } else if (colours.mode !== 'nodal') {
      // the texture takes nodal values: a buffer of cell values would be read as nodal ones
      throw new Error(`the volume resamples nodal values, not ${colours.mode} ones`)
    }
    volume.empty = false
    pass.resample(nodal).then(
      () => {
        if (this.destroyed || this.gpu !== gpu || gpu.volume !== volume) return
        volume.settled = Math.max(volume.settled, key)
        this.loop.schedule()
      },
      (error: unknown) => {
        if (this.destroyed || this.gpu !== gpu || gpu.volume !== volume) return
        // a texture which went with its grid: the next one resamples
        if (pass.gone) return
        settleEmpty(volume)
        this.loop.workFailed(gpu.device, error, 'The volume')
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
    const volume = this.mode === 'volume'
    // the triangles' edges, of the modes but the volume's
    if (edges && !volume && !gpu.edges) {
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
    } else if ((!edges || volume) && gpu.edges) {
      gpu.edges.destroy()
      gpu.edges = undefined
      gpu.innerEdges?.destroy()
      gpu.innerEdges = undefined
    }
    // the cut's tetrahedra's edges, of the cutaway alone (the iso mode draws no cut face, the
    // volume's cut is the cloud's)
    const cutaway = this.mode === 'cutaway'
    if (this.edges && cutaway && slicer && !gpu.cutEdges) {
      const { positions, args, sizes } = slicer.edges
      gpu.cutEdges = gpu.lines.layer(
        { kind: 'lifted', positions, identity: slicer.identity, args, sizes },
        [SLICE_EDGE_STYLE],
      )
    } else if ((!this.edges || !cutaway) && gpu.cutEdges) {
      gpu.cutEdges.destroy()
      gpu.cutEdges = undefined
    }
    // the volume mode's outline of the mesh: the boundary's feature edges
    if (volume && edges && !gpu.features) {
      gpu.features = gpu.lines.layer(
        {
          kind: 'edges',
          positions: slicer.coords,
          edges: surface.features(),
          triangles: surface.triangles,
        },
        [VOLUME_EDGE_STYLE],
      )
    } else if (!(volume && edges) && gpu.features) {
      gpu.features.destroy()
      gpu.features = undefined
    }
    // the outlines, faint over the volume's cloud: made again in their styles of the mode
    for (const [name, layer] of gpu.outlines) {
      if (!this.tags.includes(name) || gpu.faint !== volume) {
        layer.destroy()
        gpu.outlines.delete(name)
      }
    }
    gpu.faint = volume
    for (const name of this.tags) {
      const outline = slicer?.outline(name)
      if (gpu.outlines.has(name) || !slicer || !outline) continue
      const segments = {
        kind: 'lifted' as const,
        positions: outline.positions,
        identity: slicer.identity,
        args: outline.args,
      }
      const styles = volume ? faintTagStyles(name, names) : tagStyles(name, names)
      gpu.outlines.set(name, gpu.lines.layer(segments, styles))
    }
    this.uploadPressureLines(gpu)
  }

  /** The pressure lines while on, of the field, slicer and surface now (made again for others). */
  private uploadPressureLines(gpu: Gpu): void {
    const field = this.pressureLines && this.flow ? pressureField(this.flow) : undefined
    const slicer = gpu.slice?.slicer
    const shared = gpu.surface?.shared
    const now = gpu.pressure
    if (now?.field === field && now?.slicer === slicer && now?.surface === shared) return
    dropPressureLines(gpu)
    const { mesh, surface } = this
    if (!field || !slicer || !mesh) return
    const found = surface && shared ? { cpu: surface, gpu: shared } : undefined
    const lines = new PressureLines(gpu.lines, slicer, mesh, field, found, {
      ink: this.ink,
      // the cut's lines can be drawn: the frames which waited for them
      onBound: () => {
        if (!this.destroyed && this.gpu === gpu) this.loop.schedule()
      },
    })
    gpu.pressure = { lines, field, slicer, surface: shared }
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
    // a frame of the cut whose pressure lines wait for their bound (contour-pass.ts) serves no
    // request: it is drawn again with them once the bound is there
    if (!iso && at && gpu.pressure?.lines.cutPending()) interim = true
    const volume = this.mode === 'volume'
    // the frame of the volume mode waits for its resampling to settle
    if (volume && !volumeReady(gpu)) return
    // the flow arrows of the state: asked for, and until had, the frame serves no request
    if (!this.flowArrows.settle(this.mode, this.clip.on, plane)) interim = true
    // a coarse frame of a moving view in the volume mode, as an interim one, serves no request
    const coarse = volume && (this.moving || this.unseen)
    if (coarse) this.unseen = false
    // at rest, a band of the cloud in work: the frame after it once it is done
    if (volume && !coarse && this.banding === gpu.device) return
    const volumeShown = this.volumeShown(gpu)
    // picks only, of the picture on the screen: no frame drawn to the canvas, which keeps its own;
    // but for a march at rest under way, which goes on
    const picksOnly = !interim && !coarse && this.loop.onlyJobs() && !volumeShown?.draw.marching
    const encoder = gpu.device.createCommandEncoder({ label: '3d frame' })
    const centre = slice?.slicer.centre ?? [0, 0, 0]
    if (picksOnly) {
      const done = this.loop.take(PICKS_PER_FRAME)
      // the picture on the screen read as it is; but for a slicer which grew since (another
      // renderer of the mesh sliced): its values then gathered and the cut bound to its buffers
      if (!iso && slice && at && slice.version !== slice.slicer.version) {
        slice.colours.encode(encoder)
        this.bindCut(gpu)
      }
      const canvas = this.context.canvas
      const frame = this.frameOf(canvas.width, canvas.height, centre, at)
      gpu.pass.prepare(frame.surface)
      const solids = this.prepareTubes(gpu, encoder, frame)
      this.isoShown(gpu)?.draw.prepare(frame.iso)
      this.volumeShown(gpu)?.draw.prepare(frame.volume)
      const picks = this.encodePicks(gpu, encoder, frame, done, solids)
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
    // the pressure lines not extracted yet (of the surface, of a new slice), before they are drawn
    gpu.pressure?.lines.extract(encoder, !iso && at !== undefined)
    const canvas = this.context.canvas
    const frame = this.frameOf(canvas.width, canvas.height, centre, at, coarse)
    const solids = this.prepareTubes(gpu, encoder, frame)
    // see-through vessels: their nearest layer, drawn into the frame in its place
    gpu.tubes.encodeLayer(encoder, frame.width, frame.height)
    // see-through vessels shown: the cloud beyond them as well, drawn before them
    const beyond = !coarse && this.vessels.opacity < 1 && gpu.tubes.shown
    if (volumeShown && solids) {
      volumeShown.draw.prepare(frame.volume)
      // the cloud first, in a target of its own: a moving view's, or the one at rest (marched
      // again only when what it shows changed)
      const { texture } = volumeShown.pass
      if (coarse) {
        volumeShown.draw.encodeCoarse(encoder, texture, solids, frame.width, frame.height)
      } else {
        const field = { texture, version: volumeShown.pass.fills }
        const depth = { texture: solids, version: gpu.tubes.solidsVersion }
        const { width, height } = frame
        const marched = volumeShown.draw.march(encoder, field, depth, width, height, beyond)
        if (marched === 'band') {
          // a band of the cloud at rest, the canvas left as it is, and the picks waiting (a pick
          // of the cloud marches its own ray): the next band once it is done
          const jobs = interim ? [] : this.loop.take(PICKS_PER_FRAME, false)
          gpu.pass.prepare(frame.surface)
          const picks = this.encodePicks(gpu, encoder, frame, jobs, solids)
          gpu.device.queue.submit([encoder.finish()])
          stats.bands++
          stats.picks += picks?.count ?? 0
          void this.loop.submitted(gpu.device, jobs, picks?.read())
          this.banding = gpu.device
          void volumeShown.draw.submitted().then(() => {
            if (this.banding === gpu.device) this.banding = undefined
            if (!this.destroyed && this.gpu === gpu) this.loop.schedule()
          })
          return
        }
        if (marched === 'marched') stats.marched++
      }
    }
    // the requests are of the state asked for: an interim frame serves none
    const done = interim || coarse ? [] : this.loop.take(PICKS_PER_FRAME)
    const texture = this.context.getCurrentTexture()
    const { target, depth } = attachments(gpu, texture)
    // the flow arrows of the level of the zoom: inside the mesh under its surface seen through
    // (the iso mode's shell), or over the picture in a pass of their own, depth tested among
    // themselves alone: on the cut face where it shows (nothing of the kept body is in front of
    // it, and the lines on it have their own depths), over the volume's cloud (drawn whatever the
    // depth), but under the opaque tubes in front of them (their depth first in that pass)
    const pxPerUm = this.size.height / 2 / Math.tan(FOV_Y / 2) / this.camera.distance
    const seen = frame.surface.clip?.seen === true
    const arrows = this.flowArrows.frame(
      this.mode,
      this.clip.on,
      at,
      seen,
      pxPerUm,
      this.volumeArea(at, pxPerUm),
    )
    const arrowsInside = arrows?.layout === 'volume' && !volume
    const arrowsOver = arrows !== undefined && !arrowsInside
    stats.frames++
    if (coarse) stats.coarse++
    const pass = encoder.beginRenderPass({
      label: 'surface',
      colorAttachments: [
        {
          view: target.createView(),
          resolveTarget: texture.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          // kept for the arrows over it, in a pass of their own
          storeOp: arrowsOver ? 'store' : 'discard',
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
    if (arrows && arrowsInside) this.flowArrows.encode(pass, frame.surface, centre, arrows, at)
    // the vessels, under the tissue; see-through over the cloud beyond them
    if (volumeShown && solids && beyond) volumeShown.draw.encodeComposite(pass, 'beyond')
    gpu.tubes.encode(pass)
    // the surface and the lines on it, then the cut face over them, then the cut's lines on it;
    // in the volume mode the surface and the cut face in the depth buffer alone, before any line,
    // then the cloud, and the faint lines in front of them: the boundary's features, the tags'
    // outlines on the cut
    gpu.pass.encode(pass, frame.surface)
    if (volume) {
      // The boundary's back faces are culled, so through the opening of the clip the cut face
      // alone hides the lines behind it: at the nearest depth, as nothing of the kept body is in
      // front of it (it is drawn only when seen from the removed side), so that no line behind
      // it shows through however near (a line is drawn a little towards the eye). Its depth hides
      // the features alone: the cloud is not depth tested, the cut's lifted outlines are drawn
      // whatever the depth, and picks draw the cut face again in a pass of their own.
      pass.setViewport(0, 0, frame.width, frame.height, 0, 0)
      gpu.pass.encodeCutFace(pass, frame.surface)
      pass.setViewport(0, 0, frame.width, frame.height, 0, 1)
      if (volumeShown && solids) volumeShown.draw.encodeComposite(pass, coarse ? 'coarse' : 'front')
      gpu.features?.encode(pass, 0, frame.lines)
      gpu.pressure?.lines.encodeSurface(pass, frame.lines, true)
    } else {
      gpu.edges?.encode(pass, 0, frame.lines)
      gpu.innerEdges?.encode(pass, 0, frame.lines)
      gpu.pressure?.lines.encodeSurface(pass, frame.lines, false)
      gpu.pass.encodeCutFace(pass, frame.surface)
    }
    if (at && !iso) {
      gpu.cutEdges?.encode(pass, 0, frame.lines)
      const tags = this.tags.flatMap((name) => gpu.outlines.get(name) ?? [])
      const styles = Math.max(0, ...tags.map((layer) => layer.styles))
      for (let index = 0; index < styles; index++) {
        for (const layer of tags) layer.encode(pass, index, frame.lines)
      }
    }
    // the vessels' caps on the cut face, over it and its edges and outlines (the lumen); the
    // pressure lines over them, as the flow arrows (in a pass of their own, after this one)
    if (frame.tubes.capsRedrawn) gpu.tubes.encode(pass, true)
    if (at && !iso) gpu.pressure?.lines.encodeCut(pass, frame.lines, volume)
    pass.end()
    if (arrows && arrowsOver) {
      const over = encoder.beginRenderPass({
        label: 'arrows over the picture',
        colorAttachments: [
          {
            view: target.createView(),
            resolveTarget: texture.createView(),
            loadOp: 'load',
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
      if (arrows.layout === 'volume') gpu.tubes.encodeDepth(over)
      this.flowArrows.encode(over, frame.surface, centre, arrows, at)
      over.end()
    }
    const picks = this.encodePicks(gpu, encoder, frame, done, solids)
    stats.picks += picks?.count ?? 0
    gpu.device.queue.submit([encoder.finish()])
    // the cloud at rest marched in it is the one its target holds now
    void volumeShown?.draw.submitted()
    void this.loop.submitted(gpu.device, done, picks?.read()).then((ok) => {
      if (ok) timed(performance.now() - started)
    })
    // the coarse frame of a move after its rest began: the frame at rest next
    if (coarse && !this.moving) this.loop.schedule()
  }

  /**
   * The area (CSS px²) of the picture of the part of the mesh's box the clip keeps (of plane `at`)
   * at `scale` CSS px per um, over the share of the box it is: what the arrows in the volume stand
   * on (arrows.ts `volumeLevel`). The mean of the box's shadows over all directions (Cauchy: a
   * quarter of its surface), as if all of it were at the camera's target, so that a turn never
   * changes it, nor the arrows' level; Infinity for no box.
   */
  private volumeArea(at: SlicePlane | undefined, scale: number): number {
    const box = this.box
    if (!box) return Infinity
    const min: Vec3 = [box.min[0], box.min[1], box.min[2]]
    const max: Vec3 = [box.max[0], box.max[1], box.max[2]]
    let share = 1
    if (at && this.clip.on) {
      const a = at.axis
      const extent = max[a] - min[a]
      // the side the clip removes: above the plane, or below it flipped
      if (this.clip.flip) min[a] = Math.max(min[a], at.position)
      else max[a] = Math.min(max[a], at.position)
      share = extent > 0 ? Math.max(max[a] - min[a], 0) / extent : 1
    }
    if (!(share > 0)) return Infinity
    return (meanShadow(min, max) * scale * scale) / share
  }

  /** The tubes' uniforms of `frame`; in the volume mode their depth, where its rays end. */
  private prepareTubes(gpu: Gpu, encoder: GPUCommandEncoder, frame: Frame): GPUTexture | undefined {
    gpu.tubes.prepare(frame.tubes, this.vessels)
    if (!this.volumeShown(gpu)) return undefined
    return gpu.tubes.encodeSolids(encoder, frame.width, frame.height)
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
    solids: GPUTexture | undefined,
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
    // the cloud's, in the second row: inside the mesh, behind where the ray enters it, before the
    // vessels
    const volumeShown = this.volumeShown(gpu)
    if (volumeShown && solids) {
      const { texture } = volumeShown.pass
      volumeShown.draw.encodePicks(pass, texture, solids, texels, [width, height], 1)
    }
    // the vessels alone, in the third row
    gpu.tubes.encodePicks(pass, texels, [width, height], 2)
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
              // an iso-surface seen through the surface, or the cloud: what the pixel shows
              const row = PICK_ROW_BYTES / 4 + 2 * k
              const [isoZ = 1, isoId = PICKED.none] = data.subarray(row, row + 2)
              const throughIso =
                isoShown !== undefined && frame.surface.opacity < 1 && isoId === PICKED.iso
              const through = throughIso || (volumeShown !== undefined && isoId === PICKED.volume)
              const [zSeen, idSeen] = through ? [isoZ, isoId] : [z, id]
              const point = this.picked(frame, texel, zSeen, idSeen)
              // a vessel, in the third row, where the pixel shows it (tubes.ts `seenVessel`)
              const row3 = 2 * (PICK_ROW_BYTES / 4) + 2 * k
              const [tubeZ = 1, tubeId = PICKED.none] = data.subarray(row3, row3 + 2)
              const onTube = this.picked(frame, texel, tubeZ, PICKED.vessel)
              const seeThrough = frame.surface.opacity < 1 || volumeShown !== undefined
              const tube = { point: onTube, id: tubeId }
              const seen = { point, id: idSeen }
              const hit = seenVessel(tube, seen, eye(frame.orbit), frame.tubes.lift, seeThrough)
              const vessel = hit && this.vessels.hit(hit.segment)
              if (hit && vessel) return { point: hit.point, orbit: frame.orbit, vessel }
              return { point, orbit: frame.orbit }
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
    coarse = false,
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
    // the depth spans the mesh's box, and the whole trees when they are drawn
    const reach = this.vessels.depthBox(box)
    const depthBox: Box3 = {
      min: [0, 1, 2].map((a) => reach.min[a as 0] - c[a as 0]) as Vec3,
      max: [0, 1, 2].map((a) => reach.max[a as 0] - c[a as 0]) as Vec3,
    }
    const proj = projMatrix(o, aspect, depthBox)
    const viewProj = multiply(proj, viewMatrix(o))
    const shell = this.mode === 'iso'
    // the volume mode's surface is picked and hides the lines behind it, not drawn
    const opacity = this.mode === 'volume' ? 0 : this.opacity
    const invViewProj = invertMatrix(viewProj)
    const slicer = this.gpu?.slice?.slicer
    const lo = [0, 1, 2].map((a) => (slicer?.lowest[a] ?? 0) - c[a as 0]) as Vec3
    const size = [0, 1, 2].map((a) => (slicer?.highest[a] ?? 0) - (slicer?.lowest[a] ?? 0)) as Vec3
    return {
      surface: {
        viewProj,
        toEye,
        opacity,
        range: this.range,
        logRatio: this.logRatio,
        clip,
        shell,
        depthOnly: this.mode === 'volume',
      },
      iso: { viewProj, toEye, clip, levels: this.isoPlaces() },
      volume: {
        viewProj,
        invViewProj,
        lo,
        size,
        grid: this.gpu?.volume?.pass?.volume.grid ?? [1, 1, 1],
        opacity: this.opacity,
        range: this.range,
        logRatio: this.logRatio,
        clip,
        viewport: [width, height],
        coarse,
      },
      lines: {
        viewProj,
        invViewProj,
        eye: e,
        pxPerUm: height / 2 / Math.tan(FOV_Y / 2),
        depthB: proj[14] ?? 0,
        viewport: [width, height],
        dpr: height / this.size.height,
        clip,
        plane: clip,
        walls: this.walls(),
      },
      tubes: {
        viewProj,
        eye: e,
        toEye,
        box: local,
        clip,
        lift: TUBE_LIFT * Math.hypot(...size),
        invViewProj,
        viewport: [width, height],
        capsRedrawn: this.mode === 'cutaway' && opacity > 0 && clip?.seen === true,
      },
      orbit: this.orbit(),
      aspect,
      box: reach,
      width,
      height,
      at: clip ? at : undefined,
    }
  }

  /** The cloud a frame draws now: in the volume mode, settled, of values. */
  private volumeShown(gpu: Gpu): (NonNullable<Gpu['volume']> & { pass: VolumePass }) | undefined {
    const volume = gpu.volume
    if (this.mode !== 'volume' || !volume || volume.empty || !volume.pass) return undefined
    return volume.settled === volume.asked ? { ...volume, pass: volume.pass } : undefined
  }

  /** The iso-surfaces a frame draws now: in the iso mode, settled, of values. */
  private isoShown(gpu: Gpu): NonNullable<Gpu['iso']> | undefined {
    const iso = gpu.iso
    return this.mode === 'iso' && iso && !iso.empty && iso.settled === iso.asked ? iso : undefined
  }

  /**
   * The place of each level of the extraction settled in the colour range, 0 to 1, as the
   * surface's shader places a value (a range of no width puts its value in the middle; in a log
   * scale, its place there).
   */
  private isoPlaces(): number[] {
    const levels = this.gpu?.iso?.pass.levels ?? []
    return levels.map(normaliser(this.range, this.logRatio > 0))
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
    const refused = this.mode === 'volume' ? this.gpu?.volume?.refused : undefined
    const volume =
      refused === undefined ? '' : `The volume cannot be drawn: ${refused.replace(/\.$/, '')}.`
    const arrows =
      this.flowArrows.wanted() && this.mode === 'cutaway' && !this.clip.on
        ? 'The flow arrows are drawn on the cut face, with the clip on, or in the volume of the ' +
          'iso and the volume mode: none in the cutaway without its clip.'
        : ''
    const told = [tags, iso, failed, volume, arrows, this.vessels.notice()].filter(Boolean)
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
  volume: VolumeFrame
  lines: Line3dFrame
  tubes: TubeFrame
  orbit: Orbit
  aspect: number
  /** The box the frame's depth spans (`VesselState.depthBox`), um. */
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

/** The pressure of `flow` and its levels: the same object for the same flow (none: no levels). */
const fields = new WeakMap<Flow, PressureField | null>()
function pressureField(flow: Flow): PressureField | undefined {
  let field = fields.get(flow)
  if (field === undefined) {
    const levels = contourLevels(flow.pressure)?.levels ?? []
    field = levels.length > 0 ? { pressure: flow.pressure, levels } : null
    fields.set(flow, field)
  }
  return field ?? undefined
}

/** Frees the pressure lines (on the slicer's and the surface's buffers). */
function dropPressureLines(gpu: Gpu): void {
  gpu.pressure?.lines.destroy()
  gpu.pressure = undefined
}

/** Frees the lines on the surface and the renderer's share of it. */
function dropSurface(gpu: Gpu): void {
  dropPressureLines(gpu)
  gpu.pass.setSurface(undefined)
  gpu.edges?.destroy()
  gpu.edges = undefined
  gpu.features?.destroy()
  gpu.features = undefined
  gpu.innerEdges?.destroy()
  gpu.innerEdges = undefined
  if (gpu.surface) releaseSurface(gpu.device, gpu.surface.mesh)
  gpu.surface = undefined
}

/** The work asked for settled as nothing to draw: the frames waiting for it are drawn. */
function settleEmpty(work: Work): void {
  work.empty = true
  work.settled = work.asked
}

/** Whether a frame of the volume mode may be drawn: its texture resampled, or nothing to draw. */
function volumeReady(gpu: Gpu): boolean {
  const volume = gpu.volume
  if (!volume) return true
  if (volume.settled < volume.asked) return false
  return volume.empty || volume.pass !== undefined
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

/** Frees the volume mode's draw, texture and average, and leaves the mesh's grid. */
function releaseVolume(gpu: Gpu): void {
  const volume = gpu.volume
  if (!volume) return
  gpu.volume = undefined
  volume.pass?.destroy()
  volume.leave()
  volume.draw.destroy()
  volume.average?.destroy()
  if (volume.tabled) releaseVertexTable(gpu.device, volume.tabled)
}

/** Frees the renderer's colours of the slice, the lines on it and its share of the slicer. */
function releaseSlice(gpu: Gpu): void {
  // the iso-surfaces and the volume are of the slicer's tetrahedra
  releaseIso(gpu)
  releaseVolume(gpu)
  dropPressureLines(gpu)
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
  gpu.tubes.destroy()
  gpu.lines.destroy()
  gpu.pass.destroy()
}
