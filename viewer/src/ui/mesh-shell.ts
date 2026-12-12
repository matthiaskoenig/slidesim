// The mesh part of the shell (ResultViewer.vue) for a result on a mesh (a result/4 store or a live
// run): the loader of frames which every panel uses (at most 4 requests in flight), the cell of
// a point (the triangle under it, or the tetrahedron at a 3D point) for the probe and the pinned
// points, the cell of each fine triangle, the boundary surface whose geometry the default view of
// the 3D view fits, the slide under the mesh (`slide`, a URL: shown when the result lies in its
// frame, with its pixel size), the tetrahedra a slice cuts, the perfusion's lines and arrows as
// the renderers draw them, the outlines of the mesh's tags, and the panels (panel.ts).
import { computed, onBeforeUnmount, ref, shallowRef, watch, type Ref } from 'vue'
import { cellIndexOfTriangles, hasTag } from '../gpu/geometry'
import type { FlowKey, SlideState } from '../gpu/renderer'
import { SLIDE_CACHE_BYTES } from '../gpu/renderer'
import type { Surface } from '../gpu3d/boundary'
import type { ArrowsShown } from '../gpu3d/arrow-layer'
import { corners, fitOrbit, type Orbit } from '../gpu3d/orbit'
import { findSurface } from '../gpu3d/shared-surface'
import { tagColour, tagNamesOf } from '../gpu/style'
import { tetLocator } from '../slice/locate3d'
import { formatSlice, type Box3 } from '../slice/plane'
import { cutsTet, planeRule } from '../slice/slice'
import {
  openSlide,
  registeredNote,
  shareTiles,
  shownSlideName,
  slideMismatch,
  type SlideSource,
} from '../source/slide'
import type { MeshSource, ResultMeta } from '../source/types'
import type { ArrowsOfPanel } from './flow-arrows'
import { FrameLoader } from './frames'
import { Locator, type Hit } from './locate'
import { errorSentence } from './notices'
import { createPanel, layerOf, type Panel, type PinnedHit } from './panel'
import { pinKey, type Pin, type Point } from './pins'
import { pressureLinesOf } from './pressure-lines'
import type { Scale } from './session'
import type { PanelModel, PlaybackDriver, ShellState } from './types'
import { boxCentre, keptPoints } from './view3d'

/** What the mesh part takes of the shell besides its shared state. */
export interface MeshShellInputs {
  /** The URL of the slide pyramid (OME-Zarr) to draw under the mesh. */
  slide: () => string | undefined
  /** The output times written. */
  written: Ref<number>
  /** The root attributes, as of the last refresh. */
  meta: () => ResultMeta
  /** What the panels show besides their values (`z:150`, `3d:z:150:below`), as they report it. */
  scene: Ref<string>
  /** The probe's point (a 3D point in 3D), um. */
  hoverPoint: Ref<Point | undefined>
  /** The pinned points. */
  points: Ref<Pin[]>
  /** The colormap and range of each variable, kept for the session. */
  scales: Record<string, Scale>
  /** A load failed (a cancelled one too: told apart there). */
  fail: (error: unknown) => void
  /** A frame loaded: a failure shown before is over. */
  loaded: () => void
  /** The keys of the panels there are: they share the bytes of the slide's tiles. */
  panelKeys: () => readonly string[]
  /** The mesh's opacity: lowered once a slide is under it, which shows through. */
  opacity: Ref<number>
  /** The 3D view of a 3D result is shown. */
  is3d: Readonly<Ref<boolean>>
}

/** The mesh's opacity once a slide is under it: the slide shows through. */
const OPACITY_OVER_SLIDE = 0.6

export function useMeshShell(source: MeshSource, shared: ShellState, inputs: MeshShellInputs) {
  const mesh = source.mesh
  const dimension = mesh.dimension
  const loader = new FrameLoader(source)
  const cellIndex = cellIndexOfTriangles(mesh.element, source.cellElement)
  const box = dimension === 3 ? source.box : undefined
  const { plane, clip, side } = shared
  const { is3d } = inputs

  // the default view of the 3D view: of the part of the mesh the clip keeps
  /** The boundary surface of the mesh (shared with the renderers), once found for the 3D view. */
  let surface: Surface | undefined
  /** The points of the kept part which its default view fits, of the clip they were found for. */
  let keptAt: { key: string; points: Float64Array } | undefined
  /**
   * The default view at `aspect` of the kept part, of box `kept`: about the centre of its box,
   * fitted to its geometry (`keptPoints` of the boundary surface, found again only when the clip
   * changed since); to its box until the surface is found, which fits it again (before its first
   * frame, which waits for the surface too).
   */
  function defaultView(kept: Box3, aspect: number): Orbit {
    const at = plane.value
    const centre = boxCentre(kept)
    if (!at || !surface) return fitOrbit(centre, corners(kept).flat(), aspect)
    const key = `${formatSlice(at)}:${String(clip.value)}:${side.value}`
    if (keptAt?.key !== key) {
      const { segments } = surface.edges
      keptAt = { key, points: keptPoints(mesh.vertices, segments, at, clip.value, side.value) }
    }
    return fitOrbit(centre, keptAt.points, aspect)
  }
  /** Ends the wait for the surface when the 3D view is left before it is found. */
  let surfaceWanted: AbortController | undefined
  watch(
    is3d,
    (on) => {
      surfaceWanted?.abort()
      surfaceWanted = undefined
      if (!on || surface) return
      const wanted = new AbortController()
      surfaceWanted = wanted
      findSurface(mesh, wanted.signal).then(
        (found) => {
          surface = found
          keptAt = undefined
          shared.orbit?.refit()
        },
        () => {
          // left (aborted), or failed: the renderers say why, the view fits the box meanwhile
        },
      )
    },
    { immediate: true },
  )

  /** The tetrahedra the slice shown cuts, once settled: none says so over the canvas. */
  const sliceSlots = ref<number>()
  // another plane: unknown until its slice settles, so that no note of the last one stays
  watch(plane, () => {
    sliceSlots.value = undefined
  })

  // the cell at a point: the triangle under it, or the tetrahedron at a 3D point
  const locator = dimension === 2 ? new Locator(mesh) : undefined
  /** The slice's axis: what the cells of the pinned points depend on (not its position). */
  const sliceAxis = computed(() => plane.value?.axis ?? 2)
  /**
   * The cell at `um`: in 3D the tetrahedron the slice through the point along the slice's axis
   * draws, where the point lies on a face between two.
   */
  function locate(um: readonly number[]): Hit | undefined {
    if (um.length !== dimension) return undefined
    if (locator) return locator.find(um[0] ?? NaN, um[1] ?? NaN)
    const axis = sliceAxis.value
    const p = [um[0] ?? NaN, um[1] ?? NaN, um[2] ?? NaN] as [number, number, number]
    const rule = planeRule(box?.min[axis] ?? 0, box?.max[axis] ?? 0, p[axis])
    const hit = tetLocator(mesh).find(p, (tet) =>
      cutsTet(mesh.vertices, mesh.cells, tet, axis, p[axis], rule),
    )
    if (!hit) return undefined
    const corners = [0, 1, 2, 3].map((k) => mesh.cells[4 * hit.tet + k] ?? 0)
    return { cell: hit.tet, corners, weights: hit.weights }
  }
  const onMesh = (um: readonly number[]) => locate(um) !== undefined
  const hoverHit = computed(() =>
    inputs.hoverPoint.value ? locate(inputs.hoverPoint.value) : undefined,
  )
  const pinHits = computed<PinnedHit[]>(() =>
    inputs.points.value.flatMap((p) => {
      const hit = locate(p.um)
      return hit ? [{ key: pinKey(p), hit }] : []
    }),
  )

  /** The requests of frames in flight. */
  const busyLoads = ref(0)
  const offBusy = loader.onBusy(() => (busyLoads.value = loader.busy))

  // the panels, one per selected variable
  const context = {
    source,
    loader,
    cellIndex,
    written: inputs.written,
    t: shared.t,
    slice: inputs.scene,
    hoverHit,
    pins: pinHits,
    fail: inputs.fail,
    loaded: inputs.loaded,
    scales: inputs.scales,
  }
  /** The panel of variable `key`; none for a key of no layer of the mesh. */
  function makePanel(key: string): Panel | undefined {
    const layer = layerOf(key)
    return layer ? createPanel(key, layer, context) : undefined
  }

  // the slide under the mesh
  const slideSource = shallowRef<SlideSource>()
  const slideOpening = ref(false)
  /** The slide is not shown: it could not be opened, or it is not the result's. */
  const slideError = ref('')
  /** The loading of the slide's tiles, by panel. */
  const slideStates = ref<Record<string, SlideState>>({})
  /** The panels share the bytes of the tiles on the GPU: each shows its part of the room. */
  const slideCache = computed(() => SLIDE_CACHE_BYTES / Math.max(inputs.panelKeys().length, 1))
  let slideRequest = 0
  watch(
    inputs.slide,
    async (url) => {
      const mine = ++slideRequest
      slideSource.value = undefined
      slideError.value = ''
      if (!url) return
      slideOpening.value = true
      try {
        const opened = await openSlide(url)
        if (mine !== slideRequest) return
        const mismatch = slideMismatch(inputs.meta(), opened)
        if (mismatch) {
          slideError.value = errorSentence(mismatch)
          return
        }
        // a tile all panels show loads once
        slideSource.value = shareTiles(opened)
        inputs.opacity.value = Math.min(inputs.opacity.value, OPACITY_OVER_SLIDE)
      } catch (e) {
        if (mine === slideRequest) slideError.value = errorSentence(e)
      } finally {
        if (mine === slideRequest) slideOpening.value = false
      }
    },
    { immediate: true },
  )
  /** The panels of `keys` are those there: the slide states of the others go with them. */
  function keepSlides(keys: readonly string[]): void {
    slideStates.value = Object.fromEntries(
      Object.entries(slideStates.value).filter(([key]) => keys.includes(key)),
    )
  }
  function onSlide(key: string, state: SlideState): void {
    slideStates.value = { ...slideStates.value, [key]: state }
  }
  /** The loading of the slide's tiles of the panels there are. */
  const slideStateList = computed(() =>
    inputs.panelKeys().flatMap((key) => {
      const state = slideStates.value[key]
      return state ? [state] : []
    }),
  )
  /** What a slide resampled onto the result's frame is, beside its name; none for its own slide. */
  const slideNote = computed(() =>
    slideSource.value ? registeredNote(slideSource.value) : undefined,
  )
  /** The slide shown under the mesh, for the About panel: its name and the whole of the note. */
  const aboutSlide = computed(() =>
    slideSource.value
      ? {
          name: shownSlideName(inputs.meta(), slideSource.value),
          note: slideNote.value?.full,
        }
      : undefined,
  )
  /** The slide's name, as the tool bar shows it. */
  const slideName = computed(() =>
    slideSource.value ? shownSlideName(inputs.meta(), slideSource.value) : undefined,
  )
  /** The slide is opening, or its tiles load. */
  const slideBusy = computed(
    () =>
      slideOpening.value ||
      (slideSource.value !== undefined && slideStateList.value.some((s) => s.loading > 0)),
  )
  /** Why a tile failed to load, where one did. */
  const tileError = computed(() =>
    slideSource.value ? slideStateList.value.find((s) => s.error)?.error : undefined,
  )

  // the perfusion: the pressure lines of the result's pressure, the flow arrows of the 3D view
  // (the legend's key of them: that of the renderers, arrows.ts)
  const pressureLines = pressureLinesOf(source.flow)
  const flow3d = dimension === 3 ? source.flow : undefined
  const hasArrows = computed(() => is3d.value && flow3d?.velocity !== undefined)
  /** What each panel of the 3D view draws of the arrows (MeshView3d's `arrows`), by panel. */
  const arrowsShown = ref<Record<string, ArrowsShown | undefined>>({})
  /** What each panel of the 2D view draws of the perfusion (MeshView's `flowKey`), by panel. */
  const flowKeys = shallowRef<Record<string, FlowKey | undefined>>({})
  /**
   * The arrows of panel `key` as its legend says them (`on`: the arrows are asked for): those it
   * draws, as its renderer scales them; no flow at all said; nothing claimed of arrows not drawn
   * (the camera on the kept side, opacity 0, the cutaway without its clip).
   */
  function arrowsOf(key: string, on: boolean): ArrowsOfPanel | undefined {
    if (!on) return undefined
    if (!is3d.value) {
      const drawn = flowKeys.value[key]
      if (!drawn) return undefined
      const where = drawn.slice ? 'slice' : 'plane'
      const scale = drawn.scale && { ...drawn.scale, vmax: drawn.vmax, spacing: drawn.spacing }
      return { scale, where }
    }
    if (!hasArrows.value) return undefined
    const shown = arrowsShown.value[key]
    if (shown?.scale && shown.count > 0 && shown.layout) {
      return { scale: shown.scale, where: shown.layout }
    }
    return shown?.vmax === 0 && shown.layout ? { scale: undefined, where: shown.layout } : undefined
  }

  // the tags: in the store's order; a 3D result's slice outlines the tags of the facets (the walls)
  const tagNames = inputs
    .meta()
    .tags.map((tag) => tag.name)
    .filter((name) =>
      dimension === 3 ? mesh.facets.some((tag) => tag.name === name) : hasTag(mesh, name),
    )
  // the outlines of the walls (the tags of the edges) are on at first, the areas off
  const tags = ref(mesh.facets.map((tag) => tag.name))
  /** The colour of a tag of the mesh, as CSS: that of its outline (style.ts `tagColour`). */
  const meshTagNames = tagNamesOf(mesh)
  const swatch = (name: string) => `rgb(${tagColour(name, meshTagNames).join(' ')})`

  onBeforeUnmount(() => {
    surfaceWanted?.abort()
    offBusy()
  })

  return {
    mesh,
    loader,
    defaultView,
    locate,
    onMesh,
    hoverHit,
    pinHits,
    busyLoads,
    makePanel,
    sliceSlots,
    slideSource,
    slideError,
    slideStates,
    slideCache,
    keepSlides,
    onSlide,
    slideNote,
    aboutSlide,
    slideName,
    slideBusy,
    tileError,
    pressureLines,
    flow3d,
    arrowsShown,
    flowKeys,
    arrowsOf,
    tagNames,
    tags,
    swatch,
  }
}

export type MeshShell = ReturnType<typeof useMeshShell>

/**
 * How the panels of a result on a mesh play: each loads the frames of the next two times ahead,
 * given up when playback stops; nothing to say.
 */
export function meshPlayback(panels: () => readonly PanelModel[]): PlaybackDriver {
  return {
    start() {
      for (const p of panels()) p.stopAhead()
    },
    plan(next) {
      for (const p of panels()) p.prefetch(next.slice(0, 2))
    },
    show: () => undefined,
    note: () => '',
  }
}
