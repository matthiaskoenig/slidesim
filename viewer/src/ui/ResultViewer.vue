<!--
  The viewer of one source: its state and the layout of the toolbar, the view panels, the time
  bar, and beside them the legends, the probe and the time course. Each selected variable has a
  panel of its own (panel.ts: its colormap, range, frame and time course); the panels share the
  camera, the time, the probe and the pinned points, the slide under the mesh and the lines over
  it. Frames load through one loader (at most 4 requests in flight), which every panel uses; each
  canvas always ends on the time the slider shows. The slide of `slide` (a URL) is shown when the
  result lies in its frame, with its pixel size. A 3D result is shown on a slice (`slice`, as the
  URL holds it: `z:150`), which the slice bar moves: every panel shows the same plane, the probe
  and new pins are points of it, and the pinned points are 3D points (`x,y,z`). Or in the 3D view
  (`view`: `3d`), the slice bar's switch away: every panel shows the mesh in 3D under one orbit
  camera (`cam`), cut by the plane of the slice (`clip` on or off, `side` the side kept), in the
  mode `mode` (`cutaway`, or `iso`: the iso-surfaces of each panel's variable at its levels,
  `iso`, iso.ts); the probe and new pins are the points of the surface under the pointer. The
  time of `time` (s, as the URL holds it: `900`) is the output time nearest it, shown once it is
  written. A result with a perfusion offers its steady pressure as a variable (the same at every
  time: the time bar does not change it), and the probe shows the perfusion at its point; a
  result with fixed properties offers each as a variable the same way (properties.ts). A result
  with vessel trees shows them in the 3D view as tubes (the trees shown, `trees`, and their
  opacity, `vop`: vessels.ts), and the probe the tree and radius of the tube under the pointer.
-->
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, toRef, watch } from 'vue'
import { cellIndexOfTriangles, hasTag } from '../gpu/geometry'
import { SLIDE_CACHE_BYTES, type FlowKey, type SlideState } from '../gpu/renderer'
import {
  openSlide,
  registeredNote,
  shareTiles,
  shownSlideName,
  slideMismatch,
  type SlideSource,
} from '../source/slide'
import { PRESSURE_UNITS, type ResultSource } from '../source/types'
import {
  box3,
  formatSlice,
  onPlane,
  sliceFromUrl,
  AXIS_NAMES,
  type SlicePlane,
} from '../slice/plane'
import type { Surface } from '../gpu3d/boundary'
import { corners, fitOrbit, formatOrbit, parseOrbit, type Orbit } from '../gpu3d/orbit'
import { findSurface } from '../gpu3d/shared-surface'
import type { Mode3d } from '../gpu3d/renderer3d'
import { tetLocator } from '../slice/locate3d'
import { cutsTet, planeRule } from '../slice/slice'
import { CameraLink } from './camera'
import ColorLegend from './ColorLegend.vue'
import {
  DEFAULT_ISO,
  formatIso,
  isoLevels,
  parseIso,
  autoLevels,
  hasAuto,
  uniformSpan,
  type IsoSlot,
} from './iso'
import { groupNotices, told } from './notices'
import {
  displayUnits,
  distinctDigits,
  fileTitle,
  formatNumber,
  formatPosition,
  formatQuantity,
  formatTime,
  readable,
  timeUnit,
} from './format'
import { flowAt } from './flow'
import FlowLegend from './FlowLegend.vue'
import { useFlowView, type FlowParam } from './flow-view'
import type { ArrowsShown } from '../gpu3d/arrow-layer'
import { flowLegends, type ArrowsOfPanel } from './flow-arrows'
import { FrameLoader, isAbort, isSteady } from './frames'
import { panelGrid } from './layout'
import { Locator, type Hit } from './locate'
import { placementOf, propertyOptions } from './properties'
import RunAbout from './RunAbout.vue'
import TotalsPlot from './TotalsPlot.vue'
import MeshView from './MeshView.vue'
import MeshView3d from './MeshView3d.vue'
import { OrbitLink } from './orbit-link'
import { createPanel, frameKey, layerOf, type Panel, type PinnedHit } from './panel'
import {
  addPin,
  formatPins,
  OFF_MESH,
  pinKey,
  pinsFromUrl,
  pointOnMesh,
  otherDimension,
  removePin,
  tooMany,
  type Pin,
  type Point,
} from './pins'
import { formatTimeParam, nextTime, parseTime, snapTime } from './playback'
import ProbeReadout from './ProbeReadout.vue'
import { pressureLinesOf } from './pressure-lines'
import { useSession } from './session'
import SliceBar from './SliceBar.vue'
import { throttle } from './throttle'
import TimeBar from './TimeBar.vue'
import TimeCourse from './TimeCourse.vue'
import ToolBar from './ToolBar.vue'
import { tagColour, tagNamesOf } from '../gpu/style'
import type { CourseSeries, LayerOption, ProbeRow, ViewerStatus } from './types'
import { formatVars, parseVars, selectionOf } from './vars'
import { vesselView } from './vessels'
import { treeColour, treeLabel, type VesselHit } from '../gpu3d/tubes'
import {
  parseClip,
  parseMode,
  parseSide,
  parseView,
  camNote,
  keptBox,
  keptPoints,
  scene3d,
  type Picked,
  type Side,
  type View,
} from './view3d'

const props = defineProps<{
  source: ResultSource
  /** The URL of the slide pyramid (OME-Zarr) to draw under the mesh. */
  slide?: string | undefined
  /** The variables to show, as the URL holds them (`S,protein`); else the first. */
  vars?: string | undefined
  /** The points to pin, as the URL holds them (`x1,y1;x2,y2`, um; `x1,y1,z1;...` in 3D). */
  pins?: string | undefined
  /** The slice of a 3D result, as the URL holds it (`z:150`, um); else z at mid-height. */
  slice?: string | undefined
  /** The time shown, s, as the URL holds it (`900`): the nearest output time; else the first. */
  time?: string | undefined
  /** The view of a 3D result: `3d`, else the 2D slice. */
  view?: string | undefined
  /** The mode of the 3D view: `cutaway` or `iso`. */
  mode?: string | undefined
  /** The orbit camera of the 3D view (orbit.ts `formatOrbit`); else the default view. */
  cam?: string | undefined
  /** The clip of the 3D view by the slice's plane: `on` (else) or `off`. */
  clip?: string | undefined
  /** The side of the plane the clip keeps: `below` (else) or `above`. */
  side?: string | undefined
  /** The levels of the iso-surfaces of each panel (iso.ts: `1.5,,off;,,`); else the default. */
  iso?: string | undefined
  /** The perfusion drawn (flow-view.ts): `plines=1`, `arrows=1`, `aop=0.5`. */
  plines?: string | undefined
  arrows?: string | undefined
  aop?: string | undefined
  /** The vessel trees shown in the 3D view (`A,V`; `none`); else all. */
  trees?: string | undefined
  /** The opacity of the vessel trees, 0 to 1; else 1. */
  vop?: string | undefined
  /** The whole vessel trees (`1`), else cut by the mesh's box. */
  wtrees?: string | undefined
}>()
const emit = defineEmits<{
  status: [status: ViewerStatus]
  error: [message: string]
  /** The user changed the variables shown: as the URL holds them. */
  vars: [vars: string]
  /** The user changed the pinned points: as the URL holds them. */
  pins: [pins: string]
  /** The user moved the slice: as the URL holds it. */
  slice: [slice: string]
  /** The user moved the time (or paused): as the URL holds it, s. */
  time: [time: string]
  /**
   * The user chose the view, the mode, the clip or its side, or moved the camera: as the URL
   * holds them (`cam` empty: the default view).
   */
  view: [view: string]
  mode: [mode: string]
  cam: [cam: string]
  clip: [clip: string]
  side: [side: string]
  /** The user set the levels of the iso-surfaces: as `iso` takes them (empty: the default). */
  iso: [iso: string]
  /** The user switched the pressure lines or the flow arrows, or set the arrows' opacity. */
  plines: [plines: string]
  arrows: [arrows: string]
  aop: [aop: string]
  /** The user chose the vessel trees shown or their opacity: as `trees` and `vop` take them. */
  trees: [trees: string]
  vop: [vop: string]
  wtrees: [wtrees: string]
}>()

const source = props.source
const mesh = source.mesh
const meta = shallowRef(source.meta)
const written = ref(source.written())
const unit = timeUnit(source.times)
const loader = new FrameLoader(source)
const dimension = mesh.dimension
const cellIndex = cellIndexOfTriangles(mesh.element, source.cellElement)

// the slice of a 3D result: from the URL, clamped to the mesh; moved by the slice bar
const box = dimension === 3 ? box3(mesh.vertices) : undefined
const plane = shallowRef<SlicePlane | undefined>(box ? sliceFromUrl(props.slice, box) : undefined)
/** The slice as the URL holds it; empty in 2D. */
const sliceText = computed(() => (plane.value ? formatSlice(plane.value) : ''))
watch(
  () => props.slice,
  (text) => {
    if (!box || (text ?? '') === sliceText.value) return
    plane.value = sliceFromUrl(text, box)
  },
)
/** The slice bar moved the plane: reported; a new axis fits every panel to its extent. */
function moveSlice(next: SlicePlane): void {
  const axis = plane.value?.axis
  plane.value = next
  if (next.axis !== axis) camera.fit()
  emit('slice', sliceText.value)
}
// a slice clamped, or given as none, leaves the address as the view shows it
if (box && props.slice !== undefined && sliceText.value !== props.slice) {
  emit('slice', sliceText.value)
}
/** The slice's axis: what the cells of the pinned points depend on (not its position). */
const sliceAxis = computed(() => plane.value?.axis ?? 2)
/** The tetrahedra the slice shown cuts, once settled: none says so over the canvas. */
const sliceSlots = ref<number>()
// another plane: unknown until its slice settles, so that no note of the last one stays
watch(plane, () => {
  sliceSlots.value = undefined
})

// the 3D view of a 3D result: the view, its mode, the clip and its side, the camera
type Param3d =
  'view' | 'mode' | 'cam' | 'clip' | 'side' | 'iso' | 'trees' | 'vop' | 'wtrees' | FlowParam
const view = ref<View>(parseView(props.view).value)
const mode = ref<Mode3d>(parseMode(props.mode).value)
const clip = ref(parseClip(props.clip).value)
const side = ref<Side>(parseSide(props.side).value)
/**
 * What the URL gave that the view does not know, by parameter: said (in either view) until the
 * user chooses that one again.
 */
const urlNotes = ref<Partial<Record<Param3d, string>>>({})
/** `name` of the URL said as `note` (none: nothing to say). */
function noteOf(name: Param3d, note: string): void {
  const others = Object.fromEntries(
    Object.entries(urlNotes.value).filter(([key]) => key !== name),
  ) as Partial<Record<Param3d, string>>
  urlNotes.value = note ? { ...others, [name]: note } : others
}
/** The kept part of the mesh, which the default view of the 3D view fits. */
const kept = () =>
  box && plane.value ? keptBox(box, plane.value, clip.value, side.value) : undefined
/** The boundary surface of the mesh (shared with the renderers), once found for the 3D view. */
let surface: Surface | undefined
/** The points of the kept part which its default view fits, of the clip they were found for. */
let keptAt: { key: string; points: Float64Array } | undefined
/**
 * The default view of the kept part at `aspect`: about the centre of its box, fitted to its
 * geometry (`keptPoints` of the boundary surface, found again only when the clip changed since);
 * to its box until the surface is found, which fits it again (before its first frame, which
 * waits for the surface too).
 */
function defaultView(aspect: number): Orbit {
  const at = plane.value
  const b = kept() ?? box ?? { min: [0, 0, 0], max: [0, 0, 0] }
  const centre: Orbit['target'] = [
    (b.min[0] + b.max[0]) / 2,
    (b.min[1] + b.max[1]) / 2,
    (b.min[2] + b.max[2]) / 2,
  ]
  if (!at || !surface) return fitOrbit(centre, corners(b).flat(), aspect)
  const key = `${formatSlice(at)}:${String(clip.value)}:${side.value}`
  if (keptAt?.key !== key) {
    const { segments } = surface.edges
    keptAt = { key, points: keptPoints(mesh.vertices, segments, at, clip.value, side.value) }
  }
  return fitOrbit(centre, keptAt.points, aspect)
}
const orbit = box ? new OrbitLink(defaultView, parseOrbit(props.cam, box)) : undefined
/** What the renderers of the 3D view tell about their picture (Renderer3d.notices), by panel. */
const notice3d = ref<Record<string, readonly string[]>>({})
const is3d = computed(() => view.value === '3d' && !!plane.value)

// the perfusion over the view: its pressure lines and flow arrows (of a result with a perfusion;
// one without ignores them), the legend's key of them
const { plines, arrows, aop } = useFlowView(
  () => (source.flow ? props : {}),
  (name, text) => {
    report(name, text)
  },
  noteOf,
)
/** The controls of the perfusion: of a result with one, in the 2D and the 3D view alike. */
const flowShown = source.flow !== undefined
/** The pressure lines of the result's pressure (none without a perfusion). */
const pressureLinesOfSource = pressureLinesOf(source.flow)
/** The pressure lines drawn: in the 3D view, of the result's pressure, while on. */
const pressureLinesDrawn = computed(() =>
  is3d.value && plines.value ? pressureLinesOfSource : undefined,
)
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
        orbit?.refit()
      },
      () => {
        // left (aborted), or failed: the renderers say why, the view fits the box meanwhile
      },
    )
  },
  { immediate: true },
)
onBeforeUnmount(() => surfaceWanted?.abort())
/** Reports a choice of the 3D view as the address holds it. */
function report(name: Param3d, text: string): void {
  if (name === 'view') emit('view', text)
  else if (name === 'mode') emit('mode', text)
  else if (name === 'cam') emit('cam', text)
  else if (name === 'clip') emit('clip', text)
  else if (name === 'iso') emit('iso', text)
  else if (name === 'trees') emit('trees', text)
  else if (name === 'vop') emit('vop', text)
  else if (name === 'wtrees') emit('wtrees', text)
  else if (name === 'plines') emit('plines', text)
  else if (name === 'arrows') emit('arrows', text)
  else if (name === 'aop') emit('aop', text)
  else emit('side', text)
}
// the vessel trees of the 3D view: those shown and their opacity, in the address
const vesselTrees = source.vessels?.trees ?? []
const vessels = vesselView(
  vesselTrees,
  () => ({ trees: props.trees, vop: props.vop, wtrees: props.wtrees }),
  report,
  noteOf,
)
/** The trees of the tool bar: each with its name and swatch. */
const treeChoices = vesselTrees.map((name) => {
  const [r, g, b] = treeColour(name, vesselTrees)
  return { name, label: treeLabel(name), colour: `rgb(${String(r)}, ${String(g)}, ${String(b)})` }
})
/** The vessel's segment under the pointer in the 3D view. */
const hoverVessel = shallowRef<VesselHit>()
if (box) {
  // what is not a view, a mode, a clip, a side or a camera leaves the address as the view shows
  // it, and a note
  const parsed = [
    ['view', props.view, parseView(props.view)],
    ['mode', props.mode, parseMode(props.mode)],
    ['clip', props.clip, parseClip(props.clip)],
    ['side', props.side, parseSide(props.side)],
  ] as const
  for (const [name, given, { value, note }] of parsed) {
    const shown = typeof value === 'boolean' ? (value ? 'on' : 'off') : value
    if (given !== undefined && given !== shown) report(name, shown)
    noteOf(name, note)
  }
  if (props.cam !== undefined && !orbit?.current) {
    report('cam', '')
    if (props.cam) noteOf('cam', camNote(props.cam))
  }
}
// the host's choices: shown, not reported back (the host knows them); what the view reported
// itself comes back as it shows it, which changes nothing (nor its note)
watch(
  () => props.view,
  (text) => {
    if (!box || text === view.value) return
    const { value, note } = parseView(text)
    view.value = value
    noteOf('view', note)
  },
)
watch(
  () => props.mode,
  (text) => {
    if (text === mode.value) return
    const { value, note } = parseMode(text)
    mode.value = value
    if (box) noteOf('mode', note)
  },
)
watch(
  () => props.clip,
  (text) => {
    if (text === (clip.value ? 'on' : 'off')) return
    const { value, note } = parseClip(text)
    clip.value = value
    if (box) noteOf('clip', note)
  },
)
watch(
  () => props.side,
  (text) => {
    if (text === side.value) return
    const { value, note } = parseSide(text)
    side.value = value
    if (box) noteOf('side', note)
  },
)
/**
 * The camera as the address holds it: the host's (none for one which is none), or the last
 * reported.
 */
let camText = parseOrbit(props.cam, box) ? (props.cam ?? '') : ''
watch(
  () => props.cam,
  (text) => {
    if (!orbit || (text ?? '') === camText) return
    camText = text ?? ''
    const o = parseOrbit(text, box)
    if (o) orbit.set(o)
    else orbit.reset()
    noteOf('cam', o || !text ? '' : camNote(text))
  },
)
/** The camera moved: reported a few times a second at most, the default view as none. */
const reportCam = throttle(() => {
  const o = orbit?.current
  const text = !o || orbit.fitted ? '' : formatOrbit(o)
  if (text === camText) return
  camText = text
  noteOf('cam', '')
  emit('cam', text)
}, 250)
// the default view fitted the part the clip kept: once the clip moves, it is a view of its own,
// which the address keeps and a resize leaves as it is
watch([plane, clip, side], () => {
  if (!orbit?.fitted || !orbit.current) return
  orbit.unfit()
  reportCam()
})
const viewPanels = ref<HTMLDivElement>()
const offOrbit = orbit?.on((o) => {
  // the orbit the panels are to show, for the tests and a curious reader: no render of the shell
  if (viewPanels.value) viewPanels.value.dataset.cam = formatOrbit(o)
  reportCam()
})
onMounted(() => {
  const o = orbit?.current
  if (o && viewPanels.value) viewPanels.value.dataset.cam = formatOrbit(o)
})
function chooseView(next: View): void {
  if (next === view.value) return
  view.value = next
  noteOf('view', '')
  hover.value = undefined
  hover3d.value = undefined
  hoverVessel.value = undefined
  hoverPanel.value = undefined
  sliceSlots.value = undefined
  notice3d.value = {}
  report('view', next)
}
function chooseMode(next: Mode3d): void {
  const opened = next === 'iso' && mode.value !== 'iso'
  mode.value = next
  noteOf('mode', '')
  report('mode', next)
  // the iso mode opens on the default levels of every panel, but for those the user entered
  if (opened) resetIso()
}
function chooseClip(next: boolean): void {
  clip.value = next
  noteOf('clip', '')
  report('clip', next ? 'on' : 'off')
}
function chooseSide(next: Side): void {
  side.value = next
  noteOf('side', '')
  report('side', next)
}
/** The fit of the tool bar: every panel's whole mesh, the default view in 3D. */
function fitView(): void {
  if (is3d.value) orbit?.reset()
  else camera.fit()
}
/**
 * What the panels show besides their values, as they report it once drawn: the slice (`z:150`),
 * or in the 3D view the clip (`3d:z:150:below`).
 */
const sceneText = computed(() =>
  is3d.value && plane.value ? scene3d(plane.value, clip.value, side.value) : sliceText.value,
)

// the cell at a point: the triangle under it, or the tetrahedron at a 3D point
const locator = dimension === 2 ? new Locator(mesh) : undefined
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

// the variables: fields, cell values, the steady pressure of a perfusion, the fixed properties
const layers = computed<LayerOption[]>(() => [
  ...meta.value.fields.map((f) => ({
    key: `field:${f.id}`,
    kind: 'field' as const,
    id: f.id,
    units: f.units,
  })),
  ...meta.value.cell_values.map((name) => ({
    key: `cells:${name}`,
    kind: 'cells' as const,
    id: name,
    units: '',
  })),
  ...(source.flow
    ? [{ key: 'flow:pressure', kind: 'flow' as const, id: 'pressure', units: PRESSURE_UNITS }]
    : []),
  ...propertyOptions(source.properties),
])
/** The keys of the variables shown, a panel each, in their order. */
const selected = ref<string[]>(selectionOf(props.vars, layers.value))
watch(
  () => props.vars,
  (text) => {
    const keys = parseVars(text, layers.value)
    if (keys.length > 0 && keys.join() !== selected.value.join()) selected.value = keys
  },
)
watch(selected, (keys) => {
  emit('vars', formatVars(keys, layers.value))
})
// names the store does not have leave the address as they left the view
if (props.vars !== undefined && formatVars(selected.value, layers.value) !== props.vars) {
  emit('vars', formatVars(selected.value, layers.value))
}

// what the panels share; looping and the edges are the session's (they stay for the next store)
const session = useSession()
const t = ref(0)
// the time of `time`: the output time nearest it (the run's nearest end outside it), shown once
// it is written; until then the last written one, as a growing run reaches it. A move of the
// time by the user, or playback, ends the wait.
/** The index of the output time asked for and not written yet. */
let wanted: number | undefined
/** Shows the time of `text` (s), as far as it is written. */
function askTime(text: string | undefined): void {
  const seconds = parseTime(text)
  const index = seconds === undefined ? undefined : snapTime(source.times, seconds)
  // a time snapped, or one which is no time, leaves the address as the view shows it
  const shown = index === undefined ? '' : formatTimeParam(source.times[index] ?? 0)
  if (text !== undefined && shown !== text) emit('time', shown)
  wanted = index
  reachTime()
}
/** The time asked for, or the last written before it; done once it is written. */
function reachTime(): void {
  if (wanted === undefined) return
  t.value = Math.min(wanted, Math.max(written.value - 1, 0))
  if (wanted < written.value) wanted = undefined
}
/** The time shown as the URL holds it, s. */
const timeText = () => formatTimeParam(source.times[t.value] ?? 0)
/** The user moved the time: shown and reported. */
function moveTime(next: number): void {
  wanted = undefined
  t.value = next
  if (!playing.value) emit('time', timeText())
}
const opacity = ref(1)
const edges = toRef(session, 'edges')
// in the store's order; a 3D result's slice outlines the tags of the facets (the walls)
const tagNames = meta.value.tags
  .map((tag) => tag.name)
  .filter((name) =>
    dimension === 3 ? mesh.facets.some((tag) => tag.name === name) : hasTag(mesh, name),
  )
/** The tags drawn, in that order, whatever order they were switched on in. */
const tagsShown = computed(() => tagNames.filter((name) => tags.value.includes(name)))
// the outlines of the walls (the tags of the edges) are on at first, the areas off
const tags = ref(mesh.facets.map((tag) => tag.name))
const playing = ref(false)
// playing ends the wait for a time asked for; pausing reports the time playback stopped at
watch(playing, (on) => {
  if (on) wanted = undefined
  else emit('time', timeText())
})
askTime(props.time)
watch(
  () => props.time,
  (text) => {
    if ((text ?? '') !== timeText()) askTime(text)
  },
)
const loop = toRef(session, 'loop')
const speed = ref(2)
const camera = new CameraLink()
/** A load of the store's values failed (cleared by the next which succeeds). */
const frameError = ref('')
/** Looking for new times failed (cleared by the next refresh which succeeds). */
const refreshError = ref('')

// the probe and the pinned points: one for all panels. The probe is a point of the canvas (of
// the slice's plane in 3D), its 3D point that on the plane.
const hover = shallowRef<[number, number]>()
/** The probe's 3D point in the 3D view: the point of the surface under the pointer. */
const hover3d = shallowRef<[number, number, number]>()
/** The panel the pointer is over: the others mark the probe's point. */
const hoverPanel = ref<string>()
const hoverPoint = computed<Point | undefined>(() => {
  if (is3d.value) return hover3d.value
  const uw = hover.value
  if (!uw) return undefined
  return plane.value ? onPlane(uw, plane.value) : uw
})
const hoverHit = computed(() => (hoverPoint.value ? locate(hoverPoint.value) : undefined))
/** The pinned points, by number: only points of the mesh. */
const points = shallowRef<Pin[]>([])
/** Why a point was not pinned (off the mesh, the most pinned), until the points change. */
const pinNote = ref('')
/** The point whose marker, lines and entry are highlighted (hovered or focused). */
const highlight = ref<number>()
const pinHits = computed<PinnedHit[]>(() =>
  points.value.flatMap((p) => {
    const hit = locate(p.um)
    return hit ? [{ key: pinKey(p), hit }] : []
  }),
)
const onMesh = (um: readonly number[]) => locate(um) !== undefined
/**
 * The points of `text` (the URL's or the host's): those the session holds when it holds these,
 * with their numbers (another store, another run), else numbered anew in their order; those on
 * the mesh, at most MAX_PINS. What was dropped goes to `pinNote`.
 */
function pinsOf(text: string | undefined): Pin[] {
  const kept = session.pins
  if (kept && formatPins(kept) === (text ?? '')) {
    const mine = kept.filter((p) => p.um.length === dimension)
    const on = mine.filter((p) => onMesh(p.um))
    const off = mine.length - on.length
    const notes = [
      otherDimension(
        kept.filter((p) => p.um.length !== dimension).map((p) => p.um),
        dimension,
      ),
    ]
    if (off === 1) notes.push(OFF_MESH)
    if (off > 1) notes.push(`${String(off)} pinned points are off the mesh.`)
    pinNote.value = notes.filter(Boolean).join(' ')
    return on
  }
  const { pins, note } = pinsFromUrl(text, dimension, onMesh)
  pinNote.value = note
  return pins
}
points.value = pinsOf(props.pins)
// the host's points: shown, not reported back (the host knows them)
watch(
  () => props.pins,
  (text) => {
    if ((text ?? '') !== formatPins(points.value)) points.value = pinsOf(text)
  },
)
watch(
  points,
  (next) => {
    session.pins = next
    if (highlight.value !== undefined && !next.some((p) => p.n === highlight.value)) {
      highlight.value = undefined
    }
  },
  { immediate: true },
)
// points the mesh does not have leave the address as they left the view
if (props.pins !== undefined && formatPins(points.value) !== props.pins) {
  emit('pins', formatPins(points.value))
}

/** The user's points: shown, and reported. */
function commit(next: Pin[]): void {
  say('')
  points.value = next
  emit('pins', formatPins(next))
}

/** `text` in the status of the points: said again when it is said again. */
function say(text: string): void {
  pinNote.value = ''
  if (text) {
    void nextTick(() => {
      pinNote.value = text
    })
  }
}

/**
 * A click on the mesh pins its point (on the slice's plane in 3D), unless it is off the mesh or
 * the most are pinned.
 */
function pinAt(uw: [number, number]): void {
  const um: Point = plane.value ? onPlane(uw, plane.value) : uw
  if (!onMesh(um)) {
    say(OFF_MESH)
    return
  }
  const next = addPin(points.value, um)
  if (next) commit(next)
  else say(tooMany())
}

/**
 * A click in the 3D view pins the point of the surface under it (rounded as the URL holds it, on
 * the mesh), unless there is none or the most are pinned.
 */
function pinAt3d(picked: Picked | undefined): void {
  const um = picked && pointOnMesh(picked.um, picked.ray, onMesh, picked.reach)
  if (!um) {
    say(OFF_MESH)
    return
  }
  const next = addPin(points.value, um)
  if (next) commit(next)
  else say(tooMany())
}

/** Removes point `n`; all of them without one. */
function unpin(n?: number): void {
  commit(n === undefined ? [] : removePin(points.value, n))
}

/** The loading of the slide's tiles, by panel. */
const slideStates = ref<Record<string, SlideState>>({})
// the panels, one per selected variable: made when it is selected, freed when it is not
const panels = shallowRef<Panel[]>([])
const context = {
  source,
  loader,
  cellIndex,
  written,
  t,
  slice: sceneText,
  hoverHit,
  pins: pinHits,
  fail: failFrame,
  loaded: () => {
    frameError.value = ''
  },
  scales: session.scales,
}
watch(
  selected,
  (keys) => {
    const before = new Map(panels.value.map((p) => [p.key, p]))
    const next: Panel[] = []
    for (const key of keys) {
      const layer = layerOf(key)
      if (!layer) continue
      next.push(before.get(key) ?? createPanel(key, layer, context))
      before.delete(key)
    }
    for (const gone of before.values()) gone.dispose()
    // the slide states of the panels which went go with them
    slideStates.value = Object.fromEntries(
      Object.entries(slideStates.value).filter(([key]) => keys.includes(key)),
    )
    panels.value = next
  },
  { immediate: true },
)

// the levels of the iso-surfaces, by panel (iso.ts; a panel not there has the default): from the
// URL in panel order, set to the default when the iso mode opens (but for those the user
// entered); the default ones at 25, 50 and 75 % of the panel's colour range, following it
const isoSlots = shallowRef<Record<string, readonly IsoSlot[]>>({})
/**
 * The levels the user entered (or emptied), by panel and slot: in this view, or in the one a
 * link holds (whose numbers and `off` were entered, the default ones being empty there); kept
 * when the iso mode opens again.
 */
let isoEntered: Record<string, readonly boolean[]> = {}
const slotsOf = (key: string): readonly IsoSlot[] => isoSlots.value[key] ?? DEFAULT_ISO
/** Panel `p`'s levels, the `auto` ones in its colour range now (none in a range of no width). */
const isoSlotsOf = (p: Panel): IsoSlot[] => autoLevels(slotsOf(p.key), p.range)
/** The levels drawn of panel `p`. */
const isoOf = (p: Panel) => isoLevels(isoSlotsOf(p))
/** The keys of the panels, in their order. */
const panelKeys = () => selected.value.filter((key) => layerOf(key))
/** The levels as the URL holds them. */
const isoText = () => formatIso(panelKeys().map(slotsOf))
/** The levels as the address holds them: the host's, or the last reported. */
let isoReported = props.iso ?? ''
/** The levels of `text` (the URL's or the host's), said when they are not all levels. */
function isoFrom(text: string | undefined): void {
  const keys = panelKeys()
  const { value, note } = parseIso(text, keys.length)
  isoSlots.value = Object.fromEntries(keys.map((key, k) => [key, value[k] ?? DEFAULT_ISO]))
  isoEntered = Object.fromEntries(
    keys.map((key) => [key, slotsOf(key).map((slot) => slot !== 'auto')]),
  )
  if (box) noteOf('iso', note)
}
/** The levels `next`, reported when the address changes with them. */
function setIso(next: Record<string, readonly IsoSlot[]>): void {
  isoSlots.value = next
  const text = isoText()
  if (text === isoReported) return
  isoReported = text
  report('iso', text)
}
/** The user set level `k` of the panel of `key`. */
function editIso(key: string, k: number, slot: IsoSlot): void {
  const slots = [...slotsOf(key)]
  slots[k] = slot
  const entered = DEFAULT_ISO.map((_, j) => isoEntered[key]?.[j] ?? false)
  entered[k] = true
  isoEntered = { ...isoEntered, [key]: entered }
  noteOf('iso', '')
  setIso({ ...isoSlots.value, [key]: slots })
}
/** Every panel's levels back to the default, but for those the user entered: they stay. */
function resetIso(): void {
  setIso(
    Object.fromEntries(
      panelKeys().map((key) => [
        key,
        slotsOf(key).map((slot, k) => (isoEntered[key]?.[k] ? slot : 'auto')),
      ]),
    ),
  )
}
isoFrom(props.iso)
// levels which are none, or of panels not there, leave the address as the view shows them
if (box && props.iso !== undefined && isoText() !== props.iso) {
  isoReported = isoText()
  report('iso', isoReported)
}
watch(
  () => props.iso,
  (text) => {
    if ((text ?? '') === isoText()) return
    isoReported = text ?? ''
    isoFrom(text)
  },
)
/**
 * The iso-surfaces each panel drew last: of the values (their key) and levels (`1,2,3`), their
 * triangles, and when none the span of the field they are of (the renderer's `fieldSpan`).
 */
const isoCounts = shallowRef<
  Record<
    string,
    | { values: string; levels: string; triangles: number; span: [number, number] | undefined }
    | undefined
  >
>({})
// another panel, or one gone: the levels of those there (a new variable's the default), in the
// address
watch(selected, () => {
  const keys = new Set(panelKeys())
  const kept = <T,>(record: Record<string, T>) =>
    Object.fromEntries(Object.entries(record).filter(([key]) => keys.has(key)))
  setIso(kept(isoSlots.value))
  isoCounts.value = kept(isoCounts.value)
  isoEntered = kept(isoEntered)
})
/**
 * Why panel `p` draws no iso-surface, when its levels draw none of the values it has at the time
 * shown: `No iso-surface of S at 16 min: its values lie between 0.200 mM and 0.400 mM.` (or `are
 * uniform there (0.500 mM)`; `averaged to the vertices` for cell values); else ''.
 */
function noIsoNote(p: Panel): string {
  const frame = p.frame
  const values = p.meshValues
  const levels = isoOf(p)
  const drawn = isoCounts.value[p.key]
  if (!is3d.value || mode.value !== 'iso' || !frame || !values) return ''
  if (levels.length === 0 || !drawn || drawn.triangles > 0 || drawn.values !== values.key) return ''
  const extent = drawn.span
  if (drawn.levels !== levels.join() || !extent) return ''
  const units = unitsOf(p.key)
  const digits = distinctDigits(extent)
  const [a, b] = extent.map((v) => formatQuantity(v, units, digits))
  const at = formatTime(source.times[frame.t] ?? 0, unit)
  const which = values.kind === 'nodal' ? 'its values' : 'its values averaged to the vertices'
  const where = uniformSpan(extent)
    ? `are uniform there (${formatQuantity(extent[0], units)})`
    : `lie between ${a ?? ''} and ${b ?? ''}`
  return `No iso-surface of ${labelOf(p.key)} at ${at}: ${which} ${where}.`
}
/**
 * Why panel `p` has no default levels, when its colour range has no width: `S is uniform at all
 * times (0.500 mM): it has no default iso levels.` (`at the 2 times written so far` while a store
 * is written or a run computed, `at 0 s` for the range of the time shown, `The colour range of S
 * has no width` for one entered); else ''.
 */
function uniformNote(p: Panel): string {
  const [lo, hi] = p.range
  if (!is3d.value || mode.value !== 'iso' || !hasAuto(slotsOf(p.key))) return ''
  if (!p.frame || !uniformSpan([lo, hi])) return ''
  const name = labelOf(p.key)
  const value = formatQuantity(lo, unitsOf(p.key))
  if (p.rangeMode === 'fixed') {
    return `The colour range of ${name} has no width (${value}): it gives no default iso levels.`
  }
  if (p.rangeMode === 'time') {
    const at = formatTime(source.times[p.frame.t] ?? 0, unit)
    return (
      `${name} is uniform at ${at} (${value}): its default iso levels, of the colour range of ` +
      'this time, are drawn at the times where it varies.'
    )
  }
  if (meta.value.complete) {
    return `${name} is uniform at all times (${value}): it has no default iso levels.`
  }
  const n = written.value
  const times = n === 1 ? 'the one time' : `the ${String(n)} times`
  const so = source.kind === 'live' ? 'computed so far' : 'written so far'
  return `${name} is uniform at ${times} ${so} (${value}): it has no default iso levels yet.`
}

/**
 * The span of the field of each panel's cloud in the volume mode (the renderer's `fieldSpan`, for
 * cell values of their average at the vertices), of the values (their key) it drew.
 */
const volumeSpans = shallowRef<
  Record<string, { values: string; extent: [number, number] | undefined } | undefined>
>({})
watch(selected, () => {
  const keys = new Set(panelKeys())
  volumeSpans.value = Object.fromEntries(
    Object.entries(volumeSpans.value).filter(([key]) => keys.has(key)),
  )
})
/**
 * Why panel `p` draws no cloud in the volume mode, when the values it has at the time shown lie
 * at or below the low end of its colour range (where the cloud is clear): `No cloud of S at 16
 * min: its values lie at or below 0.20 mM, the low end of the colour range.` (`averaged to the
 * vertices` for cell values); else ''.
 */
function noCloudNote(p: Panel): string {
  const frame = p.frame
  const values = p.meshValues
  if (!is3d.value || mode.value !== 'volume' || !frame || !values) return ''
  const span = volumeSpans.value[p.key]
  const extent = span?.values === values.key ? span.extent : undefined
  if (!extent) return ''
  const [lo, hi] = p.range
  // a range of no width puts its value in the middle (the cloud's shader)
  if (hi > lo ? extent[1] > lo : extent[1] >= lo) return ''
  const at = formatTime(source.times[frame.t] ?? 0, unit)
  const which = values.kind === 'nodal' ? 'its values' : 'its values averaged to the vertices'
  const below = hi > lo ? 'at or below' : 'below'
  return (
    `No cloud of ${labelOf(p.key)} at ${at}: ${which} lie ${below} ` +
    `${formatQuantity(lo, unitsOf(p.key))}, the low end of the colour range.`
  )
}

const optionOf = (key: string) => layers.value.find((l) => l.key === key)
const labelOf = (key: string) => {
  const option = optionOf(key)
  return option?.label ?? option?.id ?? ''
}
const unitsOf = (key: string) => optionOf(key)?.units ?? ''

// the layout of the panels: by their number, and the width of their room
const stage = ref<HTMLDivElement>()
const stageWidth = ref(0)
let stageObserver: ResizeObserver | undefined
onMounted(() => {
  // before the first paint (a ResizeObserver reports before it): no jump of the layout
  stageObserver = new ResizeObserver(([entry]) => {
    if (entry) stageWidth.value = entry.contentRect.width
  })
  if (stage.value) stageObserver.observe(stage.value)
})
const grid = computed(() => panelGrid(panels.value.length, stageWidth.value))
/** The cells of the grid which no panel takes. */
const spare = computed(() => grid.value.cols * grid.value.rows - panels.value.length)

// the slide under the mesh
const slideSource = shallowRef<SlideSource>()
const slideOpening = ref(false)
/** The slide is not shown: it could not be opened, or it is not the result's. */
const slideError = ref('')
const slideOn = ref(true)
const brightness = ref(0)
const contrast = ref(1)
const slideOpacity = ref(1)
const slideDisplay = computed(() => ({
  brightness: brightness.value,
  contrast: contrast.value,
  opacity: slideOpacity.value,
}))
/** The panels share the bytes of the tiles on the GPU: each shows its part of the room. */
const slideCache = computed(() => SLIDE_CACHE_BYTES / Math.max(panels.value.length, 1))
/** The mesh's opacity once a slide is under it: the slide shows through. */
const OPACITY_OVER_SLIDE = 0.6
let slideRequest = 0
watch(
  () => props.slide,
  async (url) => {
    const mine = ++slideRequest
    slideSource.value = undefined
    slideError.value = ''
    if (!url) return
    slideOpening.value = true
    try {
      const opened = await openSlide(url)
      if (mine !== slideRequest) return
      const mismatch = slideMismatch(meta.value, opened)
      if (mismatch) {
        slideError.value = message(mismatch)
        return
      }
      // a tile all panels show loads once
      slideSource.value = shareTiles(opened)
      opacity.value = Math.min(opacity.value, OPACITY_OVER_SLIDE)
    } catch (e) {
      if (mine === slideRequest) slideError.value = message(e)
    } finally {
      if (mine === slideRequest) slideOpening.value = false
    }
  },
  { immediate: true },
)
const slideStateList = computed(() =>
  panels.value.flatMap((p) => {
    const state = slideStates.value[p.key]
    return state ? [state] : []
  }),
)

/** Every panel shows the frame of the time shown. */
const allDrawn = computed(() => panels.value.every((p) => p.drawn === frameKey(p.layer, t.value)))

// playback: one output time after the other, each once every panel shows it; after the last, the
// first again while looping
let timer: ReturnType<typeof setTimeout> | undefined
let lastStep = 0
watch(playing, (on) => {
  for (const p of panels.value) p.stopAhead()
  if (!on) return
  if (t.value >= written.value - 1) t.value = 0
  lastStep = performance.now()
})
watch([playing, allDrawn, speed, t, written, loop], step)

function step(): void {
  clearTimeout(timer)
  timer = undefined
  if (!playing.value) return
  const next = nextTime(t.value, written.value, loop.value)
  if (next === undefined) {
    playing.value = false
    return
  }
  if (!allDrawn.value) return
  // the next frames ahead, so that they are there in time
  const after = nextTime(next, written.value, loop.value)
  for (const p of panels.value) p.prefetch(after === undefined ? [next] : [next, after])
  const wait = Math.max(0, lastStep + 1000 / speed.value - performance.now())
  timer = setTimeout(() => {
    lastStep = performance.now()
    const to = nextTime(t.value, written.value, loop.value)
    if (to === undefined) playing.value = false
    else t.value = to
  }, wait)
}

// a store which is still written: refresh on request, and every few seconds until complete
const REFRESH_MS = 5000
let refreshing: Promise<void> | undefined
let polling: ReturnType<typeof setTimeout> | undefined
let alive = true
const busyLoads = ref(0)
const offBusy = loader.onBusy(() => (busyLoads.value = loader.busy))
const offChange = source.on('change', () => {
  const was = written.value
  meta.value = source.meta
  written.value = source.written()
  // the time asked for once it is written; else, at the last written time, the view follows
  // the new ones
  if (wanted !== undefined) reachTime()
  else if (!playing.value && was > 0 && t.value === was - 1 && written.value > was) {
    t.value = written.value - 1
  }
})

/** One refresh at a time: the button and the polling share it. */
function refresh(): Promise<void> {
  refreshing ??= source
    .refresh()
    .then(
      () => {
        refreshError.value = ''
      },
      (e: unknown) => {
        refreshError.value = message(e)
      },
    )
    .finally(() => {
      refreshing = undefined
    })
  return refreshing
}

function poll(): void {
  // a live source grows by itself
  if (!alive || meta.value.complete || source.kind === 'live') return
  polling = setTimeout(() => {
    void refresh().then(poll)
  }, REFRESH_MS)
}
poll()

onBeforeUnmount(() => {
  alive = false
  clearTimeout(timer)
  clearTimeout(polling)
  stageObserver?.disconnect()
  for (const p of panels.value) p.dispose()
  offBusy()
  offChange()
  offOrbit?.()
  reportCam.flush()
})

/** A failed load (not a cancelled one): shown over the canvas. */
function failFrame(e: unknown): void {
  if (isAbort(e)) return
  frameError.value = message(e)
}

/** An error as a sentence. */
function message(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e)
  const capital = text.charAt(0).toUpperCase() + text.slice(1)
  return /[.!?]$/.test(capital) ? capital : `${capital}.`
}

function onHover(key: string, um: [number, number] | null): void {
  hover.value = um ?? undefined
  hoverPanel.value = um ? key : undefined
}

/** The probe in the 3D view: the point of the surface under the pointer, on the mesh. */
function onHover3d(key: string, picked: Picked | null): void {
  const um = picked ? pointOnMesh(picked.um, picked.ray, onMesh, picked.reach) : undefined
  hover3d.value = picked ? ((um as [number, number, number] | undefined) ?? picked.um) : undefined
  hoverPanel.value = picked ? key : undefined
  hoverVessel.value = picked?.vessel
}

function onSlide(key: string, state: SlideState): void {
  slideStates.value = { ...slideStates.value, [key]: state }
}

/** What a slide resampled onto the result's frame is, beside its name; none for its own slide. */
const slideNote = computed(() =>
  slideSource.value ? registeredNote(slideSource.value) : undefined,
)

/** The slide shown under the mesh, for the About panel: its name and the whole of the note. */
const aboutSlide = computed(() =>
  slideSource.value
    ? { name: shownSlideName(meta.value, slideSource.value), note: slideNote.value?.full }
    : undefined,
)

const status = computed<ViewerStatus>(() => {
  const list = panels.value
  const behind = written.value > 0 && list.some((p) => !p.current)
  const slideBusy =
    slideOpening.value || (slideSource.value && slideStateList.value.some((s) => s.loading > 0))
  return {
    drawn: list.every((p) => p.drawn) ? list.map((p) => p.drawn).join(' ') : '',
    drawnRange: list.every((p) => p.drawnRange) ? list.map((p) => p.drawnRange).join(' ') : '',
    drawnSlice: list.every((p) => p.drawnSlice) ? list.map((p) => p.drawnSlice).join(' ') : '',
    busy:
      busyLoads.value > 0 ||
      list.some((p) => p.frameLoading || p.scanning) ||
      behind ||
      !!slideBusy,
  }
})
watch(
  status,
  (s) => {
    emit('status', s)
  },
  { immediate: true },
)

/** Reading the totals failed (TotalsPlot), until a read succeeds again. */
const totalsError = ref('')
/** Reading the run information failed (RunAbout), until a read succeeds again. */
const aboutError = ref('')
/** What went wrong, over the canvases: loading values, looking for new times, the slide. */
const stageErrors = computed(() => {
  const tileError = slideSource.value ? slideStateList.value.find((s) => s.error)?.error : undefined
  return [
    ...new Set([
      frameError.value,
      refreshError.value,
      slideError.value,
      totalsError.value,
      aboutError.value,
      tileError ? message(tileError) : '',
    ]),
  ].filter(Boolean)
})
// the flow arrows of the 3D view of a result with a perfusion: the legend of their scale (that
// of the renderers: arrows.ts)
const flow3d = dimension === 3 ? source.flow : undefined
const velocity = flow3d?.velocity
const hasArrows = computed(() => is3d.value && velocity !== undefined)
/** What each panel of the 3D view draws of the arrows (MeshView3d's `arrows`), by panel. */
const arrowsShown = ref<Record<string, ArrowsShown | undefined>>({})
/** What each panel of the 2D view draws of the perfusion (MeshView's `flowKey`), by panel. */
const flowKeys = shallowRef<Record<string, FlowKey | undefined>>({})
/**
 * The arrows of panel `p` as its legend says them: those it draws, as its renderer scales them;
 * no flow at all said; nothing claimed of arrows not drawn (the camera on the kept side, opacity
 * 0, the cutaway without its clip).
 */
function arrowsOf(p: Panel): ArrowsOfPanel | undefined {
  if (!arrows.value) return undefined
  if (!is3d.value) {
    const key = flowKeys.value[p.key]
    if (!key) return undefined
    const where = key.slice ? 'slice' : 'plane'
    const scale = key.scale && { ...key.scale, vmax: key.vmax, spacing: key.spacing }
    return { scale, where }
  }
  if (!hasArrows.value) return undefined
  const shown = arrowsShown.value[p.key]
  if (shown?.scale && shown.count > 0 && shown.layout) {
    return { scale: shown.scale, where: shown.layout }
  }
  return shown?.vmax === 0 && shown.layout ? { scale: undefined, where: shown.layout } : undefined
}
/**
 * The legends of the perfusion drawn: one, or one per panel (named) where the panels' arrows
 * differ; the pressure lines' step in the first.
 */
const flowLegendsShown = computed(() => {
  const step = is3d.value
    ? pressureLinesDrawn.value?.step
    : plines.value
      ? Object.values(flowKeys.value).find((key) => key && key.levels.length > 0)?.step
      : undefined
  const lines = step !== undefined && Number.isFinite(step) ? step : undefined
  return flowLegends(
    lines,
    panels.value.map((p) => ({ key: p.key, arrows: arrowsOf(p) })),
    labelOf,
  )
})
/**
 * What the view tells beside them: what of the URL it does not know, what the 3D view cannot
 * draw.
 */
const stageNotices = computed(() => [...Object.values(urlNotes.value), ...panelNotices.value])
/**
 * What the panels of the 3D view tell: their renderers' sentences, each once, with the variables
 * of the panels which tell it when others do not; and why a panel draws no iso-surface or no
 * cloud.
 */
const panelNotices = computed(() => {
  if (!is3d.value) return []
  const told = groupNotices(
    panels.value.map((p) => ({ label: labelOf(p.key), sentences: notice3d.value[p.key] ?? [] })),
  )
  const none = panels.value
    .flatMap((p) => [noIsoNote(p) || uniformNote(p), noCloudNote(p)])
    .filter(Boolean)
  return [...told, ...none]
})

const T = source.times.length
/** After the count of the times: of how many, written to a store or computed in the browser. */
const progressText = computed(() =>
  meta.value.complete
    ? ' times'
    : ` of ${String(T)} times ${source.kind === 'live' ? 'computed' : 'written'}`,
)
/** The time of the frames shown (the first panel's: they show the same). */
const timeShown = computed(() =>
  formatTime(source.times[panels.value[0]?.frame?.t ?? 0] ?? 0, unit),
)
/** The study by name; the scene, and the slide it lies on, beside it. */
const title = computed(() => fileTitle(meta.value.study))
const facts = computed(() => {
  // the scene by name, unless it says nothing more (`scene.json`, or the study's name)
  const scene = fileTitle(meta.value.scene)
  const out =
    scene === 'scene' || scene === title.value
      ? []
      : [{ key: 'scene', value: scene, title: meta.value.scene }]
  const slide = meta.value.slide
  if (slide) out.push({ key: 'slide', value: slide.name, title: slide.name })
  const n = meta.value.refinements
  if (n > 0)
    out.push({ key: 'refined', value: `${String(n)}\u00d7`, title: `${String(n)} refinements` })
  return out
})

/** The slice in words: `the slice z = 300.0 µm`; empty in 2D. */
const sliceWords = computed(() =>
  plane.value
    ? `the slice ${AXIS_NAMES[plane.value.axis]} = ${formatPosition(plane.value.position)} µm`
    : '',
)

/** The 3D view in words: `in 3D, cut at z = 300.0 µm`. */
const view3dWords = computed(() =>
  plane.value && clip.value
    ? `in 3D, cut at ${AXIS_NAMES[plane.value.axis]} = ${formatPosition(plane.value.position)} µm`
    : 'in 3D',
)

/** What the mode of the 3D view draws of cell values averaged to the vertices; none: as they are. */
const averagedFor = computed(() =>
  !is3d.value
    ? undefined
    : mode.value === 'iso'
      ? 'the iso-surfaces'
      : mode.value === 'volume'
        ? 'the volume'
        : undefined,
)

/** The iso-surfaces of a panel in words, in the iso mode: `, iso-surfaces at 1, 2 and 3 mM`. */
function isoWords(p: Panel): string {
  if (mode.value !== 'iso') return ''
  const levels = isoOf(p)
  const last = levels.at(-1)
  if (last === undefined) return ', no iso-surface'
  const digits = distinctDigits(levels)
  const shown = levels.map((v) => formatNumber(v, digits))
  const list =
    shown.length === 1
      ? (shown[0] ?? '')
      : `${shown.slice(0, -1).join(', ')} and ${shown.at(-1) ?? ''}`
  const units = displayUnits(unitsOf(p.key))
  const at = `${list}${units ? `\u00a0${units}` : ''}`
  return `, ${levels.length === 1 ? 'an iso-surface' : 'iso-surfaces'} at ${at}`
}

/** A panel's canvas in words: the variable, the time, the colormap and its range. */
function describe(p: Panel): string {
  const name = labelOf(p.key)
  if (is3d.value) {
    if (!p.frame) return `The mesh of ${title.value} ${view3dWords.value}`
    const [lo, hi] = p.range
    const u = unitsOf(p.key)
    const none = noIsoNote(p) || uniformNote(p) || noCloudNote(p)
    const volume = mode.value === 'volume' ? ', as a cloud' : ''
    const at = isSteady(p.layer) ? '' : ` at ${timeShown.value},`
    return (
      `${readable(name)} ${view3dWords.value}${isoWords(p)}${volume},${at} ` +
      `${p.colormap} from ${formatQuantity(lo, u)} to ${formatQuantity(hi, u)}` +
      (none ? `. ${none}` : '')
    )
  }
  const where = plane.value ? sliceWords.value : 'the mesh'
  if (!p.frame) return `${plane.value ? 'The slice' : 'The mesh'} of ${title.value}`
  const [lo, hi] = p.range
  const u = unitsOf(p.key)
  const at = isSteady(p.layer) ? '' : ` at ${timeShown.value}`
  return (
    `${readable(name)} on ${where}${at}, ${p.colormap} from ` +
    `${formatQuantity(lo, u)} to ${formatQuantity(hi, u)}`
  )
}

/** The probe's rows: the pressure not among them, the probe's perfusion has it. */
const probeRows = computed<ProbeRow[]>(() =>
  panels.value
    .filter((p) => p.layer.kind !== 'flow')
    .map((p) => ({
      key: p.key,
      label: labelOf(p.key),
      units: unitsOf(p.key),
      value: p.probeValue,
    })),
)
/**
 * The perfusion for the probe, where the result has one: at the point under the pointer, else
 * at the pinned point highlighted.
 */
const flowProbe = computed(() => {
  const flow = source.flow
  if (!flow) return undefined
  const under = hoverHit.value
  if (under) return { dimension, at: flowAt(flow, dimension, under), pin: undefined }
  const pin = points.value.find((p) => p.n === highlight.value)
  const hit = pin && pinHits.value.find((h) => h.key === pinKey(pin))?.hit
  return {
    dimension,
    at: hit && flowAt(flow, dimension, hit),
    pin: pin?.n,
  }
})
/** The panels which have a time course: not those of a steady variable (the pressure). */
const coursePanels = computed(() => panels.value.filter((p) => !isSteady(p.layer)))
const courseSeries = computed<CourseSeries[]>(() =>
  coursePanels.value.map((p) => ({
    key: p.key,
    label: labelOf(p.key),
    units: unitsOf(p.key),
    lines: points.value.map((pin) => ({ n: pin.n, points: p.courses[pinKey(pin)] ?? [] })),
  })),
)
/** The loading of the time courses, while it goes on. */
const courseNote = computed(() => {
  if (coursePanels.value.length === 0) {
    return 'The variables shown are the same at every time: they have no time course.'
  }
  const progress = coursePanels.value.flatMap((p) => (p.courseProgress ? [p.courseProgress] : []))
  if (progress.length === 0) return ''
  const done = progress.reduce((sum, [d]) => sum + d, 0)
  const of = progress.reduce((sum, [, n]) => sum + n, 0)
  return `Loading ${String(done)} of ${String(of)} times…`
})
/** The colour of a tag of the mesh, as CSS: that of its outline (style.ts `tagColour`). */
const meshTagNames = tagNamesOf(mesh)
const swatch = (name: string) => `rgb(${tagColour(name, meshTagNames).join(' ')})`
</script>

<template>
  <div class="shell">
    <header class="head">
      <div class="title">
        <h1 :title="meta.study">{{ title }}</h1>
        <span v-for="fact in facts" :key="fact.key" class="fact" :title="fact.title">
          <span class="fact-key">{{ fact.key }}</span> {{ fact.value }}
        </span>
      </div>
      <div class="state">
        <!-- the count keeps the width of the largest, so that the text does not move -->
        <span class="status"
          ><span class="count" :style="{ width: `${String(T).length}ch` }">{{ written }}</span
          >{{ progressText }}</span
        >
        <button
          v-if="!meta.complete && source.kind === 'store'"
          type="button"
          class="button small"
          aria-label="Refresh"
          title="Look for new output times"
          @click="refresh"
        >
          Refresh
        </button>
      </div>
    </header>
    <ToolBar
      v-model:selected="selected"
      v-model:opacity="opacity"
      v-model:edges="edges"
      v-model:tags="tags"
      v-model:slide-on="slideOn"
      v-model:brightness="brightness"
      v-model:contrast="contrast"
      v-model:slide-opacity="slideOpacity"
      v-model:plines="plines"
      v-model:arrows="arrows"
      v-model:aop="aop"
      v-model:trees-shown="vessels.shown.value"
      v-model:vessel-opacity="vessels.opacity.value"
      v-model:whole-trees="vessels.whole.value"
      class="tools"
      :layers="layers"
      :tag-names="tagNames"
      :swatch="swatch"
      :slide-name="slideSource ? shownSlideName(meta, slideSource) : undefined"
      :slide-note="slideNote"
      :flow="flowShown"
      :trees="is3d ? treeChoices : []"
      @fit="fitView"
    />
    <div
      ref="stage"
      class="stage"
      :style="{ '--cols': String(grid.cols), '--rows': String(grid.rows) }"
      :class="{ several: panels.length > 1 }"
    >
      <div ref="viewPanels" class="view-panels">
        <div
          v-for="p in panels"
          :key="p.key"
          class="view-panel"
          :data-layer="p.key"
          :data-drawn="p.drawn"
        >
          <MeshView3d
            v-if="is3d && plane && orbit"
            :mesh="mesh"
            :values="p.meshValues"
            :colormap="p.colormap"
            :range="p.range"
            :opacity="opacity"
            :edges="edges"
            :tags="tags"
            :pins="points"
            :highlight="highlight"
            :cursor="hoverPanel === p.key ? undefined : hover3d"
            :orbit="orbit"
            :description="describe(p)"
            :slice="plane"
            :clip="clip"
            :side="side"
            :mode="mode"
            :iso="isoOf(p)"
            :flow="flow3d"
            :pressure-lines="pressureLinesDrawn !== undefined"
            :arrows="arrows"
            :arrow-opacity="aop"
            :vessels="source.vessels"
            :trees="vessels.shown.value"
            :vessel-opacity="vessels.opacity.value"
            :whole-trees="vessels.whole.value"
            @arrows="(s) => (arrowsShown = { ...arrowsShown, [p.key]: s })"
            @hover="(picked) => onHover3d(p.key, picked)"
            @pin="pinAt3d"
            @unpin="unpin"
            @highlight="(n) => (highlight = n)"
            @drawn="p.onDrawn"
            @notice="(sentences) => (notice3d = { ...notice3d, [p.key]: sentences })"
            @iso-drawn="
              (values, levels, triangles, span) =>
                (isoCounts = told(isoCounts, p.key, { values, levels, triangles, span }))
            "
            @cloud-drawn="
              (values, extent) => (volumeSpans = told(volumeSpans, p.key, { values, extent }))
            "
            @error="(message) => emit('error', message)"
          />
          <MeshView
            v-else
            :mesh="mesh"
            :values="p.meshValues"
            :colormap="p.colormap"
            :range="p.range"
            :opacity="opacity"
            :edges="edges"
            :tags="tags"
            :pins="points"
            :highlight="highlight"
            :cursor="hoverPanel === p.key ? undefined : hover"
            :camera="camera"
            :description="describe(p)"
            :slide="slideOn ? slideSource : undefined"
            :slide-display="slideDisplay"
            :slide-cache="slideCache"
            :slice="plane"
            :flow="source.flow"
            :pressure-lines="plines"
            :flow-arrows="arrows"
            :arrow-opacity="aop"
            @flow-key="(key) => (flowKeys = { ...flowKeys, [p.key]: key })"
            @sliced="(slots) => (sliceSlots = slots)"
            @slide="(state) => onSlide(p.key, state)"
            @hover="(um) => onHover(p.key, um)"
            @pin="pinAt"
            @unpin="unpin"
            @highlight="(n) => (highlight = n)"
            @drawn="p.onDrawn"
            @error="(message) => emit('error', message)"
          />
          <span v-if="panels.length > 1" class="view-panel-label" aria-hidden="true"
            >{{ labelOf(p.key)
            }}<template v-if="unitsOf(p.key)"> ({{ displayUnits(unitsOf(p.key)) }})</template></span
          >
        </div>
        <div v-for="k in spare" :key="`spare${String(k)}`" class="view-panel-spare"></div>
      </div>
      <p v-if="written === 0" class="stage-note">
        No output time is {{ source.kind === 'live' ? 'computed' : 'written' }} yet.
      </p>
      <p v-else-if="plane && !is3d && sliceSlots === 0" class="stage-note" role="status">
        The plane {{ AXIS_NAMES[plane.axis] }} = {{ formatPosition(plane.position) }} µm cuts
        nothing of the mesh.
      </p>
      <!-- what went wrong interrupts a screen reader; what the view tells waits its turn: a
           region of its own, there while empty, so that what comes into it is announced -->
      <div class="stage-messages" :class="{ labelled: panels.length > 1 }">
        <div v-if="stageErrors.length" class="stage-errors" role="alert">
          <p v-for="text in stageErrors" :key="text">{{ text }}</p>
        </div>
        <div class="stage-notices" :class="{ shown: stageNotices.length > 0 }" role="status">
          <p v-for="text in stageNotices" :key="text" class="stage-notice">{{ text }}</p>
        </div>
      </div>
    </div>
    <SliceBar
      v-if="plane && box"
      class="slices"
      :plane="plane"
      :box="box"
      :view="view"
      :mode="mode"
      :clip="clip"
      :side="side"
      @update:plane="moveSlice"
      @update:view="chooseView"
      @update:mode="chooseMode"
      @update:clip="chooseClip"
      @update:side="chooseSide"
    />
    <TimeBar
      v-model:playing="playing"
      v-model:loop="loop"
      v-model:speed="speed"
      :t="t"
      class="times"
      :times="source.times"
      :written="written"
      :unit="unit"
      @update:t="moveTime"
    />
    <aside class="side">
      <div class="legends">
        <ColorLegend
          v-for="p in panels"
          :key="p.key"
          v-model:colormap="p.colormap"
          v-model:range-mode="p.rangeMode"
          v-model:fixed="p.fixed"
          :range="p.range"
          :label="labelOf(p.key)"
          :units="unitsOf(p.key)"
          :note="p.rangeNote"
          :iso="is3d && mode === 'iso' ? isoSlotsOf(p) : undefined"
          :iso-auto="slotsOf(p.key).map((slot) => slot === 'auto')"
          :averaged="placementOf(p.layer, source.properties) !== 'vertex' ? averagedFor : undefined"
          :steady="isSteady(p.layer)"
          :hint="optionOf(p.key)?.hint"
          @iso="(k, slot) => editIso(p.key, k, slot)"
        />
        <FlowLegend
          v-for="legend in flowLegendsShown"
          :key="legend.key"
          :lines="legend.lines"
          :arrows="legend.arrows"
          :panel="legend.panel"
        />
        <ul v-if="tagsShown.length" class="tags" aria-label="Outlines">
          <li v-for="name in tagsShown" :key="name">
            <span class="swatch" :style="{ background: swatch(name) }"></span>{{ readable(name) }}
          </li>
        </ul>
      </div>
      <ProbeReadout
        :rows="probeRows"
        :um="hoverPoint"
        :time="timeShown"
        :flow="flowProbe"
        :vessel="is3d && source.vessels ? { at: hoverVessel, label: treeLabel } : undefined"
      />
      <TimeCourse
        :series="courseSeries"
        :unit="unit"
        :pins="points"
        :highlight="highlight"
        :t="t"
        :time="source.times[t] ?? 0"
        :span="[source.times[0] ?? 0, source.times[Math.max(written - 1, 0)] ?? 0]"
        :note="courseNote"
        :status="pinNote"
        @unpin="unpin"
        @clear="unpin()"
        @highlight="(n) => (highlight = n)"
      />
      <!-- the totals and the run information, where the result has them -->
      <TotalsPlot
        v-if="meta.totals && source.totals"
        :source="source"
        :written="written"
        :complete="meta.complete"
        :unit="unit"
        :t="t"
        @error="(text) => (totalsError = text && message(text))"
      />
      <RunAbout
        v-if="meta.run && source.run"
        :source="source"
        :scene="meta.scene"
        :written="written"
        :complete="meta.complete"
        :slide="aboutSlide"
        @error="(text) => (aboutError = text && message(text))"
      />
    </aside>
  </div>
</template>

<style scoped>
.shell {
  display: grid;
  grid-template-areas:
    'head head'
    'tools tools'
    'stage side'
    'slices side'
    'times side';
  grid-template-rows: auto auto minmax(0, 1fr) auto auto;
  grid-template-columns: minmax(0, 1fr) 300px;
  box-sizing: border-box;
  height: 100%;
  min-height: 0;
}

.head {
  display: flex;
  grid-area: head;
  gap: 12px;
  align-items: baseline;
  justify-content: space-between;
  padding: 12px 16px 0;
}

.title {
  display: flex;
  gap: 14px;
  align-items: baseline;
  min-width: 0;
}

h1 {
  overflow: hidden;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.fact {
  white-space: nowrap;
}

.fact-key {
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}

.status {
  overflow: hidden;
  color: var(--_fg-soft);
  font-variant-numeric: tabular-nums;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.count {
  display: inline-block;
  text-align: right;
}

.state {
  display: flex;
  flex: none;
  gap: 8px;
  align-items: center;
}

.tools {
  grid-area: tools;
  padding: 10px 16px 12px;
  border-bottom: 1px solid var(--_line);
}

/* the errors over the notices, at the top of the panels; the canvas takes the pointer around them */
.stage-messages {
  position: absolute;
  top: 10px;
  right: 10px;
  left: 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-width: 560px;
  margin: 0 auto;
  pointer-events: none;
}

/* below the variables' labels over the panels, which they would hide */
.stage-messages.labelled {
  top: 34px;
}

.stage-errors,
.stage-notices.shown {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 8px 12px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  box-shadow: var(--_shadow);
  pointer-events: auto;
  /* over the top of the canvas only: its text (a URL, a CORS message) is there to be copied */
  user-select: text;
}

.stage-errors {
  color: var(--_error);
}

.stage-messages p {
  margin: 0;
  overflow-wrap: anywhere;
}

.stage {
  position: relative;
  grid-area: stage;
  min-height: 0;
  background: var(--_bg-soft);
}

/* the panels in their grid, a line between them */
.view-panels {
  display: grid;
  grid-template-rows: repeat(var(--rows), minmax(0, 1fr));
  grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
  gap: 1px;
  height: 100%;
}

.several .view-panels {
  background: var(--_line);
}

.view-panel {
  position: relative;
  min-width: 0;
  min-height: 0;
  background: var(--_bg-soft);
}

.view-panel-spare {
  background: var(--_bg-soft);
}

/* the variable of a panel, over its top left corner */
.view-panel-label {
  position: absolute;
  top: 8px;
  left: 8px;
  max-width: calc(100% - 32px);
  overflow: hidden;
  padding: 1px 7px;
  border: 1px solid var(--_line);
  border-radius: 5px;
  background: color-mix(in srgb, var(--_bg-card) 88%, transparent);
  color: var(--_fg);
  font-size: var(--_font-size-small);
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
  pointer-events: none;
}

.stage-note {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0;
  color: var(--_fg-soft);
  pointer-events: none;
}

.times {
  grid-area: times;
  padding: 10px 16px;
  border-top: 1px solid var(--_line);
}

.slices {
  grid-area: slices;
  padding: 10px 16px;
  border-top: 1px solid var(--_line);
}

.legends {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  margin: -6px 0 0;
  padding: 0;
  list-style: none;
}

.tags li {
  display: inline-flex;
  gap: 6px;
  align-items: center;
}

.side {
  display: flex;
  grid-area: side;
  flex-direction: column;
  gap: 18px;
  min-width: 0;
  padding: 14px 16px;
  overflow-y: auto;
  border-left: 1px solid var(--_line);
}

@container (max-width: 719px) {
  .shell {
    grid-template-areas:
      'head'
      'tools'
      'stage'
      'slices'
      'times'
      'side';
    grid-template-rows: auto;
    grid-template-columns: minmax(0, 1fr);
    height: auto;
  }

  .head {
    flex-wrap: wrap;
    gap: 2px 12px;
  }

  /*
   * proportional to the element's width (its container's), also embedded narrow in a wide page:
   * a row of panels as tall as a panel of its width wants, each at least 240 px alone and 160 px
   * among others
   */
  .stage {
    --row-min: 240px;

    height: calc(var(--rows) * max(var(--row-min), min(72cqw / var(--cols), 60vh)));
  }

  .stage.several {
    --row-min: 160px;
  }

  .side {
    overflow: visible;
    border-top: 1px solid var(--_line);
    border-left: 0;
  }
}
</style>
