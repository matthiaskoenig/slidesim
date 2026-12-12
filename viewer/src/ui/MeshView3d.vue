<!--
  The canvas of a panel in the 3D view: the 3D renderer (gpu3d/renderer3d.ts) under the orbit
  camera the panels share (`orbit`), the mesh cut by the plane of the slice (`slice`, the clip on
  or off and the side it keeps). The pointer turns the view (a drag), pans it (a right drag, a
  drag with Shift, two fingers) and zooms it (the wheel, a pinch); a double click or a double tap
  resets it; the keys of the focused canvas turn it (the arrows), pan it (Shift and the arrows)
  and zoom it (+ and -). A click without moving pins the point of the surface under it, read
  from the GPU (`pick`), a click on a point's marker removes it; the mouse probes the point
  under it. The markers of the pinned 3D points sit where the points project, hidden behind the
  surface (a pick at each marker, a few times a second while the view moves) and faded in the
  part the clip removes. A move only changes the camera and asks for a frame. Before the values
  the mesh is drawn in a neutral grey. It applies what it is given and tells when that is on
  the screen (`drawn`, the scene `3d:z:150:below`), and the renderer's notices; the mode drawn
  last in its `data-mode`. In the iso mode (`mode`) it draws the iso-surfaces of the values at
  `iso` (none before the values), the levels drawn last in its `data-iso`; in the volume mode the
  values as a see-through cloud, and tells the span of their field (`cloudDrawn`). With the
  pressure lines on (`pressureLines`, of `flow`) it draws them; with the flow arrows on
  (`arrows`, of `flow`) it draws them too, the number drawn last in its `data-arrows`. The vessel
  trees of the result (`vessels`) are drawn as tubes, of the trees `trees` at the opacity
  `vesselOpacity`, in every mode (in its `data-vessels`: the trees and the opacity drawn last); a
  point picked on a tube says its segment.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import {
  eye,
  FOV_Y,
  sameOrbit,
  formatOrbit,
  orbitBy,
  panBy,
  project,
  zoomBy,
  type Orbit,
  type Vec3,
} from '../gpu3d/orbit'
import type { ArrowsShown } from '../gpu3d/arrow-layer'
import { createRenderer3d, type Mode3d, type Renderer3d } from '../gpu3d/renderer3d'
import { box3, type SlicePlane } from '../slice/plane'
import { planeRule } from '../slice/slice'
import type { Flow, Mesh, Vessels } from '../source/types'
import type { OrbitLink } from './orbit-link'
import { watchInk } from './ink'
import { pinKey, type Pin } from './pins'
import { scaleOf } from './range'
import { throttle } from './throttle'
import type { MeshValues } from './types'
import { scene3d, type Picked, type Side } from './view3d'
import type { Marker } from './types'
import ViewMarkers from './ViewMarkers.vue'

const props = defineProps<{
  mesh: Mesh
  values: MeshValues | undefined
  colormap: ColormapName
  range: [number, number]
  /** The colours in the logarithm of the values (where the range is above 0). */
  log: boolean
  opacity: number
  edges: boolean
  tags: string[]
  /** The pinned points, by number. */
  pins: Pin[]
  /** The number of the point highlighted. */
  highlight?: number | undefined
  /** The probe's point in another panel, um: marked here. */
  cursor?: Vec3 | undefined
  /** The orbit the panels share. */
  orbit: OrbitLink
  /** What the canvas shows, in words (its accessible name). */
  description: string
  /** The plane of the clip. */
  slice: SlicePlane
  /** The clip on, and the side of the plane it keeps. */
  clip: boolean
  side: Side
  /** The mode of the 3D view. */
  mode: Mode3d
  /** The levels of the iso-surfaces of the iso mode, in the values' units. */
  iso: readonly number[]
  /**
   * The steady perfusion (none: none), whose pressure lines and flow arrows are on or off, and
   * the arrows' opacity; the arrows drawn last in its `data-arrows`.
   */
  flow?: Flow | undefined
  pressureLines?: boolean
  arrows?: boolean | undefined
  arrowOpacity?: number | undefined
  /** The vessel trees of the result, the trees shown and their opacity. */
  vessels?: Vessels | undefined
  trees?: readonly string[] | undefined
  vesselOpacity?: number | undefined
  /** The whole trees, else cut by the mesh's box. */
  wholeTrees?: boolean | undefined
}>()

const emit = defineEmits<{
  /** The point under the mouse; null when it is over no surface or left the canvas. */
  hover: [picked: Picked | null]
  /** A click pinned the point of the surface under it; undefined: there is none there. */
  pin: [picked: Picked | undefined]
  /** A click on the marker of point `n`. */
  unpin: [n: number]
  /** The pointer is over the marker of point `n`; undefined: it left it. */
  highlight: [n: number | undefined]
  /**
   * On the screen: the values of `key` in `range` (`lo,hi`), the scene `scene`, in the scale
   * `scale`.
   */
  drawn: [key: string, range: string, scene: string, scale: 'log' | 'linear']
  error: [message: string]
  /** What the renderer tells about the picture (`Renderer3d.notices`), a sentence each. */
  notice: [sentences: readonly string[]]
  /**
   * On the screen in the iso mode: the iso-surfaces of the values of `key` at `levels` (`1,2,3`),
   * of `triangles` triangles; when none, the span of the field they are of (`fieldSpan`).
   */
  isoDrawn: [key: string, levels: string, triangles: number, span: [number, number] | undefined]
  /** On the screen in the volume mode: the cloud of the values of `key`, of the field's span. */
  cloudDrawn: [key: string, span: [number, number] | undefined]
  /** What the frames draw of the flow arrows, when it changed (none: off, or no flow). */
  arrows: [shown: ArrowsShown | undefined]
}>()

const root = ref<HTMLDivElement>()
/** The id of the hint of the canvas's controls, which a screen reader reads with it. */
const hintId = useId()
const canvas = ref<HTMLCanvasElement>()
/** The device is lost and not back yet. */
const lost = ref(false)
/** The markers of the pinned 3D points, CSS px of the canvas. */
const markers = shallowRef<Marker[]>([])
/** The marker of the probe of another panel, CSS px of the canvas. */
const cursorMarker = shallowRef<[number, number]>()
/**
 * The marker's radius as a target, CSS px: its badge with some room for a mouse, a fingertip for
 * a touch.
 */
const MARKER_HIT = 10
const MARKER_TOUCH = 20
/** CSS px a press may move and still be a click. */
const CLICK_SLOP = 4
/** A second click or tap within this (ms) and this near (CSS px) makes a double one. */
const DOUBLE_MS = 300
const DOUBLE_SLOP = { mouse: 6, touch: 24 }
/**
 * The probe reads the point under the mouse once it rests this long, ms: a pick per move would
 * draw the picks of a frame at each one.
 */
const REST_MS = 80
/** The px of a drag an arrow key turns or pans by, and the zoom of + and -. */
const KEY_PX = 20
const KEY_ZOOM = 1.1
/** A marker is behind the surface when what its pixel shows is nearer by more than these px. */
const BEHIND_PX = 8
/** The markers' look behind the surface follows a moving view this often, ms. */
const BEHIND_MS = 200
/** The grey of the mesh before its values: the middle of the grey colormap. */
const NEUTRAL_RANGE: [number, number] = [0, 1]

/** The mesh's box, which bounds the zoom (orbit.ts `distanceRange`). */
const box = computed(() => box3(props.mesh.vertices))

let renderer: Renderer3d | undefined
/** The mesh's surface is found and on the device: frames show it. */
let meshReady: Promise<void> = Promise.resolve()
/** The values given to the renderer: a frame's, or the neutral grey. */
let shown: MeshValues | 'neutral' | undefined
let neutral: Float64Array | undefined
let alive = true
/** Whether the canvas is still there, after an await. */
const isAlive = () => alive
/** This canvas, as the orbit link knows it. */
const self = {}
let offOrbit: (() => void) | undefined
let offInk: (() => void) | undefined

onMounted(async () => {
  const element = canvas.value
  if (!element) return
  let r: Renderer3d
  try {
    r = await createRenderer3d(element)
  } catch (error) {
    emit('error', message(error))
    return
  }
  if (!alive) {
    r.destroy()
    return
  }
  renderer = r
  r.on('lost', () => (lost.value = true))
  r.on('restored', () => (lost.value = false))
  r.on('resize', resized)
  // arrows found since the last frame: drawn and told
  r.on('arrows', frame)
  r.on('notice', () => {
    emit('notice', r.notices())
  })
  meshReady = r.setMesh(props.mesh).catch((error: unknown) => {
    emit('error', message(error))
  })
  r.setVessels(props.vessels)
  // the orbit the others show, or the default one at this canvas's aspect
  props.orbit.resize(aspect(), self)
  const now = props.orbit.current
  if (now) r.setOrbit(now)
  offOrbit = props.orbit.on((o, from) => {
    if (from === self || !renderer) return
    renderer.setOrbit(o)
    frame()
    hoverAgain()
  })
  if (r.notices().length > 0) emit('notice', r.notices())
  // the page's ink, of the lines over the volume's cloud
  offInk = watchInk(root.value ?? element, (ink, first) => {
    r.setInk(ink)
    if (!first) frame()
  })
  apply()
})

onBeforeUnmount(() => {
  alive = false
  offOrbit?.()
  offInk?.()
  occlusion.cancel()
  clearTimeout(pending)
  clearTimeout(resting)
  renderer?.destroy()
  renderer = undefined
})

watch(
  () => [
    props.values,
    props.colormap,
    props.range[0],
    props.range[1],
    props.log,
    props.opacity,
    props.edges,
    props.tags,
    props.slice.axis,
    props.slice.position,
    props.clip,
    props.side,
    props.mode,
    props.flow,
    props.pressureLines,
    props.arrows,
    props.arrowOpacity,
    props.trees,
    props.vesselOpacity,
    props.wholeTrees,
  ],
  apply,
)
// the levels by value: the parent gives a new list on each of its renders
watch(() => props.iso.join(), apply)
watch(
  () => props.pins,
  () => {
    placeMarkers()
    occlusion()
  },
)
watch(() => props.cursor, placeMarkers)

/** Gives the renderer what the props say and draws. */
function apply(): void {
  const r = renderer
  if (!r) return
  const values = props.values
  if (values) {
    r.setColormap(props.colormap, props.range, props.log)
    if (values !== shown) {
      shown = values
      r.setValues(values.kind, values.data)
    }
  } else {
    // a panel is never blank: the mesh in grey until its values come
    r.setColormap('grey', NEUTRAL_RANGE, false)
    if (shown !== 'neutral') {
      shown = 'neutral'
      neutral ??= new Float64Array(props.mesh.vertices.length / 3).fill(0.5)
      r.setValues('nodal', neutral)
    }
  }
  r.setSlice(props.slice)
  r.setClip({ on: props.clip, flip: props.side === 'above' })
  r.setOpacity(props.opacity)
  r.setEdges(props.edges)
  r.setTags(props.tags)
  r.setMode(props.mode)
  r.setTrees(props.trees ?? props.vessels?.trees ?? [])
  r.setVesselOpacity(props.vesselOpacity ?? 1)
  r.setWholeTrees(props.wholeTrees)
  // the grey before the values has no iso-surfaces
  r.setIso(props.values ? props.iso : [])
  r.setFlow(props.flow)
  r.setPressureLines(props.pressureLines)
  r.setFlowArrows(props.arrows)
  r.setArrowOpacity(props.arrowOpacity ?? 1)
  frame()
}

/** The key of the values shown: empty for the grey. */
const keyNow = () => (shown && shown !== 'neutral' ? shown.key : '')
const rangeNow = () => `${String(props.range[0])},${String(props.range[1])}`
/** The scale of the values shown: linear for the grey. */
const scaleNow = () => (keyNow() ? scaleOf(props.range, props.log) : 'linear')
const sceneNow = () => scene3d(props.slice, props.clip, props.side)
/** How the scene is drawn besides: `edges:on opacity:1 tags:portal_wall,central_wall`. */
const lookNow = () =>
  `edges:${props.edges ? 'on' : 'off'} opacity:${String(props.opacity)} tags:${props.tags.join(',')}`

/** What the frames drew of the flow arrows, as told last. */
let arrowsTold = 'null'
/** The vessels drawn: `trees:A,V vop:0.5 whole:off`; none without vessel trees. */
const vesselsNow = () =>
  props.vessels
    ? `trees:${(props.trees ?? props.vessels.trees).join(',')} ` +
      `vop:${String(props.vesselOpacity ?? 1)} whole:${props.wholeTrees ? 'on' : 'off'}`
    : undefined

/** Draws the state now once the surface is there, and reports it on the screen. */
function frame(): void {
  const r = renderer
  if (!r) return
  placeMarkers()
  const [key, range, scene, scale] = [keyNow(), rangeNow(), sceneNow(), scaleNow()]
  const cam = formatOrbit(r.orbit())
  const iso = props.mode === 'iso' && props.values ? props.iso.map(String).join(',') : undefined
  const mode = props.mode
  const look = lookNow()
  const plines = props.pressureLines && props.flow ? 'on' : 'off'
  const arrowsOn = props.arrows
  const vessels = vesselsNow()
  meshReady
    .then(() => r.draw())
    .then(
      () => {
        if (!alive) return
        // the orbit drawn and how, the mode and the iso levels drawn, for the tests and a curious
        // reader
        if (root.value) {
          root.value.dataset.cam = cam
          root.value.dataset.look = look
          root.value.dataset.plines = plines
          if (vessels === undefined) delete root.value.dataset.vessels
          else root.value.dataset.vessels = vessels
          root.value.dataset.mode = mode
          if (iso === undefined) delete root.value.dataset.iso
          else root.value.dataset.iso = iso
          const arrows = arrowsOn ? r.arrowsDrawn() : undefined
          if (arrows) root.value.dataset.arrows = String(arrows.count)
          else delete root.value.dataset.arrows
          const told = JSON.stringify(arrows ?? null)
          if (told !== arrowsTold) {
            arrowsTold = told
            emit('arrows', arrows)
          }
        }
        const triangles = r.isoTriangles()
        if (iso !== undefined && triangles !== undefined && key === keyNow()) {
          if (triangles > 0) emit('isoDrawn', key, iso, triangles, undefined)
          else void tellNone(r, key, iso)
        }
        if (mode === 'volume' && props.values && key === keyNow()) void tellCloud(r, key)
        // only what is still asked for: a later frame reports its own
        const same = range === rangeNow() && scale === scaleNow()
        if (key === keyNow() && same && scene === sceneNow()) {
          emit('drawn', key, range, scene, scale)
        }
        if (props.pins.length > 0) occlusion()
      },
      (error: unknown) => {
        emit('error', message(error))
      },
    )
}

/** No iso-surface of the values of `key` at `iso` drawn: told with the span of their field. */
async function tellNone(r: Renderer3d, key: string, iso: string): Promise<void> {
  let span: [number, number] | undefined
  try {
    span = await r.fieldSpan()
  } catch {
    // the device lost meanwhile: told without it
    span = undefined
  }
  if (alive && key === keyNow()) emit('isoDrawn', key, iso, 0, span)
}

/** The cloud of the values of `key` drawn: told with the span of their field. */
async function tellCloud(r: Renderer3d, key: string): Promise<void> {
  let span: [number, number] | undefined
  try {
    span = await r.fieldSpan()
  } catch {
    // the device lost meanwhile: told without it
    span = undefined
  }
  if (alive && key === keyNow()) emit('cloudDrawn', key, span)
}

/** The canvas's size changed: a fitted view fits it, the markers follow. */
function resized(): void {
  const r = renderer
  if (!r) return
  props.orbit.resize(aspect(), self)
  const now = props.orbit.current
  if (now) r.setOrbit(now)
  frame()
}

/** The canvas's CSS size. */
function size(): [number, number] {
  const element = canvas.value
  return [Math.max(element?.clientWidth ?? 1, 1), Math.max(element?.clientHeight ?? 1, 1)]
}

const aspect = () => {
  const [w, h] = size()
  return w / h
}

/** The CSS px of the canvas of the picture's point `q` (`project`). */
function toPx(q: Vec3): [number, number] {
  const [w, h] = size()
  return [((q[0] + 1) / 2) * w, ((1 - q[1]) / 2) * h]
}

/** The um of a CSS px at `depth` um from the eye. */
function pxUm(depth: number): number {
  return (2 * depth * Math.tan(FOV_Y / 2)) / size()[1]
}

/** Behind the surface, by the key of the point (`pinKey`): the last look at each marker's pixel. */
let behind = new Map<string, boolean>()

/**
 * Whether the point `um` lies in the part of the mesh the clip removes: no geometry is drawn
 * there, so its marker is faded (`off`), as that of a point off the 2D slice.
 */
function removed(um: Vec3): boolean {
  if (!props.clip) return false
  const { axis, position } = props.slice
  const { tol } = planeRule(box.value.min[axis], box.value.max[axis], position)
  const d = um[axis] - position
  return props.side === 'below' ? d > tol : d < -tol
}

function placeMarkers(): void {
  const r = renderer
  if (!r) return
  const o = r.orbit()
  const a = aspect()
  const next: Marker[] = []
  for (const p of props.pins) {
    if (p.um.length !== 3) continue
    const q = project(o, a, p.um)
    if (!q) continue
    next.push({ n: p.n, at: toPx(q), off: removed(p.um), behind: behind.get(pinKey(p)) === true })
  }
  // no new list for none: nothing to draw again
  if (next.length > 0 || markers.value.length > 0) markers.value = next
  const c = props.cursor ? project(o, a, props.cursor) : undefined
  const at = c ? toPx(c) : undefined
  if (at || cursorMarker.value) cursorMarker.value = at
}

/**
 * Whether each marker is behind the surface: what its pixel shows (a pick) nearer than its point.
 * One look at a time; one more when asked for meanwhile.
 */
const occlusion = throttle(() => {
  void lookBehind()
}, BEHIND_MS)
let looking = false
let lookAgain = false
const askedAgain = () => lookAgain

async function lookBehind(): Promise<void> {
  if (looking) {
    lookAgain = true
    return
  }
  looking = true
  let retry = false
  try {
    do {
      lookAgain = false
      const r = renderer
      if (!r || !alive) return
      const o = r.orbit()
      const a = aspect()
      const [w, h] = size()
      const looks = props.pins.flatMap((p) => {
        if (p.um.length !== 3) return []
        const q = project(o, a, p.um)
        if (!q) return []
        const at = toPx(q)
        if (at[0] < 0 || at[0] >= w || at[1] < 0 || at[1] >= h) return []
        return [{ key: pinKey(p), depth: q[2], seen: r.pickSeen(at) }]
      })
      const next = new Map<string, boolean>()
      /** A pick read under a newer orbit than the pixels were chosen by: looked at again. */
      let stale = false
      for (const look of looks) {
        const seen = await look.seen
        if (seen && !sameOrbit(seen.orbit, o)) stale = true
        const hit = seen?.point
        const depth = hit ? project(o, a, hit)?.[2] : undefined
        next.set(look.key, depth !== undefined && depth < look.depth - BEHIND_PX * pxUm(depth))
      }
      if (!isAlive()) return
      if (stale) {
        // the view moved before the picks' frame: what they read is of other pixels; a look
        // again once the throttle lets it, not at every frame of a turn
        retry = true
        break
      }
      behind = next
      placeMarkers()
    } while (askedAgain())
  } catch {
    // a device which cannot be restored: the markers stay as they were (the frames say why)
  } finally {
    looking = false
  }
  if (retry) occlusion()
}

/** The point read under `at` (CSS px), with the view's ray through it. */
async function pickAt(at: [number, number]): Promise<Picked | undefined> {
  const r = renderer
  if (!r) return undefined
  const seen = await r.pickSeen(at)
  const um = seen?.point
  if (!seen || !um) return undefined
  const o = seen.orbit
  const e = eye(o)
  const d: Vec3 = [um[0] - e[0], um[1] - e[1], um[2] - e[2]]
  const length = Math.hypot(...d) || 1
  const depth = project(o, aspect(), um)?.[2] ?? length
  return {
    um,
    ray: [d[0] / length, d[1] / length, d[2] / length],
    reach: 2 * pxUm(depth),
    ...(seen.vessel ? { vessel: seen.vessel } : {}),
  }
}

/** The view moved here: drawn, and the other panels follow. */
function move(o: Orbit): void {
  const r = renderer
  if (!r) return
  r.setOrbit(o)
  props.orbit.set(o, self)
  frame()
}

/** The mouse over the canvas (CSS px), while it is there. */
let mouse: [number, number] | undefined
/** The point the probe should read next, while one is read (one pick at a time). */
let hoverWanted: [number, number] | undefined
let hovering = false
/** The probe reads where the mouse rests: a move restarts the wait. */
let resting: ReturnType<typeof setTimeout> | undefined

/** The probe at `at` once the mouse has rested there `REST_MS`. */
function hoverAt(at: [number, number]): void {
  clearTimeout(resting)
  resting = setTimeout(() => {
    resting = undefined
    hoverWanted = at
    if (!hovering) void readHover()
  }, REST_MS)
}

async function readHover(): Promise<void> {
  hovering = true
  try {
    while (hoverWanted && alive) {
      const at = hoverWanted
      hoverWanted = undefined
      const picked = await pickAt(at).catch(() => undefined)
      // the mouse left meanwhile: no probe
      if (!isAlive() || !mouse) break
      emit('hover', picked ?? null)
    }
  } finally {
    hovering = false
  }
}

/** The probe at the mouse again, after the view moved under it. */
function hoverAgain(): void {
  if (mouse && pointers.size === 0) hoverAt(mouse)
}

/** The number of the marker within `radius` of `at` (CSS px), the nearest shown, if any. */
function markerAt(at: [number, number], radius = MARKER_HIT): number | undefined {
  let best: number | undefined
  let bestDistance = radius
  for (const m of markers.value) {
    if (m.behind) continue
    const d = Math.hypot(m.at[0] - at[0], m.at[1] - at[1])
    if (d <= bestDistance) {
      best = m.n
      bestDistance = d
    }
  }
  return best
}

/** The marker under the mouse, which it highlights. */
const overMarker = ref<number>()
function hoverMarker(n: number | undefined): void {
  if (n === overMarker.value) return
  overMarker.value = n
  emit('highlight', n)
}

// The pointer: one drags (turns, or pans with the right button or Shift; a click without moving
// pins), two pinch and pan; the wheel zooms.
const pointers = new Map<number, [number, number]>()
let press: { id: number; at: [number, number]; moved: boolean; pan: boolean } | undefined
/**
 * A pinch: the fingers' distance and centre, and the orbit, when it started (or its fingers
 * changed). Each move takes the view from there, so that the fingers moving one after the other
 * (a pointer event each) end where they would together.
 */
let pinch: { distance: number; centre: [number, number]; orbit: Orbit } | undefined
/** The last click or tap, for a double one. */
let lastTap: { time: number; at: [number, number] } | undefined
/** What a click does once no second one follows. */
let pending: ReturnType<typeof setTimeout> | undefined

function point(event: PointerEvent | WheelEvent): [number, number] {
  const box = canvas.value?.getBoundingClientRect()
  return [event.clientX - (box?.left ?? 0), event.clientY - (box?.top ?? 0)]
}

/** The fingers' distance and centre now. */
function fingers(): { distance: number; centre: [number, number] } | undefined {
  const [a, b] = [...pointers.values()]
  if (!a || !b) return undefined
  return {
    distance: Math.hypot(a[0] - b[0], a[1] - b[1]),
    centre: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
  }
}

/** A pinch which starts from the fingers and the view now. */
function pinchOf(): typeof pinch {
  const now = fingers()
  const r = renderer
  return now && r ? { ...now, orbit: r.orbit() } : undefined
}

function onPointerDown(event: PointerEvent): void {
  if (event.button !== 0 && event.button !== 2) return
  canvas.value?.setPointerCapture(event.pointerId)
  const at = point(event)
  pointers.set(event.pointerId, at)
  if (pointers.size === 1) {
    press = { id: event.pointerId, at, moved: false, pan: event.button === 2 || event.shiftKey }
  } else {
    press = undefined
    pinch = pinchOf()
  }
}

function onPointerMove(event: PointerEvent): void {
  const at = point(event)
  if (event.pointerType === 'mouse') mouse = at
  const before = pointers.get(event.pointerId)
  const r = renderer
  if (!r) return
  if (!before) {
    if (event.pointerType === 'mouse') {
      hoverAt(at)
      hoverMarker(markerAt(at))
    }
    return
  }
  pointers.set(event.pointerId, at)
  if (pointers.size >= 2) {
    const next = fingers()
    if (pinch && next && pinch.distance > 0) {
      const zoomed = zoomBy(pinch.orbit, next.distance / pinch.distance, box.value)
      const dx = next.centre[0] - pinch.centre[0]
      const dy = next.centre[1] - pinch.centre[1]
      move(panBy(zoomed, dx, dy, size()[1]))
    }
    return
  }
  let from = before
  if (press && !press.moved) {
    press.moved = Math.hypot(at[0] - press.at[0], at[1] - press.at[1]) > CLICK_SLOP
    if (!press.moved) return
    from = press.at
  }
  const [dx, dy] = [at[0] - from[0], at[1] - from[1]]
  const o = r.orbit()
  move(press?.pan ? panBy(o, dx, dy, size()[1]) : orbitBy(o, dx, dy))
}

function onPointerUp(event: PointerEvent): void {
  if (!pointers.delete(event.pointerId)) return
  if (press?.id === event.pointerId && !press.moved && !press.pan && event.button === 0) {
    tap(point(event), event.pointerType !== 'mouse', event.timeStamp)
  }
  press = undefined
  pinch = pointers.size >= 2 ? pinchOf() : undefined
}

function onPointerCancel(event: PointerEvent): void {
  pointers.delete(event.pointerId)
  press = undefined
  pinch = undefined
}

/**
 * A click or a tap at `at`, which happened at `now` (the event's time stamp, not the time the
 * handler runs): a second one soon after and near it resets the view; else, once no second one
 * follows, it pins the point under it, or removes the point of the marker under it.
 */
function tap(at: [number, number], touch: boolean, now: number): void {
  const near = touch ? DOUBLE_SLOP.touch : DOUBLE_SLOP.mouse
  if (
    lastTap &&
    now - lastTap.time <= DOUBLE_MS &&
    Math.hypot(at[0] - lastTap.at[0], at[1] - lastTap.at[1]) <= near
  ) {
    clearTimeout(pending)
    pending = undefined
    lastTap = undefined
    props.orbit.reset()
    return
  }
  clearTimeout(pending)
  pending = undefined
  const n = markerAt(at, touch ? MARKER_TOUCH : MARKER_HIT)
  if (n !== undefined) {
    // on a marker: no double click, which leaves a tap on it and a tap again to remove its point
    lastTap = undefined
    marked(n, touch)
    return
  }
  lastTap = { time: now, at }
  // the point is read at once, used once no second click follows
  const picked = pickAt(at).catch(() => undefined)
  pending = setTimeout(() => {
    pending = undefined
    void picked.then((p) => {
      if (!alive) return
      clicked(p, touch)
    })
  }, DOUBLE_MS)
}

/**
 * A click on the marker of `n` removes its point: the mouse's marker is highlighted already, a
 * tap highlights it first and removes it with a second tap.
 */
function marked(n: number, touch: boolean): void {
  if (!touch || n === props.highlight) {
    emit('unpin', n)
    hoverMarker(undefined)
  } else {
    overMarker.value = n
    emit('highlight', n)
  }
}

/** A click on the mesh pins the point under it (none: the page there). */
function clicked(picked: Picked | undefined, touch: boolean): void {
  // a tap elsewhere ends the highlight of a tap on a marker, in whichever panel it was
  if (touch && props.highlight !== undefined) {
    overMarker.value = undefined
    emit('highlight', undefined)
  }
  emit('pin', picked)
  // a touch has no hover: the probe reads where it pinned
  if (touch) emit('hover', picked ?? null)
}

function onWheel(event: WheelEvent): void {
  const r = renderer
  if (!r) return
  event.preventDefault()
  // pixels, lines or pages of scroll alike: a notch of a wheel is about 100 px, as in the 2D view
  const scale = event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 800 : 1
  mouse = point(event)
  move(zoomBy(r.orbit(), Math.exp((-event.deltaY * scale) / 500), box.value))
  hoverAgain()
}

/**
 * The keys of the focused canvas: the arrows turn (with Shift pan), + and - zoom, Home and 0 reset
 * the view.
 */
function onKey(event: KeyboardEvent): void {
  const r = renderer
  if (!r || event.altKey || event.ctrlKey || event.metaKey) return
  const arrows: Record<string, [number, number]> = {
    ArrowLeft: [-KEY_PX, 0],
    ArrowRight: [KEY_PX, 0],
    ArrowUp: [0, -KEY_PX],
    ArrowDown: [0, KEY_PX],
  }
  const o = r.orbit()
  const by = arrows[event.key]
  let next: Orbit | undefined
  if (by) next = event.shiftKey ? panBy(o, by[0], by[1], size()[1]) : orbitBy(o, by[0], by[1])
  else if (event.key === '+' || event.key === '=') next = zoomBy(o, KEY_ZOOM, box.value)
  else if (event.key === '-' || event.key === '_') next = zoomBy(o, 1 / KEY_ZOOM, box.value)
  else if (event.key === 'Home' || event.key === '0') {
    event.preventDefault()
    props.orbit.reset()
    return
  }
  if (!next) return
  event.preventDefault()
  move(next)
  hoverAgain()
}

function onLeave(event: PointerEvent): void {
  if (event.pointerType !== 'mouse') return
  mouse = undefined
  hoverWanted = undefined
  clearTimeout(resting)
  resting = undefined
  emit('hover', null)
  hoverMarker(undefined)
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
</script>

<template>
  <div ref="root" class="mesh-view3d">
    <canvas
      ref="canvas"
      role="img"
      tabindex="0"
      :aria-label="description"
      :aria-describedby="hintId"
      aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Shift+ArrowLeft Shift+ArrowRight Shift+ArrowUp Shift+ArrowDown + - Home 0"
      :class="{ 'over-marker': overMarker !== undefined }"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerCancel"
      @pointerleave="onLeave"
      @wheel="onWheel"
      @keydown="onKey"
      @contextmenu.prevent
    ></canvas>
    <ViewMarkers :markers="markers" :highlight="highlight" :cursor="cursorMarker" />
    <p :id="hintId" class="hint">
      Drag to turn, right drag or Shift and drag to pan, the wheel or a pinch to zoom, a double
      click to reset; click to pin a point. Keys: the arrows turn, Shift and the arrows pan, + and -
      zoom, Home or 0 resets.
    </p>
    <p v-if="lost" class="notice">The graphics device was lost. Restoring it…</p>
  </div>
</template>

<style scoped>
.mesh-view3d {
  position: relative;
  overflow: hidden;
  width: 100%;
  height: 100%;
}

canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
  touch-action: none;
}

canvas:active {
  cursor: grabbing;
}

/* the keys turn the view of the focused canvas: its ring inside it, the panel clips outside */
canvas:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: -2px;
}

canvas.over-marker {
  cursor: pointer;
}

/* the hint of the controls: for a screen reader, not on the screen */
.hint {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

.notice {
  position: absolute;
  top: 8px;
  left: 50%;
  margin: 0;
  padding: 4px 10px;
  transform: translateX(-50%);
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}
</style>
