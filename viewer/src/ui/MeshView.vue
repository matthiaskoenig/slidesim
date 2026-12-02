<!--
  The canvas of a panel: the renderer, pan and zoom by the pointer (drag, wheel, pinch, a double
  click fits), the hover of the probe and the click which pins a point (on a point's marker: which
  removes it), the numbered markers of the pinned points and that of the probe of another panel;
  the slide under the mesh. Its camera is that of `camera`, which the panels share: a move here
  moves them all. It applies what it is given and tells when that is on the screen (`drawn`), and
  how the slide's tiles load (`slide`). A 3D mesh shows its slice by `slice`: the points of the
  canvas (hover, pin) are those of the slice's picture (the plane's two axes, z upwards on a slice
  across x or y: `pictureSign` of slice/plane.ts), which the viewer turns into 3D points
  (`onPlane`); the pinned 3D points are marked where they lie along the slice's axis, faded when
  off the plane; `sliced` tells how many tetrahedra a slice cut once it is settled.
-->
<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import {
  createRenderer,
  SLIDE_CACHE_BYTES,
  type Renderer,
  type SlideDisplay,
  type SlideState,
} from '../gpu/renderer'
import { formatSlice, inPlane, type SlicePlane } from '../slice/plane'
import type { SlideSource } from '../source/slide'
import type { Mesh } from '../source/types'
import type { CameraLink } from './camera'
import { pinStyle, type Pin } from './pins'
import type { MeshValues } from './types'

const props = defineProps<{
  mesh: Mesh
  values: MeshValues | undefined
  colormap: ColormapName
  range: [number, number]
  opacity: number
  edges: boolean
  tags: string[]
  /** The pinned points, by number. */
  pins: Pin[]
  /** The number of the point highlighted. */
  highlight?: number | undefined
  /** The probe's point in another panel, um: marked here. */
  cursor?: [number, number] | undefined
  /** The camera the panels share. */
  camera: CameraLink
  /** What the canvas shows, in words (its accessible name). */
  description: string
  /** The slide drawn under the mesh, if one is. */
  slide?: SlideSource | undefined
  slideDisplay?: SlideDisplay
  /** The bytes of the slide's tiles this canvas keeps on the GPU. */
  slideCache?: number
  /** The slice of a 3D mesh (within its bounds). */
  slice?: SlicePlane | undefined
}>()

const emit = defineEmits<{
  /** The point under the pointer, um; null when it left the canvas. */
  hover: [um: [number, number] | null]
  pin: [um: [number, number]]
  /** A click on the marker of point `n`. */
  unpin: [n: number]
  /** The pointer is over the marker of point `n`; undefined: it left it. */
  highlight: [n: number | undefined]
  /** On the screen: the values of `key` in `range` (`lo,hi`) on the slice `slice` (`z:150`). */
  drawn: [key: string, range: string, slice: string]
  error: [message: string]
  /** The loading of the slide's tiles changed. */
  slide: [state: SlideState]
  /** The slice of a 3D mesh settled: the tetrahedra it cuts (0: none). */
  sliced: [slots: number]
}>()

const canvas = ref<HTMLCanvasElement>()
/** The device is lost and not back yet. */
const lost = ref(false)
/**
 * The markers of the pinned points, CSS px of the canvas; on a slice, `off` those off its plane.
 */
const markers = ref<{ n: number; at: [number, number]; off: boolean }[]>([])
/** A 3D point within this of the plane (um) lies on it: half the URL's 0.1 um. */
const ON_PLANE = 0.05
/**
 * The marker's radius as a target, CSS px: its badge with some room for a mouse, a fingertip for
 * a touch.
 */
const MARKER_HIT = 10
const MARKER_TOUCH = 20
/** The marker of the probe of another panel, CSS px of the canvas. */
const cursorMarker = ref<[number, number]>()
let renderer: Renderer | undefined
let shownValues: MeshValues | undefined
let alive = true
/** This canvas, as the camera link knows it. */
const self = {}
let offCamera: (() => void) | undefined

onMounted(async () => {
  const element = canvas.value
  if (!element) return
  try {
    renderer = await createRenderer(element)
  } catch (error) {
    emit('error', error instanceof Error ? error.message : String(error))
    return
  }
  if (!alive) {
    renderer.destroy()
    return
  }
  renderer.on('lost', () => (lost.value = true))
  renderer.on('restored', () => (lost.value = false))
  // the view follows the canvas's size (a fitted one fits again): so do the markers
  renderer.on('resize', placeMarkers)
  const r = renderer
  renderer.on('slide', () => {
    emit('slide', r.slideState())
  })
  renderer.on('sliced', () => {
    const s = r.sliced()
    if (s) emit('sliced', s.slots)
  })
  renderer.setMesh(props.mesh)
  if (props.slice) renderer.setSlice(props.slice)
  // a panel added later shows what the others show
  const now = props.camera.current
  if (now) renderer.view.setCamera(now)
  offCamera = props.camera.on((camera, from) => {
    if (from === self || !renderer) return
    renderer.view.setCamera(camera)
    draw()
    hoverAgain()
  })
  apply()
})

onBeforeUnmount(() => {
  alive = false
  offCamera?.()
  renderer?.destroy()
})

watch(
  () => [
    props.values,
    props.colormap,
    props.range[0],
    props.range[1],
    props.opacity,
    props.edges,
    props.tags,
    props.slide,
    props.slideDisplay,
    props.slideCache,
    props.slice?.axis,
    props.slice?.position,
  ],
  apply,
)
watch([() => props.pins, () => props.cursor], placeMarkers)

/** Gives the renderer what the props say and draws. */
function apply(): void {
  if (!renderer) return
  renderer.setColormap(props.colormap, props.range)
  if (props.values !== shownValues) {
    shownValues = props.values
    if (shownValues) renderer.setValues(shownValues.kind, shownValues.data)
  }
  if (props.slice) renderer.setSlice(props.slice)
  renderer.setOpacity(props.opacity)
  renderer.setEdges(props.edges)
  renderer.setTags(props.tags)
  renderer.setSlide(props.slide ?? null)
  if (props.slideDisplay) renderer.setSlideDisplay(props.slideDisplay)
  renderer.setSlideCache(props.slideCache ?? SLIDE_CACHE_BYTES)
  draw()
}

function draw(): void {
  if (!renderer) return
  const key = shownValues?.key ?? ''
  const range = `${String(props.range[0])},${String(props.range[1])}`
  const sliceNow = () => (props.slice ? formatSlice(props.slice) : '')
  const slice = sliceNow()
  placeMarkers()
  renderer.draw().then(
    () => {
      // only what is still asked for: a later draw reports its own
      const now = `${String(props.range[0])},${String(props.range[1])}`
      if (alive && key === (shownValues?.key ?? '') && range === now && slice === sliceNow()) {
        emit('drawn', key, range, slice)
      }
    },
    (error: unknown) => {
      emit('error', error instanceof Error ? error.message : String(error))
    },
  )
}

function placeMarkers(): void {
  const view = renderer?.view
  const slice = props.slice
  markers.value = view
    ? props.pins.map((p) => {
        if (!slice) return { n: p.n, at: view.toPx([p.um[0], p.um[1]]), off: false }
        // a 2D point (none on a 3D result) has no coordinate there: off
        const on = Math.abs((p.um[slice.axis] ?? NaN) - slice.position) <= ON_PLANE
        return { n: p.n, at: view.toPx(inPlane(p.um, slice.axis)), off: !on }
      })
    : []
  cursorMarker.value = renderer && props.cursor ? renderer.view.toPx(props.cursor) : undefined
}

/** The user moved the view here: drawn, and the other panels follow. */
function moved(): void {
  if (!renderer) return
  draw()
  props.camera.set(renderer.view.getCamera(), self)
}

/** Fits the whole mesh into the canvas, and the other panels theirs. */
function fit(): void {
  renderer?.view.fit()
  moved()
  hoverAgain()
}

/** The mouse over the canvas (CSS px), while it is there: the probe follows a zoom under it. */
let mouse: [number, number] | undefined

/** The number of the marker within `radius` of `at` (CSS px), the nearest one, if any. */
function markerAt(at: [number, number], radius = MARKER_HIT): number | undefined {
  let best: number | undefined
  let bestDistance = radius
  for (const m of markers.value) {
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

/** The probe at the mouse again, after the view moved under it. */
function hoverAgain(): void {
  if (renderer && mouse) emit('hover', renderer.view.toUm(mouse))
}

defineExpose({ fit })

// The pointer: one drags (a click without moving pins), two pinch; the wheel zooms.
const pointers = new Map<number, [number, number]>()
/** CSS px a press may move and still be a click. */
const CLICK_SLOP = 4
let press: { id: number; at: [number, number]; moved: boolean } | undefined
let pinch: { distance: number; centre: [number, number] } | undefined

function point(event: PointerEvent | WheelEvent | MouseEvent): [number, number] {
  const box = canvas.value?.getBoundingClientRect()
  return [event.clientX - (box?.left ?? 0), event.clientY - (box?.top ?? 0)]
}

function pinchOf(): { distance: number; centre: [number, number] } | undefined {
  const [a, b] = [...pointers.values()]
  if (!a || !b) return undefined
  return {
    distance: Math.hypot(a[0] - b[0], a[1] - b[1]),
    centre: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
  }
}

function onPointerDown(event: PointerEvent): void {
  if (event.button !== 0) return
  canvas.value?.setPointerCapture(event.pointerId)
  const at = point(event)
  pointers.set(event.pointerId, at)
  if (pointers.size === 1) press = { id: event.pointerId, at, moved: false }
  else {
    press = undefined
    pinch = pinchOf()
  }
}

function onPointerMove(event: PointerEvent): void {
  const at = point(event)
  if (event.pointerType === 'mouse') mouse = at
  const before = pointers.get(event.pointerId)
  if (!renderer) return
  if (!before) {
    if (event.pointerType === 'mouse') {
      emit('hover', renderer.view.toUm(at))
      hoverMarker(markerAt(at))
    }
    return
  }
  pointers.set(event.pointerId, at)
  if (pointers.size >= 2) {
    const next = pinchOf()
    if (pinch && next && pinch.distance > 0) {
      renderer.view.zoomAt(pinch.centre, next.distance / pinch.distance)
      renderer.view.panBy(next.centre[0] - pinch.centre[0], next.centre[1] - pinch.centre[1])
      moved()
      hoverAgain()
    }
    pinch = next
    return
  }
  if (press && !press.moved) {
    press.moved = Math.hypot(at[0] - press.at[0], at[1] - press.at[1]) > CLICK_SLOP
    if (!press.moved) return
    renderer.view.panBy(at[0] - press.at[0], at[1] - press.at[1])
  } else {
    renderer.view.panBy(at[0] - before[0], at[1] - before[1])
  }
  moved()
  if (event.pointerType === 'mouse') emit('hover', renderer.view.toUm(at))
}

function onPointerUp(event: PointerEvent): void {
  if (!pointers.delete(event.pointerId)) return
  if (press?.id === event.pointerId && !press.moved && renderer) {
    const at = point(event)
    const touch = event.pointerType !== 'mouse'
    const n = markerAt(at, touch ? MARKER_TOUCH : MARKER_HIT)
    // a click on a marker removes its point: the mouse's marker is highlighted already, a tap
    // highlights it first and removes it with a second tap
    if (n !== undefined && (!touch || n === props.highlight)) {
      emit('unpin', n)
      hoverMarker(undefined)
    } else if (n !== undefined) {
      overMarker.value = n
      emit('highlight', n)
    } else {
      // a tap elsewhere ends the highlight of a tap on a marker, in whichever panel it was
      if (touch && props.highlight !== undefined) {
        overMarker.value = undefined
        emit('highlight', undefined)
      }
      const um = renderer.view.toUm(at)
      emit('pin', um)
      // a touch has no hover: the probe reads where it pinned
      if (event.pointerType !== 'mouse') emit('hover', um)
    }
  }
  press = undefined
  pinch = pointers.size >= 2 ? pinchOf() : undefined
}

function onPointerCancel(event: PointerEvent): void {
  pointers.delete(event.pointerId)
  press = undefined
  pinch = undefined
}

function onWheel(event: WheelEvent): void {
  if (!renderer) return
  event.preventDefault()
  // pixels, lines or pages of scroll alike: a notch of a wheel is about 100 px
  const scale = event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 800 : 1
  mouse = point(event)
  renderer.view.zoomAt(mouse, Math.exp((-event.deltaY * scale) / 500))
  moved()
  hoverAgain()
}

function onLeave(event: PointerEvent): void {
  if (event.pointerType !== 'mouse') return
  mouse = undefined
  emit('hover', null)
  hoverMarker(undefined)
}
</script>

<template>
  <div class="mesh-view">
    <canvas
      ref="canvas"
      role="img"
      :aria-label="description"
      :class="{ 'over-marker': overMarker !== undefined }"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerCancel"
      @pointerleave="onLeave"
      @wheel="onWheel"
      @dblclick="fit"
    ></canvas>
    <svg
      v-for="m in markers"
      :key="m.n"
      class="pin-marker"
      :class="{ highlighted: m.n === highlight, off: m.off }"
      :data-pin="String(m.n)"
      width="22"
      height="22"
      viewBox="0 0 22 22"
      :style="{
        ...pinStyle(m.n),
        left: `${String(m.at[0] - 11)}px`,
        top: `${String(m.at[1] - 11)}px`,
      }"
      aria-hidden="true"
    >
      <circle cx="11" cy="11" r="8" class="halo" />
      <circle cx="11" cy="11" r="8" class="ring" />
      <text x="11" y="11" text-anchor="middle" dominant-baseline="central">{{ m.n }}</text>
    </svg>
    <svg
      v-if="cursorMarker"
      class="cursor-marker"
      width="15"
      height="15"
      viewBox="0 0 15 15"
      :style="{
        left: `${String(cursorMarker[0] - 7.5)}px`,
        top: `${String(cursorMarker[1] - 7.5)}px`,
      }"
      aria-hidden="true"
    >
      <path class="halo" d="M7.5 1 V14 M1 7.5 H14" />
      <path class="ring" d="M7.5 1 V14 M1 7.5 H14" />
    </svg>
    <p v-if="lost" class="notice">The graphics device was lost. Restoring it…</p>
  </div>
</template>

<style scoped>
.mesh-view {
  position: relative;
  overflow: hidden;
  width: 100%;
  height: 100%;
}

canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}

.pin-marker,
.cursor-marker {
  position: absolute;
  pointer-events: none;
}

.cursor-marker .halo {
  fill: none;
  stroke: rgb(15 15 15);
  stroke-width: 3.5;
  stroke-linecap: round;
}

.cursor-marker .ring {
  fill: none;
  stroke: rgb(255 255 255);
  stroke-width: 1.5;
  stroke-linecap: round;
}

canvas.over-marker {
  cursor: pointer;
}

/* a badge of the point's colour with its number, ringed light on dark: on any colour of a map */
.pin-marker {
  overflow: visible;
  transition: transform 0.12s;
}

.pin-marker.highlighted {
  z-index: 1;
  transform: scale(1.3);
}

/* a 3D point off the plane of the slice: where it lies along the slice's axis, faded */
.pin-marker.off {
  opacity: 0.45;
}

.pin-marker.off.highlighted {
  opacity: 1;
}

.pin-marker .halo {
  fill: none;
  stroke: rgb(15 15 15 / 85%);
  stroke-width: 4;
}

.pin-marker .ring {
  fill: var(--pin);
  stroke: rgb(255 255 255);
  stroke-width: 1.5;
}

.pin-marker text {
  fill: var(--pin-ink);
  font-size: 11px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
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
