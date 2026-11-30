<!--
  The canvas of a panel: the renderer, pan and zoom by the pointer (drag, wheel, pinch, a double
  click fits), the hover of the probe and the click which pins a point, the marker of the pinned
  point and that of the probe of another panel; the slide under the mesh. Its camera is that of
  `camera`, which the panels share: a move here moves them all. It applies what it is given and
  tells when that is on the screen (`drawn`), and how the slide's tiles load (`slide`).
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
import type { SlideSource } from '../source/slide'
import type { Mesh } from '../source/types'
import type { CameraLink } from './camera'
import type { MeshValues } from './types'

const props = defineProps<{
  mesh: Mesh
  values: MeshValues | undefined
  colormap: ColormapName
  range: [number, number]
  opacity: number
  edges: boolean
  tags: string[]
  /** The pinned point, um. */
  pin: [number, number] | undefined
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
}>()

const emit = defineEmits<{
  /** The point under the pointer, um; null when it left the canvas. */
  hover: [um: [number, number] | null]
  pin: [um: [number, number]]
  /** On the screen: the values of `key` in `range` (`lo,hi`). */
  drawn: [key: string, range: string]
  error: [message: string]
  /** The loading of the slide's tiles changed. */
  slide: [state: SlideState]
}>()

const canvas = ref<HTMLCanvasElement>()
/** The device is lost and not back yet. */
const lost = ref(false)
/** The pin's marker, CSS px of the canvas. */
const marker = ref<[number, number]>()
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
  renderer.setMesh(props.mesh)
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
  ],
  apply,
)
watch([() => props.pin, () => props.cursor], placeMarkers)

/** Gives the renderer what the props say and draws. */
function apply(): void {
  if (!renderer) return
  renderer.setColormap(props.colormap, props.range)
  if (props.values !== shownValues) {
    shownValues = props.values
    if (shownValues) renderer.setValues(shownValues.kind, shownValues.data)
  }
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
  placeMarkers()
  renderer.draw().then(
    () => {
      // only what is still asked for: a later draw reports its own
      const now = `${String(props.range[0])},${String(props.range[1])}`
      if (alive && key === (shownValues?.key ?? '') && range === now) emit('drawn', key, range)
    },
    (error: unknown) => {
      emit('error', error instanceof Error ? error.message : String(error))
    },
  )
}

function placeMarkers(): void {
  marker.value = renderer && props.pin ? renderer.view.toPx(props.pin) : undefined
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
    if (event.pointerType === 'mouse') emit('hover', renderer.view.toUm(at))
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
    const um = renderer.view.toUm(point(event))
    emit('pin', um)
    // a touch has no hover: the probe reads where it pinned
    if (event.pointerType !== 'mouse') emit('hover', um)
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
}
</script>

<template>
  <div class="mesh-view">
    <canvas
      ref="canvas"
      role="img"
      :aria-label="description"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerCancel"
      @pointerleave="onLeave"
      @wheel="onWheel"
      @dblclick="fit"
    ></canvas>
    <svg
      v-if="marker"
      class="pin-marker"
      width="18"
      height="18"
      viewBox="0 0 18 18"
      :style="{ left: `${String(marker[0] - 9)}px`, top: `${String(marker[1] - 9)}px` }"
      aria-hidden="true"
    >
      <circle cx="9" cy="9" r="6" class="halo" />
      <circle cx="9" cy="9" r="6" class="ring" />
      <circle cx="9" cy="9" r="1.5" class="dot" />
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

.pin-marker .halo {
  fill: none;
  stroke: rgb(15 15 15);
  stroke-width: 4;
}

.pin-marker .ring {
  fill: none;
  stroke: rgb(255 255 255);
  stroke-width: 2;
}

.pin-marker .dot {
  fill: rgb(255 255 255);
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
