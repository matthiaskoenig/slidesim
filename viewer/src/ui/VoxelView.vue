<!--
  The canvas of a voxel panel: the voxel engine of the page draws into it (voxel-shell.ts) the
  view of `panel` (its own, not the shell's: a turn of the camera changes it, the shell is not
  drawn again), and it tells when that view is on the screen whole (`drawn`, as MeshView
  tells its frames), what its variable at its time (`drawnKey`) in `range` on `slice`, in its
  colour scale. The pointer
  moves the view the panels share: in the 2D slice it pans (drag) and zooms (wheel) the camera
  `camera`, as the FEM viewer's slices (the picture's axes of slice/plane.ts, y downwards across
  z); in the 3D view it turns (drag), pans (Shift or the right button) and zooms (wheel) the orbit
  `orbit`. A double click fits the view.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { orbitBy, panBy, zoomBy } from '../gpu3d/orbit'
import { View } from '../gpu/view'
import { planeBounds, type Box3 } from '../slice/plane'
import type { CameraLink } from './camera'
import type { OrbitLink } from './orbit-link'
import type { PanelModel } from './types'
import type { VoxelShell } from './voxel-shell'

const props = defineProps<{
  voxel: VoxelShell
  /** The engine's id of the panel's canvas. */
  id: number
  panel: PanelModel
  /** What the view shows when drawn: its variable at its time (`field:ged@3`). */
  drawnKey: string
  range: [number, number]
  /** The slice (`z:40`), or in 3D the clip (`3d:z:40:below`), as the shell reports it. */
  slice: string
  /** The camera of the 2D slices the panels share. */
  camera: CameraLink
  /** The orbit of the 3D view the panels share; none for a flat store. */
  orbit?: OrbitLink | undefined
  /** The box of the store's grid, um. */
  box: Box3
  /** What the canvas shows, in words (its accessible name). */
  description: string
}>()

const emit = defineEmits<{
  /** On the screen: `key` in `range` (`lo,hi`) on `slice`, in the scale `scale`. */
  drawn: [key: string, range: string, slice: string, scale: 'log' | 'linear']
}>()

/** The panel's view of the engine. */
const view = computed(() => props.voxel.viewOf(props.panel))
const canvas = ref<HTMLCanvasElement>()
/** This canvas, as the camera links know it. */
const self = {}
/** The 2D view under the shared camera: the engine places the picture the same way. */
const view2d = new View()
view2d.setBounds(planeBounds(props.box, view.value.axis))
let observer: ResizeObserver | undefined
let offFrame: (() => void) | undefined
let offCamera: (() => void) | undefined
/** What was told drawn last (`key range slice scale`). */
let told = ''

const is3d = () => view.value.view !== 'slice'

/** The canvas's size, CSS px. */
function size(): [number, number] {
  const c = canvas.value
  return c ? [c.clientWidth, c.clientHeight] : [0, 0]
}

/** The canvas follows its size on the screen, in device px; the views their aspect. */
function resize(): void {
  const c = canvas.value
  if (!c) return
  const dpr = window.devicePixelRatio || 1
  const [w, h] = size()
  view2d.setSize({ width: w, height: h, dpr })
  const width = Math.max(1, Math.round(w * dpr))
  const height = Math.max(1, Math.round(h * dpr))
  if (c.width !== width || c.height !== height) {
    c.width = width
    c.height = height
    props.voxel.engine.value?.invalidate()
  }
  if (is3d() && w > 0 && h > 0) props.orbit?.resize(w / h, self)
}

/**
 * Tells `drawn` once the engine shows the view whole, and each time that changes: after every
 * frame, the engine asked only when there is something new to tell.
 */
function report(): void {
  // the view as the frame had it: a panel's hold for its sample ends with the time, which no
  // computed sees
  const shown = props.voxel.viewOf(props.panel)
  const range = `${String(props.range[0])},${String(props.range[1])}`
  const scale = shown.log ? 'log' : 'linear'
  const now = `${props.drawnKey} ${range} ${props.slice} ${scale}`
  if (now === told || !props.voxel.engine.value?.shows(props.id, shown)) return
  told = now
  emit('drawn', props.drawnKey, range, props.slice, scale)
}

onMounted(() => {
  const c = canvas.value
  if (!c) return
  resize()
  const shared = props.camera.current
  if (shared) view2d.setCamera(shared)
  offCamera = props.camera.on((camera, from) => {
    if (from !== self) view2d.setCamera(camera)
  })
  props.voxel.attach(props.id, c)
  offFrame = props.voxel.onFrame(report)
  observer = new ResizeObserver(resize)
  observer.observe(c)
})

onBeforeUnmount(() => {
  observer?.disconnect()
  offFrame?.()
  offCamera?.()
  props.voxel.detach(props.id)
})

// another axis: its plane's picture, fitted (the shell fits every panel to a new axis)
watch(
  () => view.value.axis,
  (axis) => {
    view2d.setBounds(planeBounds(props.box, axis))
    const shared = props.camera.current
    if (shared) view2d.setCamera(shared)
  },
)
// into the 3D view: its default view fits this canvas's aspect
watch(is3d, (on) => {
  if (on) resize()
})

/** The user moved the 2D view here: the others follow. */
function moved2d(): void {
  props.camera.set(view2d.getCamera(), self)
}

/** Fits the view: the plane's whole picture, or the default view of the 3D view. */
function fit(): void {
  if (is3d()) {
    props.orbit?.reset()
    return
  }
  view2d.fit()
  moved2d()
}

// The pointer: a drag pans the slice, or turns (pans with Shift or the right button) the orbit;
// the wheel zooms.
let press: { id: number; at: [number, number]; pan: boolean } | undefined

function point(event: PointerEvent | WheelEvent): [number, number] {
  const r = canvas.value?.getBoundingClientRect()
  return [event.clientX - (r?.left ?? 0), event.clientY - (r?.top ?? 0)]
}

function onPointerDown(event: PointerEvent): void {
  if (event.button !== 0 && event.button !== 2) return
  canvas.value?.setPointerCapture(event.pointerId)
  press = { id: event.pointerId, at: point(event), pan: event.button === 2 || event.shiftKey }
}

function onPointerMove(event: PointerEvent): void {
  if (press?.id !== event.pointerId) return
  const at = point(event)
  const [dx, dy] = [at[0] - press.at[0], at[1] - press.at[1]]
  press.at = at
  if (!is3d()) {
    view2d.panBy(dx, dy)
    moved2d()
    return
  }
  const orbit = props.orbit
  const o = orbit?.current
  if (!orbit || !o) return
  orbit.set(press.pan ? panBy(o, dx, dy, size()[1]) : orbitBy(o, dx, dy), self)
}

function onPointerUp(event: PointerEvent): void {
  if (press?.id === event.pointerId) press = undefined
}

function onWheel(event: WheelEvent): void {
  event.preventDefault()
  // pixels, lines or pages of scroll alike: a notch of a wheel is about 100 px
  const scale = event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 800 : 1
  const factor = Math.exp((-event.deltaY * scale) / 500)
  if (!is3d()) {
    view2d.zoomAt(point(event), factor)
    moved2d()
    return
  }
  const orbit = props.orbit
  const o = orbit?.current
  if (orbit && o) orbit.set(zoomBy(o, factor, props.box), self)
}
</script>

<template>
  <div class="voxel-view">
    <canvas
      ref="canvas"
      role="img"
      :aria-label="description"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerUp"
      @wheel="onWheel"
      @dblclick="fit"
      @contextmenu.prevent
    ></canvas>
  </div>
</template>

<style scoped>
.voxel-view {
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
</style>
