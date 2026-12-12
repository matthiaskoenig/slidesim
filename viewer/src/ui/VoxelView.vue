<!--
  The canvas of a voxel panel: the voxel engine of the page draws into it (voxel-shell.ts) the
  view of `panel` (its own, not the shell's: a turn of the camera changes it, the shell is not
  drawn again), and it tells when that view is on the screen whole (`drawn`, as MeshView
  tells its frames), what its variable at its time (`drawnKey`) in `range` on `slice`, in its
  colour scale. The pointer
  moves the view the panels share: in the 2D slice it pans (drag) and zooms (wheel) the camera
  `camera`, as the FEM viewer's slices (the picture's axes of slice/plane.ts, y downwards across
  z); in the 3D view it turns (drag), pans (Shift or the right button) and zooms (wheel) the orbit
  `orbit`. A double click fits the view. In the 2D slice the probe is where the mouse is (`hover`:
  the picture's point, um, as MeshView tells it, through the camera), and where a touch taps. In
  the 3D view it is what the engine picks there (`pick`: the surface under the pointer, or where
  the ray enters the grid, and the time of the view it was picked in): picked on pointer moves,
  never per frame, one pick at a time, the latest position winning (pick-pass.ts `PickQueue`), and
  again where the view changes under a resting mouse or the panels' last tap (the shell's `tap`,
  one for all panels): it turned, a new time, drawn whole, or what a pick sees was drawn (the
  tubes, the iso-surfaces); not while a drag turns it (the shell's `turning`), and once at its end.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { orbitBy, panBy, zoomBy } from '../gpu3d/orbit'
import { View } from '../gpu/view'
import { planeBounds, type Box3 } from '../slice/plane'
import { PickQueue, type VoxelPick } from '../../voxel/gpu/pick-pass'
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
  /** The probe's point of the slice's picture, um (slice/plane.ts `fromPicture`); none: away. */
  hover: [um: [number, number] | null]
  /** The probe in the 3D view: what was picked (none: nothing, or away) in the view of `time`. */
  pick: [picked: VoxelPick | null, time: number]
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
/** What a pick saw drawn in the last frame (the engine's `pickable`). */
let pickable = ''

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
  // the slice's picture under a resting mouse moved with the size (a panel removed or added)
  else if (!is3d() && mouse) hover(mouse)
}

/**
 * Tells `drawn` once the engine shows the view whole, and each time that changes: after every
 * frame, the engine asked only when there is something new to tell.
 */
function report(): void {
  // what a pick sees was drawn, or is no longer (the tubes, made after the first picture; the
  // iso-surfaces of a new time): what lies under a resting pointer may have changed
  const seen = props.voxel.engine.value?.pickable(props.id) ?? ''
  if (seen !== pickable) {
    pickable = seen
    pickAgain()
  }
  // the view as the frame had it: a panel's hold for its sample ends with the time, which no
  // computed sees
  const shown = props.voxel.viewOf(props.panel)
  const range = `${String(props.range[0])},${String(props.range[1])}`
  const scale = shown.log ? 'log' : 'linear'
  const now = `${props.drawnKey} ${range} ${props.slice} ${scale}`
  if (now === told || !props.voxel.engine.value?.shows(props.id, shown)) return
  told = now
  emit('drawn', props.drawnKey, range, props.slice, scale)
  // what lies under a resting mouse may have changed with it (the iso-surfaces of a new time)
  pickAgain()
}

onMounted(() => {
  const c = canvas.value
  if (!c) return
  resize()
  const shared = props.camera.current
  if (shared) view2d.setCamera(shared)
  offCamera = props.camera.on((camera, from) => {
    if (from !== self) {
      view2d.setCamera(camera)
      // another panel moved the view under this one's resting mouse
      if (!is3d() && mouse) hover(mouse)
    }
  })
  props.voxel.attach(props.id, c)
  offFrame = props.voxel.onFrame(report)
  observer = new ResizeObserver(resize)
  observer.observe(c)
})

onBeforeUnmount(() => {
  picks.clear()
  letGo()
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
  if (!on) {
    picks.clear()
    letGo()
    return
  }
  resize()
  // the 3D view's probe is no point of the slice
  emit('hover', null)
  pickAgain()
})
// the 3D view changed under a resting mouse (it turned, another time, mode, clip or levels): what
// lies there now
watch(view, pickAgain)
// a drag of the 3D view ended (in any panel): what lies under the probe in the view it turned to
watch(props.voxel.turning, (on) => {
  if (!on) pickAgain()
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
  if (mouse) hover(mouse)
}

// The pointer: a drag pans the slice, or turns (pans with Shift or the right button) the orbit;
// the wheel zooms.
let press:
  { id: number; at: [number, number]; pan: boolean; moved: boolean; turns?: boolean } | undefined
/** CSS px a press may move and still be a tap. */
const TAP_SLOP = 4
/** Where the mouse is over the canvas, CSS px; none: away. */
let mouse: [number, number] | undefined

/** This panel lets go of the shell's tap and turn it holds (it leaves the 3D view, or the page). */
function letGo(): void {
  props.voxel.untap(props.id)
  if (press?.turns) props.voxel.turn(false)
  press = undefined
}

/**
 * The 3D view's picks: run one at a time, the latest position winning; told with the time of the
 * view they were picked in, while the view is 3D.
 */
const picks = new PickQueue<{ picked: VoxelPick | undefined; time: number } | undefined>(
  async ([x, y]) => {
    const e = props.voxel.engine.value
    if (!e || !is3d()) return undefined
    const shown = props.voxel.viewOf(props.panel)
    return { picked: await e.pick(props.id, shown, x, y), time: shown.time }
  },
  (result) => {
    if (!is3d()) return
    // a pick which failed: nothing picked, at the time shown
    if (result) emit('pick', result.picked ?? null, result.time)
    else emit('pick', null, view.value.time)
  },
)

/** The probe at `at` (CSS px): the slice's point, or in the 3D view a pick; none: away. */
function hover(at: [number, number] | undefined): void {
  if (!is3d()) {
    emit('hover', at ? view2d.toUm(at) : null)
    return
  }
  if (at) {
    picks.ask(at)
    return
  }
  picks.clear()
  emit('pick', null, view.value.time)
}

/**
 * The 3D view's pick again under a resting mouse, or where the panels' last tap was, in this
 * panel (not while a drag turns the view).
 */
function pickAgain(): void {
  if (!is3d() || props.voxel.turning.value) return
  const at = mouse ?? props.voxel.tapOf(props.id)
  if (at) picks.ask(at)
}

function point(event: PointerEvent | WheelEvent): [number, number] {
  const r = canvas.value?.getBoundingClientRect()
  return [event.clientX - (r?.left ?? 0), event.clientY - (r?.top ?? 0)]
}

function onPointerDown(event: PointerEvent): void {
  if (event.button !== 0 && event.button !== 2) return
  canvas.value?.setPointerCapture(event.pointerId)
  const at = point(event)
  press = { id: event.pointerId, at, pan: event.button === 2 || event.shiftKey, moved: false }
}

function onPointerMove(event: PointerEvent): void {
  const at = point(event)
  if (event.pointerType === 'mouse') {
    mouse = at
    // the mouse probes: a tap's point no longer
    props.voxel.untap()
  }
  if (press?.id !== event.pointerId) {
    if (event.pointerType === 'mouse') hover(at)
    return
  }
  const [dx, dy] = [at[0] - press.at[0], at[1] - press.at[1]]
  if (!press.moved && Math.hypot(dx, dy) <= TAP_SLOP) return
  press.moved = true
  press.at = at
  if (!is3d()) {
    view2d.panBy(dx, dy)
    moved2d()
    if (event.pointerType === 'mouse') hover(at)
    return
  }
  const orbit = props.orbit
  const o = orbit?.current
  if (!orbit || !o) return
  if (!press.turns) {
    press.turns = true
    props.voxel.turn(true)
  }
  orbit.set(press.pan ? panBy(o, dx, dy, size()[1]) : orbitBy(o, dx, dy), self)
}

function onPointerUp(event: PointerEvent): void {
  if (press?.id !== event.pointerId) return
  const moved = press.moved
  const at = point(event)
  // the drag's turn ends: the panels pick again where the probe is (the shell's `turning`)
  if (press.turns) props.voxel.turn(false)
  press = undefined
  if (event.pointerType !== 'mouse') {
    // a touch has no hover: the probe reads where it tapped, the panels' one tap
    if (!moved) {
      if (is3d()) props.voxel.tap(props.id, at)
      hover(at)
    }
    return
  }
  // a drag let go of beyond the canvas (it held the pointer): the mouse is away
  const [w, h] = size()
  if (at[0] < 0 || at[1] < 0 || at[0] > w || at[1] > h) {
    mouse = undefined
    hover(undefined)
    return
  }
  // the 3D view turned under it: what lies there now
  if (moved && is3d()) hover(at)
}

function onPointerCancel(event: PointerEvent): void {
  if (press?.id !== event.pointerId) return
  if (press.turns) props.voxel.turn(false)
  press = undefined
}

function onLeave(event: PointerEvent): void {
  if (event.pointerType !== 'mouse') return
  mouse = undefined
  if (!press) hover(undefined)
}

function onWheel(event: WheelEvent): void {
  event.preventDefault()
  // pixels, lines or pages of scroll alike: a notch of a wheel is about 100 px
  const scale = event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 800 : 1
  const factor = Math.exp((-event.deltaY * scale) / 500)
  if (!is3d()) {
    mouse = point(event)
    view2d.zoomAt(mouse, factor)
    moved2d()
    hover(mouse)
    return
  }
  const orbit = props.orbit
  const o = orbit?.current
  if (orbit && o) orbit.set(zoomBy(o, factor, props.box), self)
  mouse = point(event)
  props.voxel.untap()
  hover(mouse)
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
      @pointercancel="onPointerCancel"
      @pointerleave="onLeave"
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
