<script setup lang="ts">
// One panel of the voxel viewer: its image, view and colours, a canvas the engine draws into, the
// legend of its range, and a note on what it draws (its level, a time the image is not written at,
// another grid).
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { COLORMAP_NAMES, type ColormapName } from '../../src/gpu/colormap'
import type { VoxelEngine } from '../render/engine'
import type { VoxelMeta } from '../store/meta'
import { heldAt, imageOf } from '../store/meta'
import { formatRange, type RangeChoice } from './ranges'
import type { PanelState } from './state'

const props = defineProps<{
  id: number
  engine: VoxelEngine
  panel: PanelState
  metas: VoxelMeta[]
  storeNames: string[]
  time: number
  range: RangeChoice
  /** The panel's grid differs from the first panel's: no shared slices. */
  otherGrid: boolean
  level: number | undefined
  probe: string
}>()

const emit = defineEmits<{
  change: [panel: PanelState]
  remove: []
  pointer: [x: number, y: number, width: number, height: number]
  drag: [dx: number, dy: number, view: 'volume' | 'slice']
  wheel: [factor: number, view: 'volume' | 'slice']
}>()

const canvas = ref<HTMLCanvasElement>()
let observer: ResizeObserver | undefined

const meta = computed(() => props.metas[props.panel.store])
const images = computed(() => {
  const m = meta.value
  if (!m) return []
  return [...m.fields.map((f) => f.name), ...m.properties.map((p) => p.name)]
})
const units = computed(() => {
  const m = meta.value
  return m ? (imageOf(m, props.panel.image)?.units ?? '') : ''
})

const note = computed(() => {
  const parts: string[] = []
  const m = meta.value
  const image = m ? imageOf(m, props.panel.image) : undefined
  if (image?.kind === 'field' && !image.levels.some((l) => heldAt(image, l.level, props.time))) {
    parts.push('not written at this time')
  }
  if (props.level !== undefined) parts.push(`drawn from level ${String(props.level)}`)
  if (props.otherGrid) {
    parts.push('another grid: the time, the camera and the slice positions (um) are shared')
  }
  return parts.join('; ')
})

function change(patch: Partial<PanelState>): void {
  emit('change', { ...props.panel, ...patch })
}

function onImage(event: Event): void {
  const image = (event.target as HTMLSelectElement).value
  // a new image takes its own default range: the pinned one is dropped
  const rest: PanelState = { ...props.panel, image }
  delete rest.range
  emit('change', rest)
}

function resize(): void {
  const c = canvas.value
  if (!c) return
  const scale = window.devicePixelRatio || 1
  const w = Math.max(1, Math.round(c.clientWidth * scale))
  const h = Math.max(1, Math.round(c.clientHeight * scale))
  if (c.width !== w || c.height !== h) {
    c.width = w
    c.height = h
    props.engine.invalidate()
  }
}

let dragging: { x: number; y: number } | undefined
function onDown(event: PointerEvent): void {
  dragging = { x: event.clientX, y: event.clientY }
  ;(event.target as HTMLElement).setPointerCapture(event.pointerId)
}
function onMove(event: PointerEvent): void {
  const c = canvas.value
  if (c) {
    const r = c.getBoundingClientRect()
    emit('pointer', event.clientX - r.left, event.clientY - r.top, r.width, r.height)
  }
  if (!dragging) return
  emit('drag', event.clientX - dragging.x, event.clientY - dragging.y, props.panel.view)
  dragging = { x: event.clientX, y: event.clientY }
}
function onUp(): void {
  dragging = undefined
}
function onWheel(event: WheelEvent): void {
  event.preventDefault()
  emit('wheel', Math.exp(event.deltaY * 0.001), props.panel.view)
}

onMounted(() => {
  const c = canvas.value
  if (!c) return
  resize()
  props.engine.attach(props.id, c)
  observer = new ResizeObserver(resize)
  observer.observe(c)
})
onBeforeUnmount(() => {
  observer?.disconnect()
  props.engine.detach(props.id)
})
</script>

<template>
  <section class="panel">
    <header>
      <select
        v-if="storeNames.length > 1"
        :value="panel.store"
        aria-label="store"
        @change="change({ store: Number(($event.target as HTMLSelectElement).value) })"
      >
        <option v-for="(name, i) in storeNames" :key="i" :value="i">{{ name }}</option>
      </select>
      <select :value="panel.image" aria-label="image" @change="onImage">
        <option v-for="name in images" :key="name" :value="name">{{ name }}</option>
      </select>
      <select
        :value="panel.view"
        aria-label="view"
        @change="change({ view: ($event.target as HTMLSelectElement).value as 'volume' | 'slice' })"
      >
        <option value="volume">volume</option>
        <option value="slice">slice</option>
      </select>
      <select
        v-if="panel.view === 'slice'"
        :value="panel.axis"
        aria-label="axis"
        @change="change({ axis: Number(($event.target as HTMLSelectElement).value) as 0 | 1 | 2 })"
      >
        <option :value="0">x</option>
        <option :value="1">y</option>
        <option :value="2">z</option>
      </select>
      <select
        :value="panel.colormap"
        aria-label="colormap"
        @change="change({ colormap: ($event.target as HTMLSelectElement).value as ColormapName })"
      >
        <option v-for="name in COLORMAP_NAMES" :key="name" :value="name">{{ name }}</option>
      </select>
      <label class="log">
        <input
          type="checkbox"
          :checked="range.log"
          @change="
            change({
              range: { range: range.range, log: ($event.target as HTMLInputElement).checked },
            })
          "
        />
        log
      </label>
      <button type="button" aria-label="remove panel" @click="emit('remove')">×</button>
    </header>
    <canvas
      ref="canvas"
      @pointerdown="onDown"
      @pointermove="onMove"
      @pointerup="onUp"
      @pointercancel="onUp"
      @wheel="onWheel"
    ></canvas>
    <footer>
      <span class="legend">{{ formatRange(range.range, range.log) }} {{ units }}</span>
      <span class="probe">{{ probe }}</span>
      <span class="panel-note">{{ note }}</span>
    </footer>
  </section>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  border: 1px solid var(--_line);
  border-radius: var(--_radius);
  background: var(--_bg-card);
  overflow: hidden;
}
header,
footer {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  padding: 6px 8px;
  font-size: 12px;
  color: var(--_fg-soft);
}
header button {
  margin-left: auto;
}
canvas {
  flex: 1;
  width: 100%;
  min-height: 160px;
  touch-action: none;
  background: var(--_bg-soft);
}
.panel-note {
  flex-basis: 100%;
}
</style>
