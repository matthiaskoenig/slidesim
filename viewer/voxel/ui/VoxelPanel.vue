<script setup lang="ts">
// One panel of the voxel viewer: its image, view and colours, a canvas the engine draws into, the
// legend of its range, and a note on what it draws (its level, a time the image is not written at,
// another grid).
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { COLORMAP_NAMES, type ColormapName } from '../../src/gpu/colormap'
import { flatNote, type VoxelEngine } from '../render/engine'
import type { VoxelMeta } from '../store/meta'
import { heldAt, imageOf } from '../store/meta'
import { displayUnits } from '../../src/ui/format'
import ImageInfo from '../../src/ui/ImageInfo.vue'
import { formatNumber, formatRange, type RangeChoice } from './ranges'
import type { PanelState, PanelViewMode, VesselColour, VesselStyle } from './state'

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
  /** The iso view's values (its own, else the defaults inside the range). */
  isoLevels: number[]
  /** The store holds the tissue's velocity: the flow can be drawn. */
  hasVelocity: boolean
  /** The vessel pieces of the panel's store (not known yet: undefined). */
  vesselPieces: number | undefined
  /** What the engine says of the panel's layers. */
  engineNote: string
  /** The position of the panel's plane along its axis, um (the slice, the cut, the seeds). */
  plane: number
}>()

const emit = defineEmits<{
  change: [panel: PanelState]
  remove: []
  plane: [um: number]
  pointer: [x: number, y: number, width: number, height: number]
  drag: [dx: number, dy: number, view: PanelViewMode]
  wheel: [factor: number, view: PanelViewMode]
}>()

const canvas = ref<HTMLCanvasElement>()
let observer: ResizeObserver | undefined

const meta = computed(() => props.metas[props.panel.store])
const images = computed(() => {
  const m = meta.value
  if (!m) return []
  return [...m.fields.map((f) => f.name), ...m.properties.map((p) => p.name)]
})
const image = computed(() => {
  const m = meta.value
  return m ? imageOf(m, props.panel.image) : undefined
})
/** The image's units as shown: its description's, else its arrays' (stores before them). */
const units = computed(() => displayUnits(image.value?.info?.units ?? image.value?.units ?? ''))

/**
 * The extent of the grid along the panel's axis, and a voxel's step, um; `one`: the grid is one
 * voxel thick along it, a plane with one place.
 */
const axisRange = computed(() => {
  const m = meta.value
  if (!m) return { min: 0, max: 1, step: 1, one: false }
  const a = props.panel.axis
  const lo = m.grid.minUm[a]
  const step = m.grid.voxelUm
  return { min: lo, max: lo + m.grid.dims[a] * step, step, one: m.grid.dims[a] === 1 }
})

/**
 * Why the panel's view draws nothing of a store one voxel thick: a volume, iso-surfaces, or a
 * slice across another axis than the flat one.
 */
const flat = computed(() => flatNote(props.panel, meta.value))

const note = computed(() => {
  if (flat.value) return [flat.value, ...(props.otherGrid ? [OTHER_GRID] : [])].join('; ')
  const parts: string[] = []
  const img = image.value
  if (img?.kind === 'field' && !img.levels.some((l) => heldAt(img, l.level, props.time))) {
    parts.push('not written at this time')
  }
  if (props.level !== undefined) parts.push(`drawn from level ${String(props.level)}`)
  if (!props.hasVelocity && (props.panel.flow?.lines || props.panel.flow?.arrows)) {
    parts.push('flow: no velocity in this store (runs before the velocities were stored)')
  }
  if (props.engineNote) parts.push(props.engineNote)
  if (props.otherGrid) parts.push(OTHER_GRID)
  return parts.join('; ')
})

const OTHER_GRID = 'another grid: the time, the camera and the slice positions (um) are shared'

function change(patch: Partial<PanelState>): void {
  emit('change', { ...props.panel, ...patch })
}

/** The pressures of the store a slice can show the iso-lines of. */
const pressures = computed(() =>
  (meta.value?.properties ?? []).map((p) => p.name).filter((n) => n.startsWith('pressure')),
)

function onLines(event: Event): void {
  const lines = (event.target as HTMLSelectElement).value
  const rest: PanelState = { ...props.panel }
  if (lines) rest.lines = lines
  else delete rest.lines
  emit('change', rest)
}

/** Sets the iso values from a list of numbers; an empty or bad list goes back to the defaults. */
function onIso(event: Event): void {
  const text = (event.target as HTMLInputElement).value
  const values = text
    .split(/[\s,;]+/)
    .filter((t) => t !== '')
    .map(Number)
  const rest: PanelState = { ...props.panel }
  if (values.length > 0 && values.every((v) => Number.isFinite(v))) rest.iso = values.slice(0, 4)
  else delete rest.iso
  emit('change', rest)
}

/** How the panel draws the vessels, and whether it draws them (some, in a 3D view). */
const vesselStyle = computed<VesselStyle>(() => props.panel.vessels ?? 'tubes')
const vesselsDrawn = computed(
  () => props.panel.view !== 'slice' && vesselStyle.value !== 'none' && props.vesselPieces !== 0,
)

/** Turns a flow layer on or off. */
function onFlow(layer: 'lines' | 'arrows', on: boolean): void {
  change({ flow: { ...props.panel.flow, [layer]: on } })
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
      <div class="controls">
        <div class="group" role="group" aria-label="view">
          <select
            v-if="storeNames.length > 1"
            :value="panel.store"
            aria-label="store"
            @change="change({ store: Number(($event.target as HTMLSelectElement).value) })"
          >
            <option v-for="(name, i) in storeNames" :key="i" :value="i">{{ name }}</option>
          </select>
          <span class="together">
            <select :value="panel.image" aria-label="image" @change="onImage">
              <option v-for="name in images" :key="name" :value="name">{{ name }}</option>
            </select>
            <ImageInfo :name="panel.image" :info="image?.info" />
          </span>
          <select
            :value="panel.view"
            aria-label="view"
            @change="change({ view: ($event.target as HTMLSelectElement).value as PanelViewMode })"
          >
            <option value="volume">volume</option>
            <option value="iso">iso-surfaces</option>
            <option value="slice">slice</option>
          </select>
          <span class="together">
            <select
              :value="panel.axis"
              aria-label="axis"
              @change="
                change({ axis: Number(($event.target as HTMLSelectElement).value) as 0 | 1 | 2 })
              "
            >
              <option :value="0">x</option>
              <option :value="1">y</option>
              <option :value="2">z</option>
            </select>
            <input
              class="plane"
              type="range"
              aria-label="plane position"
              :title="
                axisRange.one
                  ? `the grid is one voxel thick along ${['x', 'y', 'z'][panel.axis]}: one plane`
                  : `the ${['x', 'y', 'z'][panel.axis]} plane at ${formatNumber(plane)} um: the slice, the cut, the flow's seeds`
              "
              :disabled="axisRange.one"
              :min="axisRange.min"
              :max="axisRange.max"
              :step="axisRange.step"
              :value="plane"
              @input="emit('plane', Number(($event.target as HTMLInputElement).value))"
            />
          </span>
        </div>
        <div class="group" role="group" aria-label="colour">
          <select
            :value="panel.colormap"
            aria-label="colormap"
            @change="
              change({ colormap: ($event.target as HTMLSelectElement).value as ColormapName })
            "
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
          <input
            v-if="panel.view === 'iso'"
            class="iso"
            :value="isoLevels.map((v) => formatNumber(v)).join(', ')"
            aria-label="iso values"
            title="the values of the iso-surfaces, up to four"
            @change="onIso"
          />
        </div>
        <div class="group" role="group" aria-label="layers">
          <select
            v-if="panel.view === 'slice' && pressures.length > 0"
            :value="panel.lines ?? ''"
            aria-label="lines"
            title="iso-lines of a pressure on the slice"
            @change="onLines"
          >
            <option value="">no lines</option>
            <option v-for="name in pressures" :key="name" :value="name">{{ name }} lines</option>
          </select>
          <span class="together">
            <label
              :title="
                hasVelocity ? 'flow lines through the slice plane' : 'no velocity in this store'
              "
            >
              <input
                type="checkbox"
                aria-label="flow lines"
                :disabled="!hasVelocity"
                :checked="hasVelocity && panel.flow?.lines === true"
                @change="onFlow('lines', ($event.target as HTMLInputElement).checked)"
              />
              flow
            </label>
            <label
              v-if="panel.view === 'slice'"
              :title="hasVelocity ? 'arrows of the velocity' : 'no velocity in this store'"
            >
              <input
                type="checkbox"
                aria-label="arrows"
                :disabled="!hasVelocity"
                :checked="hasVelocity && panel.flow?.arrows === true"
                @change="onFlow('arrows', ($event.target as HTMLInputElement).checked)"
              />
              arrows
            </label>
          </span>
          <label v-if="panel.view !== 'slice'" title="cut away what lies before the slice plane">
            <input
              type="checkbox"
              aria-label="cut"
              :checked="panel.cut === true"
              @change="change({ cut: ($event.target as HTMLInputElement).checked })"
            />
            cut
          </label>
          <span class="together">
            <select
              v-if="panel.view !== 'slice'"
              :value="vesselStyle"
              aria-label="vessels"
              :disabled="vesselPieces === 0"
              :title="
                vesselPieces === 0
                  ? 'no vessels in this store'
                  : 'the vessels: tubes of their radii, lines, or none'
              "
              @change="
                change({ vessels: ($event.target as HTMLSelectElement).value as VesselStyle })
              "
            >
              <option value="tubes">tubes</option>
              <option value="lines">lines</option>
              <option value="none">no vessels</option>
            </select>
            <select
              v-if="vesselsDrawn"
              :value="panel.vesselColour ?? 'lumen'"
              aria-label="vessel colour"
              title="the vessels' colour: their lumen concentration of the image (where the store has it), or their tree"
              @change="
                change({ vesselColour: ($event.target as HTMLSelectElement).value as VesselColour })
              "
            >
              <option value="lumen">by lumen</option>
              <option value="tree">by tree</option>
            </select>
          </span>
        </div>
      </div>
      <button type="button" class="remove" aria-label="remove panel" @click="emit('remove')">
        ×
      </button>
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
      <span class="legend"
        >{{ formatRange(range.range, range.log) }}{{ units ? ` ${units}` : '' }}</span
      >
      <span class="probe">{{ probe }}</span>
      <span class="panel-note">{{ note }}</span>
    </footer>
  </section>
</template>

<style scoped>
.panel {
  display: grid;
  grid-row: span 3;
  grid-template-rows: subgrid;
  row-gap: 0;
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
/*
 * The header: its controls, and the panel's remove button at its top right. The controls in groups
 * (the view, the colour, the layers): a group wraps whole to the next row; one wider than its
 * panel wraps within itself, never inside a `.together` (an image and its information, the axis
 * and its plane, flow and arrows, the vessels' two menus).
 */
header {
  flex-wrap: nowrap;
  align-items: flex-start;
}
.controls {
  flex: 1;
  display: flex;
  flex-wrap: wrap;
  align-content: flex-start;
  align-items: center;
  gap: 6px 12px;
  min-width: 0;
}
.group,
.together {
  display: flex;
  align-items: center;
  gap: 6px;
}
.group {
  flex-wrap: wrap;
  min-width: 0;
}
.together {
  flex-wrap: nowrap;
}
/* a menu as wide as its choice, not its widest option: the groups fit a narrow panel's row */
header select {
  field-sizing: content;
}
header label {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}
header input[type='checkbox'] {
  margin: 0;
}
.iso {
  width: 12em;
}
.plane {
  width: 5.5em;
  margin: 0;
}
canvas {
  width: 100%;
  height: 100%;
  min-height: 160px;
  touch-action: none;
  background: var(--_bg-soft);
}
.panel-note {
  flex-basis: 100%;
}
</style>
