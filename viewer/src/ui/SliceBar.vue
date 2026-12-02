<!--
  The slice bar of a 3D result: the view (the 2D slice or the 3D view), the axis of the slice (x, y
  or z) and its position along it, by a slider over the mesh's extent on that axis and a field for
  the exact value, um to 0.1 um. Each axis keeps the position it was left at while the bar lives;
  an axis not chosen yet opens at its middle. In the 3D view the slice is the plane of the clip:
  the bar adds the mode of the view, the clip on or off, and the side of the plane it keeps (the
  flip); with the clip off the plane's controls rest.
-->
<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Mode3d } from '../gpu3d/renderer3d'
import { formatPosition } from './format'
import type { Side, View } from './view3d'
import {
  AXIS_NAMES,
  clampSlice,
  tenth,
  type Axis,
  type Box3,
  type SlicePlane,
} from '../slice/plane'

const props = defineProps<{
  /** The mesh's box, um. */
  box: Box3
}>()

const plane = defineModel<SlicePlane>('plane', { required: true })
/** The 2D slice or the 3D view. */
const view = defineModel<View>('view', { default: '2d' })
/** The mode of the 3D view. */
const mode = defineModel<Mode3d>('mode', { default: 'cutaway' })
/** The 3D view clips by the plane. */
const clip = defineModel<boolean>('clip', { default: true })
/** The side of the plane the clip keeps. */
const side = defineModel<Side>('side', { default: 'below' })

/** The modes of the 3D view, by name. */
const MODES: { value: Mode3d; label: string }[] = [{ value: 'cutaway', label: 'Cutaway' }]
/** The plane's controls rest: the 3D view without its clip. */
const resting = computed(() => view.value === '3d' && !clip.value)
const keeps = computed(
  () =>
    `Keeps the side ${side.value} ${name.value} = ${shown.value} µm; ` +
    `flips to the side ${side.value === 'below' ? 'above' : 'below'}`,
)

const AXES = [0, 1, 2] as const
/** The position each axis was left at. */
const kept = ref<Partial<Record<Axis, number>>>({})

const lo = computed(() => props.box.min[plane.value.axis])
const hi = computed(() => props.box.max[plane.value.axis])
const name = computed(() => AXIS_NAMES[plane.value.axis])
const shown = computed(() => formatPosition(plane.value.position))
/**
 * The field as wide as the longest position of the box with a tenth (`100000.5`) needs beside the
 * number's spin buttons, the same on every axis; at least 9 characters.
 */
const fieldWidth = computed(() => {
  const ends = [...props.box.min, ...props.box.max].map((v) => String(tenth(v)).length)
  return `max(9ch, calc(${String(Math.max(...ends) + 2)}ch + 30px))`
})
/** The field's text while it is being typed into; undefined: the position's. */
const typed = ref<string>()

/** `position` on the axis shown, to 0.1 um within the bounds. */
function moveTo(position: number): void {
  if (!Number.isFinite(position)) return
  const next = clampSlice({ axis: plane.value.axis, position: tenth(position) }, props.box)
  if (next.position !== plane.value.position) plane.value = next
}

function chooseAxis(axis: Axis): void {
  if (axis === plane.value.axis) return
  kept.value = { ...kept.value, [plane.value.axis]: plane.value.position }
  const mid = tenth((props.box.min[axis] + props.box.max[axis]) / 2)
  plane.value = clampSlice({ axis, position: kept.value[axis] ?? mid }, props.box)
  typed.value = undefined
}

function onSlider(event: Event): void {
  moveTo(Number((event.target as HTMLInputElement).value))
}

/** The field: applied on Enter or when it is left, its text then the position's again. */
function onField(event: Event): void {
  const text = (event.target as HTMLInputElement).value
  if (text.trim() !== '') moveTo(Number(text))
  typed.value = undefined
}

/**
 * The keys of the slider: an arrow moves it by a hundredth of the extent (with Shift by 0.1 um),
 * Page Up and Down by a tenth; Home and End to the bounds as a slider does.
 */
function onKey(event: KeyboardEvent): void {
  const extent = hi.value - lo.value
  const small = event.shiftKey ? 0.1 : Math.max(tenth(extent / 100), 0.1)
  const steps: Record<string, number> = {
    ArrowRight: small,
    ArrowUp: small,
    ArrowLeft: -small,
    ArrowDown: -small,
    PageUp: extent / 10,
    PageDown: -extent / 10,
  }
  const by = steps[event.key]
  if (by === undefined) return
  event.preventDefault()
  moveTo(plane.value.position + by)
}
</script>

<template>
  <div class="slice-bar" role="group" aria-label="Slice">
    <div class="row" :class="`view-${view}`">
      <div class="view-controls">
        <div class="views" role="radiogroup" aria-label="View">
          <button
            type="button"
            role="radio"
            class="button segment"
            :aria-checked="view === '2d'"
            aria-label="2D slice"
            title="The slice, flat"
            @click="view = '2d'"
          >
            2D
          </button>
          <button
            type="button"
            role="radio"
            class="button segment"
            :aria-checked="view === '3d'"
            aria-label="3D view"
            title="The mesh in 3D, cut by the slice's plane"
            @click="view = '3d'"
          >
            3D
          </button>
        </div>
        <span v-if="view === '2d'" class="label slice-label">Slice</span>
        <template v-else>
          <select
            v-model="mode"
            class="input mode"
            aria-label="3D mode"
            title="What the 3D view shows"
          >
            <option v-for="m in MODES" :key="m.value" :value="m.value">{{ m.label }}</option>
          </select>
          <label class="check" title="Cuts the mesh by the slice's plane">
            <input v-model="clip" type="checkbox" />
            <span>Clip</span>
          </label>
        </template>
      </div>
      <div class="plane-controls">
        <div class="axes" role="radiogroup" aria-label="Slice axis">
          <button
            v-for="a in AXES"
            :key="a"
            type="button"
            role="radio"
            class="button segment axis"
            :aria-checked="a === plane.axis"
            :disabled="resting"
            :title="`Slices across ${AXIS_NAMES[a]}`"
            @click="chooseAxis(a)"
          >
            {{ AXIS_NAMES[a] }}
          </button>
        </div>
        <button
          v-if="view === '3d'"
          type="button"
          class="button icon flip"
          aria-label="Flip the clip"
          :aria-pressed="side === 'above'"
          :disabled="resting"
          :title="keeps"
          @click="side = side === 'below' ? 'above' : 'below'"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <rect x="2.5" y="2.5" width="11" height="11" rx="1.5" fill="none" class="outline" />
            <rect x="2.5" :y="side === 'below' ? 8 : 2.5" width="11" height="5.5" />
            <path d="M1 8 H15" class="plane" />
          </svg>
        </button>
        <input
          class="slider"
          type="range"
          :min="lo"
          :max="hi"
          step="any"
          :value="plane.position"
          :disabled="hi <= lo || resting"
          aria-label="Slice position"
          :aria-valuetext="`${name} ${shown} µm`"
          @input="onSlider"
          @keydown="onKey"
        />
        <label class="where">
          <span class="axis-name">{{ name }}</span>
          <input
            class="input position"
            type="number"
            :min="lo"
            :max="hi"
            step="0.1"
            :value="typed ?? tenth(plane.position)"
            :disabled="resting"
            :style="{ width: fieldWidth }"
            aria-label="Slice position, µm"
            @input="typed = ($event.target as HTMLInputElement).value"
            @change="onField"
            @keydown.enter="onField"
          />
          <span class="unit">µm</span>
        </label>
      </div>
    </div>
  </div>
</template>

<style scoped>
/* the bar lays itself out by its own width: one row where it fits, else the view's controls, the
   plane's and the slider each a row */
.slice-bar {
  min-width: 0;
  container: slice-bar / inline-size;
}

.row {
  display: flex;
  gap: 12px;
  align-items: center;
  min-width: 0;
}

.view-controls,
.plane-controls {
  display: flex;
  gap: 12px;
  align-items: center;
  min-width: 0;
}

.view-controls {
  flex: none;
}

.plane-controls {
  flex: 1 1 auto;
}

.views,
.axes {
  display: inline-flex;
  flex: none;
}

/* a segmented control: the chosen one in the accent, as a pressed toggle */
.segment {
  padding: 0 10px;
  font-weight: 600;
}

.axis {
  width: calc(var(--_control-height) + 2px);
  padding: 0;
}

.segment + .segment {
  margin-left: -1px;
}

.segment:first-child {
  border-top-right-radius: 0;
  border-bottom-right-radius: 0;
}

.segment:last-child {
  border-top-left-radius: 0;
  border-bottom-left-radius: 0;
}

.segment:not(:first-child, :last-child) {
  border-radius: 0;
}

.segment[aria-checked='true'] {
  position: relative;
  z-index: 1;
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 12%, var(--_bg-card));
  color: var(--_accent);
}

/* the focus ring over the neighbours it overlaps */
.segment:focus-visible {
  position: relative;
  z-index: 2;
}

.check {
  display: inline-flex;
  gap: 5px;
  align-items: center;
  white-space: nowrap;
}

.check input {
  margin: 0;
}

.flip[aria-pressed='true'] {
  border-color: var(--_accent);
  color: var(--_accent);
}

.flip .outline {
  stroke: currentColor;
}

.flip .plane {
  stroke: currentColor;
  stroke-dasharray: 2 1.5;
}

.slider {
  flex: 1 1 auto;
  min-width: 0;
  margin: 0;
}

.where {
  display: inline-flex;
  flex: none;
  gap: 6px;
  align-items: center;
  font-variant-numeric: tabular-nums;
}

.axis-name {
  color: var(--_fg-soft);
  font-weight: 600;
}

.position {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.position:disabled {
  opacity: 0.5;
}

.unit {
  color: var(--_fg-soft);
}

@container slice-bar (max-width: 559px) {
  .view-2d {
    flex-direction: column;
    gap: 8px;
    align-items: stretch;
  }
}

@container slice-bar (max-width: 719px) {
  .view-3d {
    flex-direction: column;
    gap: 8px;
    align-items: stretch;
  }
}

@container slice-bar (max-width: 559px) {
  .view-2d .plane-controls,
  .view-3d .plane-controls {
    display: grid;
    grid-template-areas:
      'axes flip where'
      'slider slider slider';
    grid-template-columns: auto auto minmax(0, 1fr);
    gap: 8px 12px;
  }

  .view-2d .plane-controls {
    grid-template-areas:
      'axes where'
      'slider slider';
    grid-template-columns: auto minmax(0, 1fr);
  }

  .axes {
    grid-area: axes;
  }

  .flip {
    grid-area: flip;
  }

  .where {
    grid-area: where;
    justify-self: end;
  }

  .slider {
    grid-area: slider;
  }
}
</style>
