<!--
  The slice bar of a 3D result: the axis of the slice (x, y or z) and its position along it, by a
  slider over the mesh's extent on that axis and a field for the exact value, um to 0.1 um. Each
  axis keeps the position it was left at while the bar lives; an axis not chosen yet opens at its
  middle.
-->
<script setup lang="ts">
import { computed, ref } from 'vue'
import { formatPosition } from './format'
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

const AXES = [0, 1, 2] as const
/** The position each axis was left at. */
const kept = ref<Partial<Record<Axis, number>>>({})

const lo = computed(() => props.box.min[plane.value.axis])
const hi = computed(() => props.box.max[plane.value.axis])
const name = computed(() => AXIS_NAMES[plane.value.axis])
const shown = computed(() => formatPosition(plane.value.position))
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
    <span class="label slice-label">Slice</span>
    <div class="axes" role="radiogroup" aria-label="Slice axis">
      <button
        v-for="a in AXES"
        :key="a"
        type="button"
        role="radio"
        class="button axis"
        :aria-checked="a === plane.axis"
        :title="`Slices across ${AXIS_NAMES[a]}`"
        @click="chooseAxis(a)"
      >
        {{ AXIS_NAMES[a] }}
      </button>
    </div>
    <input
      class="slider"
      type="range"
      :min="lo"
      :max="hi"
      step="any"
      :value="plane.position"
      :disabled="hi <= lo"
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
        aria-label="Slice position, µm"
        @input="typed = ($event.target as HTMLInputElement).value"
        @change="onField"
        @keydown.enter="onField"
      />
      <span class="unit">µm</span>
    </label>
  </div>
</template>

<style scoped>
.slice-bar {
  display: flex;
  gap: 12px;
  align-items: center;
  min-width: 0;
}

.axes {
  display: inline-flex;
  flex: none;
}

/* the axes as one segmented control: the chosen one in the accent, as a pressed toggle */
.axis {
  width: calc(var(--_control-height) + 2px);
  padding: 0;
  font-weight: 600;
}

.axis + .axis {
  margin-left: -1px;
}

.axis:first-child {
  border-top-right-radius: 0;
  border-bottom-right-radius: 0;
}

.axis:last-child {
  border-top-left-radius: 0;
  border-bottom-left-radius: 0;
}

.axis:not(:first-child, :last-child) {
  border-radius: 0;
}

.axis[aria-checked='true'] {
  position: relative;
  z-index: 1;
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 12%, var(--_bg-card));
  color: var(--_accent);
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
  width: 9ch;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.unit {
  color: var(--_fg-soft);
}

@container (max-width: 719px) {
  .slice-bar {
    display: grid;
    grid-template-areas:
      'label axes where'
      'slider slider slider';
    grid-template-columns: auto auto minmax(0, 1fr);
    gap: 8px 12px;
  }

  .slice-label {
    grid-area: label;
  }

  .axes {
    grid-area: axes;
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
