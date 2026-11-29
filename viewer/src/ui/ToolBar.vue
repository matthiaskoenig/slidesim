<!--
  The toolbar: what the mesh is coloured by (layer, colormap, range, opacity) and the lines over it
  (edges, the outlines of the tags), and a fit of the view.
-->
<script setup lang="ts">
import { ref, watch } from 'vue'
import { COLORMAP_NAMES, type ColormapName } from '../gpu/colormap'
import { tagColour } from '../gpu/style'
import { displayUnits } from './format'
import { RANGE_MODES, round3, type RangeMode } from './range'
import type { LayerOption } from './types'

const props = defineProps<{
  layers: LayerOption[]
  tagNames: string[]
  /** The range drawn now: what the inputs show while the range is not fixed. */
  range: [number, number]
}>()

const layer = defineModel<string>('layer', { required: true })
const colormap = defineModel<ColormapName>('colormap', { required: true })
const rangeMode = defineModel<RangeMode>('rangeMode', { required: true })
const fixed = defineModel<[number, number]>('fixed', { required: true })
const opacity = defineModel<number>('opacity', { required: true })
const edges = defineModel<boolean>('edges', { required: true })
const tags = defineModel<string[]>('tags', { required: true })

const emit = defineEmits<{ fit: [] }>()

const fields = () => props.layers.filter((l) => l.kind === 'field')
const cells = () => props.layers.filter((l) => l.kind === 'cells')
const optionLabel = (l: LayerOption) => (l.units ? `${l.id} (${displayUnits(l.units)})` : l.id)

/**
 * The texts of the range inputs: the range drawn to 3 significant digits (`5.00`), or the fixed
 * values as entered. A text which already says the value stays as it is (a fixed range started
 * from `5.00` keeps showing `5.00`). `v-model` of a number input gives a number once the text is
 * one.
 */
const lo = ref<number | string>('')
const hi = ref<number | string>('')
const text = (v: number) => (Number.isFinite(v) ? v.toPrecision(3) : '')
watch(
  () => [rangeMode.value, fixed.value[0], fixed.value[1], props.range[0], props.range[1]],
  () => {
    const fixedMode = rangeMode.value === 'fixed'
    const [a, b] = fixedMode ? fixed.value : props.range
    if (Number(lo.value) !== (fixedMode ? a : round3(a)) || lo.value === '') lo.value = text(a)
    if (Number(hi.value) !== (fixedMode ? b : round3(b)) || hi.value === '') hi.value = text(b)
  },
  { immediate: true },
)

/** The range mode; fixed starts from the range drawn. */
function setMode(mode: RangeMode): void {
  if (mode === 'fixed' && rangeMode.value !== 'fixed') {
    fixed.value = [round3(props.range[0]), round3(props.range[1])]
  }
  rangeMode.value = mode
}

/** An entered value fixes the range. */
function commit(): void {
  const [a, b] = [lo.value, hi.value].map((v) => (String(v).trim() === '' ? NaN : Number(v)))
  if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) return
  fixed.value = [a, b]
  rangeMode.value = 'fixed'
}

function toggleTag(name: string, on: boolean): void {
  tags.value = on ? [...tags.value, name] : tags.value.filter((n) => n !== name)
}

const swatch = (name: string) => `rgb(${tagColour(name).join(' ')})`
</script>

<template>
  <div class="toolbar">
    <label class="control control-layer">
      <span class="label">Layer</span>
      <select v-model="layer" class="input" aria-label="Layer">
        <optgroup v-if="fields().length" label="Fields">
          <option v-for="l in fields()" :key="l.key" :value="l.key">{{ optionLabel(l) }}</option>
        </optgroup>
        <optgroup v-if="cells().length" label="Cell values">
          <option v-for="l in cells()" :key="l.key" :value="l.key">{{ optionLabel(l) }}</option>
        </optgroup>
      </select>
    </label>
    <label class="control">
      <span class="label">Colormap</span>
      <select v-model="colormap" class="input" aria-label="Colormap">
        <option v-for="name in COLORMAP_NAMES" :key="name" :value="name">{{ name }}</option>
      </select>
    </label>
    <div class="control control-range">
      <label class="label" for="range-mode">Range</label>
      <div class="range-body">
        <select
          id="range-mode"
          class="input"
          aria-label="Range"
          :value="rangeMode"
          @change="setMode(($event.target as HTMLSelectElement).value as RangeMode)"
        >
          <option v-for="m in RANGE_MODES" :key="m.mode" :value="m.mode">{{ m.label }}</option>
        </select>
        <input
          v-model="lo"
          class="input number"
          type="number"
          step="any"
          inputmode="decimal"
          aria-label="Range minimum"
          :class="{ auto: rangeMode !== 'fixed' }"
          @change="commit"
        />
        <input
          v-model="hi"
          class="input number"
          type="number"
          step="any"
          inputmode="decimal"
          aria-label="Range maximum"
          :class="{ auto: rangeMode !== 'fixed' }"
          @change="commit"
        />
      </div>
    </div>
    <label class="control control-opacity">
      <span class="label">Opacity</span>
      <span class="slider-body">
        <input
          v-model.number="opacity"
          type="range"
          min="0"
          max="1"
          step="0.05"
          aria-label="Opacity"
        />
        <span class="slider-value">{{ Math.round(opacity * 100) }}&nbsp;%</span>
      </span>
    </label>
    <div class="control control-lines">
      <span class="label">Lines</span>
      <div class="checks">
        <label class="check">
          <input v-model="edges" type="checkbox" />
          <span>Edges</span>
        </label>
        <label v-for="name in tagNames" :key="name" class="check">
          <input
            type="checkbox"
            :checked="tags.includes(name)"
            @change="toggleTag(name, ($event.target as HTMLInputElement).checked)"
          />
          <span class="swatch" :style="{ background: swatch(name) }"></span>
          <span>{{ name }}</span>
        </label>
      </div>
    </div>
    <div class="control control-fit">
      <span class="label" aria-hidden="true">&nbsp;</span>
      <button type="button" class="button" @click="emit('fit')">Fit view</button>
    </div>
  </div>
</template>

<style scoped>
.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  align-items: flex-start;
}

.control {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.control-layer select {
  min-width: 128px;
  max-width: 220px;
}

.range-body,
.slider-body,
.checks {
  display: flex;
  gap: 6px;
  align-items: center;
  height: var(--_control-height);
}

.number {
  box-sizing: border-box;
  width: 84px;
  font-variant-numeric: tabular-nums;
}

.number.auto {
  color: var(--_fg-soft);
}

.slider-body input {
  width: 96px;
}

.slider-value {
  min-width: 4ch;
  color: var(--_fg-soft);
  font-variant-numeric: tabular-nums;
  text-align: right;
}

.checks {
  flex-wrap: wrap;
  gap: 4px 12px;
  height: auto;
  min-height: var(--_control-height);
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

.swatch {
  display: inline-block;
  width: 12px;
  height: 3px;
  border-radius: 1px;
  box-shadow: 0 0 0 1px rgb(15 15 15);
}

@container (max-width: 719px) {
  .toolbar {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px 12px;
  }

  .control-layer select {
    max-width: none;
  }

  .control-range,
  .control-lines {
    grid-column: 1 / -1;
  }

  /* the lines last: opacity and the fit share a row */
  .control-lines {
    order: 1;
  }

  .range-body select {
    flex: 1 1 auto;
    min-width: 0;
  }

  .number {
    flex: 0 1 84px;
    min-width: 0;
  }

  .slider-body input {
    flex: 1 1 auto;
    width: auto;
    min-width: 0;
  }

  .control-fit .button {
    width: 100%;
  }
}
</style>
