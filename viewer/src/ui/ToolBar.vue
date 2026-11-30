<!--
  The toolbar: the variables shown (a panel each: chips, one removed by its button, another added
  from the list; the last one stays), the opacity of the mesh's colours and the lines over it
  (edges, the outlines of the tags), the same in every panel, a fit of the view, and, under a
  result with a slide, the slide (its name, shown or not, its brightness, contrast and opacity) on
  a row of its own. The colormap and the range of each panel are in its legend.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { tagColour } from '../gpu/style'
import { displayUnits, readable } from './format'
import type { LayerOption } from './types'

const props = defineProps<{
  layers: LayerOption[]
  tagNames: string[]
  /** The name of the slide under the mesh, if there is one: its controls are shown. */
  slideName?: string | undefined
}>()
const hasSlide = computed(() => props.slideName !== undefined)

/** The keys of the variables shown, in the order of their panels. */
const selected = defineModel<string[]>('selected', { required: true })
const opacity = defineModel<number>('opacity', { required: true })
const edges = defineModel<boolean>('edges', { required: true })
const tags = defineModel<string[]>('tags', { required: true })
const slideOn = defineModel<boolean>('slideOn', { default: true })
const brightness = defineModel<number>('brightness', { default: 0 })
const contrast = defineModel<number>('contrast', { default: 1 })
const slideOpacity = defineModel<number>('slideOpacity', { default: 1 })

/** A share as a percentage, signed when asked (`+20 %`). */
const percent = (v: number, signed = false) => {
  const n = Math.round(v * 100)
  return `${signed && n > 0 ? '+' : ''}${n < 0 ? '\u2212' : ''}${String(Math.abs(n))}\u00a0%`
}

const emit = defineEmits<{ fit: [] }>()

/** The variables not shown: those the list offers. */
const others = computed(() => props.layers.filter((l) => !selected.value.includes(l.key)))
const fields = () => others.value.filter((l) => l.kind === 'field')
const cells = () => others.value.filter((l) => l.kind === 'cells')
const optionLabel = (l: LayerOption) => (l.units ? `${l.id} (${displayUnits(l.units)})` : l.id)
const chips = computed(() =>
  selected.value.flatMap((key) => props.layers.filter((l) => l.key === key)),
)

/** A variable chosen from the list: a panel more; the list shows its prompt again. */
function add(event: Event): void {
  const select = event.target as HTMLSelectElement
  const key = select.value
  select.value = ''
  if (key && !selected.value.includes(key)) selected.value = [...selected.value, key]
}

function remove(key: string): void {
  if (selected.value.length > 1) selected.value = selected.value.filter((k) => k !== key)
}

function toggleTag(name: string, on: boolean): void {
  tags.value = on ? [...tags.value, name] : tags.value.filter((n) => n !== name)
}

const swatch = (name: string) => `rgb(${tagColour(name).join(' ')})`
</script>

<template>
  <div class="toolbar">
    <div class="control control-vars" role="group" aria-labelledby="variables-label">
      <span id="variables-label" class="label">Variables</span>
      <div class="chips">
        <span
          v-for="l in chips"
          :key="l.key"
          class="chip"
          :data-layer="l.key"
          :title="optionLabel(l)"
          ><span class="chip-name">{{ l.id }}</span
          ><button
            type="button"
            class="chip-remove"
            :aria-label="`Remove ${l.id}`"
            :title="selected.length > 1 ? `Remove ${l.id}` : 'The last variable stays'"
            :disabled="selected.length <= 1"
            @click="remove(l.key)"
          >
            <svg width="8" height="8" viewBox="0 0 8 8" aria-hidden="true">
              <path d="M1 1 L7 7 M7 1 L1 7" />
            </svg></button
        ></span>
        <select
          class="input add"
          aria-label="Add variable"
          title="Show another variable in a panel of its own"
          :disabled="others.length === 0"
          @change="add"
        >
          <option value="" disabled selected>Add…</option>
          <optgroup v-if="fields().length" label="Fields">
            <option v-for="l in fields()" :key="l.key" :value="l.key">
              {{ optionLabel(l) }}
            </option>
          </optgroup>
          <optgroup v-if="cells().length" label="Cell values">
            <option v-for="l in cells()" :key="l.key" :value="l.key">
              {{ optionLabel(l) }}
            </option>
          </optgroup>
        </select>
      </div>
    </div>
    <label class="control control-opacity">
      <span class="label">{{ hasSlide ? 'Mesh opacity' : 'Opacity' }}</span>
      <span class="slider-body">
        <input
          v-model.number="opacity"
          type="range"
          min="0"
          max="1"
          step="0.05"
          :aria-label="hasSlide ? 'Mesh opacity' : 'Opacity'"
        />
        <span class="slider-value">{{ percent(opacity) }}</span>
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
          <span>{{ readable(name) }}</span>
        </label>
      </div>
    </div>
    <div class="control control-fit">
      <span class="label" aria-hidden="true">&nbsp;</span>
      <button type="button" class="button" @click="emit('fit')">Fit view</button>
    </div>
    <template v-if="hasSlide">
      <div class="row-break" aria-hidden="true"></div>
      <div class="control control-slide">
        <span class="label">Slide</span>
        <div class="checks">
          <label class="check">
            <input v-model="slideOn" type="checkbox" aria-label="Show the slide" />
            <span>Show</span>
          </label>
          <span class="slide-name" :title="slideName">{{ slideName }}</span>
        </div>
      </div>
      <label class="control control-slider">
        <span class="label">Brightness</span>
        <span class="slider-body">
          <input
            v-model.number="brightness"
            type="range"
            min="-0.5"
            max="0.5"
            step="0.01"
            aria-label="Brightness"
            :disabled="!slideOn"
          />
          <span class="slider-value">{{ percent(brightness, true) }}</span>
        </span>
      </label>
      <label class="control control-slider">
        <span class="label">Contrast</span>
        <span class="slider-body">
          <input
            v-model.number="contrast"
            type="range"
            min="0"
            max="3"
            step="0.05"
            aria-label="Contrast"
            :disabled="!slideOn"
          />
          <span class="slider-value">{{ percent(contrast) }}</span>
        </span>
      </label>
      <label class="control control-slider">
        <span class="label">Slide opacity</span>
        <span class="slider-body">
          <input
            v-model.number="slideOpacity"
            type="range"
            min="0"
            max="1"
            step="0.05"
            aria-label="Slide opacity"
            :disabled="!slideOn"
          />
          <span class="slider-value">{{ percent(slideOpacity) }}</span>
        </span>
      </label>
    </template>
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

.control-vars {
  max-width: 100%;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  min-height: var(--_control-height);
}

/* a chip: the variable's name and its remove button, as tall as the controls */
.chip {
  display: inline-flex;
  box-sizing: border-box;
  align-items: center;
  height: var(--_control-height);
  padding: 0 2px 0 9px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-soft);
  white-space: nowrap;
}

.chip-name {
  overflow: hidden;
  max-width: 18ch;
  text-overflow: ellipsis;
}

.chip-remove {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  margin: 0 0 0 3px;
  padding: 0;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--_fg-soft);
  cursor: pointer;
}

.chip-remove svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.5;
  stroke-linecap: round;
}

.chip-remove:hover:not(:disabled) {
  background: var(--_line);
  color: var(--_fg);
}

.chip-remove:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 0;
}

.chip-remove:disabled {
  cursor: default;
  opacity: 0.35;
}

.add {
  width: 92px;
}

.slider-body,
.checks {
  display: flex;
  gap: 6px;
  align-items: center;
  height: var(--_control-height);
}

.slider-body input {
  width: 96px;
}

.slider-value {
  min-width: 5ch;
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

.slide-name {
  overflow: hidden;
  max-width: 28ch;
  color: var(--_fg-soft);
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* the slide's controls start a row of their own */
.row-break {
  flex-basis: 100%;
  height: 0;
}

input[type='range']:disabled + .slider-value {
  opacity: 0.5;
}

@container (max-width: 719px) {
  .toolbar {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px 12px;
  }

  .control-vars,
  .control-lines {
    grid-column: 1 / -1;
  }

  /* the lines after the fit: opacity and the fit share a row; the slide's controls last */
  .control-lines {
    order: 1;
  }

  .control-slide,
  .control-slider {
    order: 2;
  }

  .row-break {
    display: none;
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
