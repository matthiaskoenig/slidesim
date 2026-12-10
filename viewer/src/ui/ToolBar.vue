<!--
  The toolbar: the variables shown, a panel each, as chips (the fields, the cell values, a voxel
  store's imaging and, where the run has them, its steady pressure and its fixed properties, each
  with its description as its hint): a chip's list switches its panel to another variable in
  place, its button removes it (not the last one), and the Add menu adds a panel (a menu button:
  moving through its items adds nothing, choosing one adds it). Then the opacity of the mesh's
  colours (the tissue's) and the lines over it (edges, the outlines of the tags; with a
  perfusion, `flow`, the pressure lines and the flow arrows, and the arrows' opacity), the same in
  every panel (a voxel store has no edges or tissue opacity of its own yet), where the view shows
  vessel trees the trees shown (a check box with its swatch each), whether whole, and their
  opacity, a fit of the view, and, under a result with a slide, the slide (its name, shown or not,
  its brightness, contrast and opacity) on a row of its own. The colormap and the range of each
  panel are in its legend.
-->
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref } from 'vue'
import { displayUnits, readable } from './format'
import type { LayerOption } from './types'

const props = defineProps<{
  layers: LayerOption[]
  tagNames: string[]
  /** The colour of a tag's swatch, as CSS (that of its outline among the tags of the mesh). */
  swatch: (name: string) => string
  /** The name of the slide under the mesh, if there is one: its controls are shown. */
  slideName?: string | undefined
  /** A slide resampled onto the result's frame, in short and in full, beside its name. */
  slideNote?: { short: string; full: string } | undefined
  /** Whether the view draws a perfusion: its lines, arrows and their opacity are shown. */
  flow?: boolean
  /** The vessel trees of the view, their names and swatches (CSS): none, no controls of them. */
  trees?: { name: string; label: string; colour: string }[] | undefined
  /** A voxel store: no edges and no tissue opacity (they are a mesh's for now). */
  voxel?: boolean
}>()
/** The lines over the values the view offers: the edges, the tags, the perfusion's. */
const hasLines = computed(() => !props.voxel || props.tagNames.length > 0 || props.flow)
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
const plines = defineModel<boolean>('plines', { default: false })
const arrows = defineModel<boolean>('arrows', { default: false })
const aop = defineModel<number>('aop', { default: 1 })
const treesShown = defineModel<string[]>('treesShown', { default: () => [] })
const vesselOpacity = defineModel<number>('vesselOpacity', { default: 1 })
const wholeTrees = defineModel<boolean>('wholeTrees', { default: false })

/** A share as a percentage, signed when asked (`+20 %`). */
const percent = (v: number, signed = false) => {
  const n = Math.round(v * 100)
  return `${signed && n > 0 ? '+' : ''}${n < 0 ? '\u2212' : ''}${String(Math.abs(n))}\u00a0%`
}

const emit = defineEmits<{ fit: [] }>()

/** The variables not shown: those Add offers, and each chip's list besides its own. */
const others = computed(() => props.layers.filter((l) => !selected.value.includes(l.key)))
const fieldsOf = (list: LayerOption[]) => list.filter((l) => l.kind === 'field')
const cellsOf = (list: LayerOption[]) => list.filter((l) => l.kind === 'cells')
const imagingOf = (list: LayerOption[]) => list.filter((l) => l.kind === 'imaging')
const flowOf = (list: LayerOption[]) => list.filter((l) => l.kind === 'flow')
const propertiesOf = (list: LayerOption[]) => list.filter((l) => l.kind === 'property')
/** A variable's name as shown. */
const nameOf = (l: LayerOption) => l.label ?? l.id
const optionLabel = (l: LayerOption) =>
  l.units ? `${nameOf(l)} (${displayUnits(l.units)})` : nameOf(l)
/** The hint of a chip: its variable, and what it is where it says. */
const hintOf = (l: LayerOption) => (l.hint ? `${optionLabel(l)}: ${l.hint}` : optionLabel(l))
const chips = computed(() =>
  selected.value.flatMap((key) => props.layers.filter((l) => l.key === key)),
)
/** What the list of a chip offers: its own variable and those not shown, in the store's order. */
const choicesOf = (key: string) =>
  props.layers.filter((l) => l.key === key || !selected.value.includes(l.key))
/** The menu's items in groups, as it shows them. */
const groups = computed(() =>
  [
    { label: 'Fields', items: fieldsOf(others.value) },
    { label: 'Cell values', items: cellsOf(others.value) },
    { label: 'Imaging', items: imagingOf(others.value) },
    { label: 'Perfusion', items: flowOf(others.value) },
    { label: 'Properties', items: propertiesOf(others.value) },
  ].filter((g) => g.items.length > 0),
)

const root = ref<HTMLElement>()

/** The list of chip `index`, once the chips are drawn again. */
async function focusChip(index: number): Promise<void> {
  await nextTick()
  const lists = root.value?.querySelectorAll<HTMLSelectElement>('.chip select') ?? []
  lists[Math.min(index, lists.length - 1)]?.focus()
}

/**
 * The panel of chip `index` shows `key` instead. The chip is made anew for its new variable:
 * its list takes the focus back, so that the next arrow key steps on.
 */
function switchTo(index: number, key: string): void {
  if (selected.value.includes(key)) return
  selected.value = selected.value.map((k, i) => (i === index ? key : k))
  void focusChip(index)
}

/** Removes the panel of chip `index`; the focus goes to the chip which takes its place. */
async function remove(index: number): Promise<void> {
  if (selected.value.length <= 1) return
  selected.value = selected.value.filter((_, i) => i !== index)
  await focusChip(index)
}

// the Add menu
const menuOpen = ref(false)
const addButton = ref<HTMLButtonElement>()
const addWrap = ref<HTMLElement>()
const menu = ref<HTMLElement>()
/** The menu opens leftwards where it would leave the toolbar on the right. */
const alignRight = ref(false)

function items(): HTMLElement[] {
  return [...(menu.value?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [])]
}

async function openMenu(at: 'first' | 'last'): Promise<void> {
  if (others.value.length === 0) return
  menuOpen.value = true
  alignRight.value = false
  document.addEventListener('pointerdown', onOutside, true)
  await nextTick()
  const box = menu.value?.getBoundingClientRect()
  const bar = root.value?.getBoundingClientRect()
  if (box && bar && box.right > bar.right) alignRight.value = true
  const list = items()
  ;(at === 'first' ? list[0] : list.at(-1))?.focus()
}

function closeMenu(refocus: boolean): void {
  if (!menuOpen.value) return
  menuOpen.value = false
  document.removeEventListener('pointerdown', onOutside, true)
  if (refocus) addButton.value?.focus()
}

function onOutside(event: PointerEvent): void {
  if (addWrap.value && !event.composedPath().includes(addWrap.value)) closeMenu(false)
}

function onAddClick(): void {
  if (menuOpen.value) closeMenu(true)
  else void openMenu('first')
}

function onAddKeydown(event: KeyboardEvent): void {
  if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
  event.preventDefault()
  void openMenu(event.key === 'ArrowDown' ? 'first' : 'last')
}

function onMenuKeydown(event: KeyboardEvent): void {
  const list = items()
  const at = list.indexOf(event.target as HTMLElement)
  const go = (k: number) => {
    event.preventDefault()
    list[(k + list.length) % list.length]?.focus()
  }
  if (event.key === 'ArrowDown') go(at + 1)
  else if (event.key === 'ArrowUp') go(at - 1)
  else if (event.key === 'Home') go(0)
  else if (event.key === 'End') go(list.length - 1)
  else if (event.key === 'Escape') {
    event.preventDefault()
    closeMenu(true)
  } else if (event.key === 'Tab') closeMenu(false)
}

/** The focus left the menu and its button (Tab, a click elsewhere): it closes. */
function onAddFocusout(event: FocusEvent): void {
  const next = event.relatedTarget as Node | null
  if (next && addWrap.value?.contains(next)) return
  if (next) closeMenu(false)
}

/**
 * An item chosen: a panel of it, the menu closed, the focus back on Add; on the new chip's list
 * when that was the last variable to add (Add is then disabled).
 */
function add(key: string): void {
  // the model's value follows the parent's prop on its next render: the new list is this one
  const next = selected.value.includes(key) ? selected.value : [...selected.value, key]
  selected.value = next
  const last = props.layers.every((l) => next.includes(l.key))
  closeMenu(!last)
  if (last) void focusChip(next.length - 1)
}

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', onOutside, true)
})

function toggleTag(name: string, on: boolean): void {
  tags.value = on ? [...tags.value, name] : tags.value.filter((n) => n !== name)
}
</script>

<template>
  <div ref="root" class="toolbar">
    <div class="control control-vars" role="group" aria-labelledby="variables-label">
      <span id="variables-label" class="label">Variables</span>
      <div class="chips">
        <span v-for="(l, index) in chips" :key="l.key" class="chip" :data-layer="l.key"
          ><select
            class="chip-select"
            :value="l.key"
            :aria-label="`Variable of panel ${String(index + 1)}`"
            :title="hintOf(l)"
            @change="switchTo(index, ($event.target as HTMLSelectElement).value)"
          >
            <optgroup v-if="fieldsOf(choicesOf(l.key)).length" label="Fields">
              <option v-for="o in fieldsOf(choicesOf(l.key))" :key="o.key" :value="o.key">
                {{ optionLabel(o) }}
              </option>
            </optgroup>
            <optgroup v-if="cellsOf(choicesOf(l.key)).length" label="Cell values">
              <option v-for="o in cellsOf(choicesOf(l.key))" :key="o.key" :value="o.key">
                {{ optionLabel(o) }}
              </option>
            </optgroup>
            <optgroup v-if="imagingOf(choicesOf(l.key)).length" label="Imaging">
              <option v-for="o in imagingOf(choicesOf(l.key))" :key="o.key" :value="o.key">
                {{ optionLabel(o) }}
              </option>
            </optgroup>
            <optgroup v-if="flowOf(choicesOf(l.key)).length" label="Perfusion">
              <option v-for="o in flowOf(choicesOf(l.key))" :key="o.key" :value="o.key">
                {{ optionLabel(o) }}
              </option>
            </optgroup>
            <optgroup v-if="propertiesOf(choicesOf(l.key)).length" label="Properties">
              <option
                v-for="o in propertiesOf(choicesOf(l.key))"
                :key="o.key"
                :value="o.key"
                :title="o.hint"
              >
                {{ optionLabel(o) }}
              </option>
            </optgroup></select
          ><button
            v-if="chips.length > 1"
            type="button"
            class="chip-remove"
            :aria-label="`Remove ${nameOf(l)}`"
            :title="`Remove ${nameOf(l)}`"
            @click="remove(index)"
          >
            <svg width="8" height="8" viewBox="0 0 8 8" aria-hidden="true">
              <path d="M1 1 L7 7 M7 1 L1 7" />
            </svg></button
        ></span>
        <span ref="addWrap" class="add-wrap" @focusout="onAddFocusout">
          <button
            ref="addButton"
            type="button"
            class="button add"
            aria-label="Add variable"
            aria-haspopup="menu"
            :aria-expanded="menuOpen"
            :disabled="others.length === 0"
            title="Show another variable in a panel of its own"
            @click="onAddClick"
            @keydown="onAddKeydown"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path d="M5 1 V9 M1 5 H9" />
            </svg>
            Add
          </button>
          <div
            v-if="menuOpen"
            ref="menu"
            class="menu"
            :class="{ right: alignRight }"
            role="menu"
            aria-label="Variables to add"
            @keydown="onMenuKeydown"
          >
            <div
              v-for="g in groups"
              :key="g.label"
              class="menu-group"
              role="group"
              :aria-label="g.label"
            >
              <div class="menu-heading" aria-hidden="true">{{ g.label }}</div>
              <button
                v-for="o in g.items"
                :key="o.key"
                type="button"
                class="menu-item"
                role="menuitem"
                tabindex="-1"
                :data-layer="o.key"
                :title="o.hint"
                @click="add(o.key)"
              >
                {{ nameOf(o)
                }}<span v-if="o.units" class="menu-units"> ({{ displayUnits(o.units) }})</span>
              </button>
            </div>
          </div>
        </span>
      </div>
    </div>
    <div v-if="hasLines" class="control control-lines">
      <span class="label">Lines</span>
      <div class="checks">
        <label v-if="!voxel" class="check">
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
        <template v-if="flow">
          <label class="check">
            <input v-model="plines" type="checkbox" />
            <span class="swatch swatch-pressure"></span>
            <span>Pressure lines</span>
          </label>
          <label class="check">
            <input v-model="arrows" type="checkbox" />
            <span>Flow arrows</span>
          </label>
        </template>
      </div>
    </div>
    <div
      v-if="trees?.length"
      class="control control-vessels"
      role="group"
      aria-labelledby="vessels-label"
    >
      <span id="vessels-label" class="label">Vessel trees</span>
      <div class="checks">
        <label v-for="tree in trees" :key="tree.name" class="check" :data-tree="tree.name">
          <input
            type="checkbox"
            :checked="treesShown.includes(tree.name)"
            @change="
              treesShown = ($event.target as HTMLInputElement).checked
                ? [...treesShown, tree.name]
                : treesShown.filter((n) => n !== tree.name)
            "
          />
          <span class="swatch" :style="{ background: tree.colour }"></span>
          <span>{{ tree.label }}</span>
        </label>
        <label class="check" title="The trees beyond the mesh's box too">
          <input v-model="wholeTrees" type="checkbox" />
          <span>Whole trees</span>
        </label>
      </div>
    </div>
    <!-- how the picture looks: wraps as one, so that no slider is left on a row alone -->
    <div class="control-look">
      <label v-if="!voxel" class="control control-opacity">
        <span class="label">Tissue</span>
        <span class="slider-body">
          <input
            v-model.number="opacity"
            type="range"
            min="0"
            max="1"
            step="0.05"
            aria-label="Tissue opacity"
          />
          <span class="slider-value">{{ percent(opacity) }}</span>
        </span>
      </label>
      <label v-if="trees?.length" class="control control-slider control-vessel-opacity">
        <span class="label">Vessels</span>
        <span class="slider-body">
          <input
            v-model.number="vesselOpacity"
            type="range"
            min="0"
            max="1"
            step="0.05"
            aria-label="Vessels opacity"
          />
          <span class="slider-value">{{ percent(vesselOpacity) }}</span>
        </span>
      </label>
      <label v-if="flow" class="control control-slider control-arrows">
        <span class="label">Arrows</span>
        <span class="slider-body">
          <input
            v-model.number="aop"
            type="range"
            min="0"
            max="1"
            step="0.05"
            aria-label="Arrows opacity"
            :disabled="!arrows"
          />
          <span class="slider-value">{{ percent(aop) }}</span>
        </span>
      </label>
      <div class="control control-fit">
        <span class="label" aria-hidden="true">&nbsp;</span>
        <button type="button" class="button" @click="emit('fit')">Fit view</button>
      </div>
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
          <span v-if="slideNote" class="slide-note" :title="slideNote.full">
            {{ slideNote.short }}
          </span>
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

.control-look {
  display: flex;
  gap: 10px 16px;
  align-items: flex-start;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  min-height: var(--_control-height);
}

/* a chip: the list of its variable and its remove button, as tall as the controls */
.chip {
  display: inline-flex;
  box-sizing: border-box;
  align-items: center;
  height: var(--_control-height);
  padding: 0 2px 0 0;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-soft);
  white-space: nowrap;
}

.chip-select {
  box-sizing: border-box;
  max-width: 22ch;
  height: 100%;
  margin: 0;
  padding: 0 2px 0 8px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--_fg);
  font-family: inherit;
  font-size: var(--_font-size);
  field-sizing: content;
  cursor: pointer;
}

.chip-select:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}

.chip-select option,
.chip-select optgroup {
  background: var(--_bg-card);
  color: var(--_fg);
}

.chip-remove {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  margin: 0 0 0 1px;
  padding: 0;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--_fg-soft);
  cursor: pointer;
}

.chip-remove svg,
.add svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.5;
  stroke-linecap: round;
}

.chip-remove:hover {
  background: var(--_line);
  color: var(--_fg);
}

.chip-remove:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 0;
}

.add-wrap {
  position: relative;
  display: inline-flex;
}

.add {
  display: inline-flex;
  gap: 6px;
  align-items: center;
  padding: 0 11px 0 9px;
}

/* the Add menu: under its button, over what is below */
.menu {
  position: absolute;
  z-index: 10;
  top: calc(100% + 4px);
  left: 0;
  box-sizing: border-box;
  min-width: 168px;
  max-width: min(320px, 90vw);
  max-height: 300px;
  padding: 4px;
  overflow-y: auto;
  border: 1px solid var(--_line);
  border-radius: 8px;
  background: var(--_bg-card);
  box-shadow: var(--_shadow);
}

.menu.right {
  right: 0;
  left: auto;
}

.menu-heading {
  padding: 6px 8px 2px;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}

.menu-item {
  display: block;
  box-sizing: border-box;
  width: 100%;
  padding: 5px 8px;
  overflow: hidden;
  border: 0;
  border-radius: 5px;
  background: none;
  color: var(--_fg);
  font-family: inherit;
  font-size: var(--_font-size);
  text-align: left;
  text-overflow: ellipsis;
  white-space: nowrap;
  cursor: pointer;
}

.menu-item:hover,
.menu-item:focus-visible {
  background: color-mix(in srgb, var(--_accent) 14%, var(--_bg-card));
  outline: none;
}

.menu-units {
  color: var(--_fg-soft);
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

/* what a resampled slide is, kept short so the row does not wrap: the whole of it is the title.
   The cap holds a three-digit median with its unit; past that the title carries the rest. */
.slide-note {
  overflow: hidden;
  max-width: 30ch;
  color: var(--_fg-soft);
  font-size: 0.9em;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* a pressure line as the canvas draws it: white on a soft dark halo */
.swatch-pressure {
  background: #fff;
  box-shadow: 0 0 0 1px rgb(0 0 0 / 45%);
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
  /* its controls in the toolbar's grid */
  .control-look {
    display: contents;
  }

  .control-vars,
  .control-lines,
  .control-vessels {
    grid-column: 1 / -1;
  }

  /* the lines and the vessels after the fit: opacity and the fit share a row; the slide's
     controls last */
  .control-lines,
  .control-vessels {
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
