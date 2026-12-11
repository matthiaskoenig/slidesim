<!--
  The slice bar of a 3D result: the view (the 2D slice or the 3D view), the axis of the slice (x, y
  or z) and its position along it, by a slider over the mesh's extent on that axis and a field for
  the exact value, um to 0.1 um. Each axis keeps the position it was left at while the bar lives;
  an axis not chosen yet opens at its middle. In the 3D view the slice is the plane of the clip:
  the bar adds the mode of the view among those the result has (`modes`; its menu once there are
  two), the clip on or off, and the side of the plane it keeps (the flip); with the clip off the
  plane's controls rest.
-->
<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Mode3d } from '../gpu3d/renderer3d'
import { formatPosition } from './format'
import { MODES_3D, type Side, type View } from './view3d'
import {
  AXIS_NAMES,
  clampSlice,
  tenth,
  type Axis,
  type Box3,
  type SlicePlane,
} from '../slice/plane'

const props = withDefaults(
  defineProps<{
    /** The result's box, um. */
    box: Box3
    /** The modes of the 3D view the result has: a voxel store has no cutaway yet. */
    modes?: readonly Mode3d[]
  }>(),
  { modes: () => MODES_3D },
)

const plane = defineModel<SlicePlane>('plane', { required: true })
/** The 2D slice or the 3D view. */
const view = defineModel<View>('view', { default: '2d' })
/** The mode of the 3D view. */
const mode = defineModel<Mode3d>('mode', { default: 'cutaway' })
/** The 3D view clips by the plane. */
const clip = defineModel<boolean>('clip', { default: true })
/** The side of the plane the clip keeps. */
const side = defineModel<Side>('side', { default: 'below' })

/**
 * The modes of the 3D view, by name. Their menu shows once there is a choice: a menu of one
 * option offers nothing.
 */
const MODES = computed(() =>
  [
    { value: 'cutaway' as const, label: 'Cutaway' },
    { value: 'iso' as const, label: 'Iso-surfaces' },
    { value: 'volume' as const, label: 'Volume' },
  ].filter((m) => props.modes.includes(m.value)),
)
/** The plane's controls rest: the 3D view without its clip. */
const resting = computed(() => view.value === '3d' && !clip.value)
const keeps = computed(
  () =>
    `Keeps the side ${side.value} ${name.value} = ${shown.value} µm; ` +
    `flips to the side ${side.value === 'below' ? 'above' : 'below'}`,
)

/**
 * The flip's icon: a cube in an oblique view (x to the right, y into it, z up), the part the clip
 * keeps filled and the plane of the slice's axis drawn across it, as SVG points.
 */
const icon = computed(() => {
  const at = (x: number, y: number, z: number) =>
    `${String(2 + 9 * x + 4 * y)},${String(14.5 - 9 * z - 4 * y)}`
  /** The outline of the box `lo`..`hi` (unit cube coordinates) in this view. */
  const hull = (lo: number[], hi: number[]) => {
    const [x0 = 0, y0 = 0, z0 = 0] = lo
    const [x1 = 1, y1 = 1, z1 = 1] = hi
    return [
      at(x0, y0, z0),
      at(x1, y0, z0),
      at(x1, y1, z0),
      at(x1, y1, z1),
      at(x0, y1, z1),
      at(x0, y0, z1),
    ].join(' ')
  }
  const a = plane.value.axis
  const lo = [0, 0, 0]
  const hi = [1, 1, 1]
  if (side.value === 'below') hi[a] = 0.5
  else lo[a] = 0.5
  // the plane: the other two axes over the cube, this one at its middle
  const [u = 0, w = 1] = ([0, 1, 2] as const).filter((k) => k !== a)
  const corner = (cu: number, cw: number) => {
    const p = [0.5, 0.5, 0.5]
    p[u] = cu
    p[w] = cw
    return at(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0)
  }
  return {
    cube: hull([0, 0, 0], [1, 1, 1]),
    edges: `M${at(1, 0, 1)} L${at(0, 0, 1)} M${at(1, 0, 1)} L${at(1, 0, 0)} M${at(1, 0, 1)} L${at(1, 1, 1)}`,
    kept: hull(lo, hi),
    plane: [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)].join(' '),
  }
})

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
            v-if="MODES.length > 1"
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
            <polygon :points="icon.kept" class="kept" />
            <polygon :points="icon.cube" class="outline" />
            <path :d="icon.edges" class="outline" />
            <polygon :points="icon.plane" class="plane" />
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
/* the bar lays itself out by its own width: one row where it fits; else in the 3D view the view's
   controls, the plane's and the slider each a row, in the 2D view the views, the axes and the
   field a row over the slider (as the bar of the slice was before the views) */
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

.flip .kept {
  opacity: 0.45;
}

.flip .outline {
  fill: none;
  stroke: currentColor;
  stroke-width: 0.8;
  stroke-linejoin: round;
}

.flip .plane {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.3;
  stroke-linejoin: round;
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
    display: grid;
    grid-template-areas:
      'views axes where'
      'slider slider slider';
    grid-template-columns: auto auto minmax(0, 1fr);
    gap: 8px 12px;
  }

  .view-2d .view-controls,
  .view-2d .plane-controls {
    display: contents;
  }

  /* the views name the bar's row: no room for the label beside them */
  .view-2d .slice-label {
    display: none;
  }

  .views {
    grid-area: views;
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
  .view-3d .plane-controls {
    display: grid;
    grid-template-areas:
      'axes flip where'
      'slider slider slider';
    grid-template-columns: auto auto minmax(0, 1fr);
    gap: 8px 12px;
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
