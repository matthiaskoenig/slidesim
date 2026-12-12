<!--
  The legend of a panel: its variable, the colour bar of its colormap over the range drawn, the
  ends and middle as values with units, how the range is made; and the controls of both, the
  colormap and the range (auto over the time shown, auto over all written times, or two values
  entered, which fix it; for a steady variable, the same at every time, auto or fixed), and the
  switch of its scale, log or linear. In a log scale the ticks are the ends and the decades
  between them, at their places on the bar where their labels fit (each a notch on the bar; every
  second, third, ... decade where they all do not), the bar's middle where no decade fits. In the
  iso mode of the 3D view (`iso` given) the levels of the iso-surfaces too: a mark on the bar at
  each level drawn (when two would touch, each labelled by the number of its field over the bar,
  the labels spread apart: levels close together have colours alike), and a field for each of the
  three (iso.ts: by default at 25, 50 and 75 % of the colour range, following it, in the soft
  colour of the auto range; entered, a value which stays; emptied, off), in fixed point. For cell
  values drawn as iso-surfaces or as the volume (`averaged`), that they are of their average at
  the vertices. A voxel store's image (`info` given) has an `i` beside its name, which opens its
  description (ImageInfo.vue); another variable says what it is under its name (`hint`).
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { colormaps, COLORMAP_NAMES, COLORMAP_SIZE, type ColormapName } from '../gpu/colormap'
import { displayUnits, distinctDigits, formatNumber, formatQuantity } from './format'
import type { ImageInfo as ImageDescription } from '../../voxel/store/meta'
import ImageInfo from './ImageInfo.vue'
import { formatFixed, isoShown, levelText, spreadLabels, type IsoSlot } from './iso'
import {
  normaliser,
  RANGE_MODES,
  round3,
  scaleOf,
  STEADY_RANGE_MODES,
  type RangeMode,
} from './range'
import { logTicks, shownDecades } from './ticks'

const props = defineProps<{
  /** The range drawn now: what the inputs show while the range is not fixed. */
  range: [number, number]
  /** The variable's name. */
  label: string
  units: string
  /** A line under the ticks (how the range is made), or empty for none. */
  note: string
  /**
   * The iso levels of the panel, in the iso mode, the default ones at their place in the range
   * (`autoLevels`); none: not in it.
   */
  iso?: readonly IsoSlot[] | undefined
  /** Which of the iso levels are the default ones (`auto`), which follow the range. */
  isoAuto?: readonly boolean[] | undefined
  /**
   * What is drawn of cell values averaged to the vertices (`the iso-surfaces`, `the volume`);
   * none: the values as they are.
   */
  averaged?: string | undefined
  /** The variable is the same at every time (the pressure): its range is auto or fixed. */
  steady?: boolean | undefined
  /** What the variable is, in words (a property's description and id), under its name. */
  hint?: string | undefined
  /**
   * The description of a voxel store's image, which its `i` opens instead of the hint; `null`:
   * an image of a store written before the engine described them (the `i` says so); none: not an
   * image of a voxel store.
   */
  info?: ImageDescription | null | undefined
}>()

const modes = computed(() => (props.steady ? STEADY_RANGE_MODES : RANGE_MODES))

const emit = defineEmits<{
  /** The user entered or emptied iso level `k` (from 0). */
  iso: [k: number, slot: IsoSlot]
}>()

const colormap = defineModel<ColormapName>('colormap', { required: true })
const rangeMode = defineModel<RangeMode>('rangeMode', { required: true })
const fixed = defineModel<[number, number]>('fixed', { required: true })
/** The scale asked for: log (where the range drawn is above 0), else linear. */
const log = defineModel<boolean>('log', { required: true })

const bar = ref<HTMLCanvasElement>()

/** The table as a 256 x 1 image, which the browser stretches smoothly: no bands. */
function paint(): void {
  const context = bar.value?.getContext('2d')
  if (!context) return
  const image = context.createImageData(COLORMAP_SIZE, 1)
  image.data.set(colormaps[colormap.value])
  context.putImageData(image, 0, 0)
}

onMounted(paint)
watch(colormap, paint)

/** The ends and the middle, with the digits which tell them apart. */
const ticks = computed(() => {
  const [a, b] = props.range
  const values = [a, (a + b) / 2, b]
  const digits = distinctDigits(values)
  return values.map((v) => formatQuantity(v, props.units, digits))
})
const lo = computed(() => ticks.value[0])
const mid = computed(() => ticks.value[1])
const hi = computed(() => ticks.value[2])

/** The range is drawn in a log scale. */
const logShown = computed(() => scaleOf(props.range, log.value) === 'log')
/** The place of a value on the bar, 0 to 1, in the scale drawn. */
const place = computed(() => normaliser(props.range, logShown.value))

/**
 * The texts of the range inputs: the range drawn to 3 significant digits (`5.00`; below 0.001 and
 * from 10^9 on with an exponent, `3.00e-6`, which the field shows whole: a log scale's low end is
 * often that small), or the fixed values as entered. A text which already says the value stays
 * as it is (a fixed range started from `5.00` keeps showing `5.00`), as does the text of the field
 * being edited (focused) while the range moves (a live run, the time played under the range of
 * this time), until it is left. `v-model` of a number input gives a number once the text is one.
 */
const loText = ref<number | string>('')
const hiText = ref<number | string>('')
const rangeEdited = ref<'lo' | 'hi' | undefined>()
function text(v: number): string {
  if (!Number.isFinite(v)) return ''
  const size = Math.abs(Number(v.toPrecision(3)))
  return size !== 0 && (size < 1e-3 || size >= 1e9) ? v.toExponential(2) : formatFixed(v, 3)
}
watch(
  () => [
    rangeMode.value,
    fixed.value[0],
    fixed.value[1],
    props.range[0],
    props.range[1],
    rangeEdited.value,
  ],
  () => {
    const fixedMode = rangeMode.value === 'fixed'
    const [a, b] = fixedMode ? fixed.value : props.range
    const stale = (t: number | string, v: number) =>
      Number(t) !== (fixedMode ? v : round3(v)) || t === ''
    if (rangeEdited.value !== 'lo' && stale(loText.value, a)) loText.value = text(a)
    if (rangeEdited.value !== 'hi' && stale(hiText.value, b)) hiText.value = text(b)
  },
  { immediate: true },
)

/** The value of each iso level, in the iso mode (none: off, or default in a range of no width). */
const isoValues = computed(() => isoShown(props.iso ?? []))
/** The marks of the iso levels on the bar, as a share of its width: those within the range. */
const isoMarks = computed(() => {
  const [a, b] = props.range
  return isoValues.value.flatMap((v, k) => {
    if (v === undefined || b === a || v < Math.min(a, b) || v > Math.max(a, b)) return []
    return [{ k, at: place.value(v) }]
  })
})
/**
 * Marks nearer than this, px, are labelled; and labels are this far apart at least: a digit (6 px)
 * and 10 px clear of the next, so that two read as two numbers, not one.
 */
const LABEL_GAP = 16
/** The width of the bar, CSS px. */
const barWidth = ref(0)
const barBox = ref<HTMLDivElement>()
let barObserver: ResizeObserver | undefined
onMounted(() => {
  barObserver = new ResizeObserver(([entry]) => {
    if (entry) barWidth.value = entry.contentRect.width
  })
  if (barBox.value) barObserver.observe(barBox.value)
})
onBeforeUnmount(() => barObserver?.disconnect())

/** The ticks of a log scale. */
const ticksBox = ref<HTMLDivElement>()
/** Measures the width of a tick's text, CSS px, in the ticks' font. */
const measure = shallowRef<(text: string) => number>()
onMounted(() => {
  const box = ticksBox.value
  const context = document.createElement('canvas').getContext('2d')
  if (!box || !context) return
  // from its parts: the shorthand `font` of a style it cannot tell whole (`tabular-nums`) is ''
  const style = getComputedStyle(box)
  context.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`
  measure.value = (text) => context.measureText(text).width
})
/** The least gap between the labels of two ticks, CSS px. */
const TICK_GAP = 12
/**
 * The ticks of a log scale: the ends, as in a linear one (values with units), and the decades
 * between them at their places, without units, labelled where they fit between the ends' labels:
 * every decade, else every second, third, ... (those whose exponent it divides); the middle of
 * the bar (its geometric mean) where no decade fits. A tick's `at` is its place, px.
 */
const logLabels = computed(() => {
  if (!logShown.value) return []
  const width = barWidth.value
  const [a, b] = props.range
  const ends = ticks.value
  const measured = measure.value
  const textWidth = (text: string) => (measured ? measured(text) : 7 * text.length)
  const loRight = textWidth(ends[0] ?? '') + TICK_GAP
  const hiLeft = width - textWidth(ends[2] ?? '') - TICK_GAP
  const decades = logTicks(a, b).map((v) => {
    const at = place.value(v) * width
    const text = formatNumber(v, 1)
    const half = textWidth(text) / 2
    return { v, at, text, from: at - half, to: at + half }
  })
  const shown = shownDecades(decades, loRight, hiLeft, TICK_GAP)
  const middle = Math.sqrt(a * b)
  const between =
    shown.length > 0
      ? shown.map((d) => ({ value: d.v, text: d.text, at: d.at, kind: 'decade' as const }))
      : [
          {
            value: middle,
            text: formatQuantity(middle, props.units, distinctDigits([a, middle, b])),
            at: width / 2,
            kind: 'mid' as const,
          },
        ]
  return [
    { value: a, text: ends[0] ?? '', at: 0, kind: 'lo' as const },
    ...between,
    { value: b, text: ends[2] ?? '', at: width, kind: 'hi' as const },
  ]
})
/**
 * The labels of the marks when two would touch on the bar (none else): the number of each level's
 * field, its place (px) spread from the others, and its mark's (px).
 */
const isoLabels = computed(() => {
  const width = barWidth.value
  const marks = [...isoMarks.value].sort((a, b) => a.at - b.at)
  const xs = marks.map((mark) => mark.at * width)
  if (!xs.some((x, k) => k > 0 && x - (xs[k - 1] ?? 0) < LABEL_GAP)) return []
  const places = spreadLabels(xs, LABEL_GAP, LABEL_GAP / 2, width - LABEL_GAP / 2)
  return marks.map((mark, k) => {
    const level = formatQuantity(isoValues.value[mark.k] ?? NaN, props.units)
    return {
      k: mark.k,
      x: places[k] ?? 0,
      mark: xs[k] ?? 0,
      text: String(mark.k + 1),
      title: `Iso level ${String(mark.k + 1)}: ${level}`,
    }
  })
})
/** The texts of the iso fields: a level in fixed point (`levelText`); none empty. */
const isoTexts = computed(() => isoValues.value.map((v) => (v === undefined ? '' : levelText(v))))
/**
 * The texts of the iso fields being edited (focused): as the user left or typed them, not
 * rewritten while the levels move with the range (a live run, the time played under the range
 * of this time); the level shown again once entered or left.
 */
const isoHeld = ref<(string | undefined)[]>([])
function holdIso(k: number, event: Event): void {
  const held = [...isoHeld.value]
  held[k] = (event.target as HTMLInputElement).value
  isoHeld.value = held
}
function releaseIso(k: number): void {
  if (isoHeld.value[k] === undefined) return
  const held = [...isoHeld.value]
  held[k] = undefined
  isoHeld.value = held
}
/**
 * An iso field changed: a number is that level, empty is off; anything else (a number input with
 * text which is no number reads empty) is left as it was.
 */
function commitIso(k: number, event: Event): void {
  const input = event.target as HTMLInputElement
  const t = input.value.trim()
  releaseIso(k)
  if (input.validity.badInput) input.value = isoTexts.value[k] ?? ''
  else if (t === '') emit('iso', k, 'off')
  else if (Number.isFinite(Number(t))) emit('iso', k, Number(t))
  else input.value = isoTexts.value[k] ?? ''
}

/** The range mode; fixed starts from the range drawn. */
function setMode(mode: RangeMode): void {
  if (mode === 'fixed' && rangeMode.value !== 'fixed') {
    fixed.value = [round3(props.range[0]), round3(props.range[1])]
  }
  rangeMode.value = mode
}

/** An entered value fixes the range. */
function commit(): void {
  const [a, b] = [loText.value, hiText.value].map((v) =>
    String(v).trim() === '' ? NaN : Number(v),
  )
  if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) return
  fixed.value = [a, b]
  rangeMode.value = 'fixed'
}
</script>

<template>
  <section
    class="legend"
    :data-lo="String(range[0])"
    :data-hi="String(range[1])"
    :aria-label="`Legend of ${label}`"
  >
    <div class="legend-head">
      <h2 class="heading">
        {{ label }}<span v-if="units" class="units"> ({{ displayUnits(units) }})</span>
      </h2>
      <ImageInfo v-if="info !== undefined" :name="label" :info="info ?? undefined" />
      <label class="log" :title="`The colours of ${label} in the logarithm of its values`">
        <input v-model="log" type="checkbox" :aria-label="`Log scale of ${label}`" />log
      </label>
      <select
        v-model="colormap"
        class="input colormap"
        :aria-label="`Colormap of ${label}`"
        title="Colormap"
      >
        <option v-for="name in COLORMAP_NAMES" :key="name" :value="name">{{ name }}</option>
      </select>
    </div>
    <p v-if="hint && info === undefined" class="hint">{{ hint }}</p>
    <div v-if="isoLabels.length" class="iso-labels">
      <svg class="iso-leaders" aria-hidden="true">
        <polyline
          v-for="tick in isoLabels"
          :key="tick.k"
          :points="`${String(tick.x)},12 ${String(tick.x)},14 ${String(tick.mark)},21`"
        />
      </svg>
      <span
        v-for="tick in isoLabels"
        :key="tick.k"
        class="iso-label-tick"
        :style="{ left: `${String(tick.x)}px` }"
        :title="tick.title"
        >{{ tick.text }}</span
      >
    </div>
    <div ref="barBox" class="bar-box">
      <canvas ref="bar" class="bar" :width="COLORMAP_SIZE" height="1"></canvas>
      <span
        v-for="tick in logLabels.filter((t) => t.kind === 'decade')"
        :key="`decade${String(tick.value)}`"
        class="decade-mark"
        :style="{ left: `${String(tick.at)}px` }"
        aria-hidden="true"
      ></span>
      <span
        v-for="mark in isoMarks"
        :key="mark.k"
        class="iso-mark"
        :style="{ left: `${String(100 * mark.at)}%` }"
        aria-hidden="true"
      ></span>
    </div>
    <div v-if="logShown" ref="ticksBox" class="ticks log-ticks">
      <span
        v-for="tick in logLabels"
        :key="`${tick.kind}${String(tick.value)}`"
        :class="`tick-${tick.kind}`"
        :data-value="String(tick.value)"
        :style="tick.kind === 'decade' ? { left: `${String(tick.at)}px` } : {}"
        >{{ tick.text }}</span
      >
    </div>
    <div v-else ref="ticksBox" class="ticks">
      <span class="tick-lo">{{ lo }}</span>
      <span class="tick-mid">{{ mid }}</span>
      <span class="tick-hi">{{ hi }}</span>
    </div>
    <p v-if="note" class="note">{{ note }}</p>
    <p v-if="averaged" class="note">Averaged to the vertices for {{ averaged }}</p>
    <div class="range-body">
      <select
        class="input mode"
        :value="rangeMode"
        :aria-label="`Range of ${label}`"
        title="Range"
        @change="setMode(($event.target as HTMLSelectElement).value as RangeMode)"
      >
        <option v-for="m in modes" :key="m.mode" :value="m.mode">{{ m.label }}</option>
      </select>
      <input
        v-model="loText"
        class="input number"
        type="number"
        step="any"
        inputmode="decimal"
        :aria-label="`Range minimum of ${label}`"
        title="Range minimum"
        :class="{ auto: rangeMode !== 'fixed' }"
        @focus="rangeEdited = 'lo'"
        @change="commit"
        @blur="rangeEdited = undefined"
      />
      <input
        v-model="hiText"
        class="input number"
        type="number"
        step="any"
        inputmode="decimal"
        :aria-label="`Range maximum of ${label}`"
        title="Range maximum"
        :class="{ auto: rangeMode !== 'fixed' }"
        @focus="rangeEdited = 'hi'"
        @change="commit"
        @blur="rangeEdited = undefined"
      />
    </div>
    <div v-if="iso" class="iso-body">
      <span class="iso-label" :title="`The levels of the iso-surfaces of ${label}`">Iso</span>
      <input
        v-for="(t, k) in isoTexts"
        :key="k"
        class="input number"
        type="number"
        step="any"
        inputmode="decimal"
        :placeholder="iso[k] === 'off' ? 'off' : ''"
        :value="isoHeld[k] ?? t"
        :class="{ auto: isoAuto?.[k] }"
        :aria-label="`Iso level ${String(k + 1)} of ${label}`"
        :title="`Iso level ${String(k + 1)}: empty for none`"
        @focus="holdIso(k, $event)"
        @input="holdIso(k, $event)"
        @change="commitIso(k, $event)"
        @blur="releaseIso(k)"
      />
    </div>
  </section>
</template>

<style scoped>
.legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.legend-head {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  min-width: 0;
}

.legend-head .heading {
  overflow: hidden;
  min-width: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.units {
  color: var(--_fg-soft);
  font-weight: 400;
}

.colormap {
  flex: none;
  width: 96px;
}

.bar-box {
  position: relative;
}

/* a level of the iso-surfaces on the bar: a line across it, light and dark to show on any colour */
.iso-mark {
  position: absolute;
  top: -2px;
  bottom: -2px;
  width: 2px;
  margin-left: -1px;
  border-radius: 1px;
  background: var(--_fg);
  box-shadow: 0 0 0 1px var(--_bg-card);
  pointer-events: none;
}

/* the labels of marks which would touch: the number of each level's field, over the bar, a
   short line down to its mark */
.iso-labels {
  position: relative;
  height: 20px;
  margin-bottom: -3px;
}

.iso-label-tick {
  position: absolute;
  top: 0;
  color: var(--_fg-soft);
  font-size: 10px;
  font-variant-numeric: tabular-nums;
  line-height: 10px;
  transform: translateX(-50%);
}

.iso-leaders {
  position: absolute;
  inset: 0;
  overflow: visible;
  width: 100%;
  height: 100%;
  fill: none;
  stroke: var(--_fg-soft);
  stroke-width: 1;
  pointer-events: none;
}

.bar {
  display: block;
  width: 100%;
  height: 12px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px rgb(0 0 0 / 8%);
  image-rendering: auto;
}

.ticks {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 8px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.tick-mid {
  color: var(--_fg-soft);
  text-align: center;
}

.tick-hi {
  text-align: right;
}

/* the ticks of a log scale: the ends at the bar's ends, the decades (or the middle) at their
   places, one line high */
.log-ticks {
  position: relative;
  display: block;
  height: 1lh;
}

.log-ticks > span {
  position: absolute;
  top: 0;
}

.log-ticks .tick-lo {
  left: 0;
}

.log-ticks .tick-hi {
  right: 0;
}

.log-ticks .tick-mid {
  left: 50%;
  transform: translateX(-50%);
}

.log-ticks .tick-decade {
  color: var(--_fg-soft);
  transform: translateX(-50%);
}

/* a decade of a log scale on the bar: a notch up from its bottom edge, the bar's colour there
   inverted, so that it shows on any colour */
.decade-mark {
  position: absolute;
  bottom: 0;
  width: 1px;
  height: 4px;
  margin-left: -0.5px;
  background: #fff;
  mix-blend-mode: difference;
  pointer-events: none;
}

/* the scale's switch, beside the colormap: the head's name gives way to it */
.log {
  margin-left: auto;
  display: flex;
  flex: none;
  gap: 3px;
  align-items: center;
  color: var(--_fg-soft);
  cursor: pointer;
  user-select: none;
}

.log input {
  margin: 0;
  cursor: pointer;
}

.hint {
  margin: -4px 0 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.3;
}

.note {
  /* close under the ticks it qualifies */
  margin: -2px 0 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.3;
}

.range-body {
  display: flex;
  gap: 6px;
  align-items: center;
  margin-top: 2px;
}

/* the mode's name whole; the numbers give way where the side panel is narrower (its scrollbar) */
.mode {
  flex: 1 0 auto;
  min-width: 0;
}

.number {
  box-sizing: border-box;
  flex: 0 1 68px;
  min-width: 0;
  font-variant-numeric: tabular-nums;
  /* no spin buttons: their room is the value's (`0.00100`, a log scale's low end, whole) */
  appearance: textfield;
}

.number::-webkit-inner-spin-button,
.number::-webkit-outer-spin-button {
  margin: 0;
  appearance: none;
}

.number.auto {
  color: var(--_fg-soft);
}

.iso-body {
  display: flex;
  gap: 6px;
  align-items: center;
}

.iso-label {
  flex: none;
  color: var(--_fg-soft);
}

/* the levels share the row: a value of small units (0.00313) needs more room than the range's */
.iso-body .number {
  flex: 1 1 0;
}
</style>
