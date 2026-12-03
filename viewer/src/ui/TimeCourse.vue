<!--
  The time courses of the pinned points: each panel's variable at every written time, in a lane of
  its own (its own values and units) over the one time axis, a line per point in the point's
  colour, as an SVG plot drawn at the size it is shown (no scaled text), with the time shown marked
  across the lanes. Below it the legend of the points: each with its number, where it is and a
  button which removes it. A line or an entry hovered (an entry's button focused) highlights its
  point everywhere.
-->
<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import type { PlotLane } from './course-plot'
import CoursePlot from './CoursePlot.vue'
import { displayUnits, formatWhere, type TimeUnit } from './format'
import { pinStyle, type Pin } from './pins'
import type { CourseSeries } from './types'

const props = defineProps<{
  /** A lane per panel, in their order, each with a line per pinned point. */
  series: CourseSeries[]
  unit: TimeUnit
  /** The pinned points, by number. */
  pins: Pin[]
  /** The number of the point highlighted. */
  highlight: number | undefined
  /** The time index shown. */
  t: number
  /** The time shown, s. */
  time: number
  /** The written times' first and last, s: the time axis. */
  span: [number, number]
  /** The loading of the time courses, or empty. */
  note: string
  /** Why a point was not pinned, or empty. */
  status: string
}>()

const emit = defineEmits<{
  /** Remove point `n`. */
  unpin: [n: number]
  /** Remove all points. */
  clear: []
  /** Highlight point `n`; undefined: none. */
  highlight: [n: number | undefined]
}>()
const pinned = computed(() => props.pins.length > 0)

/** The lanes of the plot: a line per point, once one is pinned. */
const lanes = computed<PlotLane[]>(() =>
  pinned.value
    ? props.series.map((s) => ({
        key: s.key,
        label: s.label,
        units: s.units,
        lines: s.lines.map((line) => ({
          n: line.n,
          mark: String(line.n),
          style: pinStyle(line.n),
          name: `Point ${String(line.n)}`,
          data: { 'data-pin': String(line.n) },
          points: line.points,
        })),
      }))
    : [],
)
/** The plot is drawn (else its note). */
const drawn = ref(false)

/** Where point `pin` is, in words. */
const where = (pin: Pin) => formatWhere(pin.um)
/** The variable in the heading, when there is one lane. */
const alone = computed(() => (props.series.length > 1 ? undefined : props.series[0]))
/** The plot in words. */
const description = computed(() => {
  const n = props.pins.length
  const points = n === 1 ? 'the pinned point' : `${String(n)} pinned points`
  return `${props.series.map((s) => s.label).join(', ')} at ${points} over time`
})

const section = ref<HTMLElement>()
const legend = ref<HTMLUListElement>()
/** `element` has the focus (in the shadow root it lives in). */
function focused(element: EventTarget | null): boolean {
  if (!(element instanceof HTMLElement)) return false
  const root = element.getRootNode() as Document | ShadowRoot
  return root.activeElement === element
}

/** A remove button got the focus: by the keyboard, its point is highlighted. */
function onFocus(n: number, event: FocusEvent): void {
  const button = event.currentTarget
  if (button instanceof HTMLElement && button.matches(':focus-visible')) emit('highlight', n)
}

/** Clear: the focus, if it was on the button, goes to the time course. */
function clear(event: Event): void {
  const had = focused(event.currentTarget)
  emit('clear')
  if (had) void nextTick(() => section.value?.focus())
}

/**
 * Removes point `n` by the button of its entry; the focus, if it was there, goes to the button of
 * the next point, else of the one before, else to the time course.
 */
function remove(n: number, event: Event): void {
  const had = focused(event.currentTarget)
  const k = props.pins.findIndex((p) => p.n === n)
  const to = (props.pins[k + 1] ?? props.pins[k - 1])?.n
  emit('unpin', n)
  if (!had) return
  void nextTick(() => {
    const next =
      to === undefined
        ? undefined
        : legend.value?.querySelector<HTMLElement>(`[data-pin="${String(to)}"] .pin-remove`)
    ;(next ?? section.value)?.focus()
  })
}
</script>

<template>
  <section ref="section" class="course" aria-label="Time course" tabindex="-1">
    <div class="course-head">
      <h2 class="heading">
        Time course<span v-if="pinned && alone" class="course-of">
          {{ alone.label
          }}<template v-if="alone.units"> ({{ displayUnits(alone.units) }})</template></span
        >
      </h2>
      <button
        v-if="pinned"
        type="button"
        class="button small"
        title="Remove all pinned points"
        @click="clear"
      >
        Clear
      </button>
    </div>
    <CoursePlot
      v-model:drawn="drawn"
      :lanes="lanes"
      :unit="unit"
      :highlight="highlight"
      :t="t"
      :time="time"
      :span="span"
      :description="description"
      :note="pinned ? note : 'Click the mesh to pin points and plot their values over time.'"
      @highlight="(n) => emit('highlight', n)"
    />
    <div class="course-foot">
      <span class="course-status" role="status">{{ status }}</span>
      <span v-if="!status && drawn && note" class="course-loading">{{ note }}</span>
      <span v-if="drawn" class="axis-unit">time ({{ unit.name }})</span>
    </div>
    <ul v-if="pinned" ref="legend" class="pins" aria-label="Pinned points">
      <li
        v-for="p in pins"
        :key="p.n"
        class="pin-entry"
        :class="{ highlighted: p.n === highlight }"
        :data-pin="String(p.n)"
        :style="pinStyle(p.n)"
        @mouseenter="emit('highlight', p.n)"
        @mouseleave="emit('highlight', undefined)"
      >
        <span class="pin-badge" aria-hidden="true">{{ p.n }}</span>
        <span class="pin-where"
          ><span class="visually-hidden">Point {{ p.n }}: </span>{{ where(p) }}</span
        >
        <button
          type="button"
          class="pin-remove"
          :aria-label="`Remove point ${String(p.n)}`"
          :title="`Remove point ${String(p.n)}`"
          @click="(event) => remove(p.n, event)"
          @focus="(event) => onFocus(p.n, event)"
          @blur="emit('highlight', undefined)"
        >
          <svg width="8" height="8" viewBox="0 0 8 8" aria-hidden="true">
            <path d="M1 1 L7 7 M7 1 L1 7" />
          </svg>
        </button>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.course {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.course:focus {
  outline: none;
}

.course-head {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  min-height: 22px;
}

.course-of {
  margin-left: 6px;
  color: var(--_fg-soft);
  font-weight: 400;
}

.visually-hidden {
  position: absolute;
  overflow: hidden;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  border: 0;
  clip-path: inset(50%);
  white-space: nowrap;
}

.course-foot {
  display: flex;
  gap: 8px;
  justify-content: space-between;
  min-height: calc(var(--_font-size-small) * 1.45);
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  font-variant-numeric: tabular-nums;
}

.course-status,
.course-loading {
  overflow: hidden;
  min-width: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.axis-unit {
  flex: none;
  margin-left: auto;
}

/* the legend of the points: a row each, its number in its colour, where it is, its remove */
.pins {
  display: flex;
  flex-direction: column;
  gap: 1px;
  margin: 2px 0 0;
  padding: 0;
  list-style: none;
}

.pin-entry {
  /* the containing block of its hidden text: inside the side column, which scrolls */
  position: relative;
  display: flex;
  gap: 8px;
  align-items: center;
  height: 24px;
  padding: 0 1px 0 3px;
  border-radius: 5px;
}

.pin-entry.highlighted {
  background: var(--_bg-soft);
}

.pin-badge {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: var(--pin);
  color: var(--pin-ink);
  font-size: var(--_font-size-small);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1;
}

.pin-where {
  overflow: hidden;
  flex: 1 1 auto;
  min-width: 0;
  font-variant-numeric: tabular-nums;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pin-remove {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--_fg-soft);
  cursor: pointer;
}

.pin-remove svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.5;
  stroke-linecap: round;
}

.pin-remove:hover {
  background: var(--_line);
  color: var(--_fg);
}

.pin-remove:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 0;
}
</style>
