<!--
  The time courses of the pinned points: each panel's variable at every written time, in a lane of
  its own (its own values and units) over the one time axis, a line per point in the point's
  colour, as an SVG plot drawn at the size it is shown (no scaled text), with the time shown marked
  across the lanes. Below it the legend of the points: each with its number, where it is and a
  button which removes it. A line or an entry hovered (an entry's button focused) highlights its
  point everywhere.
-->
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  displayUnits,
  formatNumber,
  formatPosition,
  formatTicks,
  formatTime,
  type TimeUnit,
} from './format'
import { pinStyle, type Pin } from './pins'
import { domainOf, niceTicks, spreadLabels, tickStep } from './ticks'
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

/** The plot of one lane, px: 126 alone, less beside others, each under its name. */
const ALONE = 126
const LANE = 72
const NAME = 16
const GAP = 10
const TOP = 8
const BOTTOM = 22
/** One lane, or several, each with its name above it. */
const several = computed(() => props.series.length > 1)
const laneHeight = computed(() => (several.value ? LANE : ALONE))
/** The plot's height: its lanes once a point is pinned, else that of one lane for the hint. */
const height = computed(() => {
  const n = pinned.value ? Math.max(props.series.length, 1) : 1
  const lane = n > 1 ? NAME + LANE : ALONE
  return TOP + n * lane + (n - 1) * GAP + BOTTOM
})

const box = ref<HTMLDivElement>()
const width = ref(0)
let observer: ResizeObserver | undefined
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    if (entry) width.value = Math.floor(entry.contentRect.width)
  })
  if (box.value) observer.observe(box.value)
})
onBeforeUnmount(() => observer?.disconnect())

/** The room right of the plot for the numbers of the lines, px, and their least distance. */
const LABEL_ROOM = 16
const END_GAP = 10
/** The font size of the tick labels, px, and the width of a digit in it (tabular figures). */
const TICK_FONT = 11
const DIGIT = 0.6 * TICK_FONT

const plot = computed(() => {
  const all = props.series
  // the lines whose points are there are drawn; a lane without any says that it loads
  const known = all.flatMap((s) => s.lines.flatMap((l) => l.points))
  if (known.length === 0 || width.value <= 0) return undefined
  const innerH = laneHeight.value
  const count = 4
  const lanes = all.map((s, k) => {
    const points = s.lines.flatMap((l) => l.points)
    const [y0, y1] = points.length > 0 ? domainOf(points.map((p) => p.value)) : [0, 1]
    const values = points.length > 0 ? niceTicks(y0, y1, count) : []
    const labels = formatTicks(values, tickStep(y0, y1, count))
    const top =
      TOP + k * ((several.value ? NAME + innerH : innerH) + GAP) + (several.value ? NAME : 0)
    return { s, y0, y1, values, labels, top, loading: points.length === 0 }
  })
  const left =
    Math.ceil(Math.max(...lanes.flatMap((l) => l.labels.map((label) => label.length))) * DIGIT) + 10
  const seconds = props.unit.seconds
  // the axis of all written times, the lines along it as far as they are loaded
  const [tFirst, tLast] = props.span
  const [x0, x1] = tLast > tFirst ? [tFirst, tLast] : [tFirst - 1, tFirst + 1]
  // about one time tick per 70 px
  const xCount = Math.max(2, Math.floor((width.value - left - 12) / 70))
  const xValues = niceTicks(x0 / seconds, x1 / seconds, xCount)
  const xLabels = formatTicks(xValues, tickStep(x0 / seconds, x1 / seconds, xCount))
  // room for half the label of a tick at the axis's end, and for the numbers of the lines
  const right = Math.max(LABEL_ROOM, Math.ceil(((xLabels.at(-1)?.length ?? 0) * DIGIT) / 2) + 2)
  const innerW = Math.max(width.value - left - right, 10)
  const sx = (time: number) => left + ((time - x0) / (x1 - x0)) * innerW
  // 1 px lines on the pixel grid
  const crisp = (n: number) => Math.round(n) + 0.5
  const last = lanes.at(-1)
  const bottom = (last?.top ?? TOP) + innerH
  return {
    left,
    right: left + innerW,
    crispLeft: crisp(left),
    firstTop: lanes[0]?.top ?? TOP,
    bottom,
    xTicks: xValues.map((v, i) => ({ x: crisp(sx(v * seconds)), label: xLabels[i] ?? '' })),
    now: crisp(sx(props.time)),
    lanes: lanes.map(({ s, y0, y1, values, labels, top, loading }) => {
      const sy = (v: number) => top + (1 - (v - y0) / (y1 - y0)) * innerH
      // each line's number at its end, where the numbers fit apart
      const ends = s.lines.flatMap((line) => {
        const end = line.points.filter((p) => Number.isFinite(p.value)).at(-1)
        return end ? [{ n: line.n, y: sy(end.value) }] : []
      })
      const placed = spreadLabels(
        ends.map((e) => e.y),
        END_GAP,
        top,
        top + innerH,
      )
      const endOf = new Map(ends.map((e, i) => [e.n, placed?.[i]]))
      return {
        key: s.key,
        label: s.label,
        units: s.units,
        top,
        bottom: top + innerH,
        crispBottom: crisp(top + innerH),
        nameY: top - 5,
        loading,
        middle: top + innerH / 2,
        yTicks: values.map((v, i) => ({ y: crisp(sy(v)), label: labels[i] ?? '' })),
        lines: s.lines.map((line) => {
          const finite = line.points.filter((p) => Number.isFinite(p.value))
          const endY = endOf.get(line.n)
          return {
            n: line.n,
            end: endY === undefined ? undefined : { x: left + innerW + 5, y: endY },
            path: finite
              .map(
                (p, i) =>
                  `${i === 0 ? 'M' : 'L'}${sx(p.time).toFixed(2)} ${sy(p.value).toFixed(2)}`,
              )
              .join(' '),
            circles: finite.map((p) => ({ ...p, cx: sx(p.time), cy: sy(p.value) })),
          }
        }),
      }
    }),
  }
})

/** Where point `pin` is, in words. */
const where = (pin: Pin) => `x ${formatPosition(pin.um[0])}, y ${formatPosition(pin.um[1])} µm`
/** The variable in the heading, when there is one lane. */
const alone = computed(() => (several.value ? undefined : props.series[0]))
/** The plot in words. */
const description = computed(() => {
  const n = props.pins.length
  const points = n === 1 ? 'the pinned point' : `${String(n)} pinned points`
  return `${props.series.map((s) => s.label).join(', ')} at ${points} over time`
})
/** A line of point `n`, while another one is highlighted. */
const dimmed = (n: number) => props.highlight !== undefined && props.highlight !== n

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
    <div ref="box" class="plot-box" :style="{ height: `${String(height)}px` }">
      <svg
        v-if="plot && pinned"
        :width="width"
        :height="height"
        :viewBox="`0 0 ${String(width)} ${String(height)}`"
        role="img"
        :aria-label="description"
      >
        <line
          class="now"
          :data-t="String(t)"
          :x1="plot.now"
          :x2="plot.now"
          :y1="plot.firstTop"
          :y2="plot.bottom"
        />
        <g v-for="lane in plot.lanes" :key="lane.key" class="lane" :data-layer="lane.key">
          <text v-if="several" class="lane-name" :x="plot.left" :y="lane.nameY">
            {{ lane.label }}
            <tspan v-if="lane.units" class="lane-units">({{ displayUnits(lane.units) }})</tspan>
          </text>
          <g class="grid">
            <line
              v-for="(tick, i) in lane.yTicks"
              :key="`y${String(i)}`"
              :x1="plot.left"
              :x2="plot.right"
              :y1="tick.y"
              :y2="tick.y"
            />
          </g>
          <g class="axis">
            <line :x1="plot.crispLeft" :x2="plot.crispLeft" :y1="lane.top" :y2="lane.bottom" />
            <line :x1="plot.left" :x2="plot.right" :y1="lane.crispBottom" :y2="lane.crispBottom" />
            <text
              v-for="(tick, i) in lane.yTicks"
              :key="`yl${String(i)}`"
              :x="plot.left - 6"
              :y="tick.y"
              text-anchor="end"
              dominant-baseline="middle"
            >
              {{ tick.label }}
            </text>
          </g>
          <text
            v-if="lane.loading"
            class="lane-loading"
            :x="(plot.left + plot.right) / 2"
            :y="lane.middle"
            text-anchor="middle"
            dominant-baseline="middle"
          >
            Loading…
          </text>
          <g
            v-for="line in lane.lines"
            :key="line.n"
            class="line"
            :class="{ highlighted: line.n === highlight, dimmed: dimmed(line.n) }"
            :data-pin="String(line.n)"
            :style="pinStyle(line.n)"
            @mouseenter="emit('highlight', line.n)"
            @mouseleave="emit('highlight', undefined)"
          >
            <path class="curve-hit" :d="line.path" />
            <path class="curve" :d="line.path" />
            <text
              v-if="line.end"
              class="end-label"
              :x="line.end.x"
              :y="line.end.y"
              dominant-baseline="central"
              aria-hidden="true"
            >
              {{ line.n }}
            </text>
            <circle
              v-for="p in line.circles"
              :key="p.t"
              class="point"
              :class="{ current: p.t === t }"
              :cx="p.cx"
              :cy="p.cy"
              :r="p.t === t ? 3.5 : 2.5"
              :data-t="String(p.t)"
              :data-value="String(p.value)"
            >
              <title>
                Point {{ line.n }}, {{ lane.label }} at {{ formatTime(p.time, unit) }}:
                {{ formatNumber(p.value) }} {{ lane.units }}
              </title>
            </circle>
          </g>
        </g>
        <g class="axis">
          <text
            v-for="(tick, i) in plot.xTicks"
            :key="`xl${String(i)}`"
            :x="tick.x"
            :y="plot.bottom + 15"
            text-anchor="middle"
          >
            {{ tick.label }}
          </text>
        </g>
      </svg>
      <p v-else class="plot-note">
        {{ pinned ? note : 'Click the mesh to pin points and plot their values over time.' }}
      </p>
    </div>
    <div class="course-foot">
      <span class="course-status" role="status">{{ status }}</span>
      <span v-if="!status && plot && pinned && note" class="course-loading">{{ note }}</span>
      <span v-if="plot && pinned" class="axis-unit">time ({{ unit.name }})</span>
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

.plot-box {
  position: relative;
  overflow: hidden;
  min-width: 0;
}

svg {
  display: block;
  overflow: visible;
}

.grid line {
  stroke: var(--_line);
  stroke-width: var(--_axis-width);
  shape-rendering: crispEdges;
}

.axis line {
  stroke: var(--_fg-soft);
  stroke-width: var(--_axis-width);
  shape-rendering: crispEdges;
}

.axis text {
  fill: var(--_fg-soft);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}

.lane-name {
  fill: var(--_fg);
  font-size: 11px;
  font-weight: 600;
}

.lane-loading {
  fill: var(--_fg-soft);
  font-size: 11px;
}

.lane-units {
  fill: var(--_fg-soft);
  font-weight: 400;
}

.now {
  stroke: var(--_fg-soft);
  stroke-width: 1;
  stroke-dasharray: 3 3;
  shape-rendering: crispEdges;
}

.curve {
  fill: none;
  stroke: var(--pin);
  stroke-width: var(--_curve-width);
  stroke-linejoin: round;
}

/* the line's target for the pointer: wider than the line */
.curve-hit {
  fill: none;
  stroke: transparent;
  stroke-width: 10;
  pointer-events: stroke;
}

.point {
  fill: var(--pin);
  stroke: var(--_bg);
  stroke-width: 1;
}

.point.current {
  fill: var(--_bg);
  stroke: var(--pin);
  stroke-width: 2;
}

.line {
  transition: opacity 0.12s;
}

.line.highlighted .curve {
  stroke-width: calc(var(--_curve-width) + 1px);
}

.line.dimmed {
  opacity: 0.25;
}

/* the number of a line at its end: in the ink of the text, beside the line's colour */
.end-label {
  fill: var(--_fg-soft);
  font-size: 10px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.line.highlighted .end-label {
  fill: var(--_fg);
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

.plot-note {
  display: flex;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  height: 100%;
  margin: 0;
  padding: 0 16px;
  border: 1px dashed var(--_line);
  border-radius: 6px;
  color: var(--_fg-soft);
  text-align: center;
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
