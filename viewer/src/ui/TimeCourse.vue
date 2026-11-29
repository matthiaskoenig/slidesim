<!--
  The time course of the pinned point: the layer's value there at every written time, one point
  per time, as an SVG plot drawn at the size it is shown (no scaled text), with the time shown
  marked.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  displayUnits,
  formatNumber,
  formatPosition,
  formatTicks,
  formatTime,
  type TimeUnit,
} from './format'
import { domainOf, niceTicks, tickStep } from './ticks'
import type { CoursePoint } from './types'

const props = defineProps<{
  label: string
  units: string
  unit: TimeUnit
  /** The pinned point, um; undefined: nothing pinned. */
  pin: [number, number] | undefined
  /** The points, by time; empty while they load or off the mesh. */
  points: CoursePoint[]
  /** The time index shown. */
  t: number
  /** The time shown, s. */
  time: number
  /** A line in place of the plot (loading, off the mesh), or empty. */
  note: string
}>()

const emit = defineEmits<{ unpin: [] }>()

const HEIGHT = 156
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

/** The font size of the tick labels, px, and the width of a digit in it (tabular figures). */
const TICK_FONT = 11
const DIGIT = 0.6 * TICK_FONT

const plot = computed(() => {
  const points = props.points
  if (points.length === 0 || width.value <= 0) return undefined
  const [y0, y1] = domainOf(points.map((p) => p.value))
  const yTicks = niceTicks(y0, y1, 4)
  const labels = formatTicks(yTicks, tickStep(y0, y1, 4))
  const left = Math.ceil(Math.max(...labels.map((l) => l.length)) * DIGIT) + 10
  const top = 8
  const bottom = 22
  const innerH = HEIGHT - top - bottom
  const seconds = props.unit.seconds
  const tFirst = points[0]?.time ?? 0
  const tLast = points.at(-1)?.time ?? 0
  const [x0, x1] = tLast > tFirst ? [tFirst, tLast] : [tFirst - 1, tFirst + 1]
  // about one time tick per 70 px
  const count = Math.max(2, Math.floor((width.value - left - 12) / 70))
  const xValues = niceTicks(x0 / seconds, x1 / seconds, count)
  const xLabels = formatTicks(xValues, tickStep(x0 / seconds, x1 / seconds, count))
  // room for half the label of a tick at the axis's end
  const right = Math.max(12, Math.ceil(((xLabels.at(-1)?.length ?? 0) * DIGIT) / 2) + 2)
  const innerW = Math.max(width.value - left - right, 10)
  const sx = (time: number) => left + ((time - x0) / (x1 - x0)) * innerW
  const sy = (v: number) => top + (1 - (v - y0) / (y1 - y0)) * innerH
  // 1 px lines on the pixel grid
  const crisp = (n: number) => Math.round(n) + 0.5
  const xTicks = xValues.map((v, i) => ({ x: crisp(sx(v * seconds)), label: xLabels[i] ?? '' }))
  const finite = points.filter((p) => Number.isFinite(p.value))
  return {
    left,
    top,
    bottom: top + innerH,
    right: left + innerW,
    crispLeft: crisp(left),
    crispBottom: crisp(top + innerH),
    yTicks: yTicks.map((v, i) => ({ y: crisp(sy(v)), label: labels[i] ?? '' })),
    xTicks,
    path: finite
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.time).toFixed(2)} ${sy(p.value).toFixed(2)}`)
      .join(' '),
    circles: finite.map((p) => ({ ...p, cx: sx(p.time), cy: sy(p.value) })),
    now: crisp(sx(props.time)),
  }
})

const where = computed(() =>
  props.pin ? `x ${formatPosition(props.pin[0])}, y ${formatPosition(props.pin[1])} µm` : '',
)
</script>

<template>
  <section class="course" aria-label="Time course">
    <div class="course-head">
      <h2 class="heading">
        Time course<span v-if="pin" class="course-of">
          {{ label }}<template v-if="units"> ({{ displayUnits(units) }})</template></span
        >
      </h2>
      <button
        v-if="pin"
        type="button"
        class="button small"
        aria-label="Unpin"
        title="Unpin the point"
        @click="emit('unpin')"
      >
        Unpin
      </button>
    </div>
    <div ref="box" class="plot-box" :style="{ height: `${String(HEIGHT)}px` }">
      <svg
        v-if="plot && pin"
        :width="width"
        :height="HEIGHT"
        :viewBox="`0 0 ${String(width)} ${String(HEIGHT)}`"
        role="img"
        :aria-label="`${label} at the pinned point over time`"
      >
        <g class="grid">
          <line
            v-for="(tick, i) in plot.yTicks"
            :key="`y${String(i)}`"
            :x1="plot.left"
            :x2="plot.right"
            :y1="tick.y"
            :y2="tick.y"
          />
        </g>
        <g class="axis">
          <line :x1="plot.crispLeft" :x2="plot.crispLeft" :y1="plot.top" :y2="plot.bottom" />
          <line :x1="plot.left" :x2="plot.right" :y1="plot.crispBottom" :y2="plot.crispBottom" />
          <text
            v-for="(tick, i) in plot.yTicks"
            :key="`yl${String(i)}`"
            :x="plot.left - 6"
            :y="tick.y"
            text-anchor="end"
            dominant-baseline="middle"
          >
            {{ tick.label }}
          </text>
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
        <line
          class="now"
          :data-t="String(t)"
          :x1="plot.now"
          :x2="plot.now"
          :y1="plot.top"
          :y2="plot.bottom"
        />
        <path class="curve" :d="plot.path" />
        <circle
          v-for="p in plot.circles"
          :key="p.t"
          class="point"
          :class="{ current: p.t === t }"
          :cx="p.cx"
          :cy="p.cy"
          :r="p.t === t ? 3.5 : 2.5"
          :data-t="String(p.t)"
          :data-value="String(p.value)"
        >
          <title>{{ formatTime(p.time, unit) }}: {{ formatNumber(p.value) }} {{ units }}</title>
        </circle>
      </svg>
      <p v-else class="plot-note">
        {{ pin ? note : 'Click the mesh to pin a point and plot its values over time.' }}
      </p>
    </div>
    <div class="course-foot">
      <span>{{ where }}&#8203;</span>
      <span v-if="plot && pin" class="axis-unit">time ({{ unit.name }})</span>
    </div>
  </section>
</template>

<style scoped>
.course {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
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

.now {
  stroke: var(--_fg-soft);
  stroke-width: 1;
  stroke-dasharray: 3 3;
  shape-rendering: crispEdges;
}

.curve {
  fill: none;
  stroke: var(--_accent);
  stroke-width: var(--_curve-width);
  stroke-linejoin: round;
}

.point {
  fill: var(--_accent);
  stroke: var(--_bg);
  stroke-width: 1;
}

.point.current {
  fill: var(--_bg);
  stroke: var(--_accent);
  stroke-width: 2;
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
  justify-content: space-between;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  font-variant-numeric: tabular-nums;
}
</style>
