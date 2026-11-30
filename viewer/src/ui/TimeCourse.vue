<!--
  The time course of the pinned point: each panel's variable there at every written time, one
  point per time, in a lane of its own (its own values and units) over the one time axis, as an
  SVG plot drawn at the size it is shown (no scaled text), with the time shown marked across the
  lanes.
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
import type { CourseSeries } from './types'

const props = defineProps<{
  /** A lane per panel, in their order. */
  series: CourseSeries[]
  unit: TimeUnit
  /** The pinned point, um; undefined: nothing pinned. */
  pin: [number, number] | undefined
  /** The time index shown. */
  t: number
  /** The time shown, s. */
  time: number
  /** A line in place of the plot (loading, off the mesh), or empty. */
  note: string
}>()

const emit = defineEmits<{ unpin: [] }>()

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
  const n = props.pin ? Math.max(props.series.length, 1) : 1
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

/** The font size of the tick labels, px, and the width of a digit in it (tabular figures). */
const TICK_FONT = 11
const DIGIT = 0.6 * TICK_FONT

const plot = computed(() => {
  const all = props.series
  // the lanes whose points are there are drawn; the others say that they load
  const ready = all.find((s) => s.points.length > 0)
  if (!ready || width.value <= 0) return undefined
  const innerH = laneHeight.value
  const count = 4
  const lanes = all.map((s, k) => {
    const [y0, y1] = s.points.length > 0 ? domainOf(s.points.map((p) => p.value)) : [0, 1]
    const values = s.points.length > 0 ? niceTicks(y0, y1, count) : []
    const labels = formatTicks(values, tickStep(y0, y1, count))
    const top =
      TOP + k * ((several.value ? NAME + innerH : innerH) + GAP) + (several.value ? NAME : 0)
    return { s, y0, y1, values, labels, top }
  })
  const left =
    Math.ceil(Math.max(...lanes.flatMap((l) => l.labels.map((label) => label.length))) * DIGIT) + 10
  const seconds = props.unit.seconds
  const first = ready.points
  const tFirst = first[0]?.time ?? 0
  const tLast = first.at(-1)?.time ?? 0
  const [x0, x1] = tLast > tFirst ? [tFirst, tLast] : [tFirst - 1, tFirst + 1]
  // about one time tick per 70 px
  const xCount = Math.max(2, Math.floor((width.value - left - 12) / 70))
  const xValues = niceTicks(x0 / seconds, x1 / seconds, xCount)
  const xLabels = formatTicks(xValues, tickStep(x0 / seconds, x1 / seconds, xCount))
  // room for half the label of a tick at the axis's end
  const right = Math.max(12, Math.ceil(((xLabels.at(-1)?.length ?? 0) * DIGIT) / 2) + 2)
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
    lanes: lanes.map(({ s, y0, y1, values, labels, top }) => {
      const sy = (v: number) => top + (1 - (v - y0) / (y1 - y0)) * innerH
      const finite = s.points.filter((p) => Number.isFinite(p.value))
      return {
        key: s.key,
        label: s.label,
        units: s.units,
        top,
        bottom: top + innerH,
        crispBottom: crisp(top + innerH),
        nameY: top - 5,
        loading: s.points.length === 0,
        middle: top + innerH / 2,
        yTicks: values.map((v, i) => ({ y: crisp(sy(v)), label: labels[i] ?? '' })),
        path: finite
          .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.time).toFixed(2)} ${sy(p.value).toFixed(2)}`)
          .join(' '),
        circles: finite.map((p) => ({ ...p, cx: sx(p.time), cy: sy(p.value) })),
      }
    }),
  }
})

const where = computed(() =>
  props.pin ? `x ${formatPosition(props.pin[0])}, y ${formatPosition(props.pin[1])} µm` : '',
)
/** The variable in the heading, when there is one lane. */
const alone = computed(() => (several.value ? undefined : props.series[0]))
/** The plot in words. */
const description = computed(
  () => `${props.series.map((s) => s.label).join(', ')} at the pinned point over time`,
)
</script>

<template>
  <section class="course" aria-label="Time course">
    <div class="course-head">
      <h2 class="heading">
        Time course<span v-if="pin && alone" class="course-of">
          {{ alone.label
          }}<template v-if="alone.units"> ({{ displayUnits(alone.units) }})</template></span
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
    <div ref="box" class="plot-box" :style="{ height: `${String(height)}px` }">
      <svg
        v-if="plot && pin"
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
          <path class="curve" :d="lane.path" />
          <circle
            v-for="p in lane.circles"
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
              {{ lane.label }} at {{ formatTime(p.time, unit) }}: {{ formatNumber(p.value) }}
              {{ lane.units }}
            </title>
          </circle>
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
