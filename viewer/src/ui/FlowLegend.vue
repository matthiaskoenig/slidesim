<!--
  The legend of the perfusion drawn, the same in the 2D and the 3D view: the pressure lines (their
  look and the step of their round levels, flow/pressure-levels.ts), and the flow arrows: the
  colour bar of their speed (magma from 0.4 to 1, from 0 to the reference speed vmax, the 99th
  percentile of the cells' speeds, on the length's log scale) with its ticks at 0, a tenth of vmax
  and "≥ vmax", the length's formula a·ln(1 + |v|/v₀) with its constants at the view's zoom, and
  where they stand (flow-arrows.ts `arrowLegend`: on the cut or the slice the projection of the
  velocity, their length of the speed in the plane, their colour of the whole speed). Without a
  scale (the speed 0 everywhere) it says there are none. `panel` names the panel it is of where
  the panels' arrows differ. A voxel panel's flow lines and arrows (`voxel`): the colour bar of
  the speed (magma, on the log scale of its range), its ends and its middle, and the arrows' grid
  and length (flow-arrows.ts `voxelFlowLegend`).
-->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { ArrowScale } from '../flow/reference-speed'
import { colormaps, COLORMAP_SIZE } from '../gpu/colormap'
import { SPEED_COLORMAP } from '../gpu3d/arrows'
import { arrowLegend, voxelFlowLegend, type ArrowsWhere, type VoxelFlowDrawn } from './flow-arrows'
import { formatQuantity } from './format'

const props = defineProps<{
  /** The step of the pressure lines drawn, Pa; none: none drawn. */
  lines?: number | undefined
  /** The arrows drawn: their scale (none: no flow, the speed 0 everywhere) and where. */
  arrows?: { scale: ArrowScale | undefined; where: ArrowsWhere } | undefined
  /** The panel's name, where the panels' arrows differ. */
  panel?: string | undefined
  /** The flow lines and arrows of a voxel panel: what is drawn, the speed's range. */
  voxel?: VoxelFlowDrawn | undefined
}>()

/** The step as written: its own digits (one, two for 2.5). */
const spacing = computed(() => {
  const step = props.lines
  if (step === undefined) return ''
  const leading = step / 10 ** Math.floor(Math.log10(step))
  const digits = Math.abs(leading - Math.round(leading)) > 1e-9 ? 2 : 1
  return formatQuantity(step, 'Pa', digits)
})

const legend = computed(() => {
  const arrows = props.arrows
  return arrows?.scale ? arrowLegend(arrows.scale, arrows.where) : undefined
})

const voxelLegend = computed(() => (props.voxel ? voxelFlowLegend(props.voxel) : undefined))

const bar = ref<HTMLCanvasElement>()
const voxelBar = ref<HTMLCanvasElement>()

/** A colormap into a bar, once it is there. */
function paint(canvas: HTMLCanvasElement | undefined, table: Uint8Array): void {
  const context = canvas?.getContext('2d')
  if (!context) return
  const image = context.createImageData(COLORMAP_SIZE, 1)
  image.data.set(table)
  context.putImageData(image, 0, 0)
}
watch(
  bar,
  (canvas) => {
    paint(canvas, SPEED_COLORMAP)
  },
  { flush: 'post' },
)
// the voxel engine colours its flow by the whole of magma
watch(
  voxelBar,
  (canvas) => {
    paint(canvas, colormaps.magma)
  },
  { flush: 'post' },
)

/** A tick's label: the first and last at the bar's ends, the others centred on their speed. */
const place = (k: number, at: number, ticks = legend.value?.ticks) => {
  const last = (ticks?.length ?? 0) - 1
  if (k === 0) return { left: '0' }
  if (k === last) return { right: '0' }
  return { left: `${String(100 * at)}%`, transform: 'translateX(-50%)' }
}
</script>

<template>
  <section class="flow-legend" :aria-label="panel ? `Perfusion of ${panel}` : 'Perfusion'">
    <p v-if="lines !== undefined" class="pressure-lines" :data-step="String(lines)">
      <span class="line" aria-hidden="true"></span>
      <span>Pressure lines every {{ spacing }}</span>
    </p>
    <section
      v-if="arrows && !legend"
      class="arrow-legend"
      :data-layout="arrows.where"
      aria-label="Legend of the flow arrows"
    >
      <h2 class="heading">
        Flow arrows<span v-if="panel" class="units">, {{ panel }}</span>
      </h2>
      <p class="note">The speed is 0 everywhere: no arrows.</p>
    </section>
    <section
      v-else-if="arrows?.scale && legend"
      class="arrow-legend"
      :data-a="String(arrows.scale.a)"
      :data-v0="String(arrows.scale.v0)"
      :data-vmax="String(arrows.scale.vmax)"
      :data-spacing="String(arrows.scale.spacing)"
      :data-layout="arrows.where"
      aria-label="Legend of the flow arrows"
    >
      <h2 class="heading">
        Flow speed<span class="units">
          (µm/s)<template v-if="panel">, {{ panel }}</template></span
        >
      </h2>
      <div class="bar-box">
        <canvas ref="bar" class="bar" :width="COLORMAP_SIZE" height="1"></canvas>
        <span
          v-for="(tick, k) in legend.ticks"
          :key="k"
          class="mark"
          :style="{ left: `${String(100 * tick.at)}%` }"
          aria-hidden="true"
        ></span>
      </div>
      <div class="ticks">
        <span v-for="(tick, k) in legend.ticks" :key="k" class="tick" :style="place(k, tick.at)">{{
          tick.text
        }}</span>
      </div>
      <p class="note">
        Arrow length and colour log, <span class="nowrap">a·ln(1 + |v|/v₀)</span>,
        <span class="nowrap">{{ legend.scale }}</span>
      </p>
      <p class="note">{{ legend.grid }}</p>
    </section>
    <section
      v-if="voxel && voxelLegend"
      class="arrow-legend"
      :data-lo="String(voxel.range[0])"
      :data-hi="String(voxel.range[1])"
      aria-label="Legend of the flow speed"
    >
      <h2 class="heading">
        {{ voxelLegend.title
        }}<span class="units">
          (µm/s)<template v-if="panel">, {{ panel }}</template></span
        >
      </h2>
      <div class="bar-box">
        <canvas ref="voxelBar" class="bar edged" :width="COLORMAP_SIZE" height="1"></canvas>
        <span
          v-for="(tick, k) in voxelLegend.ticks"
          :key="k"
          class="mark"
          :style="{ left: `${String(100 * tick.at)}%` }"
          aria-hidden="true"
        ></span>
      </div>
      <div class="ticks">
        <span
          v-for="(tick, k) in voxelLegend.ticks"
          :key="k"
          class="tick"
          :style="place(k, tick.at, voxelLegend.ticks)"
          >{{ tick.text }}</span
        >
      </div>
      <p v-for="(note, k) in voxelLegend.notes" :key="k" class="note">{{ note }}</p>
    </section>
  </section>
</template>

<style scoped>
.flow-legend,
.arrow-legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.flow-legend {
  gap: 8px;
}

.pressure-lines {
  display: flex;
  gap: 6px;
  align-items: center;
  margin: 0;
}

/* the line's look: a white core in a dark casing, as drawn */
.line {
  flex: none;
  width: 14px;
  height: 1.5px;
  border-radius: 1px;
  background: #fff;
  box-shadow: 0 0 0 1px #0f0f0f;
}

.heading {
  overflow: hidden;
  min-width: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.units {
  color: var(--_fg-soft);
  font-weight: 400;
}

.bar-box {
  position: relative;
}

.bar {
  display: block;
  width: 100%;
  height: 12px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px rgb(0 0 0 / 8%);
  image-rendering: auto;
}

/* the whole of magma starts black: its end outlined, so that it shows on a dark page too */
.bar.edged {
  outline: 1px solid color-mix(in srgb, var(--_fg) 18%, transparent);
  outline-offset: -1px;
}

/* a tick on the bar: a short line under it */
.mark {
  position: absolute;
  bottom: -4px;
  width: 1px;
  height: 4px;
  margin-left: -0.5px;
  background: var(--_fg-soft);
  pointer-events: none;
}

.mark:first-of-type {
  margin-left: 0;
}

.mark:last-of-type {
  margin-left: -1px;
}

.ticks {
  position: relative;
  height: 1.3em;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.tick {
  position: absolute;
  top: 0;
}

.note {
  margin: 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.3;
}

.nowrap {
  white-space: nowrap;
}
</style>
