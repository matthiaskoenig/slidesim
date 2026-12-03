<!--
  The legend of the flow arrows of the 3D view, as the 2D view's states its own: the colour bar of
  their speed (magma from 0.4 to 1, linear from 0 to the fastest speed of the mesh) with its ticks
  at 0, half the fastest and the fastest, the length's formula a·ln(1 + |v|/v₀) with its
  constants, and the grid of the arrows shown (on the cut: their length of the speed in the plane,
  their colour of the whole speed; or in the volume). Without a scale (the speed 0 everywhere) it
  says there are none.
-->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { COLORMAP_SIZE } from '../gpu/colormap'
import { SPEED_COLORMAP, type ArrowLayout, type ArrowScale } from '../gpu3d/arrows'
import { arrowLegend } from './flow-arrows'

const props = defineProps<{
  /** None: no flow (the speed 0 everywhere). */
  scale: ArrowScale | undefined
  layout: ArrowLayout
}>()

const legend = computed(() =>
  props.scale ? arrowLegend(props.scale, props.layout) : { ticks: [], scale: '', grid: '' },
)

const bar = ref<HTMLCanvasElement>()

/** The colormap into the bar, once it is there. */
watch(
  bar,
  (canvas) => {
    const context = canvas?.getContext('2d')
    if (!context) return
    const image = context.createImageData(COLORMAP_SIZE, 1)
    image.data.set(SPEED_COLORMAP)
    context.putImageData(image, 0, 0)
  },
  { flush: 'post' },
)

/** A tick's label: the first and last at the bar's ends, the others centred on their speed. */
const place = (k: number, at: number) => {
  const last = legend.value.ticks.length - 1
  if (k === 0) return { left: '0' }
  if (k === last) return { right: '0' }
  return { left: `${String(100 * at)}%`, transform: 'translateX(-50%)' }
}
</script>

<template>
  <section
    v-if="!scale"
    class="legend arrow-legend"
    :data-layout="layout"
    aria-label="Legend of the flow arrows"
  >
    <h2 class="heading">Flow arrows</h2>
    <p class="note">The speed is 0 everywhere: no arrows.</p>
  </section>
  <section
    v-else
    class="legend arrow-legend"
    :data-a="String(scale.a)"
    :data-v0="String(scale.v0)"
    :data-vmax="String(scale.vmax)"
    :data-spacing="String(scale.spacing)"
    :data-layout="layout"
    aria-label="Legend of the flow arrows"
  >
    <h2 class="heading">Flow speed<span class="units"> (µm/s)</span></h2>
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
      Arrow length <span class="nowrap">a·ln(1 + |v|/v₀)</span>,
      <span class="nowrap">{{ legend.scale }}</span>
    </p>
    <p class="note">{{ legend.grid }}</p>
  </section>
</template>

<style scoped>
.legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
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
