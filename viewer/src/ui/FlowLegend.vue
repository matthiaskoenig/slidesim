<!--
  The legend of the perfusion drawn over the 2D view: the pressure lines (their swatch and the step
  of their round levels, flow/pressure-levels.ts), and the flow arrows: the colours of their speeds
  from 0 to the fastest of the mesh (the colormap's share of `ARROW_STYLE`), and their length
  a·ln(1 + |v|/v0) (on a slice of the speed in the plane, the colour of the whole speed) with its
  constants at the view's zoom (flow2d.ts), v₀ written as v0 in the code.
-->
<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { colormaps, COLORMAP_SIZE, sampleColormap } from '../gpu/colormap'
import { ARROW_STYLE } from '../gpu/flow2d-style'
import type { FlowKey } from '../gpu/renderer'
import { formatNumber, formatQuantity } from './format'

const props = defineProps<{
  flowKey: FlowKey
  /** What is drawn: the pressure lines, the flow arrows. */
  lines: boolean
  arrows: boolean
}>()

const step = computed(() =>
  props.flowKey.levels.length > 0 && Number.isFinite(props.flowKey.step)
    ? props.flowKey.step
    : undefined,
)
/** The step as round as it is (`50 Pa`, `2.5 Pa`): its trailing zeros left out. */
const stepText = computed(() =>
  step.value === undefined
    ? ''
    : formatQuantity(step.value, 'Pa')
        .replace(/(\.\d*?)0+(?=\u00a0)/, '$1')
        .replace(/\.(?=\u00a0)/, ''),
)
const scale = computed(() => (props.arrows ? props.flowKey.scale : undefined))
const vmax = computed(() => props.flowKey.vmax)

const bar = ref<HTMLCanvasElement>()
/** The bar: the colours of the speeds 0 to the fastest, as the arrows take them. */
function paint(): void {
  const context = bar.value?.getContext('2d')
  if (!context) return
  const image = context.createImageData(COLORMAP_SIZE, 1)
  const table = colormaps[ARROW_STYLE.colormap]
  const [lo, hi] = ARROW_STYLE.span
  for (let k = 0; k < COLORMAP_SIZE; k++) {
    const [r, g, b] = sampleColormap(table, lo + ((hi - lo) * k) / (COLORMAP_SIZE - 1))
    image.data.set([r, g, b, 255], 4 * k)
  }
  context.putImageData(image, 0, 0)
}
onMounted(paint)
watch(bar, paint)
</script>

<template>
  <section class="flow-legend" aria-label="Perfusion">
    <p v-if="lines && step !== undefined" class="flow-lines">
      <span class="swatch swatch-pressure" aria-hidden="true"></span>Pressure lines every
      {{ stepText }}
    </p>
    <template v-if="scale">
      <h2 class="heading">Flow speed <span class="units">(µm/s)</span></h2>
      <canvas ref="bar" class="bar" :width="COLORMAP_SIZE" height="1"></canvas>
      <div class="ticks">
        <span>0</span>
        <span class="tick-mid">{{ formatNumber(vmax / 2) }}</span>
        <span class="tick-hi">{{ formatNumber(vmax) }}</span>
      </div>
      <p class="note">
        Arrow length <span class="nowrap">a·ln(1 + |v|/v₀)</span
        ><template v-if="flowKey.slice"> of the speed in the plane, colour of the speed</template>,
        <span class="nowrap">a = {{ formatQuantity(scale.a, 'um') }}</span
        >,
        <span class="nowrap">v₀ = {{ formatQuantity(scale.v0, 'um/s') }}</span>
      </p>
    </template>
  </section>
</template>

<style scoped>
.flow-legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.flow-lines {
  display: flex;
  gap: 6px;
  align-items: center;
  margin: 0;
}

/* a pressure line as the canvas draws it: white on a soft dark halo */
.swatch-pressure {
  background: #fff;
  box-shadow: 0 0 0 1px rgb(0 0 0 / 45%);
}

.flow-lines + .heading {
  margin-top: 8px;
}

.units {
  color: var(--_fg-soft);
  font-weight: 400;
}

.bar {
  display: block;
  width: 100%;
  height: 12px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px rgb(0 0 0 / 8%);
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

.nowrap {
  white-space: nowrap;
}

.note {
  margin: -2px 0 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.3;
}
</style>
