<!--
  The legend: the colour bar of the colormap over the range drawn, its ends and middle as values
  with units, and the outline colours of the tags drawn.
-->
<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../gpu/colormap'
import { tagColour } from '../gpu/style'
import { displayUnits, formatQuantity } from './format'

const props = defineProps<{
  colormap: ColormapName
  range: [number, number]
  /** The layer's name. */
  label: string
  units: string
  tags: string[]
  /** A line under the bar (how the range is made), or empty. */
  note: string
}>()

const bar = ref<HTMLCanvasElement>()

/** The table as a 256 x 1 image, which the browser stretches smoothly: no bands. */
function paint(): void {
  const context = bar.value?.getContext('2d')
  if (!context) return
  const image = context.createImageData(COLORMAP_SIZE, 1)
  image.data.set(colormaps[props.colormap])
  context.putImageData(image, 0, 0)
}

onMounted(paint)
watch(() => props.colormap, paint)

const lo = computed(() => formatQuantity(props.range[0], props.units))
const mid = computed(() => formatQuantity((props.range[0] + props.range[1]) / 2, props.units))
const hi = computed(() => formatQuantity(props.range[1], props.units))
const swatch = (name: string) => `rgb(${tagColour(name).join(' ')})`
</script>

<template>
  <section
    class="legend"
    :data-lo="String(range[0])"
    :data-hi="String(range[1])"
    aria-label="Legend"
  >
    <h2 class="heading">
      {{ label }}<span v-if="units" class="units"> ({{ displayUnits(units) }})</span>
    </h2>
    <canvas ref="bar" class="bar" :width="COLORMAP_SIZE" height="1"></canvas>
    <div class="ticks">
      <span class="tick-lo">{{ lo }}</span>
      <span class="tick-mid">{{ mid }}</span>
      <span class="tick-hi">{{ hi }}</span>
    </div>
    <p class="note">{{ note }}&#8203;</p>
    <ul v-if="tags.length" class="tags">
      <li v-for="name in tags" :key="name">
        <span class="swatch" :style="{ background: swatch(name) }"></span>{{ name }}
      </li>
    </ul>
  </section>
</template>

<style scoped>
.legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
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

.note {
  margin: 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}

.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  margin: 2px 0 0;
  padding: 0;
  list-style: none;
}

.tags li {
  display: inline-flex;
  gap: 6px;
  align-items: center;
}

.swatch {
  display: inline-block;
  width: 14px;
  height: 3px;
  border-radius: 1px;
  box-shadow: 0 0 0 1px rgb(15 15 15);
}
</style>
