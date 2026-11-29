<!--
  The legend: the colour bar of the colormap over the range drawn, its ends and middle as values
  with units, and the outline colours of the tags drawn.
-->
<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { colormaps, COLORMAP_SIZE, type ColormapName } from '../gpu/colormap'
import { tagColour } from '../gpu/style'
import { displayUnits, distinctDigits, formatQuantity, readable } from './format'

const props = defineProps<{
  colormap: ColormapName
  range: [number, number]
  /** The layer's name. */
  label: string
  units: string
  tags: string[]
  /** A line under the ticks (how the range is made), or empty for none. */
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
    <p v-if="note" class="note">{{ note }}</p>
    <ul v-if="tags.length" class="tags">
      <li v-for="name in tags" :key="name">
        <span class="swatch" :style="{ background: swatch(name) }"></span>{{ readable(name) }}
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
  /* close under the ticks it qualifies */
  margin: -2px 0 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.3;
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
</style>
