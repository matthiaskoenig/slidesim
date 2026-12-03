<!--
  The legend of the pressure lines of the 3D view: their look (a white line in a dark casing,
  gpu3d/contours.ts `PRESSURE_LINE_STYLES`) and the spacing of their levels in Pa.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { formatQuantity } from './format'

const props = defineProps<{
  /** The spacing of the levels, Pa: a round step (1, 2, 2.5 or 5 times a power of ten). */
  step: number
}>()

/** The step as written: its own digits (one, two for 2.5). */
const spacing = computed(() => {
  const leading = props.step / 10 ** Math.floor(Math.log10(props.step))
  const digits = Math.abs(leading - Math.round(leading)) > 1e-9 ? 2 : 1
  return formatQuantity(props.step, 'Pa', digits)
})
</script>

<template>
  <p class="pressure-lines" :data-step="String(step)">
    <span class="line" aria-hidden="true"></span>
    <span>Pressure lines every {{ spacing }}</span>
  </p>
</template>

<style scoped>
.pressure-lines {
  display: flex;
  gap: 6px;
  align-items: center;
  margin: -6px 0 0;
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
</style>
