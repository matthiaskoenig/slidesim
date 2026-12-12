<!--
  The points of a line of CoursePlot.vue, each with its words for the pointer: a component of its
  own, so that a new time shown (playback steps it at up to 10 a second) leaves them as they are;
  the plot marks the point of the time shown over them.
-->
<script setup lang="ts">
defineProps<{
  /** The points: their time index, value, place (px) and words. */
  points: { t: number; value: number; cx: number; cy: number; title: string }[]
  /** Closer than their size: not drawn, the pointer's targets only. */
  dense: boolean
}>()
</script>

<template>
  <circle
    v-for="p in points"
    :key="p.t"
    class="point"
    :class="{ dense }"
    :cx="p.cx"
    :cy="p.cy"
    r="2.5"
    :data-t="String(p.t)"
    :data-value="String(p.value)"
  >
    <title>{{ p.title }}</title>
  </circle>
</template>

<style scoped>
.point {
  fill: var(--pin);
  stroke: var(--_bg);
  stroke-width: 1;
}

.point.dense {
  fill: transparent;
  stroke: none;
}
</style>
