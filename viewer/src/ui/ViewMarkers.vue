<!--
  The markers over a panel's canvas: the numbered badge of each pinned point, in its colour,
  ringed light on dark so that it reads on any colour of a map (highlighted larger; on a slice
  `off` its plane, faded; in 3D `behind` the surface, not shown), and the cross of the probe of
  another panel. Places are CSS px of the canvas; the canvas's own pointer handling hits them.
-->
<script setup lang="ts">
import { pinStyle } from './pins'
import type { Marker } from './types'

defineProps<{
  markers: Marker[]
  /** The number of the point highlighted. */
  highlight?: number | undefined
  /** The probe's point in another panel. */
  cursor?: [number, number] | undefined
}>()
</script>

<template>
  <svg
    v-for="m in markers"
    :key="m.n"
    class="pin-marker"
    :class="{ highlighted: m.n === highlight, off: m.off, behind: m.behind }"
    :data-pin="String(m.n)"
    width="22"
    height="22"
    viewBox="0 0 22 22"
    :style="{
      ...pinStyle(m.n),
      left: `${String(m.at[0] - 11)}px`,
      top: `${String(m.at[1] - 11)}px`,
    }"
    aria-hidden="true"
  >
    <circle cx="11" cy="11" r="8" class="halo" />
    <circle cx="11" cy="11" r="8" class="ring" />
    <text x="11" y="11" text-anchor="middle" dominant-baseline="central">{{ m.n }}</text>
  </svg>
  <svg
    v-if="cursor"
    class="cursor-marker"
    width="15"
    height="15"
    viewBox="0 0 15 15"
    :style="{
      left: `${String(cursor[0] - 7.5)}px`,
      top: `${String(cursor[1] - 7.5)}px`,
    }"
    aria-hidden="true"
  >
    <path class="halo" d="M7.5 1 V14 M1 7.5 H14" />
    <path class="ring" d="M7.5 1 V14 M1 7.5 H14" />
  </svg>
</template>

<style scoped>
.pin-marker,
.cursor-marker {
  position: absolute;
  pointer-events: none;
}

.cursor-marker .halo {
  fill: none;
  stroke: rgb(15 15 15);
  stroke-width: 3.5;
  stroke-linecap: round;
}

.cursor-marker .ring {
  fill: none;
  stroke: rgb(255 255 255);
  stroke-width: 1.5;
  stroke-linecap: round;
}

/* a badge of the point's colour with its number, ringed light on dark: on any colour of a map */
.pin-marker {
  overflow: visible;
  transition: transform 0.12s;
}

.pin-marker.highlighted {
  z-index: 1;
  transform: scale(1.3);
}

/* a 3D point off the plane of the slice: where it lies along the slice's axis, faded */
.pin-marker.off {
  opacity: 0.45;
}

.pin-marker.off.highlighted {
  opacity: 1;
}

/* a 3D point behind the surface of the 3D view */
.pin-marker.behind {
  visibility: hidden;
}

.pin-marker .halo {
  fill: none;
  stroke: rgb(15 15 15 / 85%);
  stroke-width: 4;
}

.pin-marker .ring {
  fill: var(--pin);
  stroke: rgb(255 255 255);
  stroke-width: 1.5;
}

.pin-marker text {
  fill: var(--pin-ink);
  font-size: 11px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
</style>
