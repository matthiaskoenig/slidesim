<!--
  The probe: the value of the layer under the pointer, read from the store's values of the time
  shown (P1 within a triangle for a field, the cell's value for a cell value), and where it is.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { formatPosition, formatQuantity } from './format'

const props = defineProps<{
  label: string
  units: string
  /** The value under the pointer; undefined off the mesh or without a pointer. */
  value: number | undefined
  /** Where the pointer is, um. */
  um: [number, number] | undefined
  /** The time of the value. */
  time: string
}>()

const shown = computed(() =>
  props.value === undefined ? undefined : formatQuantity(props.value, props.units),
)
const where = computed(() =>
  props.um ? `x ${formatPosition(props.um[0])}, y ${formatPosition(props.um[1])} µm` : '',
)
</script>

<template>
  <section class="probe" aria-label="Probe">
    <h2 class="heading">Probe</h2>
    <div
      class="probe-cursor"
      :data-value="value === undefined ? undefined : String(value)"
      :title="value === undefined ? undefined : String(value)"
    >
      <template v-if="shown !== undefined">
        <span class="probe-name">{{ label }}</span>
        <span class="probe-value">{{ shown }}</span>
        <span class="probe-time">at {{ time }}</span>
      </template>
      <span v-else class="probe-hint">{{ um ? 'Off the mesh' : 'Point at the mesh' }}</span>
    </div>
    <div class="probe-where">{{ where }}&#8203;</div>
  </section>
</template>

<style scoped>
.probe {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.probe-cursor {
  display: flex;
  gap: 6px;
  align-items: baseline;
  min-height: 1.45em;
  white-space: nowrap;
}

.probe-name {
  color: var(--_fg-soft);
}

.probe-value {
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.probe-time,
.probe-hint,
.probe-where {
  color: var(--_fg-soft);
}

.probe-where {
  font-size: var(--_font-size-small);
  font-variant-numeric: tabular-nums;
}
</style>
