<!--
  The probe: the value of each panel's variable under the pointer, in whichever panel it is, read
  from the store's values of the time shown (P1 within a triangle for a field, the cell's value
  for a cell value), and where it is. A row per variable, there also while the pointer is away,
  so that nothing below moves.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { formatPosition, formatQuantity } from './format'
import type { ProbeRow } from './types'

const props = defineProps<{
  rows: ProbeRow[]
  /** Where the pointer is, um. */
  um: [number, number] | undefined
  /** The time of the values. */
  time: string
}>()

const shown = computed(() => props.rows.some((row) => row.value !== undefined))
const where = computed(() => {
  if (!props.um) return 'Point at the mesh'
  if (!shown.value) return 'Off the mesh'
  return `x ${formatPosition(props.um[0])}, y ${formatPosition(props.um[1])} µm`
})
</script>

<template>
  <section class="probe" aria-label="Probe">
    <div class="probe-head">
      <h2 class="heading">Probe</h2>
      <span v-if="shown" class="probe-time">at {{ time }}</span>
    </div>
    <div
      v-for="row in rows"
      :key="row.key"
      class="probe-cursor"
      :data-layer="row.key"
      :data-value="row.value === undefined ? undefined : String(row.value)"
      :title="row.value === undefined ? undefined : String(row.value)"
    >
      <span class="probe-name">{{ row.label }}</span>
      <span class="probe-value">{{
        row.value === undefined ? '' : formatQuantity(row.value, row.units)
      }}</span>
    </div>
    <div class="probe-where">{{ where }}</div>
  </section>
</template>

<style scoped>
.probe {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.probe-head {
  display: flex;
  gap: 8px;
  align-items: baseline;
  justify-content: space-between;
}

.probe-cursor {
  display: flex;
  gap: 8px;
  align-items: baseline;
  justify-content: space-between;
  min-height: 1.45em;
  white-space: nowrap;
}

.probe-name {
  overflow: hidden;
  min-width: 0;
  color: var(--_fg-soft);
  text-overflow: ellipsis;
}

.probe-value {
  flex: none;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.probe-time,
.probe-where {
  color: var(--_fg-soft);
}

.probe-time {
  font-variant-numeric: tabular-nums;
}

.probe-where {
  font-size: var(--_font-size-small);
  font-variant-numeric: tabular-nums;
}
</style>
