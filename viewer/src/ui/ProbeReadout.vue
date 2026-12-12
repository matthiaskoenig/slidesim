<!--
  The probe: the value of each panel's variable under the pointer, in whichever panel it is, read
  from the store's values of the time shown (P1 within a triangle for a field, the cell's value
  for a cell value; of a voxel store the voxel's at the finest level written then, the row naming
  that level, "no value" where the store holds none, empty while it is read), and where it is: on
  the mesh, or within the box of a voxel store's grid. A row per variable (the pressure of a
  perfusion is in the perfusion's rows), there also while the pointer is away, so that nothing
  below moves. Where the
  result has a perfusion, below them the steady perfusion there (the same at every time): the
  pressure, the speed and the velocity's components; with the pointer away, at the pinned point
  highlighted. In the 3D view of a result with vessel trees, the vessel under the pointer: its tree
  and its radius (empty where there is none).
-->
<script setup lang="ts">
import { computed } from 'vue'
import type { FlowAt } from './flow'
import { formatQuantity, formatWhere } from './format'
import type { ProbeRow } from './types'
import { PRESSURE_UNITS, VELOCITY_UNITS } from '../source/types'
import type { VesselHit } from '../gpu3d/tubes'

const props = defineProps<{
  rows: ProbeRow[]
  /** Where the pointer is, um (x, y, and z on a 3D result's slice). */
  um: readonly number[] | undefined
  /** The time of the values. */
  time: string
  /**
   * The perfusion, where the result has one: its dimension, its values at the probe (none off
   * the mesh) and the pinned point they are of (none: under the pointer).
   */
  flow?: { dimension: 2 | 3; at: FlowAt | undefined; pin: number | undefined } | undefined
  /** The vessel under the pointer (none: none there), and the name of a tree by its letter. */
  vessel?: { at: VesselHit | undefined; label: (tree: string) => string } | undefined
  /**
   * The result is a voxel store's grid, not a mesh, and whether the probe's point lies within its
   * box: there the point is said, whatever the rows read. In the volume of the 3D view (`entry`
   * given) a line below the point says that it is where the ray enters the grid (no
   * surface under the pointer); the line is there also without it, so that nothing below moves.
   * In the iso mode of the 3D view (`iso`) only a surface (an iso-surface, a tube) gives a point.
   */
  grid?: { inside: boolean; entry?: boolean; iso?: boolean } | undefined
}>()

/**
 * A row's value, where it has one to show: none beside a voxel grid (a value held from the last
 * point read until the next arrives is not of a point beside it), none while it is read.
 */
const valueOf = (row: ProbeRow): number | undefined =>
  props.grid && !props.grid.inside ? undefined : row.value

/** A row's value as a number: NaN (no value there) is none. */
function numeric(row: ProbeRow): number | undefined {
  const value = valueOf(row)
  return value === undefined || Number.isNaN(value) ? undefined : value
}

/** A row's value in words. */
function valueText(row: ProbeRow): string {
  const value = valueOf(row)
  if (value === undefined) return ''
  return Number.isNaN(value) ? 'no value' : formatQuantity(value, row.units)
}

/** The rows of the vessel, there also without one. */
const vesselRows = computed(() => {
  const vessel = props.vessel
  if (!vessel) return []
  const { at, label } = vessel
  return [
    {
      key: 'tree',
      label: 'tree',
      value: at?.tree,
      text: at ? `${label(at.tree)} (${at.tree})` : '',
    },
    {
      key: 'radius',
      label: 'radius',
      value: at?.radius,
      text: at ? formatQuantity(at.radius, 'um') : '',
    },
  ]
})

/** The rows of the perfusion, there also without values. */
const flowRows = computed(() => {
  const flow = props.flow
  if (!flow) return []
  const { at } = flow
  const axes = ['x', 'y', 'z'].slice(0, flow.dimension)
  return [
    { key: 'pressure', label: 'pressure', units: PRESSURE_UNITS, value: at?.pressure },
    { key: 'speed', label: 'speed', units: VELOCITY_UNITS, value: at?.speed },
    ...axes.map((axis, k) => ({
      key: `velocity-${axis}`,
      label: `velocity ${axis}`,
      units: VELOCITY_UNITS,
      value: at?.velocity[k],
    })),
  ]
})

/**
 * The probe reads the mesh under the pointer: a variable's value, or the perfusion there; or a
 * vessel (in the lumen the mesh leaves out of the tissue). A voxel store's: a point within its
 * grid's box, whatever its rows read.
 */
const shown = computed(() =>
  props.grid
    ? props.grid.inside && props.um !== undefined
    : props.rows.some((row) => row.value !== undefined) ||
      (props.flow?.at !== undefined && props.flow.pin === undefined) ||
      props.vessel?.at !== undefined,
)
/** The 3D point of a voxel store where no surface was under the pointer. */
const surfaceText = computed(() =>
  props.grid?.entry && shown.value ? 'where the ray enters the grid' : '',
)
const where = computed(() => {
  const on = props.grid ? 'grid' : 'mesh'
  if (!props.um) return props.grid?.iso ? 'Point at a surface' : `Point at the ${on}`
  if (!shown.value) return `Off the ${on}`
  return formatWhere(props.um)
})
</script>

<template>
  <section class="probe" aria-label="Probe">
    <div class="probe-head">
      <h2 class="heading">Probe</h2>
      <span v-if="shown && rows.length > 0" class="probe-time">at {{ time }}</span>
    </div>
    <div
      v-for="row in rows"
      :key="row.key"
      class="probe-cursor"
      :data-layer="row.key"
      :data-value="numeric(row) === undefined ? undefined : String(numeric(row))"
      :data-reading="row.reading ? '' : undefined"
      :aria-busy="row.reading ? 'true' : undefined"
      :title="numeric(row) === undefined ? undefined : String(numeric(row))"
    >
      <span class="probe-name">{{ row.label }}</span>
      <span v-if="numeric(row) !== undefined && row.level !== undefined" class="probe-level"
        >level {{ row.level }}</span
      >
      <span
        class="probe-value"
        :class="{ none: valueOf(row) !== undefined && numeric(row) === undefined }"
        >{{ valueText(row) }}</span
      >
    </div>
    <div class="probe-where">{{ where }}</div>
    <div v-if="grid?.entry !== undefined" class="probe-surface">{{ surfaceText }}</div>
    <template v-if="flow">
      <div class="probe-head probe-flow-head">
        <h3 class="label probe-flow-heading">Perfusion</h3>
        <span v-if="flow.at && flow.pin !== undefined" class="probe-time"
          >at point {{ flow.pin }}</span
        >
      </div>
      <div
        v-for="row in flowRows"
        :key="row.key"
        class="probe-flow"
        :data-flow="row.key"
        :data-value="row.value === undefined ? undefined : String(row.value)"
        :title="row.value === undefined ? undefined : String(row.value)"
      >
        <span class="probe-name">{{ row.label }}</span>
        <span class="probe-value">{{
          row.value === undefined ? '' : formatQuantity(row.value, row.units)
        }}</span>
      </div>
    </template>
    <template v-if="vessel">
      <div class="probe-head probe-flow-head">
        <h3 class="label probe-flow-heading">Vessel</h3>
      </div>
      <div
        v-for="row in vesselRows"
        :key="row.key"
        class="probe-flow probe-vessel"
        :data-vessel="row.key"
        :data-value="row.value === undefined ? undefined : String(row.value)"
      >
        <span class="probe-name">{{ row.label }}</span>
        <span class="probe-value">{{ row.text }}</span>
      </div>
    </template>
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

.probe-flow-head {
  margin-top: 8px;
}

.probe-flow-heading {
  margin: 0;
  font-weight: inherit;
}

.probe-cursor,
.probe-flow {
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

.probe-level {
  flex: none;
  margin-left: auto;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  font-variant-numeric: tabular-nums;
}

.probe-value {
  flex: none;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.probe-value.none {
  color: var(--_fg-soft);
  font-weight: inherit;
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

/* a line of its own also while empty: nothing below moves as the pointer crosses surfaces */
.probe-surface {
  min-height: 1.45em;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}
</style>
