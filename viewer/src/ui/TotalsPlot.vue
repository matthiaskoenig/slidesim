<!--
  The totals of the run over time (`totals/`, totals.ts): the ones chosen (at first the amounts of
  the fields), plotted as the time courses are, in a lane per units with the units by its name,
  the time shown marked; a live run's grow as its times arrive. Choose opens the totals of the run
  in their groups (amounts, flows per boundary tag, uptake, balance), a box each, at most
  MAX_TOTALS at once. A total shown has a letter and a colour of its own (not the pinned points').
  Below the plot the legend of the totals shown: each with its letter, its name and its value at
  the time shown (amounts in mol with their SI prefix). A line or an entry hovered, or an entry
  focused, highlights its total; a hint line, empty otherwise, gives the whole name and the
  description of the total highlighted. In the choice, a line below the boxes, one line high
  (what is longer is cut, and whole in its box's tooltip) so that nothing moves when it fills,
  does so for the box last hovered or focused while the pointer or the focus is in the choice (so
  that it stays while the pointer crosses the gaps between the boxes), empty otherwise.
-->
<script setup lang="ts">
import { computed, ref, shallowRef, useId, watch } from 'vue'
import type { MeshSource, Totals } from '../source/types'
import CoursePlot from './CoursePlot.vue'
import type { TimeUnit } from './format'
import { isAbort } from './frames'
import {
  defaultTotals,
  formatTotal,
  MAX_TOTALS,
  toggleTotal,
  totalGroups,
  totalHint,
  totalLabel,
  totalLanes,
  totalLetter,
  totalStyle,
  type ShownTotal,
} from './totals'

const props = defineProps<{
  source: MeshSource
  /** The output times written: the totals are read again as they grow. */
  written: number
  /** The run ended (a live run's last totals arrive with its end). */
  complete: boolean
  unit: TimeUnit
  /** The time index shown. */
  t: number
}>()

const emit = defineEmits<{
  /** Reading the totals failed: what to tell; `''` once a read succeeds again. */
  error: [message: string]
}>()

/** The totals of the run, as last read. */
const read = shallowRef<Totals>()
const totals = computed(() => read.value?.series ?? [])
/** The totals shown, by number; undefined until the first read chooses the default. */
const shown = ref<ShownTotal[]>()
let controller: AbortController | undefined
watch(
  () => [props.written, props.complete] as const,
  () => {
    const source = props.source
    if (!source.totals) return
    controller?.abort()
    const ours = new AbortController()
    controller = ours
    source
      .totals(ours.signal)
      .then((next) => {
        if (ours.signal.aborted) return
        read.value = next
        emit('error', '')
        shown.value ??= next.series.length > 0 ? defaultTotals(next.series) : undefined
      })
      .catch((error: unknown) => {
        if (isAbort(error)) return
        const why = error instanceof Error ? error.message : String(error)
        emit('error', `the totals could not be read: ${why}`)
      })
  },
  { immediate: true },
)

const chosen = computed(() => shown.value ?? [])
const full = computed(() => chosen.value.length >= MAX_TOTALS)
const groups = computed(() => totalGroups(totals.value))
// over the totals' own times
const lanes = computed(() =>
  totalLanes(totals.value, chosen.value, read.value?.time ?? props.source.times, props.written),
)
const span = computed<[number, number]>(() => [
  props.source.times[0] ?? 0,
  props.source.times[Math.max(props.written - 1, 0)] ?? 0,
])
/** The legend: the totals shown, in their numbers' order, each at the time shown. */
const entries = computed(() =>
  chosen.value.flatMap((s) => {
    const total = totals.value.find((x) => x.name === s.name)
    if (!total) return []
    const value = props.t < props.written ? total.values[props.t] : undefined
    return [
      {
        ...s,
        label: totalLabel(s.name),
        description: total.description,
        value: value !== undefined && Number.isFinite(value) ? value : undefined,
        units: total.units,
      },
    ]
  }),
)
const description = computed(
  () => `The totals ${entries.value.map((e) => e.label).join(', ')} of the run over time`,
)
const note = computed(() =>
  totals.value.length === 0
    ? 'The totals arrive with the first output time.'
    : chosen.value.length === 0
      ? 'Choose totals to plot them over time.'
      : 'No output time is written yet.',
)

const highlight = ref<number>()
const choosing = ref(false)
const choiceId = useId()
const drawn = ref(false)
/** The total whose box in the choice was hovered or focused last, while the choice is. */
const pointed = ref<string>()
const choice = ref<HTMLElement>()
/** The focus left the choice: no box is pointed at by it any more. */
function focusLeft(event: FocusEvent): void {
  const to = event.relatedTarget
  if (!(to instanceof Node && choice.value?.contains(to))) pointed.value = undefined
}
/** What the total highlighted in the legend or the plot is; empty while none is. */
const legendHint = computed(() => {
  const entry = entries.value.find((e) => e.n === highlight.value)
  return entry ? totalHint(entry.name, entry.description) : ''
})
/** What the total pointed at in the choice is; that the choice is full, else empty. */
const choiceHint = computed(() => {
  const total = totals.value.find((t) => t.name === pointed.value)
  if (total) return totalHint(total.name, total.description)
  return full.value ? `At most ${String(MAX_TOTALS)} at once.` : ''
})
/** The id of the element of a total's description, for `aria-describedby`. */
const describedId = useId()
const descriptionId = (name: string) => `${describedId}-${name.replace(/[^\w-]/g, '_')}`

function toggle(name: string): void {
  shown.value = toggleTotal(chosen.value, name)
}
const isShown = (name: string) => chosen.value.find((s) => s.name === name)
</script>

<template>
  <section class="totals-plot" aria-label="Totals over time">
    <div class="totals-head">
      <h2 class="heading">Totals over time</h2>
      <button
        type="button"
        class="button small"
        :aria-expanded="choosing"
        :aria-controls="choiceId"
        :disabled="totals.length === 0"
        title="Choose the totals to plot"
        @click="choosing = !choosing"
      >
        Choose
      </button>
    </div>
    <div
      v-if="choosing"
      :id="choiceId"
      ref="choice"
      class="totals-choice"
      @mouseleave="pointed = undefined"
      @focusout="focusLeft"
    >
      <fieldset v-for="g in groups" :key="g.group" class="totals-group" :data-group="g.group">
        <legend class="label">{{ g.label }}</legend>
        <label
          v-for="total in g.totals"
          :key="total.name"
          class="check"
          :data-total="total.name"
          :title="totalHint(total.name, total.description)"
          @mouseenter="pointed = total.name"
          @focusin="pointed = total.name"
        >
          <input
            type="checkbox"
            :checked="isShown(total.name) !== undefined"
            :disabled="full && isShown(total.name) === undefined"
            :aria-describedby="descriptionId(total.name)"
            @change="toggle(total.name)"
          />
          <span class="check-name">{{ totalLabel(total.name) }}</span>
          <span
            v-if="isShown(total.name)"
            class="badge"
            :style="totalStyle(isShown(total.name)?.n ?? 0)"
            aria-hidden="true"
            >{{ totalLetter(isShown(total.name)?.n ?? 0) }}</span
          >
        </label>
      </fieldset>
      <p class="label totals-hint one-line" aria-hidden="true">{{ choiceHint }}</p>
      <p class="visually-hidden" role="status">
        {{ full ? `At most ${String(MAX_TOTALS)} at once.` : '' }}
      </p>
    </div>
    <CoursePlot
      v-model:drawn="drawn"
      :lanes="lanes"
      :unit="unit"
      :highlight="highlight"
      :t="t"
      :time="source.times[t] ?? 0"
      :span="span"
      :description="description"
      :note="note"
      named
      @highlight="(n) => (highlight = n)"
    />
    <div v-if="drawn" class="totals-foot">
      <span class="axis-unit">time ({{ unit.name }})</span>
    </div>
    <ul v-if="entries.length" class="totals-legend" aria-label="Totals shown">
      <li
        v-for="e in entries"
        :key="e.n"
        class="total-entry"
        :class="{ highlighted: e.n === highlight }"
        :data-total="e.name"
        :style="totalStyle(e.n)"
        tabindex="0"
        :aria-describedby="descriptionId(e.name)"
        @mouseenter="highlight = e.n"
        @mouseleave="highlight = undefined"
        @focus="highlight = e.n"
        @blur="highlight = undefined"
      >
        <span class="badge" aria-hidden="true">{{ totalLetter(e.n) }}</span>
        <span class="total-name" :title="e.label">{{ e.label }}</span>
        <span
          class="total-value"
          :data-value="e.value === undefined ? undefined : String(e.value)"
          >{{ e.value === undefined ? '' : formatTotal(e.value, e.units) }}</span
        >
      </li>
    </ul>
    <p v-if="entries.length" class="label totals-hint reserved" aria-hidden="true">
      {{ legendHint }}
    </p>
    <!-- the descriptions the boxes of the choice and the entries of the legend are described by -->
    <div class="visually-hidden">
      <span v-for="total in totals" :id="descriptionId(total.name)" :key="total.name">{{
        total.description
      }}</span>
    </div>
  </section>
</template>

<style scoped>
.totals-plot {
  /* the containing block of the hidden descriptions: inside the side column, which scrolls */
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.totals-head {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  min-height: 22px;
}

.totals-choice {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 10px 4px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
}

.totals-group {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  margin: 0;
  padding: 0;
  border: 0;
}

.totals-group legend {
  margin-bottom: 2px;
  padding: 0;
}

.check {
  display: flex;
  gap: 6px;
  align-items: center;
  min-height: 22px;
}

.check input {
  margin: 0;
}

.check-name,
.total-name {
  overflow: hidden;
  flex: 1 1 auto;
  min-width: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.totals-hint {
  margin: 0;
  white-space: normal;
}

.totals-hint.one-line {
  /* one line kept, whatever it says: what is longer is cut */
  overflow: hidden;
  min-height: calc(var(--_font-size-small) * 1.3);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.totals-hint.reserved {
  /* two lines kept under the legend, so that a description shown moves nothing below it */
  min-height: calc(var(--_font-size-small) * 1.3 * 2);
}

.visually-hidden {
  position: absolute;
  overflow: hidden;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  border: 0;
  clip-path: inset(50%);
  white-space: nowrap;
}

.totals-foot {
  display: flex;
  justify-content: flex-end;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}

/* the number of a total in its colour, as a pinned point's */
.badge {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: var(--pin);
  color: var(--pin-ink);
  font-size: var(--_font-size-small);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1;
}

.totals-legend {
  display: flex;
  flex-direction: column;
  gap: 1px;
  margin: 2px 0 0;
  padding: 0;
  list-style: none;
}

.total-entry {
  display: flex;
  gap: 8px;
  align-items: center;
  height: 24px;
  padding: 0 4px 0 3px;
  border-radius: 5px;
}

.total-entry:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: -2px;
}

.total-entry.highlighted {
  background: var(--_bg-soft);
}

.total-value {
  flex: none;
  color: var(--_fg-soft);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
</style>
