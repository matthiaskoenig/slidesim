<!--
  The time bar: play and pause, the slider over the written output times, the time shown and the
  last written one, and the speed of playback.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { formatTime, type TimeUnit } from './format'

const props = defineProps<{
  /** All output times, s. */
  times: Float64Array
  written: number
  unit: TimeUnit
}>()

const t = defineModel<number>('t', { required: true })
const playing = defineModel<boolean>('playing', { required: true })
const speed = defineModel<number>('speed', { required: true })

/** Output times per second. */
const SPEEDS = [1, 2, 5, 10]

const last = computed(() => Math.max(props.written - 1, 0))
const now = computed(() =>
  props.written > 0 ? formatTime(props.times[t.value] ?? 0, props.unit) : '-',
)
const end = computed(() =>
  props.written > 0 ? formatTime(props.times[last.value] ?? 0, props.unit) : '-',
)
/** The widest time of the store, so that the text keeps its width while it plays. */
const widest = computed(() => {
  let wide = ''
  for (const time of props.times) {
    const text = formatTime(time, props.unit)
    if (text.length > wide.length) wide = text
  }
  return wide
})

function onSlider(event: Event): void {
  t.value = Number((event.target as HTMLInputElement).value)
}
</script>

<template>
  <div class="time-bar">
    <button
      type="button"
      class="button icon play"
      :aria-label="playing ? 'Pause' : 'Play'"
      :title="playing ? 'Pause' : 'Play'"
      :disabled="written < 2"
      @click="playing = !playing"
    >
      <svg v-if="playing" width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
        <rect x="2" y="1.5" width="3" height="9" rx="0.5" />
        <rect x="7" y="1.5" width="3" height="9" rx="0.5" />
      </svg>
      <svg v-else width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
        <path d="M3 1.5 L10.5 6 L3 10.5 Z" />
      </svg>
    </button>
    <input
      class="slider"
      type="range"
      min="0"
      :max="last"
      step="1"
      :value="t"
      :disabled="written < 2"
      aria-label="Time"
      :aria-valuetext="now"
      @input="onSlider"
    />
    <span class="times">
      <span class="time-slot">
        <span class="time-now">{{ now }}</span>
        <span class="time-ghost" aria-hidden="true">{{ widest }}</span>
      </span>
      <span class="time-sep">/</span>
      <span class="time-slot">
        <span class="time-end">{{ end }}</span>
        <span class="time-ghost" aria-hidden="true">{{ widest }}</span>
      </span>
    </span>
    <label class="speed">
      <span class="label">Speed</span>
      <select v-model.number="speed" name="speed" class="input" aria-label="Speed">
        <option v-for="s in SPEEDS" :key="s" :value="s">{{ s }}/s</option>
      </select>
    </label>
  </div>
</template>

<style scoped>
.time-bar {
  display: flex;
  gap: 12px;
  align-items: center;
  min-width: 0;
}

.slider {
  flex: 1 1 auto;
  min-width: 0;
  margin: 0;
}

.times {
  display: inline-flex;
  gap: 4px;
  align-items: baseline;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

/* the slot keeps the width of the widest time: the text does not move the slider */
.time-slot {
  display: inline-grid;
  justify-items: end;
}

.time-slot > * {
  grid-area: 1 / 1;
}

.time-ghost {
  visibility: hidden;
}

.time-now {
  color: var(--_fg);
  font-weight: 600;
}

.time-sep,
.time-end {
  color: var(--_fg-soft);
}

.speed {
  display: inline-flex;
  gap: 6px;
  align-items: center;
  margin-left: 8px;
}

@container (max-width: 719px) {
  .time-bar {
    display: grid;
    grid-template-areas:
      'play slider slider'
      'times times speed';
    grid-template-columns: auto minmax(0, 1fr) auto;
    gap: 8px 12px;
  }

  .play {
    grid-area: play;
  }

  .slider {
    grid-area: slider;
  }

  .times {
    grid-area: times;
  }

  .speed {
    grid-area: speed;
  }
}
</style>
