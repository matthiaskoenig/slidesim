<!--
  The time bar: play and pause, looping, the slider over the written output times (held while the
  user drags it: `hold`), the time shown and the last written one, and the speed of playback.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount } from 'vue'
import { formatTime, type TimeUnit } from './format'
import { SPEEDS } from './playback'

const props = defineProps<{
  /** All output times, s. */
  times: Float64Array
  written: number
  unit: TimeUnit
}>()

const t = defineModel<number>('t', { required: true })
const playing = defineModel<boolean>('playing', { required: true })
/** Playback starts again at the first time after the last. */
const loop = defineModel<boolean>('loop', { required: true })
const speed = defineModel<number>('speed', { required: true })
const emit = defineEmits<{
  /** The user holds the slider (true), and lets it go. */
  hold: [on: boolean]
}>()

const last = computed(() => Math.max(props.written - 1, 0))
const now = computed(() =>
  props.written > 0 ? formatTime(props.times[t.value] ?? 0, props.unit) : '-',
)
const end = computed(() =>
  props.written > 0 ? formatTime(props.times[last.value] ?? 0, props.unit) : '-',
)
/**
 * Texts at least as wide as any time of the store, so that the texts keep their slots while it
 * plays: each form of the times (`# min`, `#.# min`) with each digit in all of its places. The
 * widest of them is as wide as the widest time whatever the widths of the font's digits.
 */
const ghosts = computed(() => {
  const forms = new Set<string>()
  for (const time of props.times) forms.add(formatTime(time, props.unit).replace(/\d/g, '#'))
  return [...forms].flatMap((form) =>
    Array.from({ length: 10 }, (_, d) => form.replaceAll('#', String(d))),
  )
})

/**
 * The slider pressed: held until the pointer is let go anywhere (the page hears every release,
 * the slider only those over it), or the window loses it.
 */
function press(): void {
  emit('hold', true)
  window.addEventListener('pointerup', release)
  window.addEventListener('pointercancel', release)
  window.addEventListener('blur', release)
}
function release(): void {
  window.removeEventListener('pointerup', release)
  window.removeEventListener('pointercancel', release)
  window.removeEventListener('blur', release)
  emit('hold', false)
}
onBeforeUnmount(() => {
  window.removeEventListener('pointerup', release)
  window.removeEventListener('pointercancel', release)
  window.removeEventListener('blur', release)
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
    <button
      type="button"
      class="button icon loop"
      aria-label="Loop"
      :aria-pressed="loop"
      :title="
        loop
          ? 'Looping: after the last time, the first again'
          : 'Not looping: stops at the last time'
      "
      @click="loop = !loop"
    >
      <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
        <path d="M2.5 7 V5.5 A2 2 0 0 1 4.5 3.5 H10.5" />
        <path d="M9 1.75 L10.75 3.5 L9 5.25" />
        <path d="M11.5 7 V8.5 A2 2 0 0 1 9.5 10.5 H3.5" />
        <path d="M5 8.75 L3.25 10.5 L5 12.25" />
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
      @pointerdown="press"
      @change="emit('hold', false)"
    />
    <span class="times">
      <span class="time-slot time-slot-now">
        <span class="time-now">{{ now }}</span>
        <span v-for="g in ghosts" :key="g" class="time-ghost" aria-hidden="true">{{ g }}</span>
      </span>
      <span class="time-sep">/</span>
      <span class="time-slot">
        <span class="time-end">{{ end }}</span>
        <span v-for="g in ghosts" :key="g" class="time-ghost" aria-hidden="true">{{ g }}</span>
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

.time-bar .loop svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.4;
  stroke-linecap: round;
  stroke-linejoin: round;
}

/* on: in the accent, as a pressed toggle */
.loop[aria-pressed='true'] {
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 12%, var(--_bg-card));
  color: var(--_accent);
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

/* the slot keeps the width of the widest time: the text does not move the slider; each time
   against the separator, the end's slack after it */
.time-slot {
  display: inline-grid;
  justify-items: start;
}

.time-slot-now {
  justify-items: end;
}

.time-slot > * {
  grid-area: 1 / 1;
}

.time-ghost {
  visibility: hidden;
}

/* the time shown in bold, its slot's ghosts too: they are as wide as it */
.time-slot-now {
  font-weight: 600;
}

.time-now {
  color: var(--_fg);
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
      'play loop slider slider'
      'times times times speed';
    grid-template-columns: auto auto minmax(0, 1fr) auto;
    gap: 8px 12px;
  }

  .play {
    grid-area: play;
  }

  .loop {
    grid-area: loop;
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
