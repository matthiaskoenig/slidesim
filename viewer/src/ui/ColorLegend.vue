<!--
  The legend of a panel: its variable, the colour bar of its colormap over the range drawn, the
  ends and middle as values with units, how the range is made; and the controls of both, the
  colormap and the range (auto over the time shown, auto over all written times, or two values
  entered, which fix it).
-->
<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { colormaps, COLORMAP_NAMES, COLORMAP_SIZE, type ColormapName } from '../gpu/colormap'
import { displayUnits, distinctDigits, formatQuantity } from './format'
import { RANGE_MODES, round3, type RangeMode } from './range'

const props = defineProps<{
  /** The range drawn now: what the inputs show while the range is not fixed. */
  range: [number, number]
  /** The variable's name. */
  label: string
  units: string
  /** A line under the ticks (how the range is made), or empty for none. */
  note: string
}>()

const colormap = defineModel<ColormapName>('colormap', { required: true })
const rangeMode = defineModel<RangeMode>('rangeMode', { required: true })
const fixed = defineModel<[number, number]>('fixed', { required: true })

const bar = ref<HTMLCanvasElement>()

/** The table as a 256 x 1 image, which the browser stretches smoothly: no bands. */
function paint(): void {
  const context = bar.value?.getContext('2d')
  if (!context) return
  const image = context.createImageData(COLORMAP_SIZE, 1)
  image.data.set(colormaps[colormap.value])
  context.putImageData(image, 0, 0)
}

onMounted(paint)
watch(colormap, paint)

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

/**
 * The texts of the range inputs: the range drawn to 3 significant digits (`5.00`), or the fixed
 * values as entered. A text which already says the value stays as it is (a fixed range started
 * from `5.00` keeps showing `5.00`). `v-model` of a number input gives a number once the text is
 * one.
 */
const loText = ref<number | string>('')
const hiText = ref<number | string>('')
const text = (v: number) => (Number.isFinite(v) ? v.toPrecision(3) : '')
watch(
  () => [rangeMode.value, fixed.value[0], fixed.value[1], props.range[0], props.range[1]],
  () => {
    const fixedMode = rangeMode.value === 'fixed'
    const [a, b] = fixedMode ? fixed.value : props.range
    if (Number(loText.value) !== (fixedMode ? a : round3(a)) || loText.value === '') {
      loText.value = text(a)
    }
    if (Number(hiText.value) !== (fixedMode ? b : round3(b)) || hiText.value === '') {
      hiText.value = text(b)
    }
  },
  { immediate: true },
)

/** The range mode; fixed starts from the range drawn. */
function setMode(mode: RangeMode): void {
  if (mode === 'fixed' && rangeMode.value !== 'fixed') {
    fixed.value = [round3(props.range[0]), round3(props.range[1])]
  }
  rangeMode.value = mode
}

/** An entered value fixes the range. */
function commit(): void {
  const [a, b] = [loText.value, hiText.value].map((v) =>
    String(v).trim() === '' ? NaN : Number(v),
  )
  if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) return
  fixed.value = [a, b]
  rangeMode.value = 'fixed'
}
</script>

<template>
  <section
    class="legend"
    :data-lo="String(range[0])"
    :data-hi="String(range[1])"
    :aria-label="`Legend of ${label}`"
  >
    <div class="legend-head">
      <h2 class="heading">
        {{ label }}<span v-if="units" class="units"> ({{ displayUnits(units) }})</span>
      </h2>
      <select
        v-model="colormap"
        class="input colormap"
        :aria-label="`Colormap of ${label}`"
        title="Colormap"
      >
        <option v-for="name in COLORMAP_NAMES" :key="name" :value="name">{{ name }}</option>
      </select>
    </div>
    <canvas ref="bar" class="bar" :width="COLORMAP_SIZE" height="1"></canvas>
    <div class="ticks">
      <span class="tick-lo">{{ lo }}</span>
      <span class="tick-mid">{{ mid }}</span>
      <span class="tick-hi">{{ hi }}</span>
    </div>
    <p v-if="note" class="note">{{ note }}</p>
    <div class="range-body">
      <select
        class="input mode"
        :value="rangeMode"
        :aria-label="`Range of ${label}`"
        title="Range"
        @change="setMode(($event.target as HTMLSelectElement).value as RangeMode)"
      >
        <option v-for="m in RANGE_MODES" :key="m.mode" :value="m.mode">{{ m.label }}</option>
      </select>
      <input
        v-model="loText"
        class="input number"
        type="number"
        step="any"
        inputmode="decimal"
        :aria-label="`Range minimum of ${label}`"
        title="Range minimum"
        :class="{ auto: rangeMode !== 'fixed' }"
        @change="commit"
      />
      <input
        v-model="hiText"
        class="input number"
        type="number"
        step="any"
        inputmode="decimal"
        :aria-label="`Range maximum of ${label}`"
        title="Range maximum"
        :class="{ auto: rangeMode !== 'fixed' }"
        @change="commit"
      />
    </div>
  </section>
</template>

<style scoped>
.legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.legend-head {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  min-width: 0;
}

.legend-head .heading {
  overflow: hidden;
  min-width: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.units {
  color: var(--_fg-soft);
  font-weight: 400;
}

.colormap {
  flex: none;
  width: 96px;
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

.range-body {
  display: flex;
  gap: 6px;
  align-items: center;
  margin-top: 2px;
}

.mode {
  flex: 1 1 auto;
  min-width: 0;
}

.number {
  box-sizing: border-box;
  flex: 0 1 68px;
  min-width: 0;
  font-variant-numeric: tabular-nums;
}

.number.auto {
  color: var(--_fg-soft);
}
</style>
