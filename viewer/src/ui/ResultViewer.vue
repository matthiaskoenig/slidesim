<!--
  The viewer of one source: its state (the layer, the time, the colormap and range, the lines, the
  probe and the pinned point, playback) and the layout of the toolbar, the canvas, the time bar,
  the legend, the probe and the time course. Frames load through one loader (at most 4 requests
  in flight); the canvas always ends on the time the slider shows.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import { cellIndexOfTriangles } from '../gpu/geometry'
import type { ResultSource } from '../source/types'
import ColorLegend from './ColorLegend.vue'
import { formatTime, timeUnit } from './format'
import { extent, FrameLoader, isAbort, layerKey, type Layer } from './frames'
import { interpolate, Locator, type Hit } from './locate'
import MeshView from './MeshView.vue'
import ProbeReadout from './ProbeReadout.vue'
import { resolveRange, unionOf, type RangeMode } from './range'
import TimeBar from './TimeBar.vue'
import TimeCourse from './TimeCourse.vue'
import ToolBar from './ToolBar.vue'
import type { CoursePoint, LayerOption, MeshValues, ViewerStatus } from './types'

const props = defineProps<{ source: ResultSource }>()
const emit = defineEmits<{ status: [status: ViewerStatus]; error: [message: string] }>()

const source = props.source
const mesh = source.mesh
const meta = shallowRef(source.meta)
const written = ref(source.written())
const unit = timeUnit(source.times)
const loader = new FrameLoader(source)
const locator = new Locator(mesh)
const cellIndex = cellIndexOfTriangles(mesh.element, source.cellElement)

// what is drawn
const layers = computed<LayerOption[]>(() => [
  ...meta.value.fields.map((f) => ({
    key: `field:${f.id}`,
    kind: 'field' as const,
    id: f.id,
    units: f.units,
  })),
  ...meta.value.cell_values.map((name) => ({
    key: `cells:${name}`,
    kind: 'cells' as const,
    id: name,
    units: '',
  })),
])
const layerChoice = ref(layers.value[0]?.key ?? '')
const layerOption = computed(() => layers.value.find((l) => l.key === layerChoice.value))
// of the choice alone: the same object while the choice stays (a refresh renews the options)
const layer = computed<Layer | undefined>(() => {
  const [kind, ...id] = layerChoice.value.split(':')
  return kind === 'field' || kind === 'cells' ? { kind, id: id.join(':') } : undefined
})
const units = computed(() => layerOption.value?.units ?? '')
const t = ref(0)
const colormap = ref<ColormapName>('viridis')
const rangeMode = ref<RangeMode>('time')
const fixed = ref<[number, number]>([0, 1])
const opacity = ref(1)
const edges = ref(false)
// in the store's order (the keys of mesh.tags follow the order their reads finished)
const tagNames = meta.value.tags.map((tag) => tag.name).filter((name) => name in mesh.tags)
/** The tags drawn, in that order, whatever order they were switched on in. */
const tagsShown = computed(() => tagNames.filter((name) => tags.value.includes(name)))
// the outlines of the walls (edge tags) are on at first, the areas off
const tags = ref(meta.value.tags.filter((tag) => tag.dim === 1).map((tag) => tag.name))
const playing = ref(false)
const speed = ref(2)
const error = ref('')

// the frame on the canvas: the one of the slider's time once it is loaded
interface Frame {
  layer: Layer
  t: number
  values: Float64Array
  extent: [number, number] | undefined
}
const frame = shallowRef<Frame>()
const frameLoading = ref(false)
const busyLoads = ref(0)
const offBusy = loader.onBusy(() => (busyLoads.value = loader.busy))
const drawn = ref('')
const drawnRange = ref('')

const frameKey = (l: Layer | undefined, time: number) => (l ? `${layerKey(l)}@${String(time)}` : '')

/** The values for the canvas: nodal for a field, one per triangle for a cell value. */
const meshValues = computed<MeshValues | undefined>(() => {
  const f = frame.value
  if (!f) return undefined
  const key = frameKey(f.layer, f.t)
  if (f.layer.kind === 'field') return { key, kind: 'nodal', data: f.values }
  const data = new Float64Array(cellIndex.length)
  for (let k = 0; k < cellIndex.length; k++) {
    const i = cellIndex[k] ?? -1
    data[k] = i < 0 ? NaN : (f.values[i] ?? NaN)
  }
  return { key, kind: 'element', data }
})

let frameController: AbortController | undefined
/** The frame being loaded for the canvas. */
let loadingKey = ''
watch(
  [layer, t, written],
  ([l, time, w]) => {
    // more times written: the load of this frame goes on
    if (frameController && loadingKey === frameKey(l, time)) return
    frameController?.abort()
    frameController = undefined
    frameLoading.value = false
    if (!l || time >= w) return
    if (frame.value && frameKey(frame.value.layer, frame.value.t) === frameKey(l, time)) return
    const show = (values: Float64Array) => {
      frame.value = { layer: l, t: time, values, extent: extent(values) }
    }
    const hit = loader.peek(l, time)
    if (hit) {
      show(hit)
      return
    }
    const controller = new AbortController()
    frameController = controller
    loadingKey = frameKey(l, time)
    frameLoading.value = true
    loader
      .load(l, time, { signal: controller.signal, urgent: true })
      .then((values) => {
        if (controller.signal.aborted) return
        show(values)
      })
      .catch(fail)
      .finally(() => {
        if (frameController !== controller) return
        frameController = undefined
        frameLoading.value = false
      })
  },
  { immediate: true },
)

// the range over all written times: every frame of the layer, loaded in the background
const allExtent = shallowRef<[number, number]>()
const allProgress = ref<[number, number]>()
let allController: AbortController | undefined
watch(
  [layer, written, rangeMode],
  ([l, w, mode], previous) => {
    allController?.abort()
    allController = undefined
    // (the first call has no previous values: `[]`)
    if (previous[0] !== l) allExtent.value = undefined
    if (!l || mode !== 'all') {
      allProgress.value = undefined
      return
    }
    const controller = new AbortController()
    allController = controller
    const times = Array.from({ length: w }, (_, k) => k)
    let done = times.filter((k) => loader.extent(l, k) !== undefined).length
    allProgress.value = [done, w]
    Promise.all(
      times.map(async (k) => {
        if (loader.extent(l, k) !== undefined) return
        await loader.load(l, k, { signal: controller.signal })
        done++
        if (!controller.signal.aborted) allProgress.value = [done, w]
      }),
    )
      .then(() => {
        if (controller.signal.aborted) return
        allExtent.value = unionOf(times.map((k) => loader.extent(l, k) ?? null))
        allProgress.value = undefined
      })
      .catch(fail)
  },
  { immediate: true },
)

const range = computed(() =>
  resolveRange({
    mode: rangeMode.value,
    frame: frame.value?.extent,
    all: allExtent.value,
    fixed: fixed.value,
  }),
)

const rangeNote = computed(() => {
  if (rangeMode.value === 'fixed') return 'Fixed range'
  if (rangeMode.value === 'time') return 'Range of this time'
  const progress = allProgress.value
  if (progress)
    return `Range of all times: loading ${String(progress[0])} of ${String(progress[1])}`
  return `Range of all ${String(written.value)} times`
})

// the probe and the pinned point
const hover = shallowRef<[number, number]>()
const hoverHit = computed(() => (hover.value ? locator.find(...hover.value) : undefined))
const pin = shallowRef<[number, number]>()
const pinHit = computed(() => (pin.value ? locator.find(...pin.value) : undefined))

/** The value of `values` (of `l`) at `hit`. */
function sample(l: Layer, values: Float64Array, hit: Hit): number {
  if (l.kind === 'field') return interpolate(hit, values)
  const i = cellIndex[hit.triangle] ?? -1
  return i < 0 ? NaN : (values[i] ?? NaN)
}

const probeValue = computed(() => {
  const f = frame.value
  const hit = hoverHit.value
  if (!f || !hit) return undefined
  const v = sample(f.layer, f.values, hit)
  return Number.isNaN(v) ? undefined : v
})

const course = shallowRef<CoursePoint[]>([])
const courseProgress = ref<[number, number]>()
let courseController: AbortController | undefined
watch(
  [pinHit, layer, written],
  ([hit, l, w], previous) => {
    courseController?.abort()
    courseController = undefined
    // a new point or layer starts empty; more times keep the points until the new ones are in
    if (previous[0] !== hit || previous[1] !== l) course.value = []
    courseProgress.value = undefined
    if (!hit || !l) return
    const controller = new AbortController()
    courseController = controller
    let done = 0
    courseProgress.value = [0, w]
    Promise.all(
      Array.from({ length: w }, async (_, k) => {
        const values = await loader.load(l, k, { signal: controller.signal })
        done++
        if (!controller.signal.aborted) courseProgress.value = [done, w]
        return { t: k, time: source.times[k] ?? 0, value: sample(l, values, hit) }
      }),
    )
      .then((points) => {
        if (controller.signal.aborted) return
        course.value = points
        courseProgress.value = undefined
      })
      .catch(fail)
  },
  { immediate: true },
)

const courseNote = computed(() => {
  if (pin.value && !pinHit.value) return 'The pinned point is off the mesh.'
  const progress = courseProgress.value
  if (progress) return `Loading ${String(progress[0])} of ${String(progress[1])} times…`
  return ''
})

// playback: one output time after the other, each once it is on the screen
let timer: ReturnType<typeof setTimeout> | undefined
let lastStep = 0
let aheadController: AbortController | undefined
watch(playing, (on) => {
  aheadController?.abort()
  aheadController = undefined
  if (!on) return
  if (t.value >= written.value - 1) t.value = 0
  lastStep = performance.now()
  aheadController = new AbortController()
})
watch([playing, drawn, speed, t, written], step)

function step(): void {
  clearTimeout(timer)
  timer = undefined
  if (!playing.value) return
  if (t.value >= written.value - 1) {
    playing.value = false
    return
  }
  if (drawn.value !== frameKey(layer.value, t.value)) return
  // the next frames ahead, so that they are there in time
  const l = layer.value
  if (l) {
    for (const k of [t.value + 1, t.value + 2]) {
      if (k < written.value) {
        loader.load(l, k, { signal: aheadController?.signal }).catch(ignoreAbort)
      }
    }
  }
  const wait = Math.max(0, lastStep + 1000 / speed.value - performance.now())
  timer = setTimeout(() => {
    lastStep = performance.now()
    t.value = Math.min(t.value + 1, written.value - 1)
  }, wait)
}

// a store which is still written: refresh on request, and every few seconds until complete
const REFRESH_MS = 5000
let refreshing: Promise<void> | undefined
let polling: ReturnType<typeof setTimeout> | undefined
let alive = true
const offChange = source.on('change', () => {
  const was = written.value
  meta.value = source.meta
  written.value = source.written()
  // at the last written time, the view follows the new ones
  if (!playing.value && was > 0 && t.value === was - 1 && written.value > was) {
    t.value = written.value - 1
  }
})

/** One refresh at a time: the button and the polling share it. */
function refresh(): Promise<void> {
  refreshing ??= source
    .refresh()
    .then(
      () => {
        error.value = ''
      },
      (e: unknown) => {
        error.value = e instanceof Error ? e.message : String(e)
      },
    )
    .finally(() => {
      refreshing = undefined
    })
  return refreshing
}

function poll(): void {
  if (!alive || meta.value.complete) return
  polling = setTimeout(() => {
    void refresh().then(poll)
  }, REFRESH_MS)
}
poll()

onBeforeUnmount(() => {
  alive = false
  clearTimeout(timer)
  clearTimeout(polling)
  for (const c of [frameController, allController, courseController, aheadController]) c?.abort()
  offBusy()
  offChange()
})

function ignoreAbort(e: unknown): void {
  if (!isAbort(e)) fail(e)
}

function fail(e: unknown): void {
  if (isAbort(e)) return
  error.value = e instanceof Error ? e.message : String(e)
}

function onDrawn(key: string, r: string): void {
  drawn.value = key
  drawnRange.value = r
}

/** What the toolbar asks of the canvas. */
const meshView = ref<{ fit: () => void }>()

function fitView(): void {
  meshView.value?.fit()
}

const status = computed<ViewerStatus>(() => {
  const want = frameKey(layer.value, t.value)
  const r = range.value
  const behind =
    written.value > 0 &&
    layer.value !== undefined &&
    (drawn.value !== want || drawnRange.value !== `${String(r[0])},${String(r[1])}`)
  return {
    drawn: drawn.value,
    drawnRange: drawnRange.value,
    busy: busyLoads.value > 0 || frameLoading.value || behind,
  }
})
watch(
  status,
  (s) => {
    emit('status', s)
  },
  { immediate: true },
)

const T = source.times.length
const statusText = computed(() =>
  meta.value.complete
    ? `${String(T)} times`
    : `${String(written.value)} of ${String(T)} times written`,
)
const timeShown = computed(() => formatTime(source.times[frame.value?.t ?? 0] ?? 0, unit))
const title = computed(() => meta.value.study.replace(/\.study\.json$/, ''))
</script>

<template>
  <div class="shell">
    <header class="head">
      <div class="title">
        <h1>{{ title }}</h1>
        <span class="scene">{{ meta.scene }}</span>
      </div>
      <div class="state">
        <span class="status">{{ statusText }}</span>
        <button
          v-if="!meta.complete"
          type="button"
          class="button small"
          aria-label="Refresh"
          title="Look for new output times"
          @click="refresh"
        >
          Refresh
        </button>
      </div>
    </header>
    <ToolBar
      v-model:layer="layerChoice"
      v-model:colormap="colormap"
      v-model:range-mode="rangeMode"
      v-model:fixed="fixed"
      v-model:opacity="opacity"
      v-model:edges="edges"
      v-model:tags="tags"
      class="tools"
      :layers="layers"
      :tag-names="tagNames"
      :range="range"
      @fit="fitView"
    />
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div class="stage">
      <MeshView
        ref="meshView"
        :mesh="mesh"
        :values="meshValues"
        :colormap="colormap"
        :range="range"
        :opacity="opacity"
        :edges="edges"
        :tags="tags"
        :pin="pin"
        @hover="(um) => (hover = um ?? undefined)"
        @pin="(um) => (pin = um)"
        @drawn="onDrawn"
        @error="(message) => emit('error', message)"
      />
      <p v-if="written === 0" class="stage-note">No output time is written yet.</p>
    </div>
    <TimeBar
      v-model:t="t"
      v-model:playing="playing"
      v-model:speed="speed"
      class="times"
      :times="source.times"
      :written="written"
      :unit="unit"
    />
    <aside class="side">
      <ColorLegend
        :colormap="colormap"
        :range="range"
        :label="layerOption?.id ?? ''"
        :units="units"
        :tags="tagsShown"
        :note="rangeNote"
      />
      <ProbeReadout
        :label="layerOption?.id ?? ''"
        :units="units"
        :value="probeValue"
        :um="hover"
        :time="timeShown"
      />
      <TimeCourse
        :label="layerOption?.id ?? ''"
        :units="units"
        :unit="unit"
        :pin="pin"
        :points="course"
        :t="t"
        :time="source.times[t] ?? 0"
        :note="courseNote"
        @unpin="pin = undefined"
      />
    </aside>
  </div>
</template>

<style scoped>
.shell {
  display: grid;
  grid-template-areas:
    'head head'
    'tools tools'
    'error error'
    'stage side'
    'times side';
  grid-template-rows: auto auto auto minmax(0, 1fr) auto;
  grid-template-columns: minmax(0, 1fr) 300px;
  box-sizing: border-box;
  height: 100%;
  min-height: 0;
}

.head {
  display: flex;
  grid-area: head;
  gap: 12px;
  align-items: baseline;
  justify-content: space-between;
  padding: 12px 16px 0;
}

.title {
  display: flex;
  gap: 8px;
  align-items: baseline;
  min-width: 0;
}

h1 {
  overflow: hidden;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.scene,
.status {
  overflow: hidden;
  color: var(--_fg-soft);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.state {
  display: flex;
  flex: none;
  gap: 8px;
  align-items: center;
}

.tools {
  grid-area: tools;
  padding: 10px 16px 12px;
  border-bottom: 1px solid var(--_line);
}

.error {
  grid-area: error;
  margin: 0;
  padding: 8px 16px;
  border-bottom: 1px solid var(--_line);
  color: var(--_error);
}

.stage {
  position: relative;
  grid-area: stage;
  min-height: 0;
  background: var(--_bg-soft);
}

.stage-note {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0;
  color: var(--_fg-soft);
  pointer-events: none;
}

.times {
  grid-area: times;
  padding: 10px 16px;
  border-top: 1px solid var(--_line);
}

.side {
  display: flex;
  grid-area: side;
  flex-direction: column;
  gap: 18px;
  min-width: 0;
  padding: 14px 16px;
  overflow-y: auto;
  border-left: 1px solid var(--_line);
}

@container (max-width: 719px) {
  .shell {
    grid-template-areas:
      'head'
      'tools'
      'error'
      'stage'
      'times'
      'side';
    grid-template-rows: auto;
    grid-template-columns: minmax(0, 1fr);
    height: auto;
  }

  .head {
    flex-wrap: wrap;
    gap: 2px 12px;
  }

  .stage {
    height: min(72vw, 60vh);
    min-height: 240px;
  }

  .side {
    overflow: visible;
    border-top: 1px solid var(--_line);
    border-left: 0;
  }
}
</style>
