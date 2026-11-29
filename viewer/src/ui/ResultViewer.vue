<!--
  The viewer of one source: its state (the layer, the time, the colormap and range, the lines, the
  probe and the pinned point, playback, the slide under the mesh) and the layout of the toolbar,
  the canvas, the time bar, the legend, the probe and the time course. Frames load through one
  loader (at most 4 requests in flight); the canvas always ends on the time the slider shows. The
  slide of `slide` (a URL) is shown when the result lies in its frame, with its pixel size.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import { cellIndexOfTriangles } from '../gpu/geometry'
import type { SlideState } from '../gpu/renderer'
import { openSlide, shownSlideName, slideMismatch, type SlideSource } from '../source/slide'
import type { ResultSource } from '../source/types'
import ColorLegend from './ColorLegend.vue'
import { fileTitle, formatQuantity, formatTime, readable, timeUnit } from './format'
import { extent, FrameLoader, isAbort, layerKey, type Layer } from './frames'
import { interpolate, Locator, type Hit } from './locate'
import MeshView from './MeshView.vue'
import ProbeReadout from './ProbeReadout.vue'
import { resolveRange, unionOf, type RangeMode } from './range'
import TimeBar from './TimeBar.vue'
import TimeCourse from './TimeCourse.vue'
import ToolBar from './ToolBar.vue'
import type { CoursePoint, LayerOption, MeshValues, ViewerStatus } from './types'

const props = defineProps<{
  source: ResultSource
  /** The URL of the slide pyramid (OME-Zarr) to draw under the mesh. */
  slide?: string | undefined
}>()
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
/** A load of the store's values failed (cleared by the next which succeeds). */
const frameError = ref('')
/** Looking for new times failed (cleared by the next refresh which succeeds). */
const refreshError = ref('')

// the slide under the mesh
const slideSource = shallowRef<SlideSource>()
const slideOpening = ref(false)
/** The slide is not shown: it could not be opened, or it is not the result's. */
const slideError = ref('')
const slideOn = ref(true)
const brightness = ref(0)
const contrast = ref(1)
const slideOpacity = ref(1)
const slideState = ref<SlideState>({ loading: 0 })
const slideDisplay = computed(() => ({
  brightness: brightness.value,
  contrast: contrast.value,
  opacity: slideOpacity.value,
}))
/** The mesh's opacity once a slide is under it: the slide shows through. */
const OPACITY_OVER_SLIDE = 0.6
let slideRequest = 0
watch(
  () => props.slide,
  async (url) => {
    const mine = ++slideRequest
    slideSource.value = undefined
    slideError.value = ''
    if (!url) return
    slideOpening.value = true
    try {
      const opened = await openSlide(url)
      if (mine !== slideRequest) return
      const mismatch = slideMismatch(meta.value, opened)
      if (mismatch) {
        slideError.value = message(mismatch)
        return
      }
      slideSource.value = opened
      opacity.value = Math.min(opacity.value, OPACITY_OVER_SLIDE)
    } catch (e) {
      if (mine === slideRequest) slideError.value = message(e)
    } finally {
      if (mine === slideRequest) slideOpening.value = false
    }
  },
  { immediate: true },
)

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
        frameError.value = ''
        show(values)
      })
      .catch(failFrame)
      .finally(() => {
        if (frameController !== controller) return
        frameController = undefined
        frameLoading.value = false
      })
  },
  { immediate: true },
)

// the range over all written times: every frame of the layer, loaded in the background; when
// more times are written, only those load, and their extents join the known one
const allExtent = shallowRef<[number, number]>()
const allProgress = ref<[number, number]>()
let allController: AbortController | undefined
/** The extent of the layer's times `0 .. upTo - 1`, once all of them were loaded. */
let allKnown: { layer: Layer; upTo: number; extent: [number, number] | undefined } | undefined
watch(
  [layer, written, rangeMode],
  ([l, w, mode]) => {
    allController?.abort()
    allController = undefined
    if (allKnown && allKnown.layer !== l) {
      allKnown = undefined
      allExtent.value = undefined
    }
    if (!l || mode !== 'all') {
      allProgress.value = undefined
      return
    }
    const known = allKnown ?? { layer: l, upTo: 0, extent: undefined }
    if (known.upTo >= w) {
      allExtent.value = known.extent
      allProgress.value = undefined
      return
    }
    const controller = new AbortController()
    allController = controller
    const times = Array.from({ length: w - known.upTo }, (_, k) => known.upTo + k)
    let done = known.upTo + times.filter((k) => loader.extent(l, k) !== undefined).length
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
        const extent = unionOf([
          known.extent ?? null,
          ...times.map((k) => loader.extent(l, k) ?? null),
        ])
        allKnown = { layer: l, upTo: w, extent }
        allExtent.value = extent
        allProgress.value = undefined
      })
      .catch(failFrame)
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
/** The points of the course shown: a new point or layer starts again, more times add to it. */
let courseKnown: { hit: Hit; layer: Layer; points: CoursePoint[] } | undefined
watch(
  [pinHit, layer, written],
  ([hit, l, w]) => {
    courseController?.abort()
    courseController = undefined
    courseProgress.value = undefined
    if (!courseKnown || courseKnown.hit !== hit || courseKnown.layer !== l) {
      courseKnown = undefined
      course.value = []
    }
    if (!hit || !l) return
    const have = courseKnown?.points ?? []
    if (have.length >= w) return
    const controller = new AbortController()
    courseController = controller
    let done = have.length
    courseProgress.value = [done, w]
    Promise.all(
      Array.from({ length: w - have.length }, async (_, i) => {
        const k = have.length + i
        const values = await loader.load(l, k, { signal: controller.signal })
        done++
        if (!controller.signal.aborted) courseProgress.value = [done, w]
        return { t: k, time: source.times[k] ?? 0, value: sample(l, values, hit) }
      }),
    )
      .then((points) => {
        if (controller.signal.aborted) return
        courseKnown = { hit, layer: l, points: [...have, ...points] }
        course.value = courseKnown.points
        courseProgress.value = undefined
      })
      .catch(failFrame)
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
        loader.load(l, k, { signal: aheadController?.signal }).catch(failFrame)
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
        refreshError.value = ''
      },
      (e: unknown) => {
        refreshError.value = message(e)
      },
    )
    .finally(() => {
      refreshing = undefined
    })
  return refreshing
}

function poll(): void {
  // a live source grows by itself
  if (!alive || meta.value.complete || source.kind === 'live') return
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

/** A failed load (not a cancelled one): shown over the canvas. */
function failFrame(e: unknown): void {
  if (isAbort(e)) return
  frameError.value = message(e)
}

/** An error as a sentence. */
function message(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e)
  const capital = text.charAt(0).toUpperCase() + text.slice(1)
  return /[.!?]$/.test(capital) ? capital : `${capital}.`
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
  const slideBusy = slideOpening.value || (slideSource.value && slideState.value.loading > 0)
  return {
    drawn: drawn.value,
    drawnRange: drawnRange.value,
    busy: busyLoads.value > 0 || frameLoading.value || behind || !!slideBusy,
  }
})
watch(
  status,
  (s) => {
    emit('status', s)
  },
  { immediate: true },
)

/** What went wrong, over the canvas: loading values, looking for new times, the slide. */
const stageErrors = computed(() =>
  [
    frameError.value,
    refreshError.value,
    slideError.value,
    slideSource.value && slideState.value.error ? message(slideState.value.error) : '',
  ].filter(Boolean),
)

const T = source.times.length
/** After the count of the times: of how many, written to a store or computed in the browser. */
const progressText = computed(() =>
  meta.value.complete
    ? ' times'
    : ` of ${String(T)} times ${source.kind === 'live' ? 'computed' : 'written'}`,
)
const timeShown = computed(() => formatTime(source.times[frame.value?.t ?? 0] ?? 0, unit))
/** The study by name; the scene, and the slide it lies on, beside it. */
const title = computed(() => fileTitle(meta.value.study))
const facts = computed(() => {
  // the scene by name, unless it says nothing more (`scene.json`, or the study's name)
  const scene = fileTitle(meta.value.scene)
  const out =
    scene === 'scene' || scene === title.value
      ? []
      : [{ key: 'scene', value: scene, title: meta.value.scene }]
  const slide = meta.value.slide
  if (slide) out.push({ key: 'slide', value: slide.name, title: slide.name })
  const n = meta.value.refinements
  if (n > 0)
    out.push({ key: 'refined', value: `${String(n)}\u00d7`, title: `${String(n)} refinements` })
  return out
})

/** The canvas in words: the layer, the time, the colormap and its range. */
const canvasDescription = computed(() => {
  const name = layerOption.value?.id ?? ''
  if (!frame.value) return `The mesh of ${title.value}`
  const [lo, hi] = range.value
  const u = units.value
  return (
    `${readable(name)} on the mesh at ${timeShown.value}, ${colormap.value} from ` +
    `${formatQuantity(lo, u)} to ${formatQuantity(hi, u)}`
  )
})
</script>

<template>
  <div class="shell">
    <header class="head">
      <div class="title">
        <h1 :title="meta.study">{{ title }}</h1>
        <span v-for="fact in facts" :key="fact.key" class="fact" :title="fact.title">
          <span class="fact-key">{{ fact.key }}</span> {{ fact.value }}
        </span>
      </div>
      <div class="state">
        <!-- the count keeps the width of the largest, so that the text does not move -->
        <span class="status"
          ><span class="count" :style="{ width: `${String(T).length}ch` }">{{ written }}</span
          >{{ progressText }}</span
        >
        <button
          v-if="!meta.complete && source.kind === 'store'"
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
      v-model:slide-on="slideOn"
      v-model:brightness="brightness"
      v-model:contrast="contrast"
      v-model:slide-opacity="slideOpacity"
      class="tools"
      :layers="layers"
      :tag-names="tagNames"
      :range="range"
      :slide-name="slideSource ? shownSlideName(meta, slideSource) : undefined"
      @fit="fitView"
    />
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
        :description="canvasDescription"
        :slide="slideOn ? slideSource : undefined"
        :slide-display="slideDisplay"
        @slide="(state) => (slideState = state)"
        @hover="(um) => (hover = um ?? undefined)"
        @pin="(um) => (pin = um)"
        @drawn="onDrawn"
        @error="(message) => emit('error', message)"
      />
      <p v-if="written === 0" class="stage-note">
        No output time is {{ source.kind === 'live' ? 'computed' : 'written' }} yet.
      </p>
      <div v-if="stageErrors.length" class="stage-errors" role="alert">
        <p v-for="text in stageErrors" :key="text">{{ text }}</p>
      </div>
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
    'stage side'
    'times side';
  grid-template-rows: auto auto minmax(0, 1fr) auto;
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
  gap: 14px;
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

.fact {
  white-space: nowrap;
}

.fact-key {
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
}

.status {
  overflow: hidden;
  color: var(--_fg-soft);
  font-variant-numeric: tabular-nums;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.count {
  display: inline-block;
  text-align: right;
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

.stage-errors {
  position: absolute;
  top: 10px;
  right: 10px;
  left: 10px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-width: 560px;
  margin: 0 auto;
  padding: 8px 12px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  box-shadow: var(--_shadow);
  color: var(--_error);
  /* over the top of the canvas only: its text (a URL, a CORS message) is there to be copied */
  user-select: text;
}

.stage-errors p {
  margin: 0;
  overflow-wrap: anywhere;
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
      'stage'
      'times'
      'side';
    grid-template-rows: auto;
    grid-template-columns: minmax(0, 1fr);
    height: auto;
  }

  /* proportional to the element's width (its container's), also embedded narrow in a wide page */
  .head {
    flex-wrap: wrap;
    gap: 2px 12px;
  }

  .stage {
    height: min(72cqw, 60vh);
    min-height: 240px;
  }

  .side {
    overflow: visible;
    border-top: 1px solid var(--_line);
    border-left: 0;
  }
}
</style>
