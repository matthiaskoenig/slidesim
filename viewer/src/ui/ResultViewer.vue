<!--
  The viewer of one source: its state and the layout of the toolbar, the view panels, the time
  bar, and beside them the legends, the probe and the time course. Each selected variable has a
  panel of its own (panel.ts: its colormap, range, frame and time course); the panels share the
  camera, the time, the probe and the pinned points, the slide under the mesh and the lines over
  it. Frames load through one loader (at most 4 requests in flight), which every panel uses; each
  canvas always ends on the time the slider shows. The slide of `slide` (a URL) is shown when the
  result lies in its frame, with its pixel size.
-->
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, toRef, watch } from 'vue'
import { cellIndexOfTriangles } from '../gpu/geometry'
import { SLIDE_CACHE_BYTES, type SlideState } from '../gpu/renderer'
import {
  openSlide,
  shareTiles,
  shownSlideName,
  slideMismatch,
  type SlideSource,
} from '../source/slide'
import type { ResultSource } from '../source/types'
import { CameraLink } from './camera'
import ColorLegend from './ColorLegend.vue'
import { displayUnits, fileTitle, formatQuantity, formatTime, readable, timeUnit } from './format'
import { FrameLoader, isAbort } from './frames'
import { panelGrid } from './layout'
import { Locator } from './locate'
import MeshView from './MeshView.vue'
import { createPanel, frameKey, layerOf, type Panel, type PinnedHit } from './panel'
import {
  addPin,
  formatPins,
  OFF_MESH,
  pinKey,
  pinsFromUrl,
  removePin,
  tooMany,
  type Pin,
} from './pins'
import { nextTime } from './playback'
import ProbeReadout from './ProbeReadout.vue'
import { useSession } from './session'
import TimeBar from './TimeBar.vue'
import TimeCourse from './TimeCourse.vue'
import ToolBar from './ToolBar.vue'
import { tagColour } from '../gpu/style'
import type { CourseSeries, LayerOption, ProbeRow, ViewerStatus } from './types'
import { formatVars, parseVars, selectionOf } from './vars'

const props = defineProps<{
  source: ResultSource
  /** The URL of the slide pyramid (OME-Zarr) to draw under the mesh. */
  slide?: string | undefined
  /** The variables to show, as the URL holds them (`S,protein`); else the first. */
  vars?: string | undefined
  /** The points to pin, as the URL holds them (`x1,y1;x2,y2`, um). */
  pins?: string | undefined
}>()
const emit = defineEmits<{
  status: [status: ViewerStatus]
  error: [message: string]
  /** The user changed the variables shown: as the URL holds them. */
  vars: [vars: string]
  /** The user changed the pinned points: as the URL holds them. */
  pins: [pins: string]
}>()

const source = props.source
const mesh = source.mesh
const meta = shallowRef(source.meta)
const written = ref(source.written())
const unit = timeUnit(source.times)
const loader = new FrameLoader(source)
const locator = new Locator(mesh)
const cellIndex = cellIndexOfTriangles(mesh.element, source.cellElement)

// the variables: fields and cell values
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
/** The keys of the variables shown, a panel each, in their order. */
const selected = ref<string[]>(selectionOf(props.vars, layers.value))
watch(
  () => props.vars,
  (text) => {
    const keys = parseVars(text, layers.value)
    if (keys.length > 0 && keys.join() !== selected.value.join()) selected.value = keys
  },
)
watch(selected, (keys) => {
  emit('vars', formatVars(keys, layers.value))
})
// names the store does not have leave the address as they left the view
if (props.vars !== undefined && formatVars(selected.value, layers.value) !== props.vars) {
  emit('vars', formatVars(selected.value, layers.value))
}

// what the panels share; looping and the edges are the session's (they stay for the next store)
const session = useSession()
const t = ref(0)
const opacity = ref(1)
const edges = toRef(session, 'edges')
// in the store's order (the keys of mesh.tags follow the order their reads finished)
const tagNames = meta.value.tags.map((tag) => tag.name).filter((name) => name in mesh.tags)
/** The tags drawn, in that order, whatever order they were switched on in. */
const tagsShown = computed(() => tagNames.filter((name) => tags.value.includes(name)))
// the outlines of the walls (edge tags) are on at first, the areas off
const tags = ref(meta.value.tags.filter((tag) => tag.dim === 1).map((tag) => tag.name))
const playing = ref(false)
const loop = toRef(session, 'loop')
const speed = ref(2)
const camera = new CameraLink()
/** A load of the store's values failed (cleared by the next which succeeds). */
const frameError = ref('')
/** Looking for new times failed (cleared by the next refresh which succeeds). */
const refreshError = ref('')

// the probe and the pinned points: one for all panels
const hover = shallowRef<[number, number]>()
/** The panel the pointer is over: the others mark the probe's point. */
const hoverPanel = ref<string>()
const hoverHit = computed(() => (hover.value ? locator.find(...hover.value) : undefined))
/** The pinned points, by number: only points of the mesh. */
const points = shallowRef<Pin[]>([])
/** Why a point was not pinned (off the mesh, the most pinned), until the points change. */
const pinNote = ref('')
/** The point whose marker, lines and entry are highlighted (hovered or focused). */
const highlight = ref<number>()
const pinHits = computed<PinnedHit[]>(() =>
  points.value.flatMap((p) => {
    const hit = locator.find(...p.um)
    return hit ? [{ key: pinKey(p), hit }] : []
  }),
)
const onMesh = (um: [number, number]) => locator.find(...um) !== undefined
/**
 * The points of `text` (the URL's or the host's): those the session holds when it holds these,
 * with their numbers (another store, another run), else numbered anew in their order; those on
 * the mesh, at most MAX_PINS. What was dropped goes to `pinNote`.
 */
function pinsOf(text: string | undefined): Pin[] {
  const kept = session.pins
  if (kept && formatPins(kept) === (text ?? '')) {
    const on = kept.filter((p) => onMesh(p.um))
    const off = kept.length - on.length
    pinNote.value =
      off === 0 ? '' : off === 1 ? OFF_MESH : `${String(off)} pinned points are off the mesh.`
    return on
  }
  const { pins, note } = pinsFromUrl(text, onMesh)
  pinNote.value = note
  return pins
}
points.value = pinsOf(props.pins)
// the host's points: shown, not reported back (the host knows them)
watch(
  () => props.pins,
  (text) => {
    if ((text ?? '') !== formatPins(points.value)) points.value = pinsOf(text)
  },
)
watch(
  points,
  (next) => {
    session.pins = next
    if (highlight.value !== undefined && !next.some((p) => p.n === highlight.value)) {
      highlight.value = undefined
    }
  },
  { immediate: true },
)
// points the mesh does not have leave the address as they left the view
if (props.pins !== undefined && formatPins(points.value) !== props.pins) {
  emit('pins', formatPins(points.value))
}

/** The user's points: shown, and reported. */
function commit(next: Pin[]): void {
  say('')
  points.value = next
  emit('pins', formatPins(next))
}

/** `text` in the status of the points: said again when it is said again. */
function say(text: string): void {
  pinNote.value = ''
  if (text) {
    void nextTick(() => {
      pinNote.value = text
    })
  }
}

/** A click on the mesh pins its point, unless it is off the mesh or the most are pinned. */
function pinAt(um: [number, number]): void {
  if (!onMesh(um)) {
    say(OFF_MESH)
    return
  }
  const next = addPin(points.value, um)
  if (next) commit(next)
  else say(tooMany())
}

/** Removes point `n`; all of them without one. */
function unpin(n?: number): void {
  commit(n === undefined ? [] : removePin(points.value, n))
}

/** The loading of the slide's tiles, by panel. */
const slideStates = ref<Record<string, SlideState>>({})
// the panels, one per selected variable: made when it is selected, freed when it is not
const panels = shallowRef<Panel[]>([])
const context = {
  source,
  loader,
  cellIndex,
  written,
  t,
  hoverHit,
  pins: pinHits,
  fail: failFrame,
  loaded: () => {
    frameError.value = ''
  },
  scales: session.scales,
}
watch(
  selected,
  (keys) => {
    const before = new Map(panels.value.map((p) => [p.key, p]))
    const next: Panel[] = []
    for (const key of keys) {
      const layer = layerOf(key)
      if (!layer) continue
      next.push(before.get(key) ?? createPanel(key, layer, context))
      before.delete(key)
    }
    for (const gone of before.values()) gone.dispose()
    // the slide states of the panels which went go with them
    slideStates.value = Object.fromEntries(
      Object.entries(slideStates.value).filter(([key]) => keys.includes(key)),
    )
    panels.value = next
  },
  { immediate: true },
)
const optionOf = (key: string) => layers.value.find((l) => l.key === key)
const labelOf = (key: string) => optionOf(key)?.id ?? ''
const unitsOf = (key: string) => optionOf(key)?.units ?? ''

// the layout of the panels: by their number, and the width of their room
const stage = ref<HTMLDivElement>()
const stageWidth = ref(0)
let stageObserver: ResizeObserver | undefined
onMounted(() => {
  // before the first paint (a ResizeObserver reports before it): no jump of the layout
  stageObserver = new ResizeObserver(([entry]) => {
    if (entry) stageWidth.value = entry.contentRect.width
  })
  if (stage.value) stageObserver.observe(stage.value)
})
const grid = computed(() => panelGrid(panels.value.length, stageWidth.value))
/** The cells of the grid which no panel takes. */
const spare = computed(() => grid.value.cols * grid.value.rows - panels.value.length)

// the slide under the mesh
const slideSource = shallowRef<SlideSource>()
const slideOpening = ref(false)
/** The slide is not shown: it could not be opened, or it is not the result's. */
const slideError = ref('')
const slideOn = ref(true)
const brightness = ref(0)
const contrast = ref(1)
const slideOpacity = ref(1)
const slideDisplay = computed(() => ({
  brightness: brightness.value,
  contrast: contrast.value,
  opacity: slideOpacity.value,
}))
/** The panels share the bytes of the tiles on the GPU: each shows its part of the room. */
const slideCache = computed(() => SLIDE_CACHE_BYTES / Math.max(panels.value.length, 1))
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
      // a tile all panels show loads once
      slideSource.value = shareTiles(opened)
      opacity.value = Math.min(opacity.value, OPACITY_OVER_SLIDE)
    } catch (e) {
      if (mine === slideRequest) slideError.value = message(e)
    } finally {
      if (mine === slideRequest) slideOpening.value = false
    }
  },
  { immediate: true },
)
const slideStateList = computed(() =>
  panels.value.flatMap((p) => {
    const state = slideStates.value[p.key]
    return state ? [state] : []
  }),
)

/** Every panel shows the frame of the time shown. */
const allDrawn = computed(() => panels.value.every((p) => p.drawn === frameKey(p.layer, t.value)))

// playback: one output time after the other, each once every panel shows it; after the last, the
// first again while looping
let timer: ReturnType<typeof setTimeout> | undefined
let lastStep = 0
watch(playing, (on) => {
  for (const p of panels.value) p.stopAhead()
  if (!on) return
  if (t.value >= written.value - 1) t.value = 0
  lastStep = performance.now()
})
watch([playing, allDrawn, speed, t, written, loop], step)

function step(): void {
  clearTimeout(timer)
  timer = undefined
  if (!playing.value) return
  const next = nextTime(t.value, written.value, loop.value)
  if (next === undefined) {
    playing.value = false
    return
  }
  if (!allDrawn.value) return
  // the next frames ahead, so that they are there in time
  const after = nextTime(next, written.value, loop.value)
  for (const p of panels.value) p.prefetch(after === undefined ? [next] : [next, after])
  const wait = Math.max(0, lastStep + 1000 / speed.value - performance.now())
  timer = setTimeout(() => {
    lastStep = performance.now()
    const to = nextTime(t.value, written.value, loop.value)
    if (to === undefined) playing.value = false
    else t.value = to
  }, wait)
}

// a store which is still written: refresh on request, and every few seconds until complete
const REFRESH_MS = 5000
let refreshing: Promise<void> | undefined
let polling: ReturnType<typeof setTimeout> | undefined
let alive = true
const busyLoads = ref(0)
const offBusy = loader.onBusy(() => (busyLoads.value = loader.busy))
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
  stageObserver?.disconnect()
  for (const p of panels.value) p.dispose()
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

function onHover(key: string, um: [number, number] | null): void {
  hover.value = um ?? undefined
  hoverPanel.value = um ? key : undefined
}

function onSlide(key: string, state: SlideState): void {
  slideStates.value = { ...slideStates.value, [key]: state }
}

const status = computed<ViewerStatus>(() => {
  const list = panels.value
  const behind = written.value > 0 && list.some((p) => !p.current)
  const slideBusy =
    slideOpening.value || (slideSource.value && slideStateList.value.some((s) => s.loading > 0))
  return {
    drawn: list.every((p) => p.drawn) ? list.map((p) => p.drawn).join(' ') : '',
    drawnRange: list.every((p) => p.drawnRange) ? list.map((p) => p.drawnRange).join(' ') : '',
    busy:
      busyLoads.value > 0 ||
      list.some((p) => p.frameLoading || p.scanning) ||
      behind ||
      !!slideBusy,
  }
})
watch(
  status,
  (s) => {
    emit('status', s)
  },
  { immediate: true },
)

/** What went wrong, over the canvases: loading values, looking for new times, the slide. */
const stageErrors = computed(() => {
  const tileError = slideSource.value ? slideStateList.value.find((s) => s.error)?.error : undefined
  return [
    ...new Set([
      frameError.value,
      refreshError.value,
      slideError.value,
      tileError ? message(tileError) : '',
    ]),
  ].filter(Boolean)
})

const T = source.times.length
/** After the count of the times: of how many, written to a store or computed in the browser. */
const progressText = computed(() =>
  meta.value.complete
    ? ' times'
    : ` of ${String(T)} times ${source.kind === 'live' ? 'computed' : 'written'}`,
)
/** The time of the frames shown (the first panel's: they show the same). */
const timeShown = computed(() =>
  formatTime(source.times[panels.value[0]?.frame?.t ?? 0] ?? 0, unit),
)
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

/** A panel's canvas in words: the variable, the time, the colormap and its range. */
function describe(p: Panel): string {
  const name = labelOf(p.key)
  if (!p.frame) return `The mesh of ${title.value}`
  const [lo, hi] = p.range
  const u = unitsOf(p.key)
  return (
    `${readable(name)} on the mesh at ${timeShown.value}, ${p.colormap} from ` +
    `${formatQuantity(lo, u)} to ${formatQuantity(hi, u)}`
  )
}

const probeRows = computed<ProbeRow[]>(() =>
  panels.value.map((p) => ({
    key: p.key,
    label: labelOf(p.key),
    units: unitsOf(p.key),
    value: p.probeValue,
  })),
)
const courseSeries = computed<CourseSeries[]>(() =>
  panels.value.map((p) => ({
    key: p.key,
    label: labelOf(p.key),
    units: unitsOf(p.key),
    lines: points.value.map((pin) => ({ n: pin.n, points: p.courses[pinKey(pin)] ?? [] })),
  })),
)
/** The loading of the time courses, while it goes on. */
const courseNote = computed(() => {
  const progress = panels.value.flatMap((p) => (p.courseProgress ? [p.courseProgress] : []))
  if (progress.length === 0) return ''
  const done = progress.reduce((sum, [d]) => sum + d, 0)
  const of = progress.reduce((sum, [, n]) => sum + n, 0)
  return `Loading ${String(done)} of ${String(of)} times…`
})
const swatch = (name: string) => `rgb(${tagColour(name).join(' ')})`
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
      v-model:selected="selected"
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
      :slide-name="slideSource ? shownSlideName(meta, slideSource) : undefined"
      @fit="camera.fit()"
    />
    <div
      ref="stage"
      class="stage"
      :style="{ '--cols': String(grid.cols), '--rows': String(grid.rows) }"
      :class="{ several: panels.length > 1 }"
    >
      <div class="view-panels">
        <div
          v-for="p in panels"
          :key="p.key"
          class="view-panel"
          :data-layer="p.key"
          :data-drawn="p.drawn"
        >
          <MeshView
            :mesh="mesh"
            :values="p.meshValues"
            :colormap="p.colormap"
            :range="p.range"
            :opacity="opacity"
            :edges="edges"
            :tags="tags"
            :pins="points"
            :highlight="highlight"
            :cursor="hoverPanel === p.key ? undefined : hover"
            :camera="camera"
            :description="describe(p)"
            :slide="slideOn ? slideSource : undefined"
            :slide-display="slideDisplay"
            :slide-cache="slideCache"
            @slide="(state) => onSlide(p.key, state)"
            @hover="(um) => onHover(p.key, um)"
            @pin="pinAt"
            @unpin="unpin"
            @highlight="(n) => (highlight = n)"
            @drawn="p.onDrawn"
            @error="(message) => emit('error', message)"
          />
          <span v-if="panels.length > 1" class="view-panel-label" aria-hidden="true"
            >{{ labelOf(p.key)
            }}<template v-if="unitsOf(p.key)"> ({{ displayUnits(unitsOf(p.key)) }})</template></span
          >
        </div>
        <div v-for="k in spare" :key="`spare${String(k)}`" class="view-panel-spare"></div>
      </div>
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
      v-model:loop="loop"
      v-model:speed="speed"
      class="times"
      :times="source.times"
      :written="written"
      :unit="unit"
    />
    <aside class="side">
      <div class="legends">
        <ColorLegend
          v-for="p in panels"
          :key="p.key"
          v-model:colormap="p.colormap"
          v-model:range-mode="p.rangeMode"
          v-model:fixed="p.fixed"
          :range="p.range"
          :label="labelOf(p.key)"
          :units="unitsOf(p.key)"
          :note="p.rangeNote"
        />
        <ul v-if="tagsShown.length" class="tags" aria-label="Outlines">
          <li v-for="name in tagsShown" :key="name">
            <span class="swatch" :style="{ background: swatch(name) }"></span>{{ readable(name) }}
          </li>
        </ul>
      </div>
      <ProbeReadout :rows="probeRows" :um="hover" :time="timeShown" />
      <TimeCourse
        :series="courseSeries"
        :unit="unit"
        :pins="points"
        :highlight="highlight"
        :t="t"
        :time="source.times[t] ?? 0"
        :span="[source.times[0] ?? 0, source.times[Math.max(written - 1, 0)] ?? 0]"
        :note="courseNote"
        :status="pinNote"
        @unpin="unpin"
        @clear="unpin()"
        @highlight="(n) => (highlight = n)"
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

/* the panels in their grid, a line between them */
.view-panels {
  display: grid;
  grid-template-rows: repeat(var(--rows), minmax(0, 1fr));
  grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
  gap: 1px;
  height: 100%;
}

.several .view-panels {
  background: var(--_line);
}

.view-panel {
  position: relative;
  min-width: 0;
  min-height: 0;
  background: var(--_bg-soft);
}

.view-panel-spare {
  background: var(--_bg-soft);
}

/* the variable of a panel, over its top left corner */
.view-panel-label {
  position: absolute;
  top: 8px;
  left: 8px;
  max-width: calc(100% - 32px);
  overflow: hidden;
  padding: 1px 7px;
  border: 1px solid var(--_line);
  border-radius: 5px;
  background: color-mix(in srgb, var(--_bg-card) 88%, transparent);
  color: var(--_fg);
  font-size: var(--_font-size-small);
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
  pointer-events: none;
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

.legends {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  margin: -6px 0 0;
  padding: 0;
  list-style: none;
}

.tags li {
  display: inline-flex;
  gap: 6px;
  align-items: center;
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

  .head {
    flex-wrap: wrap;
    gap: 2px 12px;
  }

  /*
   * proportional to the element's width (its container's), also embedded narrow in a wide page:
   * a row of panels as tall as a panel of its width wants, each at least 240 px alone and 160 px
   * among others
   */
  .stage {
    --row-min: 240px;

    height: calc(var(--rows) * max(var(--row-min), min(72cqw / var(--cols), 60vh)));
  }

  .stage.several {
    --row-min: 160px;
  }

  .side {
    overflow: visible;
    border-top: 1px solid var(--_line);
    border-left: 0;
  }
}
</style>
