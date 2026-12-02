<!--
  The viewer: `<slidesim-viewer result="<url>" slide="<url>" vars="S,P" pins="x,y;x,y"
  slice="z:150" time="960">` (element.ts), and the app's page (main.ts, with `?result=`,
  `?slide=`, `?vars=`, `?pins=`, `?slice=` and `?time=`). It opens the result/2 store at `result`
  and shows it, a 3D store on its slice; without one, or when it cannot be opened, it asks for a
  store's URL. With `live="<url>"` it runs the lobule demo of the bundle at that URL instead (the
  2D lobule, or a 3D slab with `scene="slab3d"` or `"slab3d150"`) and shows its frames as they are computed
  (LiveViewer.vue, the live page docs/demo/lobule). The variables shown, the pinned points, the
  slice, the time and the session's choices (looping, edges, each variable's colormap and range
  mode) stay as stores open and runs start.
-->
<script setup lang="ts">
import { computed, provide, ref, shallowRef, useHost, watch } from 'vue'
import type { LiveRun } from './live/run'
import type { ResultSource } from './source/types'
import { openZarrResult } from './source/zarr'
import LiveViewer from './ui/LiveViewer.vue'
import ResultViewer from './ui/ResultViewer.vue'
import { createSession, SESSION } from './ui/session'
import type { ViewerStatus } from './ui/types'

const props = defineProps<{
  /** The URL of a result/2 store (`result.zarr`), relative to the page. */
  result?: string
  /** The URL of the slide pyramid (OME-Zarr) under a result of a slide scene. */
  slide?: string
  /** The variables shown, a panel each (`S,protein`); else the first. */
  vars?: string
  /** The pinned points, um (`x1,y1;x2,y2`; `x1,y1,z1;...` in 3D). */
  pins?: string
  /** The slice of a 3D result (`z:150`, um); else z at mid-height. */
  slice?: string
  /** The time shown, s (`900`): the nearest output time; else the first. */
  time?: string
  /** `light` or `dark`: the scheme by name; otherwise the page's. */
  theme?: string
  /** The URL of the live bundle of the lobule demo (`./` on its page): live mode. */
  live?: string
  /** Live mode: the kernel workers at first, else the machine's cores but one. */
  workers?: string
  /** Live mode: the scene of the demo, `slab3d` or `slab3d150` (a 3D slab); else the 2D lobule. */
  scene?: string
}>()

const host = useHost() as (HTMLElement & { liveRun?: LiveRun }) | null
/** The live run, on the element for the tests and a curious reader. */
function exposeRun(run: LiveRun): void {
  if (host) host.liveRun = run
}

const emit = defineEmits<{
  /** A store was opened from the viewer's own form: its URL. */
  open: [url: string]
  /** The user changed the variables shown: as `vars` takes them. */
  vars: [vars: string]
  /** The user changed the pinned points: as `pins` takes them. */
  pins: [pins: string]
  /** The user moved the slice: as `slice` takes it. */
  slice: [slice: string]
  /** The user moved the time: as `time` takes it. */
  time: [time: string]
  /** Live mode: the user chose another scene, as `scene` takes it (empty: the 2D lobule). */
  scene: [scene: string]
}>()

// looping, the edges and each variable's colormap and range mode, kept as stores open and runs
// start
provide(SESSION, createSession())

/** The variables shown now: kept when another store opens, or another run starts. */
const vars = ref(props.vars)
watch(
  () => props.vars,
  (next) => (vars.value = next),
)
function onVars(next: string): void {
  vars.value = next
  emit('vars', next)
}

/** The pinned points now: kept when another store opens, or another run starts. */
const pins = ref(props.pins)
watch(
  () => props.pins,
  (next) => (pins.value = next),
)
function onPins(next: string): void {
  pins.value = next
  emit('pins', next)
}

/** The slice now: kept when another store opens (clamped to its mesh). */
const slice = ref(props.slice)
watch(
  () => props.slice,
  (next) => (slice.value = next),
)
function onSlice(next: string): void {
  slice.value = next
  emit('slice', next)
}

/** The time now, s: kept when another store opens (snapped to its output times). */
const time = ref(props.time)
watch(
  () => props.time,
  (next) => (time.value = next),
)
function onTime(next: string): void {
  time.value = next
  emit('time', next)
}

const url = ref(props.result ?? '')
/** The text of the form's URL field. */
const typed = ref(props.result ?? '')
/** One more on every opening, also of the same URL again (a retry): what the viewer is keyed by. */
const generation = ref(0)
watch(
  () => props.result,
  (next) => {
    url.value = next ?? ''
    typed.value = next ?? ''
    generation.value++
  },
)

type Phase = 'empty' | 'opening' | 'ready' | 'error'
const phase = ref<Phase>('empty')
const source = shallowRef<ResultSource>()
const error = ref('')
const status = ref<ViewerStatus>({ drawn: '', drawnRange: '', drawnSlice: '', busy: false })

watch(
  generation,
  async (mine) => {
    const next = url.value
    source.value = undefined
    error.value = ''
    status.value = { drawn: '', drawnRange: '', drawnSlice: '', busy: false }
    if (!next) {
      phase.value = 'empty'
      return
    }
    phase.value = 'opening'
    try {
      const opened = await openZarrResult(next)
      if (mine !== generation.value) return
      source.value = opened
      phase.value = 'ready'
    } catch (e) {
      if (mine !== generation.value) return
      fail(e instanceof Error ? e.message : String(e))
    }
  },
  { immediate: true },
)

/** A message as a sentence: the sources write theirs to be quoted after a colon. */
function sentence(message: string): string {
  const text = message.charAt(0).toUpperCase() + message.slice(1)
  return /[.!?]$/.test(text) ? text : `${text}.`
}

function fail(message: string): void {
  error.value = sentence(message)
  phase.value = 'error'
  source.value = undefined
}

/** Opens the URL of the form: again, if it is the one open or failed. */
function submit(): void {
  const next = typed.value.trim()
  if (!next) return
  url.value = next
  generation.value++
  emit('open', next)
}

const busy = computed(() => (status.value.busy || phase.value === 'opening' ? 'true' : 'false'))
const isLive = props.live !== undefined
const state = computed(() => (isLive ? 'live' : phase.value))
</script>

<template>
  <div
    class="viewer"
    :class="{ live: isLive }"
    :data-state="state"
    :data-drawn="status.drawn"
    :data-drawn-range="status.drawnRange"
    :data-drawn-slice="status.drawnSlice"
    :data-busy="busy"
  >
    <LiveViewer
      v-if="isLive"
      :base="props.live ?? ''"
      :workers="props.workers"
      :scene="props.scene"
      :vars="vars"
      :pins="pins"
      :slice="slice"
      @scene="(next) => emit('scene', next)"
      @vars="onVars"
      @pins="onPins"
      @slice="onSlice"
      @status="(s) => (status = s)"
      @run="exposeRun"
    />
    <ResultViewer
      v-else-if="source"
      :key="generation"
      :source="source"
      :slide="props.slide"
      :vars="vars"
      :pins="pins"
      :slice="slice"
      :time="time"
      @vars="onVars"
      @pins="onPins"
      @slice="onSlice"
      @time="onTime"
      @status="(s) => (status = s)"
      @error="fail"
    />
    <div v-else class="empty">
      <h1>slidesim viewer</h1>
      <p v-if="phase === 'opening'" class="soft">Opening {{ url }}…</p>
      <p v-else-if="phase === 'error'" class="message" role="alert">{{ error }}</p>
      <p v-else class="soft">Open a result of slidesim run: the URL of its result.zarr.</p>
      <form v-if="phase !== 'opening'" class="open" @submit.prevent="submit">
        <input
          v-model="typed"
          class="input"
          type="url"
          placeholder="https://…/result.zarr"
          aria-label="Result URL"
        />
        <button type="submit" class="button">Open</button>
      </form>
    </div>
  </div>
</template>

<style src="./theme.css"></style>
<style src="./ui/controls.css"></style>

<style scoped>
.viewer {
  box-sizing: border-box;
  height: 100%;
  min-height: 520px;
  background: var(--_bg);
  color: var(--_fg);
  font-family: var(--_font);
  font-size: var(--_font-size);
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}

.empty {
  display: flex;
  flex-direction: column;
  gap: 10px;
  box-sizing: border-box;
  max-width: 560px;
  margin: 0 auto;
  padding: 48px 16px;
}

.empty h1 {
  margin: 0;
  font-size: 18px;
  font-weight: 600;
}

.empty p {
  margin: 0;
  overflow-wrap: anywhere;
}

.soft {
  color: var(--_fg-soft);
}

.message {
  color: var(--_error);
}

.open {
  display: flex;
  gap: 8px;
}

.open .input {
  flex: 1 1 auto;
  min-width: 0;
}

@container slidesim-viewer (max-width: 719px) {
  .viewer {
    height: auto;
    min-height: 0;
  }
}

/* the live panel above the viewer: the page scrolls */
@container slidesim-viewer (max-width: 1099px) {
  .viewer.live {
    height: auto;
    min-height: 0;
  }
}
</style>
