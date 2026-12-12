<!--
  The viewer: `<voxstrata-viewer result="<url>" slide="<url>" vars="S,P" pins="x,y;x,y" slice="z:150"
  time="960" view="3d">` (element.ts), and the app's page (main.ts, with `?result=`, `?slide=`,
  `?vars=`, `?pins=`, `?slice=`, `?time=` and those of the 3D view, `?view=`, `?mode=`, `?cam=`,
  `?clip=`, `?side=`, `?iso=` and its vessel trees `?trees=`, `?vop=`, `?wtrees=`, and of the
  perfusion, `?plines=`, `?arrows=` and `?aop=`). It opens the store at `result` by what it is
  (openResult) and shows a result/4 store or a result/5 store of the voxel engine (its atlas on the
  GPU of `budget` MiB), a 3D one on its slice or in 3D; without one, or when it cannot be opened,
  it asks for a store's URL or its local folder. With `live="<url>"` it runs the
  lobule demo of the bundle at that URL instead (the 2D lobule, or a 3D slab with
  `scene="slab3d"` or `"slab3d150"`) and shows its frames as they are computed (LiveViewer.vue,
  the live page docs/demo/lobule). The variables shown, the pinned points, the slice, the time, the
  3D view and the session's choices (looping, edges, each variable's colormap and range mode) stay
  as stores open and runs start.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, provide, reactive, ref, shallowRef, useHost, watch } from 'vue'
import type { LiveRun } from './live/run'
import { openResult } from './source/open'
import type { ResultSource, StoreLocation } from './source/types'
import LiveViewer from './ui/LiveViewer.vue'
import ResultViewer from './ui/ResultViewer.vue'
import { createSession, SESSION } from './ui/session'
import type { ViewerStatus } from './ui/types'

const props = defineProps<{
  /** The URL of a store (`result.zarr`), relative to the page. */
  result?: string
  /** The URL of the slide pyramid (OME-Zarr) under a result of a slide scene. */
  slide?: string
  /** The GPU atlas's budget of a voxel store's panels, MiB (`512`); else 256. */
  budget?: string
  /** The variables shown, a panel each (`S,protein`); else the first. */
  vars?: string
  /** The pinned points, um (`x1,y1;x2,y2`; `x1,y1,z1;...` in 3D). */
  pins?: string
  /** The slice of a 3D result (`z:150`, um); else z at mid-height. */
  slice?: string
  /** The time shown, s (`960`): the nearest output time; else the first. */
  time?: string
  /** The view of a 3D result: `3d`, else the 2D slice. */
  view?: string
  /** The mode of the 3D view: `cutaway` or `iso`. */
  mode?: string
  /**
   * The camera of the 3D view (`tx,ty,tz,yaw,pitch,distance`, um and degrees); else the default.
   */
  cam?: string
  /** The clip of the 3D view by the slice's plane: `on` (else) or `off`. */
  clip?: string
  /** The side of the plane the clip of the 3D view keeps: `below` (else) or `above`. */
  side?: string
  /** The levels of the iso-surfaces of the 3D view's panels (iso.ts: `1.5,,off;,,`). */
  iso?: string
  /** The perfusion: the pressure lines (`1`: on), the flow arrows (`1`), their opacity (0 to 1). */
  plines?: string
  arrows?: string
  aop?: string
  /** The vessel trees shown in the 3D view (`A,V`; `none`), and their opacity (`0.5`). */
  trees?: string
  vop?: string
  wtrees?: string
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
  /** The user chose the view, the mode of the 3D view, its clip or its side, or moved its
   * camera: as `view`, `mode`, `clip`, `side` and `cam` take them. */
  view: [view: string]
  mode: [mode: string]
  cam: [cam: string]
  clip: [clip: string]
  side: [side: string]
  /** The user set the levels of the iso-surfaces, as `iso` takes them. */
  iso: [iso: string]
  /** The user switched the pressure lines or the flow arrows, or set the arrows' opacity. */
  plines: [plines: string]
  arrows: [arrows: string]
  aop: [aop: string]
  /** The user chose the vessel trees shown or their opacity, as `trees` and `vop` take them. */
  trees: [trees: string]
  vop: [vop: string]
  wtrees: [wtrees: string]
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

/**
 * The 3D view now: kept when another store opens (a 2D one has none), but for its camera, which
 * is of its mesh, and its iso levels, which are of its values.
 */
const view = ref(props.view)
const mode = ref(props.mode)
const cam = ref(props.cam)
const clip = ref(props.clip)
const side = ref(props.side)
const iso = ref(props.iso)
watch(
  () => props.view,
  (next) => (view.value = next),
)
watch(
  () => props.mode,
  (next) => (mode.value = next),
)
watch(
  () => props.clip,
  (next) => (clip.value = next),
)
watch(
  () => props.side,
  (next) => (side.value = next),
)
function onView(next: string): void {
  view.value = next
  emit('view', next)
}
function onMode(next: string): void {
  mode.value = next
  emit('mode', next)
}
function onCam(next: string): void {
  cam.value = next
  emit('cam', next)
}
function onClip(next: string): void {
  clip.value = next
  emit('clip', next)
}
function onSide(next: string): void {
  side.value = next
  emit('side', next)
}
function onIso(next: string): void {
  iso.value = next
  emit('iso', next)
}
/**
 * The perfusion drawn and the vessel trees shown (flow-view.ts, vessels.ts): kept as stores open
 * and runs start, each as its attribute and its event take it.
 */
const KEPT = ['plines', 'arrows', 'aop', 'trees', 'vop', 'wtrees'] as const
type Kept = (typeof KEPT)[number]
const kept = reactive<Record<Kept, string | undefined>>(
  Object.fromEntries(KEPT.map((name) => [name, props[name]])) as Record<Kept, string | undefined>,
)
for (const name of KEPT) {
  watch(
    () => props[name],
    (next) => (kept[name] = next),
  )
}
/** The handlers of the viewers' events of `kept`: each kept, and told the page. */
const keep = Object.fromEntries(
  KEPT.map((name) => [
    name,
    (next: string) => {
      kept[name] = next
      ;(emit as (event: Kept, value: string) => void)(name, next)
    },
  ]),
)

const url = ref(props.result ?? '')
/** The local folder opened from the form, which has no URL: open instead of `url` while set. */
const folder = shallowRef<FileSystemDirectoryHandle>()
/** The text of the form's URL field. */
const typed = ref(props.result ?? '')
/** One more on every opening, also of the same URL again (a retry): what the viewer is keyed by. */
const generation = ref(0)
/** What is of a store's mesh or values: the camera and the iso levels. */
type Own = 'cam' | 'iso'
const own: Record<Own, typeof cam> = { cam, iso }
/**
 * What of it the host gave in this task: what comes with another store (the attributes set
 * together, which the element hands over one after the other) is that store's.
 */
const given = new Set<Own>()
/** What of it was forgotten in this task, and the host is to be told once the task is done. */
const forgotten = new Set<Own>()
for (const name of ['cam', 'iso'] as const) {
  watch(
    () => props[name],
    (next) => {
      own[name].value = next
      given.add(name)
      // what comes after its store is that store's: nothing forgotten to tell
      forgotten.delete(name)
      setTimeout(() => {
        given.delete(name)
      })
    },
  )
}
watch(
  () => props.result,
  (next) => {
    if ((next ?? '') !== url.value || folder.value) forgetOwn()
    url.value = next ?? ''
    folder.value = undefined
    typed.value = next ?? ''
    generation.value++
  },
)

/**
 * Another store: its mesh and values are others, the camera and the iso levels of the last one
 * are not its (but for what the host gave with it). The host is told at the end of the task,
 * unless its own came with the store meanwhile.
 */
function forgetOwn(): void {
  for (const name of ['cam', 'iso'] as const) {
    if (!own[name].value || given.has(name)) continue
    own[name].value = undefined
    forgotten.add(name)
    queueMicrotask(() => {
      if (forgotten.has(name)) {
        if (name === 'cam') emit('cam', '')
        else emit('iso', '')
      }
      forgotten.delete(name)
    })
  }
}

/**
 * What the viewer is keyed by: the opening, and of a voxel store the budget of its atlas, which
 * the GPU's atlas is made with: another budget makes the viewer again on the store opened, at the
 * view the attributes say.
 */
const viewerKey = computed(() =>
  source.value?.kind === 'voxel'
    ? `${String(generation.value)}/${props.budget ?? ''}`
    : String(generation.value),
)

type Phase = 'empty' | 'opening' | 'ready' | 'error'
const phase = ref<Phase>('empty')
const source = shallowRef<ResultSource>()
const error = ref('')
const status = ref<ViewerStatus>({
  drawn: '',
  drawnRange: '',
  drawnSlice: '',
  drawnScale: '',
  busy: false,
})

watch(
  generation,
  async (mine) => {
    const next: StoreLocation | undefined = folder.value ?? (url.value || undefined)
    source.value = undefined
    error.value = ''
    status.value = { drawn: '', drawnRange: '', drawnSlice: '', drawnScale: '', busy: false }
    if (!next) {
      phase.value = 'empty'
      return
    }
    phase.value = 'opening'
    // the start of the store's opening, which the first picture's gate counts from
    performance.mark('voxstrata:open')
    try {
      const opened = await openResult(next)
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

// a voxel store's probe reads through workers of its own: they end with the store shown
watch(source, (_, before) => {
  if (before?.kind === 'voxel') before.close()
})
onBeforeUnmount(() => {
  if (source.value?.kind === 'voxel') source.value.close()
})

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
  if (next !== url.value || folder.value) forgetOwn()
  url.value = next
  folder.value = undefined
  generation.value++
  emit('open', next)
}

/** The browser's folder picker (File System Access: Chrome and Edge), where it has one. */
const pickFolder = (
  globalThis as { showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle> }
).showDirectoryPicker?.bind(globalThis)
/** Opens a store from a local folder: one of many gigabytes, without a server. */
async function openFolder(): Promise<void> {
  if (!pickFolder) return
  let picked: FileSystemDirectoryHandle
  try {
    picked = await pickFolder()
  } catch (e) {
    // the picker closed without a folder
    if (e instanceof Error && e.name === 'AbortError') return
    fail(e instanceof Error ? e.message : String(e))
    return
  }
  forgetOwn()
  folder.value = picked
  generation.value++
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
    :data-drawn-scale="status.drawnScale"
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
      :view="view"
      :mode="mode"
      :cam="cam"
      :clip="clip"
      :side="side"
      :iso="iso"
      v-bind="kept"
      @scene="(next) => emit('scene', next)"
      @vars="onVars"
      @pins="onPins"
      @slice="onSlice"
      @view="onView"
      @mode="onMode"
      @cam="onCam"
      @clip="onClip"
      @side="onSide"
      @iso="onIso"
      v-on="keep"
      @status="(s) => (status = s)"
      @run="exposeRun"
    />
    <ResultViewer
      v-else-if="source"
      :key="viewerKey"
      :source="source"
      :budget="props.budget"
      :slide="props.slide"
      :vars="vars"
      :pins="pins"
      :slice="slice"
      :time="time"
      :view="view"
      :mode="mode"
      :cam="cam"
      :clip="clip"
      :side="side"
      :iso="iso"
      v-bind="kept"
      @vars="onVars"
      @pins="onPins"
      @slice="onSlice"
      @time="onTime"
      @view="onView"
      @mode="onMode"
      @cam="onCam"
      @clip="onClip"
      @side="onSide"
      @iso="onIso"
      v-on="keep"
      @status="(s) => (status = s)"
      @error="fail"
    />
    <div v-else class="empty">
      <h1>voxstrata viewer</h1>
      <p v-if="phase === 'opening'" class="soft">Opening {{ folder?.name ?? url }}…</p>
      <p v-else-if="phase === 'error'" class="message" role="alert">{{ error }}</p>
      <p v-else class="soft">
        Open a result of voxstrata run: the URL of its result.zarr{{
          pickFolder ? ', or its folder' : ''
        }}.
      </p>
      <form v-if="phase !== 'opening'" class="open" @submit.prevent="submit">
        <input
          v-model="typed"
          class="input"
          type="url"
          placeholder="https://…/result.zarr"
          aria-label="Result URL"
        />
        <button type="submit" class="button">Open</button>
        <button v-if="pickFolder" type="button" class="button" @click="openFolder">
          Open folder
        </button>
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

@container voxstrata-viewer (max-width: 719px) {
  .viewer {
    height: auto;
    min-height: 0;
  }
}

/* the live panel above the viewer: the page scrolls */
@container voxstrata-viewer (max-width: 1099px) {
  .viewer.live {
    height: auto;
    min-height: 0;
  }
}
</style>
