<!--
  The viewer in live mode: the live panel beside the viewer of the newest run which reached its
  mesh (its frames appear as they are computed, the time bar covering those so far; a 3D slab on
  its slice or in the 3D view). Before the first run, and after one which failed without a mesh,
  the viewer's place says what is going on. The runs, the simulation worker and the isolation are
  those of `useLiveRuns` (live/run.ts).
-->
<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import { useLiveRuns, type LiveRun } from '../live/run'
import { isSlab, sceneOf, type SceneId } from '../live/study'
import LivePanel from './LivePanel.vue'
import ResultViewer from './ResultViewer.vue'
import type { ViewerStatus } from './types'

const props = defineProps<{
  /** The URL of the live bundle (worker.mjs, voxstrata.mjs, the modules), relative to the page. */
  base: string
  /** The kernel workers at first (`?workers=N`): a count, else the machine's cores but one. */
  workers?: string | undefined
  /** The scene at first (`?scene=slab3d`, `slab3d150`): a 3D slab; else the 2D lobule. */
  scene?: string | undefined
  /** The variables shown (`S,P`): the viewer of each run starts with them. */
  vars?: string | undefined
  /** The pinned points (`x1,y1;x2,y2`): the viewer of each run starts with them. */
  pins?: string | undefined
  /** The slice of a 3D run (`z:37.5`): the viewer of each run starts on it. */
  slice?: string | undefined
  /** The view of a 3D run (`3d`, else the 2D slice), its mode, camera, clip and side kept. */
  view?: string | undefined
  mode?: string | undefined
  cam?: string | undefined
  clip?: string | undefined
  side?: string | undefined
  /** The levels of the iso-surfaces of the 3D view's panels (iso.ts). */
  iso?: string | undefined
  /**
   * The perfusion drawn (flow-view.ts: the pressure lines, the flow arrows, their opacity) and the
   * vessel trees shown (vessels.ts), as the URL holds them.
   */
  plines?: string | undefined
  arrows?: string | undefined
  aop?: string | undefined
  trees?: string | undefined
  vop?: string | undefined
  wtrees?: string | undefined
}>()
const emit = defineEmits<{
  status: [status: ViewerStatus]
  run: [run: LiveRun]
  /** The user changed the variables shown. */
  vars: [vars: string]
  /** The user changed the pinned points. */
  pins: [pins: string]
  /** The user moved the slice of a 3D run. */
  slice: [slice: string]
  /**
   * The user chose the view of a 3D run, its mode, clip or side, or moved its camera (empty: the
   * default view; also when another scene is chosen, whose mesh is another).
   */
  view: [view: string]
  mode: [mode: string]
  cam: [cam: string]
  clip: [clip: string]
  side: [side: string]
  iso: [iso: string]
  /** The user switched the pressure lines or the flow arrows, or set the arrows' opacity. */
  plines: [plines: string]
  arrows: [arrows: string]
  aop: [aop: string]
  /** The user chose the vessel trees shown, their opacity or the whole trees. */
  trees: [trees: string]
  vop: [vop: string]
  wtrees: [wtrees: string]
  /** The user chose another scene: as `?scene=` takes it, empty for the 2D lobule. */
  scene: [scene: string]
}>()

const base = new URL(props.base || './', document.baseURI)
const requested = /^\d+$/.test(props.workers ?? '') ? Number(props.workers) : null
// `?coi=0` skips the isolation: coi.js reads the same parameter of the page's URL
const skip = new URLSearchParams(location.search).get('coi') === '0'
const runs = useLiveRuns(base, requested, skip)
const { state, source } = runs
emit('run', runs.liveRun)

/** One more for each source shown: the viewer is made anew for it. */
const generation = ref(0)
/** What the viewer of the run could not do (no WebGPU): the run goes on. */
const viewError = ref('')
watch(source, () => {
  generation.value++
  viewError.value = ''
  emit('status', { drawn: '', drawnRange: '', drawnSlice: '', drawnScale: '', busy: false })
})

/** The scene of the panel: that of the next run; follows the element's `scene`. */
const scene = ref<SceneId>(sceneOf(props.scene))
watch(
  () => props.scene,
  (next) => (scene.value = sceneOf(next)),
)
function chooseScene(next: SceneId): void {
  if (next !== scene.value && props.cam) emit('cam', '')
  scene.value = next
  emit('scene', isSlab(next) ? next : '')
}

onBeforeUnmount(() => {
  runs.dispose()
})
</script>

<template>
  <div class="live">
    <aside class="panel" aria-label="Lobule demo">
      <LivePanel
        :state="state"
        :scene="scene"
        @scene="chooseScene"
        @run="(request) => runs.start(request)"
        @stop="runs.stop()"
        @plan="(cores) => runs.plan(cores)"
      />
    </aside>
    <div class="result">
      <ResultViewer
        v-if="source && !viewError"
        :key="generation"
        :source="source"
        :vars="vars"
        :pins="pins"
        :slice="slice"
        :view="view"
        :mode="mode"
        :cam="cam"
        :clip="clip"
        :side="side"
        :iso="iso"
        :plines="plines"
        :arrows="arrows"
        :aop="aop"
        :trees="trees"
        :vop="vop"
        :wtrees="wtrees"
        @vars="(v) => emit('vars', v)"
        @pins="(p) => emit('pins', p)"
        @slice="(s) => emit('slice', s)"
        @view="(v) => emit('view', v)"
        @mode="(m) => emit('mode', m)"
        @cam="(c) => emit('cam', c)"
        @clip="(c) => emit('clip', c)"
        @side="(s) => emit('side', s)"
        @iso="(s) => emit('iso', s)"
        @plines="(s) => emit('plines', s)"
        @arrows="(s) => emit('arrows', s)"
        @aop="(s) => emit('aop', s)"
        @trees="(s) => emit('trees', s)"
        @vop="(s) => emit('vop', s)"
        @wtrees="(s) => emit('wtrees', s)"
        @status="(s) => emit('status', s)"
        @error="(message) => (viewError = message)"
      />
      <div v-else class="result-empty">
        <p
          class="result-note"
          :class="{ error: viewError }"
          :role="viewError ? 'alert' : undefined"
        >
          {{ viewError || state.note }}
        </p>
      </div>
    </div>
  </div>
</template>

<style scoped>
.live {
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  height: 100%;
  min-height: 0;
}

.panel {
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  border-right: 1px solid var(--_line);
}

/* the viewer's layouts follow its own width, not the element's */
.result {
  min-width: 0;
  min-height: 0;
  container-type: inline-size;
}

.result-empty {
  display: flex;
  box-sizing: border-box;
  align-items: center;
  justify-content: center;
  height: 100%;
  padding: 24px;
  background: var(--_bg-soft);
}

.result-note {
  max-width: 420px;
  margin: 0;
  color: var(--_fg-soft);
  text-align: center;
  overflow-wrap: anywhere;
}

.result-note.error {
  color: var(--_error);
}

/* below the width of panel and viewer side by side: the panel above the viewer (the element's
   width: `.result` is a container itself) */
@container voxstrata-viewer (max-width: 1099px) {
  .live {
    grid-template-columns: minmax(0, 1fr);
    height: auto;
  }

  .panel {
    overflow: visible;
    border-right: 0;
    border-bottom: 1px solid var(--_line);
  }

  .result {
    height: 100vh;
    height: 100dvh;
  }

  .result:has(.result-empty) {
    height: auto;
  }

  .result-empty {
    height: min(72cqw, 60vh);
    min-height: 240px;
  }
}

@container voxstrata-viewer (max-width: 719px) {
  .result {
    height: auto;
  }
}
</style>
