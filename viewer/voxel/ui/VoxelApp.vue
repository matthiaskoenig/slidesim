<script setup lang="ts">
// The voxel viewer: result/3 stores of the voxel engine, opened from a URL or a local folder, shown
// in panels (an image each, as a volume or a slice) that share the time, the camera and the
// slices, with the time courses of the first store beside them. The engine (render/engine.ts)
// streams the bricks each panel wants; this component keeps the view state and the frame loop.
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { defaultOrbit, orbitBy, zoomBy, type Vec3 } from '../../src/gpu3d/orbit'
import { gridBox, VELOCITY_IMAGES, VoxelEngine, type PanelView } from '../render/engine'
import { imageOf, type VoxelMeta } from '../store/meta'
import type { VoxelTotals } from '../store/open'
import { planeAxes } from '../gpu/plane'
import { displayUnits } from '../../src/ui/format'
import { defaultRange, formatNumber, levelsIn, type RangeChoice } from './ranges'
import {
  decodeState,
  type PanelState,
  type PanelViewMode,
  type ViewState,
  type Zoom,
} from './state'
import AboutRun from './AboutRun.vue'
import VoxelPanel from './VoxelPanel.vue'

const props = defineProps<{
  /** The stores' URLs, comma separated. */
  store?: string
  /** The GPU atlas's budget, MiB (default 256). */
  budget?: string
  /** The view state, JSON (`ViewState`). */
  v?: string
}>()

const emit = defineEmits<{ state: [text: string] }>()

const engine = shallowRef<VoxelEngine>()
const metas = shallowRef<VoxelMeta[]>([])
const error = ref('')
const state = reactive<ViewState>(decodeState(props.v))
const levels = ref<(number | undefined)[]>([])
const probes = ref<string[]>([])
/** What the engine says of each panel's layers (a cut iso-surface). */
const notes = ref<string[]>([])
/** The vessel pieces of each store, by its index (not known yet: undefined). */
const vesselPieces = ref<(number | undefined)[]>([])
const totals = shallowRef<VoxelTotals>()
const series = ref('')
const playing = ref(false)
/** The About panel is open. */
const about = ref(false)
const url = ref('')
let raf = 0
let ids: number[] = []
let nextId = 0
let timer: ReturnType<typeof setInterval> | undefined

const times = computed(() => metas.value[0]?.times ?? [])
const timeLabel = computed(() => `${formatNumber(times.value[state.time] ?? 0)} s`)
const storeNames = computed(() => state.stores.map((s) => s.split('/').filter(Boolean).at(-1) ?? s))
/**
 * The open stores with their names, for the About panel: the engine's stores, `metas` and
 * `state.stores` grow together (openStores), one entry per store opened.
 */
const aboutStores = computed(() =>
  metas.value.flatMap((_, i) => {
    const store = engine.value?.stores[i]
    const name = storeNames.value[i]
    return store && name !== undefined ? [{ store, name }] : []
  }),
)

function sameGrid(a: VoxelMeta | undefined, b: VoxelMeta | undefined): boolean {
  if (!a || !b) return true
  return JSON.stringify(a.grid) === JSON.stringify(b.grid)
}

function rangeOf(panel: PanelState): RangeChoice {
  if (panel.range) return panel.range
  const m = metas.value[panel.store]
  return m ? defaultRange(m, panel.image) : { range: [0, 1], log: false }
}

function viewOf(panel: PanelState): PanelView {
  const r = rangeOf(panel)
  const zoom = zoomOf(panel.axis)
  return {
    store: panel.store,
    image: panel.image,
    time: state.time,
    view: panel.view,
    axis: panel.axis,
    slicePos: state.slice[panel.axis],
    // the camera of a 3D view only: a slice is not drawn again while the camera turns
    ...(state.orbit && panel.view !== 'slice' ? { orbit: state.orbit } : {}),
    ...(zoom && panel.view === 'slice' ? { zoom } : {}),
    range: r.range,
    log: r.log,
    colormap: panel.colormap,
    opacity: 0.05,
    ...(panel.view === 'slice' && panel.lines ? linesOf(panel, panel.lines) : {}),
    ...flowOf(panel),
    ...clipOf(panel),
    ...(panel.view === 'iso' ? { iso: { levels: panel.iso ?? levelsIn(r, ISO_LEVELS) } } : {}),
    ...vesselsOf(panel),
  }
}

/** How a volume or iso panel draws the vessels: as tubes coloured by their lumen by default. */
function vesselsOf(panel: PanelState): Pick<PanelView, 'vessels'> {
  const style = panel.vessels ?? 'tubes'
  if (panel.view === 'slice' || style === 'none') return {}
  return { vessels: { style, colour: panel.vesselColour ?? 'lumen' } }
}

/** The pressure lines' levels: evenly inside the default range of their image. */
const LINE_LEVELS = 12
/** The iso-surfaces of an iso view without levels of its own. */
const ISO_LEVELS = 3

/** Whether store `i` holds the tissue's velocity (velocity_x, velocity_y and velocity_z). */
function hasVelocity(i: number): boolean {
  const m = metas.value[i]
  return m !== undefined && VELOCITY_IMAGES.every((name) => imageOf(m, name) !== undefined)
}

/**
 * The flow of `panel` where it asks for it and its store has a velocity: the speed's range from
 * the components' ranges (the largest speed they allow, down three decades), drawn log.
 */
function flowOf(panel: PanelState): Pick<PanelView, 'flow'> {
  const flow = panel.flow
  const m = metas.value[panel.store]
  if (!flow || !(flow.lines || flow.arrows) || !m || !hasVelocity(panel.store)) return {}
  const most = VELOCITY_IMAGES.map((name) => {
    const r = defaultRange(m, name).range
    return Math.max(Math.abs(r[0]), Math.abs(r[1]))
  })
  const hi = Math.hypot(...most) || 1
  return {
    flow: {
      lines: flow.lines === true,
      arrows: flow.arrows === true && panel.view === 'slice',
      range: [hi * 1e-3, hi],
    },
  }
}

/** The cutaway of a volume or iso panel: the grid's box from the slice plane along its axis on. */
function clipOf(panel: PanelState): Pick<PanelView, 'clip'> {
  const m = metas.value[panel.store]
  if (!panel.cut || panel.view === 'slice' || !m) return {}
  const box = gridBox(m)
  const min = [...box.min] as Vec3
  min[panel.axis] = Math.max(min[panel.axis], state.slice[panel.axis])
  return { clip: { min, max: [...box.max] as Vec3 } }
}

function linesOf(panel: PanelState, image: string): Pick<PanelView, 'lines'> {
  const m = metas.value[panel.store]
  if (!m || !imageOf(m, image)) return {}
  return { lines: { image, levels: levelsIn(defaultRange(m, image), LINE_LEVELS) } }
}

/** The slice view's zoom along `axis`, its own per axis. */
function zoomOf(axis: 0 | 1 | 2): Zoom | undefined {
  return state.zooms?.[String(axis) as '0' | '1' | '2']
}

function setZoom(axis: 0 | 1 | 2, zoom: Zoom): void {
  state.zooms = { ...(state.zooms ?? {}), [String(axis)]: zoom }
}

/** The canvas size of panel `i` in device px, as the engine fits a slice view to it. */
function panelSize(i: number): [number, number] {
  return engine.value?.canvasSize(ids[i] ?? -1) ?? [400, 300]
}

function defaultPanel(store: number): PanelState | undefined {
  const m = metas.value[store]
  const image = m?.fields[0]?.name ?? m?.properties[0]?.name
  return image ? { store, image, view: 'volume', axis: 2, colormap: 'viridis' } : undefined
}

function centreSlices(): void {
  const m = metas.value[0]
  if (!m) return
  const box = gridBox(m)
  if (state.slice.every((s) => s === 0)) {
    state.slice = [0, 1, 2].map((a) => ((box.min[a] ?? 0) + (box.max[a] ?? 0)) / 2) as Vec3
  }
}

/**
 * Opens `sources` after the stores already open: each on its own, so that one which fails is
 * reported and the others open; the panels' store indices (`asked`: the index each source has in
 * the panels of the URL) are moved to the engine's.
 */
async function openStores(
  sources: (string | FileSystemDirectoryHandle)[],
  asked: number[] = sources.map((_, i) => metas.value.length + i),
): Promise<void> {
  const e = engine.value
  if (!e) return
  const errors: string[] = []
  const moved = new Map<number, number>()
  for (const [k, source] of sources.entries()) {
    try {
      const index = await e.addStore(source)
      const meta = e.stores[index]?.meta
      if (!meta) continue
      metas.value = [...metas.value, meta]
      state.stores.push(typeof source === 'string' ? source : source.name)
      e.stores[index]?.vessels().then(
        (v) => (vesselPieces.value[index] = v?.radius.length ?? 0),
        // the engine reports the failure when it draws them
        () => (vesselPieces.value[index] = 0),
      )
      moved.set(asked[k] ?? index, index)
    } catch (err) {
      errors.push(String(err instanceof Error ? err.message : err))
    }
  }
  error.value = errors.join('; ')
  if (asked.length > 0) {
    state.panels = state.panels
      .filter((p) => !asked.includes(p.store) || moved.has(p.store))
      .map((p) => (moved.has(p.store) ? { ...p, store: moved.get(p.store) ?? p.store } : p))
  }
  state.panels = state.panels.filter((p) => {
    const m = metas.value[p.store]
    return m !== undefined && imageOf(m, p.image) !== undefined
  })
  if (state.panels.length === 0) {
    const p = defaultPanel(0)
    if (p) state.panels.push(p)
  }
  ids = state.panels.map(() => nextId++)
  state.time = Math.min(state.time, Math.max(0, times.value.length - 1))
  centreSlices()
  const first = engine.value?.stores[0]
  if (first && !totals.value) {
    first.totals().then(
      (t) => {
        totals.value = t
        series.value =
          t.series.find((s) => s.name.includes('outflow.B_root'))?.name ?? t.series[0]?.name ?? ''
      },
      (err: unknown) => {
        error.value = `the time courses: ${String(err instanceof Error ? err.message : err)}`
      },
    )
  }
}

function openUrl(): void {
  if (url.value) void openStores([url.value])
}

async function openFolder(): Promise<void> {
  const picker = (
    window as unknown as { showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle> }
  ).showDirectoryPicker
  if (!picker) {
    error.value =
      'this browser cannot open a local folder (Chrome and Edge can): serve the store and open its URL'
    return
  }
  try {
    await openStores([await picker()])
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') return
    error.value = String(err)
  }
}

function addPanel(): void {
  const p = defaultPanel(0)
  if (!p) return
  state.panels.push({ ...p, view: 'slice' })
  ids.push(nextId++)
}

function removePanel(i: number): void {
  state.panels.splice(i, 1)
  ids.splice(i, 1)
}

function changePanel(i: number, panel: PanelState): void {
  state.panels[i] = panel
}

function onDrag(i: number, dx: number, dy: number, view: PanelViewMode): void {
  const panel = state.panels[i]
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !m) return
  if (view !== 'slice') {
    state.orbit = orbitBy(state.orbit ?? defaultOrbit(gridBox(m), 1), dx, dy)
  } else {
    const z = zoomOf(panel.axis) ?? engine.value?.fitZoom(m, panel.axis, ...panelSize(i))
    if (!z) return
    const s = z.umPerPixel * (window.devicePixelRatio || 1)
    setZoom(panel.axis, {
      centre: [z.centre[0] - dx * s, z.centre[1] + dy * s],
      umPerPixel: z.umPerPixel,
    })
  }
}

function onWheel(i: number, factor: number, view: PanelViewMode): void {
  const panel = state.panels[i]
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !m) return
  if (view !== 'slice') {
    state.orbit = zoomBy(state.orbit ?? defaultOrbit(gridBox(m), 1), factor, gridBox(m))
  } else {
    const z = zoomOf(panel.axis) ?? engine.value?.fitZoom(m, panel.axis, ...panelSize(i))
    if (z) setZoom(panel.axis, { centre: z.centre, umPerPixel: z.umPerPixel * factor })
  }
}

let probing = false
async function onPointer(
  i: number,
  x: number,
  y: number,
  width: number,
  height: number,
): Promise<void> {
  const panel = state.panels[i]
  const e = engine.value
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !e || !m || probing) return
  if (panel.view !== 'slice') {
    probes.value[i] = 'probe: in a slice view'
    return
  }
  const scale = window.devicePixelRatio || 1
  const z = zoomOf(panel.axis) ?? e.fitZoom(m, panel.axis, width * scale, height * scale)
  const [u, v] = planeAxes(panel.axis)
  const p: Vec3 = [0, 0, 0]
  p[panel.axis] = state.slice[panel.axis]
  p[u] = z.centre[0] + (x - width / 2) * scale * z.umPerPixel
  p[v] = z.centre[1] - (y - height / 2) * scale * z.umPerPixel
  probing = true
  try {
    const got = await e.probe(viewOf(panel), p)
    probes.value[i] =
      got && got.level >= 0
        ? `${formatNumber(got.value)} at (${p.map((c) => formatNumber(c)).join(', ')}) um, level ${String(got.level)}`
        : ''
  } finally {
    probing = false
  }
}

/** What the engine reports going wrong: failed bricks, a lost device. */
const trouble = ref('')

function frame(): void {
  const e = engine.value
  // a frame that throws is reported and the next one still runs: the loop never stops
  try {
    if (e && metas.value.length > 0) drawFrame(e)
  } catch (err) {
    error.value = `a frame failed: ${String(err instanceof Error ? err.message : err)}`
  }
  raf = requestAnimationFrame(frame)
}

function drawFrame(e: VoxelEngine): void {
  {
    const views = new Map<number, PanelView>()
    const prefetch = new Map<number, PanelView>()
    state.panels.forEach((panel, i) => {
      const id = ids[i]
      if (id === undefined) return
      views.set(id, viewOf(panel))
      if (state.time + 1 < times.value.length)
        prefetch.set(id, { ...viewOf(panel), time: state.time + 1 })
    })
    e.frame(views, prefetch)
    const next = ids.map((id) => e.levelOf(id))
    if (next.some((l, k) => l !== levels.value[k])) levels.value = next
    const said = ids.map((id) => e.noteOf(id))
    if (said.some((n, k) => n !== notes.value[k])) notes.value = said
    const s = e.stats()
    const t = s.deviceLost
      ? `the GPU was lost (${s.deviceLost}): reload, with a smaller ?budget= (MiB) where it repeats`
      : s.failed > 0
        ? `${String(s.failed)} bricks failed to load: ${s.lastFailure}`
        : ''
    if (t !== trouble.value) trouble.value = t
  }
}

watch(playing, (on) => {
  if (timer) clearInterval(timer)
  timer = undefined
  if (on) {
    timer = setInterval(() => {
      if (state.time + 1 >= times.value.length) playing.value = false
      else state.time++
    }, 800)
  }
})

watch(
  () => JSON.stringify(state),
  (text) => {
    emit('state', text)
  },
)

const hook = {
  ready: false,
  state: () => JSON.parse(JSON.stringify(state)) as ViewState,
  stats: () => engine.value?.stats(),
  probeAt: async (i: number, p: Vec3) => {
    const panel = state.panels[i]
    return panel && engine.value ? engine.value.probe(viewOf(panel), p) : undefined
  },
  /** The timing gates' moves: the time, a slice, the camera turned by `degrees`. */
  setTime: (t: number) => {
    state.time = t
  },
  setSlice: (axis: 0 | 1 | 2, um: number) => {
    state.slice[axis] = um
  },
  turn: (degrees: number) => {
    const m = metas.value[0]
    if (!m) return
    const o = state.orbit ?? defaultOrbit(gridBox(m), 1)
    state.orbit = { ...o, yaw: o.yaw + (degrees * Math.PI) / 180 }
  },
  /** Changes panel `i` as its menus would. */
  setPanel: (i: number, patch: Partial<PanelState>) => {
    const panel = state.panels[i]
    if (panel) state.panels[i] = { ...panel, ...patch }
  },
  /** Where the point `p` (um) lies in panel `i`'s canvas, CSS px. */
  screenOf: (i: number, p: Vec3) => {
    const panel = state.panels[i]
    const id = ids[i]
    return panel && id !== undefined && engine.value
      ? engine.value.screenOf(id, viewOf(panel), p)
      : undefined
  },
  /** Panel `i`'s cutaway box, um. */
  clipOf: (i: number) => {
    const panel = state.panels[i]
    return panel ? clipOf(panel).clip : undefined
  },
  /** Panel `i`'s colour range. */
  rangeOf: (i: number) => {
    const panel = state.panels[i]
    return panel ? rangeOf(panel).range : undefined
  },
  /** Whether panel `i`'s last frame drew iso-surfaces. */
  isoShown: (i: number) => {
    const id = ids[i]
    return id !== undefined && engine.value ? engine.value.isoShown(id) : false
  },
  /** The vertices of panel `i`'s iso-surfaces. */
  isoVertices: async (i: number) => {
    const id = ids[i]
    return id === undefined || !engine.value ? 0 : engine.value.isoVertices(id)
  },
  /** The images with a brick on the GPU. */
  residentImages: () => engine.value?.residentImages() ?? [],
  /** Every panel's image has a brick of time `t` on the GPU. */
  shownAt: (t: number) =>
    state.panels.every((p) => (engine.value?.residentAt(p.store, p.image, t) ?? 0) > 0),
}

declare global {
  interface Window {
    voxelViewer?: typeof hook
  }
}

const course = computed(() => {
  const t = totals.value
  const s = t?.series.find((x) => x.name === series.value)
  if (!t || !s || t.time.length < 2) return undefined
  const t0 = t.time[0] ?? 0
  const t1 = t.time[t.time.length - 1] ?? 1
  let lo = Infinity
  let hi = -Infinity
  for (const v of s.values) {
    if (Number.isFinite(v)) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
  }
  if (!(lo <= hi)) return undefined
  if (hi === lo) hi = lo + 1
  const x = (time: number) => (100 * (time - t0)) / (t1 - t0 || 1)
  const y = (v: number) => 40 - (40 * (v - lo)) / (hi - lo)
  const d = [...s.values].map(
    (v, k) => `${k === 0 ? 'M' : 'L'}${x(t.time[k] ?? 0).toFixed(2)},${y(v).toFixed(2)}`,
  )
  return { d: d.join(' '), now: x(times.value[state.time] ?? 0), lo, hi, units: s.units }
})

onMounted(async () => {
  try {
    const budget = Number(props.budget ?? 256)
    engine.value = await VoxelEngine.create(
      (Number.isFinite(budget) && budget > 0 ? budget : 256) * 1024 ** 2,
    )
  } catch (err) {
    error.value = String(err instanceof Error ? err.message : err)
    return
  }
  // the stores of `store`, else those of the view state (a URL of the viewer restores its view)
  const sources = (props.store ? props.store.split(',') : [...state.stores]).filter(
    (s) => s.trim() !== '',
  )
  state.stores = []
  await openStores(
    sources,
    sources.map((_, i) => i),
  )
  window.voxelViewer = hook
  hook.ready = true
  raf = requestAnimationFrame(frame)
})

onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  if (timer) clearInterval(timer)
  engine.value?.destroy()
})
</script>

<template>
  <div class="voxel-viewer">
    <nav class="bar">
      <input v-model="url" type="url" placeholder="URL of a result.zarr" aria-label="store URL" />
      <button type="button" @click="openUrl">Open</button>
      <button type="button" @click="openFolder">Open folder</button>
      <button type="button" :disabled="metas.length === 0" @click="addPanel">Add panel</button>
      <button
        type="button"
        name="about"
        :disabled="metas.length === 0"
        :aria-expanded="about"
        @click="about = true"
      >
        About this run
      </button>
      <span class="time">
        <button type="button" name="play" :aria-pressed="playing" @click="playing = !playing">
          {{ playing ? 'Pause' : 'Play' }}
        </button>
        <input
          v-model.number="state.time"
          name="time"
          type="range"
          min="0"
          :max="Math.max(0, times.length - 1)"
          step="1"
          aria-label="time"
        />
        <span class="time-label">{{ timeLabel }}</span>
      </span>
    </nav>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="trouble" class="error trouble" role="status">{{ trouble }}</p>
    <div v-if="engine" class="panels" :data-count="state.panels.length">
      <VoxelPanel
        v-for="(panel, i) in state.panels"
        :id="ids[i] ?? -1"
        :key="ids[i] ?? -1 - i"
        :engine="engine"
        :panel="panel"
        :metas="metas"
        :store-names="storeNames"
        :time="state.time"
        :range="rangeOf(panel)"
        :has-velocity="hasVelocity(panel.store)"
        :vessel-pieces="vesselPieces[panel.store]"
        :engine-note="notes[i] ?? ''"
        :plane="state.slice[panel.axis]"
        :iso-levels="panel.view === 'iso' ? (viewOf(panel).iso?.levels ?? []) : []"
        :other-grid="!sameGrid(metas[0], metas[panel.store])"
        :level="levels[i]"
        :probe="probes[i] ?? ''"
        @plane="(um) => (state.slice[panel.axis] = um)"
        @change="changePanel(i, $event)"
        @remove="removePanel(i)"
        @drag="(dx, dy, view) => onDrag(i, dx, dy, view)"
        @wheel="(f, view) => onWheel(i, f, view)"
        @pointer="(x, y, w, h) => onPointer(i, x, y, w, h)"
      />
    </div>
    <AboutRun :open="about" :stores="aboutStores" @close="about = false" />
    <section v-if="totals && totals.series.length > 0" class="totals">
      <select v-model="series" aria-label="time course">
        <option v-for="s in totals.series" :key="s.name" :value="s.name">{{ s.name }}</option>
      </select>
      <svg
        v-if="course"
        viewBox="-2 -2 104 44"
        preserveAspectRatio="none"
        role="img"
        :aria-label="series"
      >
        <path class="course" :d="course.d" vector-effect="non-scaling-stroke" />
        <line
          class="now"
          :x1="course.now"
          :x2="course.now"
          y1="0"
          y2="40"
          vector-effect="non-scaling-stroke"
        />
      </svg>
      <span v-if="course" class="course-range">
        {{ formatNumber(course.lo) }} to {{ formatNumber(course.hi) }}
        {{ displayUnits(course.units) }}
      </span>
    </section>
  </div>
</template>

<style src="../../src/theme.css"></style>
<style>
/* the controls of every panel too (one shadow root): the viewer's tokens, not the browser's */
.voxel-viewer select,
.voxel-viewer button,
.voxel-viewer input[type='url'] {
  font: inherit;
  font-size: 12px;
  color: var(--_fg);
  background: var(--_bg-card);
  border: 1px solid var(--_line);
  border-radius: 6px;
  padding: 3px 6px;
}
.voxel-viewer button:hover:not(:disabled),
.voxel-viewer select:hover {
  border-color: var(--_accent);
}
.voxel-viewer input[type='checkbox'],
.voxel-viewer input[type='range'] {
  accent-color: var(--_accent);
}
</style>
<style scoped>
.voxel-viewer {
  display: flex;
  flex-direction: column;
  gap: 8px;
  height: 100%;
  padding: 8px;
  box-sizing: border-box;
  font-family: var(--_font);
  color: var(--_fg);
  background: var(--_bg);
}
.bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.bar input[type='url'] {
  flex: 1 1 220px;
  min-width: 0;
}
.time {
  display: flex;
  gap: 6px;
  align-items: center;
  margin-left: auto;
}
.panels {
  flex: 1;
  display: grid;
  gap: 8px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  min-height: 0;
}
.error {
  color: var(--_error);
  margin: 0;
}
.totals {
  display: flex;
  gap: 8px;
  align-items: center;
  font-size: 12px;
  color: var(--_fg-soft);
}
.totals svg {
  flex: 1;
  height: 56px;
}
.course {
  fill: none;
  stroke: var(--_accent);
  stroke-width: 1.5;
}
.now {
  stroke: var(--_fg-soft);
  stroke-width: 1;
}
</style>
