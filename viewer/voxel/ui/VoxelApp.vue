<script setup lang="ts">
// The voxel viewer: result/3 stores of the voxel engine, opened from a URL or a local folder, shown
// in panels (an image each, as a volume or a slice) that share the time, the camera and the
// slices, with the time courses of the first store beside them. The engine (render/engine.ts)
// streams the bricks each panel wants; this component keeps the view state and the frame loop.
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { defaultOrbit, orbitBy, zoomBy, type Vec3 } from '../../src/gpu3d/orbit'
import { gridBox, VoxelEngine, type PanelView } from '../render/engine'
import { imageOf, type VoxelMeta } from '../store/meta'
import type { VoxelTotals } from '../store/open'
import { planeAxes } from '../gpu/plane'
import { defaultRange, formatNumber, type RangeChoice } from './ranges'
import { decodeState, type PanelState, type ViewState } from './state'
import VoxelPanel from './VoxelPanel.vue'

const props = defineProps<{
  /** The stores' URLs, comma separated. */
  store?: string
  /** The GPU atlas's budget, MiB (default 1024). */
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
const totals = shallowRef<VoxelTotals>()
const series = ref('')
const playing = ref(false)
const url = ref('')
let raf = 0
let ids: number[] = []
let nextId = 0
let timer: ReturnType<typeof setInterval> | undefined

const times = computed(() => metas.value[0]?.times ?? [])
const timeLabel = computed(() => `${formatNumber(times.value[state.time] ?? 0)} s`)
const storeNames = computed(() => state.stores.map((s) => s.split('/').filter(Boolean).at(-1) ?? s))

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
  return {
    store: panel.store,
    image: panel.image,
    time: state.time,
    view: panel.view,
    axis: panel.axis,
    slicePos: state.slice[panel.axis],
    ...(state.orbit ? { orbit: state.orbit } : {}),
    ...(state.zoom && panel.view === 'slice' ? { zoom: state.zoom } : {}),
    range: r.range,
    log: r.log,
    colormap: panel.colormap,
    opacity: 0.05,
  }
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

async function openStores(sources: (string | FileSystemDirectoryHandle)[]): Promise<void> {
  const e = engine.value
  if (!e) return
  error.value = ''
  try {
    for (const source of sources) {
      const index = await e.addStore(source)
      const meta = e.stores[index]?.meta
      if (meta) metas.value = [...metas.value, meta]
      if (typeof source === 'string' && !state.stores.includes(source)) state.stores.push(source)
      if (typeof source !== 'string') state.stores.push(source.name)
    }
  } catch (err) {
    error.value = String(err instanceof Error ? err.message : err)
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
  if (first) {
    void first.totals().then((t) => {
      totals.value = t
      series.value =
        t.series.find((s) => s.name.includes('outflow.B_root'))?.name ?? t.series[0]?.name ?? ''
    })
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

function onDrag(i: number, dx: number, dy: number, view: 'volume' | 'slice'): void {
  const panel = state.panels[i]
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !m) return
  if (view === 'volume') {
    state.orbit = orbitBy(state.orbit ?? defaultOrbit(gridBox(m), 1), dx, dy)
  } else {
    const z = state.zoom ?? engine.value?.fitZoom(m, panel.axis, 400, 300)
    if (!z) return
    const s = z.umPerPixel * (window.devicePixelRatio || 1)
    state.zoom = { centre: [z.centre[0] - dx * s, z.centre[1] + dy * s], umPerPixel: z.umPerPixel }
  }
}

function onWheel(i: number, factor: number, view: 'volume' | 'slice'): void {
  const panel = state.panels[i]
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !m) return
  if (view === 'volume') {
    state.orbit = zoomBy(state.orbit ?? defaultOrbit(gridBox(m), 1), factor, gridBox(m))
  } else {
    const z = state.zoom ?? engine.value?.fitZoom(m, panel.axis, 400, 300)
    if (z) state.zoom = { centre: z.centre, umPerPixel: z.umPerPixel * factor }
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
  const z = state.zoom ?? e.fitZoom(m, panel.axis, width * scale, height * scale)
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

function frame(): void {
  const e = engine.value
  if (e && metas.value.length > 0) {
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
    levels.value = ids.map((id) => e.levelOf(id))
  }
  raf = requestAnimationFrame(frame)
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
  const sources = (props.store ?? '').split(',').filter((s) => s.trim() !== '')
  state.stores = []
  await openStores(sources)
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
        :other-grid="!sameGrid(metas[0], metas[panel.store])"
        :level="levels[i]"
        :probe="probes[i] ?? ''"
        @change="changePanel(i, $event)"
        @remove="removePanel(i)"
        @drag="(dx, dy, view) => onDrag(i, dx, dy, view)"
        @wheel="(f, view) => onWheel(i, f, view)"
        @pointer="(x, y, w, h) => onPointer(i, x, y, w, h)"
      />
    </div>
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
        {{ formatNumber(course.lo) }} to {{ formatNumber(course.hi) }} {{ course.units }}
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
