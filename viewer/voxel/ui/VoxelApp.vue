<script setup lang="ts">
// The voxel viewer: result/3 stores of the voxel engine, opened from a URL or a local folder, shown
// in panels (an image each, as a volume or a slice) that share the time, the camera and the
// slices, with the time courses of the first store beside them. The engine (render/engine.ts)
// streams the bricks each panel wants; this component keeps the view state and the frame loop,
// and plays the times: at a speed, in a loop, a step only once its time has arrived
// (ui/playback.ts), the next times loaded ahead at the level the speed allows.
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { defaultOrbit, orbitBy, zoomBy, type Vec3 } from '../../src/gpu3d/orbit'
import {
  gridBox,
  MOVING_LEVELS,
  VELOCITY_IMAGES,
  VoxelEngine,
  type PanelView,
} from '../render/engine'
import { flatAxis, imageOf, levelBricks, type VoxelMeta } from '../store/meta'
import { openVoxelStore } from '../store/open'
import { BrickCache } from '../bricks/host-cache'
import type { Camera } from '../../src/gpu/view'
import { pictureSign, toPicture } from '../../src/slice/plane'
import type { BrickKey } from '../bricks/key'
import type { Totals } from '../../src/source/types'
import { planeAxes } from '../gpu/plane'
import { aheadAt, nextTime, PlaybackClock, timesAhead } from './playback'
import {
  defaultExtinction,
  defaultIsoLevels,
  defaultRange,
  defaultTime,
  formatNumber,
  formatTotalRange,
  levelsIn,
  logLow,
  valueSample,
  type RangeChoice,
  type ValueSample,
} from './ranges'
import {
  decodeState,
  DEFAULT_SPEED,
  SPEEDS,
  timeNamed,
  type PanelState,
  type PanelViewMode,
  type ViewState,
  type Zoom,
} from './state'
import { isAbort } from '../../src/ui/frames'
import RunRecordDialog from '../../src/ui/RunRecordDialog.vue'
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
/** The bricks the probe read of each store, by its index. */
const probeBricks: BrickCache[] = []
/** What the engine says of each panel's layers (a cut iso-surface). */
const notes = ref<string[]>([])
/** The vessel pieces of each store, by its index (not known yet: undefined). */
const vesselPieces = ref<(number | undefined)[]>([])
const totals = shallowRef<Totals>()
const series = ref('')
const playing = ref(false)
/** Playback's speed (output times per second) and loop, kept in the view state. */
const speed = computed({
  get: () => state.speed ?? DEFAULT_SPEED,
  set: (s: number) => (state.speed = s),
})
const loop = computed({
  get: () => state.loop ?? false,
  set: (on: boolean) => (state.loop = on),
})
/** The playing clock; undefined while paused. */
let clock: PlaybackClock | undefined
/**
 * The levels coarser than at rest the next times are loaded at while playing (the plan's), those
 * of the times queued ahead (each no finer than it was queued at: a time loaded at one level is not
 * waited for at a finer one), the level the time shown arrived at (drawn at it: a new plan does not
 * change the time shown), and the times loaded ahead.
 */
let coarser = 0
const queued = new Map<number, number>()
let shownCoarser = 0
let ahead = 1
/** The atlas holds the next times at the plan's level (else they are shown in part). */
let fits = true
/** Play pressed at the last time without the loop: the first time is the next. */
let restart = false
/** The time playback last stepped to (or started at): another time shown is the user's. */
let steppedTo = -1
/** The user drags the time: playback holds until they let go. */
let scrubbing = false
/** A frame found the next step due before its time had arrived (the clock's `stepped`). */
let waited = false
/**
 * What playback has to say: that it runs slower than its speed (the rate of the last steps), that
 * it waits, or that the atlas holds the next times only in part; changed only when that changes.
 */
const playNote = ref('')
/** The About panel is open. */
const about = ref(false)
/** The stores of the page's URL have opened (their panels are made then, once). */
const opened = ref(false)
const url = ref('')
let raf = 0
let ids: number[] = []
let nextId = 0

const times = computed(() => metas.value[0]?.times ?? [])
const timeLabel = computed(() => `${formatNumber(times.value[state.time] ?? 0)} s`)
/** The widest time label of the store: its slot keeps that width while the time changes. */
const timeLabelWidth = computed(
  () => `${String(Math.max(...times.value.map((t) => formatNumber(t).length), 1) + 2)}ch`,
)
const storeNames = computed(() => state.stores.map((s) => s.split('/').filter(Boolean).at(-1) ?? s))
/**
 * The records of the open stores with their names, for the About panel: the engine's stores,
 * `metas` and `state.stores` grow together (openStores), one entry per store opened.
 */
const aboutStores = computed(() =>
  metas.value.flatMap((_, i) => {
    const store = engine.value?.stores[i]
    const name = storeNames.value[i]
    if (!store || name === undefined) return []
    const provenance = store.meta.provenance
    const record = provenance
      ? {
          kind: 'voxel' as const,
          provenance,
          inputUrl: (path: string) => store.inputUrl(path),
          input: (path: string) => store.input(path),
        }
      : null
    return [{ record, name, href: state.stores[i] ?? name }]
  }),
)

function sameGrid(a: VoxelMeta | undefined, b: VoxelMeta | undefined): boolean {
  if (!a || !b) return true
  return JSON.stringify(a.grid) === JSON.stringify(b.grid)
}

/**
 * A sample of each image's values, by `store/image`: its coarsest level at the first time whose
 * coarsest bricks all arrived (the first picture's own bricks, `VoxelEngine.onCoarseBrick`: no
 * read of its own, so the first picture waits for none), sorted once (`valueSample`); its bulk
 * decides the default scale and iso values (`defaultRange`, `defaultIsoLevels`). Until it is in
 * the range is linear.
 */
const samples = shallowRef(new Map<string, ValueSample>())
/** The coarsest bricks of a sample gathered so far, by `store/image`: their time and values. */
const gathering = new Map<string, { time: number; bricks: Set<string>; values: number[] }>()
/** When each store opened (`performance.now`), by its index: a panel's wait counts from it. */
const openedAt = new Map<number, number>()
/**
 * How long a panel of a default range waits for its image's sample before it draws, from when
 * its store opened: the sample comes with the first picture's coarsest bricks, so that picture is
 * in the range it keeps (not a linear one turned log after it); a sample that does not come (its
 * bricks failed) holds it no longer than this.
 */
const SAMPLE_HOLD_MS = 700

function sampleOf(store: number, image: string): ValueSample | undefined {
  return samples.value.get(`${String(store)}/${image}`)
}

/** A coarsest brick arrived (`VoxelEngine.onCoarseBrick`): gathered into its image's sample. */
function gatherSample(k: BrickKey, data: Float32Array | 'absent'): void {
  const key = `${String(k.store)}/${k.image}`
  if (samples.value.has(key)) return
  const s = engine.value?.stores[k.store]
  const level = s && imageOf(s.meta, k.image)?.levels[k.level]
  if (!level) return
  let got = gathering.get(key)
  if (!got) gathering.set(key, (got = { time: k.time, bricks: new Set(), values: [] }))
  if (got.time !== k.time) return
  const id = `${String(k.x)},${String(k.y)},${String(k.z)}`
  if (got.bricks.has(id)) return
  got.bricks.add(id)
  if (data !== 'absent') for (const v of data) if (Number.isFinite(v)) got.values.push(v)
  const [bx, by, bz] = levelBricks(level)
  if (got.bricks.size < bx * by * bz) return
  gathering.delete(key)
  if (got.values.length > 0)
    samples.value = new Map(samples.value).set(key, valueSample(got.values))
}

/** Whether `panel` waits for its image's sample before it draws (`SAMPLE_HOLD_MS`). */
function waitsForSample(panel: PanelState): boolean {
  if (panel.range || sampleOf(panel.store, panel.image)) return false
  const since = openedAt.get(panel.store)
  return since !== undefined && performance.now() - since < SAMPLE_HOLD_MS
}

function rangeOf(panel: PanelState): RangeChoice {
  if (panel.range) return panel.range
  const m = metas.value[panel.store]
  return m
    ? defaultRange(m, panel.image, sampleOf(panel.store, panel.image))
    : { range: [0, 1], log: false }
}

function viewOf(panel: PanelState): PanelView {
  const r = rangeOf(panel)
  const m = metas.value[panel.store]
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
    ...(zoom && panel.view === 'slice' ? { camera: cameraOf(panel.axis, zoom) } : {}),
    range: r.range,
    log: r.log,
    colormap: panel.colormap,
    extinction: m ? defaultExtinction(m.grid) : 0,
    ...(waitsForSample(panel) ? { held: true } : {}),
    ...(!panel.range && !sampleOf(panel.store, panel.image) ? { sample: state.time } : {}),
    ...(panel.view === 'slice' && panel.lines ? linesOf(panel, panel.lines) : {}),
    ...flowOf(panel),
    ...clipOf(panel),
    ...(panel.view === 'iso'
      ? {
          iso: {
            levels:
              panel.iso ?? defaultIsoLevels(r, sampleOf(panel.store, panel.image), ISO_LEVELS),
          },
        }
      : {}),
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
  // the image's one range, its sample's (the panel's own image too)
  const range = defaultRange(m, image, sampleOf(panel.store, image))
  return { lines: { image, levels: levelsIn(range, LINE_LEVELS) } }
}

/**
 * The engine's camera of a slice view along `axis` of `zoom` (the plane's point at the centre,
 * um per device px): the FEM viewer's, of the picture's point (y downwards across z) and CSS px
 * per um.
 */
function cameraOf(axis: 0 | 1 | 2, zoom: Zoom): Camera {
  const dpr = window.devicePixelRatio || 1
  return { centre: toPicture(zoom.centre, axis), scale: 1 / (zoom.umPerPixel * dpr), fitted: false }
}

/** The slice view of `axis` fitted to a canvas of `width` x `height` device px. */
function fitZoom(m: VoxelMeta, axis: 0 | 1 | 2, width: number, height: number): Zoom | undefined {
  const z = engine.value?.sliceZoom(m, axis, undefined, width, height)
  return z && { centre: z.centre, umPerPixel: z.umPerPixel }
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

/**
 * The panel a store opens in: its first image in a volume; a store one voxel thick (a 2D
 * lobule's) in a slice across its flat axis, which alone shows it.
 */
function defaultPanel(store: number): PanelState | undefined {
  const m = metas.value[store]
  const image = m?.fields[0]?.name ?? m?.properties[0]?.name
  if (!m || !image) return undefined
  const flat = flatAxis(m.grid)
  return flat === undefined
    ? { store, image, view: 'volume', axis: 2, colormap: 'viridis' }
    : { store, image, view: 'slice', axis: flat, colormap: 'viridis' }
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
  const firstStore = metas.value.length === 0
  const errors: string[] = []
  const moved = new Map<number, number>()
  for (const [k, source] of sources.entries()) {
    try {
      const store = await openVoxelStore(source)
      const index = e.addStore(store, source)
      probeBricks[index] = new BrickCache(store, source)
      openedAt.set(index, performance.now())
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
  // the viewer's first store, its URL naming no time: where its first panel's image shows the
  // most (a dose's first time shows nothing but the vessels)
  const panel = state.panels[0]
  const meta = panel && metas.value[panel.store]
  if (firstStore && meta && !timeNamed(props.v)) state.time = defaultTime(meta, panel.image)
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
  // log asked for on a range from 0 or below: from the bulk's low (at 0 the panel is solid)
  const range = panel.range
  if (range?.log && !(range.range[0] > 0)) {
    const low = logLow(range.range, sampleOf(panel.store, panel.image))
    panel = { ...panel, range: { ...range, range: [low, range.range[1]] } }
  }
  state.panels[i] = panel
}

function onDrag(i: number, dx: number, dy: number, view: PanelViewMode): void {
  const panel = state.panels[i]
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !m) return
  if (view !== 'slice') {
    state.orbit = orbitBy(state.orbit ?? defaultOrbit(gridBox(m), 1), dx, dy)
  } else {
    const z = zoomOf(panel.axis) ?? fitZoom(m, panel.axis, ...panelSize(i))
    if (!z) return
    const s = z.umPerPixel * (window.devicePixelRatio || 1)
    // the picture's y runs down across z, up across x and y (pictureSign)
    setZoom(panel.axis, {
      centre: [z.centre[0] - dx * s, z.centre[1] - pictureSign(panel.axis) * dy * s],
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
    const z = zoomOf(panel.axis) ?? fitZoom(m, panel.axis, ...panelSize(i))
    if (z) setZoom(panel.axis, { centre: z.centre, umPerPixel: z.umPerPixel * factor })
  }
}

/** The probe read in flight: a new pointer position aborts it, the newest position's read wins. */
let probing: AbortController | undefined
function onPointer(i: number, x: number, y: number, width: number, height: number): void {
  const panel = state.panels[i]
  const e = engine.value
  const m = panel ? metas.value[panel.store] : undefined
  if (!panel || !e || !m) return
  if (panel.view !== 'slice') {
    probing?.abort()
    probing = undefined
    probes.value[i] = 'probe: in a slice view'
    return
  }
  const scale = window.devicePixelRatio || 1
  const z = zoomOf(panel.axis) ?? fitZoom(m, panel.axis, width * scale, height * scale)
  if (!z) return
  const [u, v] = planeAxes(panel.axis)
  const p: Vec3 = [0, 0, 0]
  p[panel.axis] = state.slice[panel.axis]
  p[u] = z.centre[0] + (x - width / 2) * scale * z.umPerPixel
  p[v] = z.centre[1] + pictureSign(panel.axis) * (y - height / 2) * scale * z.umPerPixel
  const before = probing
  const mine = new AbortController()
  probing = mine
  probeAt(i, p, mine.signal).then(
    (got) => {
      if (probing !== mine) return
      probing = undefined
      probes.value[i] = got
        ? `${formatNumber(got.value)} at (${p.map((c) => formatNumber(c)).join(', ')}) um, level ${String(got.level)}`
        : ''
    },
    (err: unknown) => {
      if (probing !== mine || isAbort(err)) return
      probing = undefined
      probes.value[i] = `probe: ${String(err instanceof Error ? err.message : err)}`
    },
  )
  // after the new read has asked for its brick: a brick both want is read on, not again
  before?.abort()
}

/** The value of panel `i`'s image at `p` (um) at the time shown, at the finest level written. */
function probeAt(
  i: number,
  p: Vec3,
  signal?: AbortSignal,
): Promise<{ value: number; level: number } | undefined> {
  const panel = state.panels[i]
  const bricks = panel && probeBricks[panel.store]
  return bricks ? bricks.valueAt(panel.image, state.time, p, signal) : Promise.resolve(undefined)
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

/** The panels' views (by id) at output time `time`, `coarser` levels coarser than at rest. */
function viewsAt(time: number, coarser = 0): Map<number, PanelView> {
  const views = new Map<number, PanelView>()
  state.panels.forEach((panel, i) => {
    const id = ids[i]
    if (id !== undefined)
      views.set(id, { ...viewOf(panel), time, ...(coarser > 0 ? { coarser } : {}) })
  })
  return views
}

function drawFrame(e: VoxelEngine): void {
  const count = times.value.length
  if (playing.value && clock) play(e, clock, performance.now(), count)
  const views = viewsAt(state.time, playing.value ? shownCoarser : 0)
  // playing: the next times at their levels; at rest the next time's coarse bricks
  const next = playing.value
    ? timesAhead(state.time, count, loop.value || restart, ahead).map((t) =>
        viewsAt(t, queued.get(t) ?? coarser),
      )
    : timesAhead(state.time, count, false, 1).map((t) => viewsAt(t, MOVING_LEVELS))
  e.frame(views, next, { playing: playing.value })
  const shown = ids.map((id) => e.levelOf(id))
  if (shown.some((l, k) => l !== levels.value[k])) levels.value = shown
  const said = ids.map((id) => e.noteOf(id))
  if (said.some((n, k) => n !== notes.value[k])) notes.value = said
  const s = e.stats()
  const t = s.deviceLost
    ? `the GPU was lost (${s.deviceLost}): reload, with a smaller ?budget= (MiB) where it repeats`
    : s.failed > 0
      ? `${String(s.failed)} bricks failed to load: ${s.lastFailure}`
      : e.budgetNote
  if (t !== trouble.value) trouble.value = t
}

/** The last steps of playback: the time stepped to and when (ms), for the timing gates. */
const steps: { time: number; at: number }[] = []
const STEPS_LOGGED = 64

/**
 * Playback at `now` (ms): a step to the next time where one is due and that time has arrived at
 * its level (its bricks, its vessels' values; those the atlas has no room for are not waited
 * for), the plan made again after it; at the last time without the loop it stops. It holds while
 * the user drags the time and while the page is hidden. Its note says where it runs slower than
 * its speed, or shows the next times in part.
 */
function play(e: VoxelEngine, c: PlaybackClock, now: number, count: number): void {
  if (scrubbing || document.hidden) return
  const next = nextTime(state.time, count, loop.value || restart)
  if (next === undefined) {
    playing.value = false
    return
  }
  const level = queued.get(next) ?? coarser
  let partial = false
  if (c.due(now)) {
    const views = viewsAt(next, level)
    if (e.ready(views)) {
      partial = e.cut(views) > 0
      steppedTo = next
      state.time = next
      shownCoarser = level
      restart = false
      c.stepped(now, waited)
      waited = false
      steps.push({ time: next, at: now })
      if (steps.length > STEPS_LOGGED) steps.shift()
      plan(e)
    } else {
      waited = true
    }
  }
  const slower = c.slower()
  const note =
    partial || !fits
      ? 'the GPU budget holds the next times only in part: open with a larger ?budget= (MiB)'
      : slower !== undefined
        ? `the store cannot keep ${formatNumber(c.speed)}/s: playing at ${formatNumber(Number(slower.toPrecision(2)))}/s`
        : c.waiting(now)
          ? `the store cannot keep ${formatNumber(c.speed)}/s: waiting for the next time`
          : ''
  if (note !== playNote.value) playNote.value = note
}

/** Playback's level and times ahead for the next times (`VoxelEngine.playback`). */
function plan(e: VoxelEngine): void {
  const k = aheadAt(speed.value)
  const next = timesAhead(state.time, times.value.length, loop.value || restart, k)
  const p = e.playback(
    viewsAt(state.time, shownCoarser),
    next.map((t) => viewsAt(t)),
    speed.value,
    coarser,
    k,
  )
  coarser = p.coarser
  ahead = p.ahead
  fits = p.fits
  // a time queued keeps its level unless the plan's is coarser (its bricks are a part of those)
  const kept = new Set(next.slice(0, ahead))
  for (const t of [...queued.keys()]) if (!kept.has(t)) queued.delete(t)
  for (const t of kept) queued.set(t, Math.max(queued.get(t) ?? coarser, coarser))
}

/** Playback's beat started again from now: after a hold, a time the user chose, a new speed. */
function restartClock(): void {
  const e = engine.value
  if (!playing.value || !clock || !e) return
  clock.restart(performance.now())
  steppedTo = state.time
  waited = false
  playNote.value = ''
  plan(e)
}

watch(playing, (on) => {
  const e = engine.value
  playNote.value = ''
  waited = false
  restart = on && !loop.value && state.time + 1 >= times.value.length
  coarser = 0
  // the time shown stays as it is drawn until the first step
  shownCoarser = 0
  queued.clear()
  steppedTo = state.time
  clock = on ? new PlaybackClock(speed.value, performance.now()) : undefined
  if (on && e) plan(e)
})

watch(speed, (s) => {
  if (!playing.value) return
  clock = new PlaybackClock(s, performance.now())
  restartClock()
})

// a time the user chose while playing (the slider's keys, a link): the beat from it on
watch(
  () => state.time,
  (t) => {
    if (playing.value && t !== steppedTo) {
      shownCoarser = coarser
      restartClock()
    }
  },
)

/** The time slider held: playback holds until it is let go. */
function holdTime(on: boolean): void {
  if (scrubbing === on) return
  scrubbing = on
  if (!on) restartClock()
}

/** Back from a hidden page: the time it was hidden is not the store's. */
function onVisibility(): void {
  if (!document.hidden) restartClock()
}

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
  probeAt,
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
  /** The bricks panel `i` wants (its image's and its flow's and lines') that the atlas left out. */
  cutOf: (i: number) => {
    const id = ids[i]
    const view = id === undefined ? undefined : viewsAt(state.time).get(id)
    return id === undefined || !view || !engine.value ? 0 : engine.value.cut(new Map([[id, view]]))
  },
  /** The scale panel `i` last drew in (log, or linear: false); undefined before it drew. */
  drawnLog: (i: number) => {
    const id = ids[i]
    return id === undefined || !engine.value ? undefined : engine.value.drawnLog(id)
  },
  isoVertices: async (i: number) => {
    const id = ids[i]
    return id === undefined || !engine.value ? 0 : engine.value.isoVertices(id)
  },
  /** The images with a brick on the GPU. */
  residentImages: () => engine.value?.residentImages() ?? [],
  /** Every panel's image has a brick of time `t` on the GPU. */
  shownAt: (t: number) =>
    state.panels.every((p) => (engine.value?.residentAt(p.store, p.image, t) ?? 0) > 0),
  /** Every brick the panels want of time `t` has arrived, at the level they draw now. */
  readyAt: (t: number) =>
    engine.value?.ready(
      viewsAt(t, !playing.value ? 0 : t === state.time ? shownCoarser : coarser),
    ) ?? false,
  /** Playback: whether it plays, its level and times ahead, its note, its last steps. */
  playback: () => ({
    playing: playing.value,
    speed: speed.value,
    loop: loop.value,
    coarser: playing.value ? shownCoarser : 0,
    ahead,
    note: playNote.value,
    steps: [...steps],
  }),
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
    engine.value.onCoarseBrick = gatherSample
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
  // the panels made once, with the ids the stores' opening gave them
  opened.value = true
  window.voxelViewer = hook
  hook.ready = true
  raf = requestAnimationFrame(frame)
  document.addEventListener('visibilitychange', onVisibility)
})

onBeforeUnmount(() => {
  document.removeEventListener('visibilitychange', onVisibility)
  cancelAnimationFrame(raf)
  engine.value?.destroy()
  probing?.abort()
  for (const bricks of probeBricks) bricks.destroy()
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
        <button
          type="button"
          name="play"
          class="play"
          :disabled="times.length < 2"
          @click="playing = !playing"
        >
          <span>{{ playing ? 'Pause' : 'Play' }}</span>
        </button>
        <button
          type="button"
          name="loop"
          class="icon loop"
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
        <select
          v-model.number="speed"
          name="speed"
          aria-label="Speed"
          title="Speed: output times per second"
        >
          <option v-for="s in SPEEDS" :key="s" :value="s">{{ s }}/s</option>
        </select>
        <input
          v-model.number="state.time"
          name="time"
          type="range"
          min="0"
          :max="Math.max(0, times.length - 1)"
          step="1"
          aria-label="time"
          :aria-valuetext="timeLabel"
          @pointerdown="holdTime(true)"
          @pointerup="holdTime(false)"
          @pointercancel="holdTime(false)"
          @change="holdTime(false)"
        />
        <span class="time-label" :style="{ minWidth: timeLabelWidth }">{{ timeLabel }}</span>
      </span>
    </nav>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="trouble" class="error trouble" role="status">{{ trouble }}</p>
    <div v-if="engine && opened" class="panels" :data-count="state.panels.length">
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
      <!-- over the panels, of no room of its own: the panels keep their size as it changes -->
      <p class="play-note" role="status">{{ playNote }}</p>
    </div>
    <RunRecordDialog :open="about" :records="aboutStores" @close="about = false" />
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
        {{ formatTotalRange(course.lo, course.hi, course.units) }}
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
/* Play and Pause of one width (Pause's, its ghost beside the label): the bar does not shift */
.play {
  display: inline-grid;
  justify-items: center;
}
.play > span,
.play::after {
  grid-area: 1 / 1;
}
.play::after {
  content: 'Pause';
  visibility: hidden;
}
/* the loop toggle: its icon in the text's colour, in the accent while on (a pressed toggle) */
.loop {
  display: inline-flex;
  align-items: center;
  align-self: stretch;
}
.loop svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.4;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.voxel-viewer .loop[aria-pressed='true'] {
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 12%, var(--_bg-card));
  color: var(--_accent);
}
.time-label {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.play-note {
  position: absolute;
  right: 12px;
  bottom: 12px;
  max-width: calc(100% - 24px);
  margin: 0;
  padding: 3px 8px;
  font-size: 12px;
  color: var(--_fg-soft);
  background: var(--_bg-card);
  border: 1px solid var(--_line);
  border-radius: 6px;
  pointer-events: none;
}
.play-note:empty {
  opacity: 0;
}
.panels {
  position: relative;
  flex: 1;
  display: grid;
  gap: 8px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  /* a row of panels: their headers, canvases and footers (each panel a subgrid of three rows), so
     the headers of a row are of one height and their canvases line up */
  grid-auto-rows: auto minmax(0, 1fr) auto;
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
