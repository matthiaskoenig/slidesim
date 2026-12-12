// The voxel part of the shell (ResultViewer.vue) for a voxel store: the one voxel engine of the
// page (voxel/render/engine.ts), made on the store's opening with an atlas of `budget` MiB, which
// reads the bricks through the source's opened store; the frame loop, which hands the engine the
// panels' views each animation frame (at rest the next output time's coarse bricks loaded ahead;
// playing, the times of playback's plan at its levels); the samples of the images' values, each
// its coarsest level at the last time written (voxel-sample.ts `sampleTime`), read with the first
// picture (`onCoarseBrick`), which a panel whose colour scale they decide waits for before it
// draws (`SAMPLE_HOLD_MS`); playback's plan (`VoxelEngine.playback`:
// the levels coarser than at rest the next times load at, how many load ahead, whether the atlas
// holds them); and each panel's view of the engine (`PanelView`) from the shell's state: the 2D
// slice of the slice bar under the shared camera, or in the 3D view the volume or the
// iso-surfaces under the shared orbit, cut by the slice's plane, with the vessel trees as tubes.
// The engine's test hook is `window.voxelEngine`.
import { computed, onBeforeUnmount, ref, shallowRef, type Ref, type ShallowRef } from 'vue'
import type { Vec3 } from '../gpu3d/orbit'
import type { VoxelSource } from '../source/types'
import type { BrickKey } from '../../voxel/bricks/key'
import { gridBox, MOVING_LEVELS, VoxelEngine, type PanelView } from '../../voxel/render/engine'
import { imageOf, levelBricks } from '../../voxel/store/meta'
import { defaultExtinction, type ValueSample } from '../../voxel/ui/ranges'
import { errorSentence } from './notices'
import { scaleOf } from './range'
import type { PlaybackStep } from './shell-playback'
import type { PanelModel, PlaybackDriver, ShellState } from './types'
import { SampleGather, sampleTime } from './voxel-sample'
import { keptBox, type Parsed } from './view3d'

/** The atlas's budget when none is asked for, MiB. */
export const DEFAULT_BUDGET = 256

/**
 * How long a panel whose colour scale its image's sample decides (voxel-panel.ts `scaleKnown`)
 * waits for that sample before it draws, from its first view: the sample comes with the first
 * picture's coarsest bricks, so that picture is in the scale it keeps (not a linear one turned log
 * after it); a sample that does not come (its bricks failed) holds it no longer than this.
 */
export const SAMPLE_HOLD_MS = 700

/** The atlas's budget of `budget=` (MiB): a number above 0; none the default, another said. */
export function parseBudget(text: string | undefined): Parsed<number> {
  if (!text) return { value: DEFAULT_BUDGET, note: '' }
  const mib = Number(text)
  if (Number.isFinite(mib) && mib > 0) return { value: mib, note: '' }
  const used = String(DEFAULT_BUDGET)
  return {
    value: DEFAULT_BUDGET,
    note: `The budget ${text} is not a number of MiB above 0: ${used} MiB are used.`,
  }
}

/** What a panel the atlas holds only in part at rest says (as playback's note of its times). */
export const HELD_IN_PART =
  'The GPU budget holds the picture only in part: open with a larger budget (MiB).'

/**
 * What a panel says of its picture: the bricks of its image the atlas left out at rest (`cut`;
 * while playing, playback's note says it of the times played), and what its layers say
 * (`VoxelEngine.notesOf`: why a store one voxel thick draws nothing in the view, a volume,
 * iso-surfaces or a slice across another axis than the flat one; a cut iso-surface; a flow or
 * lines held in part), each a sentence.
 */
export function panelSentences(cut: number, layers: readonly string[], playing: boolean): string[] {
  return [...(cut > 0 && !playing ? [HELD_IN_PART] : []), ...layers.map(errorSentence)]
}

/** What the shell's playback tells of itself, for the test hook. */
export interface PlayedState {
  speed: number
  loop: boolean
  note: string
  steps: PlaybackStep[]
}

export interface VoxelShellOptions {
  /** The GPU atlas's budget, MiB. */
  budget: number
  /** The panels, in their order. */
  panels: () => readonly PanelModel[]
  /** The levels of the iso-surfaces of panel `p` (the shell's, of its colour range). */
  iso: (p: PanelModel) => number[]
  /** Whether panel `p`'s colour scale is settled (voxel-panel.ts `scaleKnown`). */
  scaleKnown: (p: PanelModel) => boolean
  /** The shell's playback, as the test hook tells it. */
  played: () => PlayedState
}

/** The voxel shell: the engine, the panels' views and canvases, what goes wrong. */
export interface VoxelShell {
  /** The engine, once made. */
  engine: ShallowRef<VoxelEngine | undefined>
  /** The engine's id of panel `p`'s canvas: the same for the panel's life. */
  idOf(p: PanelModel): number
  /**
   * Panel `p`'s view at the time shown (or `time`), `level` levels coarser than at rest (by
   * default those it is drawn or loaded at: while playing, playback's).
   */
  viewOf(p: PanelModel, time?: number, level?: number): PanelView
  /** Whether the bricks panel `p` wants of time `t` have arrived, at the level it plays at. */
  ready(p: PanelModel, t: number): boolean
  /** Playback's plan: the levels and the times ahead the engine loads while playing. */
  driver: PlaybackDriver
  /** Calls `fn` before every frame (`now`, ms); returns its removal. */
  beforeFrame(fn: (now: number) => void): () => void
  /** The canvas of panel `id` joins the frames, and leaves them. */
  attach(id: number, canvas: HTMLCanvasElement): void
  detach(id: number): void
  /** Calls `fn` after every frame the engine ran; returns its removal. */
  onFrame(fn: () => void): () => void
  /** The sample of the values of variable `key`, once its coarsest bricks arrived. */
  sample(key: string): ValueSample | undefined
  /** What went wrong: the engine did not start, a frame failed, bricks failed, the GPU was lost. */
  trouble: Readonly<Ref<string>>
  /** What the engine says of its budget, where the GPU holds less than asked for. */
  note: Readonly<Ref<string>>
  /** What panel `p` says of its picture (`panelSentences`), as of the last frame. */
  sentencesOf(p: PanelModel): readonly string[]
  /**
   * Where a touch tapped last in a 3D view: the panel's id and the point, CSS px of its canvas.
   * The probe, picked there again as the view changes; one for all panels (a tap in another panel
   * takes it there, the mouse over any takes it away: `untap`).
   */
  tap(id: number, at: [number, number]): void
  /** The point panel `id` was tapped at last, where that tap is the panels' last. */
  tapOf(id: number): [number, number] | undefined
  /** No tap is the probe (none: of any panel; `id`: where it is panel `id`'s). */
  untap(id?: number): void
  /** A drag turns (or pans) the 3D view: no panel picks again until it ends (`turn`). */
  turning: Readonly<Ref<boolean>>
  turn(on: boolean): void
}

/** The test hook of the engine of the shell: the timing gates and the e2e tests read it. */
export interface VoxelEngineHook {
  ready: boolean
  stats(): ReturnType<VoxelEngine['stats']> | undefined
  /** Turns the orbit of the 3D view by `degrees` about the vertical. */
  turn(degrees: number): void
  setTime(t: number): void
  /** The time shown, its index. */
  time(): number
  residentImages(): string[]
  /** Every panel's image has a brick of time `t` on the GPU. */
  shownAt(t: number): boolean
  /** Every brick the panels want of time `t` has arrived. */
  readyAt(t: number): boolean
  /** Playback: whether it plays, its speed and loop, the level drawn, the times ahead, its note. */
  playback(): PlayedState & { playing: boolean; coarser: number; ahead: number }
  /** Panel `i`'s bricks the atlas left out. */
  cutOf(i: number): number
  drawnLog(i: number): boolean | undefined
  isoShown(i: number): boolean
  isoVertices(i: number): Promise<number>
  rangeOf(i: number): [number, number] | undefined
  /** Where the point `p` (um) lies in panel `i`'s canvas, CSS px. */
  screenOf(i: number, p: Vec3): [number, number] | undefined
  /** Panel `i`'s cutaway box, um. */
  clipOf(i: number): { min: Vec3; max: Vec3 } | undefined
}

declare global {
  interface Window {
    voxelEngine?: VoxelEngineHook
  }
}

export function useVoxelShell(
  source: VoxelSource,
  shared: ShellState,
  options: VoxelShellOptions,
): VoxelShell {
  const engine = shallowRef<VoxelEngine>()
  /** The engine could not start, or the last frame failed. */
  const failure = ref('')
  /** What the engine reports going wrong: failed bricks, a lost GPU. */
  const reported = ref('')
  const trouble = computed(() => failure.value || reported.value)
  const note = ref('')
  /** What each panel says of its picture, by its id: a new record only where it changed. */
  const sentences = shallowRef<ReadonlyMap<number, readonly string[]>>(new Map())
  const box = gridBox(source.meta)
  const extinction = defaultExtinction(source.meta.grid)
  /** The plane of the slice view of a flat store: its one layer's middle. */
  const flatPlane = { axis: 2 as const, position: (box.min[2] + box.max[2]) / 2 }

  // the camera and the orbit as the frames and the views read them: what the links last told
  const camera = shallowRef(shared.camera.current)
  const offCamera = shared.camera.on((c) => (camera.value = c))
  const orbit = shallowRef(shared.orbit?.current)
  const offOrbit = shared.orbit?.on((o) => (orbit.value = o))

  const ids = new WeakMap<PanelModel, number>()
  let nextId = 0
  function idOf(p: PanelModel): number {
    let id = ids.get(p)
    if (id === undefined) ids.set(p, (id = nextId++))
    return id
  }
  const attached = new Set<number>()

  // a sample of each image's values: its coarsest level whole at the last time written at which
  // it is written (voxel-sample.ts), read with the first picture; a store which grows takes it
  // again at its newest time, the last sample kept meanwhile
  const samples = shallowRef(new Map<string, { time: number; sample: ValueSample }>())
  const gathering = new SampleGather()
  /** The time index of the sample of image `name` now; none where it is not written yet. */
  function sampleTimeOf(name: string): number | undefined {
    const img = imageOf(source.meta, name)
    return img && sampleTime(img, source.written())
  }
  function gather(k: BrickKey, data: Float32Array | 'absent'): void {
    const at = sampleTimeOf(k.image)
    if (at === undefined || samples.value.get(k.image)?.time === at) return
    const level = imageOf(source.meta, k.image)?.levels[k.level]
    if (!level) return
    const [bx, by, bz] = levelBricks(level)
    const got = gathering.add(k, data, bx * by * bz, at)
    if (got) samples.value = new Map(samples.value).set(k.image, { time: at, sample: got })
  }
  const sample = (key: string) => samples.value.get(source.imageOf(key))?.sample

  // playback's plan: the levels coarser than at rest the time shown is drawn at and the next times
  // load at (each time queued no finer than it was queued at: a time loaded at one level is not
  // waited for at a finer one), the times loaded ahead, and whether the atlas holds them
  /** The levels coarser than at rest the time shown is drawn at while playing. */
  const shownCoarser = ref(0)
  let coarser = 0
  const queued = new Map<number, number>()
  let ahead: number[] = []
  let fits = true
  /** The time last stepped to is held in the atlas only in part. */
  let partial = false
  /** Playback started and has made no plan with the engine yet. */
  let starting = false
  /** The levels coarser than at rest of time `time`: drawn, or loaded ahead while playing. */
  function levelAt(time: number): number {
    if (!shared.playing.value) return 0
    return time === shared.t.value ? shownCoarser.value : (queued.get(time) ?? coarser)
  }

  /** When each panel was first viewed with the engine (`performance.now`): its hold's start. */
  const firstViewed = new WeakMap<PanelModel, number>()
  /** Panel `p` waits for its image's sample before it draws (`SAMPLE_HOLD_MS`). */
  function held(p: PanelModel): boolean {
    if (options.scaleKnown(p) || !engine.value) return false
    const now = performance.now()
    let since = firstViewed.get(p)
    if (since === undefined) firstViewed.set(p, (since = now))
    return now - since < SAMPLE_HOLD_MS
  }

  function viewOf(p: PanelModel, time = shared.t.value, level = levelAt(time)): PanelView {
    const image = source.imageOf(p.key)
    const sampleAt = sampleTimeOf(image)
    const plane = shared.plane.value
    const is3d = shared.view.value === '3d' && plane !== undefined
    const view: PanelView['view'] = !is3d ? 'slice' : shared.mode.value === 'iso' ? 'iso' : 'volume'
    const at = plane ?? flatPlane
    const cam = camera.value
    const kept = is3d && shared.clip.value ? keptBox(box, at, true, shared.side.value) : undefined
    return {
      store: p.store,
      image,
      time,
      view,
      axis: at.axis,
      slicePos: at.position,
      ...(is3d && orbit.value ? { orbit: orbit.value } : {}),
      ...(!is3d && cam && !cam.fitted ? { camera: cam } : {}),
      range: p.range,
      // a range with no value above 0 is drawn linear
      log: scaleOf(p.range, p.log) === 'log',
      colormap: p.colormap,
      extinction,
      ...(sampleAt === undefined || samples.value.get(image)?.time === sampleAt
        ? {}
        : { sample: sampleAt }),
      ...(held(p) ? { held: true } : {}),
      ...(view === 'iso' ? { iso: { levels: options.iso(p) } } : {}),
      ...(kept ? { clip: { min: kept.min, max: kept.max } } : {}),
      // the vessel trees as tubes coloured by their lumen, until the Lines bar chooses
      ...(is3d && source.caps.vessels ? { vessels: { style: 'tubes', colour: 'lumen' } } : {}),
      ...(level > 0 ? { coarser: level } : {}),
    }
  }

  /** The panels whose canvases are attached, by their ids, at `time`, `level` levels coarser. */
  function viewsAt(time: number, level = levelAt(time)): Map<number, PanelView> {
    const views = new Map<number, PanelView>()
    for (const p of options.panels()) {
      const id = idOf(p)
      if (attached.has(id)) views.set(id, viewOf(p, time, level))
    }
    return views
  }

  /** A panel not attached yet has nothing drawn: not ready. */
  function ready(p: PanelModel, time: number): boolean {
    const id = idOf(p)
    const e = engine.value
    return e !== undefined && attached.has(id) && e.ready(new Map([[id, viewOf(p, time)]]))
  }

  const driver: PlaybackDriver = {
    start() {
      // the time shown stays as it is drawn until the first step
      shownCoarser.value = 0
      coarser = 0
      queued.clear()
      ahead = []
      fits = true
      partial = false
      starting = true
    },
    plan(next, speed) {
      const e = engine.value
      // no engine yet: the next time at rest's level, planned at the first step
      if (!e) {
        ahead = next.slice(0, 1)
        return
      }
      const t = shared.t.value
      const nextViews = next.map((n) => viewsAt(n, 0))
      /** The plan with the time shown drawn `shown` levels coarser than at rest. */
      const planWith = (shown: number) =>
        e.playback(viewsAt(t, shown), nextViews, speed, coarser, next.length)
      let p = planWith(levelAt(t))
      // the time shown stays as drawn at rest until the first step, unless it leaves the next
      // times no room (four slices of a time written at the finest level fill an atlas of 256
      // MiB): then it gives way at once, to the least level at which the next times fit beside
      // it, and the plan is made with it there, so that the first step waits for the next time
      // whole and the plan fits from Play on (the coarsest where none does)
      if (starting && !p.fits) {
        const deepest = Math.max(
          0,
          ...options
            .panels()
            .map((m) => (imageOf(source.meta, source.imageOf(m.key))?.levels.length ?? 1) - 1),
        )
        for (let d = shownCoarser.value + 1; d <= deepest; d++) {
          p = planWith(d)
          shownCoarser.value = d
          if (p.fits) break
        }
      }
      starting = false
      coarser = p.coarser
      fits = p.fits
      ahead = next.slice(0, p.ahead)
      // a time queued keeps its level unless the plan's is coarser (its bricks are a part of those)
      const kept = new Set(ahead)
      for (const n of [...queued.keys()]) if (!kept.has(n)) queued.delete(n)
      for (const n of ahead) queued.set(n, Math.max(queued.get(n) ?? coarser, coarser))
    },
    show(time) {
      const level = queued.get(time) ?? coarser
      const e = engine.value
      partial = e !== undefined && e.cut(viewsAt(time, level)) > 0
      shownCoarser.value = level
    },
    note: () =>
      partial || !fits
        ? 'The GPU budget holds the next times only in part: open with a larger budget (MiB).'
        : '',
  }

  const beforeListeners = new Set<(now: number) => void>()
  const frameListeners = new Set<() => void>()
  /** The panels' last tap in a 3D view (`tap`), and whether a drag turns it (`turn`). */
  let tapped: { id: number; at: [number, number] } | undefined
  const turning = ref(false)
  let raf = 0
  function frame(): void {
    const e = engine.value
    // a frame that throws is said and the next one still runs: the loop never stops
    try {
      if (e) drawFrame(e)
      failure.value = ''
    } catch (error) {
      failure.value = errorSentence(
        `a frame failed: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    raf = requestAnimationFrame(frame)
  }
  function drawFrame(e: VoxelEngine): void {
    // playback steps first: the frame draws the time it stepped to
    const now = performance.now()
    for (const fn of [...beforeListeners]) fn(now)
    const t = shared.t.value
    const playing = shared.playing.value
    const views = viewsAt(t)
    // playing: the plan's times ahead at their levels; at rest the next time's coarse bricks,
    // loaded after those of the time shown
    const next = playing
      ? ahead.map((n) => viewsAt(n))
      : t + 1 < source.written()
        ? [viewsAt(t + 1, MOVING_LEVELS)]
        : []
    e.frame(views, next, { playing })
    for (const fn of [...frameListeners]) fn()
    const s = e.stats()
    const failed =
      s.failed === 1 ? 'A brick failed to load' : `${String(s.failed)} bricks failed to load`
    const said = s.deviceLost
      ? `The GPU was lost (${s.deviceLost}): reload, with a smaller budget (MiB) where it repeats.`
      : s.failed > 0
        ? errorSentence(`${failed}: ${s.lastFailure}`)
        : ''
    reported.value = said
    note.value = errorSentence(e.budgetNote)
    // what the panels say of their pictures: read off the engine (it counts as it draws)
    const told = new Map<number, readonly string[]>()
    let changed = false
    for (const id of views.keys()) {
      const now = panelSentences(e.restCut(id), e.notesOf(id), playing)
      const was = sentences.value.get(id)
      const same = was?.length === now.length && was.every((x, k) => x === now[k])
      told.set(id, same ? was : now)
      if (!same) changed = true
    }
    if (changed || told.size !== sentences.value.size) sentences.value = told
  }

  const hook: VoxelEngineHook = {
    ready: false,
    stats: () => engine.value?.stats(),
    turn(degrees) {
      const o = shared.orbit?.current
      if (o) shared.orbit?.set({ ...o, yaw: o.yaw + (degrees * Math.PI) / 180 })
    },
    setTime(t) {
      shared.t.value = t
    },
    time: () => shared.t.value,
    residentImages: () => engine.value?.residentImages() ?? [],
    shownAt: (t) =>
      options
        .panels()
        .every((p) => (engine.value?.residentAt(p.store, source.imageOf(p.key), t) ?? 0) > 0),
    readyAt: (t) => options.panels().every((p) => ready(p, t)),
    playback: () => ({
      ...options.played(),
      playing: shared.playing.value,
      coarser: levelAt(shared.t.value),
      ahead: ahead.length,
    }),
    cutOf(i) {
      const p = options.panels()[i]
      const e = engine.value
      return p && e ? e.cut(new Map([[idOf(p), viewOf(p)]])) : 0
    },
    drawnLog(i) {
      const p = options.panels()[i]
      return p ? engine.value?.drawnLog(idOf(p)) : undefined
    },
    isoShown(i) {
      const p = options.panels()[i]
      return p ? (engine.value?.isoShown(idOf(p)) ?? false) : false
    },
    async isoVertices(i) {
      const p = options.panels()[i]
      return p && engine.value ? engine.value.isoVertices(idOf(p)) : 0
    },
    rangeOf: (i) => options.panels()[i]?.range,
    screenOf(i, at) {
      const p = options.panels()[i]
      return p ? engine.value?.screenOf(idOf(p), viewOf(p), at) : undefined
    },
    clipOf(i) {
      const p = options.panels()[i]
      return p ? viewOf(p).clip : undefined
    },
  }

  let alive = true
  VoxelEngine.create(options.budget * 1024 ** 2).then(
    (e) => {
      if (!alive) {
        e.destroy()
        return
      }
      e.onCoarseBrick = gather
      try {
        e.addStore(source.store, source.location)
      } catch (error) {
        failure.value = errorSentence(error)
        e.destroy()
        return
      }
      engine.value = e
      window.voxelEngine = hook
      hook.ready = true
      raf = requestAnimationFrame(frame)
    },
    (error: unknown) => {
      if (alive) failure.value = errorSentence(error)
    },
  )

  onBeforeUnmount(() => {
    alive = false
    cancelAnimationFrame(raf)
    offCamera()
    offOrbit?.()
    frameListeners.clear()
    beforeListeners.clear()
    if (window.voxelEngine === hook) delete window.voxelEngine
    engine.value?.destroy()
    engine.value = undefined
  })

  return {
    engine,
    idOf,
    viewOf,
    ready,
    driver,
    beforeFrame(fn) {
      beforeListeners.add(fn)
      return () => beforeListeners.delete(fn)
    },
    attach(id, canvas) {
      engine.value?.attach(id, canvas)
      attached.add(id)
    },
    detach(id) {
      attached.delete(id)
      engine.value?.detach(id)
    },
    onFrame(fn) {
      frameListeners.add(fn)
      return () => frameListeners.delete(fn)
    },
    sample,
    trouble,
    note,
    sentencesOf: (p) => sentences.value.get(idOf(p)) ?? [],
    tap(id, at) {
      tapped = { id, at }
    },
    tapOf: (id) => (tapped?.id === id ? tapped.at : undefined),
    untap(id) {
      if (id === undefined || tapped?.id === id) tapped = undefined
    },
    turning,
    turn(on) {
      turning.value = on
    },
  }
}
