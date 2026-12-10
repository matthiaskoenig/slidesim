// The voxel part of the shell (ResultViewer.vue) for a voxel store: the one voxel engine of the
// page (voxel/render/engine.ts), made on the store's opening with an atlas of `budget` MiB, which
// reads the bricks through the source's opened store; the frame loop, which hands the engine the panels'
// views each animation frame (the next output time's coarse bricks loaded ahead); the samples of
// the images' values from the coarsest bricks of the first picture (`onCoarseBrick`); and each
// panel's view of the engine (`PanelView`) from the shell's state: the 2D slice of the slice bar
// under the shared camera, or in the 3D view the volume or the iso-surfaces under the shared orbit,
// cut by the slice's plane, with the vessel trees as tubes. The engine's test hook is
// `window.voxelEngine`.
import { computed, onBeforeUnmount, ref, shallowRef, type Ref, type ShallowRef } from 'vue'
import type { Vec3 } from '../gpu3d/orbit'
import type { VoxelSource } from '../source/types'
import type { BrickKey } from '../../voxel/bricks/key'
import { gridBox, MOVING_LEVELS, VoxelEngine, type PanelView } from '../../voxel/render/engine'
import { imageOf, levelBricks } from '../../voxel/store/meta'
import { defaultExtinction, valueSample, type ValueSample } from '../../voxel/ui/ranges'
import { errorSentence } from './notices'
import type { PanelModel, ShellState } from './types'
import { keptBox } from './view3d'

/** The atlas's budget when none is asked for, MiB. */
export const DEFAULT_BUDGET = 256

export interface VoxelShellOptions {
  /** The GPU atlas's budget, MiB. */
  budget: number
  /** The panels, in their order. */
  panels: () => readonly PanelModel[]
  /** The levels of the iso-surfaces of panel `p` (the shell's, of its colour range). */
  iso: (p: PanelModel) => number[]
}

/** The voxel shell: the engine, the panels' views and canvases, what goes wrong. */
export interface VoxelShell {
  /** The engine, once made. */
  engine: ShallowRef<VoxelEngine | undefined>
  /** The engine's id of panel `p`'s canvas: the same for the panel's life. */
  idOf(p: PanelModel): number
  /** Panel `p`'s view at the time shown (or `time`), `coarser` levels coarser than at rest. */
  viewOf(p: PanelModel, time?: number, coarser?: number): PanelView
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
}

/** The test hook of the engine of the shell: the timing gates and the e2e tests read it. */
export interface VoxelEngineHook {
  ready: boolean
  stats(): ReturnType<VoxelEngine['stats']> | undefined
  /** Turns the orbit of the 3D view by `degrees` about the vertical. */
  turn(degrees: number): void
  setTime(t: number): void
  residentImages(): string[]
  /** Every panel's image has a brick of time `t` on the GPU. */
  shownAt(t: number): boolean
  /** Every brick the panels want of time `t` has arrived. */
  readyAt(t: number): boolean
  playback(): { playing: boolean; coarser: number; ahead: number; note: string }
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

  // a sample of each image's values: its coarsest level at the first time whose coarsest bricks
  // all arrived (the first picture's own bricks: no read of their own)
  const samples = shallowRef(new Map<string, ValueSample>())
  const gathering = new Map<string, { time: number; bricks: Set<string>; values: number[] }>()
  function gather(k: BrickKey, data: Float32Array | 'absent'): void {
    if (samples.value.has(k.image)) return
    const level = imageOf(source.meta, k.image)?.levels[k.level]
    if (!level) return
    let got = gathering.get(k.image)
    if (!got) gathering.set(k.image, (got = { time: k.time, bricks: new Set(), values: [] }))
    if (got.time !== k.time) return
    const id = `${String(k.x)},${String(k.y)},${String(k.z)}`
    if (got.bricks.has(id)) return
    got.bricks.add(id)
    if (data !== 'absent') for (const v of data) if (Number.isFinite(v)) got.values.push(v)
    const [bx, by, bz] = levelBricks(level)
    if (got.bricks.size < bx * by * bz) return
    gathering.delete(k.image)
    if (got.values.length > 0) {
      samples.value = new Map(samples.value).set(k.image, valueSample(got.values))
    }
  }
  const sample = (key: string) => samples.value.get(source.imageOf(key))

  function viewOf(p: PanelModel, time = shared.t.value, coarser = 0): PanelView {
    const image = source.imageOf(p.key)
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
      log: p.log,
      colormap: p.colormap,
      extinction,
      ...(samples.value.has(image) ? {} : { sample: true }),
      ...(view === 'iso' ? { iso: { levels: options.iso(p) } } : {}),
      ...(kept ? { clip: { min: kept.min, max: kept.max } } : {}),
      // the vessel trees as tubes coloured by their lumen, until the Lines bar chooses
      ...(is3d && source.caps.vessels ? { vessels: { style: 'tubes', colour: 'lumen' } } : {}),
      ...(coarser > 0 ? { coarser } : {}),
    }
  }

  /** The panels whose canvases are attached, by their ids, at `time`, `coarser` levels coarser. */
  function viewsAt(time: number, coarser = 0): Map<number, PanelView> {
    const views = new Map<number, PanelView>()
    for (const p of options.panels()) {
      const id = idOf(p)
      if (attached.has(id)) views.set(id, viewOf(p, time, coarser))
    }
    return views
  }

  const frameListeners = new Set<() => void>()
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
    const t = shared.t.value
    const views = viewsAt(t)
    // the next time's coarse bricks, loaded after those of the time shown
    const next = t + 1 < source.written() ? [viewsAt(t + 1, MOVING_LEVELS)] : []
    e.frame(views, next, { playing: shared.playing.value })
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
    residentImages: () => engine.value?.residentImages() ?? [],
    shownAt: (t) =>
      options
        .panels()
        .every((p) => (engine.value?.residentAt(p.store, source.imageOf(p.key), t) ?? 0) > 0),
    readyAt: (t) => engine.value?.ready(viewsAt(t)) ?? false,
    playback: () => ({ playing: shared.playing.value, coarser: 0, ahead: 1, note: '' }),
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
    if (window.voxelEngine === hook) delete window.voxelEngine
    engine.value?.destroy()
    engine.value = undefined
  })

  return {
    engine,
    idOf,
    viewOf,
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
  }
}
