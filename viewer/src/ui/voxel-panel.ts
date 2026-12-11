// A view panel of a voxel store: one variable (an image of the store) with its colormap and range,
// what its canvas shows (VoxelView.vue reports it once the voxel engine has drawn it whole), the
// probe and the time courses (none yet). Its range needs no read: "Auto, this time" is the stored
// range of the finest level written at every time, at the time shown, and "Auto, all times" their
// union (the source's `extent`, from the store's metadata); a store still being written widens it
// as its times arrive. A panel lives in an effect scope of its own: `dispose()` stops it.
import { computed, effectScope, reactive, ref, shallowRef, watch, type Ref } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import type { VoxelSource } from '../source/types'
import type { ValueSample } from '../../voxel/ui/ranges'
import { resolveRange, round3 } from './range'
import type { Scale } from './session'
import type { CoursePoint, PanelModel } from './types'

/** What the panels of a voxel store share. */
export interface VoxelPanelContext {
  source: VoxelSource
  /** The time index shown. */
  t: Ref<number>
  /** The colormap and range mode of each variable, kept for the session: read and written. */
  scales: Record<string, Scale>
  /** The sample of the values of variable `key` (its coarsest bricks), once they arrived. */
  sample(key: string): ValueSample | undefined
  /** The slice shown (`z:40`, or in 3D `3d:z:40:below`): what a canvas reports it drew. */
  slice: Ref<string>
  /** Whether the bricks panel `p` wants of time `t` have arrived, at the level it plays at. */
  ready(p: PanelModel, t: number): boolean
}

/** A variable the same at every time: the perfusion's and the other properties. */
export function isSteadyKey(key: string): boolean {
  return key.startsWith('flow:') || key.startsWith('property:')
}

/**
 * `field:ged@3`: what the canvas of variable `key` reports once it shows time index `t`, as a
 * mesh panel's frame (`frameKey`); a steady variable without its time (`flow:pressure`).
 */
export function voxelDrawnKey(key: string, t: number): string {
  return isSteadyKey(key) ? key : `${key}@${String(t)}`
}

/** A voxel panel: the shell's `PanelModel`, and what its canvas reports (`onDrawn`). */
export type VoxelPanel = PanelModel & {
  /** On the screen: what `key` drew (`field:ged@3`), in the range `lo,hi`, on the slice. */
  onDrawn(key: string, range: string, slice: string): void
}

/** The panel of variable `key` of the store of `ctx`; `key` stays its own for its life. */
export function createVoxelPanel(key: string, ctx: VoxelPanelContext): VoxelPanel {
  const scope = effectScope(true)
  const panel = scope.run(() => panelState(key, ctx))
  if (!panel) throw new Error('the panel was not made')
  const model: VoxelPanel = reactive({
    ...panel.state,
    ready: (time: number) => ctx.ready(model, time),
    dispose: () => {
      panel.stop()
      scope.stop()
    },
  })
  return model
}

function panelState(key: string, ctx: VoxelPanelContext) {
  const { source, t } = ctx
  const steady = isSteadyKey(key)
  // as the session left them for this variable, else viridis over all times
  const kept = ctx.scales[key]
  const colormap = ref<ColormapName>(kept?.colormap ?? 'viridis')
  const rangeMode = ref(kept?.rangeMode ?? 'all')
  // fixed in the session: from this store's range at the time shown (its own numbers)
  const fixed = ref<[number, number]>(kept?.rangeMode === 'fixed' ? [NaN, NaN] : [0, 1])
  watch([colormap, rangeMode], ([c, m]) => {
    ctx.scales[key] = { colormap: c, rangeMode: m }
  })

  // the stored ranges at the time shown and over all times written, read again as the store
  // grows (a run still writes it)
  const written = ref(source.written())
  const atTime = shallowRef(source.extent(key, t.value))
  const allTimes = shallowRef(source.extent(key, 'all'))
  function read(): void {
    written.value = source.written()
    atTime.value = source.extent(key, t.value)
    allTimes.value = source.extent(key, 'all')
  }
  watch(t, read)
  const off = source.on('change', read)
  watch(
    atTime,
    (e) => {
      if (e && !Number.isFinite(fixed.value[0])) fixed.value = [round3(e[0]), round3(e[1])]
    },
    { immediate: true },
  )
  const range = computed(() =>
    resolveRange({
      mode: rangeMode.value,
      frame: atTime.value,
      all: allTimes.value,
      fixed: fixed.value,
    }),
  )
  const rangeNote = computed(() => {
    if (rangeMode.value === 'fixed') return 'Fixed range'
    if (steady) return 'Steady: the same at every time'
    if (rangeMode.value === 'time') return 'Range of this time'
    return `Range of all ${String(written.value)} times`
  })

  const drawn = ref('')
  const drawnRange = ref('')
  const drawnSlice = ref('')
  /** The canvas shows the time shown, in the range and on the slice asked for. */
  const current = computed(() => {
    const r = range.value
    return (
      drawn.value === voxelDrawnKey(key, t.value) &&
      drawnRange.value === `${String(r[0])},${String(r[1])}` &&
      drawnSlice.value === ctx.slice.value
    )
  })
  function onDrawn(k: string, r: string, s: string): void {
    drawn.value = k
    drawnRange.value = r
    drawnSlice.value = s
  }

  return {
    state: {
      key,
      store: 0,
      colormap,
      rangeMode,
      fixed,
      log: false,
      range,
      rangeNote,
      probeValue: undefined as number | undefined,
      courses: shallowRef<Record<string, CoursePoint[]>>({}),
      courseProgress: undefined as [number, number] | undefined,
      // the ranges come with the store's metadata: nothing to read
      scanning: false,
      drawn,
      drawnRange,
      drawnSlice,
      current,
      onDrawn,
      // the voxel engine loads the next times itself, at the level playback can keep
      prefetch: () => undefined,
      stopAhead: () => undefined,
    },
    stop: off,
  }
}
