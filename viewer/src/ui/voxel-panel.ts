// A view panel of a voxel store: one variable (an image of the store) with its colormap and range,
// what its canvas shows (VoxelView.vue reports it once the voxel engine has drawn it whole), the
// probe and the time courses (none yet). The probe's value is the store's at the probe's point at
// the time shown, of the finest level written then (the source's `valueAt`, from the bricks on the
// host): each new point or time aborts the read before it; a new time drops the value shown at
// once, a new point, or the store growing, keeps it until the next arrives (of the same time,
// naming its level). None off the grid, NaN where the store holds no value. Its range needs no
// read: "Auto, this time" is the stored range of the finest level written at every time, at the
// time shown, and "Auto, all times" their union (the source's `extent`, from the store's metadata);
// a store still being written widens it as its times arrive. A low end of a single voxel's few
// molecules (six decades and more below the high end) reads as the zero it is. Its scale is linear
// or log as the user chose, else as a sample of its image's values has it (ranges.ts
// `defaultRange`: log where their bulk spans more than three decades; the sample of the last time
// written, voxel-sample.ts); a log scale of a range from 0 starts at the bulk's low end
// (`bulkLow`), three decades below the high end without it. A panel lives in an effect scope of its
// own: `dispose()` stops it.
import { computed, effectScope, reactive, ref, shallowRef, watch, type Ref } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import type { VoxelSource } from '../source/types'
import { bulkLow, defaultRange, type ValueSample } from '../../voxel/ui/ranges'
import { allTimesNote, logRange, resolveRange, round3, scaleNote, scaleOf } from './range'
import type { Scale } from './session'
import type { Point } from './pins'
import { isAbort } from './frames'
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
  /** The probe's point (on the slice's plane in a 3D store), um; none without a pointer. */
  probe: Readonly<Ref<Point | undefined>>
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
  /**
   * Whether its colour scale is settled: chosen (by the user or the session), or decided by its
   * image's sample, which has arrived. Until then the panel waits for the sample before it draws
   * (a while: voxel-shell.ts `SAMPLE_HOLD_MS`).
   */
  scaleKnown: boolean
  /** On the screen: what `key` drew (`field:ged@3`), in the range `lo,hi`, on the slice, scale. */
  onDrawn(key: string, range: string, slice: string, scale: string): void
}

/**
 * A stored range whose low end is a single voxel's few molecules (above 0, six decades and more
 * below the high end: 1e-40 of 0.5) from 0, the zero it is (as `defaultRange`).
 */
function fromZero(e: [number, number] | undefined): [number, number] | undefined {
  return e && e[0] > 0 && e[0] < e[1] * 1e-6 ? [0, e[1]] : e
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
  // as the session left them for this variable, else viridis over all times, in the scale the
  // image's sample has
  const kept = ctx.scales[key]
  const colormap = ref<ColormapName>(kept?.colormap ?? 'viridis')
  const rangeMode = ref(kept?.rangeMode ?? 'all')
  // fixed in the session: from this store's range at the time shown (its own numbers)
  const fixed = ref<[number, number]>(kept?.rangeMode === 'fixed' ? [NaN, NaN] : [0, 1])
  /** The scale the user chose; undefined: the sample's (`defaultRange`). */
  const chosenLog = ref<boolean | undefined>(kept?.log)
  const image = source.imageOf(key)
  const sample = computed(() => ctx.sample(key))
  const log = computed({
    get: () =>
      chosenLog.value ??
      (sample.value ? defaultRange(source.meta, image, sample.value).log : false),
    set: (on: boolean) => (chosenLog.value = on),
  })
  const scaleKnown = computed(() => chosenLog.value !== undefined || sample.value !== undefined)
  watch([colormap, rangeMode, chosenLog], ([c, m, l]) => {
    ctx.scales[key] = { colormap: c, rangeMode: m, ...(l === undefined ? {} : { log: l }) }
  })

  // the stored ranges at the time shown and over all times written, read again as the store
  // grows (a run still writes it)
  const written = ref(source.written())
  const atTime = shallowRef(fromZero(source.extent(key, t.value)))
  const allTimes = shallowRef(fromZero(source.extent(key, 'all')))
  function read(): void {
    written.value = source.written()
    atTime.value = fromZero(source.extent(key, t.value))
    allTimes.value = fromZero(source.extent(key, 'all'))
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
  /** The range of the mode, linear. */
  const linearRange = computed(() =>
    resolveRange({
      mode: rangeMode.value,
      frame: atTime.value,
      all: allTimes.value,
      fixed: fixed.value,
    }),
  )
  // in log, from 0 or below: from the bulk's low end (the sample's 1st percentile above 0), at
  // most six decades below the high end; without it (no sample yet, or none of its values above
  // 0 below the high end) three decades below the high end
  const logScale = computed(() => {
    const linear = linearRange.value
    const bulk = bulkLow(sample.value, linear[1])
    return logRange(linear, bulk === undefined ? undefined : Math.max(bulk, linear[1] * 1e-6), 3)
  })
  const range = computed(() => (log.value ? logScale.value.range : linearRange.value))
  const rangeNote = computed(() => {
    const scale = scaleNote(logScale.value, log.value, "the bulk's low end")
    const made = (() => {
      if (rangeMode.value === 'fixed') return 'Fixed range'
      if (steady) return 'Steady: the same at every time'
      if (rangeMode.value === 'time') return 'Range of this time'
      return allTimesNote(written.value)
    })()
    return scale ? `${made}, ${scale}` : made
  })

  const drawn = ref('')
  const drawnRange = ref('')
  const drawnSlice = ref('')
  const drawnScale = ref('')
  /** The canvas shows the time shown, in the range and scale and on the slice asked for. */
  const current = computed(() => {
    const r = range.value
    return (
      drawn.value === voxelDrawnKey(key, t.value) &&
      drawnRange.value === `${String(r[0])},${String(r[1])}` &&
      drawnSlice.value === ctx.slice.value &&
      drawnScale.value === scaleOf(r, log.value)
    )
  })
  function onDrawn(k: string, r: string, s: string, scale: string): void {
    drawn.value = k
    drawnRange.value = r
    drawnSlice.value = s
    drawnScale.value = scale
  }

  // the probe: the value at its point at the time shown, read again as either changes, and as
  // the store grows (a finer level may be written since). A value is always of the time shown: a
  // new time drops it at once (the row reads until its own arrives); a pointer move, or a growth,
  // keeps it until the next arrives (of the same time, and naming its level)
  /** The last value read, and the time index it was read at. */
  const probed = shallowRef<{ got: { value: number; level: number } | undefined; t: number }>()
  /** A read is in flight. */
  const pending = ref(false)
  /** What was read, where it is of the time shown. */
  const probeNow = computed(() => (probed.value?.t === t.value ? probed.value.got : undefined))
  const probeValue = computed(() => probeNow.value?.value)
  const probeLevel = computed(() => {
    const got = probeNow.value
    return got && !Number.isNaN(got.value) ? got.level : undefined
  })
  const probeReading = computed(
    () => ctx.probe.value !== undefined && (pending.value || probed.value?.t !== t.value),
  )
  let probing: AbortController | undefined
  function probe(): void {
    const at = ctx.probe.value
    const time = t.value
    const before = probing
    probing = undefined
    if (!at) {
      before?.abort()
      probed.value = undefined
      pending.value = false
      return
    }
    pending.value = true
    const mine = new AbortController()
    probing = mine
    source.valueAt(key, time, [at[0], at[1], at[2] ?? 0], mine.signal).then(
      (got) => {
        if (probing !== mine) return
        probing = undefined
        probed.value = { got, t: time }
        pending.value = false
      },
      (error: unknown) => {
        if (probing !== mine || isAbort(error)) return
        probing = undefined
        probed.value = { got: undefined, t: time }
        pending.value = false
      },
    )
    // after the new read has asked for its bricks: a brick both want is read on, not again
    before?.abort()
  }
  watch([ctx.probe, t], probe, { immediate: true })
  const offProbe = source.on('change', probe)

  return {
    state: {
      key,
      store: 0,
      colormap,
      rangeMode,
      fixed,
      log,
      scaleKnown,
      range,
      rangeNote,
      probeValue,
      probeLevel,
      probeReading,
      courses: shallowRef<Record<string, CoursePoint[]>>({}),
      courseProgress: undefined as [number, number] | undefined,
      // the ranges come with the store's metadata: nothing to read
      scanning: false,
      drawn,
      drawnRange,
      drawnSlice,
      drawnScale,
      current,
      onDrawn,
      // the voxel engine loads the next times itself, at the level playback can keep
      prefetch: () => undefined,
      stopAhead: () => undefined,
    },
    stop: () => {
      off()
      offProbe()
      probing?.abort()
      probing = undefined
    },
  }
}
