// A view panel: one selected variable (a field or a cell value) with its own colormap and range,
// the frame of the time shown, the range over all written times, the value at the probe and the
// time course of the pinned point. The time, the probe and the pinned point are the viewer's,
// shared by all panels; so is the loader of frames, which loads a frame asked for by two panels
// once. A panel lives in an effect scope of its own: `dispose()` stops its watchers and cancels
// its loads.
import { computed, effectScope, reactive, ref, shallowRef, watch, type Ref } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import { perTriangle } from '../gpu/geometry'
import type { ResultSource } from '../source/types'
import { extent, layerKey, type FrameLoader, type Layer } from './frames'
import { interpolate, type Hit } from './locate'
import { resolveRange, unionOf, type RangeMode } from './range'
import type { CoursePoint, MeshValues } from './types'

/** What the panels share: the source, its loader, the time, the probe and the pinned point. */
export interface PanelContext {
  source: ResultSource
  loader: FrameLoader
  /** The cell of each fine triangle (-1: none). */
  cellIndex: Int32Array
  written: Ref<number>
  /** The time index shown. */
  t: Ref<number>
  hoverHit: Ref<Hit | undefined>
  pinHit: Ref<Hit | undefined>
  /** A load failed (a cancelled one too: the viewer tells them apart). */
  fail: (error: unknown) => void
  /** The frame of a panel loaded: a failure shown before is over. */
  loaded: () => void
}

/** The frame on a panel's canvas. */
export interface Frame {
  layer: Layer
  t: number
  values: Float64Array
  extent: [number, number] | undefined
}

/** `field:S@3`: a frame as a string, what the canvas reports once it is on the screen. */
export function frameKey(layer: Layer | undefined, t: number): string {
  return layer ? `${layerKey(layer)}@${String(t)}` : ''
}

/** The layer of a key (`field:S`, `cells:protein`). */
export function layerOf(key: string): Layer | undefined {
  const [kind, ...id] = key.split(':')
  return kind === 'field' || kind === 'cells' ? { kind, id: id.join(':') } : undefined
}

/** The value of `values` (of `layer`) at `hit`. */
export function sample(
  layer: Layer,
  values: Float64Array,
  hit: Hit,
  cellIndex: Int32Array,
): number {
  if (layer.kind === 'field') return interpolate(hit, values)
  const i = cellIndex[hit.triangle] ?? -1
  return i < 0 ? NaN : (values[i] ?? NaN)
}

/** A panel; `layer` stays the same for its life (another variable is another panel). */
export function createPanel(key: string, layer: Layer, ctx: PanelContext) {
  const scope = effectScope(true)
  const panel = scope.run(() => panelState(key, layer, ctx))
  if (!panel) throw new Error('the panel was not made')
  return reactive({
    ...panel.state,
    dispose: () => {
      panel.stop()
      scope.stop()
    },
  })
}

export type Panel = ReturnType<typeof createPanel>

function panelState(key: string, layer: Layer, ctx: PanelContext) {
  const { source, loader, cellIndex, written, t } = ctx
  const colormap = ref<ColormapName>('viridis')
  const rangeMode = ref<RangeMode>('all')
  const fixed = ref<[number, number]>([0, 1])

  // the frame on the canvas: the one of the slider's time once it is loaded
  const frame = shallowRef<Frame>()
  const frameLoading = ref(false)
  /** What the canvas shows: the frame's key and its range (`lo,hi`), once on the screen. */
  const drawn = ref('')
  const drawnRange = ref('')

  /** The values for the canvas: nodal for a field, one per triangle for a cell value. */
  const meshValues = computed<MeshValues | undefined>(() => {
    const f = frame.value
    if (!f) return undefined
    const k = frameKey(f.layer, f.t)
    if (f.layer.kind === 'field') return { key: k, kind: 'nodal', data: f.values }
    return { key: k, kind: 'element', data: perTriangle(cellIndex, f.values) }
  })

  let frameController: AbortController | undefined
  /** The frame being loaded for the canvas. */
  let loadingKey = ''
  watch(
    [t, written],
    ([time, w]) => {
      // more times written: the load of this frame goes on
      if (frameController && loadingKey === frameKey(layer, time)) return
      frameController?.abort()
      frameController = undefined
      frameLoading.value = false
      if (time >= w) return
      if (frame.value && frameKey(frame.value.layer, frame.value.t) === frameKey(layer, time)) {
        return
      }
      const show = (values: Float64Array) => {
        frame.value = { layer, t: time, values, extent: extent(values) }
      }
      const hit = loader.peek(layer, time)
      if (hit) {
        show(hit)
        return
      }
      const controller = new AbortController()
      frameController = controller
      loadingKey = frameKey(layer, time)
      frameLoading.value = true
      loader
        .load(layer, time, { signal: controller.signal, urgent: true })
        .then((values) => {
          if (controller.signal.aborted) return
          ctx.loaded()
          show(values)
        })
        .catch(ctx.fail)
        .finally(() => {
          if (frameController !== controller) return
          frameController = undefined
          frameLoading.value = false
        })
    },
    { immediate: true },
  )

  // the range over all written times: every frame of the layer, loaded in the background; when
  // more times are written, only those load, and their extents join the known one
  const allExtent = shallowRef<[number, number]>()
  const allProgress = ref<[number, number]>()
  let allController: AbortController | undefined
  /** The extent of the layer's times `0 .. upTo - 1`, once all of them were loaded. */
  let allKnown: { upTo: number; extent: [number, number] | undefined } | undefined
  watch(
    [written, rangeMode],
    ([w, mode]) => {
      allController?.abort()
      allController = undefined
      if (mode !== 'all') {
        allProgress.value = undefined
        return
      }
      const known = allKnown ?? { upTo: 0, extent: undefined }
      if (known.upTo >= w) {
        allExtent.value = known.extent
        allProgress.value = undefined
        return
      }
      const controller = new AbortController()
      allController = controller
      const times = Array.from({ length: w - known.upTo }, (_, k) => known.upTo + k)
      let done = known.upTo + times.filter((k) => loader.extent(layer, k) !== undefined).length
      allProgress.value = [done, w]
      Promise.all(
        times.map(async (k) => {
          if (loader.extent(layer, k) !== undefined) return
          await loader.load(layer, k, { signal: controller.signal })
          done++
          if (!controller.signal.aborted) allProgress.value = [done, w]
        }),
      )
        .then(() => {
          if (controller.signal.aborted) return
          const union = unionOf([
            known.extent ?? null,
            ...times.map((k) => loader.extent(layer, k) ?? null),
          ])
          allKnown = { upTo: w, extent: union }
          allExtent.value = union
          allProgress.value = undefined
        })
        .catch(ctx.fail)
    },
    { immediate: true },
  )

  const range = computed(() =>
    resolveRange({
      mode: rangeMode.value,
      frame: frame.value?.extent,
      all: allExtent.value,
      fixed: fixed.value,
    }),
  )

  const rangeNote = computed(() => {
    if (rangeMode.value === 'fixed') return 'Fixed range'
    if (rangeMode.value === 'time') return 'Range of this time'
    const progress = allProgress.value
    if (progress)
      return `Range of all times: loading ${String(progress[0])} of ${String(progress[1])}`
    return `Range of all ${String(written.value)} times`
  })

  /** The value under the probe at the time shown. */
  const probeValue = computed(() => {
    const f = frame.value
    const hit = ctx.hoverHit.value
    if (!f || !hit) return undefined
    const v = sample(f.layer, f.values, hit, cellIndex)
    return Number.isNaN(v) ? undefined : v
  })

  // the time course of the pinned point: a new point starts again, more times add to it
  const course = shallowRef<CoursePoint[]>([])
  const courseProgress = ref<[number, number]>()
  let courseController: AbortController | undefined
  let courseKnown: { hit: Hit; points: CoursePoint[] } | undefined
  watch(
    [ctx.pinHit, written],
    ([hit, w]) => {
      courseController?.abort()
      courseController = undefined
      courseProgress.value = undefined
      if (courseKnown?.hit !== hit) {
        courseKnown = undefined
        course.value = []
      }
      if (!hit) return
      const have = courseKnown?.points ?? []
      if (have.length >= w) return
      const controller = new AbortController()
      courseController = controller
      let done = have.length
      courseProgress.value = [done, w]
      Promise.all(
        Array.from({ length: w - have.length }, async (_, i) => {
          const k = have.length + i
          const values = await loader.load(layer, k, { signal: controller.signal })
          done++
          if (!controller.signal.aborted) courseProgress.value = [done, w]
          return { t: k, time: source.times[k] ?? 0, value: sample(layer, values, hit, cellIndex) }
        }),
      )
        .then((points) => {
          if (controller.signal.aborted) return
          courseKnown = { hit, points: [...have, ...points] }
          course.value = courseKnown.points
          courseProgress.value = undefined
        })
        .catch(ctx.fail)
    },
    { immediate: true },
  )

  /** The canvas shows the frame of the time shown, in the range asked for. */
  const current = computed(() => {
    const r = range.value
    return (
      drawn.value === frameKey(layer, t.value) &&
      drawnRange.value === `${String(r[0])},${String(r[1])}`
    )
  })

  /** On the screen: the values of `k` in the range `r` (`lo,hi`). */
  function onDrawn(k: string, r: string): void {
    drawn.value = k
    drawnRange.value = r
  }

  function stop(): void {
    for (const c of [frameController, allController, courseController]) c?.abort()
  }

  return {
    state: {
      key,
      layer,
      colormap,
      rangeMode,
      fixed,
      frame,
      frameLoading,
      meshValues,
      range,
      rangeNote,
      probeValue,
      course,
      courseProgress,
      drawn,
      drawnRange,
      current,
      onDrawn,
    },
    stop,
  }
}
