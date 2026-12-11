// A view panel: one selected variable (a field or a cell value) with its own colormap and range,
// the frame of the time shown, the range over all written times (from the stored extents,
// widened as the times arrive),
// the value at the probe and the time courses of the pinned points. The time, the probe and the
// pinned points are the viewer's, shared by all panels; so is the loader of frames, which loads a
// frame asked for by two panels once. A panel lives in an effect scope of its own: `dispose()`
// stops its watchers and cancels its loads.
import { computed, effectScope, reactive, ref, shallowRef, watch, type Ref } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import { perTriangle } from '../gpu/geometry'
import type { LayerId, Property, MeshSource } from '../source/types'
import { extent, frameKey as keyOfFrame, isSteady, type FrameLoader, type Layer } from './frames'
import { interpolate, type Hit } from './locate'
import { placementOf } from './properties'
import {
  allTimesNote,
  leastPositive,
  logRange,
  rangeOfAllTimes,
  resolveRange,
  round3,
  scaleNote,
  scaleOf,
  unionOf,
} from './range'
import type { Scale } from './session'
import { throttle } from './throttle'
import type { CoursePoint, MeshValues } from './types'

/** A pinned point where the mesh has it. */
export interface PinnedHit {
  key: string
  hit: Hit
}

/** What the panels share: the source, its loader, the time, the probe and the pinned points. */
export interface PanelContext {
  source: MeshSource
  loader: FrameLoader
  /** The cell of each fine triangle (-1: none). */
  cellIndex: Int32Array
  written: Ref<number>
  /** The time index shown. */
  t: Ref<number>
  /** The slice shown of a 3D result (`z:150`, plane.ts `formatSlice`); empty in 2D. */
  slice: Ref<string>
  hoverHit: Ref<Hit | undefined>
  /** The pinned points, by number: each its key (`pinKey`) and its place in the mesh. */
  pins: Ref<PinnedHit[]>
  /** A load failed (a cancelled one too: the viewer tells them apart). */
  fail: (error: unknown) => void
  /** The frame of a panel loaded: a failure shown before is over. */
  loaded: () => void
  /** The colormap and range of each variable, kept for the session: read and written. */
  scales: Record<string, Scale>
}

/** The lines of the time courses grow at most this often while their times arrive, ms. */
export const COURSE_MS = 100

/** The frame on a panel's canvas. */
export interface Frame {
  layer: Layer
  t: number
  values: Float64Array
  extent: [number, number] | undefined
  /** The least of its values above 0 (none: undefined), where a log scale starts. */
  leastPositive: number | undefined
}

/**
 * `field:S@3`: a frame as a string, what the canvas reports once it is on the screen;
 * `flow:pressure` for the steady pressure, the same frame at every time.
 */
export function frameKey(layer: Layer | undefined, t: number): string {
  return layer ? keyOfFrame(layer, t) : ''
}

/** The layer of a key (`field:S`, `cells:protein`, `flow:pressure`, `property:zonation`). */
export function layerOf(key: string): Layer | undefined {
  const [kind, ...id] = key.split(':')
  return kind === 'field' || kind === 'cells' || kind === 'flow' || kind === 'property'
    ? { kind, id: id.join(':') }
    : undefined
}

/** The value of `values` (of `layer`, among the run's `properties`) at `hit`. */
export function sample(
  layer: Layer,
  values: Float64Array,
  hit: Hit,
  cellIndex: Int32Array,
  properties?: readonly Property[],
): number {
  const placement = placementOf(layer, properties)
  if (placement === 'vertex') return interpolate(hit, values)
  if (placement === 'cell') return values[hit.cell] ?? NaN
  const i = cellIndex[hit.cell] ?? -1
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
  const placement = placementOf(layer, source.properties)
  // as the session left them for this variable, else viridis over all times, linear
  const kept = ctx.scales[key]
  const colormap = ref<ColormapName>(kept?.colormap ?? 'viridis')
  const rangeMode = ref(kept?.rangeMode ?? 'all')
  // fixed in the session: from this store's first frame (until then, the frame's own range)
  const fixed = ref<[number, number]>(kept?.rangeMode === 'fixed' ? [NaN, NaN] : [0, 1])
  /** The scale the user chose; undefined: a mesh's default, linear. */
  const chosenLog = ref<boolean | undefined>(kept?.log)
  const log = computed({
    get: () => chosenLog.value ?? false,
    set: (on: boolean) => (chosenLog.value = on),
  })
  watch([colormap, rangeMode, chosenLog], ([c, m, l]) => {
    ctx.scales[key] = { colormap: c, rangeMode: m, ...(l === undefined ? {} : { log: l }) }
  })

  // the frame on the canvas: the one of the slider's time once it is loaded
  const frame = shallowRef<Frame>()
  const frameLoading = ref(false)
  /**
   * What the canvas shows: the frame's key, its range (`lo,hi`) and its slice (`z:150`), once on
   * the screen.
   */
  const drawn = ref('')
  const drawnRange = ref('')
  const drawnSlice = ref('')
  const drawnScale = ref('')

  /**
   * The values for the canvas: nodal for a field, one per triangle (or tetrahedron) for a cell
   * value or a property of the cells.
   */
  const meshValues = computed<MeshValues | undefined>(() => {
    const f = frame.value
    if (!f) return undefined
    const k = frameKey(f.layer, f.t)
    if (placement === 'vertex') return { key: k, kind: 'nodal', data: f.values }
    if (placement === 'cell') return { key: k, kind: 'element', data: f.values }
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
      // a steady layer is there before the first output time (a live run's setup)
      if (time >= w && !isSteady(layer)) return
      if (frame.value && frameKey(frame.value.layer, frame.value.t) === frameKey(layer, time)) {
        return
      }
      const show = (values: Float64Array) => {
        frame.value = {
          layer,
          t: time,
          values,
          extent: extent(values),
          leastPositive: leastPositive(values),
        }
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

  // the range over all written times: the union of the stored extents, which only widens. No
  // frame is loaded for it: the extents of all times of the layer are one read from the source.
  // More times written: the read is made again (and a read still going on is given up), so the
  // range covers every time written when it settles.
  const allExtent = shallowRef<[number, number]>()
  /** The layer whose extents the source stores: none for a steady one. */
  const stored: LayerId | undefined =
    layer.kind === 'field' || layer.kind === 'cells'
      ? { kind: layer.kind, id: layer.id }
      : undefined
  /** The range over all times is being read. */
  const scanning = ref(false)
  let allController: AbortController | undefined
  watch(frame, (f) => {
    if (f?.extent && !Number.isFinite(fixed.value[0])) {
      fixed.value = [round3(f.extent[0]), round3(f.extent[1])]
    }
  })
  watch(
    [written, rangeMode],
    ([w, mode]) => {
      allController?.abort()
      allController = undefined
      scanning.value = false
      // a steady layer's range over all times is that of its one frame
      if (mode !== 'all' || !stored) return
      const controller = new AbortController()
      allController = controller
      scanning.value = true
      rangeOfAllTimes(source, stored, w, controller.signal)
        .then((e) => {
          if (controller.signal.aborted) return
          const next = unionOf([allExtent.value ?? null, e ?? null])
          if (next && (next[0] !== allExtent.value?.[0] || next[1] !== allExtent.value[1])) {
            allExtent.value = next
          }
          scanning.value = false
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return
          scanning.value = false
          ctx.fail(error)
        })
    },
    { immediate: true },
  )

  /** The least value above 0 of the frames shown so far: where a log scale of them starts. */
  const leastShown = ref<number>()
  watch(frame, (f) => {
    const least = f?.leastPositive
    if (least !== undefined && !(least >= (leastShown.value ?? Infinity))) leastShown.value = least
  })
  /** The range of the mode, linear. */
  const linearRange = computed(() =>
    resolveRange({
      mode: rangeMode.value,
      frame: frame.value?.extent,
      all: allExtent.value,
      fixed: fixed.value,
    }),
  )
  // in log, from 0 or below: from the least value above 0 of the frame shown (of this time), or
  // of the frames shown so far (of all times, or fixed: the extents hold no such value)
  const range = computed(() =>
    log.value
      ? logRange(
          linearRange.value,
          rangeMode.value === 'time' ? frame.value?.leastPositive : leastShown.value,
        )
      : linearRange.value,
  )

  const rangeNote = computed(() => {
    const scale = scaleNote(linearRange.value, range.value, log.value, 'the least value above 0')
    const made = (() => {
      if (rangeMode.value === 'fixed') return 'Fixed range'
      if (isSteady(layer)) return 'Steady: the same at every time'
      if (rangeMode.value === 'time') return 'Range of this time'
      if (scanning.value) return 'Range of all times: reading'
      return allTimesNote(written.value)
    })()
    return scale ? `${made}, ${scale}` : made
  })

  /** The value under the probe at the time shown. */
  const probeValue = computed(() => {
    const f = frame.value
    const hit = ctx.hoverHit.value
    if (!f || !hit) return undefined
    const v = sample(f.layer, f.values, hit, cellIndex, source.properties)
    return Number.isNaN(v) ? undefined : v
  })

  // the time courses of the pinned points, by point. Each time loads once for all the points
  // which need it, without a place in the cache (`keep: false`: playback's frames stay there),
  // and only the values at the points are kept. A line grows as its times arrive (shown at most
  // every COURSE_MS), whatever the other points load meanwhile; a new point loads its times, a
  // new written time one load for all lines, and nothing loading is given up but by a stop.
  const courses = shallowRef<Record<string, CoursePoint[]>>({})
  const courseProgress = ref<[number, number]>()
  /** The values at each point by time index, as far as they are known. */
  const samples = new Map<string, number[]>()
  /** The cell each point's values were sampled in: another (a 3D point on a face) samples anew. */
  const sampledIn = new Map<string, number>()
  /** The times being loaded. */
  const pending = new Set<number>()
  let courseController = new AbortController()

  /** The lines as far as each is known from its first time on, and what is still to load. */
  function publishCourses(): void {
    const w = written.value
    const next: Record<string, CoursePoint[]> = {}
    let complete = w
    for (const p of ctx.pins.value) {
      const values = samples.get(p.key) ?? []
      let n = 0
      while (n < w && values[n] !== undefined) n++
      complete = Math.min(complete, n)
      const shown = courses.value[p.key]
      next[p.key] =
        shown?.length === n
          ? shown
          : values.slice(0, n).map((value, k) => ({ t: k, time: source.times[k] ?? 0, value }))
    }
    courses.value = next
    const done = ctx.pins.value.length === 0 ? w : complete
    courseProgress.value = done < w ? [done, w] : undefined
  }
  const publishSoon = throttle(publishCourses, COURSE_MS)

  /** Loads time `k` and keeps the values there of every point pinned when it arrives. */
  function loadTime(k: number): void {
    pending.add(k)
    const { signal } = courseController
    loader
      .load(layer, k, { signal, keep: false })
      .then((values) => {
        if (signal.aborted) return
        pending.delete(k)
        for (const p of ctx.pins.value) {
          let known = samples.get(p.key)
          if (!known) samples.set(p.key, (known = []))
          sampledIn.set(p.key, p.hit.cell)
          known[k] ??= sample(layer, values, p.hit, cellIndex, source.properties)
        }
        if (pending.size === 0) {
          publishSoon.cancel()
          publishCourses()
        } else publishSoon()
      })
      .catch((error: unknown) => {
        if (!signal.aborted) pending.delete(k)
        ctx.fail(error)
      })
  }

  watch(
    [ctx.pins, written],
    ([pins, w]) => {
      // a steady layer has no time course: the same at every time
      if (isSteady(layer)) return
      const cells = new Map(pins.map((p) => [p.key, p.hit.cell]))
      for (const key of samples.keys()) {
        if (cells.get(key) !== sampledIn.get(key)) {
          samples.delete(key)
          sampledIn.delete(key)
        }
      }
      if (pins.length === 0 && pending.size > 0) {
        // nothing pinned: what still loads for the lines is given up
        courseController.abort()
        courseController = new AbortController()
        pending.clear()
      }
      // the times some point lacks, those most points lack first (a new time: all of them)
      const lacking = Array.from({ length: w }, (_, k) => ({
        k,
        count: pins.filter((p) => samples.get(p.key)?.[k] === undefined).length,
      })).filter(({ k, count }) => count > 0 && !pending.has(k))
      lacking.sort((a, b) => b.count - a.count || a.k - b.k)
      for (const { k } of lacking) loadTime(k)
      publishSoon.cancel()
      publishCourses()
    },
    { immediate: true },
  )

  /**
   * The canvas shows the frame of the time shown, in the range and scale and on the slice asked
   * for.
   */
  const current = computed(() => {
    const r = range.value
    return (
      drawn.value === frameKey(layer, t.value) &&
      drawnRange.value === `${String(r[0])},${String(r[1])}` &&
      drawnSlice.value === ctx.slice.value &&
      drawnScale.value === scaleOf(r, log.value)
    )
  })

  /**
   * Playback can step on once the frame of the time shown is on the screen: the next one loads when
   * stepped to (the look-ahead's, `prefetch`, already there).
   */
  const ready = () => drawn.value === frameKey(layer, t.value)

  /**
   * On the screen: the values of `k` in the range `r` (`lo,hi`) on the slice `s` (`z:150`), in
   * the scale `scale`.
   */
  function onDrawn(k: string, r: string, s: string, scale: string): void {
    drawn.value = k
    drawnRange.value = r
    drawnSlice.value = s
    drawnScale.value = scale
  }

  // playback's look-ahead: the next frames of this panel, cancelled when it stops or goes
  let aheadController: AbortController | undefined
  /** Loads the frames of `times` ahead of playback. */
  function prefetch(times: number[]): void {
    aheadController ??= new AbortController()
    for (const k of times) {
      loader.load(layer, k, { signal: aheadController.signal }).catch(ctx.fail)
    }
  }
  /** Playback stopped: its look-ahead is given up. */
  function stopAhead(): void {
    aheadController?.abort()
    aheadController = undefined
  }

  function stop(): void {
    publishSoon.cancel()
    stopAhead()
    for (const c of [frameController, allController, courseController]) c?.abort()
  }

  return {
    state: {
      key,
      layer,
      /** The one store of a mesh shell. */
      store: 0,
      colormap,
      rangeMode,
      fixed,
      log,
      frame,
      frameLoading,
      meshValues,
      range,
      rangeNote,
      probeValue,
      courses,
      courseProgress,
      /** The range over all times is still being read. */
      scanning,
      drawn,
      drawnRange,
      drawnSlice,
      drawnScale,
      current,
      ready,
      onDrawn,
      prefetch,
      stopAhead,
    },
    stop,
  }
}
