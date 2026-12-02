import { nextTick, ref } from 'vue'
import { describe, expect, test } from 'vitest'
import type { ResultSource } from '../src/source/types'
import { FrameLoader } from '../src/ui/frames'
import type { Hit } from '../src/ui/locate'
import { createPanel, type PanelContext, type PinnedHit } from '../src/ui/panel'

interface Read {
  t: number
  signal: AbortSignal | undefined
  resolve: (values: Float64Array) => void
}

/** Three vertices; the frame of time `t` is `10 t + [0, 1, 2]`. */
const V = 3
const frame = (t: number) => Float64Array.from({ length: V }, (_, v) => 10 * t + v)

/** A source of 40 times whose reads wait until the test answers them. */
function fakeSource(): { source: ResultSource; reads: Read[] } {
  const reads: Read[] = []
  const source = {
    times: Float64Array.from({ length: 40 }, (_, k) => 60 * k),
    field: (_id: string, t: number, signal?: AbortSignal) =>
      new Promise<Float64Array>((resolve, reject) => {
        reads.push({ t, signal, resolve })
        signal?.addEventListener('abort', () => {
          reject(signal.reason as Error)
        })
      }),
  } as unknown as ResultSource
  return { source, reads }
}

/** A point at vertex `v` of the one triangle. */
function at(v: 0 | 1 | 2, n: number): PinnedHit {
  const weights: [number, number, number] = [0, 0, 0]
  weights[v] = 1
  const hit: Hit = { cell: 0, corners: [0, 1, 2], weights }
  return { key: `${String(n)}@${String(v)}`, hit }
}

const tick = () => new Promise((done) => setTimeout(done, 0))
/** Past the throttle of the time courses. */
const later = () => new Promise((done) => setTimeout(done, 150))

/** Answers every read of `times` not answered yet. */
async function answer(reads: Read[], times: number[]): Promise<void> {
  for (const r of reads) {
    if (times.includes(r.t) && !r.signal?.aborted) r.resolve(frame(r.t))
  }
  await tick()
  await tick()
}

function setup(written: number) {
  const { source, reads } = fakeSource()
  const loader = new FrameLoader(source)
  const pins = ref<PinnedHit[]>([])
  const ctx: PanelContext = {
    source,
    loader,
    cellIndex: Int32Array.of(0),
    written: ref(written),
    t: ref(0),
    slice: ref(''),
    hoverHit: ref<Hit>(),
    pins,
    fail: (e) => {
      throw e
    },
    loaded: () => undefined,
    // the range of the time shown: no scan of all times beside the courses
    scales: { 'field:S': { colormap: 'viridis', rangeMode: 'time' } },
  }
  const panel = createPanel('field:S', { kind: 'field', id: 'S' }, ctx)
  return { panel, reads, loader, pins, written: ctx.written }
}

const lengths = (courses: Record<string, unknown[]>) =>
  Object.fromEntries(Object.entries(courses).map(([k, v]) => [k, v.length]))

describe('the time courses of a panel', () => {
  test('a_line_grows_as_its_times_arrive_and_keeps_no_frame', async () => {
    const { panel, reads, loader, pins } = setup(6)
    pins.value = [at(1, 1)]
    await nextTick()
    await answer(reads, [0])
    expect(lengths(panel.courses)).toEqual({ '1@1': 1 })
    await answer(reads, [1, 2])
    await later()
    expect(lengths(panel.courses)).toEqual({ '1@1': 3 })
    await answer(reads, [3, 4, 5])
    await later()
    expect(panel.courses['1@1']?.map((p) => p.value)).toEqual([1, 11, 21, 31, 41, 51])
    expect(panel.courseProgress).toBeUndefined()
    // the loader keeps the frame shown only: the courses keep their numbers, not the frames
    expect(loader.cachedBytes).toBe(V * 8)
    panel.dispose()
  })

  test('a_new_point_holds_back_no_other_line_and_a_new_time_restarts_nothing', async () => {
    const { panel, reads, pins, written } = setup(6)
    pins.value = [at(1, 1)]
    await nextTick()
    await answer(reads, [0, 1, 2, 3, 4, 5])
    await answer(reads, [0, 1, 2, 3, 4, 5])
    await later()
    expect(lengths(panel.courses)).toEqual({ '1@1': 6 })
    // a second point and a new time at once: the time all lines need loads first, and the
    // first line takes it while the second's times still load
    pins.value = [at(1, 1), at(2, 2)]
    written.value = 7
    await nextTick()
    await tick()
    expect(reads.filter((r) => r.t === 6)).toHaveLength(1)
    await answer(reads, [6])
    await later()
    // (the second has its first time already: the frame shown, which the loader keeps)
    expect(lengths(panel.courses)).toEqual({ '1@1': 7, '2@2': 1 })
    // one more time while the second's load: one read more, none given up
    const before = reads.length
    written.value = 8
    await nextTick()
    await answer(reads, [0, 1, 2])
    expect(reads.filter((r) => r.signal?.aborted)).toEqual([])
    await answer(reads, [3, 4, 5, 7])
    await answer(reads, [3, 4, 5, 7])
    await later()
    expect(reads.slice(before).filter((r) => r.t === 7)).toHaveLength(1)
    expect(panel.courses['1@1']?.map((p) => p.value)).toEqual([1, 11, 21, 31, 41, 51, 61, 71])
    expect(panel.courses['2@2']?.map((p) => p.value)).toEqual([2, 12, 22, 32, 42, 52, 62, 72])
    // a point removed: its line goes at once
    pins.value = [at(2, 2)]
    await nextTick()
    expect(Object.keys(panel.courses)).toEqual(['2@2'])
    panel.dispose()
  })
})
