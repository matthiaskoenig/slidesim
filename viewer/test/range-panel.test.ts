import { nextTick, ref } from 'vue'
import { describe, expect, test } from 'vitest'
import type { LayerId, MeshSource } from '../src/source/types'
import { FrameLoader } from '../src/ui/frames'
import type { Hit } from '../src/ui/locate'
import { createPanel, type PanelContext } from '../src/ui/panel'

interface Read {
  layer: LayerId
  signal: AbortSignal | undefined
  resolve: (rows: Float64Array) => void
  reject: (error: Error) => void
}

/** A source of 4 times whose reads of extents wait until the test answers them. */
function fakeSource(): { source: MeshSource; reads: Read[] } {
  const reads: Read[] = []
  const source = {
    times: Float64Array.from({ length: 4 }, (_, k) => 60 * k),
    // a frame never arrives: the range comes from the extents alone
    field: () => new Promise<Float64Array>(() => undefined),
    extents: (layer: LayerId, signal?: AbortSignal) =>
      new Promise<Float64Array>((resolve, reject) => {
        reads.push({ layer, signal, resolve, reject })
      }),
  } as unknown as MeshSource
  return { source, reads }
}

function setup(written: number) {
  const { source, reads } = fakeSource()
  const failures: unknown[] = []
  const ctx: PanelContext = {
    source,
    loader: new FrameLoader(source),
    cellIndex: Int32Array.of(0),
    written: ref(written),
    t: ref(0),
    slice: ref(''),
    hoverHit: ref<Hit>(),
    pins: ref([]),
    fail: (error) => failures.push(error),
    loaded: () => undefined,
    scales: { 'field:S': { colormap: 'viridis', rangeMode: 'all' } },
  }
  const panel = createPanel('field:S', { kind: 'field', id: 'S' }, ctx)
  return { panel, reads, written: ctx.written, failures }
}

const rows = (...pairs: [number, number][]) => Float64Array.from(pairs.flat())
const tick = () => new Promise((done) => setTimeout(done, 0))

describe('a panel of the pressure', () => {
  test('the_time_bar_does_not_change_it', async () => {
    const { source, reads } = fakeSource()
    const pressure = Float64Array.of(5, 2, 9)
    const ctx: PanelContext = {
      source: { ...source, flow: { pressure, velocity: new Float64Array(2) } },
      loader: new FrameLoader(source),
      cellIndex: Int32Array.of(0),
      // a live run at its setup: no output time yet
      written: ref(0),
      t: ref(0),
      slice: ref(''),
      hoverHit: ref<Hit>({ cell: 0, corners: [0, 1, 2], weights: [0.5, 0.25, 0.25] }),
      pins: ref([{ key: '1', hit: { cell: 0, corners: [0, 1, 2], weights: [1, 0, 0] } }]),
      fail: (error) => {
        throw error
      },
      loaded: () => undefined,
      scales: {},
    }
    ctx.loader = new FrameLoader(ctx.source)
    const panel = createPanel('flow:pressure', { kind: 'flow', id: 'pressure' }, ctx)
    await tick()
    const frame = panel.frame
    expect(frame?.values).toBe(pressure)
    expect(panel.meshValues).toEqual({ key: 'flow:pressure', kind: 'nodal', data: pressure })
    expect(panel.range).toEqual([2, 9])
    expect(panel.rangeNote).toBe('Steady: the same at every time')
    expect(panel.probeValue).toBe(0.5 * 5 + 0.25 * 2 + 0.25 * 9)
    // its range is its own: no extents are read
    expect(reads).toHaveLength(0)
    ctx.written.value = 3
    await tick()
    expect(panel.frame).toBe(frame)
    // no time course: the same at every time
    expect(panel.courses).toEqual({})
    expect(panel.courseProgress).toBeUndefined()
    // drawn once, it stays the frame of every time
    panel.onDrawn('flow:pressure', '2,9', '', 'linear')
    for (const t of [2, 1]) {
      ctx.t.value = t
      await tick()
      expect(panel.frame).toBe(frame)
      expect(panel.current).toBe(true)
    }
    ctx.written.value = 4
    await tick()
    expect(panel.frame).toBe(frame)
    expect(reads).toHaveLength(0)
    panel.dispose()
  })
})

describe('the range over all times of a panel', () => {
  test('a_growing_run_is_read_again_and_the_scan_ends', async () => {
    const { panel, reads, written } = setup(2)
    await nextTick()
    expect(panel.scanning).toBe(true)
    expect(panel.rangeNote).toBe('Range of all times: reading')
    expect(reads).toHaveLength(1)
    // two more times are written while the read goes on: it is given up, the new one asked
    written.value = 4
    await nextTick()
    expect(reads).toHaveLength(2)
    expect(reads[0]?.signal?.aborted).toBe(true)
    expect(panel.scanning).toBe(true)
    // the answer of the given up read is not taken
    reads[0]?.resolve(rows([1, 2], [0, 3]))
    await tick()
    expect(panel.scanning).toBe(true)
    reads[1]?.resolve(rows([1, 2], [0, 3], [-4, 1], [2, 9]))
    await tick()
    expect(panel.scanning).toBe(false)
    expect(panel.range).toEqual([-4, 9])
    expect(panel.rangeNote).toBe('Range of all 4 times')
    panel.dispose()
  })

  test('a_failed_read_ends_the_scan', async () => {
    const { panel, reads, failures } = setup(2)
    await nextTick()
    reads[0]?.reject(new Error('no extents'))
    await tick()
    expect(panel.scanning).toBe(false)
    expect(failures).toHaveLength(1)
    panel.dispose()
  })
})
