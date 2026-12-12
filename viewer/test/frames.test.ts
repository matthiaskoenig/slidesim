import { describe, expect, test } from 'vitest'
import { FrameLoader, isAbort, spanOf, type Layer } from '../src/ui/frames'
import type { MeshSource } from '../src/source/types'

interface Read {
  id: string
  t: number
  signal: AbortSignal | undefined
  resolve: (values: Float64Array) => void
  reject: (error: Error) => void
}

/** A source whose reads wait until the test answers them. */
function fakeSource(): { source: MeshSource; reads: Read[] } {
  const reads: Read[] = []
  const read = (id: string, t: number, signal?: AbortSignal) =>
    new Promise<Float64Array>((resolve, reject) => {
      reads.push({ id, t, signal, resolve, reject })
      signal?.addEventListener('abort', () => {
        reject(signal.reason as Error)
      })
    })
  const source = {
    field: read,
    cells: (name: string, t: number, signal?: AbortSignal) => read(`cells:${name}`, t, signal),
  } as unknown as MeshSource
  return { source, reads }
}

const S: Layer = { kind: 'field', id: 'S' }
const tick = () => new Promise((done) => setTimeout(done, 0))

describe('frame loader', () => {
  test('at_most_four_in_flight_the_urgent_first', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source)
    const loads = [0, 1, 2, 3, 4, 5].map((t) => loader.load(S, t))
    const urgent = loader.load(S, 9, { urgent: true })
    expect(reads.map((r) => r.t)).toEqual([0, 1, 2, 3])
    expect(loader.busy).toBe(7)
    reads[0]?.resolve(Float64Array.of(1, 2))
    await tick()
    expect(reads.map((r) => r.t)).toEqual([0, 1, 2, 3, 9])
    reads[4]?.resolve(Float64Array.of(9))
    expect(await urgent).toEqual(Float64Array.of(9))
    for (const r of reads.slice(1, 4)) r.resolve(new Float64Array(1))
    await tick()
    expect(reads.map((r) => r.t)).toEqual([0, 1, 2, 3, 9, 4, 5])
    for (const r of reads.slice(5)) r.resolve(new Float64Array(1))
    await Promise.all(loads)
    expect(loader.busy).toBe(0)
  })

  test('one_read_per_frame_and_a_cache', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source)
    const a = loader.load(S, 2)
    const b = loader.load(S, 2, { urgent: true })
    expect(reads).toHaveLength(1)
    reads[0]?.resolve(Float64Array.of(3, NaN, -1))
    expect(await a).toBe(await b)
    expect(await loader.load(S, 2)).toBe(await a)
    expect(reads).toHaveLength(1)
    // the cells of the same name are another layer
    void loader.load({ kind: 'cells', id: 'S' }, 2)
    expect(reads[1]?.id).toBe('cells:S')
  })

  test('cancelled_when_every_caller_gave_up', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source)
    const one = new AbortController()
    const two = new AbortController()
    const a = loader.load(S, 0, { signal: one.signal })
    const b = loader.load(S, 0, { signal: two.signal })
    one.abort()
    await expect(a).rejects.toSatisfy(isAbort)
    expect(reads[0]?.signal?.aborted).toBe(false)
    two.abort()
    await expect(b).rejects.toSatisfy(isAbort)
    expect(reads[0]?.signal?.aborted).toBe(true)
    // a new caller gets a read of its own
    const c = loader.load(S, 0)
    expect(reads).toHaveLength(2)
    reads[1]?.resolve(Float64Array.of(5))
    expect(await c).toEqual(Float64Array.of(5))
  })

  test('a_queued_load_given_up_never_reads', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source, { concurrency: 1 })
    const first = loader.load(S, 0)
    const controller = new AbortController()
    const queued = loader.load(S, 1, { signal: controller.signal })
    controller.abort()
    await expect(queued).rejects.toSatisfy(isAbort)
    reads[0]?.resolve(Float64Array.of(1))
    await first
    await tick()
    expect(reads.map((r) => r.t)).toEqual([0])
    expect(loader.busy).toBe(0)
  })

  test('the_cache_is_bounded_by_bytes', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source, { cacheBytes: 16 })
    for (const t of [0, 1, 2]) {
      const load = loader.load(S, t)
      reads.at(-1)?.resolve(Float64Array.of(t))
      await load
    }
    expect(loader.peek(S, 0)).toBeUndefined()
    expect(loader.peek(S, 1)).toEqual(Float64Array.of(1))
    expect(loader.peek(S, 2)).toEqual(Float64Array.of(2))
  })

  test('a_frame_stored_twice_is_counted_once', async () => {
    // a read which ignores its abort once its bytes are there (zarr.ts checks the signal only
    // before and during the read)
    const reads: ((values: Float64Array) => void)[] = []
    const source = {
      field: () => new Promise<Float64Array>((resolve) => reads.push(resolve)),
    } as unknown as MeshSource
    const loader = new FrameLoader(source, { cacheBytes: 64 })
    const controller = new AbortController()
    const given = loader.load(S, 0, { signal: controller.signal })
    controller.abort()
    await expect(given).rejects.toSatisfy(isAbort)
    const again = loader.load(S, 0)
    expect(reads).toHaveLength(2)
    reads[0]?.(Float64Array.of(1, 2))
    reads[1]?.(Float64Array.of(1, 2))
    await again
    await tick()
    expect(loader.cachedBytes).toBe(16)
    // and the cache still holds frames up to its bound
    for (const t of [1, 2, 3]) {
      const load = loader.load(S, t)
      reads.at(-1)?.(Float64Array.of(t, t))
      await load
    }
    expect(loader.cachedBytes).toBe(64)
    expect(loader.peek(S, 0)).toEqual(Float64Array.of(1, 2))
  })

  test('a_failed_read_rejects_and_is_not_cached', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source)
    const load = loader.load(S, 0)
    reads[0]?.reject(new Error('gone'))
    await expect(load).rejects.toThrow('gone')
    void loader.load(S, 0)
    expect(reads).toHaveLength(2)
  })

  test('a_pass_by_does_not_keep_the_values', async () => {
    const { source, reads } = fakeSource()
    const loader = new FrameLoader(source)
    // a frame the canvas shows stays; a frame read in passing is not kept
    const shown = loader.load(S, 0)
    const scanned = loader.load(S, 1, { keep: false })
    reads[0]?.resolve(Float64Array.of(1, 2))
    reads[1]?.resolve(Float64Array.of(-5, 7))
    await Promise.all([shown, scanned])
    expect(loader.peek(S, 0)).toEqual(Float64Array.of(1, 2))
    expect(loader.peek(S, 1)).toBeUndefined()
    expect(loader.cachedBytes).toBe(16)
    // asked for by both: kept
    const scan = loader.load(S, 2, { keep: false })
    const show = loader.load(S, 2, { urgent: true })
    reads[2]?.resolve(Float64Array.of(3))
    await Promise.all([scan, show])
    expect(loader.peek(S, 2)).toEqual(Float64Array.of(3))
    // a cached frame is the scan's answer at once
    expect(await loader.load(S, 0, { keep: false })).toEqual(Float64Array.of(1, 2))
    expect(reads).toHaveLength(3)
  })

  test('the_pressure_is_one_frame_for_all_times', async () => {
    const pressure = Float64Array.of(3, 1, 2)
    const { source, reads } = fakeSource()
    const loader = new FrameLoader({
      ...source,
      flow: { pressure, velocity: new Float64Array(2) },
    })
    const P: Layer = { kind: 'flow', id: 'pressure' }
    expect(await loader.load(P, 0)).toBe(pressure)
    expect(await loader.load(P, 3, { urgent: true })).toBe(pressure)
    expect(loader.peek(P, 7)).toBe(pressure)
    expect(loader.cachedBytes).toBe(pressure.byteLength)
    expect(reads).toHaveLength(0)
    expect(loader.busy).toBe(0)
    // a source without the flow has no pressure
    await expect(new FrameLoader(source).load(P, 0)).rejects.toThrow(/no steady pressure/)
  })

  test('extent_of_finite_values_and_the_least_above_0', () => {
    expect(spanOf(Float64Array.of(NaN, 2, -Infinity, -3, 0.5, 0, Infinity))).toEqual({
      extent: [-3, 2],
      leastPositive: 0.5,
    })
    expect(spanOf(Float64Array.of(0, -1))).toEqual({ extent: [-1, 0], leastPositive: undefined })
    expect(spanOf(Float64Array.of(NaN))).toEqual({ extent: undefined, leastPositive: undefined })
  })
})
