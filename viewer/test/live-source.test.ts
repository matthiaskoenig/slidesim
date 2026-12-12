import { describe, expect, test } from 'vitest'
import {
  createLiveSource,
  LiveBudgetError,
  liveBytes,
  type FrameMessage,
  type LiveMessage,
  type LiveWorker,
  type MeshMessage,
} from '../src/source/live'
import type { RunInfo } from '../src/source/types'

/** A worker of the protocol of docs/demo/lobule/worker.mjs whose messages the test posts. */
class FakeWorker implements LiveWorker {
  private readonly target = new EventTarget()

  addEventListener(type: 'message', listener: (event: MessageEvent<LiveMessage>) => void): void {
    this.target.addEventListener(type, listener as EventListener)
  }

  removeEventListener(type: 'message', listener: (event: MessageEvent<LiveMessage>) => void): void {
    this.target.removeEventListener(type, listener as EventListener)
  }

  post(data: LiveMessage): void {
    this.target.dispatchEvent(new MessageEvent('message', { data }))
  }
}

const MODE = { cores: 3, workers: 2, reason: null }

/** Two triangles, 4 vertices, 2 coarse elements of which one holds cells; 3 output times. */
function mesh(): MeshMessage {
  return {
    type: 'mesh',
    mode: MODE,
    meta: {
      version: 'result/4',
      study: 'study.json',
      scene: 'scene.json',
      dimension: 2,
      refinements: 0,
      times: [0, 60, 120],
      written: 1,
      complete: false,
      fields: [
        { id: 'S', units: 'mM' },
        { id: 'P', units: 'mM' },
      ],
      cell_values: ['protein'],
      tags: [
        { name: 'portal_wall', dim: 1 },
        { name: 'tissue', dim: 2 },
      ],
    },
    times: Float64Array.of(0, 60, 120),
    dimension: 2,
    vertices: Float64Array.of(0, 0, 10, 0, 10, 10, 0, 10),
    cells: Uint32Array.of(0, 1, 2, 0, 2, 3),
    element: BigUint64Array.of(4n, 7n),
    tags: { tissue: Uint32Array.of(0, 1) },
    facets: { portal_wall: Uint32Array.of(0, 1) },
    cellIds: BigUint64Array.of(7n),
    quality: { min_angle_deg: 45 },
    seconds: 0.25,
  }
}

function frame(index: number): LiveMessage {
  return {
    type: 'frame',
    mode: MODE,
    stats: null,
    index,
    time: index * 60,
    fields: {
      S: Float64Array.of(index, index + 0.5, index + 0.25, 1 / 3),
      P: Float64Array.of(-index, 0, 0, 0),
    },
    cells: { protein: Float64Array.of(10 + index) },
    summary: {
      phases: { cells: 0.1, transport: 0.2 },
      fields: {
        S: { total_mass: [1, 2], l2_norm: [3, 4] },
        P: { total_mass: [0, 0.5], l2_norm: [0, 0.1] },
      },
      cells: { count: 1, exchanged: { S: [0, -0.5], P: [0, 0.5] } },
      perfusion: { tag_flows: { portal_wall: 12.5, central_wall: -12.5 } },
    },
    memory: 1 << 20,
    seconds: 1 + index,
  }
}

describe('live source', () => {
  test('live_source_collects_the_frames', async () => {
    const worker = new FakeWorker()
    const opening = createLiveSource(worker, { study: 'SPT on the lobule' })
    const posted = mesh()
    worker.post(posted)
    const source = await opening
    expect(source.kind).toBe('live')
    expect(source.meta.study).toBe('SPT on the lobule')
    expect(source.meta.scene).toBe('scene.json')
    // what every source has: the frame, the variables and what it can show
    expect(source.title).toBe('SPT on the lobule')
    expect(source.dimension).toBe(2)
    expect(source.box).toEqual({ min: [0, 0, 0], max: [10, 10, 0] })
    expect(source.layers().map((l) => l.key)).toEqual(['field:S', 'field:P', 'cells:protein'])
    expect(source.caps).toEqual({
      edges: true,
      tags: true,
      flow: false,
      vessels: false,
      slide: false,
      levels: false,
    })
    expect(source.written()).toBe(0)
    expect(source.meta.written).toBe(0)
    expect(source.meta.complete).toBe(false)
    expect(Array.from(source.times)).toEqual([0, 60, 120])
    expect(source.mesh.vertices).toBe(posted.vertices)
    expect(source.mesh.dimension).toBe(2)
    expect(source.mesh.cells).toBe(posted.cells)
    expect(source.mesh.element).toBe(posted.element)
    expect(source.cellElement).toBe(posted.cellIds)
    expect(source.mesh.tags).toEqual([{ name: 'tissue', cells: posted.tags.tissue }])
    expect(source.mesh.facets).toEqual([
      { name: 'portal_wall', vertices: posted.facets.portal_wall },
    ])
    await expect(source.field('S', 0)).rejects.toThrow(/not computed yet \(0 of 3\)/)

    let changes = 0
    const off = source.on('change', () => changes++)
    const first = frame(0)
    worker.post(first)
    expect(changes).toBe(1)
    expect(source.written()).toBe(1)
    expect(source.meta.written).toBe(1)
    worker.post(frame(1))
    expect(changes).toBe(2)
    expect(source.written()).toBe(2)
    // the posted arrays themselves, bit for bit
    if (first.type !== 'frame') throw new Error('a frame')
    expect(await source.field('S', 0)).toBe(first.fields.S)
    expect(Array.from(await source.field('S', 1))).toEqual([1, 1.5, 1.25, 1 / 3])
    expect(Array.from(await source.cells('protein', 1))).toEqual([11])
    await expect(source.field('S', 2)).rejects.toThrow(/time index 2 is not computed yet/)
    await expect(source.field('X', 0)).rejects.toThrow(/no field X/)
    await expect(source.cells('X', 0)).rejects.toThrow(/no cell value X/)
    // the extents of the frames: their finite values; a time not computed yet has none
    expect(Array.from(await source.extents({ kind: 'field', id: 'S' }))).toEqual([
      0,
      0.5,
      1 / 3,
      1.5,
    ])
    expect(Array.from(await source.extents({ kind: 'field', id: 'P' })).slice(2)).toEqual([-1, 0])
    expect(Array.from(await source.extents({ kind: 'cells', id: 'protein' })).slice(0, 2)).toEqual([
      10, 10,
    ])
    await expect(source.extents({ kind: 'field', id: 'X' })).rejects.toThrow(/no field X/)
    const aborted = new AbortController()
    aborted.abort()
    await expect(source.field('S', 0, aborted.signal)).rejects.toThrow()

    // a refresh finds nothing: the frames come by themselves
    await source.refresh()
    expect(changes).toBe(2)

    worker.post(frame(2))
    worker.post({ type: 'done', mode: MODE, stats: null, memory: 1 << 20, seconds: 4 })
    expect(changes).toBe(4)
    expect(source.written()).toBe(3)
    expect(source.meta.complete).toBe(true)
    // the run is over: the source no longer listens
    worker.post(frame(3))
    expect(source.written()).toBe(3)
    off()
  })

  test('live_source_passes_the_flow_and_the_vessels_the_run_posts', async () => {
    // a run which posts none has none
    const without = new FakeWorker()
    const opening = createLiveSource(without)
    without.post(mesh())
    const plain = await opening
    expect(plain.flow).toBeUndefined()
    expect(plain.vessels).toBeUndefined()
    // a run which posts them: the same arrays
    const worker = new FakeWorker()
    const opened = createLiveSource(worker)
    const flow = { pressure: Float64Array.of(1, 2, 3, 4), velocity: Float64Array.of(1, 0, 0, 1) }
    const vessels = {
      start: Float64Array.of(0, 0, 0),
      end: Float64Array.of(10, 0, 0),
      radius: Float64Array.of(2),
      tree: Uint32Array.of(0),
      trees: ['A'],
    }
    worker.post({ ...mesh(), flow, vessels })
    const source = await opened
    expect(source.flow).toBe(flow)
    expect(source.vessels).toBe(vessels)
  })

  test('live_source_passes_the_properties_the_totals_and_the_run_information', async () => {
    // a run which posts none has no properties, no totals and no run information
    const without = new FakeWorker()
    const opening = createLiveSource(without)
    without.post(mesh())
    const plain = await opening
    expect(plain.properties).toBeUndefined()
    expect((await plain.totals?.())?.series).toEqual([])
    expect(await plain.record()).toBeNull()
    // the properties with the mesh, the totals of the last frame, the run information at the end
    const worker = new FakeWorker()
    const opened = createLiveSource(worker)
    const properties = [
      {
        name: 'mesh.volume',
        units: 'um^2',
        description: 'the area of the cell',
        location: 'cell' as const,
        values: Float64Array.of(0.5),
      },
    ]
    worker.post({ ...mesh(), properties })
    const source = await opened
    expect(source.properties).toBe(properties)
    const totals = (amounts: number[]) => [
      {
        name: 'S.amount',
        units: 'mM*um^2',
        description: 'the amount of S in the domain, int phi c',
        values: Float64Array.from(amounts),
      },
    ]
    const first = totals([1, NaN, NaN])
    worker.post({ ...(frame(0) as FrameMessage), totals: first })
    // the totals over the run's output times
    expect(await source.totals?.()).toEqual({ time: source.times, series: first })
    expect((await source.totals?.())?.series).toBe(first)
    const second = totals([1, 2, NaN])
    worker.post({ ...(frame(1) as FrameMessage), totals: second })
    expect((await source.totals?.())?.series).toBe(second)
    expect(await source.record()).toBeNull()
    const run: RunInfo = {
      study_file: 'study.json',
      study: { version: 'study/1', scene: 'scene.json' },
      scene: { version: 'scene/1', dimension: 2 },
      voxstrata: { version: '0.1.0', commit: '0123456789ab' },
      sbmlsim_core: '0.64.0',
      petsc_options: [],
      solver: { linear_rtol: 1e-10 },
      processes: 1,
      threads: { count: 1, source: 'default' },
      partition: { partitioner: 'simple', imbalance: { owned_vertices: 1, halo: 1 } },
      phases: { setup: 1, transport: 2 },
      started: '2026-12-03T11:59:57Z',
      finished: '2026-12-03T12:00:00Z',
    }
    worker.post({ type: 'done', mode: MODE, stats: null, run, memory: 1 << 20, seconds: 3 })
    expect(await source.record()).toEqual({ kind: 'fem', info: run, scene: source.meta.scene })
  })

  test('live_source_rejects_an_error_before_the_mesh', async () => {
    const worker = new FakeWorker()
    const opening = createLiveSource(worker)
    worker.post({ type: 'error', message: 'the veins touch' })
    await expect(opening).rejects.toThrow('the veins touch')
  })

  test('live_source_keeps_its_frames_after_an_error', async () => {
    const worker = new FakeWorker()
    const opening = createLiveSource(worker)
    worker.post(mesh())
    const source = await opening
    worker.post(frame(0))
    worker.post({ type: 'error', message: 'a trap' })
    worker.post(frame(1))
    expect(source.written()).toBe(1)
    expect(source.meta.complete).toBe(false)
    expect(Array.from(await source.cells('protein', 0))).toEqual([10])
  })

  test('live_source_reports_a_frame_out_of_order', async () => {
    const worker = new FakeWorker()
    const errors: string[] = []
    const opening = createLiveSource(worker, { onError: (message) => errors.push(message) })
    worker.post(mesh())
    const source = await opening
    worker.post(frame(0))
    worker.post(frame(2))
    expect(errors).toEqual(['the worker posted output time 2 where 1 was next'])
    // it no longer listens: the frames so far stay
    worker.post(frame(1))
    expect(source.written()).toBe(1)
    expect(errors).toHaveLength(1)
  })

  test('live_source_close_ends_it', async () => {
    const worker = new FakeWorker()
    const opening = createLiveSource(worker)
    worker.post(mesh())
    const source = await opening
    worker.post(frame(0))
    source.close()
    worker.post(frame(1))
    expect(source.written()).toBe(1)
  })

  test('live_source_aborted_before_the_mesh', async () => {
    const worker = new FakeWorker()
    const controller = new AbortController()
    const opening = createLiveSource(worker, { signal: controller.signal })
    controller.abort()
    await expect(opening).rejects.toMatchObject({ name: 'AbortError' })
    // a mesh after the abort (of the next run) is not this source's
    const next = createLiveSource(worker)
    worker.post(mesh())
    expect((await next).written()).toBe(0)
  })

  test('live_source_refuses_a_run_beyond_its_budget', async () => {
    const posted = mesh()
    // 3 times of 2 fields of 4 vertices and 1 cell value of 1 element, 8 bytes each
    expect(liveBytes(posted)).toBe(3 * (2 * 4 + 1) * 8)
    const worker = new FakeWorker()
    const opening = createLiveSource(worker, { maxBytes: liveBytes(posted) - 1 })
    worker.post(posted)
    await expect(opening).rejects.toBeInstanceOf(LiveBudgetError)
    await expect(opening).rejects.toThrow(/would keep .* in the browser/)
    const fits = createLiveSource(worker, { maxBytes: liveBytes(posted) })
    worker.post(mesh())
    expect((await fits).written()).toBe(0)
  })
})
