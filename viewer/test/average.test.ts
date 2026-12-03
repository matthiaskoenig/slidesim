// The cell values averaged to the vertices (src/gpu3d/average.ts), the continuous field the
// iso-surfaces and the volume of the 3D view take of a cell-valued variable: weighted by the
// volume of the tetrahedra around each vertex, missing cells skipped; and the worker of the spans
// of such averages (`AverageExtents`), its answers, failures and end, on a stand-in worker.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { box3dMesh } from '../scripts/fixture-result'
import { AverageExtents, vertexAverage, vertexTable, vertexTets } from '../src/gpu3d/average'

describe('vertexAverage', () => {
  it('average of a constant is the constant', () => {
    const { vertices, cells } = box3dMesh(3)
    const N = cells.length / 4
    const nodal = vertexAverage({ vertices, cells }, new Float64Array(N).fill(2.5))
    expect(nodal.length).toBe(vertices.length / 3)
    for (const v of nodal) expect(v).toBeCloseTo(2.5, 12)
  })

  it('average weights by volume', () => {
    // two tetrahedra at the origin, of volumes 1/6 and 2/6 (the second of negative orientation)
    const vertices = Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, -2, 0, 0)
    const cells = Uint32Array.of(0, 1, 2, 3, 0, 4, 2, 3)
    const nodal = vertexAverage({ vertices, cells }, Float64Array.of(3, 6))
    // shared: (1 * 3 + 2 * 6) / 3
    for (const v of [0, 2, 3]) expect(nodal[v]).toBeCloseTo(5, 12)
    expect(nodal[1]).toBe(3)
    expect(nodal[4]).toBe(6)
  })

  it('skips missing cells; a vertex of missing cells only is missing', () => {
    const vertices = Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, -2, 0, 0)
    const cells = Uint32Array.of(0, 1, 2, 3, 0, 4, 2, 3)
    const nodal = vertexAverage({ vertices, cells }, Float64Array.of(NaN, 6))
    for (const v of [0, 2, 3, 4]) expect(nodal[v]).toBe(6)
    expect(nodal[1]).toBeNaN()
    // infinite values are missing too, as the slicer takes them (gpu-slice.ts `sliceInputs`)
    expect(vertexAverage({ vertices, cells }, Float64Array.of(Infinity, 6))[1]).toBeNaN()
  })

  it('a vertex of degenerate tetrahedra only takes their plain mean', () => {
    // all four in a plane: no volume
    const vertices = Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0)
    const cells = Uint32Array.of(0, 1, 2, 3)
    const nodal = vertexAverage({ vertices, cells }, Float64Array.of(4))
    expect([...nodal]).toEqual([4, 4, 4, 4])
  })
})

describe('vertexTets', () => {
  it('lists the tetrahedra around each vertex, each once, in order', () => {
    const { vertices, cells } = box3dMesh(2)
    const { offsets, tets } = vertexTets({ vertices, cells })
    const V = vertices.length / 3
    expect(offsets.length).toBe(V + 1)
    expect(offsets[V]).toBe(cells.length)
    for (let v = 0; v < V; v++) {
      const around = [...tets.subarray(offsets[v] ?? 0, offsets[v + 1] ?? 0)]
      const expected: number[] = []
      for (let c = 0; c < cells.length / 4; c++) {
        if (cells.subarray(4 * c, 4 * c + 4).includes(v)) expected.push(c)
      }
      expect(around).toEqual(expected)
    }
  })
})

describe('vertexTable', () => {
  it('holds the tetrahedra of each vertex and their volumes in f32', () => {
    const { vertices, cells } = box3dMesh(2)
    const table = vertexTable({ vertices, cells })
    const { offsets, tets } = vertexTets({ vertices, cells })
    expect([...table.offsets]).toEqual([...offsets])
    expect([...table.tets]).toEqual([...tets])
    expect(table.volumes).toBeInstanceOf(Float32Array)
    expect(table.volumes.length).toBe(cells.length / 4)
    // the cube of 600 um in 8 cubes of 6 tetrahedra: each of 300^3 / 6 um^3
    for (const volume of table.volumes) expect(volume).toBeCloseTo(300 ** 3 / 6, 0)
  })
})

/** A stand-in for the browser's `Worker`: the test answers its messages itself. */
class StubWorker {
  static made: StubWorker[] = []
  onmessage: ((e: { data: unknown }) => void) | null = null
  onerror: ((e: { message: string; preventDefault: () => void }) => void) | null = null
  posted: { kind: string; id?: number }[] = []
  terminated = false
  prevented = 0
  constructor() {
    StubWorker.made.push(this)
  }
  postMessage(message: { kind: string; id?: number }): void {
    this.posted.push(message)
  }
  terminate(): void {
    this.terminated = true
  }
  /** The worker answers a request (`id`, and its `extent` or `error`). */
  reply(data: unknown): void {
    this.onmessage?.({ data })
  }
  /** The worker fails, as a script error in it. */
  fail(message: string): void {
    this.onerror?.({
      message,
      preventDefault: () => {
        this.prevented++
      },
    })
  }
}

describe('AverageExtents', () => {
  beforeEach(() => {
    StubWorker.made = []
    vi.stubGlobal('Worker', StubWorker)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  const mesh = box3dMesh(1)

  it('makes one worker, sends it the mesh once and each request its values', async () => {
    const extents = new AverageExtents(mesh)
    const a = extents.of(Float64Array.of(1, 2))
    const b = extents.of(Float64Array.of(3, 4))
    expect(StubWorker.made).toHaveLength(1)
    const worker = StubWorker.made[0]
    expect(worker?.posted.map((m) => m.kind)).toEqual(['mesh', 'extent', 'extent'])
    worker?.reply({ id: 1, extent: [3, 4] })
    worker?.reply({ id: 0, extent: [1, 2] })
    expect(await a).toEqual([1, 2])
    expect(await b).toEqual([3, 4])
  })

  it('a request the worker could not answer rejects alone', async () => {
    const extents = new AverageExtents(mesh)
    const a = extents.of(Float64Array.of(1))
    const b = extents.of(Float64Array.of(2))
    const worker = StubWorker.made[0]
    worker?.reply({ id: 0, error: 'no values' })
    worker?.reply({ id: 1, extent: [2, 2] })
    await expect(a).rejects.toThrow('no values')
    expect(await b).toEqual([2, 2])
  })

  it('a worker which fails rejects what waits, handled, and is made again', async () => {
    const extents = new AverageExtents(mesh)
    const a = extents.of(Float64Array.of(1))
    const first = StubWorker.made[0]
    first?.fail('out of memory')
    await expect(a).rejects.toThrow('out of memory')
    expect(first?.terminated).toBe(true)
    // not an error of the page
    expect(first?.prevented).toBe(1)
    const b = extents.of(Float64Array.of(2))
    expect(StubWorker.made).toHaveLength(2)
    StubWorker.made[1]?.reply({ id: 1, extent: [2, 2] })
    expect(await b).toEqual([2, 2])
  })

  it('ended, it rejects what waits; asked again, it starts anew', async () => {
    const extents = new AverageExtents(mesh)
    const a = extents.of(Float64Array.of(1))
    extents.destroy()
    await expect(a).rejects.toThrow('ended')
    expect(StubWorker.made[0]?.terminated).toBe(true)
    void extents.of(Float64Array.of(2))
    expect(StubWorker.made).toHaveLength(2)
    expect(StubWorker.made[1]?.posted.map((m) => m.kind)).toEqual(['mesh', 'extent'])
  })
})
